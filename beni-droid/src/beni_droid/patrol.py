"""Clean 6-DoF Metric Auto-Patrol Controller.

Extracts dense, physically-visited safe floor anchors from the metric 3D room map
(`vloc_3d_map/room_3d_map.json`, strictly Frame A: +X East, +Y North, +Z Up) and
dispatches real-time closed-loop navigation legs between least-recently-visited anchors.
Zero duplicate CV, zero JEPA coupling, zero background cloud VLM spend.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

from beni_droid.motion_core import (  # noqa: F401 (people rule lives in motion_core; re-exported for callers)
    PERSON_HOLD_DISTANCE_M,
    LeaseDenied,
    close_person_distances,
    set_ambient_lease,
)
from beni_droid.system2_spatial import robot_motion_fingerprint, unmoved_since

logger = logging.getLogger(__name__)



# Manual drive counts as "in control" while active and for this long after the last command.
MANUAL_DRIVE_QUIET_S = 2.0


def manual_drive_reason(runtime: Any, *, now: float | None = None) -> str:
    """Why manual drive currently owns the robot ("" if it doesn't). Shared by patrol and plant admission."""
    if runtime is None:
        return ""
    if getattr(runtime, "_manual_drive_active", False):
        return "manual drive active"
    last = float(getattr(runtime, "_manual_drive_ts", 0.0) or 0.0)
    t = time.monotonic() if now is None else float(now)
    if last and t - last < MANUAL_DRIVE_QUIET_S:
        return f"manual drive within the last {MANUAL_DRIVE_QUIET_S:.0f}s"
    return ""


class PatrolTicket:
    """One patrol decision's right to move: a MotionCore `patrol` lease plus patrol's own enable/hold state.

    Replaces the four per-branch "stop gen / tilt / enabled / hold / manual drive" closures. STOP, tilt and
    manual drive revoke the lease (manual's 2 s linger refuses it up front), and any executor move that takes
    over preempts it, so `cancelled()` is the lease plus the patrol switches. Executors without a MotionCore
    (unit-test doubles) fall back to the stop generation, tilt and manual-drive checks.
    """

    def __init__(self, patrol: AutoPatrolController, executor: Any, label: str) -> None:
        self.patrol = patrol
        self.executor = executor
        self.stop_gen0 = int(getattr(executor, "_stop_gen", 0) or 0)
        self.core = getattr(executor, "motion_core", None)
        self.lease: Any = None
        self.refused = ""
        if self.core is not None:
            try:
                self.lease = self.core.acquire("patrol", respect_linger=True, label=label)
            except LeaseDenied as exc:
                self.refused = str(exc)
        if self.lease is not None:
            set_ambient_lease(self.lease)  # the exclusive motion this ticket launches inherits it

    def cancelled(self, *, executor_busy_counts: bool = False) -> bool:
        ex = self.executor
        if self.core is not None:
            if self.lease is None or not self.lease.valid:
                return True
        elif int(getattr(ex, "_stop_gen", 0) or 0) != self.stop_gen0 or bool(manual_drive_reason(self.patrol.runtime)):
            return True
        return (
            bool(getattr(ex, "is_picked_up_or_tilted", False))
            or not self.patrol.auto_patrol_enabled
            or bool(self.patrol.hold_reason)
            or (executor_busy_counts and bool(getattr(ex, "busy", False)))
        )

    def close(self) -> None:
        if self.lease is not None:
            self.core.release(self.lease)
            set_ambient_lease(None)
            self.lease = None


class AutoPatrolController:
    """Schedules calm, safe 6-DoF patrol legs when physical Beni is standing & idle."""

    def __init__(
        self,
        world_model: Any,
        *,
        data_dir: Path | None = None,
        auto_patrol_enabled: bool = False,
        patrol_interval_s: float = 4.5,
        patrol_idle_min_s: float = 6.0,
        patrol_min_battery_soc: int = 20,
    ) -> None:
        self.world_model = world_model
        self.data_dir = Path(data_dir) if data_dir else world_model.config.data_dir
        self.auto_patrol_enabled: bool = bool(auto_patrol_enabled)
        self.patrol_interval_s: float = max(3.0, float(patrol_interval_s))
        self.patrol_idle_min_s: float = max(3.0, float(patrol_idle_min_s))
        self.patrol_min_battery_soc: int = max(15, int(patrol_min_battery_soc))

        self._lock = threading.Lock()
        self._last_patrol_ts: float = 0.0
        self._last_glance_ts: float = 0.0
        self._patrol_steps_run: int = 0
        self._curiosity_glances_run: int = 0
        self._last_patrol_note: str = ""
        self._last_hold_reason: str = ""
        # Set by other motion owners (e.g. plant measurement) to keep auto-patrol from acting meanwhile.
        self.hold_reason: str = ""
        # The runtime (for the live manual-drive flag); set by DroidRuntime. None in unit tests.
        self.runtime: Any = None
        self._last_target_id: str = ""
        self._blocked_until: dict[str, float] = {}
        self._pending_360_spin: bool = False
        self._reloc_recovery_attempts: int = 0
        self._consecutive_blocks: int = 0
        self._system2_unstick_runs: int = 0
        self._last_system2_unstick_ts: float = 0.0
        self._consecutive_unsticks: int = 0
        self.min_unstick_interval_s: float = 35.0
        self.max_consecutive_unsticks: int = 3
        self.casual_speed_scale: float = 1.0
        # Legs go all the way to the patrol point (end to end of the allowed area), not 1.45 m hops.
        self.max_stride_m: float = 8.0
        self.max_unsticks_before_pause: int = 6
        self._sweep_dir: float = 1.0
        self._next_via: dict[str, Any] | None = None
        self._geofence: dict[str, Any] = self._load_geofence()
        self._patrol_anchors: list[dict[str, Any]] = self._load_3d_patrol_anchors()

    def _load_geofence(self) -> dict[str, Any]:
        """Load optional room + western U-boundary geofence from `data/patrol_geofence.json`."""
        default = {
            "enabled": False,
            "label": "Whole house",
            "allowed_rooms": [],
            "min_u_m": None,
            "house_axis_deg": 76.0,
        }
        geo_path = self.data_dir / "patrol_geofence.json"
        if not geo_path.is_file():
            return default
        try:
            raw = json.loads(geo_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return default
            return {
                "enabled": bool(raw.get("enabled", False)),
                "label": str(raw.get("label") or "Custom geofence"),
                "allowed_rooms": [str(r).strip().lower() for r in (raw.get("allowed_rooms") or []) if str(r).strip()],
                "min_u_m": float(raw["min_u_m"]) if raw.get("min_u_m") is not None else None,
                "house_axis_deg": float(raw.get("house_axis_deg", 76.0)),
            }
        except Exception as exc:
            logger.warning("Failed to load patrol_geofence.json: %s", exc)
            return default

    def set_geofence(
        self,
        *,
        enabled: bool,
        allowed_rooms: list[str] | None = None,
        min_u_m: float | None = None,
        label: str | None = None,
        house_axis_deg: float | None = None,
    ) -> dict[str, Any]:
        """Update and persist patrol room/coordinate geofence."""
        with self._lock:
            geo = dict(self._geofence)
            geo["enabled"] = bool(enabled)
            if allowed_rooms is not None:
                geo["allowed_rooms"] = [str(r).strip().lower() for r in allowed_rooms if str(r).strip()]
            if min_u_m is not None or not enabled:
                geo["min_u_m"] = float(min_u_m) if (enabled and min_u_m is not None) else None
            if label is not None:
                geo["label"] = str(label)
            elif not enabled:
                geo["label"] = "Whole house"
            if house_axis_deg is not None:
                geo["house_axis_deg"] = float(house_axis_deg)
            self._geofence = geo
            try:
                self.data_dir.mkdir(parents=True, exist_ok=True)
                geo_path = self.data_dir / "patrol_geofence.json"
                geo_path.write_text(json.dumps(geo, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to persist patrol_geofence.json: %s", exc)
            return dict(self._geofence)

    def is_point_allowed(self, x_m: float, y_m: float, room: str = "") -> tuple[bool, str]:
        """Return (allowed, reason) against the active room & metric U-boundary geofence."""
        geo = self._geofence
        if not geo.get("enabled"):
            return True, "geofence_disabled"
        allowed_rooms = geo.get("allowed_rooms") or []
        norm_room = str(room or "").strip().lower()
        if allowed_rooms and norm_room and norm_room != "unknown":
            if norm_room not in allowed_rooms:
                return False, f"room_blocked:{norm_room}"
        min_u = geo.get("min_u_m")
        if min_u is not None:
            axis = math.radians(float(geo.get("house_axis_deg", 76.0)))
            ux, uy = math.sin(axis), -math.cos(axis)
            u_m = float(x_m) * ux + float(y_m) * uy
            if u_m < float(min_u):
                return False, f"west_of_boundary:u={u_m:.2f}<{float(min_u):.2f}"
        return True, "ok"

    def _load_3d_patrol_anchors(self) -> list[dict[str, Any]]:
        """Extract dense, physically-visited safe floor waypoints from `room_3d_map.json`.

        When 3D point cloud data is present, prefers camera poses with minimal low-height
        obstacle clutter (`0.15m <= z <= 0.65m` within 0.35m) so anchors stay clear of
        chair legs and low play tables.
        """
        map_path = self.data_dir / "vloc_3d_map" / "room_3d_map.json"
        if not map_path.is_file():
            return []
        try:
            data = json.loads(map_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        cams = data.get("cameras") or []
        floor_cams = [
            c
            for c in cams
            if isinstance(c, dict)
            and 0.12 <= float(c.get("z_m", 0.24)) <= 0.45
            and "x_m" in c
            and "y_m" in c
        ]
        # Optional low-obstacle clearance score from 3D point cloud
        low_obs_xy: Any = None
        if data.get("xyz_f32_b64"):
            try:
                import base64
                import numpy as np

                xyz = np.frombuffer(base64.b64decode(data["xyz_f32_b64"]), dtype=np.float32).reshape(-1, 3)
                low_mask = (xyz[:, 2] >= 0.15) & (xyz[:, 2] <= 0.65)
                low_obs_xy = xyz[low_mask, :2]
            except Exception:
                low_obs_xy = None

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for c in floor_cams:
            x, y = float(c["x_m"]), float(c["y_m"])
            nbrs = sum(1 for o in floor_cams if math.hypot(float(o["x_m"]) - x, float(o["y_m"]) - y) <= 0.65)
            if nbrs < 3:
                continue
            obs_pts = 0
            if low_obs_xy is not None and len(low_obs_xy) > 0:
                dx = low_obs_xy[:, 0] - x
                dy = low_obs_xy[:, 1] - y
                obs_pts = int(((dx * dx + dy * dy) < (0.35 * 0.35)).sum())
            scored.append((obs_pts, -nbrs, c))

        # Prefer clearest (fewest low-obstacle points) & well-visited poses first
        scored.sort(key=lambda item: (item[0], item[1]))
        anchors: list[dict[str, Any]] = []
        for obs_pts, neg_nbrs, c in scored:
            x, y = float(c["x_m"]), float(c["y_m"])
            if all(math.hypot(x - a["x_m"], y - a["y_m"]) >= 0.80 for a in anchors):
                anchors.append(
                    {
                        "id": f"P{len(anchors) + 1}",
                        "x_m": round(x, 2),
                        "y_m": round(y, 2),
                        "room": str(c.get("room") or "living room"),
                        "density": -neg_nbrs,
                        "clearance_pts": obs_pts,
                        "last_visited_ts": 0.0,
                    }
                )
        # Optional house-specific cross-wing patrol anchors (e.g. Hallway, Bedrooms Junction, Kitchen)
        # stored in `data/patrol_extra_anchors.json` — still filtered safely by closed-door/wall checks!
        extra_path = self.data_dir / "patrol_extra_anchors.json"
        if extra_path.is_file():
            try:
                extra_raw = json.loads(extra_path.read_text(encoding="utf-8"))
                extra_list = extra_raw.get("anchors") if isinstance(extra_raw, dict) else extra_raw
                if isinstance(extra_list, list):
                    for ex in extra_list:
                        if not isinstance(ex, dict) or "x_m" not in ex or "y_m" not in ex:
                            continue
                        ex_x, ex_y = float(ex["x_m"]), float(ex["y_m"])
                        if all(math.hypot(ex_x - a["x_m"], ex_y - a["y_m"]) >= 0.70 for a in anchors):
                            anchors.append(
                                {
                                    "id": str(ex.get("id") or f"E{len(anchors) + 1}"),
                                    "x_m": round(ex_x, 2),
                                    "y_m": round(ex_y, 2),
                                    "room": str(ex.get("room") or "main hallway"),
                                    "density": 4,
                                    "clearance_pts": 0,
                                    "last_visited_ts": 0.0,
                                }
                            )
            except Exception as exc:
                logger.warning("Failed to load patrol_extra_anchors.json: %s", exc)
        return anchors

    def select_next_patrol_anchor(
        self,
        cur_x: float,
        cur_y: float,
        *,
        now: float | None = None,
        floorplan_snap: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Pick the least-recently-visited clear floor anchor (avoiding closed doors & solid walls)."""
        if not self._patrol_anchors:
            self._patrol_anchors = self._load_3d_patrol_anchors()
        if not self._patrol_anchors:
            return None
        ts = time.monotonic() if now is None else float(now)
        from beni_droid.floorplan_mapper import is_path_blocked_by_closed_door_or_wall

        candidates = []
        allowed_pool = []
        wall_blocked_ids: set[str] = set()
        via_for: dict[str, dict[str, Any]] = {}
        self._next_via = None
        for a in self._patrol_anchors:
            aid = str(a.get("id") or "")
            ax, ay = float(a["x_m"]), float(a["y_m"])
            aroom = str(a.get("room") or "")
            geo_ok, _ = self.is_point_allowed(ax, ay, aroom)
            if not geo_ok:
                continue
            allowed_pool.append(a)
            if ts < self._blocked_until.get(aid, 0.0):
                continue
            dist = math.hypot(ax - cur_x, ay - cur_y)
            step_d = min(dist, self.max_stride_m)
            sx = cur_x + ((ax - cur_x) / max(0.01, dist)) * step_d if dist > 0.05 else ax
            sy = cur_y + ((ay - cur_y) / max(0.01, dist)) * step_d if dist > 0.05 else ay
            step_ok, _ = self.is_point_allowed(sx, sy, aroom)
            if not step_ok:
                continue
            # Check wall/closed-door blocking BEFORE skipping close anchors so fallback never picks a nearby walled anchor!
            blocked_geo, _ = is_path_blocked_by_closed_door_or_wall(cur_x, cur_y, sx, sy, floorplan_snap)
            if blocked_geo:
                # No straight line (e.g. the living-room/kitchen wall): try going via another patrol point.
                via = self._find_via_anchor(cur_x, cur_y, a, ts=ts, floorplan_snap=floorplan_snap)
                if via is None:
                    self._blocked_until[aid] = ts + 90.0
                    wall_blocked_ids.add(aid)
                    continue
                via_for[aid] = via
            if dist < 0.70:
                continue
            candidates.append((self._house_u(ax, ay), dist, a))
        if not candidates:
            if not allowed_pool:
                return None
            # Only fallback to allowed anchors that are NOT wall-blocked and NOT on cooldown;
            # if every allowed route is currently wall-blocked/cooled down, hold safely (return None)!
            open_anchors = [
                a
                for a in allowed_pool
                if str(a.get("id") or "") not in wall_blocked_ids
                and ts >= self._blocked_until.get(str(a.get("id") or ""), 0.0)
                and math.hypot(float(a["x_m"]) - cur_x, float(a["y_m"]) - cur_y) >= 0.70  # never re-pick where we stand
            ]
            if not open_anchors:
                return None
            chosen = max(open_anchors, key=lambda a: math.hypot(float(a["x_m"]) - cur_x, float(a["y_m"]) - cur_y))
        else:
            # Sweep: head for the far end of the allowed area in the current direction; at the end, turn back.
            cur_u = self._house_u(cur_x, cur_y)
            ahead = [c for c in candidates if (c[0] - cur_u) * self._sweep_dir > 0.30]
            if not ahead:
                self._sweep_dir = -self._sweep_dir
                ahead = [c for c in candidates if (c[0] - cur_u) * self._sweep_dir > 0.30] or candidates
            chosen = max(ahead, key=lambda c: (c[0] * self._sweep_dir, c[1]))[2]
        self._next_via = via_for.get(str(chosen.get("id") or ""))
        chosen["last_visited_ts"] = ts
        return chosen

    def _find_via_anchor(
        self, cur_x: float, cur_y: float, target: dict[str, Any], *, ts: float, floorplan_snap: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Pick the shortest one-stop detour through another allowed patrol point with clear lines both ways."""
        from beni_droid.floorplan_mapper import is_path_blocked_by_closed_door_or_wall

        tx, ty = float(target["x_m"]), float(target["y_m"])
        best: tuple[float, dict[str, Any]] | None = None
        for v in self._patrol_anchors:
            if v is target or str(v.get("id") or "") == str(target.get("id") or ""):
                continue
            vx, vy = float(v["x_m"]), float(v["y_m"])
            if not self.is_point_allowed(vx, vy, str(v.get("room") or ""))[0]:
                continue
            if is_path_blocked_by_closed_door_or_wall(cur_x, cur_y, vx, vy, floorplan_snap)[0]:
                continue
            if is_path_blocked_by_closed_door_or_wall(vx, vy, tx, ty, floorplan_snap)[0]:
                continue
            length = math.hypot(vx - cur_x, vy - cur_y) + math.hypot(tx - vx, ty - vy)
            if best is None or length < best[0]:
                best = (length, v)
        return best[1] if best else None

    def _house_u(self, x: float, y: float) -> float:
        """Position along the long house axis (the sweep direction)."""
        ax = math.radians(float(self._geofence.get("house_axis_deg", 76.0) or 76.0))
        return x * math.cos(ax) + y * math.sin(ax)

    async def _try_system2_unstick(
        self,
        *,
        on_system2_unstick: Any,
        executor: Any,
        link: Any,
        on_relocalize: Any,
        reason: str,
        stuck_context: dict[str, Any],
        ts: float,
    ) -> dict[str, Any] | None:
        """Ask System 2 (Neon · low) for a safety-clamped recovery maneuver when System 1 gets stuck."""
        if on_system2_unstick is None:
            return None
        # Prevent runaway System-2 unstick storms (e.g. 21 Neon calls against the same sofa!)
        if self._last_system2_unstick_ts > 0.0 and (ts - self._last_system2_unstick_ts) < self.min_unstick_interval_s:
            rem = self.min_unstick_interval_s - (ts - self._last_system2_unstick_ts)
            self._last_hold_reason = f"unstick_cooldown ({rem:.0f}s)"
            return {"acted": False, "reason": "system2_unstick_cooldown"}
        if self._consecutive_unsticks >= self.max_unsticks_before_pause:
            self._last_hold_reason = "stuck_pause_for_human"
            self._last_patrol_note = f"Paused patrol after {self._consecutive_unsticks} unsticks without reaching any patrol point — waiting for clear floor"
            logger.warning("Auto-patrol: %s", self._last_patrol_note)
            self.auto_patrol_enabled = False
            self._consecutive_unsticks = 0
            return {"acted": False, "reason": "system2_max_unsticks_paused", "note": self._last_patrol_note}
        if self._consecutive_unsticks > 0 and self._consecutive_unsticks % self.max_consecutive_unsticks == 0:
            # Repeatedly stuck on the way to the same end: patrol somewhere else instead of giving up.
            blocked_id = str(stuck_context.get("last_target_id") or self._last_target_id or "")
            if blocked_id:
                self._blocked_until[blocked_id] = max(self._blocked_until.get(blocked_id, 0.0), ts + 300.0)
            self._sweep_dir = -self._sweep_dir
        self._last_system2_unstick_ts = ts
        self._consecutive_unsticks += 1
        launch_gen0 = int(getattr(executor, "_launch_gen", 0) or 0)
        pose0 = robot_motion_fingerprint(executor, link)
        # Held across the System-2 wait and the maneuver: STOP/tilt/manual drive/another executor move revoke it.
        ticket = PatrolTicket(self, executor, "patrol:system2_unstick")
        try:
            return await self._system2_unstick_with(
                ticket, on_system2_unstick=on_system2_unstick, executor=executor, link=link, on_relocalize=on_relocalize,
                reason=reason, stuck_context=stuck_context, ts=ts, launch_gen0=launch_gen0, pose0=pose0,
            )
        finally:
            ticket.close()

    async def _system2_unstick_with(
        self,
        ticket: PatrolTicket,
        *,
        on_system2_unstick: Any,
        executor: Any,
        link: Any,
        on_relocalize: Any,
        reason: str,
        stuck_context: dict[str, Any],
        ts: float,
        launch_gen0: int,
        pose0: Any,
    ) -> dict[str, Any] | None:
        def _changed_during_wait() -> bool:
            return ticket.cancelled(executor_busy_counts=True)

        # On failed advice the caller falls back to its own System-1 move (turn / new nav leg). If STOP, a hold,
        # a pickup, a patrol disable or another motion owner arrived during the wait, end this tick instead.
        try:
            advice = on_system2_unstick(reason=reason, stuck_context=stuck_context)
            if hasattr(advice, "__await__"):
                advice = await advice
        except Exception as exc:
            logger.warning("System-2 unstick callback failed: %s", exc)
            if _changed_during_wait():
                return {"acted": False, "reason": "stopped_during_system2_wait", "advice": None}
            return None
        if not isinstance(advice, dict) or not advice.get("ok"):
            if _changed_during_wait():
                return {"acted": False, "reason": "stopped_during_system2_wait", "advice": advice}
            return None

        # Revalidate STOP / safety / patrol state after awaiting System 2 so STOP never gets overridden!
        if ticket.cancelled():
            return {"acted": False, "reason": "stopped_during_system2_wait", "advice": advice}

        action = str(advice.get("action") or "turn_only").lower()
        diag = str(advice.get("diagnosis") or "")[:90]
        if action == "wait_human" or not advice.get("safe_to_execute"):
            self._last_patrol_ts = ts
            note = f"System-2 hold ({action}): {diag or 'waiting for safe clearance'}"
            self._last_patrol_note = note
            logger.info("Auto-patrol: %s", note)
            return {"acted": False, "reason": "system2_wait_human", "note": note, "advice": advice}

        backup_m = max(0.0, min(0.35, float(advice.get("backup_m") or 0.0)))
        turn_deg = max(-150.0, min(150.0, float(advice.get("turn_deg") or 0.0)))
        forward_m = max(0.0, min(0.80, float(advice.get("forward_m") or 0.0)))
        if advice.get("reroute") is True:
            # Someone is in the way with no route around: turn away and patrol somewhere else for a while.
            forward_m = 0.0
            blocked_id = str(stuck_context.get("last_target_id") or self._last_target_id or "")
            if blocked_id:
                self._blocked_until[blocked_id] = max(self._blocked_until.get(blocked_id, 0.0), ts + 300.0)
        # The drive-over exception is only valid for the view it was judged on: drop it if any other motion
        # launched while System 2 was thinking.
        drive_over = (
            advice.get("drive_over") is True
            and int(getattr(executor, "_launch_gen", 0) or 0) == launch_gen0
            and unmoved_since(pose0, robot_motion_fingerprint(executor, link))  # catches joystick motion too
        )
        raise_body = advice.get("raise_body") is True

        self._last_patrol_ts = ts
        self._system2_unstick_runs += 1
        note = f"System-2 unstick #{self._system2_unstick_runs} ({action}: back={backup_m:.2f}m turn={turn_deg:+.0f}° fwd={forward_m:.2f}m) — {diag}"
        self._last_patrol_note = note
        logger.info("Auto-patrol: %s", note)

        _cancelled = ticket.cancelled

        async def _do_unstick() -> None:
            if _cancelled():
                return
            if backup_m >= 0.08 and hasattr(executor, "_drive_move"):
                await executor._drive_move({"direction": "backward", "distance_m": backup_m, "speed": 0.36})
            if _cancelled():
                return
            if abs(turn_deg) >= 10.0 and hasattr(executor, "_drive_turn"):
                await executor._drive_turn(turn_deg)
            if _cancelled():
                return
            if forward_m >= 0.12 and hasattr(executor, "_drive_move"):
                # System 1 still owns live front-collision + geofence safety before stepping forward!
                front_blocked = False
                jpg = link.get_latest_jpeg() if hasattr(link, "get_latest_jpeg") else None
                # A deliberate System-2 drive-over targets the very item the visual reflex flags, so skip that
                # pre-check; stall, tilt and geofence guards still apply.
                if jpg and hasattr(executor, "visual_reflex") and not drive_over:
                    _, cl = executor.visual_reflex.update(jpg, commanding_motion=False)
                    front_blocked = bool(cl.valid and (cl.blocked_front or cl.front_risk >= 0.65))
                if not front_blocked and getattr(getattr(self.world_model, "ekf", None), "initialized", False):
                    proj_yaw = math.radians(float(self.world_model.pose_yaw_deg))  # pose already includes the turn above
                    px = float(self.world_model.pose_x_m) + math.cos(proj_yaw) * forward_m
                    py = float(self.world_model.pose_y_m) + math.sin(proj_yaw) * forward_m
                    geo_ok, _ = self.is_point_allowed(px, py, room=str(getattr(self.world_model, "room_type", "") or ""))
                    if not geo_ok:
                        front_blocked = True
                elif not front_blocked and self._geofence.get("enabled"):
                    front_blocked = True  # pose unknown: never walk forward blind under an active geofence
                if not front_blocked and not _cancelled():
                    await executor._drive_move(
                        {"direction": "forward", "distance_m": forward_m, "speed": 0.38, "high_clearance": raise_body},
                        drive_over=drive_over,
                    )
            if on_relocalize is not None and not _cancelled():
                res_r = on_relocalize()
                if hasattr(res_r, "__await__"):
                    await res_r

        if _cancelled() or getattr(executor, "busy", False):
            return {"acted": False, "reason": "stopped_or_preempted_before_system2_unstick", "advice": advice}
        try:
            if hasattr(executor, "run_exclusive_motion"):
                await executor.run_exclusive_motion("patrol:system2_unstick", _do_unstick)
            else:
                await _do_unstick()
            if _cancelled():
                return {"acted": False, "reason": "stopped_during_system2_unstick", "advice": advice}
            return {"acted": True, "kind": "system2_unstick", "note": note, "advice": advice}
        except Exception as exc:
            logger.warning("System-2 unstick execution failed: %s", exc)
            return {"acted": False, "reason": f"system2_unstick_exec_error:{exc}", "advice": advice}

    async def maybe_patrol_step(
        self,
        *,
        executor: Any,
        link: Any,
        tel: dict[str, Any],
        is_busy: bool,
        idle_s: float,
        recent_speech_s: float = 999.0,
        safety_hold: bool = False,
        npc_director: Any = None,
        floorplan_snap: dict[str, Any] | None = None,
        glance_min_age_s: float = 90.0,
        allow_sim: bool = False,
        on_relocalize: Any = None,
        on_system2_unstick: Any = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Dispatch the next 6-DoF safe floor patrol leg when physical Beni is standing & idle."""
        ts = time.monotonic() if now is None else float(now)
        if not self.auto_patrol_enabled:
            self._last_hold_reason = "patrol_disabled"
            return {"acted": False, "reason": "patrol_disabled"}
        if self.hold_reason:
            self._last_hold_reason = f"held ({self.hold_reason})"
            return {"acted": False, "reason": "held"}
        if safety_hold or getattr(executor, "is_picked_up_or_tilted", False):
            self._last_hold_reason = "picked_up_safety_hold"
            return {"acted": False, "reason": "picked_up_safety_hold"}
        if is_busy or not getattr(link, "connected", False) or (not allow_sim and not getattr(link, "is_physical", False)):
            self._last_hold_reason = "busy_or_offline"
            return {"acted": False, "reason": "busy_or_offline"}
        if str(tel.get("posture") or "").upper() != "BALANCING":
            self._last_hold_reason = f"not_standing ({str(tel.get('posture') or 'FOLDED').upper()})"
            return {"acted": False, "reason": "not_standing"}
        bat = tel.get("battery_soc")
        if bat is not None and int(bat) < self.patrol_min_battery_soc:
            self._last_hold_reason = f"low_battery ({bat}%)"
            return {"acted": False, "reason": "low_battery"}
        if recent_speech_s < 20.0:
            self._last_hold_reason = f"social_conversation_hold ({20.0 - recent_speech_s:.0f}s)"
            return {"acted": False, "reason": "social_conversation_hold"}
        # The motion people rule is strict (motion_core.people_translation_veto): a person of unknown distance
        # counts as close here too, so patrol holds instead of starting a leg MotionCore would refuse to drive.
        close_person = close_person_distances(tel.get("targets") or [], unknown_is_close=True)
        if close_person:
            self._last_hold_reason = f"person_very_close ({min(close_person):.2f}m)"
            return {"acted": False, "reason": "person_close_social_hold"}
        if idle_s < self.patrol_idle_min_s or (ts - self._last_patrol_ts) < self.patrol_interval_s:
            rem_idle = max(0.0, self.patrol_idle_min_s - idle_s)
            rem_int = max(0.0, self.patrol_interval_s - (ts - self._last_patrol_ts))
            self._last_hold_reason = f"interval_wait ({max(rem_idle, rem_int):.0f}s)"
            return {"acted": False, "reason": "interval_wait"}
        self._last_hold_reason = ""

        # Optional curiosity glance toward stale household LKP
        if (
            npc_director is not None
            and hasattr(executor, "quick_verify_person")
            and (self._last_glance_ts == 0.0 or (ts - self._last_glance_ts) >= 60.0)
        ):
            stale_people = npc_director.blackboard.persons_needing_glance(min_age_s=glance_min_age_s)
            if stale_people:
                target_p = stale_people[0]
                pid = str(target_p.get("person_id") or "").strip().lower()
                if pid:
                    self._last_glance_ts = ts
                    self._last_patrol_ts = ts
                    self._curiosity_glances_run += 1
                    note = f"Curiosity glance: checking if {target_p.get('display_name') or pid.title()} is still nearby"
                    self._last_patrol_note = note
                    try:
                        ver = await executor.quick_verify_person(pid)
                        return {"acted": True, "kind": "curiosity_glance", "person_id": pid, "note": note, "verification": ver}
                    except Exception as exc:
                        return {"acted": False, "reason": f"glance_error:{exc}"}

        ekf_ready = bool(getattr(getattr(self.world_model, "ekf", None), "initialized", False))
        if not ekf_ready:
            # Break blank-wall / pickup_invalidated deadlocks automatically:
            # back cleanly off any close wall, turn 70 deg toward open room/tags, and re-localize!
            if not hasattr(executor, "_drive_turn"):
                return {"acted": False, "reason": "ekf_not_ready"}
            self._last_patrol_ts = ts
            self._reloc_recovery_attempts += 1
            # Captured BEFORE any await (System-2 advice can take seconds): a STOP or a plant hold that
            # happens meanwhile must cancel the fallback turn instead of being silently adopted.
            stop_gen_rec = int(getattr(executor, "_stop_gen", 0) or 0)
            # Escalate to System 2 (Neon · low) after 2 failed System-1 relocalize turns!
            if self._reloc_recovery_attempts >= 2 and on_system2_unstick is not None:
                s2_res = await self._try_system2_unstick(
                    on_system2_unstick=on_system2_unstick,
                    executor=executor,
                    link=link,
                    on_relocalize=on_relocalize,
                    reason="system1_reloc_stuck",
                    stuck_context={"reloc_recovery_attempts": self._reloc_recovery_attempts},
                    ts=ts,
                )
                if s2_res is not None:
                    return s2_res
            note = f"Relocalize recovery scan #{self._reloc_recovery_attempts} (turning off blank wall for VLoc/ArUco lock)"
            self._last_patrol_note = note
            logger.info("Auto-patrol: %s", note)
            box = {"note": note}
            ticket = PatrolTicket(self, executor, "patrol:reloc_recovery")
            if int(getattr(executor, "_stop_gen", 0) or 0) != stop_gen_rec:
                ticket.close()  # a STOP during the System-2 advice wait cancels this fallback too
                return {"acted": False, "reason": "stopped_or_preempted_before_reloc_recovery"}
            _rec_cancelled = ticket.cancelled

            async def _do_reloc_recovery() -> None:
                # Runs as an executor-owned exclusive motion: STOP preempts it, and other motion owners
                # (navigation, manual drive, plant measurement) see the executor as busy meanwhile.
                if _rec_cancelled():
                    return
                jpg = link.get_latest_jpeg() if hasattr(link, "get_latest_jpeg") else None
                need_back = False
                front_clear = False
                if jpg and hasattr(executor, "visual_reflex"):
                    _, cl = executor.visual_reflex.update(jpg, commanding_motion=False)
                    need_back = bool(cl.valid and (cl.blocked_front or cl.front_risk >= 0.60))
                    front_clear = bool(cl.valid and not cl.blocked_front and cl.front_risk < 0.40)
                if need_back and hasattr(executor, "_drive_move"):
                    await executor._drive_move({"direction": "backward", "distance_m": 0.30, "speed": 0.38})
                    if not _rec_cancelled():
                        await executor._drive_turn(72.0)
                elif self._reloc_recovery_attempts >= 4 and front_clear and not self._geofence.get("enabled") and hasattr(executor, "_drive_move"):
                    # Already spun ~280 deg in an unmapped hallway/corner without VLoc — walk casually
                    # down the clear open lane toward mapped rooms or ArUco tags!
                    box["note"] = f"Relocalize recovery walk #{self._reloc_recovery_attempts} (stepping 0.75m down clear lane for VLoc/ArUco lock)"
                    self._last_patrol_note = box["note"]
                    await executor._drive_move({"direction": "forward", "distance_m": 0.75, "speed": 0.38})
                else:
                    await executor._drive_turn(72.0)
                if on_relocalize is not None and not _rec_cancelled():
                    res_r = on_relocalize()
                    if hasattr(res_r, "__await__"):
                        await res_r

            try:
                # Re-check right before taking ownership: run_exclusive_motion would preempt whoever owns motion now.
                if _rec_cancelled() or getattr(executor, "busy", False):
                    return {"acted": False, "reason": "stopped_or_preempted_before_reloc_recovery"}
                if hasattr(executor, "run_exclusive_motion"):
                    await executor.run_exclusive_motion("patrol:reloc_recovery", _do_reloc_recovery)
                else:
                    await _do_reloc_recovery()
                if _rec_cancelled():
                    return {"acted": False, "reason": "stopped_during_reloc_recovery"}
                return {"acted": True, "kind": "reloc_recovery_turn", "note": box["note"]}
            except Exception as exc:
                logger.warning("Relocalize recovery turn failed: %s", exc)
                return {"acted": False, "reason": f"reloc_recovery_error:{exc}"}
            finally:
                ticket.close()

        self._reloc_recovery_attempts = 0
        if not hasattr(executor, "start_map_navigation"):
            return {"acted": False, "reason": "ekf_not_ready"}

        # If the previous patrol leg hit a closed door/obstacle or timed out, cool down that anchor & pick elsewhere!
        nav_st = executor.navigation_status() if hasattr(executor, "navigation_status") else {}
        prev_nav_status = str(nav_st.get("status") or "").lower() if isinstance(nav_st, dict) else ""
        if self._last_target_id and prev_nav_status in ("blocked", "timed_out"):
            self._blocked_until[self._last_target_id] = ts + 120.0
            prev_target = self._last_target_id
            self._last_target_id = ""
            self._pending_360_spin = False
            self._consecutive_blocks += 1
            if self._consecutive_blocks >= 2 and on_system2_unstick is not None:
                s2_res = await self._try_system2_unstick(
                    on_system2_unstick=on_system2_unstick,
                    executor=executor,
                    link=link,
                    on_relocalize=on_relocalize,
                    reason=f"system1_nav_{prev_nav_status}",
                    stuck_context={
                        "consecutive_blocks": self._consecutive_blocks,
                        "last_target_id": prev_target,
                        "nav_detail": str(nav_st.get("detail") or ""),
                    },
                    ts=ts,
                )
                if s2_res is not None:
                    self._consecutive_blocks = 0
                    return s2_res
        elif prev_nav_status == "arrived":
            self._consecutive_blocks = 0
            self._consecutive_unsticks = 0

        # Step-and-spin-360° casual patrol: after arriving from a stride, spin cleanly in 4x90° pauses
        # so Beni sweeps the room for ArUco tags, people, and updated floor-plan geometry!
        if self._pending_360_spin and hasattr(executor, "_drive_turn"):
            self._pending_360_spin = False
            self._last_patrol_ts = ts
            note = "Casual 360° look-around scan (sweeping for ArUco tags & landmarks)"
            self._last_patrol_note = note
            logger.info("Auto-patrol: %s", note)
            ticket = PatrolTicket(self, executor, "patrol:spin360")

            async def _do_spin360() -> None:
                import asyncio

                for _ in range(4):
                    if ticket.cancelled():
                        break
                    await executor._drive_turn(90.0)
                    await asyncio.sleep(0.55)
                    if ticket.cancelled():
                        break
                    if on_relocalize is not None:
                        res_r = on_relocalize()
                        if hasattr(res_r, "__await__"):
                            await res_r

            try:
                if ticket.cancelled():
                    return {"acted": False, "reason": f"motion_owner_busy ({ticket.refused or 'cancelled'})"}
                if hasattr(executor, "run_exclusive_motion"):
                    await executor.run_exclusive_motion("patrol:spin360", _do_spin360)
                else:
                    await _do_spin360()
                return {"acted": True, "kind": "patrol_360_scan", "note": note}
            except Exception as exc:
                logger.warning("Patrol 360 scan failed: %s", exc)
                return {"acted": False, "reason": f"scan360_error:{exc}"}
            finally:
                ticket.close()

        cur_x = float(self.world_model.pose_x_m)
        cur_y = float(self.world_model.pose_y_m)
        anchor = self.select_next_patrol_anchor(
            cur_x,
            cur_y,
            now=ts,
            floorplan_snap=floorplan_snap,
        )
        if anchor is None:
            return {"acted": False, "reason": "no_patrol_anchors"}

        self._last_patrol_ts = ts
        self._last_target_id = str(anchor["id"])
        ax, ay = float(anchor["x_m"]), float(anchor["y_m"])
        dist_m = math.hypot(ax - cur_x, ay - cur_y)
        # Casual patrol walks a couple of steps at a time (<= max_stride_m) instead of sprinting across rooms!
        stride_m = min(dist_m, self.max_stride_m)
        step_x = round(cur_x + ((ax - cur_x) / max(0.01, dist_m)) * stride_m, 2) if dist_m > 0.1 else ax
        step_y = round(cur_y + ((ay - cur_y) / max(0.01, dist_m)) * stride_m, 2) if dist_m > 0.1 else ay
        label = f"Patrol {anchor['id']} · {anchor['room'].title()}"
        via = self._next_via if stride_m >= dist_m - 0.01 else None
        route = [via] if via is not None else []
        note = (
            f"Casual 6-DoF patrol ({stride_m:.2f}m stride) → {label} ({step_x:+.2f}m, {step_y:+.2f}m)"
            + (f" via {via['id']}" if via is not None else "")
        )
        self._patrol_steps_run += 1
        self._last_patrol_note = note
        logger.info("Auto-patrol leg #%d: %s", self._patrol_steps_run, note)

        try:
            nav_res = await executor.start_map_navigation(
                gx=step_x,
                gy=step_y,
                label=label,
                target_room=str(anchor["room"]),
                waypoints=[
                    {
                        "x_m": float(v["x_m"]),
                        "y_m": float(v["y_m"]),
                        "room_id": str(v.get("room") or anchor["room"]),
                        "kind": "patrol_via",
                        "skill": "walk",
                        "speed_scale": self.casual_speed_scale,
                        "tol_m": 0.45,
                    }
                    for v in route
                ]
                + [
                    {
                        "x_m": step_x,
                        "y_m": step_y,
                        "room_id": str(anchor["room"]),
                        "kind": "patrol",
                        "skill": "walk",
                        "speed_scale": self.casual_speed_scale,
                    }
                ],
                auto_stand=False,
                is_patrol=True,
                on_relocalize=on_relocalize,
            )
            if nav_res.get("ok"):
                # Run a 360° ArUco/room sweep every 3rd patrol leg so Beni spends most time actively moving!
                self._pending_360_spin = (self._patrol_steps_run % 3 == 0)
                return {
                    "acted": True,
                    "kind": "vloc_6dof_patrol",
                    "anchor": dict(anchor),
                    "note": note,
                    "navigation": nav_res.get("navigation"),
                }
            return {"acted": False, "reason": str(nav_res.get("error") or "nav_rejected")}
        except Exception as exc:
            logger.warning("6-DoF auto-patrol dispatch failed: %s", exc)
            return {"acted": False, "reason": f"exec_error:{exc}"}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "auto_patrol_enabled": self.auto_patrol_enabled,
                "patrol_steps_run": self._patrol_steps_run,
                "curiosity_glances_run": self._curiosity_glances_run,
                "system2_unstick_runs": self._system2_unstick_runs,
                "last_patrol_note": self._last_patrol_note,
                "last_hold_reason": self._last_hold_reason,
                "geofence": dict(self._geofence),
                "patrol_anchors": [
                    {
                        "id": a["id"],
                        "x_m": a["x_m"],
                        "y_m": a["y_m"],
                        "room": a["room"],
                        "allowed": self.is_point_allowed(float(a["x_m"]), float(a["y_m"]), str(a.get("room") or ""))[0],
                    }
                    for a in self._patrol_anchors
                ],
            }
