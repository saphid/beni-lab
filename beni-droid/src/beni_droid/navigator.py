"""Real-time 20 Hz closed-loop 6-DoF waypoint navigator (`WaypointNavigator`).

Single right-handed metric coordinate frame (Frame A: +X East, +Y North, +Z Up,
CCW yaw = atan2(vy, vx)). Runs continuous coupled pure-lx steering + ly forward
velocity on physical LZ110 while streaming parallel 6-DoF PnP VLoc fixes (~3-5 Hz)
and deduplicated 20 Hz optical-flow yaw + pre-contact visual clearance (`blocked_front`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nebi.types import RobotPostureState

from beni_droid.camera_frame import DEPTH_MAX_FRAME_AGE_S, is_fresh_frame, latest_camera_frame
from beni_droid.floorplan_mapper import is_path_blocked_by_closed_door_or_wall
from beni_droid.telemetry_fields import motion_telemetry
from beni_droid.local_planner import (
    DEFAULT_STANCE_HEIGHT,
    AdaptiveGaitController,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
)
from beni_droid.motion_core import PLANNER_DPS_PER_TURN, PLANNER_MPS_PER_LY, is_soft_floor  # noqa: F401 (re-export)
from beni_droid.sdk_protocol import NAV_FLAG_OBSTACLE_AVOIDANCE
from beni_droid.stance_height import NAV_STANCE_HEIGHT_LOG, depth_camera_height_m, executor_stance_height

logger = logging.getLogger(__name__)


def wrap_angle_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


@dataclass
class NavStepState:
    """Mutable per-run controller state for the pure `compute_nav_control_step` decision kernel."""

    wp_idx: int = 0
    pivoting: bool = False
    settle_until: float = 0.0
    hold_until: float = 0.0
    held_ly: float = 0.0
    held_turn_ccw: float = 0.0
    prev_mppi_turn_ccw: float = 0.0
    progress_ref_dist: float = 999.0
    progress_ref_ts: float = 0.0
    progress_wp_idx: int = -1
    last_wp_xy: tuple[float, float] | None = None
    # After turning away from a close obstacle, keep that side for a moment and let the planner arc along the
    # gap, instead of pivoting straight back to face the goal (and the obstacle) every other tick.
    avoid_until: float = 0.0
    avoid_dir: float = 0.0


# Stop-align-drive pivot as a yaw-rate target (deg/s, proportional to the heading error). MotionCore's plant table
# turns it into the stick each floor needs (it replaced the rug dead-zone shaping and the pivot anti-stiction boost).
PIVOT_MIN_DPS = 20.0
PIVOT_MAX_DPS = 45.0
PIVOT_GAIN_PER_S = 0.5


def pivot_omega_dps(err_deg: float) -> float:
    """Signed in-place pivot rate (+ = CCW/left) for a heading error."""
    mag = max(PIVOT_MIN_DPS, min(PIVOT_MAX_DPS, PIVOT_GAIN_PER_S * abs(err_deg)))
    return mag if err_deg > 0 else -mag


FLIGHT_LOG_VERSION = 2


def flight_log_record(
    *,
    elapsed_s: float,
    wp_idx: int,
    pose: tuple[float, float, float],
    err_deg: float,
    plan: tuple[float, float],
    sent: dict[str, Any] | None,
    telemetry: Any,
    phase: str,
    vis_flow: float,
    depth: Any,
    vloc: Any,
    motion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One per-tick flight-log line.

    `ly`/`turn` are the planner's command (kept for comparison with v1 logs); `sent` is what MotionCore
    last wrote, in wire axes (`ly`, `lx`, `rx`, plus `height`). `vel`/`odom`/`sport_mode` are the trusted
    on-robot motion signals at the same tick. `motion` (MotionCore's last frame) adds the physical target
    (`target.v` m/s, `target.omega` deg/s), the slewed command, the chosen `stick`, the `lease` owner,
    the plant `surface` and any `clamps` (speed cap, people, geofence, deadman...).
    """
    tel = motion_telemetry(telemetry)
    x, y, yaw = pose
    return {
        "v": FLIGHT_LOG_VERSION,
        "t": round(time.time(), 3),
        "el": round(elapsed_s, 2),
        "wp": wp_idx,
        "x": round(x, 3),
        "y": round(y, 3),
        "yaw": round(yaw, 1),
        "err": round(err_deg, 1),
        "ly": plan[0],
        "turn": plan[1],
        "sent": {
            k: (round(float(v), 3) if isinstance(v, int | float) and not isinstance(v, bool) and k != "seq" else v)
            for k, v in (sent or {}).items()
        },
        "vel": tel["velocity_mps"],
        "odom": tel["session_odom_m"],
        "sport_mode": tel["sport_mode"],
        "phase": phase,
        "flow": round(vis_flow, 2),
        "d_front": round(depth.min_front_m, 2) if depth else None,
        "d_src": depth.source if depth else None,
        "vloc": vloc,
        **(motion or {}),
    }


@dataclass
class NavStepOutput:
    """Deterministic control decision returned by `compute_nav_control_step`."""

    cmd_ly: float = 0.0
    cmd_turn_ccw: float = 0.0  # +CCW left; caller applies `-cmd_turn_ccw * yaw_sign`
    phase: str = "driving"
    detail: str = ""
    arrived: bool = False
    abort_reason: str = ""
    wp_advanced: bool = False
    mppi_preview: list[tuple[float, float]] = field(default_factory=list)
    depth_used: DepthTraversabilitySnapshot | None = None

    @property
    def v_mps(self) -> float:
        return self.cmd_ly * PLANNER_MPS_PER_LY

    @property
    def omega_dps(self) -> float:
        """+ = CCW/left (MotionCore convention)."""
        return self.cmd_turn_ccw * PLANNER_DPS_PER_TURN


def resolve_effective_depth(
    latest_depth: DepthTraversabilitySnapshot | None,
    latest_depth_yaw: float,
    cur_yaw: float,
    now: float,
) -> DepthTraversabilitySnapshot | None:
    """Return fresh live depth, or yaw-rotated last scan (<=2.5s, <=40 deg); NEVER fake open 3.0m!"""
    if latest_depth is None or not latest_depth.valid:
        return None
    age = now - float(latest_depth.ts)
    dyaw = wrap_angle_deg(float(cur_yaw) - float(latest_depth_yaw))
    if age <= 0.85 and abs(dyaw) <= 18.0:
        return latest_depth
    if age <= 2.50 and abs(dyaw) <= 40.0:
        return latest_depth.rotated_by_yaw_delta(dyaw)
    return None


# A depth reply older than this (capture to reply), or after more rotation than this during inference, describes a
# view Beni has left: a valid one is dropped. An invalid one still counts (see `apply_depth_reply`).
DEPTH_REPLY_MAX_AGE_S = 0.65
DEPTH_REPLY_MAX_ROTATION_DEG = 20.0


def depth_reply_snapshot(reply: Any, cap_ts: float) -> DepthTraversabilitySnapshot:
    """One `on_depth_scan` result as a snapshot stamped at its capture time. Anything that is not an accepted scan
    (a rejected or malformed dict, `None`, an unexpected type) is an invalid snapshot. Never raises."""
    if isinstance(reply, DepthTraversabilitySnapshot):
        reply.ts = cap_ts
        return reply
    if isinstance(reply, dict):
        try:
            return DepthTraversabilitySnapshot.from_api_dict(reply, now=cap_ts)
        except Exception as exc:  # from_api_dict never raises; belt and braces
            return DepthTraversabilitySnapshot(ts=cap_ts, valid=False, source=f"rejected:{type(exc).__name__}")
    return DepthTraversabilitySnapshot(ts=cap_ts, valid=False, source=f"no_reply:{type(reply).__name__}")


def apply_depth_reply(
    latest: DepthTraversabilitySnapshot,
    latest_yaw: float,
    snap: DepthTraversabilitySnapshot,
    *,
    cap_yaw: float,
    in_time: bool,
) -> tuple[DepthTraversabilitySnapshot, float, bool]:
    """Fold one depth reply into the navigator's held scan. Returns (latest, latest_yaw, use_scan); `use_scan` means
    `snap` is the new held scan and may stamp obstacle memory.

    - A valid reply replaces the held scan only if it came back in time (`in_time`: <= DEPTH_REPLY_MAX_AGE_S after
      capture and <= DEPTH_REPLY_MAX_ROTATION_DEG of rotation since). A late valid reply is dropped; the held scan
      keeps its normal age limits in `resolve_effective_depth`.
    - An invalid reply (rejected, blind, unreachable, or the request raised) captured after the held scan says there is
      no usable depth now, late or not: it replaces the held scan, so the next control step has no depth and holds
      (`waiting_depth`) when depth is required. It keeps its `source` for diagnostics.
    """
    if snap.valid:
        if not in_time:
            return latest, latest_yaw, False
        return snap, cap_yaw, True
    if float(snap.ts) > float(latest.ts):
        return snap, cap_yaw, False
    return latest, latest_yaw, False


def has_fresh_contact(obstacle_memory: LocalObstacleMemory | None, now: float) -> bool:
    """True if the memory holds a fresh (hard) physical contact: the cells the planner checks on the swept path."""
    if obstacle_memory is None:
        return False
    _, _, hard = obstacle_memory.active_points_with_flags(now=now)
    return bool(hard.any())


def compute_nav_control_step(
    *,
    state: NavStepState,
    planner: MPPIGridPlanner,
    cur_x: float,
    cur_y: float,
    cur_yaw: float,
    nav_waypoints: list[dict[str, Any]],
    label: str,
    now: float,
    latest_depth: DepthTraversabilitySnapshot | None = None,
    latest_depth_yaw: float = 0.0,
    require_depth: bool = False,
    obstacle_memory: LocalObstacleMemory | None = None,
    geofence_fn: Callable[[float, float, str], tuple[bool, str]] | None = None,
    nav_room: str = "",
    floorplan_snap: dict[str, Any] | None = None,
    prefer_curved_arc: bool = False,
    diagonal_bias_deg: float = 0.0,
    hard_stop_front: bool = False,
    escape_dir_hint: str = "",
    gait_tier: int = 0,
    gait_height: float = DEFAULT_STANCE_HEIGHT,
    progress_timeout_s: float = 8.0,
) -> NavStepOutput:
    """Pure, testable stop-align-drive + committed calm MPPI control step."""
    if not nav_waypoints or state.wp_idx >= len(nav_waypoints):
        return NavStepOutput(arrived=True, phase="arrived", detail=f"Arrived at {label}")

    gx = float(nav_waypoints[-1]["x_m"])
    gy = float(nav_waypoints[-1]["y_m"])
    final_dist = math.hypot(gx - cur_x, gy - cur_y)
    final_tol = float(nav_waypoints[-1].get("tol_m") or 0.28)
    if state.wp_idx == len(nav_waypoints) - 1 and final_dist <= final_tol:
        return NavStepOutput(arrived=True, phase="arrived", detail=f"Arrived at {label}")

    wp = nav_waypoints[state.wp_idx]
    wx, wy = float(wp["x_m"]), float(wp["y_m"])
    is_last = state.wp_idx == len(nav_waypoints) - 1
    wp_tol = float(wp.get("tol_m") or (0.28 if is_last else 0.25))
    wp_dist = math.hypot(wx - cur_x, wy - cur_y)

    # Check passed-the-plane for gate waypoints ONLY when the next segment is wall-free!
    passed_gate = False
    if not is_last and state.last_wp_xy is not None:
        sx, sy = state.last_wp_xy
        seg_dx, seg_dy = wx - sx, wy - sy
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len >= 0.30:
            along = ((cur_x - sx) * seg_dx + (cur_y - sy) * seg_dy) / seg_len
            lat = abs(((cur_x - sx) * (-seg_dy) + (cur_y - sy) * seg_dx) / seg_len)
            if along >= seg_len - 0.05 and lat <= 0.32:
                passed_gate = True

    if wp_dist <= wp_tol or passed_gate:
        if is_last:
            return NavStepOutput(arrived=True, phase="arrived", detail=f"Arrived at {label}")
        nxt_wp = nav_waypoints[state.wp_idx + 1]
        wall_blk, _ = is_path_blocked_by_closed_door_or_wall(
            cur_x, cur_y, float(nxt_wp["x_m"]), float(nxt_wp["y_m"]), floorplan_snap
        )
        if not wall_blk or wp_dist <= 0.18:
            state.last_wp_xy = (wx, wy)
            state.wp_idx += 1
            state.pivoting = False
            state.settle_until = now + 0.35
            state.hold_until = 0.0
            state.progress_wp_idx = state.wp_idx
            state.progress_ref_dist = math.hypot(float(nxt_wp["x_m"]) - cur_x, float(nxt_wp["y_m"]) - cur_y)
            state.progress_ref_ts = now
            return NavStepOutput(
                cmd_ly=0.0,
                cmd_turn_ccw=0.0,
                phase="settling",
                detail=f"Reached waypoint {state.wp_idx}/{len(nav_waypoints)} — settling & aligning",
                wp_advanced=True,
            )

    # Initialize / update 8-second anti-dither progress watchdog
    if state.progress_wp_idx != state.wp_idx or state.progress_ref_ts <= 0.0:
        state.progress_wp_idx = state.wp_idx
        state.progress_ref_dist = wp_dist
        state.progress_ref_ts = now
    elif wp_dist <= state.progress_ref_dist - 0.20:
        state.progress_ref_dist = wp_dist
        state.progress_ref_ts = now

    desired_yaw = math.degrees(math.atan2(wy - cur_y, wx - cur_x))
    err_deg = wrap_angle_deg(desired_yaw - cur_yaw)
    eff_depth = resolve_effective_depth(latest_depth, latest_depth_yaw, cur_yaw, now)

    if now < state.settle_until:
        return NavStepOutput(
            cmd_ly=0.0,
            cmd_turn_ccw=0.0,
            phase="settling",
            detail=f"Settling for crisp pose/depth lock ({wp_dist:.2f}m to wp)",
            depth_used=eff_depth,
        )

    if not state.pivoting and (now - state.progress_ref_ts) >= progress_timeout_s:
        return NavStepOutput(
            cmd_ly=0.0,
            cmd_turn_ccw=0.0,
            phase="blocked",
            abort_reason=f"No progress (<0.20m in {progress_timeout_s:.0f}s) toward {label} ({final_dist:.2f}m left) — stopping calmly",
            detail=f"No progress in {progress_timeout_s:.0f}s",
            depth_used=eff_depth,
        )

    # Stop-Align-Drive pivot hysteresis: enter > 35 deg, exit <= 10 deg (|turn| <= 0.50 so VLoc keeps up!)
    if state.pivoting:
        if abs(err_deg) <= 10.0:
            state.pivoting = False
            state.settle_until = now + 0.35
            state.hold_until = 0.0
            state.progress_ref_ts = now
            state.progress_ref_dist = wp_dist
            return NavStepOutput(
                cmd_ly=0.0,
                cmd_turn_ccw=0.0,
                phase="settling",
                detail=f"Aligned ({err_deg:+.0f}°) — settling before driving ({final_dist:.2f}m left)",
                depth_used=eff_depth,
            )
    elif abs(err_deg) > (120.0 if now < state.avoid_until else 35.0):
        state.pivoting = True
        state.hold_until = 0.0

    if state.pivoting:
        omega = pivot_omega_dps(err_deg)
        turn_ccw = round(omega / PLANNER_DPS_PER_TURN, 4)
        state.prev_mppi_turn_ccw = turn_ccw
        return NavStepOutput(
            cmd_ly=0.0,
            cmd_turn_ccw=turn_ccw,
            phase="turning",
            detail=f"Aligning {'left' if err_deg > 0 else 'right'} {err_deg:+.0f}° ({abs(omega):.0f}°/s, {final_dist:.2f}m left)",
            depth_used=eff_depth,
        )

    # Depth-dropout guard: NEVER drive forward blind if depth is expected and missing/stale!
    if require_depth and eff_depth is None:
        state.hold_until = 0.0
        return NavStepOutput(
            cmd_ly=0.0,
            cmd_turn_ccw=0.0,
            phase="waiting_depth",
            detail=f"Holding neutral waiting for fresh depth scan ({final_dist:.2f}m left)",
            depth_used=None,
        )

    # Only hard-halt for an actual wall across the front; if a clear >=0.65m side gap exists,
    # let calm MPPI arc smoothly around the corner instead of spinning in place and bouncing back!
    depth_close_blocked = bool(
        eff_depth is not None
        and not eff_depth.climbable_front
        and (
            eff_depth.min_front_m < 0.25
            or (eff_depth.min_front_m < 0.34 and eff_depth.best_gap_clearance_m < 0.65)
        )
    )
    if hard_stop_front or depth_close_blocked:
        state.hold_until = 0.0
        if now < state.avoid_until and state.avoid_dir != 0.0:
            turn_ccw = 0.42 * state.avoid_dir
        elif escape_dir_hint == "left":
            turn_ccw = 0.42
        elif escape_dir_hint == "right":
            turn_ccw = -0.42
        else:
            gap_deg = float(eff_depth.best_gap_deg) if eff_depth is not None else err_deg
            turn_ccw = 0.42 if gap_deg >= 0.0 else -0.42
        state.avoid_dir = 1.0 if turn_ccw > 0 else -1.0
        state.avoid_until = now + 1.8
        return NavStepOutput(
            cmd_ly=0.0,
            cmd_turn_ccw=turn_ccw,
            phase="avoiding",
            detail=(
                f"Close obstacle ({eff_depth.min_front_m:.2f}m) — turning gently {'left' if turn_ccw > 0 else 'right'}"
                if eff_depth
                else "Obstacle ahead — turning gently"
            ),
            depth_used=eff_depth,
        )

    # Command commitment: hold current MPPI (ly, turn) for >= 0.40 s unless blocked or misaligned. Not next to a fresh
    # contact: the planner checks contacts on the swept path from the pose it planned at, and 0.40 s of cruise can
    # carry Beni into a contact's escape zone (creep only, never closer), so replan from the current pose instead.
    if now < state.hold_until and state.held_ly > 0.05 and has_fresh_contact(obstacle_memory, now):
        state.hold_until = 0.0
    if now < state.hold_until and state.held_ly > 0.05:
        return NavStepOutput(
            cmd_ly=state.held_ly,
            cmd_turn_ccw=state.held_turn_ccw,
            phase="driving",
            detail=f"Committed arc ly={state.held_ly:+.2f} turn={state.held_turn_ccw:+.2f} · T{gait_tier} h={gait_height:.2f} ({final_dist:.2f}m left)",
            depth_used=eff_depth,
        )

    speed_scale = max(0.55, min(1.0, float(wp.get("speed_scale", 1.0) or 1.0)))
    if wp_dist < 0.65:
        speed_scale = min(speed_scale, 0.72)

    mppi_dec = planner.plan(
        cur_x=cur_x,
        cur_y=cur_y,
        cur_yaw_deg=cur_yaw,
        goal_x=wx,
        goal_y=wy,
        speed_scale=speed_scale,
        prev_turn_ccw=state.prev_mppi_turn_ccw,
        depth_snap=eff_depth,
        obstacle_memory=obstacle_memory,
        geofence_fn=geofence_fn,
        target_room=nav_room,
        floorplan_snap=floorplan_snap,
        prefer_curved_arc=prefer_curved_arc,
        diagonal_bias_deg=diagonal_bias_deg,
        now=now,
    )
    if mppi_dec.blocked and abs(mppi_dec.cmd_ly) < 0.01 and abs(mppi_dec.cmd_turn) < 0.01:
        return NavStepOutput(
            cmd_ly=0.0,
            cmd_turn_ccw=0.0,
            phase="blocked",
            abort_reason=mppi_dec.detail or f"All safe routes to {label} blocked or geofenced",
            detail=mppi_dec.detail,
            depth_used=eff_depth,
        )

    cmd_ly = max(0.0, float(mppi_dec.cmd_ly))
    cmd_turn_ccw = max(-0.45, min(0.45, float(mppi_dec.cmd_turn)))
    state.prev_mppi_turn_ccw = cmd_turn_ccw
    state.held_ly = round(cmd_ly, 3)
    state.held_turn_ccw = round(cmd_turn_ccw, 3)
    state.hold_until = now + 0.40
    phase = "avoiding" if mppi_dec.blocked else ("climbing" if gait_tier >= 2 else ("driving" if cmd_ly >= 0.10 else "turning"))
    detail = f"{mppi_dec.detail} · T{gait_tier} h={gait_height:.2f} ({final_dist:.2f}m left)"
    return NavStepOutput(
        cmd_ly=state.held_ly,
        cmd_turn_ccw=state.held_turn_ccw,
        phase=phase,
        detail=detail,
        mppi_preview=mppi_dec.path_preview_xy,
        depth_used=eff_depth,
    )


class WaypointNavigator:
    """Closed-loop real-time 6-DoF waypoint driver with 2.5D MPPI planning & adaptive rug gait."""

    def __init__(self, executor: Any) -> None:
        self.executor = executor
        self._pose_trail: deque[dict[str, Any]] = deque(maxlen=100)
        self._events: deque[dict[str, Any]] = deque(maxlen=10)
        self.is_pivoting: bool = False
        self.planner = MPPIGridPlanner()
        self.gait = AdaptiveGaitController()
        self.state: dict[str, Any] = {
            "active": False,
            "status": "idle",
            "phase": "idle",
            "label": "",
            "is_patrol": False,
            "goal_x_m": None,
            "goal_y_m": None,
            "goal_room": "",
            "waypoints": [],
            "current_wp_idx": 0,
            "dist_remaining_m": 0.0,
            "err_deg": 0.0,
            "cmd_ly": 0.0,
            "cmd_turn": 0.0,
            "vloc_fixes": 0,
            "vloc_hz": 0.0,
            "eta_s": 0.0,
            "elapsed_s": 0.0,
            "warnings": [],
            "detail": "",
            "gait": {"tier": 0, "mode": "normal", "height": round(DEFAULT_STANCE_HEIGHT, 2), "speed_gear": "standard", "slip_ratio": 0.0},
            "depth": {"valid": False, "source": "none", "min_front_m": 3.0, "climbable_front": False},
            "mppi_path": [],
            "clutter_memory_count": 0,
            "updated_ts": 0.0,
        }

    def push_event(self, phase: str, text: str) -> None:
        """Record a concise human-readable navigation decision for live UI transparency."""
        now = round(time.time(), 2)
        ph = str(phase or "info")
        msg = str(text or "").strip()
        if not msg:
            return
        if self._events:
            last = self._events[-1]
            if last.get("phase") == ph and last.get("text") == msg and (now - float(last.get("ts", 0.0))) < 1.2:
                return
        self._events.append({"ts": now, "phase": ph, "text": msg})

    def record_pose_sample(self, *, room: str, x_m: float, y_m: float, yaw_deg: float) -> None:
        """Append to live breadcrumb trail whenever Beni moves >= 0.08 m (or first fix)."""
        now = time.time()
        if self._pose_trail:
            last = self._pose_trail[-1]
            if (
                last.get("room") == room
                and math.hypot(float(x_m) - float(last.get("x_m", 0.0)), float(y_m) - float(last.get("y_m", 0.0))) < 0.08
            ):
                return
        self._pose_trail.append(
            {
                "room": str(room or "living room"),
                "x_m": round(float(x_m), 2),
                "y_m": round(float(y_m), 2),
                "yaw_deg": round(float(yaw_deg), 1),
                "ts": round(now, 2),
            }
        )

    def status(self) -> dict[str, Any]:
        return {
            **self.state,
            "waypoints": list(self.state.get("waypoints") or []),
            "warnings": list(self.state.get("warnings") or []),
            "events": list(self._events),
            "trail": list(self._pose_trail),
        }

    def mark_cancelled(self, detail: str = "Navigation cancelled") -> None:
        if self.state.get("active"):
            self.push_event("cancelled", detail)
            self.state.update(
                {
                    "active": False,
                    "status": "cancelled",
                    "phase": "cancelled",
                    "cmd_ly": 0.0,
                    "cmd_turn": 0.0,
                    "detail": detail,
                    "updated_ts": round(time.time(), 2),
                }
            )

    async def navigate_to_xy(
        self,
        gx: float,
        gy: float,
        *,
        label: str,
        waypoints: list[dict[str, Any]] | None = None,
        target_room: str = "",
        warnings: list[str] | None = None,
        auto_stand: bool = False,
        is_patrol: bool = False,
        on_relocalize: Callable[[], Any] | None = None,
    ) -> None:
        """Run real-time 20 Hz closed-loop 6-DoF navigation on physical LZ110 or simulator."""
        ex = self.executor
        assert ex.link.client is not None
        client = ex.link.client
        use_visual = ex._visual_guard_active()
        if use_visual:
            ex.visual_reflex.reset(ex.link.get_latest_jpeg())

        start_x, start_y, _, is_vio = ex._live_pose()
        is_physical = bool(getattr(ex.link, "is_physical", False))
        if is_physical and not is_vio and not getattr(getattr(ex.world_model, "ekf", None), "initialized", False):
            msg = f"Cannot navigate to {label}: waiting for 6-DoF VLoc pose lock"
            self.push_event("blocked", msg)
            self.state.update(
                {
                    "active": False,
                    "status": "blocked",
                    "phase": "blocked",
                    "detail": msg,
                    "updated_ts": round(time.time(), 2),
                }
            )
            await ex._emit_event({"type": "action_blocked", "cmd": "go_to", "reason": "pose_unavailable", "detail": msg})
            await ex._emit_event({"type": "nav_updated", "navigation": self.status()})
            return

        nav_waypoints: list[dict[str, Any]] = [dict(w) for w in (waypoints or [])]
        if not nav_waypoints or math.hypot(float(nav_waypoints[-1]["x_m"]) - gx, float(nav_waypoints[-1]["y_m"]) - gy) > 0.15:
            nav_waypoints.append({"x_m": gx, "y_m": gy, "surface": "goal", "skill": "walk", "speed_scale": 1.0})

        already_standing = int(getattr(client.telemetry, "robot_state", 0) or 0) == int(RobotPostureState.BALANCING)
        need_stand = bool(auto_stand and not already_standing)
        init_dist = math.hypot(gx - start_x, gy - start_y)
        self.push_event("starting", f"{'Patrol' if is_patrol else 'Target'}: {label} ({init_dist:.2f} m away)")
        self.state.update(
            {
                "active": True,
                "status": "standing" if need_stand else "navigating",
                "phase": "standing" if need_stand else "starting",
                "label": label,
                "is_patrol": bool(is_patrol),
                "goal_x_m": round(float(gx), 2),
                "goal_y_m": round(float(gy), 2),
                "goal_room": str(target_room or ""),
                "waypoints": list(nav_waypoints),
                "current_wp_idx": 0,
                "dist_remaining_m": round(init_dist, 2),
                "err_deg": 0.0,
                "cmd_ly": 0.0,
                "cmd_turn": 0.0,
                "vloc_fixes": 0,
                "vloc_hz": 0.0,
                "eta_s": round(init_dist / 0.45, 1),
                "elapsed_s": 0.0,
                "warnings": list(warnings or []),
                "detail": (
                    f"Standing up before heading to {label}…"
                    if need_stand
                    else f"Locking on {label} ({init_dist:.2f} m away)"
                ),
                "updated_ts": round(time.time(), 2),
            }
        )
        try:
            await ex._emit_event({"type": "nav_updated", "navigation": self.status()})

            if need_stand:
                self.push_event("standing", "Standing up from folded posture")
                stood = await ex._ensure_standing()
                if not stood:
                    self.push_event("blocked", "Could not stand up to start navigation")
                    self.state.update(
                        {
                            "active": False,
                            "status": "blocked",
                            "phase": "blocked",
                            "detail": "Could not stand up to start navigation",
                            "updated_ts": round(time.time(), 2),
                        }
                    )
                    ex._fire_beep_async("negative", subtitle="Can't stand up right now!", expression="no")
                    await ex._emit_event({"type": "nav_updated", "navigation": self.status()})
                    return
                self.state.update({"status": "navigating", "phase": "starting", "updated_ts": round(time.time(), 2)})
                await ex._emit_event({"type": "nav_updated", "navigation": self.status()})
        except BaseException:
            self.mark_cancelled(f"Cancelled route to {label}")
            raise

        if not is_patrol:
            ex._fire_beep_async("affirmative", subtitle=f"Going to {label}!", expression="yes")

        arrived = False
        tilted_abort = False
        cam_invalid = False
        blocked_reason = ""
        wp_idx = 0
        t_start = time.monotonic()
        total_path_dist = 0.0
        ppx, ppy = start_x, start_y
        for nwp in nav_waypoints:
            total_path_dist += math.hypot(float(nwp["x_m"]) - ppx, float(nwp["y_m"]) - ppy)
            ppx, ppy = float(nwp["x_m"]), float(nwp["y_m"])
        max_nav_s = max(18.0, min(75.0, 12.0 + max(init_dist, total_path_dist) * 8.0 + len(nav_waypoints) * 5.0))

        vloc_fixes = 0
        vloc_stop = asyncio.Event()
        pivoting_in_place = False
        obs_mem: LocalObstacleMemory | None = getattr(ex, "obstacle_memory", None)
        on_depth_scan = getattr(ex, "_on_depth_scan", None)
        # Enforce active geofence across ALL autonomous/map navigation legs (not only patrol!)
        geofence_fn = getattr(ex, "_geofence_fn", None)
        floorplan_provider = getattr(ex, "_floorplan_provider", None)
        latest_depth: DepthTraversabilitySnapshot = DepthTraversabilitySnapshot()
        latest_depth_yaw: float = float(ex._live_pose()[2])
        nav_room: str = str(target_room or getattr(ex.world_model, "room_type", "") or "")
        self.gait.reset(x_m=start_x, y_m=start_y, yaw_deg=latest_depth_yaw, now=t_start)
        step_state = NavStepState(wp_idx=0, last_wp_xy=(start_x, start_y))
        last_vloc_log: dict[str, Any] | None = None

        # Per-tick JSONL flight recorder (`data/nav_logs/nav_<ts>.jsonl`) for offline replay & plant sysid
        flight_log_fp: Any = None
        if is_physical or bool(getattr(getattr(ex, "config", None), "flight_log_sim", False)):
            try:
                log_dir = Path(getattr(getattr(ex, "config", None), "data_dir", Path("data"))) / "nav_logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                flight_log_fp = (log_dir / f"nav_{int(time.time())}.jsonl").open("a", encoding="utf-8")
            except Exception:
                flight_log_fp = None

        async def _vloc_stream() -> None:
            nonlocal vloc_fixes, last_vloc_log
            last_vloc_jpg: bytes | None = None
            while not vloc_stop.is_set():
                if on_relocalize is not None:
                    cur_jpg = ex.link.get_latest_jpeg() if hasattr(ex.link, "get_latest_jpeg") else None
                    if cur_jpg is None or cur_jpg is not last_vloc_jpg:
                        last_vloc_jpg = cur_jpg
                        with contextlib.suppress(Exception):
                            res = on_relocalize()
                            if asyncio.iscoroutine(res):
                                res = await res
                            if isinstance(res, dict):
                                last_vloc_log = {
                                    "localized": bool(res.get("localized") or res.get("matched")),
                                    "x_m": res.get("x_m"),
                                    "y_m": res.get("y_m"),
                                    "yaw_deg": res.get("yaw_deg"),
                                    "inliers": res.get("inliers"),
                                    "ekf": res.get("ekf"),
                                }
                                if res.get("localized") or res.get("matched"):
                                    vloc_fixes += 1
                try:
                    await asyncio.wait_for(vloc_stop.wait(), timeout=0.10)
                except asyncio.TimeoutError:
                    pass

        async def _depth_stream() -> None:
            nonlocal latest_depth, latest_depth_yaw
            last_depth_jpg: bytes | None = None
            while not vloc_stop.is_set():
                if on_depth_scan is not None:
                    # The frame and the time it was made, as one pair: `cap_ts` dates these exact bytes, never the read.
                    cur_jpg, made_ts = latest_camera_frame(ex.link)
                    if cur_jpg is None or made_ts is None or not is_fresh_frame(made_ts, max_age_s=DEPTH_MAX_FRAME_AGE_S):
                        # No fresh frame (none yet, or the video froze on an old one): no request, nothing stamped,
                        # and "no usable depth now" replaces an older held scan, so a required-depth leg holds
                        # (`waiting_depth`). The identity de-dup below is not a freshness check.
                        no_frame = DepthTraversabilitySnapshot(ts=time.monotonic(), valid=False,
                                                               source="no_frame" if cur_jpg is None else "stale_frame")
                        try:
                            now_yaw = float(ex._live_pose()[2])
                        except Exception:
                            now_yaw = latest_depth_yaw
                        latest_depth, latest_depth_yaw, _ = apply_depth_reply(
                            latest_depth, latest_depth_yaw, no_frame, cap_yaw=now_yaw, in_time=False)
                    elif cur_jpg is not last_depth_jpg:
                        last_depth_jpg = cur_jpg
                        # Snapshot pose, pitch, and stance-calibrated camera height BEFORE inference!
                        cap_ts = float(made_ts)
                        cap_x, cap_y, cap_yaw, _ = ex._live_pose()
                        body_p = float(getattr(client.telemetry, "pitch_deg", 0.0) or 0.0)
                        # Beni's LZ110 camera is physically mounted ~+11 deg pitched upward relative to chassis level
                        # (verified via 6-DoF VLoc PnP pitch=+10.4..+12.6 deg on flat floors). Firmware gimbal_pitch_deg
                        # is an uncalibrated shaft angle that drifts (-102..+79 deg), so use body IMU + mount pitch!
                        pitch_d = max(-10.0, min(25.0, body_p + 11.0))
                        # Stance from MotionCore (the only body-height writer), not the active_cmd[2] mirror that
                        # stop paths reset to 16/31 between ticks. LZ110 camera ~0.18 m (0.0) .. 0.30 m (0.95).
                        stance_h, stance_src = executor_stance_height(ex)
                        cap_cam_h = depth_camera_height_m(stance_h)
                        with contextlib.suppress(Exception):  # diagnostics only, <= once a minute
                            NAV_STANCE_HEIGHT_LOG.maybe_log(core=getattr(ex, "motion_core", None), used=stance_h,
                                                            source=stance_src, cam_height_m=cap_cam_h)
                        res_d: Any
                        try:
                            try:
                                res_d = on_depth_scan(cur_jpg, pitch_d, cap_cam_h)
                            except TypeError:
                                res_d = on_depth_scan(cur_jpg, pitch_d)
                            if asyncio.iscoroutine(res_d):
                                res_d = await res_d
                        except Exception as exc:  # a failed request is evidence of no depth: same as a rejected scan
                            res_d = DepthTraversabilitySnapshot(valid=False, source=f"error:{type(exc).__name__}")
                        snap_d = depth_reply_snapshot(res_d, cap_ts)
                        try:  # a valid reply counts only if it is still about the current view
                            now_yaw = float(ex._live_pose()[2])
                            in_time = ((time.monotonic() - cap_ts) <= DEPTH_REPLY_MAX_AGE_S
                                       and abs(wrap_angle_deg(now_yaw - cap_yaw)) <= DEPTH_REPLY_MAX_ROTATION_DEG)
                        except Exception:
                            in_time = False
                        latest_depth, latest_depth_yaw, use_scan = apply_depth_reply(
                            latest_depth, latest_depth_yaw, snap_d, cap_yaw=cap_yaw, in_time=in_time)
                        if use_scan and obs_mem is not None:
                            with contextlib.suppress(Exception):
                                obs_mem.stamp_depth_frame(cap_x, cap_y, cap_yaw, snap_d, now=cap_ts)
                try:
                    await asyncio.wait_for(vloc_stop.wait(), timeout=0.14)
                except asyncio.TimeoutError:
                    pass

        vloc_task: asyncio.Task[None] | None = None
        if is_physical and not is_vio and on_relocalize is not None:
            vloc_task = asyncio.create_task(_vloc_stream(), name="rt-vloc-stream")
        depth_task: asyncio.Task[None] | None = None
        if on_depth_scan is not None:
            depth_task = asyncio.create_task(_depth_stream(), name="rt-depth-stream")

        last_emit_ts = 0.0
        last_phase = ""
        last_vis_ts = 0.0
        last_vis_jpg: bytes | None = None
        last_vis_flow = 0.0
        clearance_blocked = False
        clearance_side = ""
        last_tick_ts = t_start
        applied_gear = "standard"
        applied_nav_flag = NAV_FLAG_OBSTACLE_AVOIDANCE
        gear_token: Any = None  # the latest gear/nav token (restore is a compare-and-swap on it)
        gear_orig: dict[str, Any] = {}  # the bits this navigation replaced first
        applied_height: float | None = None
        mppi_preview: list[tuple[float, float]] = []

        # MotionCore lease for the whole leg: STOP, tilt or a manual takeover revoke it and end the leg.
        core = ex.motion_core
        lease = None
        lease_why = ""
        if hasattr(ex, "_motion_lease"):
            lease = ex._motion_lease("patrol" if is_patrol else "nav")
            lease_why = "" if lease is not None else core.owner_reason() or "motion lease refused"
        try:
            if lease is None:
                blocked_reason = f"Cannot drive to {label}: {lease_why}"
                self.push_event("blocked", blocked_reason)
            while lease is not None and wp_idx < len(nav_waypoints) and (time.monotonic() - t_start) < max_nav_s:
                now = time.monotonic()
                dt = max(0.02, min(0.20, now - last_tick_ts))
                last_tick_ts = now

                if ex._check_live_tilt(client):
                    tilted_abort = True
                    break

                # Deduplicated 20 Hz optical-flow yaw + pre-contact visual clearance (`blocked_front`!)
                vis_stalled_s = float(ex.visual_reflex.stalled_s) if use_visual else 0.0
                if use_visual and (now - last_vis_ts) >= 0.05:
                    cur_jpg = ex.link.get_latest_jpeg()
                    if cur_jpg is None:
                        cam_invalid = True
                        blocked_reason = f"Camera unavailable during navigation to {label}."
                        self.push_event("blocked", blocked_reason)
                        await ex._emit_event({"type": "action_blocked", "cmd": "go_to", "reason": "camera_unavailable", "detail": blocked_reason})
                        break
                    if cur_jpg is not last_vis_jpg:
                        vis_dt = max(0.03, min(0.25, now - last_vis_ts)) if last_vis_ts > 0.0 else dt
                        last_vis_ts = now
                        last_vis_jpg = cur_jpg
                        mot, clr = ex.visual_reflex.update(cur_jpg, commanding_motion=True)
                        vis_stalled_s = float(ex.visual_reflex.stalled_s)
                        last_vis_flow = float(getattr(mot, "flow_score", 0.0) or 0.0)
                        if clr is not None and not getattr(clr, "valid", True):
                            cam_invalid = True
                            blocked_reason = f"Camera unavailable during navigation to {label}."
                            self.push_event("blocked", blocked_reason)
                            await ex._emit_event({"type": "action_blocked", "cmd": "go_to", "reason": "camera_unavailable", "detail": blocked_reason})
                            break
                        if is_physical and not is_vio and ex.world_model is not None:
                            cmd_t = float(ex.active_cmd[1])
                            exp_ccw = -cmd_t * float(ex.yaw_sign)
                            flow_sign_ok = (abs(cmd_t) < 0.20) or (mot.yaw_delta_deg * exp_ccw > 0.0)
                            if mot.confidence >= 0.50 and abs(mot.yaw_delta_deg) >= 0.15 and flow_sign_ok:
                                ex.world_model.add_visual_odometry(dyaw_deg=float(mot.yaw_delta_deg))
                            elif abs(cmd_t) >= 0.20:
                                # Optical flow dropped/saturated/flipped on a close blank surface (e.g. cabinet door):
                                # predict open-loop yaw from MotionCore's commanded rate (the plant inverse already
                                # mapped it onto this floor's stick) so the EKF never freezes mid-turn; inflate sigma.
                                est_dyaw = float(core.last_frame.omega_cmd) * vis_dt
                                if abs(est_dyaw) >= 0.10:
                                    ex.world_model.add_visual_odometry(dyaw_deg=est_dyaw)
                                if hasattr(ex.world_model, "ekf"):
                                    ex.world_model.ekf.inflate_yaw_for_dropped_flow(sigma_deg=5.0)
                        clearance_blocked = bool(clr is not None and getattr(clr, "blocked_front", False))
                        clearance_side = str(getattr(clr, "recommended_escape_dir", "") or "") if clearance_blocked else ""
                    elif is_physical and last_vis_ts > 0.0 and (now - last_vis_ts) > 1.8:
                        cam_invalid = True
                        blocked_reason = f"Camera stream frozen (>1.8s) during navigation to {label}."
                        self.push_event("blocked", blocked_reason)
                        await ex._emit_event({"type": "action_blocked", "cmd": "go_to", "reason": "camera_unavailable", "detail": blocked_reason})
                        break

                cur_x, cur_y, cur_yaw, _ = ex._live_pose()
                final_dist = math.hypot(gx - cur_x, gy - cur_y)
                elapsed_s = max(0.05, now - t_start)
                vloc_hz = round(vloc_fixes / elapsed_s, 1) if elapsed_s >= 0.4 else 0.0

                # Local obstacle sensing (2.5D depth + ultrasonic + visual blocked_front + closed door)
                tel = client.telemetry
                obs_cm = float(getattr(tel, "obstacle_cm", 0.0) or 0.0)
                vel_mps = abs(float(getattr(tel, "velocity_mps", 0.0) or 0.0))
                bat_soc = getattr(tel, "battery_soc", None)
                tel_targets = getattr(tel, "targets", None) or []
                person_dists = [
                    float(getattr(tg, "distance_m", 9.9) or 9.9)
                    for tg in tel_targets
                    if str(getattr(tg, "label", "")).lower() == "person" and float(getattr(tg, "distance_m", 0.0) or 0.0) > 0.0
                ]
                person_close_m = min(person_dists) if person_dists else None

                eff_depth = resolve_effective_depth(latest_depth, latest_depth_yaw, cur_yaw, now)
                us_thresh_cm = 34.0 if is_patrol else 22.0
                us_blocked = 2.0 < obs_cm < us_thresh_cm
                fh = getattr(ex.world_model, "front_hazard", None) if ex.world_model is not None else None
                closed_door_front = bool(
                    is_patrol
                    and isinstance(fh, dict)
                    and fh.get("blocked")
                    and "door" in str(fh.get("what") or "").lower()
                    and (time.time() - float(getattr(ex.world_model, "last_scan_ts", 0.0) or 0.0)) < 12.0
                )

                gait_dec = self.gait.update(
                    cmd_ly=float(ex.active_cmd[0]),
                    cmd_turn=float(ex.active_cmd[1]),
                    vel_mps=vel_mps,
                    vis_flow=last_vis_flow if use_visual else (4.5 if vel_mps >= 0.08 else 0.0),
                    vis_stalled_s=vis_stalled_s,
                    x_m=cur_x,
                    y_m=cur_y,
                    yaw_deg=cur_yaw,
                    dt=dt,
                    depth_snap=eff_depth,
                    battery_soc=int(bat_soc) if bat_soc is not None else None,
                    person_close_m=person_close_m,
                    now=now,
                )
                if is_physical:
                    if gait_dec.speed_gear != applied_gear:
                        tok = core.set_gear(gait_dec.speed_gear, lease=lease)  # SPORT is held at STANDARD on the physical robot
                        if tok is not None:
                            gear_token = tok
                            for k, v in tok.previous.items():
                                gear_orig.setdefault(k, v)
                        applied_gear = gait_dec.speed_gear
                        self.push_event("gait", gait_dec.reason)
                    if gait_dec.nav_flag != applied_nav_flag:
                        tok = core.set_nav_flag(gait_dec.nav_flag, lease=lease)
                        if tok is not None and tok.epoch >= 0:
                            gear_token = tok
                            for k, v in tok.previous.items():
                                gear_orig.setdefault(k, v)
                        applied_nav_flag = gait_dec.nav_flag
                        self.push_event("gait", gait_dec.reason)

                if gait_dec.abort_for_unstick and is_physical:
                    if obs_mem is not None:
                        obs_mem.stamp_stall_point(cur_x, cur_y, cur_yaw, dist_m=0.35, now=now)
                    blocked_reason = gait_dec.reason
                    self.push_event("blocked", blocked_reason)
                    break

                if closed_door_front:
                    blocked_reason = f"Closed door blocking path to {label} ({final_dist:.2f} m away)"
                    self.push_event("blocked", blocked_reason)
                    break

                fp_snap = floorplan_provider() if callable(floorplan_provider) else None
                step_out = compute_nav_control_step(
                    state=step_state,
                    planner=self.planner,
                    cur_x=cur_x,
                    cur_y=cur_y,
                    cur_yaw=cur_yaw,
                    nav_waypoints=nav_waypoints,
                    label=label,
                    now=now,
                    latest_depth=latest_depth,
                    latest_depth_yaw=latest_depth_yaw,
                    require_depth=bool(on_depth_scan is not None and is_physical),
                    obstacle_memory=obs_mem,
                    geofence_fn=geofence_fn,
                    nav_room=nav_room,
                    floorplan_snap=fp_snap,
                    prefer_curved_arc=gait_dec.prefer_curved_arc,
                    diagonal_bias_deg=gait_dec.diagonal_bias_deg,
                    hard_stop_front=bool(us_blocked or clearance_blocked),
                    escape_dir_hint=clearance_side,
                    gait_tier=gait_dec.tier,
                    gait_height=gait_dec.height,
                    progress_timeout_s=8.0,
                )
                wp_idx = step_state.wp_idx
                pivoting_in_place = step_state.pivoting
                self.is_pivoting = pivoting_in_place

                if step_out.arrived:
                    arrived = True
                    break
                if step_out.abort_reason:
                    if obs_mem is not None:
                        obs_mem.stamp_stall_point(cur_x, cur_y, cur_yaw, dist_m=0.35, now=now)
                    blocked_reason = step_out.abort_reason
                    self.push_event("blocked", blocked_reason)
                    break

                cmd_ly = step_out.cmd_ly
                cmd_turn = round(-step_out.cmd_turn_ccw * ex.yaw_sign, 3)
                target_v, target_omega = step_out.v_mps, step_out.omega_dps
                phase = step_out.phase
                detail = step_out.detail
                mppi_preview = step_out.mppi_preview
                fresh_depth = step_out.depth_used

                wp = nav_waypoints[min(wp_idx, len(nav_waypoints) - 1)]
                desired_yaw = math.degrees(math.atan2(float(wp["y_m"]) - cur_y, float(wp["x_m"]) - cur_x))
                err_deg = wrap_angle_deg(desired_yaw - cur_yaw)
                eta_s = round(max(0.2, final_dist / 0.45 + (abs(err_deg) / 90.0)), 1)

                plan_ly, plan_turn = cmd_ly, cmd_turn

                # Shared geofence guard on ANY forward/backward motion step (including fallback & avoid arcs!)
                if geofence_fn is not None and abs(cmd_ly) >= 0.05:
                    step_sign = 1.0 if cmd_ly > 0 else -1.0
                    proj_x = cur_x + math.cos(math.radians(cur_yaw)) * 0.35 * step_sign
                    proj_y = cur_y + math.sin(math.radians(cur_yaw)) * 0.35 * step_sign
                    geo_ok_step, geo_why = geofence_fn(proj_x, proj_y, nav_room)
                    if not geo_ok_step:
                        cmd_ly = 0.0
                        target_v = 0.0
                        if abs(cmd_turn) < 0.05:
                            blocked_reason = f"Geofence boundary reached ({geo_why}) — holding safely"
                            self.push_event("blocked", blocked_reason)
                            break

                # Unified steering + dynamic suspension height output!
                target_h: float | None = None
                if gait_dec.tier >= 1:
                    target_h = gait_dec.height
                    applied_height = gait_dec.height
                elif applied_height is not None:
                    core.clear_height(lease)  # the TEMPORARY gait raise ends: back to the operator height
                    applied_height = None
                # Physical-unit target; MotionCore's plant inverse picks the stick for this floor (rug included)
                # and applies the speed cap, people rule and geofence projection on its own 50 Hz thread.
                if not core.set_target(target_v, target_omega, lease=lease, height=target_h, source="nav"):
                    blocked_reason = f"Motion lease lost ({lease.why_invalid}) — stopping route to {label}"
                    self.push_event("blocked", blocked_reason)
                    break

                if flight_log_fp is not None:
                    with contextlib.suppress(Exception):
                        flight_log_fp.write(
                            json.dumps(
                                flight_log_record(
                                    elapsed_s=elapsed_s,
                                    wp_idx=wp_idx,
                                    pose=(cur_x, cur_y, cur_yaw),
                                    err_deg=err_deg,
                                    plan=(plan_ly, plan_turn),
                                    sent=core.sent_record(),
                                    telemetry=getattr(client, "telemetry", None),
                                    phase=phase,
                                    vis_flow=last_vis_flow,
                                    depth=fresh_depth,
                                    vloc=last_vloc_log,
                                    motion=core.flight_log_fields(),
                                )
                            )
                            + "\n"
                        )
                        last_vloc_log = None

                if phase != last_phase:
                    self.push_event(phase, detail)
                    last_phase = phase

                if (now - last_emit_ts) >= 0.20 or phase != self.state.get("phase"):
                    last_emit_ts = now
                    self.state.update(
                        {
                            "current_wp_idx": wp_idx,
                            "phase": phase,
                            "dist_remaining_m": round(final_dist, 2),
                            "err_deg": round(err_deg, 1),
                            "cmd_ly": round(cmd_ly, 2),
                            "cmd_turn": round(cmd_turn, 2),
                            "vloc_fixes": vloc_fixes,
                            "vloc_hz": vloc_hz,
                            "eta_s": eta_s,
                            "elapsed_s": round(elapsed_s, 1),
                            "detail": detail,
                            "gait": gait_dec.to_dict(),
                            "depth": fresh_depth.to_summary() if fresh_depth is not None else {"valid": False, "source": "none", "min_front_m": 3.0, "climbable_front": False},
                            "mppi_path": mppi_preview,
                            "clutter_memory_count": len(obs_mem._cells) if obs_mem is not None else 0,
                            "updated_ts": round(time.time(), 2),
                        }
                    )
                    await ex._emit_event({"type": "nav_updated", "navigation": self.status()})

                await asyncio.sleep(0.05)
        except BaseException:
            self.mark_cancelled(f"Cancelled route to {label}")
            raise
        finally:
            self.is_pivoting = False
            vloc_stop.set()
            if flight_log_fp is not None:
                with contextlib.suppress(Exception):
                    flight_log_fp.flush()
                    flight_log_fp.close()
            for bg_t in (vloc_task, depth_task):
                if bg_t is not None:
                    bg_t.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await bg_t
            if is_physical and lease is not None:
                # Restore only our own changes (compare-and-swap on the latest token): refused if another owner took
                # motion or changed the bits meanwhile.
                if gear_token is not None:
                    core.restore_bits(gear_token, to=gear_orig)
            if lease is not None:
                if applied_height is not None:
                    core.clear_height(lease)  # TEMPORARY gait raise: nested legs reuse this lease
                core.hold(lease)  # stop now; the lease itself ends with this task (nested legs reuse it)
            ex.safety.mark_commanded_motion()
            ex.active_cmd = (0.0, 0.0, DEFAULT_STANCE_HEIGHT)

        cur_x, cur_y, _, _ = ex._live_pose()
        rem = round(math.hypot(gx - cur_x, gy - cur_y), 2)
        elapsed_total = round(time.monotonic() - t_start, 1)
        if tilted_abort:
            msg = ex.safety.detail or "Safety tilt interlock triggered"
            self.push_event("safety_hold", msg)
            self.state.update(
                {
                    "active": False,
                    "status": "tilted",
                    "phase": "safety_hold",
                    "dist_remaining_m": rem,
                    "cmd_ly": 0.0,
                    "cmd_turn": 0.0,
                    "vloc_fixes": vloc_fixes,
                    "elapsed_s": elapsed_total,
                    "detail": msg,
                    "updated_ts": round(time.time(), 2),
                }
            )
            await ex._emit_event({"type": "action_blocked", "cmd": "go_to", "reason": "tilt_interlock", "detail": msg})
        elif blocked_reason:
            self.state.update(
                {
                    "active": False,
                    "status": "blocked",
                    "phase": "blocked",
                    "dist_remaining_m": rem,
                    "cmd_ly": 0.0,
                    "cmd_turn": 0.0,
                    "vloc_fixes": vloc_fixes,
                    "elapsed_s": elapsed_total,
                    "detail": blocked_reason,
                    "updated_ts": round(time.time(), 2),
                }
            )
            if not is_patrol and not cam_invalid:
                ex._fire_beep_async("negative", subtitle=blocked_reason, expression="no")
        elif arrived or rem <= 0.35:
            msg = f"Arrived at {label} in {elapsed_total:.1f}s ({vloc_fixes} 6-DoF fixes)!"
            self.push_event("arrived", msg)
            self.state.update(
                {
                    "active": False,
                    "status": "arrived",
                    "phase": "arrived",
                    "dist_remaining_m": rem,
                    "cmd_ly": 0.0,
                    "cmd_turn": 0.0,
                    "vloc_fixes": vloc_fixes,
                    "elapsed_s": elapsed_total,
                    "eta_s": 0.0,
                    "detail": msg,
                    "updated_ts": round(time.time(), 2),
                }
            )
            if not is_patrol:
                ex._fire_beep_async("affirmative", subtitle=f"Arrived at {label}!", expression="yes")
        else:
            msg = f"Timed out {rem:.2f} m from {label} after {elapsed_total:.1f}s"
            self.push_event("timed_out", msg)
            self.state.update(
                {
                    "active": False,
                    "status": "timed_out",
                    "phase": "timed_out",
                    "dist_remaining_m": rem,
                    "cmd_ly": 0.0,
                    "cmd_turn": 0.0,
                    "vloc_fixes": vloc_fixes,
                    "elapsed_s": elapsed_total,
                    "detail": msg,
                    "updated_ts": round(time.time(), 2),
                }
            )
            if not is_patrol:
                ex._fire_beep_async("sheepish", subtitle=f"Couldn't quite reach {label}!", expression="dizzy")
        await ex._emit_event({"type": "nav_updated", "navigation": self.status()})
