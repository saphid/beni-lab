"""In-service Stage-0 plant measurement: guard, controller and `/api/plant/*` routes.

Measurements (`plant_id.run_sysid` / `run_gear_probe`) run as executor-owned exclusive motions holding
MotionCore's exclusive `plant` lease, so operator STOP/preemption, manual drive and the tilt interlock end
them like any other move. Frames go out through MotionCore's unshaped mode (`PlantWriter`), which keeps its
own clamps. Before every raw write `PlantGuard` also re-checks: STOP generation, the lease, fresh BALANCING
telemetry, the tilt/pickup interlock, people within the hold distance, and the geofence projection for
forward/backward jogs.

Endpoints refuse unless the body says `"execute": true` and the robot is connected, physical (or the
simulator with `"allow_simulator": true`), standing and idle. Without `execute` they return the dry
run (schedule / exact frames) and move nothing. The gear probe is simulator-only: on the physical robot
it is refused (`GEAR_PROBE_PHYSICAL_DISABLED`), and a physical sysid needs MotionCore's own safe bits 54-57.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from beni_droid.motion_core import (  # noqa: F401 (people rule lives in motion_core; re-exported here)
    CAMERA_HALF_HFOV_DEG,
    GEOFENCE_LOOKAHEAD_M,
    PERSON_HOLD_DISTANCE_M,
    TRAVEL_CONE_HALF_DEG,
    TRAVEL_CONE_RANGE_M,
    UNKNOWN_ROOMS,
    LeaseDenied,
    close_person_distances,
    people_in_travel_cone,
    person_bearing_deg,
)
from beni_droid.plant_id import (
    DEFAULT_MAX_SPEED_MPS,
    DEFAULT_MAX_STICK,
    GEAR_PROBE_PHYSICAL_DISABLED,
    JsonlRecorder,
    analyze_run,
    default_schedule,
    gear_probe_dry_frames,
    run_gear_probe,
    run_sysid,
    sysid_preflight,
    validate_limits,
)
from beni_droid.sdk_protocol import query_manual_params

MAX_TELEMETRY_AGE_S = 0.3
LOG_KEEP = 400  # status log lines kept (the full sysid schedule logs ~40)
_RUN_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.(jsonl|json)$")


class PlantGuard:
    """Abort-reason check run before every plant write. Latches the first abort.

    It is bound to ONE client and connection generation chosen at admission; the same client object is the
    only one the measurement loop may write to.
    """

    def __init__(
        self,
        executor: Any,
        link: Any,
        client: Any,
        *,
        stop_gen: int,
        connection_gen: int,
        world_model: Any = None,
        geofence_fn: Any = None,
        geofence_enabled_fn: Any = None,
        busy_fn: Any = None,
        max_tel_age_s: float = MAX_TELEMETRY_AGE_S,
        person_hold_m: float = PERSON_HOLD_DISTANCE_M,
        clock: Any = time.monotonic,
    ) -> None:
        self.executor = executor
        self.link = link
        self.client = client
        self.stop_gen = int(stop_gen)
        self.connection_gen = int(connection_gen)
        self.world_model = world_model
        self.geofence_fn = geofence_fn
        self.geofence_enabled_fn = geofence_enabled_fn
        self.busy_fn = busy_fn
        self.max_tel_age_s = float(max_tel_age_s)
        self.person_hold_m = float(person_hold_m)
        self.clock = clock
        self.latched = ""

    def _reason(self, ly: float) -> str:
        ex, tel = self.executor, getattr(self.client, "telemetry", None)
        # Read the generations directly: a missing attribute must raise, never fail open.
        if int(ex._stop_gen) != self.stop_gen:
            return "STOP/preempted (stop generation changed)"
        link = self.link
        if link.client is not self.client or int(link.connection_gen) != self.connection_gen or not link.connected:
            return "robot connection replaced or lost"
        if self.busy_fn is not None:
            why = self.busy_fn()
            if why:
                return why
        if tel is None:
            return "no telemetry"
        ts = float(getattr(tel, "robot_state_ts", 0.0) or 0.0)
        age = self.clock() - ts if ts else math.inf
        if not age <= self.max_tel_age_s:
            return f"telemetry stale ({age:.2f}s > {self.max_tel_age_s:.2f}s)" if math.isfinite(age) else "telemetry never received"
        from nebi.types import RobotPostureState

        if int(getattr(tel, "robot_state", -1)) != int(RobotPostureState.BALANCING):
            return f"robot not BALANCING (robot_state={getattr(tel, 'robot_state', None)})"
        if ex._check_live_tilt(self.client):
            return f"tilt/pickup interlock: {getattr(ex, '_tilt_interlock_detail', '') or 'engaged'}"
        close = close_person_distances(getattr(tel, "targets", None) or [], hold_m=self.person_hold_m, unknown_is_close=True)
        if close:
            return f"person within {self.person_hold_m:.2f} m ({min(close):.2f} m; 0 = distance unknown)"
        if abs(ly) >= 0.05:
            why = people_in_travel_cone(getattr(tel, "targets", None) or [], ly)
            if why:
                return why
            return self._geofence_reason(ly)
        return ""

    def _geofence_reason(self, ly: float) -> str:
        enabled = bool(self.geofence_enabled_fn()) if self.geofence_enabled_fn is not None else self.geofence_fn is not None
        if not enabled:
            return ""
        wm = self.world_model
        if wm is None or not getattr(getattr(wm, "ekf", None), "initialized", False):
            return "geofence active but no localized pose (EKF not initialized): refusing forward/backward jog"
        room = str(getattr(wm, "room_type", "") or "").strip()
        if room.lower() in UNKNOWN_ROOMS:
            return f"geofence active but current room unknown ({room!r}): refusing forward/backward jog"
        if self.geofence_fn is None:
            return "geofence active but no geofence check available"
        x, y, yaw = float(wm.pose_x_m), float(wm.pose_y_m), float(wm.pose_yaw_deg)
        step = GEOFENCE_LOOKAHEAD_M * (1.0 if ly > 0 else -1.0)
        px, py = x + math.cos(math.radians(yaw)) * step, y + math.sin(math.radians(yaw)) * step
        ok, why = self.geofence_fn(px, py, room)
        return "" if ok else f"geofence: {why}"

    def __call__(self, *, ly: float = 0.0) -> str:
        if not self.latched:
            self.latched = self._reason(float(ly))
        return self.latched


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def motion_owner_busy(runtime: Any, *, include_executor: bool = True, lease: Any = None) -> str:
    """Why another motion owner is active: the MotionCore lease holder (manual drive and its 2 s linger,
    navigation, patrol, drive moves, tracking/follow, stunts), the firmware's own follow mode, or (admission
    only) a running executor task. `lease` = the caller's own lease, which does not count."""
    ex = runtime.executor
    core = getattr(ex, "motion_core", None)
    if core is not None:
        why = core.owner_reason(respect_linger=True, exclude=lease)
        if why:
            return why
    tel = getattr(getattr(getattr(runtime, "link", None), "client", None), "telemetry", None)
    if bool(getattr(tel, "tracking_active", False)):
        return "robot reports tracking/follow active"
    if include_executor and getattr(ex, "busy", False):
        return f"executor busy ({getattr(ex, 'active_label', '') or 'motion task'})"
    return ""


class PlantWriter:
    """`plant_id.Writer` over MotionCore's unshaped mode, bound to one exclusive plant lease."""

    def __init__(self, core: Any, lease: Any) -> None:
        self.core = core
        self.lease = lease

    async def __call__(self, *, ly: float = 0.0, lx: float = 0.0, rx: float = 0.0, gear: tuple[str, int] | None = None,
                       restore_gear: tuple[Any, Any] | None = None, allow_posture_transition: bool = False) -> dict[str, Any]:
        neutral = not (ly or lx or rx) and gear is None
        if not self.lease.valid and neutral:
            # Revoked (STOP, tilt, manual takeover): MotionCore already dropped this lease's motion, and gear fields
            # need the current plant lease (a probe field only ever rode single frames). Report whether the last
            # frame went out.
            self.core.wait_ticks(2, timeout=0.2)
            rec = dict(self.core.last_sent or {})
            return {**rec, "delivered": bool(rec.get("delivered", False)), "revoked": self.lease.why_invalid}
        return await self.core.submit_sticks(lease=self.lease, ly=ly, lx=lx, rx=rx, ry=0.0, roll=0.0, gear_field=gear,
                                             restore_gear=restore_gear, allow_posture_transition=allow_posture_transition,
                                             source="plant")

    def audit_begin(self) -> None:
        """Start MotionCore's per-dispatch audit window for this lease (see `plant_id.audit_window_problems`)."""
        self.core.plant_audit_begin(self.lease)

    def audit(self) -> dict[str, Any] | None:
        return self.core.plant_audit(self.lease)


class PlantController:
    """Owns at most one running plant measurement and its latest result."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.task: asyncio.Task[Any] | None = None
        self.state: dict[str, Any] = {"running": False, "kind": None, "result": None, "run_log": None, "table": None, "log": []}

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def _log(self, msg: str) -> None:
        lines = self.state["log"]
        lines.append(msg)
        self.state["log_total"] = int(self.state.get("log_total", 0)) + 1  # running counter for client cursors
        del lines[:-LOG_KEEP]

    def refusal(self, body: dict[str, Any], *, client_host: str = "") -> str:
        rt = self.runtime
        link = rt.link
        if self.running:
            return "a plant measurement is already running"
        if not link.connected or link.client is None:
            return "not connected to Beni"
        physical = bool(getattr(link, "is_physical", False))
        if not physical:
            is_sim = getattr(link, "active_flow", "") == "simulator"
            if not (is_sim and body.get("allow_simulator") is True):
                return "robot is not physical (pass allow_simulator=true to measure the simulator)"
        elif not getattr(rt.config, "api_token", "") and client_host not in LOOPBACK_HOSTS:
            return "physical plant runs need BENI_API_TOKEN configured, or a request from loopback"
        if physical:  # every plant frame there carries MotionCore's own bits 54-57, never nebi's joystick fields
            why = rt.executor.motion_core.plant_bits_problem()
            if why:
                return why
        why = motion_owner_busy(rt)
        if why:
            return f"{why} — stop it first"
        return sysid_preflight(link.client.telemetry)

    def _admit(self) -> tuple[Any, PlantGuard]:
        """Pin the client and connection generation for the whole run."""
        rt = self.runtime
        client = rt.link.client
        patrol = rt.patrol
        guard = PlantGuard(
            rt.executor,
            rt.link,
            client,
            stop_gen=rt.executor._stop_gen,
            connection_gen=int(rt.link.connection_gen),
            world_model=rt.world_model,
            geofence_fn=getattr(patrol, "is_point_allowed", None),
            geofence_enabled_fn=lambda: bool((getattr(patrol, "_geofence", None) or {}).get("enabled")),
        )
        return client, guard

    async def _take_lease(self, guard: PlantGuard, kind: str, *, speed_cap_mps: float | None = None) -> PlantWriter:
        """Inside the exclusive motion task: take the exclusive plant lease (raises LeaseDenied). On the physical robot
        `acquire_plant` waits (bounded) until the word the endpoint echoes between ticks is MotionCore's own neutral
        plant word, so no echo under the lease can replay an older nav flag, posture or motion."""
        core = self.runtime.executor.motion_core
        lease = await core.acquire_plant(respect_linger=True, label=f"plant:{kind}", speed_cap_mps=speed_cap_mps)

        def _busy() -> str:
            if not lease.valid:
                return f"motion lease lost ({lease.why_invalid})"
            return motion_owner_busy(self.runtime, include_executor=False, lease=lease)

        guard.busy_fn = _busy
        return PlantWriter(core, lease)

    def _launch(self, kind: str, label: str, coro_fn: Any) -> None:
        self.state.update({"running": True, "kind": kind, "result": None, "run_log": None, "table": None, "log": [], "log_total": 0,
                           "started": time.time()})
        patrol = self.runtime.patrol
        patrol.hold_reason = f"plant measurement ({kind})"  # auto-patrol stays put for the whole run

        async def _runner() -> None:
            try:
                res = await self.runtime.executor.run_exclusive_motion(label, coro_fn)
            except LeaseDenied as exc:
                res = {"ok": False, "abort": f"preflight: motion lease refused ({exc})"}
            except Exception as exc:
                res = {"ok": False, "abort": f"error: {exc!r}"}
            finally:
                patrol.hold_reason = ""
            self.state["result"] = res if res is not None else {"ok": False, "abort": "no result"}
            self.state["running"] = False
            self.state["finished"] = time.time()

        self.task = asyncio.create_task(_runner(), name=f"plant:{kind}")

    def start_gear_probe(self, hold_s: float) -> None:
        if bool(getattr(self.runtime.link, "is_physical", False)):
            raise RuntimeError(GEAR_PROBE_PHYSICAL_DISABLED)  # the route refuses first; MotionCore refuses the fields too
        client, guard = self._admit()

        async def _fn() -> dict[str, Any]:
            writer = await self._take_lease(guard, "gear_probe")
            try:
                return await run_gear_probe(writer, client, guard, hold_s=hold_s, include_posture_transitions=True, log=self._log)
            finally:
                writer.core.release(writer.lease)

        self._launch("gear_probe", "plant:gear_probe", _fn)

    def start_sysid(self, *, surface: str, limits: Any, kinds: list[str] | None, use_vloc: bool) -> str:
        rt = self.runtime
        client, guard = self._admit()
        schedule = default_schedule(max_stick=limits.max_stick, kinds=kinds)
        out_dir = Path(rt.config.data_dir) / "plant_runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_surface = re.sub(r"[^A-Za-z0-9_-]+", "_", surface)[:40] or "surface"
        run_path = out_dir / f"sysid_{safe_surface}_{int(time.time())}.jsonl"
        tel = client.telemetry
        header = {
            "surface": surface,
            "host": getattr(client, "host", ""),
            "sim": not bool(getattr(rt.link, "is_physical", False)),
            "mission": f"{getattr(tel, 'mission_name', '')}/{getattr(tel, 'sub_mode_name', '')}",
            "sport_mode": getattr(tel, "sport_mode", None),
        }
        vloc_fn = self._vloc_fn() if use_vloc else None

        physical = bool(getattr(rt.link, "is_physical", False))

        async def _fn() -> dict[str, Any]:
            if physical:  # read-only query of the firmware Manual params actually in force (param-sweep runs)
                try:
                    header["manual_params"] = (await query_manual_params(client, timeout=1.0)).get("params") or {}
                except Exception as exc:
                    header["manual_params"] = {"error": repr(exc)[:120]}
            writer = await self._take_lease(guard, "sysid", speed_cap_mps=limits.max_speed_mps)
            fp = await asyncio.to_thread(run_path.open, "w", encoding="utf-8")
            try:
                res = await run_sysid(
                    writer, client, guard, schedule, JsonlRecorder(fp), limits=limits,
                    jpeg_fn=rt.link.get_latest_jpeg if vloc_fn else None, vloc_fn=vloc_fn, header=header, log=self._log,
                )
            finally:
                writer.core.release(writer.lease)
                await asyncio.to_thread(fp.close)
            table = await asyncio.to_thread(_write_table, run_path, surface)
            self.state["table"] = table
            return res

        self._launch("sysid", "plant:sysid", _fn)
        self.state["run_log"] = run_path.name  # after _launch, which resets the per-run state
        return run_path.name

    def _vloc_fn(self) -> Any:
        urls = list(getattr(self.runtime.config, "local_vloc_urls", ()) or ())
        if not urls:
            return None
        base = str(urls[0]).rstrip("/")

        async def _fn(jpg: bytes) -> dict[str, Any] | None:
            async with httpx.AsyncClient(timeout=httpx.Timeout(3.5, connect=0.8)) as http:
                r = await http.post(f"{base}/v1/vloc/localize", content=jpg, headers={"Content-Type": "image/jpeg"})
            return r.json() if r.status_code == 200 else {"localized": False, "error": f"HTTP {r.status_code}"}

        return _fn


def _write_table(run_path: Path, surface: str) -> dict[str, Any]:
    table = analyze_run(run_path.read_text(encoding="utf-8").splitlines(), surface=surface)
    run_path.with_suffix(".plant.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return table


def register_plant_routes(app: FastAPI, runtime: Any) -> PlantController:
    ctl = PlantController(runtime)

    @app.post("/api/plant/gear_probe")
    async def api_plant_gear_probe(body: dict[str, Any], request: Request) -> dict[str, Any]:
        hold_s = float(body.get("hold_s", 1.5))
        if not math.isfinite(hold_s) or not 0.1 <= hold_s <= 5.0:
            raise HTTPException(status_code=400, detail="hold_s must be in [0.1, 5.0]")
        if body.get("execute") is not True:
            return {"ok": True, "dry_run": True, "frames": gear_probe_dry_frames(), "hold_s": hold_s, "physical": GEAR_PROBE_PHYSICAL_DISABLED}
        if bool(getattr(runtime.link, "is_physical", False)):
            raise HTTPException(status_code=409, detail=GEAR_PROBE_PHYSICAL_DISABLED)
        why = ctl.refusal(body, client_host=request.client.host if request.client else "")
        if why:
            raise HTTPException(status_code=409, detail=why)
        ctl.start_gear_probe(hold_s)
        return {"ok": True, "started": True, "kind": "gear_probe"}

    @app.post("/api/plant/sysid")
    async def api_plant_sysid(body: dict[str, Any], request: Request) -> dict[str, Any]:
        surface = str(body.get("surface") or "").strip()
        if not surface:
            raise HTTPException(status_code=400, detail="surface is required (e.g. rug, hardwood, tile)")
        try:
            limits = validate_limits(body.get("max_stick", DEFAULT_MAX_STICK), body.get("max_speed_mps", DEFAULT_MAX_SPEED_MPS))
            kinds = body.get("kinds") or None
            schedule = default_schedule(max_stick=limits.max_stick, kinds=kinds)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if body.get("execute") is not True:
            return {
                "ok": True,
                "dry_run": True,
                "limits": {"max_stick": limits.max_stick, "max_speed_mps": limits.max_speed_mps},
                "schedule": [{"kind": j.kind, "ly": j.ly, "lx": j.lx, "rx": j.rx, "duration_s": j.duration_s, "settle_s": j.settle_s} for j in schedule],
                "duration_s": round(sum(j.duration_s + j.settle_s for j in schedule), 1),
            }
        why = ctl.refusal(body, client_host=request.client.host if request.client else "")
        if why:
            raise HTTPException(status_code=409, detail=why)
        name = ctl.start_sysid(surface=surface, limits=limits, kinds=kinds, use_vloc=bool(body.get("vloc", True)))
        return {"ok": True, "started": True, "kind": "sysid", "run_log": name}

    @app.get("/api/plant/status")
    async def api_plant_status() -> dict[str, Any]:
        return {"running": ctl.running, **{k: v for k, v in ctl.state.items() if k != "running"}}

    @app.get("/api/plant/runs/{name}")
    async def api_plant_run_file(name: str) -> FileResponse:
        if not _RUN_NAME.match(name):
            raise HTTPException(status_code=400, detail="bad run name")
        path = Path(runtime.config.data_dir) / "plant_runs" / name
        if not await asyncio.to_thread(path.is_file):
            raise HTTPException(status_code=404, detail="no such run")
        return FileResponse(path, media_type="application/json")

    app.state.plant = ctl
    return ctl


async def wait_for_plant(ctl: PlantController, timeout_s: float = 300.0) -> dict[str, Any]:
    """Await the running measurement (tests and in-process callers)."""
    if ctl.task is not None:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(ctl.task), timeout=timeout_s)
    return ctl.state
