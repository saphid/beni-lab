"""Interruptible, safety-guarded Star Wars droid action executor for Beni.

Handles every spoken & UI command with immediate barge-in preemption, ultrasonic
obstacle protection, closed-loop VIO waypoint navigation, native AI person following,
4-way acrobatic flips, jumps, choreographed droid dance, and synchronized Star Wars
beeps + 14-LED eye expressions.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from nebi.types import RobotPostureState, SpeedGear, StuntDirection

from beni_droid.brain import DroidAction, DroidPlan
from beni_droid.config import DroidConfig
from beni_droid.droid_voice import (
    STYLE_TO_EXPRESSION,
    DroidUtterance,
    StarWarsDroidSynth,
    get_droid_synth,
)
from beni_droid.household import ADULT_PERSON_IDS, CHILD_PERSON_IDS, is_child_group, synthetic_voice_identity
from beni_droid.local_planner import LocalObstacleMemory
from beni_droid.motion_core import (
    APPROACH_MAX_AGE_S,
    MANUAL,
    MANUAL_LINGER_S,
    PLANNER_DPS_PER_TURN,
    PLANNER_MPS_PER_LY,
    Lease,
    MotionCore,
    PlantTable,
    ambient_lease,
    set_ambient_lease,
)
from beni_droid.navigator import WaypointNavigator
from beni_droid.robot_link import DroidRobotLink
from beni_droid.safety import SafetyInterlock
from beni_droid.sdk_protocol import (
    NAV_FLAG_OBSTACLE_AVOIDANCE,
    SDK_FLIP_COOLDOWN_S,
    SDK_JUMP_COOLDOWN_S,
    SDK_STUNT_MIN_BATTERY_SOC,
    summarize_hms_alerts,
)
from beni_droid.visual_reflex import VisualReflexTracker, analyze_clearance
from beni_droid.voice_gate import apply_voice_gate, negation_present

logger = logging.getLogger(__name__)

STUNT_MAP = {
    "front": StuntDirection.FRONT_FLIP,
    "forward": StuntDirection.FRONT_FLIP,
    "back": StuntDirection.BACK_FLIP,
    "backward": StuntDirection.BACK_FLIP,
    "left": StuntDirection.LEFT_FLIP,
    "right": StuntDirection.RIGHT_FLIP,
}

GEAR_MAP = {
    "soft": SpeedGear.SOFT,
    "slow": SpeedGear.SOFT,
    "standard": SpeedGear.STANDARD,
    "normal": SpeedGear.STANDARD,
    "sport": SpeedGear.SPORT,
    "fast": SpeedGear.SPORT,
}

HEIGHT_MAP = {
    "low": 0.08,
    "crouch": 0.08,
    "normal": 16 / 31,
    "medium": 16 / 31,
    "tall": 0.96,
    "high": 0.96,
}

VALID_EXPRESSIONS = {"happy", "wink", "heart", "cool", "sleepy", "dizzy", "angry", "music_pulse"}

FLIP_MIN_BATTERY_SOC = SDK_STUNT_MIN_BATTERY_SOC  # Official firmware disables jumps & flips below 25% (0xF0010005)
FLIP_MIN_CLEARANCE_CM = 60
# `_drive_turn` omega profile (deg/s): proportional to the remaining angle, clamped; MotionCore maps it to sticks.
TURN_MAX_DPS = 60.0
TURN_MIN_DPS = 15.0
TURN_GAIN_PER_S = 1.5
TURN_DONE_DEG = 3.0
MOVE_TELEMETRY_MAX_AGE_S = 0.6  # a distance move stops when its odometry source goes quiet
MOVE_CLEARED_MIN_M = 0.10  # a crossing is recorded as cleared only after this much MEASURED travel


def _fresh_operation_lease() -> None:
    """A new executor operation (task) starts without a dead inherited lease: a revoked lease only stops the
    operation it belonged to. A still-valid inherited lease (a patrol ticket) is kept and shared."""
    amb = ambient_lease()
    if amb is not None and not amb.valid:
        set_ambient_lease(None)


def telemetry_staleness(tel: Any, *, max_age_s: float = MOVE_TELEMETRY_MAX_AGE_S, now: float | None = None,
                        extra_age_s: float = 0.0) -> str:
    """Why `/status/robot/status` cannot be trusted as a live odometry source ("" = fresh): it needs a finite,
    positive timestamp younger than `max_age_s`. `extra_age_s` is time the data waited before nebi stamped it (the
    app loop's delivery lag): the observation age is the decode age plus that."""
    ts = getattr(tel, "robot_state_ts", None)
    if isinstance(ts, bool) or not isinstance(ts, int | float) or not math.isfinite(float(ts)) or float(ts) <= 0.0:
        return f"no valid telemetry timestamp ({ts!r})"
    age = (time.monotonic() if now is None else float(now)) - float(ts) + float(extra_age_s)
    if not math.isfinite(age) or age > max_age_s or age < -1.0:
        return f"telemetry {age:.2f}s old (> {max_age_s:.1f}s)"
    return ""
TARGETS_TOPIC = "/data/tracking/target_data"  # nebi telemetry topic carrying the vision targets
STATUS_TOPIC = "/status/robot/status"  # posture, odometry, sport mode
EXPLORE_TARGETS = frozenset({"explore", "wander", "over_there", "around"})


def _wrap_angle_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def stop_detail(*, estop: bool, confirmed: bool | None, user_stop: bool = True) -> str:
    """What a STOP may claim: "Stopped" only after MotionCore confirmed a neutral word on the current connection."""
    if not user_stop:
        return "Preempted"
    if confirmed:
        return "E-STOP" if estop else "Stopped"
    return ("E-STOP" if estop else "STOP") + " requested, neutral not confirmed."


def _cfg_or(config: object, name: str, default: float) -> float:
    """`config.name`, or `default` only when missing/None, so a configured 0.0 cap stays 0.0 (no motion), not the default."""
    v = getattr(config, name, None)
    return default if v is None else v


class DroidExecutor:
    """Executes Star Wars droid plans on Beni with instant preemption and safety guards."""

    def __init__(
        self,
        link: DroidRobotLink,
        config: DroidConfig,
        *,
        synth: StarWarsDroidSynth | None = None,
        on_beep: Callable[[DroidUtterance, str], Awaitable[None]] | None = None,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_echo_guard: Callable[[float], None] | None = None,
        eye_lighting: Any = None,
        world_model: Any = None,
        speaker_locator: Any = None,
        npc_director: Any = None,
        person_binder: Any = None,
        on_relocalize: Callable[[], Any] | None = None,
        on_patrol_control: Callable[[str], Any] | None = None,
        on_depth_scan: Callable[[bytes, float], Any] | None = None,
        geofence_fn: Callable[[float, float, str], tuple[bool, str]] | None = None,
        floorplan_provider: Callable[[], dict[str, Any] | None] | None = None,
        geofence_enabled_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.link = link
        self.config = config
        self.synth = synth or get_droid_synth()
        self._on_beep = on_beep
        self._on_event = on_event
        self._on_echo_guard = on_echo_guard
        self._on_relocalize = on_relocalize
        self._on_patrol_control = on_patrol_control
        self._on_depth_scan = on_depth_scan
        self._geofence_fn = geofence_fn
        self._geofence_enabled_fn = geofence_enabled_fn
        self._floorplan_provider = floorplan_provider
        self.eye_lighting = eye_lighting
        self.world_model = world_model
        self.speaker_locator = speaker_locator
        self.npc_director = npc_director
        self.person_binder = person_binder
        self.visual_reflex = VisualReflexTracker()
        self.obstacle_memory = LocalObstacleMemory()
        self.active_cmd: tuple[float, float, float] = (0.0, 0.0, 16.0 / 31.0)
        self.last_sent_axes: dict[str, float] | None = None
        self._force_visual_guard: bool = False
        self.allow_blind_plaintext_motion: bool = False

        # Delegated SafetyInterlock (single source of truth for IMU pickup/tilt/shove/braking-grace)
        is_sim_link = (getattr(link, "simulator", None) is not None) or (type(link).__name__ == "SimRobotLink")
        self.safety = SafetyInterlock(is_physical=bool(getattr(link, "is_physical", False) and not is_sim_link))
        self._last_flip_ts: float = 0.0
        self._last_jump_ts: float = 0.0
        self._nav_flag: int = NAV_FLAG_OBSTACLE_AVOIDANCE
        self._tracking_active: bool = False
        self._last_voice_identity: dict[str, Any] | None = None
        self._follow_status: dict[str, Any] = {}  # follow_runner.run_follow: current / last follow
        self._follow_recorder: Any = None  # follow_runner.FollowRecorder while a follow runs (motor-thread frame log)
        self._follow_auth: Any = None  # follow_auth.FollowAuthorization of the latest voice turn (one use)
        self._sim_visual_identity: dict[Any, dict[str, Any]] = {}  # SIMULATOR ONLY (follow_identity.py)

        self._active_task: asyncio.Task[None] | None = None
        self._social_task: asyncio.Task[None] | None = None
        self._stop_gen: int = 0
        self._launch_gen: int = 0
        self._social_orient_active: bool = False
        self._last_social_orient_ts: float = 0.0
        self._last_social_search_ts: float = 0.0
        self._active_label: str = "idle"
        self._exec_lock = asyncio.Lock()
        self._active_blocked_sink: list[str] | None = None
        self._beep_task: asyncio.Task[None] | None = None
        self._last_activity_ts: float = time.monotonic()
        self._last_utterance_ms: int = 1200
        self._last_transcript: str = ""
        self._places_file: Path = config.data_dir / "places.json"
        self.places: dict[str, dict[str, float]] = self._load_places()
        self._calibration_file: Path = config.data_dir / "calibration.json"
        self._calibration: dict[str, Any] = self._load_calibration()
        self.yaw_sign: float = float(self._calibration["yaw_sign"])

        # Delegated WaypointNavigator (real-time 20 Hz 6-DoF closed-loop navigation & live intent events)
        self.navigator = WaypointNavigator(self)
        self._nav_state = self.navigator.state

        # MotionCore: the single 50 Hz writer of every motion axis, height and gear/nav bit (motion_core.py).
        self._track_lease: Lease | None = None
        self._manual_lease: Lease | None = None
        self.motion_core = MotionCore(
            link,
            plant=PlantTable.load(config.data_dir),
            tilt_locked=lambda: self.safety.locked,
            stop_gen=lambda: self._stop_gen,
            yaw_sign=lambda: self.yaw_sign,
            targets=self._motion_targets,
            targets_age=self._motion_targets_age,
            telemetry_problem=self._motion_telemetry_problem,
            pose=self._motion_pose,
            geofence=self._geofence_fn,
            geofence_enabled=lambda: bool(self._geofence_enabled_fn()) if self._geofence_enabled_fn is not None else False,
            surface=self._motion_surface,
            on_frame=self._on_motion_frame,
            speed_cap_mps=float(_cfg_or(config, "motion_speed_cap_clear_mps", 0.60)),
            people_speed_cap_mps=float(_cfg_or(config, "motion_speed_cap_people_mps", 0.30)),
            people_near_m=float(getattr(config, "motion_people_near_m", 2.0) or 2.0),
        )
        with contextlib.suppress(Exception):
            link.motion_core = self.motion_core

    # ---- Compatibility properties delegating to SafetyInterlock ----

    @property
    def _tilt_interlock(self) -> bool:
        return self.safety.locked

    @_tilt_interlock.setter
    def _tilt_interlock(self, val: bool) -> None:
        self.safety.locked = bool(val)

    @property
    def _tilt_interlock_detail(self) -> str:
        return self.safety.detail

    @_tilt_interlock_detail.setter
    def _tilt_interlock_detail(self, val: str) -> None:
        self.safety.detail = str(val)

    @property
    def _flip_grace_until(self) -> float:
        return self.safety.flip_grace_until

    @_flip_grace_until.setter
    def _flip_grace_until(self, val: float) -> None:
        self.safety.flip_grace_until = float(val)

    # ---- MotionCore plumbing (the executor never writes motor axes itself) ----

    def _motion_targets(self) -> Any:
        client = self.link.client
        return getattr(getattr(client, "telemetry", None), "targets", None) or []

    def _motion_targets_age(self) -> float:
        """Seconds since the robot last reported its vision targets (inf when unknown)."""
        tel = getattr(self.link.client, "telemetry", None)
        ts = (getattr(tel, "topic_ts", None) or {}).get(TARGETS_TOPIC)
        if not isinstance(ts, int | float) or isinstance(ts, bool) or not math.isfinite(float(ts)) or ts <= 0:
            return math.inf
        age = max(0.0, time.monotonic() - float(ts)) + self._ingress_lag()
        traced = self._observation_age(TARGETS_TOPIC)
        return age if traced is None else max(age, traced)  # observation age (traced through decode), not decode age

    def _observation_age(self, topic: str) -> float | None:
        """Conservative observation age of `topic` traced from the motor loop through nebi's Zenoh decode (inf when
        it cannot be bounded); None for clients without tracing (unit-test doubles)."""
        fn = getattr(self.link.client, "observation_age", None)
        if not callable(fn):
            return None
        try:
            return float(fn(topic))
        except Exception:
            return math.inf

    def _motion_robot_posture(self) -> tuple[int | None, float]:
        """(posture state, traced observation age): a sit re-arms the latch only on a fresh BALANCING report."""
        tel = getattr(self.link.client, "telemetry", None)
        state, ts = getattr(tel, "robot_state", None), getattr(tel, "robot_state_ts", None)
        if not isinstance(state, int) or not isinstance(ts, int | float) or isinstance(ts, bool) or not ts:
            return None, math.inf
        age = max(0.0, time.monotonic() - float(ts)) + self._ingress_lag()
        traced = self._observation_age(STATUS_TOPIC)
        return state, age if traced is None else max(age, traced)

    def _motion_telemetry_problem(self) -> str:
        """MotionCore admission for odometry-stopped moves ("" = live telemetry)."""
        client = self.link.client
        if client is None:
            return "not connected"
        stale = telemetry_staleness(getattr(client, "telemetry", None), extra_age_s=self._ingress_lag())
        if stale:
            return stale
        age = self._observation_age(STATUS_TOPIC)
        if age is not None and not math.isfinite(age):
            return "telemetry observation age cannot be bounded (no status sample traced from the robot link)"
        if age is not None and age > MOVE_TELEMETRY_MAX_AGE_S:
            return f"telemetry observation age {age:.2f}s (> {MOVE_TELEMETRY_MAX_AGE_S:.1f}s)"
        return ""

    def _motion_pose(self) -> tuple[float, float, float, bool, str]:
        x, y, yaw, vio = self._live_pose()
        ekf_ok = bool(getattr(getattr(self.world_model, "ekf", None), "initialized", False))
        room = str(getattr(self.world_model, "room_type", "") or "") if self.world_model is not None else ""
        return x, y, yaw, bool(vio or ekf_ok), room

    def _motion_surface(self) -> tuple[str, int]:
        floor = str(getattr(self.world_model, "floor_surface", "") or "") if self.world_model is not None else ""
        tier = int(getattr(self.navigator.gait, "tier", 0) or 0) if self.navigator.state.get("active") else 0
        return floor, tier

    def _on_motion_frame(self, frame: Any, rec: dict[str, Any]) -> None:
        """MotionCore thread callback: mirror what was actually written (flight log, safety, gait)."""
        h = float(frame.height) if frame.height is not None else float(self.active_cmd[2])
        self.active_cmd = (float(frame.ly), float(frame.turn), h)
        if abs(frame.ly) > 0.02 or abs(frame.turn) > 0.02:
            self.safety.mark_commanded_motion(frame.t)
        if rec:
            self.last_sent_axes = rec
        fr = self._follow_recorder
        if fr is not None:
            fr.on_frame(frame, rec)

    async def sit(self, client: Any, *, lease: Lease | None = None) -> dict[str, Any]:
        """Fold the legs: MotionCore's sit sequence (bit 59 -> 1) under `lease` (default this task's lease). Returns the
        real outcome: ok only if the fold latch went out on a confirmed send under that lease."""
        if self._check_live_tilt(client):
            await self._emit_event({"type": "action_blocked", "cmd": "sit", "reason": "tilt_interlock",
                                    "detail": self._tilt_interlock_detail or "Robot is tilted or picked up."})
            return {"ok": False, "reason": "tilt_interlock"}
        self._tracking_active = False
        self._release_track_lease()
        lease = lease or self._motion_lease("posture")
        if lease is None:
            return {"ok": False, "reason": "motion_owner_busy", "detail": self.motion_core.owner_reason() or "no motion lease"}
        self.motion_core.hold(lease)
        if not self.link.direct_ucp_plaintext:
            with contextlib.suppress(Exception):
                if client.telemetry.tracking_active:
                    await client.tracking.unlock_target(timeout=1.0)
                await client.motion.start_manual_camera_mode()
        # Latch already 1: only a FRESH BALANCING report authorizes a re-arm (0 first, so the robot sees a real 0 -> 1
        # fold edge). Without that evidence send nothing: the 0 would command a stand, and a STOP mid re-arm could
        # leave the robot standing. Plaintext mode has no posture telemetry, so it never re-arms.
        state, age = self._motion_robot_posture()
        rearm = state == int(RobotPostureState.BALANCING) and age <= 1.0
        if self.motion_core.wire_latch() == 1 and not rearm:
            return {"ok": False, "reason": "posture_unverified",
                    "detail": "fold latch already 1 and no fresh BALANCING report: not re-armed (posture unverified)"}
        res = await self.motion_core.sit(lease, rearm=rearm)
        if not res.ok:
            logger.info("sit not confirmed: %s %s", res.outcome, res.detail)
            return {"ok": False, "reason": res.outcome, "detail": res.detail}
        if self.eye_lighting is not None:
            with contextlib.suppress(Exception):
                await self.eye_lighting.restore_idle()
        return {"ok": True}

    async def operator_sit(self, client: Any, *, label: str = "operator sit") -> dict[str, Any]:
        """An operator's sit (trackpad, UI toolbar): ONE scoped manual lease taken before any await (it preempts
        autonomy and outranks the manual linger; no global STOP-then-reacquire), released in finally. A STOP at any
        point revokes it, so the sit can never fold after a later STOP. Returns the real outcome."""
        lease, why = self.motion_core.try_acquire(MANUAL, preempt=True, bind_task=False, linger_s=MANUAL_LINGER_S, label=label)
        if lease is None:
            return {"ok": False, "reason": "motion_owner_busy", "detail": why}
        try:
            return await self.sit(client, lease=lease)
        finally:
            self.motion_core.release(lease)

    async def _stand_up(self, *, stop_gen: int) -> bool:
        """MotionCore's stand sequence (bit 59 -> 0) under this task's lease; True only if confirmed on the wire.
        `stop_gen` is the STOP generation the stand REQUEST saw: a STOP since then refuses the lease atomically."""
        lease = self._motion_lease("posture", stop_gen=stop_gen)
        if lease is None:
            return False
        res = await self.motion_core.stand(lease)
        if not res.ok:
            logger.info("stand not confirmed: %s %s", res.outcome, res.detail)
        return res.ok

    def _ingress_lag(self) -> float:
        """How long data recently waited for the app loop after reaching the motor loop (added to observation ages)."""
        ep = getattr(self.link.client, "ucp", None)
        fn = getattr(ep, "ingress_lag_s", None)
        try:
            return float(fn()) if callable(fn) else 0.0
        except Exception:
            return math.inf

    def _motion_lease(self, owner: str = "drive", *, stop_gen: int | None = None) -> Lease | None:
        """This task's motion lease (nested moves share it), acquired for `owner` if the task has none yet.

        Executor moves run as exclusive motions, so they take over from other autonomy (`preempt=True`); manual
        drive and plant runs outrank them, and STOP / tilt revoke them."""
        amb = ambient_lease()
        if amb is not None and amb.core is self.motion_core:
            if amb.valid:
                return amb
            # This operation's lease was revoked (STOP, tilt, takeover): it may not grab a new one mid-move.
            logger.info("Motion refused for %s: lease revoked (%s)", owner, amb.why_invalid)
            return None
        lease, why = self.motion_core.try_acquire(owner, preempt=True, label=self._active_label if self._active_label != "idle" else owner,
                                                  stop_gen=stop_gen)
        if lease is None:
            logger.info("Motion refused for %s: %s", owner, why)
            return None
        set_ambient_lease(lease)
        return lease

    def drive_sticks(
        self,
        *,
        ly: float = 0.0,
        turn: float = 0.0,
        height: float | None = None,
        ry: float = 0.0,
        roll: float = 0.0,
        lx: float | None = None,
        rx: float | None = None,
        owner: str = "drive",
        lease: Lease | None = None,
    ) -> bool:
        """Legacy stick-unit move (unshaped) through MotionCore. `turn` lands on lx (physical) or rx (sim);
        explicit `lx`/`rx` are raw. False when the lease is gone (STOP, tilt, manual takeover)."""
        lease = lease or self._motion_lease(owner)
        if lease is None:
            return False
        if lx is not None or rx is not None:
            return self.motion_core.set_sticks(lease=lease, ly=ly, lx=lx or 0.0, rx=rx or 0.0, ry=ry, roll=roll, height=height)
        return self.motion_core.set_sticks(lease=lease, ly=ly, turn=turn, ry=ry, roll=roll, height=height)

    def drive_target(self, v_mps: float, omega_dps: float, *, height: float | None = None, owner: str = "drive",
                     lease: Lease | None = None, source: str = "") -> bool:
        """Physical-unit move (+omega = CCW/left) through MotionCore's plant inverse."""
        lease = lease or self._motion_lease(owner)
        if lease is None:
            return False
        return self.motion_core.set_target(v_mps, omega_dps, lease=lease, height=height, source=source or owner)

    def motion_hold(self) -> None:
        """Stop this task's motion now (keeps its lease for the next sub-move)."""
        amb = ambient_lease()
        if amb is not None and amb.core is self.motion_core:
            self.motion_core.hold(amb)

    def motion_height(self, height: float, *, owner: str = "drive", persist: bool = False) -> bool:
        """Body height. TEMPORARY by default (a producer's own raise) under this task's lease: it goes out only while
        that lease holds motion and ends with it (finish, STOP, takeover, reconnect, stall) or `motion_clear_height`.
        `persist=True` only for an explicit operator request: `MotionCore.set_operator_height` (no lease)."""
        if persist:
            return self.motion_core.set_operator_height(height)
        lease = self._motion_lease(owner)
        return lease is not None and self.motion_core.set_height(height, lease=lease)

    def motion_clear_height(self) -> bool:
        """End this task's own temporary stance (cleanup; nested legs share the lease): back to the operator height
        (the default when none). Never acquires a lease."""
        amb = ambient_lease()
        return amb is not None and amb.core is self.motion_core and self.motion_core.clear_height(amb)

    def motion_release(self) -> None:
        amb = ambient_lease()
        if amb is not None and amb.core is self.motion_core:
            self.motion_core.release(amb)
            set_ambient_lease(None)

    def manual_drive(self, *, ly: float, turn: float, height: float | None = None, ry: float = 0.0, roll: float = 0.0,
                     acquire: bool = True, persist: bool = False, floor: bool = False) -> bool:
        """Operator stick drive (WS joystick / trackpad): a manual lease, which preempts every autonomous producer.

        Stays raw sticks (the shaper already shaped them); MotionCore's clamps still apply. With `acquire=False`
        only an existing manual lease is used (a zero/idle frame never takes motion back from autonomy). `height`:
        `persist=True` = the operator's explicit choice (`set_operator_height`, outlives the lease); else a TEMPORARY
        lift under the manual lease, `floor=True` for an automatic one (carpet reverse lift / climb assist: never
        below the operator height). No height ends the manual lease's own lift."""
        from beni_droid.motion_core import MANUAL_LINGER_S

        lease = self._manual_lease
        if lease is None or not lease.valid:
            if not acquire:
                return False
            lease, why = self.motion_core.try_acquire("manual", preempt=True, bind_task=False, linger_s=MANUAL_LINGER_S, label="manual drive")
            self._manual_lease = lease
            if lease is None:
                logger.info("Manual drive refused: %s", why)
                return False
        if height is None or persist:
            self.motion_core.clear_height(lease)
        if height is not None and not (self.motion_core.set_operator_height(height) if persist
                                       else self.motion_core.set_height(height, lease=lease, floor_base=floor)):
            return False
        return self.motion_core.set_sticks(lease=lease, ly=ly, turn=turn, ry=ry, roll=roll, source="manual")

    def manual_lease(self) -> Lease | None:
        """The operator's manual lease (acquired if needed): manual preempts autonomy and plant runs."""
        from beni_droid.motion_core import MANUAL_LINGER_S

        if self._manual_lease is not None and self._manual_lease.valid:
            return self._manual_lease
        self._manual_lease, why = self.motion_core.try_acquire("manual", preempt=True, bind_task=False, linger_s=MANUAL_LINGER_S,
                                                               label="manual drive")
        if self._manual_lease is None:
            logger.info("Manual lease refused: %s", why)
        return self._manual_lease

    def manual_release(self) -> None:
        """End manual drive: neutral now (its temporary lift ends with the lease). A no-op for the axes when autonomy
        already took motion over, because the manual lease is no longer the holder."""
        lease, self._manual_lease = self._manual_lease, None
        if lease is not None:
            self.motion_core.release(lease)

    def _release_track_lease(self) -> None:
        if self._track_lease is not None:
            self.motion_core.release(self._track_lease)
            self._track_lease = None

    def _fire_beep_async(self, emotion: str, *, subtitle: str = "", expression: str = "") -> None:
        """Emit a droid chirp/LED ack asynchronously so audio synthesis NEVER stalls real-time motion!"""
        async def _beep() -> None:
            with contextlib.suppress(Exception):
                await self.emit_beep(emotion, subtitle=subtitle, expression=expression)

        if self._beep_task is not None and not self._beep_task.done():
            self._beep_task.cancel()
        self._beep_task = asyncio.create_task(_beep(), name=f"nav-beep:{emotion}")

    def record_pose_sample(self, *, room: str, x_m: float, y_m: float, yaw_deg: float, **_ignored: Any) -> None:
        self.navigator.record_pose_sample(room=room, x_m=x_m, y_m=y_m, yaw_deg=yaw_deg)

    def navigation_status(self) -> dict[str, Any]:
        return self.navigator.status()

    @property
    def in_flip_grace(self) -> bool:
        return self.safety.in_flip_grace

    @property
    def is_picked_up_or_tilted(self) -> bool:
        return self.safety.locked

    def _check_live_tilt(self, client: Any) -> bool:
        """Return True if tilt/pickup interlock is active right now (neutralizing motion immediately)."""
        t = getattr(client, "telemetry", None)
        p = float(getattr(t, "pitch_deg", 0.0) or 0.0) if t is not None else 0.0
        r = float(getattr(t, "roll_deg", 0.0) or 0.0) if t is not None else 0.0
        vel = float(getattr(t, "velocity_mps", 0.0) or 0.0) if t is not None else 0.0
        cmd_moving = abs(self.active_cmd[0]) > 0.04 or abs(self.active_cmd[1]) > 0.04
        return self.update_safety_interlock(p, r, velocity_mps=vel, commanding_motion=cmd_moving)

    def update_safety_interlock(
        self,
        pitch_deg: float,
        roll_deg: float,
        *,
        velocity_mps: float = 0.0,
        commanding_motion: bool = False,
        setdown_calm_s: float | None = None,
        now: float | None = None,
        **_ignored: Any,
    ) -> bool:
        """Delegate persistent hardware pickup/carry/shove/tilt interlock to SafetyInterlock."""
        is_sim_link = (getattr(self.link, "simulator", None) is not None) or (type(self.link).__name__ == "SimRobotLink")
        self.safety.is_physical = bool(getattr(self.link, "is_physical", False) and not is_sim_link)

        def _on_engage(_reason: str) -> None:
            self.motion_core.revoke_all("tilt/pickup interlock")
            if self.world_model is not None and hasattr(self.world_model, "ekf"):
                with contextlib.suppress(Exception):
                    self.world_model.ekf.invalidate("tilt_interlock")
            if self._social_task is not None and not self._social_task.done():
                self._social_task.cancel()

        locked = self.safety.update(
            pitch_deg,
            roll_deg,
            velocity_mps=velocity_mps,
            commanding_motion=commanding_motion,
            busy=self.busy,
            setdown_calm_s=setdown_calm_s,
            on_engage=_on_engage,
            now=now,
        )
        if locked:
            self.motion_core.revoke_all("tilt/pickup interlock")
        return locked

    def set_last_voice_identity(self, identity: dict[str, Any] | None) -> None:
        self._last_voice_identity = dict(identity) if isinstance(identity, dict) else None

    def grant_follow_authorization(self, auth: Any) -> None:
        """The one-use follow authorization of the current spoken turn (None clears it): `follow_auth.py`."""
        self._follow_auth = auth

    def take_follow_authorization(self, turn_id: int | None) -> Any:
        """Consume the pending follow authorization if it was minted for `turn_id` (it never serves twice); a plan of
        any other turn (quest resume, deck action, no turn) gets None and cannot use or spend it."""
        auth = self._follow_auth
        if auth is None or turn_id is None or getattr(auth, "turn_id", None) != turn_id:
            return None
        self._follow_auth = None
        return auth

    def set_sim_visual_identity(self, target_id: Any, person_id: str, age_group: str) -> bool:
        """SIMULATOR ONLY: what a face/appearance recognizer says about `target_id` NOW (`follow_identity.py` reads it
        only while the link is positively the simulator). Each call is ONE observation, dated now, but only when the
        recognizer could actually see that person now: EXACTLY ONE person detection with this id in a target list no
        older than the follow exemption accepts (`follow_identity.EVIDENCE_MAX_AGE_S`). Otherwise (not in view, a
        stale cached list, an ambiguous id) the injection is undated: no evidence. True = dated."""
        from beni_droid.follow_identity import EVIDENCE_MAX_AGE_S

        matches = [tg for tg in self._live_targets()
                   if getattr(tg, "target_id", None) == target_id and getattr(tg, "label", None) == "person"]
        age = self._motion_targets_age()
        seen = len(matches) == 1 and math.isfinite(age) and age <= EVIDENCE_MAX_AGE_S
        self._sim_visual_identity[target_id] = {"person_id": str(person_id), "age_group": str(age_group),
                                                "observed_at": time.monotonic() if seen else None}
        return seen

    @property
    def active_label(self) -> str:
        if self._active_task is not None and not self._active_task.done():
            return self._active_label
        if self._social_orient_active:
            return "facing_speaker"
        return "idle"

    @property
    def busy(self) -> bool:
        return bool(
            (self._active_task is not None and not self._active_task.done())
            or self._social_orient_active
        )

    # ------------------------------------------------------------------ places memory

    def _load_places(self) -> dict[str, dict[str, float]]:
        defaults = {"home": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}
        if not self._places_file.is_file():
            return defaults
        try:
            data = json.loads(self._places_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                defaults.update(data)
        except Exception:
            pass
        return defaults

    def _save_places(self) -> None:
        try:
            self._places_file.parent.mkdir(parents=True, exist_ok=True)
            self._places_file.write_text(json.dumps(self.places, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not persist places: %s", exc)

    def save_current_place(self, name: str) -> dict[str, Any]:
        key = name.strip().lower()
        if not key:
            return {"ok": False, "detail": "Empty place name"}
        if self.link.connected and self.link.client is not None:
            px, py, pyaw, is_vio = self._live_pose()
            if getattr(self.link, "is_physical", False) and not is_vio and not getattr(
                getattr(self.world_model, "ekf", None), "initialized", False
            ):
                return {"ok": False, "detail": "Waiting for 6-DoF VLoc pose lock before saving place"}
            spot = {"x": round(px, 3), "y": round(py, 3), "yaw_deg": round(pyaw, 1)}
        else:
            spot = {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
        self.places[key] = spot
        self._save_places()
        return {"ok": True, "name": key, "spot": spot}

    def delete_place(self, name: str) -> bool:
        key = name.strip().lower()
        if key in self.places and key != "home":
            del self.places[key]
            self._save_places()
            return True
        return False

    # ------------------------------------------------------------------ yaw calibration

    def _load_calibration(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "yaw_sign": 1.0,
            "calibrated": False,
            "measured_delta_deg": 0.0,
            "calibrated_at": None,
        }
        if not self._calibration_file.is_file():
            return defaults
        try:
            data = json.loads(self._calibration_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw_sign = float(data.get("yaw_sign", 1.0))
                defaults["yaw_sign"] = -1.0 if raw_sign < 0.0 else 1.0
                defaults["calibrated"] = bool(data.get("calibrated", False))
                defaults["measured_delta_deg"] = float(data.get("measured_delta_deg", 0.0))
                defaults["calibrated_at"] = data.get("calibrated_at")
        except Exception:
            pass
        return defaults

    def _save_calibration(self) -> None:
        try:
            self._calibration_file.parent.mkdir(parents=True, exist_ok=True)
            self._calibration_file.write_text(json.dumps(self._calibration, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not persist calibration: %s", exc)

    def calibration_status(self) -> dict[str, Any]:
        """Return current yaw calibration state."""
        return {
            "yaw_sign": float(self.yaw_sign),
            "calibrated": bool(self._calibration.get("calibrated", False)),
            "measured_delta_deg": float(self._calibration.get("measured_delta_deg", 0.0)),
            "calibrated_at": self._calibration.get("calibrated_at"),
        }

    def _current_yaw_deg(self) -> float:
        """Read current robot yaw in degrees from fused 6-DoF EKF pose, live telemetry, or simulator."""
        if self.link.client is None:
            return 0.0
        tel_yaw = float(self.link.client.telemetry.yaw_deg)
        if abs(tel_yaw) > 1e-3:
            return _wrap_angle_deg(tel_yaw)
        sim = getattr(self.link, "simulator", None)
        if sim is not None and hasattr(sim, "yaw_rad"):
            sim_yaw = math.degrees(float(sim.yaw_rad))
            if sim_yaw != 0.0:
                return _wrap_angle_deg(sim_yaw)
        if self.world_model is not None and float(getattr(self.world_model, "pose_confidence", 0.0) or 0.0) > 0.0:
            return _wrap_angle_deg(float(self.world_model.pose_yaw_deg))
        return 0.0

    async def calibrate_yaw(self) -> dict[str, Any]:
        """Auto-calibrate yaw steering sign with a gentle safe nudge so +degrees always turns LEFT."""
        if not self.link.connected or self.link.client is None:
            return {
                "ok": False,
                "reason": "not_connected",
                "detail": "Not connected to Beni.",
                **self.calibration_status(),
            }
        if self.link.direct_ucp_plaintext:
            detail = "Yaw calibration requires live telemetry (unavailable in direct-UCP plaintext mode)."
            await self.emit_beep("curious", subtitle="Yaw calibration needs BLE pairing!", expression="wink")
            await self._emit_event(
                {
                    "type": "action_blocked",
                    "cmd": "calibrate_yaw",
                    "reason": "plaintext_no_telemetry",
                    "detail": detail,
                }
            )
            return {"ok": False, "reason": "plaintext_no_telemetry", "detail": detail, **self.calibration_status()}

        client = self.link.client
        t = client.telemetry
        if t.charging:
            detail = "Cannot calibrate yaw while robot is charging."
            await self.emit_beep("alert", subtitle="Unplug to calibrate!", expression="")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "calibrate_yaw", "reason": "charging", "detail": detail}
            )
            return {"ok": False, "reason": "charging", "detail": detail, **self.calibration_status()}

        # On physical LZ110, `is_locked` is True while FOLDED — stand first if folded before checking `is_locked`!
        if t.robot_state == int(RobotPostureState.FOLDED):
            if not await self._ensure_standing():
                detail = "Robot must be standing to calibrate yaw."
                return {"ok": False, "reason": "not_standing", "detail": detail, **self.calibration_status()}
            t = client.telemetry

        if t.is_locked:
            detail = "Cannot calibrate yaw while robot is locked."
            await self.emit_beep("alert", subtitle="Unlock to calibrate!", expression="")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "calibrate_yaw", "reason": "locked", "detail": detail}
            )
            return {"ok": False, "reason": "locked", "detail": detail, **self.calibration_status()}

        if not await self._ensure_standing():
            detail = "Robot must be standing to calibrate yaw."
            return {"ok": False, "reason": "not_standing", "detail": detail, **self.calibration_status()}
        if client.telemetry.robot_state != int(RobotPostureState.BALANCING):
            detail = f"Robot is not balancing (state={client.telemetry.posture_name}); cannot calibrate yaw."
            return {"ok": False, "reason": "not_standing", "detail": detail, **self.calibration_status()}

        self.motion_hold()
        await asyncio.sleep(0.05)

        start_yaw = self._current_yaw_deg()
        use_visual = hasattr(self.link, "get_latest_jpeg")
        if use_visual:
            self.visual_reflex.reset(self.link.get_latest_jpeg())
        # Raw turn-stick nudge on the steering channel MotionCore drives (pure lx on physical, rx on sim): this
        # measures the stick's sign, so it must stay a raw stick (unshaped), not a plant-inverted target.
        is_phys = bool(getattr(self.link, "is_physical", False))
        nudge_val = 0.72 if is_phys else 0.45
        nudge_s = 0.46 if is_phys else 0.38
        t_end = time.monotonic() + nudge_s
        try:
            while time.monotonic() < t_end:
                if not self.drive_sticks(ly=0.0, turn=nudge_val, owner="calibrate"):
                    break
                if use_visual:
                    self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=True)
                await asyncio.sleep(0.04)
        finally:
            self.safety.mark_commanded_motion()
            self.motion_hold()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)

        await asyncio.sleep(0.15)
        if use_visual:
            self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=False)
        end_yaw = self._current_yaw_deg()
        delta_deg = _wrap_angle_deg(end_yaw - start_yaw)
        source = "telemetry"
        if abs(delta_deg) < 1.0 and use_visual and abs(self.visual_reflex.accumulated_yaw_deg) >= 1.5:
            delta_deg = float(self.visual_reflex.accumulated_yaw_deg)
            source = "visual_odometry"

        if abs(delta_deg) < 1.0:
            detail = f"Measured yaw delta ({delta_deg:.2f}°) too small to determine steering sign."
            return {
                "ok": False,
                "reason": "insufficient_yaw_delta",
                "detail": detail,
                "start_yaw_deg": round(start_yaw, 2),
                "end_yaw_deg": round(end_yaw, 2),
                "measured_delta_deg": round(delta_deg, 2),
                **self.calibration_status(),
            }

        # Standard right-handed yaw: +yaw_deg is CCW (physically LEFT), -yaw_deg is CW (physically RIGHT).
        # _drive_turn(+degrees) uses sign = -1.0 * yaw_sign.
        # If rx>0 produced delta_deg < 0 (turned RIGHT), then rx < 0 turns LEFT => yaw_sign = +1.0.
        # If rx>0 produced delta_deg > 0 (turned LEFT), then rx > 0 turns LEFT => yaw_sign = -1.0.
        new_yaw_sign = 1.0 if delta_deg < 0.0 else -1.0
        calibrated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.yaw_sign = new_yaw_sign
        self._calibration = {
            "yaw_sign": new_yaw_sign,
            "calibrated": True,
            "measured_delta_deg": round(delta_deg, 2),
            "source": source,
            "calibrated_at": calibrated_at,
        }
        self._save_calibration()

        await self.emit_beep("affirmative", subtitle=f"Yaw calibrated ({delta_deg:+.1f}° via {source})", expression="happy")
        await self._emit_event({"type": "calibration_updated", "calibration": self.calibration_status()})
        return {
            "ok": True,
            "yaw_sign": new_yaw_sign,
            "calibrated": True,
            "source": source,
            "start_yaw_deg": round(start_yaw, 2),
            "end_yaw_deg": round(end_yaw, 2),
            "measured_delta_deg": round(delta_deg, 2),
            "calibrated_at": calibrated_at,
            "calibration_file": str(self._calibration_file),
        }

    # ------------------------------------------------------------------ sound & eyes

    async def _play_eyes(self, expr: str, *, loops: int = 1) -> None:
        if not self.link.connected or self.link.client is None or self.link.direct_ucp_plaintext:
            return
        # On physical Beni, NEVER play stock expressions like `heart` (crimson red 255,20,95),
        # `angry` (fiery red-orange 255,35,0), or white-channel animations that cause red/white flicker!
        if getattr(self.link, "is_physical", False):
            if self.eye_lighting is not None:
                key = str(expr or "").strip().lower()
                hold_s = max(0.5, min(2.2, float(max(1, loops)) * 0.8)) if loops > 0 else None
                rgbw = (0, 32, 180, 0) if key == "sleepy" else (0, 145, 255, 0)
                with contextlib.suppress(Exception):
                    await self.eye_lighting.set_color(*rgbw, hold_sec=hold_s)
            return
        if self.eye_lighting is not None:
            with contextlib.suppress(Exception):
                await self.eye_lighting.play_expression(expr, loops=loops)
            return
        with contextlib.suppress(Exception):
            await self.link.client.eyes.play_expression(expr, loops=loops, brightness=self.config.eye_brightness)

    async def emit_beep(
        self,
        style: str = "affirmative",
        *,
        subtitle: str = "",
        expression: str | None = None,
        wait_robot: bool = False,
    ) -> DroidUtterance:
        """Synthesize (<3ms) and play a Star Wars droid beep on Beni + browser, synced with eyes."""
        utt = self.synth.synthesize(
            style,
            persona=self.config.droid_persona,
            volume=self.config.beep_volume,
        )
        self._last_activity_ts = time.monotonic()

        # Engage VAD self-echo guard using exact utterance duration (echo_guard_tail_ms in VAD adds the single tail pad!)
        if self._on_echo_guard is not None:
            self._on_echo_guard(utt.duration_s)

        # On physical Beni, drive unmistakable gapless `W=0` RGBW eye signals (ZERO white flash!):
        #   - Listening (wake heard): sustained bright Aqua-Cyan for the full listening window
        #   - YES (command accepted/running): bright Emerald Green pulse
        #   - NO (blocked/refused/error): bright Red-Orange pulse
        if getattr(self.link, "is_physical", False):
            if self.eye_lighting is not None:
                st_low = str(utt.style or "").strip().lower()
                ex_low = str(expression or "").strip().lower()
                if st_low == "listening" or ex_low == "listening":
                    await self.eye_lighting.show_listening(hold_sec=self.config.wake_listen_window_s)
                elif st_low in ("negative", "scared", "alert", "indignant", "sad", "sheepish") or ex_low in (
                    "no", "negative", "angry", "scared"
                ):
                    await self.eye_lighting.show_reject_no(hold_sec=max(1.35, utt.duration_s + 0.8))
                elif st_low in ("affirmative", "excited", "happy", "fanfare", "playful", "giggle", "owner_greet") or ex_low in (
                    "yes", "affirmative", "happy", "excited", "heart", "music_pulse"
                ):
                    await self.eye_lighting.show_confirm_yes(hold_sec=max(1.15, utt.duration_s + 0.6))
                elif expression not in ("", None):
                    await self.eye_lighting.set_color(0, 240, 210, 0, hold_sec=max(1.0, utt.duration_s + 0.5))
        elif expression not in ("", None):
            expr = expression if (expression in VALID_EXPRESSIONS) else STYLE_TO_EXPRESSION.get(utt.style, "happy")
            await self._play_eyes(expr, loops=1)

        # Notify web clients so browser plays audio immediately if enabled
        if self._on_beep is not None:
            with contextlib.suppress(Exception):
                await self._on_beep(utt, subtitle)

        # Stream PCM to Beni's physical speaker via nebi Speaker arbiter (skip if muted or plaintext mode)
        if (
            self.config.beep_volume > 0.001
            and self.config.speaker_output in ("robot", "both")
            and self.link.connected
            and self.link.client is not None
            and not self.link.direct_ucp_plaintext
        ):
            client = self.link.client

            async def _play_on_robot() -> None:
                try:
                    if self._on_echo_guard is not None:
                        self._on_echo_guard(utt.duration_s)
                    await client.speaker.play(utt.pcm48, owner="beni-droid", label=f"droid:{utt.style}")
                except Exception as exc:
                    logger.debug("Robot speaker play skipped: %s", exc)
                finally:
                    # Brief room-reverb tail guard once actual speaker playback finishes
                    if self._on_echo_guard is not None:
                        self._on_echo_guard(0.08)

            if wait_robot:
                await _play_on_robot()
            else:
                if self._beep_task is not None and not self._beep_task.done():
                    self._beep_task.cancel()
                self._beep_task = asyncio.create_task(_play_on_robot(), name="beni-droid-beep")

        return utt

    async def _emit_event(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "action_blocked" and self._active_blocked_sink is not None:
            self._active_blocked_sink.append(str(payload.get("detail") or payload.get("reason") or "blocked"))
        if self._on_event is not None:
            with contextlib.suppress(Exception):
                await self._on_event(payload)

    # ------------------------------------------------------------------ preemption & stop

    @staticmethod
    async def _cancel_and_drain(task: asyncio.Task[Any] | None) -> None:
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling() > 0:
                    raise

    def bump_stop_gen(self) -> int:
        """Synchronously advance external stop generation to fence queued/buffered launches."""
        self._stop_gen += 1
        return self._stop_gen

    async def _cancel_social_task(self) -> None:
        t = self._social_task
        await self._cancel_and_drain(t)
        if self._social_task is t:
            self._social_task = None
            self._social_orient_active = False

    async def _emit_stop_outcome(self, turn_id: int | None, cmd: str, done_detail: str, confirmed: Any,
                                 res: dict[str, Any], **extra: Any) -> None:
        """The turn outcome of a STOP-path plan: "succeeded" + `done_detail` only when `confirmed` is True (a neutral
        word was delivered); otherwise "failed" with STOP's detail, never a claimed stop."""
        if turn_id is None:
            return
        ok = confirmed is True
        detail = done_detail if ok else str(res.get("detail") or stop_detail(estop=cmd == "estop", confirmed=False))
        status = "succeeded" if ok else "failed"
        await self._emit_event({"type": "turn_outcome", "turn_id": turn_id, "status": status, "detail": detail,
                                "neutral_confirmed": ok, **extra,
                                "steps": [{"cmd": cmd, "status": status, "detail": detail}]})

    async def preempt_stop(self, *, estop: bool = False, beep: bool = True, user_stop: bool = True) -> dict[str, Any]:
        """Immediately halt all running motion/follow/navigation tasks (<5 ms!)."""
        my_launch = self._launch_gen
        confirmed: bool | None = None
        if user_stop:
            self._stop_gen += 1
            # STOP/E-STOP: every motion lease is revoked and the motor thread sends neutral at once; STOP then waits
            # (briefly, without blocking the loop) for a neutral word confirmed on the current connection. "Stopped"
            # is only claimed when that confirmation arrived.
            if estop:
                self.motion_core.revoke_all("E-STOP")
            else:
                confirmed = await self.motion_core.confirm_stop("STOP")
        # Internal preemption (a new launch) revokes nothing globally: the cancelled task's task-bound lease dies with
        # it, and the launcher won priority arbitration before getting here (manual / plant are never revoked).
        self._tracking_active = False
        self._release_track_lease()
        self._flip_grace_until = 0.0
        await self._cancel_social_task()
        t_beep = self._beep_task
        await self._cancel_and_drain(t_beep)
        if self._beep_task is t_beep:
            self._beep_task = None
        t_act = self._active_task
        await self._cancel_and_drain(t_act)
        if self._active_task is t_act:
            self._active_task = None
            self._active_label = "idle"
        # If an internal preemption was overtaken by a newer launch, stop here so we never
        # overwrite the winner's motion/camera/eye state!
        if not user_stop and self._launch_gen != my_launch:
            return {"ok": True, "estop": estop, "superseded": True}
        self._last_activity_ts = time.monotonic()
        self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
        if self._nav_state.get("active"):
            self._nav_state.update(
                {
                    "active": False,
                    "status": "cancelled",
                    "detail": "Navigation cancelled by stop command",
                    "updated_ts": round(time.time(), 2),
                }
            )
            await self._emit_event({"type": "nav_updated", "navigation": self.navigation_status()})

        if self.link.connected and self.link.client is not None:
            client = self.link.client
            if estop:
                with contextlib.suppress(Exception):
                    confirmed = bool(await self.motion_core.emergency_stop())
            if not self.link.direct_ucp_plaintext:
                with contextlib.suppress(Exception):
                    if client.telemetry.tracking_active:
                        await client.tracking.unlock_target(timeout=1.0)
                    await client.motion.start_manual_camera_mode()

        if self.eye_lighting is not None and not estop:
            with contextlib.suppress(Exception):
                await self.eye_lighting.restore_idle()

        if estop and confirmed is None:
            confirmed = bool(await self.motion_core.confirm_stop("E-STOP"))
        detail = stop_detail(estop=estop, confirmed=confirmed, user_stop=user_stop)
        if beep:
            await self.emit_beep("alert", subtitle=detail + ("" if detail.endswith(".") else "!"), expression="" if not estop else "angry")

        await self._emit_event({"type": "action_state", "state": "idle", "detail": "estop" if estop else "stopped",
                                "neutral_confirmed": confirmed, "message": detail})
        return {"ok": True, "estop": estop, "neutral_confirmed": confirmed, "detail": detail}

    async def run_exclusive_motion(
        self, label: str, coro_fn: Callable[[], Awaitable[Any]]
    ) -> Any:
        """Run an exclusive motor operation under `_exec_lock` & `_active_task` so STOP always preempts it."""
        stop_gen = self._stop_gen
        # Priority arbitration before touching anyone else's motion: an autonomous launch never cancels manual drive
        # (or its linger) or an exclusive plant run; a plant run needs idle motion.
        owner = "plant" if label.startswith("plant:") else "drive"
        why = self.motion_core.arbitration_refusal(owner, preempt=True, own=ambient_lease())
        if why:
            await self._emit_event({"type": "action_blocked", "cmd": label, "reason": "motion_owner_busy", "detail": why})
            return {"ok": False, "refused": why, "label": label}
        self._launch_gen += 1
        my_launch = self._launch_gen

        has_active = self._active_task is not None and not self._active_task.done()
        has_social = self._social_task is not None and not self._social_task.done()
        if has_active or has_social or self._tracking_active:
            await self.preempt_stop(estop=False, beep=False, user_stop=False)

        # Fence: abort if STOP/E-STOP OR a newer motion launch superseded us while awaiting cleanup!
        if self._stop_gen != stop_gen or self._launch_gen != my_launch:
            return {"ok": False, "cancelled": True, "label": label}

        # Drain any task that snuck in before registering ours
        while self._active_task is not None and not self._active_task.done():
            await self._cancel_and_drain(self._active_task)
            if self._stop_gen != stop_gen or self._launch_gen != my_launch:
                return {"ok": False, "cancelled": True, "label": label}

        result_box: dict[str, Any] = {"value": None}

        async def _run() -> None:
            _fresh_operation_lease()
            async with self._exec_lock:
                if self._stop_gen != stop_gen or self._launch_gen != my_launch:
                    result_box["value"] = {"ok": False, "cancelled": True, "label": label}
                    return
                self._active_label = label
                try:
                    result_box["value"] = await coro_fn()
                finally:
                    self._active_label = "idle"
                    self._last_activity_ts = time.monotonic()

        task = asyncio.create_task(_run(), name=f"motion:{label}")
        self._active_task = task
        try:
            await task
            return result_box["value"]
        except asyncio.CancelledError:
            # Distinguish outer caller cancellation (e.g. service shutdown cancelling _world_task)
            # from inner STOP preemption (preempt_stop cancelling `task` while caller stays alive).
            cur = asyncio.current_task()
            if cur is not None and cur.cancelling() > 0:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                raise
            return {"ok": False, "cancelled": True, "label": label}

    # ------------------------------------------------------------------ plan execution

    async def execute_plan(
        self, plan: DroidPlan, *, turn_id: int | None = None, utterance_ms: int = 1200
    ) -> dict[str, Any]:
        """Run a planned Star Wars response + action sequence (serialized & preemptible).

        Every plan passes the fail-closed voice gate first (`voice_gate.apply_voice_gate`, by the plan's transcript):
        a plan whose words hold any stop/cancel/negation token dispatches only stop and motion-free actions, whatever
        produced it (voice turn, System-2 instruction, quest resume, deck)."""
        was_ignored = plan.ignored
        apply_voice_gate(plan, where="execute_plan")
        if plan.ignored and not was_ignored:
            detail = f"Safety refusal: stop/negation word in the turn, no motion (refused: {', '.join(plan.gate_dropped)})"
            await self._emit_event({"type": "action_blocked", "cmd": (plan.gate_dropped or [""])[0],
                                    "reason": "voice_negation_refusal", "detail": detail})
            if turn_id is not None:
                await self._emit_event({"type": "turn_outcome", "turn_id": turn_id, "status": "blocked", "detail": detail,
                                        "steps": [{"cmd": c, "status": "blocked", "detail": "safety refusal"}
                                                  for c in plan.gate_dropped]})
            return {"ok": False, "refused": detail, "actions": []}
        self._last_activity_ts = time.monotonic()
        self._last_utterance_ms = max(300, int(utterance_ms or 1200))
        self._last_transcript = plan.transcript or ""

        # Safety stop / estop runs synchronously & immediately without queueing behind _exec_lock
        # Their turn outcome is "succeeded" ONLY when a neutral word was confirmed delivered on the current connection
        # (`_stop_outcome`); otherwise it is "failed" with STOP's own detail ("STOP requested, neutral not confirmed.").
        if any(a.cmd == "estop" for a in plan.actions):
            res = await self.preempt_stop(estop=True, beep=True)
            await self._emit_stop_outcome(turn_id, "estop", "Emergency stop executed", res.get("neutral_confirmed"), res)
            return res
        if plan.actions and all(a.cmd == "stop" for a in plan.actions):
            res = await self.preempt_stop(estop=False, beep=True)
            await self._emit_stop_outcome(turn_id, "stop", "Stopped immediately", res.get("neutral_confirmed"), res)
            return res
        if plan.actions and all(a.cmd == "stop_follow" for a in plan.actions):
            # Follow cancellation takes STOP's unconditional path (never queued behind the running task), then reports
            # the follow's ending neutral as before. Either confirmation proves a neutral word reached the robot.
            res = await self.preempt_stop(estop=False, beep=True)
            neutral = await self._stop_follow_neutral()
            await self._emit_stop_outcome(turn_id, "stop_follow", "Stopped following",
                                          res.get("neutral_confirmed") is True or neutral is True, res,
                                          follow_neutral_confirmed=neutral)
            return {**res, "follow_neutral_confirmed": neutral}
        if plan.actions and all(a.cmd == "stop_patrol" for a in plan.actions):
            res = await self.preempt_stop(estop=False, beep=False)
            if self._on_patrol_control is not None:
                ctrl_res = self._on_patrol_control("stop")
                if asyncio.iscoroutine(ctrl_res):
                    await ctrl_res
            await self.emit_beep("affirmative", subtitle=plan.subtitle or "Patrol paused!", expression="cool")
            if turn_id is not None:
                await self._emit_event(
                    {"type": "turn_outcome", "turn_id": turn_id, "status": "succeeded", "detail": "Patrol paused (progress saved)", "steps": [{"cmd": "stop_patrol", "status": "succeeded", "detail": "Patrol paused"}]}
                )
            return {"ok": True, "patrol": "stopped", **res}

        # Snapshot STOP generation BEFORE waiting on _exec_lock so a queued plan never survives STOP!
        stop_gen = self._stop_gen
        async with self._exec_lock:
            if self._stop_gen != stop_gen:
                if turn_id is not None:
                    await self._emit_event(
                        {"type": "turn_outcome", "turn_id": turn_id, "status": "cancelled", "detail": "Cancelled by STOP while queued", "steps": []}
                    )
                return {"ok": False, "cancelled": True, "detail": "Stopped before motion start"}
            # A bare wake-up chirp ("Beni" -> beep / face_speaker+beep) MUST NOT cancel an already-running
            # real motion task (e.g. the owner's "jump twice" interrupted by a child shouting "Beni" 1s later!).
            is_wake_beep_only = (
                bool(plan.actions)
                and all(a.cmd in ("beep", "face_speaker") for a in plan.actions)
                and any(a.cmd == "beep" for a in plan.actions)
            )
            if is_wake_beep_only and self._active_task is not None and not self._active_task.done():
                utt = await self.emit_beep(
                    plan.beep_style or plan.mood or "listening",
                    subtitle=plan.subtitle,
                    expression=plan.expression,
                )
                if turn_id is not None:
                    await self._emit_event(
                        {
                            "type": "turn_outcome",
                            "turn_id": turn_id,
                            "status": "succeeded",
                            "detail": f"Chirp only (kept running '{self._active_label}')",
                            "steps": [{"cmd": "beep", "status": "succeeded", "detail": "Non-preempting chirp"}],
                        }
                    )
                return {"ok": True, "synth_ms": utt.synth_ms, "actions": [], "non_preempting": True}

            # Only advance _launch_gen for real motion plans (never for non-preempting wake chirps or speech-only replies)
            if plan.actions:
                self._launch_gen += 1
            my_launch = self._launch_gen

            # Priority arbitration: a plan never cancels manual drive (or its linger) or an exclusive plant run.
            if plan.actions:
                why = self.motion_core.arbitration_refusal("drive", preempt=True)
                if why:
                    await self._emit_event({"type": "action_blocked", "cmd": plan.actions[0].cmd, "reason": "motion_owner_busy", "detail": why})
                    if turn_id is not None:
                        await self._emit_event({"type": "turn_outcome", "turn_id": turn_id, "status": "blocked", "detail": why, "steps": []})
                    return {"ok": False, "refused": why, "actions": []}
            # Cancel any passive social-orient task or running movement before starting the new plan
            await self._cancel_social_task()
            if self._stop_gen != stop_gen or self._launch_gen != my_launch:
                return {"ok": False, "cancelled": True, "detail": "Stopped before motion start"}
            if plan.actions and self._active_task is not None and not self._active_task.done():
                await self._cancel_and_drain(self._active_task)  # its lease dies with the task: MotionCore neutralizes

            # For safety-gated flips, defer YES beep/green eyes until safety passes (avoid YES->NO whiplash).
            has_flip_only = bool(plan.actions) and all(a.cmd == "flip" for a in plan.actions)
            if has_flip_only:
                utt = self.synth.synthesize("affirmative", persona=self.config.droid_persona, volume=self.config.beep_volume)
            else:
                utt = await self.emit_beep(
                    plan.beep_style or plan.mood or "affirmative",
                    subtitle=plan.subtitle,
                    expression=plan.expression,
                )

            # Fence: if STOP/E-STOP or a newer launch fired while awaiting the ack beep, abort BEFORE starting motion!
            if self._stop_gen != stop_gen or self._launch_gen != my_launch:
                if turn_id is not None:
                    await self._emit_event(
                        {"type": "turn_outcome", "turn_id": turn_id, "status": "cancelled", "detail": "Cancelled by STOP before motion", "steps": []}
                    )
                return {"ok": False, "cancelled": True, "synth_ms": utt.synth_ms, "actions": []}

            if not plan.actions:
                if turn_id is not None:
                    await self._emit_event(
                        {"type": "turn_outcome", "turn_id": turn_id, "status": "succeeded", "detail": "Beep response played", "steps": []}
                    )
                return {"ok": True, "synth_ms": utt.synth_ms, "actions": []}

            # Run the action sequence as an interruptible background task
            label = " -> ".join(a.cmd for a in plan.actions)
            self._active_label = label
            self._active_task = asyncio.create_task(
                self._run_sequence(plan.actions, label, turn_id=turn_id), name=f"droid-act:{label}"
            )
            return {"ok": True, "synth_ms": utt.synth_ms, "actions": [a.to_dict() for a in plan.actions], "label": label}

    async def _run_sequence(self, actions: list[DroidAction], label: str, *, turn_id: int | None = None) -> None:
        _fresh_operation_lease()
        from beni_droid.follow_auth import set_plan_turn

        set_plan_turn(turn_id)  # this task's turn: a follow authorization serves only the turn it was minted for
        await self._emit_event({"type": "action_state", "state": "running", "label": label})
        t_seq0 = time.perf_counter()
        step_results: list[dict[str, Any]] = []
        blocked_details: list[str] = []
        self._active_blocked_sink = blocked_details
        try:
            for idx, action in enumerate(actions):
                self._active_label = f"{action.cmd} ({idx + 1}/{len(actions)})"
                await self._emit_event(
                    {"type": "action_step", "step": idx + 1, "total": len(actions), "cmd": action.cmd, "args": action.args}
                )
                before_blocks = len(blocked_details)
                t_step0 = time.perf_counter()
                await self._execute_one(action)
                step_ms = round((time.perf_counter() - t_step0) * 1000.0)
                if len(blocked_details) > before_blocks:
                    step_results.append({"cmd": action.cmd, "status": "blocked", "detail": blocked_details[-1], "ms": step_ms})
                else:
                    step_results.append({"cmd": action.cmd, "status": "succeeded", "detail": f"OK ({step_ms} ms)", "ms": step_ms})

            total_ms = round((time.perf_counter() - t_seq0) * 1000.0)
            if blocked_details:
                status = "blocked"
                detail = "; ".join(blocked_details)
            else:
                status = "succeeded"
                detail = f"Completed {len(actions)} action(s) in {total_ms / 1000.0:.2f}s"
            if turn_id is not None:
                await self._emit_event(
                    {"type": "turn_outcome", "turn_id": turn_id, "status": status, "detail": detail, "steps": step_results}
                )
        except asyncio.CancelledError:
            self.motion_hold()
            if turn_id is not None:
                await self._emit_event(
                    {"type": "turn_outcome", "turn_id": turn_id, "status": "cancelled", "detail": "Interrupted by newer command or stop", "steps": step_results}
                )
            raise
        except Exception as exc:
            logger.warning("Droid action %s failed: %s", label, exc)
            await self.emit_beep("sad", subtitle=f"Oops: {exc}"[:60], expression="")
            await self._emit_event({"type": "action_error", "label": label, "error": str(exc)})
            if turn_id is not None:
                await self._emit_event(
                    {"type": "turn_outcome", "turn_id": turn_id, "status": "failed", "detail": str(exc), "steps": step_results}
                )
        finally:
            if self._active_blocked_sink is blocked_details:
                self._active_blocked_sink = None
            self._active_label = "idle"
            await self._emit_event({"type": "action_state", "state": "idle", "label": "idle"})

    async def _ensure_standing(self, force: bool = False) -> bool:
        """Ensure Beni is standing before walking, jumping, flipping, or following."""
        entry_gen = self._stop_gen  # before the first await: a STOP during any wait below voids this request
        if not self.link.connected or self.link.client is None:
            return False
        client = self.link.client
        if self.link.direct_ucp_plaintext:
            if force or self.allow_blind_plaintext_motion:
                return await self._stand_up(stop_gen=entry_gen)
            detail = (
                "Direct-UCP plaintext mode has no live posture telemetry. "
                "Pair via BLE for full telemetry, or enable blind UCP motion mode."
            )
            await self.emit_beep("curious", subtitle="BLE pairing needed (or enable blind UCP mode)", expression="")
            await self._emit_event(
                {
                    "type": "action_blocked",
                    "cmd": "stand",
                    "reason": "plaintext_blind_motion",
                    "detail": detail,
                }
            )
            return False
        t = client.telemetry
        # Persistent hardware tilt/pickup interlock (operates independently of pet autonomy!)
        if self.update_safety_interlock(float(getattr(t, "pitch_deg", 0.0) or 0.0), float(getattr(t, "roll_deg", 0.0) or 0.0)):
            await self.emit_beep("scared", subtitle="Tilted/airborne — legs locked!", expression="")
            await self._emit_event(
                {
                    "type": "action_blocked",
                    "cmd": "motion",
                    "reason": "tilt_interlock",
                    "detail": self._tilt_interlock_detail or "Robot is tilted or picked up.",
                }
            )
            return False
        if t.charging or (t.is_locked and t.robot_state != int(RobotPostureState.FOLDED)):
            await self.emit_beep("sad", subtitle="Unplug USB-C or unlock to move!", expression="")
            await self._emit_event(
                {
                    "type": "action_blocked",
                    "cmd": "stand",
                    "reason": "charging" if t.charging else "locked",
                    "detail": "Robot is charging or locomotion-locked.",
                }
            )
            return False
        # Verify posture freshness on real Zenoh telemetry (ignore when mock/sim omits robot_state_ts)
        rs_ts = getattr(t, "robot_state_ts", None)
        if rs_ts is not None and getattr(self.link, "is_physical", False):
            def _is_stale_rs(ts_val: Any) -> bool:
                f = float(ts_val or 0.0)
                if f == 0.0:
                    return True
                now_m = time.monotonic()
                traced = self._observation_age(STATUS_TOPIC)  # the observation's age, not nebi's decode stamp
                return (now_m > f and (now_m - f) > 5.0) or (traced is not None and traced > 5.0)

            if _is_stale_rs(rs_ts):
                # Wait briefly for a fresh posture report after connect/reconnect
                wait_dl = time.monotonic() + 1.2
                while time.monotonic() < wait_dl and _is_stale_rs(getattr(client.telemetry, "robot_state_ts", 0.0)):
                    await asyncio.sleep(0.05)
                t = client.telemetry
                if _is_stale_rs(getattr(t, "robot_state_ts", 0.0)):
                    await self._emit_event(
                        {"type": "action_blocked", "cmd": "stand", "reason": "stale_posture", "detail": "Waiting for fresh posture telemetry after reconnect."}
                    )
                    return False
        if t.robot_state == int(RobotPostureState.BALANCING):
            return True
        if t.robot_state in (int(RobotPostureState.FOLDED), -1, int(RobotPostureState.MOTOR_RESET), int(RobotPostureState.JOINT_POS_CTRL)):
            self.safety.grant_posture_grace(3.0)
            if t.robot_state in (int(RobotPostureState.FOLDED), -1):
                if not await self._stand_up(stop_gen=entry_gen):
                    return False
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if self._check_live_tilt(client):
                    return False
                if client.telemetry.robot_state == int(RobotPostureState.BALANCING):
                    return True
                await asyncio.sleep(0.08)
            if client.telemetry.robot_state != int(RobotPostureState.BALANCING):
                await self.emit_beep("sheepish", subtitle="Couldn't stand up!", expression="")
                await self._emit_event(
                    {
                        "type": "action_blocked",
                        "cmd": "stand",
                        "reason": "stand_timeout",
                        "detail": f"Stand-up did not reach BALANCING within 5.0s (state={client.telemetry.robot_state}).",
                    }
                )
                return False
        # Transient/fault states (FOLDING, FLIPPING, FAULT, etc.): do not return True blindly!
        await self._emit_event(
            {
                "type": "action_blocked",
                "cmd": "stand",
                "reason": "posture_not_ready",
                "detail": f"Robot posture not ready for motion (state={t.robot_state}).",
            }
        )
        return False

    async def _check_flip_safety(self, force: bool = False, *, allow_folded_lock: bool = False) -> bool:
        """Pre-stunt hardware safety gate for flips (plaintext guard, tilt, battery, charging/lock, clearance, kids)."""
        if not self.link.connected or self.link.client is None:
            return False
        if not force and getattr(self.link, "direct_ucp_plaintext", False):
            await self.emit_beep("curious", subtitle="BLE pairing required for safe flips!", expression="")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "flip", "reason": "plaintext_no_telemetry", "detail": "Cannot verify battery/tilt/clearance for flip in direct-UCP plaintext mode."}
            )
            return False
        t = self.link.client.telemetry

        if self.update_safety_interlock(float(getattr(t, "pitch_deg", 0.0) or 0.0), float(getattr(t, "roll_deg", 0.0) or 0.0)):
            await self.emit_beep("negative", subtitle="Tilted — flip blocked!", expression="no")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "flip", "reason": "tilt_interlock", "detail": self._tilt_interlock_detail}
            )
            return False

        is_folded_idle = allow_folded_lock and getattr(t, "robot_state", None) == int(RobotPostureState.FOLDED)
        if t.charging or (t.is_locked and not is_folded_idle):
            reason = "charging" if t.charging else "locked"
            subtitle = "Can't flip while charging!" if t.charging else "Can't flip while locked!"
            detail = (
                "Robot is charging — unplug USB-C/dock before flipping."
                if t.charging
                else "Robot locomotion is locked — unlock before flipping."
            )
            await self.emit_beep("negative", subtitle=subtitle, expression="no")
            await self._emit_event({"type": "action_blocked", "cmd": "flip", "reason": reason, "detail": detail})
            return False

        if not force and t.battery_soc < FLIP_MIN_BATTERY_SOC:
            subtitle = f"Low battery ({t.battery_soc}%) — flip blocked!"
            detail = f"Battery at {t.battery_soc}% is below the official {FLIP_MIN_BATTERY_SOC}% flip safety threshold."
            await self.emit_beep("negative", subtitle=subtitle, expression="no")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "flip", "reason": "low_battery", "detail": detail}
            )
            return False

        # Official HMS active-fault check (0xF0010005 <25%, 0xF0030401 tipped, motor stall/overtemp, OTA upgrade)
        hms_sum = summarize_hms_alerts(getattr(t, "hms_alerts", None))
        if hms_sum["motion_blocked"] or (not force and hms_sum["stunts_blocked"]):
            detail = hms_sum["motion_block_reason"] or hms_sum["stunt_block_reason"]
            await self.emit_beep("negative", subtitle="HMS fault — flip blocked!", expression="no")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "flip", "reason": "hms_fault_blocked", "detail": detail}
            )
            return False

        if not force and 0 < t.obstacle_cm < FLIP_MIN_CLEARANCE_CM:
            subtitle = f"Obstacle at {t.obstacle_cm}cm — too tight to flip!"
            detail = f"Ultrasonic clearance {t.obstacle_cm} cm is below the {FLIP_MIN_CLEARANCE_CM} cm flip radius."
            await self.emit_beep("negative", subtitle=subtitle, expression="no")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "flip", "reason": "obstacle_too_close", "detail": detail}
            )
            return False

        # On LZ110 where obstacle_cm==0, verify visual clearance before autonomous flip!
        if not force and t.obstacle_cm == 0 and self._visual_guard_active() and hasattr(self.link, "get_latest_jpeg"):
            cl = analyze_clearance(self.link.get_latest_jpeg())
            if cl.blocked_front or not cl.valid:
                subtitle = "Front view blocked/unclear — flip blocked!"
                detail = f"Visual clearance unsafe for flip ({cl.reason})."
                await self.emit_beep("negative", subtitle=subtitle, expression="no")
                await self._emit_event(
                    {"type": "action_blocked", "cmd": "flip", "reason": "visual_clearance_unsafe", "detail": detail}
                )
                return False

        # Identity-aware child & close-person flip clearance:
        # - Physical Beni's firmware estimates distance_m assuming adult height (~1.75m), so a small child
        #   at ~0.85m right in front of the lens can report dist~1.6-1.8m while filling a huge, wide box.
        # - An ADULT standing 1.4-1.9m away naturally has bbox_h=0.73-0.95 on a 20cm-tall floor camera,
        #   which is >3x Beni's 0.45m flip footprint and completely safe — NEVER falsely block known adults
        #   or normal-width people at 1.4-1.9m!
        if not force:
            targets = list(getattr(t, "targets", []) or [])
            wm_people = list(getattr(self.world_model, "people", []) or []) if self.world_model is not None else []
            active_tracks = getattr(self.person_binder, "_active_tracks", {}) if self.person_binder is not None else {}
            profiles = getattr(self.person_binder, "_profiles", {}) if self.person_binder is not None else {}

            def _resolve_target_identity(tg_obj: Any) -> tuple[str, str]:
                """Return (person_id, age_group) for an onboard target using target fields, person_binder, and world_model."""
                ag = str(getattr(tg_obj, "age_group", "") or "").strip().lower()
                pid = str(getattr(tg_obj, "known_identity", "") or "").strip().lower()
                tid_raw = getattr(tg_obj, "track_id", getattr(tg_obj, "target_id", None))
                if not pid and tid_raw is not None and int(tid_raw) in active_tracks:
                    pid = str(active_tracks[int(tid_raw)].get("person_id") or "").strip().lower()
                if pid and pid in profiles and not ag:
                    ag = str(profiles[pid].get("age_group") or "").strip().lower()
                if not ag and wm_people and tid_raw is not None:
                    for wp in wm_people:
                        if isinstance(wp, dict) and wp.get("target_id") == tid_raw:
                            if not pid:
                                pid = str(wp.get("person_id") or wp.get("known_identity") or "").strip().lower()
                            ag = str(wp.get("age_group") or "").strip().lower()
                            break
                if pid in CHILD_PERSON_IDS:
                    ag = "child"
                elif pid in ADULT_PERSON_IDS:
                    ag = "adult"
                return pid, ag

            visible_safe_children: set[str] = set()
            close_reason: str | None = None
            close_detail = ""
            for tg in targets:
                if str(getattr(tg, "label", "")).lower() not in ("", "person"):
                    continue
                dist_m = float(getattr(tg, "distance_m", 9.0) or 9.0)
                bbox_h = float(getattr(tg, "height", 0.0) or 0.0)
                bbox_w = float(getattr(tg, "width", 0.0) or 0.0)
                cx = float(getattr(tg, "x", getattr(tg, "cx", 0.5)) or 0.5)
                centered = abs(cx - 0.5) <= 0.36
                pid, age_group = _resolve_target_identity(tg)
                is_known_child = age_group == "child"
                is_known_adult = age_group == "adult"

                # 1. Universal hard collision radius: anyone < 0.70m is physically right next to Beni!
                if 0.0 < dist_m < 0.70:
                    close_reason = "child_too_close" if is_known_child else "person_too_close"
                    who = pid.title() if pid else "person"
                    close_detail = f"Blocked flip: {who} within 0.70m safety radius (dist={dist_m:.2f}m)."
                    break

                # 2. Known child (household roster children): 1.05m radius OR centered oversized box (firmware distance overestimate)
                if is_known_child:
                    if 0.0 < dist_m < 1.05 or (centered and bbox_h >= 0.82 and dist_m < 1.60):
                        close_reason = "child_too_close"
                        who = pid.title() if pid else "child"
                        close_detail = (
                            f"Blocked flip: {who} too close in view (dist={dist_m:.2f}m, bbox={bbox_w:.2f}x{bbox_h:.2f})."
                        )
                        break
                    if pid:
                        visible_safe_children.add(pid)
                    continue

                # 3. Known adult (household roster adults): firmware distance_m IS calibrated for adult height —
                #    already checked <0.70m above; do NOT false-block adults standing 1.4-1.9m away!
                if is_known_adult:
                    continue

                # 4. Unidentified person: block if < 0.80m OR centered AND wide+tall right in front of lens
                #    (a close toddler/person filling width>=0.48 & height>=0.75, vs a narrow 1.7m adult at width~0.28).
                if 0.0 < dist_m < 0.80:
                    close_reason = "person_too_close"
                    close_detail = f"Blocked flip: person within 0.80m safety radius (dist={dist_m:.2f}m)."
                    break
                if centered and ((bbox_w >= 0.48 and bbox_h >= 0.75 and dist_m < 1.80) or (bbox_h >= 0.94 and dist_m < 1.25)):
                    close_reason = "child_too_close"
                    close_detail = (
                        f"Blocked flip: close person/child filling frame (dist={dist_m:.2f}m, bbox={bbox_w:.2f}x{bbox_h:.2f})."
                    )
                    break

            # 5. Fresh NPC spatial blackboard check (<= 4.0s, < 0.90m) ONLY for children not already safely seen farther away!
            if not close_reason and self.npc_director is not None:
                bb = self.npc_director.blackboard
                for pid in CHILD_PERSON_IDS:
                    if pid in visible_safe_children:
                        continue
                    b = bb.where_is(pid)
                    if b and float(b.get("age_s", 99.0)) <= 4.0:
                        d_bb = math.hypot(float(b["x_m"]) - bb.pose_x_m, float(b["y_m"]) - bb.pose_y_m)
                        if 0.0 < d_bb < 0.90:
                            close_reason = "child_too_close"
                            close_detail = f"Blocked flip: {pid.title()} just located {d_bb:.2f}m away in room memory."
                            break
            if close_reason:
                await self.emit_beep("sheepish", subtitle=close_detail[:64], expression="")
                await self._emit_event(
                    {
                        "type": "action_blocked",
                        "cmd": "flip",
                        "reason": close_reason,
                        "detail": close_detail,
                    }
                )
                return False

        return True

    async def _execute_one(self, action: DroidAction) -> None:
        cmd = action.cmd
        args = action.args or {}

        if cmd == "beep":
            await self.emit_beep(str(args.get("style", "playful")))
            return

        if cmd == "volume":
            if "level" in args and args["level"] is not None:
                new_vol = float(args["level"])
            else:
                new_vol = float(self.config.beep_volume) + float(args.get("delta", -0.15))
            self.config.beep_volume = round(max(0.0, min(0.95, new_vol)), 2)
            label = "Muted" if self.config.beep_volume <= 0.001 else f"Volume {int(self.config.beep_volume * 100)}%"
            await self.emit_beep("listening", subtitle=label, expression="cool")
            await self._emit_event({"type": "settings_updated", "settings": self.config.public_summary()})
            return

        if cmd == "eyes":
            if "auto" in args and args["auto"] is not None and bool(args["auto"]):
                if self.eye_lighting is not None:
                    st = await self.eye_lighting.set_auto(True)
                    await self._emit_event({"type": "eye_lighting_updated", "eye_lighting": st})
                else:
                    self.config.auto_eye_brightness = True
                await self._emit_event({"type": "settings_updated", "settings": self.config.public_summary()})
                await self.emit_beep("affirmative", subtitle="Auto eye brightness ON", expression="happy")
                return
            if "brightness" in args and args["brightness"] is not None:
                new_b = float(args["brightness"])
            else:
                base = self.eye_lighting.effective_brightness if self.eye_lighting is not None else float(self.config.eye_brightness)
                new_b = base + float(args.get("delta", -0.22))
            new_b = round(max(0.0, min(1.0, new_b)), 2)
            if self.eye_lighting is not None:
                st = await self.eye_lighting.set_manual_brightness(new_b, disable_auto=True)
                await self._emit_event({"type": "eye_lighting_updated", "eye_lighting": st})
            else:
                self.config.eye_brightness = new_b
                self.config.auto_eye_brightness = False
            await self._emit_event({"type": "settings_updated", "settings": self.config.public_summary()})
            lbl = "Eyes OFF" if new_b <= 0.01 else f"Eyes {int(new_b * 100)}%"
            await self.emit_beep("listening", subtitle=lbl, expression="cool")
            return

        if cmd == "scan_room":
            if self.world_model is not None and hasattr(self.link, "get_latest_jpeg"):
                res = await self.world_model.analyze_scene(self.link.get_latest_jpeg(), reason="voice_command")
                await self._emit_event({"type": "world_updated", "world": self.world_model.snapshot(), "scan": res})
                summary = res.get("scene_summary") or f"Room scanned ({res.get('objects_count', 0)} objs, {res.get('people_count', 0)} people)"
                await self.emit_beep("happy", subtitle=str(summary)[:60], expression="cool")
            else:
                await self.emit_beep("curious", subtitle="Camera not ready for scan", expression="wink")
            return

        if cmd == "survey_room":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._survey_room_360()
            return

        if cmd == "identify_speaker":
            if self.speaker_locator is not None:
                match = await self.speaker_locator.locate_speaker(
                    self.link,
                    utterance_ms=self._last_utterance_ms,
                    transcript=self._last_transcript or "who is talking",
                    voice_identity=self._last_voice_identity,
                    turn_step_fn=self._drive_turn if self.link.connected else None,
                )
                await self._emit_event({"type": "speaker_identified", "speaker": match.to_dict()})
                if self.world_model is not None:
                    await self._emit_event({"type": "world_updated", "world": self.world_model.snapshot()})
                if match.found:
                    if (
                        abs(match.bearing_x) >= 0.14
                        and self.link.connected
                        and self.link.client is not None
                        and not self.link.direct_ucp_plaintext
                        and self.link.client.telemetry.robot_state == int(RobotPostureState.BALANCING)
                    ):
                        await self._drive_turn(max(-55.0, min(55.0, -match.bearing_x * 42.0)))
                    who = match.voice_speaker_name or match.appearance
                    await self.emit_beep("happy", subtitle=f"Speaker: {who} ({match.approx_dist_m:.1f}m)"[:60], expression="heart")
                else:
                    await self.emit_beep("curious", subtitle="No speaker visible right now", expression="wink")
            return

        if cmd == "face_speaker":
            await self.orient_toward_speaker(
                voice_identity=self._last_voice_identity,
                transcript=self._last_transcript,
                allow_search=bool(args.get("allow_search", True)),
                reason=str(args.get("reason", "addressed")),
            )
            return

        if cmd == "where_is":
            await self._where_is_person(str(args.get("person") or "").strip().lower())
            return

        if cmd == "find_person":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._find_person(str(args.get("person") or "").strip().lower())
            return

        if cmd == "save_place":
            name = str(args.get("name", "spot"))
            res = self.save_current_place(name)
            await self._emit_event({"type": "places_updated", "places": self.places, "saved": res})
            await self.emit_beep("affirmative", subtitle=f"Saved '{name}'!", expression="happy")
            return

        if cmd == "stop_patrol":
            if self._on_patrol_control is not None:
                ctrl_res = self._on_patrol_control("stop")
                if asyncio.iscoroutine(ctrl_res):
                    await ctrl_res
            return
        if cmd == "start_patrol":
            if self._on_patrol_control is not None:
                ctrl_res = self._on_patrol_control("start")
                if asyncio.iscoroutine(ctrl_res):
                    await ctrl_res
            return

        if cmd == "calibrate_yaw":
            await self.calibrate_yaw()
            return

        if not self.link.connected or self.link.client is None:
            await self._emit_event({"type": "action_notice", "detail": f"Simulated/offline: {cmd} (not connected)"})
            return

        client = self.link.client

        if cmd == "stop":
            self.bump_stop_gen()  # also void in-flight requests (e.g. a stand waiting for fresh posture), not just held leases
            self.motion_core.revoke_all("stop command")
            return
        if cmd == "estop":
            await self.motion_core.emergency_stop()
            return
        if cmd == "stand":
            await self._ensure_standing(force=bool(args.get("force", False)))
            return
        if cmd == "sit":
            await self.sit(client)
            return
        if cmd == "dock":
            await client.motion.return_to_dock()
            return
        if cmd == "undock":
            await client.motion.undock()
            return
        if cmd == "speed":
            gear = GEAR_MAP.get(str(args.get("gear", "standard")).lower(), SpeedGear.STANDARD)
            # Physical: official max_speed gear on bits 54..55 (nebi `posture`); MotionCore holds SPORT at STANDARD
            # there because it would put FOLD on those bits. Simulator: nebi's speed_gear field.
            lease = self._motion_lease("gear")
            if lease is None or self.motion_core.set_gear(gear, lease=lease) is None:
                await self._emit_event({"type": "action_blocked", "cmd": "speed", "reason": "motion_owner_busy",
                                        "detail": self.motion_core.owner_reason() or "no motion lease"})
            return
        if cmd == "nav_mode":
            mode_val = args.get("mode", "obstacle_avoidance")
            lease = self._motion_lease("gear")
            flag = self.motion_core.set_nav_flag(mode_val, lease=lease) if lease is not None else None
            if flag is None:
                await self._emit_event({"type": "action_blocked", "cmd": "nav_mode", "reason": "motion_owner_busy",
                                        "detail": self.motion_core.owner_reason() or "no motion lease"})
            else:
                self._nav_flag = flag
            return
        if cmd == "height":
            lvl = args.get("level", "normal")
            h = float(lvl) if isinstance(lvl, (int, float)) else HEIGHT_MAP.get(str(lvl).lower(), 16 / 31)
            h = max(0.0, min(1.0, h))
            if not self.motion_core.set_operator_height(h):  # an explicit operator request: no lease, outlives the task
                logger.info("height %.2f refused: %s", h, self.motion_core.owner_reason() or "tilted or not connected")
            await asyncio.sleep(0.25)
            return
        if cmd == "look":
            pitch = max(-1.0, min(1.0, float(args.get("pitch", 0.0))))
            yaw = max(-1.0, min(1.0, float(args.get("yaw", 0.0))))
            t_end = time.monotonic() + 0.65
            while time.monotonic() < t_end:
                if not self.drive_sticks(ry=pitch, rx=yaw * 0.45, owner="look"):
                    break
                await asyncio.sleep(0.04)
            self.motion_hold()
            return
        if cmd == "emote":
            expr = str(args.get("expression", "happy")).lower()
            if expr not in VALID_EXPRESSIONS:
                expr = "happy"
            await self._play_eyes(expr, loops=2)
            # Playful tiny head nod / wiggle if standing
            if client.telemetry.robot_state == int(RobotPostureState.BALANCING):
                for roll_v, ry_v in ((0.45, 0.35), (-0.45, -0.15), (0.0, 0.0)):
                    if not self.drive_sticks(roll=roll_v, ry=ry_v, owner="emote"):
                        break
                    await asyncio.sleep(0.18)
                self.motion_hold()
            return
        if cmd == "jump":
            force = bool(args.get("force", False))
            long_jump = bool(args.get("long_jump", False))
            is_sim_link = (getattr(self.link, "simulator", None) is not None) or (type(self.link).__name__ == "SimRobotLink")
            is_real_physical = bool(getattr(self.link, "is_physical", False) and not is_sim_link)
            tel_j = getattr(client, "telemetry", None)
            if is_real_physical and tel_j is not None:
                raw_bat_j = getattr(tel_j, "battery_soc", None)
                bat_j = int(raw_bat_j) if raw_bat_j is not None else 0
                hms_j = summarize_hms_alerts(getattr(tel_j, "hms_alerts", None))
                if not force and bat_j < FLIP_MIN_BATTERY_SOC:
                    detail = f"Battery at {bat_j}% is below the official {FLIP_MIN_BATTERY_SOC}% jump threshold."
                    await self.emit_beep("negative", subtitle=f"Low battery ({bat_j}%) — jump blocked!", expression="no")
                    await self._emit_event({"type": "action_blocked", "cmd": "jump", "reason": "low_battery", "detail": detail})
                    return
                if hms_j["motion_blocked"] or (not force and hms_j["stunts_blocked"]):
                    detail = hms_j["motion_block_reason"] or hms_j["stunt_block_reason"]
                    await self.emit_beep("negative", subtitle="HMS fault — jump blocked!", expression="no")
                    await self._emit_event({"type": "action_blocked", "cmd": "jump", "reason": "hms_fault_blocked", "detail": detail})
                    return
                # Fail-closed person proximity safety check on physical jumps (especially long jumps!)
                min_person_m = 0.85 if long_jump else 0.55
                for tg in getattr(tel_j, "targets", None) or []:
                    if str(getattr(tg, "label", "")).lower() == "person":
                        td = float(getattr(tg, "distance_m", 0.0) or 0.0)
                        if 0.0 < td < min_person_m and not force:
                            detail = f"Person too close ({td:.2f}m < {min_person_m:.2f}m) — jump blocked for safety!"
                            await self.emit_beep("negative", subtitle="Person too close — jump blocked!", expression="no")
                            await self._emit_event({"type": "action_blocked", "cmd": "jump", "reason": "person_too_close", "detail": detail})
                            return
            if not await self._ensure_standing(force=force):
                return
            # Official Beni-SDK jump cooldown (~0.42s) — wait remaining cooldown so multi-jumps never drop!
            rem_cd = SDK_JUMP_COOLDOWN_S - (time.monotonic() - self._last_jump_ts)
            if is_real_physical and rem_cd > 0.02:
                await asyncio.sleep(min(0.5, rem_cd))
            stunt_lease = self._motion_lease("stunt")
            if stunt_lease is None:
                return
            self.motion_core.hold(stunt_lease)
            await asyncio.sleep(0.16 if long_jump else 0.08)
            # Re-verify person proximity RIGHT BEFORE firing the jump (after stand/cooldown/settle waits!)
            if is_real_physical and not force:
                live_tel_j = getattr(client, "telemetry", None)
                min_person_m = 0.85 if long_jump else 0.55
                for tg in getattr(live_tel_j, "targets", None) or []:
                    if str(getattr(tg, "label", "")).lower() == "person":
                        td = float(getattr(tg, "distance_m", 0.0) or 0.0)
                        if 0.0 < td < min_person_m:
                            detail = f"Person entered jump clearance ({td:.2f}m < {min_person_m:.2f}m) — jump aborted!"
                            await self.emit_beep("negative", subtitle="Person too close — jump aborted!", expression="no")
                            await self._emit_event({"type": "action_blocked", "cmd": "jump", "reason": "person_too_close", "detail": detail})
                            return
            # Protect intentional jump pitch & landing bounce from tripping pickup/tilt interlock on multi-jumps!
            self._flip_grace_until = time.monotonic() + 1.50
            cancelled_jump = False
            try:
                if not await self.motion_core.stunt(stunt_lease, "jump", long_jump=long_jump):
                    return
                self._last_jump_ts = time.monotonic()
                await asyncio.sleep(0.95)
            except asyncio.CancelledError:
                cancelled_jump = True
                raise
            finally:
                self.safety.clear_imu_history()
                self._flip_grace_until = 0.0 if cancelled_jump else (time.monotonic() + 1.0)
            return
        if cmd == "flip":
            force = bool(args.get("force", False))
            # Check tilt, charging, battery, HMS faults, and person/child clearance BEFORE standing up from FOLDED!
            if not await self._check_flip_safety(force=force, allow_folded_lock=True):
                return
            if not await self._ensure_standing(force=force):
                return
            if not await self._check_flip_safety(force=force, allow_folded_lock=False):
                return
            direction_str = str(args.get("direction", "back")).lower()
            stunt_dir = STUNT_MAP.get(direction_str, StuntDirection.BACK_FLIP)
            is_sim_link = (getattr(self.link, "simulator", None) is not None) or (type(self.link).__name__ == "SimRobotLink")
            is_real_physical = bool(getattr(self.link, "is_physical", False) and not is_sim_link)
            # Official Beni-SDK flip cooldown (~2.5s) — wait out remaining cooldown so multi-flips never drop!
            if is_real_physical and self._last_flip_ts > 0.0:
                rem_flip_cd = SDK_FLIP_COOLDOWN_S - (time.monotonic() - self._last_flip_ts)
                if rem_flip_cd > 0.05:
                    await asyncio.sleep(min(2.6, rem_flip_cd))
            self._flip_grace_until = time.monotonic() + 5.0
            await self.emit_beep("excited", subtitle=f"{direction_str.title()} flip!", expression="happy")
            stunt_lease = self._motion_lease("stunt")
            if stunt_lease is None:
                return
            self.motion_core.hold(stunt_lease)
            await asyncio.sleep(0.12)
            cancelled_flip = False
            flip_verified = not is_real_physical
            peak_tilt_deg = 0.0
            hms_flip_failed = False
            try:
                if not await self.motion_core.stunt(stunt_lease, "flip", direction=stunt_dir):
                    return
                self._last_flip_ts = time.monotonic()
                if not is_real_physical:
                    await asyncio.sleep(1.5)
                else:
                    # Physical LZ110 flips are fire-and-forget pulses (9 frames @ 50 Hz) taking ~2.6-3.4s.
                    # Wait for real IMU flip execution + upright settle + check HMS 0xF0030403 (flip failed)!
                    t_flip0 = time.monotonic()
                    settled_since = 0.0
                    saw_flip_motion = False
                    while (time.monotonic() - t_flip0) < 3.8:
                        await asyncio.sleep(0.06)
                        tel = getattr(client, "telemetry", None)
                        p_now = abs(float(getattr(tel, "pitch_deg", 0.0) or 0.0)) if tel is not None else 0.0
                        r_now = abs(float(getattr(tel, "roll_deg", 0.0) or 0.0)) if tel is not None else 0.0
                        v_now = abs(float(getattr(tel, "velocity_mps", 0.0) or 0.0)) if tel is not None else 0.0
                        if tel is not None and summarize_hms_alerts(getattr(tel, "hms_alerts", None))["flip_failed_active"]:
                            hms_flip_failed = True
                            break
                        tilt_now = max(p_now, r_now)
                        if tilt_now > peak_tilt_deg:
                            peak_tilt_deg = tilt_now
                        if peak_tilt_deg >= 22.0:
                            saw_flip_motion = True
                            flip_verified = True
                        elapsed_f = time.monotonic() - t_flip0
                        if saw_flip_motion and elapsed_f >= 1.6:
                            if p_now < 17.5 and r_now < 10.0 and v_now < 0.24:
                                if settled_since <= 0.0:
                                    settled_since = time.monotonic()
                                elif (time.monotonic() - settled_since) >= 0.50:
                                    break
                            else:
                                settled_since = 0.0
                        elif not saw_flip_motion and elapsed_f >= 1.8:
                            # Firmware did not execute the flip pulse (e.g. low battery / stunt cooldown / posture)
                            break
            except asyncio.CancelledError:
                cancelled_flip = True
                raise
            finally:
                self.safety.clear_imu_history()
                self._flip_grace_until = 0.0 if cancelled_flip else (time.monotonic() + 2.0)
            if hms_flip_failed:
                detail = f"HMS 0xF0030403: {direction_str} flip failed (abnormal attitude or fallen after landing)"
                await self.emit_beep("negative", subtitle=f"{direction_str.title()} flip failed!", expression="no")
                await self._emit_event({"type": "action_blocked", "cmd": "flip", "reason": "hms_flip_failed", "detail": detail})
                return
            if not flip_verified:
                detail = f"Firmware did not execute {direction_str} flip (peak IMU tilt {peak_tilt_deg:.1f}° — check battery/balance)"
                await self.emit_beep("negative", subtitle=f"{direction_str.title()} flip didn't fire", expression="no")
                await self._emit_event({"type": "action_blocked", "cmd": "flip", "reason": "firmware_flip_not_executed", "detail": detail})
                return
            await self.emit_beep("fanfare", subtitle=f"{direction_str.title()} flip landed!", expression="happy")
            return
        if cmd == "turn_around":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            self.motion_hold()
            is_sim_link = (getattr(self.link, "simulator", None) is not None) or (type(self.link).__name__ == "SimRobotLink")
            is_real_physical = bool(getattr(self.link, "is_physical", False) and not is_sim_link)
            if is_real_physical:
                # Official Beni-SDK confirmed bit 62 is `jump_mode` (NOT 180° turn!) — use calibrated yaw turn!
                await self._drive_turn(180.0)
            else:
                # Simulator: nebi's bit-62 quick turn, as a MotionCore pulse (the only code that sends triggers).
                turn_lease = self._motion_lease("stunt")
                if turn_lease is None or not await self.motion_core.stunt(turn_lease, "turn_around"):
                    return
                await asyncio.sleep(1.2)
            return
        if cmd == "turn":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            direction = str(args.get("direction", "left")).lower()
            degrees = float(args.get("degrees", 90.0))
            if direction == "right":
                degrees = -abs(degrees)
            else:
                degrees = abs(degrees)
            await self._drive_turn(degrees)
            return
        if cmd == "move":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._drive_move(args)
            return
        if cmd == "climb_reverse":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._carpet_climb_reverse(duration_s=float(args.get("duration_s", 2.0)))
            return
        if cmd == "escape_stuck":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._escape_obstacle(reason="manual escape request")
            return
        if cmd == "follow_me":
            if self.link.direct_ucp_plaintext:
                detail = (
                    "Follow Me requires Zenoh AI person tracking, which is unavailable in direct-UCP plaintext mode. "
                    "Complete BLE pairing first."
                )
                await self.emit_beep("curious", subtitle="Follow Me needs BLE pairing!", expression="wink")
                await self._emit_event(
                    {
                        "type": "action_blocked",
                        "cmd": "follow_me",
                        "reason": "plaintext_no_tracking",
                        "detail": detail,
                    }
                )
                return
            # No _ensure_standing() here: enablement, mode and authorization (then binding and visual identity) are
            # checked before any posture change; run_follow stands the robot only once they have all passed.
            await self._start_follow(args)
            return
        if cmd == "stop_follow":
            self._tracking_active = False
            self._release_track_lease()
            if not self.link.direct_ucp_plaintext:
                with contextlib.suppress(Exception):
                    await client.tracking.unlock_target(timeout=1.5)
                with contextlib.suppress(Exception):
                    await client.motion.start_manual_camera_mode()
            self.motion_hold()
            await self._stop_follow_neutral()
            if self.eye_lighting is not None:
                with contextlib.suppress(Exception):
                    await self.eye_lighting.restore_idle()
            return
        if cmd == "come_here":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._come_here()
            return
        if cmd == "go_to":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            target = str(args.get("target", "explore")).strip().lower()
            await self._go_to(target)
            return
        if cmd == "dance":
            if not await self._ensure_standing(force=bool(args.get("force", False))):
                return
            await self._droid_dance()
            return

    # ------------------------------------------------------------------ motion primitives

    def _visual_guard_active(self) -> bool:
        return bool(
            self.config.visual_obstacle_guard
            and hasattr(self.link, "get_latest_jpeg")
            and (getattr(self.link, "is_physical", False) or self._force_visual_guard)
        )

    async def _head_peek(
        self,
        side: str,
        *,
        hold_s: float = 0.55,
        strength: float = 0.90,
    ) -> dict[str, Any]:
        """Pan Beni's rotating head (`rx`) without moving wheels to look left, right, or behind before driving."""
        assert self.link.client is not None
        client = self.link.client
        side_norm = str(side or "left").strip().lower()
        has_cam = hasattr(self.link, "get_latest_jpeg")
        jpg_before = self.link.get_latest_jpeg() if has_cam else None

        if side_norm == "front":
            cl = self.visual_reflex.update(jpg_before, commanding_motion=False)[1] if jpg_before else None
            blocked = bool(cl is not None and (cl.blocked_front or cl.front_risk >= 0.62))
            return {
                "side": "front",
                "clear": not blocked,
                "blocked": blocked,
                "risk": round(float(cl.front_risk), 3) if cl is not None else 0.5,
                "reason": cl.reason if cl is not None else "no_frame",
                "jpeg": jpg_before,
                "fresh_frame": True,
            }

        # Positive rx pans head right/over-right-shoulder; negative rx pans left.
        if side_norm == "left":
            rx_cmd = -abs(strength) * self.yaw_sign
        elif side_norm == "right":
            rx_cmd = abs(strength) * self.yaw_sign
        else:  # "behind" / "back" / "rear" — deep over-the-shoulder head rotation
            rx_cmd = max(0.92, abs(strength)) * self.yaw_sign
            hold_s = max(hold_s, 0.68)

        jpg_peek = jpg_before
        peek_person_targets: list[dict[str, Any]] = []
        t_start = time.monotonic()
        t_end = t_start + max(0.25, min(1.2, hold_s))
        tilted = False
        try:
            while time.monotonic() < t_end:
                if self._check_live_tilt(client):
                    tilted = True
                    break
                if not self.drive_sticks(lx=0.0, rx=rx_cmd, owner="head_peek"):
                    break
                await asyncio.sleep(0.04)
            peek_elapsed = time.monotonic() - t_start
            # Capture FPV frame + onboard AI person detections at peak rotation before unwinding back to original heading!
            if has_cam:
                jpg_peek = self.link.get_latest_jpeg()
            t_peek = getattr(client, "telemetry", None)
            for tg in (getattr(t_peek, "targets", None) or []):
                lbl = str(getattr(tg, "label", "") if not isinstance(tg, dict) else tg.get("label", "")).lower()
                if lbl in ("", "person"):
                    peek_person_targets.append(
                        {
                            "id": getattr(tg, "target_id", None) if not isinstance(tg, dict) else tg.get("id"),
                            "cx": float(getattr(tg, "cx", 0.5) if not isinstance(tg, dict) else tg.get("cx", 0.5)),
                            "cy": float(getattr(tg, "cy", 0.5) if not isinstance(tg, dict) else tg.get("cy", 0.5)),
                            "distance_m": float(
                                (getattr(tg, "distance_m", 0.0) if not isinstance(tg, dict) else tg.get("distance_m", 0.0))
                                or 0.0
                            ),
                            "known_identity": str(
                                getattr(tg, "known_identity", "") if not isinstance(tg, dict) else tg.get("known_identity", "")
                            ),
                            "age_group": str(
                                getattr(tg, "age_group", "") if not isinstance(tg, dict) else tg.get("age_group", "")
                            ).lower(),
                        }
                    )
            # Unwind back to original heading so subsequent forward/backward motion goes in the intended direction!
            if not tilted and peek_elapsed > 0.05:
                t_back = time.monotonic() + peek_elapsed
                while time.monotonic() < t_back:
                    if self._check_live_tilt(client):
                        break
                    if not self.drive_sticks(lx=0.0, rx=-rx_cmd, owner="head_peek"):
                        break
                    await asyncio.sleep(0.04)
        finally:
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_hold()
            await asyncio.sleep(0.14)

        fresh = bool(jpg_peek is not None and (jpg_before is None or jpg_peek != jpg_before))
        if not jpg_peek:
            return {
                "side": side_norm,
                "clear": True,
                "blocked": False,
                "risk": 0.5,
                "reason": "no_frame",
                "jpeg": None,
                "fresh_frame": False,
                "person_targets": peek_person_targets,
                "person_found": bool(peek_person_targets),
            }

        cl = self.visual_reflex.update(jpg_peek, commanding_motion=False)[1]
        blocked = bool(cl.valid and (cl.blocked_front or cl.front_risk >= 0.65))
        risk = float(cl.front_risk) if cl.valid else 0.5
        reason = cl.reason
        return {
            "side": side_norm,
            "clear": not blocked,
            "blocked": blocked,
            "risk": round(risk, 3),
            "reason": str(reason or ""),
            "jpeg": jpg_peek,
            "fresh_frame": fresh,
            "person_targets": peek_person_targets,
            "person_found": bool(peek_person_targets),
        }

    def start_social_orient(
        self,
        *,
        voice_identity: dict[str, Any] | None = None,
        transcript: str = "",
        allow_search: bool = True,
        reason: str = "ambient_speech",
    ) -> bool:
        """Launch a non-preempting background social turn to face whoever just spoke. Never for words that hold a
        stop/cancel/negation token (`voice_gate.negation_present`): a refusal or a stop never turns the robot."""
        if negation_present(transcript):
            return False
        if self.busy or not self.link.connected or self.link.client is None or self.link.direct_ucp_plaintext:
            return False
        t = getattr(self.link.client, "telemetry", None)
        if t is None or getattr(t, "robot_state", None) != int(RobotPostureState.BALANCING) or getattr(t, "charging", False):
            return False
        if self._tilt_interlock:
            return False

        async def _run() -> None:
            _fresh_operation_lease()
            self._social_orient_active = True
            try:
                await self.orient_toward_speaker(
                    voice_identity=voice_identity,
                    transcript=transcript,
                    allow_search=allow_search,
                    reason=reason,
                )
            except asyncio.CancelledError:
                self.motion_release()
                raise
            except Exception as exc:
                logger.debug("Social orient failed: %s", exc)
            finally:
                self._social_orient_active = False

        self._social_task = asyncio.create_task(_run(), name=f"social-orient:{reason}")
        return True

    async def orient_toward_speaker(
        self,
        *,
        voice_identity: dict[str, Any] | None = None,
        transcript: str = "",
        allow_search: bool = True,
        min_bearing_x: float = 0.14,
        reason: str = "speech",
    ) -> dict[str, Any]:
        """Turn Beni to face the person who is speaking (onboard targets -> world/NPC memory -> head-peek search)."""
        if not self.link.connected or self.link.client is None or self.link.direct_ucp_plaintext:
            return {"oriented": False, "reason": "not_connected"}
        client = self.link.client
        if self._check_live_tilt(client):
            return {"oriented": False, "reason": "tilt_interlock"}
        t = client.telemetry
        if getattr(t, "charging", False) or getattr(t, "robot_state", None) != int(RobotPostureState.BALANCING):
            return {"oriented": False, "reason": "not_standing"}

        vid = voice_identity or self._last_voice_identity or {}
        spk_id = str(vid.get("speaker_id") or vid.get("identity") or "").strip().lower()
        if spk_id in ("unknown", "other"):
            spk_id = ""
        spk_name = str(vid.get("speaker_name") or (spk_id.title() if spk_id else "someone")).strip()
        spk_role = str(vid.get("speaker_role") or "").strip().lower()
        spk_group = str(vid.get("family_group") or "").strip().lower()

        def _pick_best_target(targets_seq: list[Any]) -> dict[str, Any] | None:
            people: list[dict[str, Any]] = []
            for tg in targets_seq or []:
                lbl = str(getattr(tg, "label", "") if not isinstance(tg, dict) else tg.get("label", "")).lower()
                if lbl not in ("", "person"):
                    continue
                cx = float(getattr(tg, "cx", 0.5) if not isinstance(tg, dict) else tg.get("cx", 0.5))
                cy = float(getattr(tg, "cy", 0.5) if not isinstance(tg, dict) else tg.get("cy", 0.5))
                bw = float(getattr(tg, "width", 0.25) if not isinstance(tg, dict) else tg.get("w", 0.25))
                bh = float(getattr(tg, "height", 0.50) if not isinstance(tg, dict) else tg.get("h", 0.50))
                dist = float(
                    (getattr(tg, "distance_m", 2.0) if not isinstance(tg, dict) else tg.get("distance_m", 2.0)) or 2.0
                )
                kid = str(
                    getattr(tg, "known_identity", "") if not isinstance(tg, dict) else tg.get("known_identity", "")
                ).strip().lower()
                agrp = str(
                    getattr(tg, "age_group", "") if not isinstance(tg, dict) else tg.get("age_group", "")
                ).strip().lower()
                people.append(
                    {
                        "cx": cx,
                        "cy": cy,
                        "bbox": [cx, cy, bw, bh],
                        "dist": dist,
                        "known_identity": kid,
                        "age_group": agrp,
                    }
                )
            if not people:
                return None
            during_jpg, curr_jpg = (
                self.speaker_locator.get_speech_window_frames(utterance_ms=self._last_utterance_ms)
                if (len(people) >= 2 and self.speaker_locator is not None)
                else (None, None)
            )
            best_item: dict[str, Any] | None = None
            best_score = -1.0
            for p in people:
                score = max(0.0, 1.0 - min(p["dist"], 4.5) / 4.5) * 0.22
                if spk_id and p["known_identity"] == spk_id:
                    score += 0.65
                elif is_child_group(spk_group) or spk_role == "family_child":
                    if p["age_group"] == "child":
                        score += 0.30
                elif spk_role in ("owner", "family_adult"):
                    if p["age_group"] == "adult":
                        score += 0.18
                if during_jpg and curr_jpg:
                    from beni_droid.speaker_locator import compute_roi_motion

                    score += 0.45 * compute_roi_motion(during_jpg, curr_jpg, p["bbox"])
                if score > best_score:
                    best_score = score
                    best_item = p
            return best_item

        # Tier 1: Live onboard AI person target in current camera view (<1 ms!)
        best_tg = _pick_best_target(list(getattr(t, "targets", None) or []))
        if best_tg is not None:
            bx = max(-1.0, min(1.0, (float(best_tg["cx"]) - 0.5) * 2.0))
            self._last_social_orient_ts = time.monotonic()
            self._last_activity_ts = self._last_social_orient_ts
            if abs(bx) >= min_bearing_x:
                turn_deg = max(-55.0, min(55.0, -bx * 42.0))
                logger.info(
                    "Social orient (%s): turning %.1f° to face %s (onboard target bx=%+.2f, dist=%.2fm)",
                    reason,
                    turn_deg,
                    spk_name,
                    bx,
                    best_tg["dist"],
                )
                await self._drive_turn(turn_deg)
                await self._emit_event(
                    {
                        "type": "social_orient",
                        "source": "onboard_target",
                        "turned_deg": round(turn_deg, 1),
                        "bearing_x": round(bx, 3),
                        "speaker": spk_name,
                        "reason": reason,
                    }
                )
                return {"oriented": True, "source": "onboard_target", "turned_deg": round(turn_deg, 1), "bearing_x": round(bx, 3)}
            # Already centered on the speaker — subtle attentive head perk so they know Beni is listening!
            try:
                if self.drive_sticks(ry=0.28, owner="social"):
                    await asyncio.sleep(0.20)
            finally:
                self.motion_hold()
            await self._emit_event(
                {
                    "type": "social_orient",
                    "source": "already_facing",
                    "turned_deg": 0.0,
                    "bearing_x": round(bx, 3),
                    "speaker": spk_name,
                    "reason": reason,
                }
            )
            return {"oriented": True, "source": "already_facing", "turned_deg": 0.0, "bearing_x": round(bx, 3)}

        # Tier 2: Fresh world_model.people (<= 6s, avoids stale pre-turn bearings) or NPC world-frame memory
        now_wall = time.time()
        if self.world_model is not None and getattr(self.world_model, "people", None):
            fresh_people = [
                p
                for p in self.world_model.people
                if isinstance(p, dict) and (now_wall - float(p.get("last_seen_ts", 0.0))) <= 6.0
            ]
            if fresh_people:
                def _world_p_score(p: dict[str, Any]) -> float:
                    sc = float(p.get("speaking_score", 0.3))
                    age_s = max(0.0, now_wall - float(p.get("last_seen_ts", now_wall)))
                    sc += max(0.0, 1.0 - age_s / 6.0) * 0.25
                    hay = f"{p.get('voice_speaker_id', '')} {p.get('known_identity', '')} {p.get('appearance', '')}".lower()
                    if spk_id and spk_id in hay:
                        sc += 0.65
                    elif (is_child_group(spk_group) or spk_role == "family_child") and any(w in hay for w in ("child", "boy", "kid", "toddler")):
                        sc += 0.25
                    elif spk_role in ("owner", "family_adult") and any(w in hay for w in ("adult", "man", "woman", "mom", "mum", "dad")):
                        sc += 0.20
                    return sc

                best_wp = max(fresh_people, key=_world_p_score)
                bx = max(-1.0, min(1.0, float(best_wp.get("bearing_x", 0.0))))
                if abs(bx) >= min_bearing_x:
                    turn_deg = max(-55.0, min(55.0, -bx * 42.0))
                    self._last_social_orient_ts = time.monotonic()
                    self._last_activity_ts = self._last_social_orient_ts
                    logger.info(
                        "Social orient (%s): turning %.1f° to face %s (world_model bx=%+.2f)",
                        reason,
                        turn_deg,
                        spk_name,
                        bx,
                    )
                    await self._drive_turn(turn_deg)
                    await self._emit_event(
                        {
                            "type": "social_orient",
                            "source": "world_people",
                            "turned_deg": round(turn_deg, 1),
                            "bearing_x": round(bx, 3),
                            "speaker": spk_name,
                            "reason": reason,
                        }
                    )
                    return {"oriented": True, "source": "world_people", "turned_deg": round(turn_deg, 1), "bearing_x": round(bx, 3)}

        if spk_id and self.npc_director is not None:
            bb = self.npc_director.blackboard
            b = bb.where_is(spk_id)
            if b and float(b.get("age_s", 999.0)) <= 45.0:
                dx = float(b["x_m"]) - bb.pose_x_m
                dy = float(b["y_m"]) - bb.pose_y_m
                if math.hypot(dx, dy) >= 0.25:
                    target_yaw = math.degrees(math.atan2(dy, dx))
                    rel_deg = _wrap_angle_deg(target_yaw - self._current_yaw_deg())
                    if abs(rel_deg) >= 12.0:
                        turn_deg = max(-165.0, min(165.0, rel_deg))
                        self._last_social_orient_ts = time.monotonic()
                        self._last_activity_ts = self._last_social_orient_ts
                        logger.info(
                            "Social orient (%s): turning %.1f° toward %s's last known room position",
                            reason,
                            turn_deg,
                            spk_name,
                        )
                        await self._drive_turn(turn_deg)
                        await self._emit_event(
                            {
                                "type": "social_orient",
                                "source": "npc_memory",
                                "turned_deg": round(turn_deg, 1),
                                "speaker": spk_name,
                                "reason": reason,
                            }
                        )
                        return {"oriented": True, "source": "npc_memory", "turned_deg": round(turn_deg, 1)}

        # Tier 3: Speaker is outside front FOV — look left, right, and behind with Beni's rotating head!
        now_m = time.monotonic()
        if not allow_search or (reason != "addressed" and (now_m - self._last_social_search_ts) < 5.0):
            return {"oriented": False, "reason": "no_person_visible"}

        self._last_social_search_ts = now_m
        for side, turn_deg in (("left", 65.0), ("right", -65.0), ("behind", 165.0)):
            if self._check_live_tilt(client):
                return {"oriented": False, "reason": "tilt_interlock"}
            peek = await self._head_peek(side, hold_s=0.48 if side != "behind" else 0.68, strength=0.88 if side != "behind" else 0.95)
            if peek.get("person_found"):
                self._last_social_orient_ts = time.monotonic()
                self._last_activity_ts = self._last_social_orient_ts
                logger.info("Social orient (%s): head-peek spotted %s to the %s — turning to face!", reason, spk_name, side)
                await self._drive_turn(180.0 if side == "behind" else turn_deg)
                # Quick fine-center once chassis faces them
                post_tg = _pick_best_target(list(getattr(client.telemetry, "targets", None) or []))
                if post_tg is not None:
                    post_bx = max(-1.0, min(1.0, (float(post_tg["cx"]) - 0.5) * 2.0))
                    if abs(post_bx) >= min_bearing_x:
                        await self._drive_turn(max(-45.0, min(45.0, -post_bx * 38.0)))
                # Bind the speaking voice to the newly centered person in video!
                if self.person_binder is not None and self.world_model is not None:
                    jpg_now = self.link.get_latest_jpeg() if hasattr(self.link, "get_latest_jpeg") else None
                    t_now = getattr(client, "telemetry", None)
                    raw_tgs = list(getattr(t_now, "targets", None) or [])
                    bind_res = self.person_binder.bind_voice_to_video(
                        voice_identity=vid,
                        world_people=self.world_model.people,
                        onboard_targets=raw_tgs,
                        current_jpeg=jpg_now,
                        npc_director=self.npc_director,
                        world_model=self.world_model,
                        room=getattr(self.world_model, "room_type", "living room"),
                        pose=(
                            float(getattr(self.world_model, "pose_x_m", 0.0)),
                            float(getattr(self.world_model, "pose_y_m", 0.0)),
                            float(getattr(self.world_model, "pose_yaw_deg", 0.0)),
                        ),
                        transcript=transcript,
                    )
                    if bind_res is not None:
                        await self._emit_event({"type": "person_matched", "match": bind_res})
                await self._emit_event(
                    {
                        "type": "social_orient",
                        "source": f"head_search_{side}",
                        "turned_deg": round(turn_deg, 1),
                        "speaker": spk_name,
                        "reason": reason,
                    }
                )
                return {"oriented": True, "source": f"head_search_{side}", "turned_deg": round(turn_deg, 1)}

        return {"oriented": False, "reason": "speaker_not_found"}

    async def _head_scan_for_clear_direction(self, *, include_rear: bool = True) -> dict[str, Any]:
        """Look front, left, right (and behind when needed) using Beni's rotating head BEFORE moving."""
        results: dict[str, dict[str, Any]] = {}
        results["front"] = await self._head_peek("front")
        results["left"] = await self._head_peek("left", hold_s=0.48, strength=0.86)
        results["right"] = await self._head_peek("right", hold_s=0.48, strength=0.86)

        front_clear = results["front"]["clear"] and results["front"]["risk"] < 0.48
        side_clear = any(results[s]["clear"] and results[s]["risk"] < 0.50 for s in ("left", "right"))
        if include_rear and (not front_clear or not side_clear):
            results["behind"] = await self._head_peek("behind", hold_s=0.70, strength=0.95)

        # Rank directions: prefer clear lanes with lowest visual risk (slight preference for front when equally clear)
        ranked = sorted(
            results.items(),
            key=lambda kv: (
                0 if kv[1]["clear"] else 1,
                float(kv[1]["risk"]) - (0.06 if kv[0] == "front" else 0.0),
            ),
        )
        best_dir, best_info = ranked[0]
        return {
            "best_dir": best_dir,
            "best_clear": bool(best_info["clear"]),
            "best_risk": float(best_info["risk"]),
            "best_jpeg": best_info.get("jpeg"),
            "directions": {
                k: {
                    "clear": v["clear"],
                    "blocked": v["blocked"],
                    "risk": v["risk"],
                    "reason": v["reason"],
                }
                for k, v in results.items()
            },
        }

    async def _drive_move(self, args: dict[str, Any], *, drive_over: bool = False) -> None:
        """Linear move. `drive_over` (a validated System-2 crossing) is keyword-only so generic `move` args from
        the deck or LLM plans can never switch off the front-obstacle checks.

        A raised stance is TEMPORARY: it ends with this move's lease (MotionCore) and, because nested legs reuse that
        lease, the cleanup below ends it on every exit path too (early return, error, cancellation)."""
        stance = {"raised": False}
        try:
            await self._drive_move_impl(args, drive_over=drive_over, stance=stance)
        finally:
            if stance["raised"]:
                with contextlib.suppress(Exception):
                    self.motion_clear_height()

    async def _drive_move_impl(self, args: dict[str, Any], *, drive_over: bool, stance: dict[str, bool]) -> None:
        assert self.link.client is not None
        client = self.link.client
        direction = str(args.get("direction", "forward")).lower()
        speed = max(0.2, min(1.0, float(args.get("speed", self.config.default_move_speed))))
        distance_m = args.get("distance_m")
        duration_s = float(args.get("duration_s", 1.5))

        ly = 0.0
        lx = 0.0
        rx = float(args.get("yaw", 0.0))
        if "vx" in args or "vy" in args:
            ly = max(-1.0, min(1.0, float(args.get("vx", 0.0))))
            lx = max(-1.0, min(1.0, float(args.get("vy", 0.0))))
        elif direction in ("forward", "forwards", "ahead"):
            ly = speed
        elif direction in ("backward", "backwards", "back", "reverse"):
            ly = -speed
        elif direction == "left":
            lx = -speed
        elif direction == "right":
            lx = speed

        # Forward/backward and yaw are physical-unit targets for MotionCore (planner units: ly 1.0 ~ 0.62 m/s,
        # turn 1.0 ~ 105 deg/s); the plant table chooses the stick for the floor. Moves with a lateral component
        # stay raw sticks (legacy: lx is the simulator's strafe and the physical robot's steering channel).
        lateral = abs(lx) > 0.01
        v_mps = ly * PLANNER_MPS_PER_LY
        omega_dps = -rx * float(self.yaw_sign) * PLANNER_DPS_PER_TURN
        v_eff = min(abs(v_mps), float(self.motion_core.situational_cap()))
        if distance_m is not None:
            target_dist = max(0.15, min(6.0, float(distance_m)))
            duration_s = min(9.0, max(0.8, target_dist / max(0.05, v_eff) * 1.3 + 0.4))
        else:
            target_dist = None
            duration_s = max(0.25, min(6.0, duration_s))

        if target_dist is not None:
            # A distance goal stops on odometry. Admission is MotionCore's: the lease is invalid (refused, revoked,
            # neutral) whenever telemetry is stale, so no preflight, stance change, peek or escape below can move first.
            move_lease = self._motion_lease("move")
            stale = "no motion lease" if move_lease is None else self.motion_core.require_fresh_telemetry(move_lease)
            if stale:
                await self._emit_event({"type": "action_blocked", "cmd": "move", "reason": "telemetry_stale", "detail": stale})
                return
        # Carpet-lip reverse preparation & proactive high-clearance stance for low floor items!
        reversing = ly < -0.05
        raised_for_reverse = False
        raised_for_clearance = False
        crossing_item = ""
        crossing_kind = "other"
        drive_height = 16.0 / 31.0
        if reversing and self.config.carpet_climb_assist:
            # (The old forced "ly <= -0.68 on the physical robot" rug boost is gone: the plant table handles rugs.)
            drive_height = 0.72
            stance["raised"] = True
            self.motion_height(drive_height)
            await asyncio.sleep(0.12)
            raised_for_reverse = True
        elif ly > 0.05 and args.get("high_clearance") is True:
            # Explicit raised stance (System-2 drive-over / planned step): belly ~15 cm instead of ~11 cm.
            drive_height = 0.94
            stance["raised"] = True
            self.motion_height(drive_height)
            await asyncio.sleep(0.16)
            raised_for_clearance = True
            crossing_item = str(args.get("item") or "")
            logger.info("Requested high-clearance stance (height=%.2f) for forward move", drive_height)
        elif (
            ly > 0.05
            and self.world_model is not None
            and hasattr(self.world_model, "recommended_clearance_for_front")
        ):
            rec_cl = self.world_model.recommended_clearance_for_front()
            crossing_item = str(rec_cl.get("item") or "")
            crossing_kind = str(rec_cl.get("kind") or "other")
            if rec_cl.get("action") == "high_clearance":
                drive_height = max(0.86, min(0.96, float(rec_cl.get("height") or 0.92)))
                stance["raised"] = True
                self.motion_height(drive_height)
                await asyncio.sleep(0.16)
                raised_for_clearance = True
                logger.info(
                    "Proactive high-clearance stance (height=%.2f) for '%s'",
                    drive_height,
                    crossing_item or "low floor obstacle",
                )

        # Deliberate drive-over: the visual "blocked front" flag is the item being crossed, so it does not stop
        # the move. Stall, tilt and camera-loss guards still do (the ultrasonic reads 0 = no data on the LZ110).
        drive_over = bool(drive_over) and ly > 0.05
        use_visual = self._visual_guard_active()
        # Look where we're going BEFORE driving backwards or sideways!
        if use_visual and not bool(args.get("skip_look_ahead", False)):
            if reversing:
                rear_peek = await self._head_peek("behind", hold_s=0.68, strength=0.95)
                if rear_peek.get("fresh_frame") and rear_peek.get("blocked"):
                    why = f"Rear obstacle seen during head-peek ({rear_peek.get('reason') or 'blocked'})"
                    if self.world_model is not None:
                        self.world_model.record_hazard("rear_barrier", why, bearing_offset_deg=180.0)
                    await self.emit_beep("curious", subtitle="Looked behind — obstacle there!", expression="dizzy")
                    await self._emit_event({"type": "action_blocked", "cmd": "move", "reason": "rear_barrier", "detail": why})
                    return
            elif abs(lx) > 0.15 and abs(ly) <= 0.15:
                side_dir = "left" if lx < 0 else "right"
                side_peek = await self._head_peek(side_dir, hold_s=0.48, strength=0.88)
                if side_peek.get("fresh_frame") and side_peek.get("blocked"):
                    why = f"{side_dir.title()} obstacle seen during head-peek ({side_peek.get('reason') or 'blocked'})"
                    if self.world_model is not None:
                        self.world_model.record_hazard("side_barrier", why, bearing_offset_deg=90.0 if side_dir == "left" else -90.0)
                    await self.emit_beep("curious", subtitle=f"Looked {side_dir} — obstacle there!", expression="dizzy")
                    await self._emit_event({"type": "action_blocked", "cmd": "move", "reason": "side_barrier", "detail": why})
                    return
        if use_visual:
            self.visual_reflex.reset(self.link.get_latest_jpeg())
            # Fuse VLM front-hazard detection (catches textured wooden cabinets/cupboards immediately!)
            if (
                ly > 0.05
                and not drive_over
                and self.world_model is not None
                and hasattr(self.world_model, "front_hazard_is_fresh")
                and self.world_model.front_hazard_is_fresh()
            ):
                fh = self.world_model.front_hazard
                why = f"VLM front hazard: {fh.get('what') or 'cabinet/wall'}"
                self.world_model.record_hazard("cupboard", why)
                await self._escape_obstacle(
                    preferred_dir=str(fh.get("escape_side") or "left"),
                    reason=why,
                )
                return
        last_vis_ts = 0.0

        start_x = float(getattr(client.telemetry, "pos_x_m", 0.0) or 0.0)
        start_y = float(getattr(client.telemetry, "pos_y_m", 0.0) or 0.0)
        start_session_odom = float(getattr(client.telemetry, "session_odom_m", 0.0) or 0.0)
        t0 = time.monotonic()
        climb_triggered = False
        stalled_or_blocked = False
        blocked_why = ""
        peak_tilt_deg = 0.0

        try:
            while time.monotonic() - t0 < duration_s:
                t = client.telemetry
                if target_dist is not None:
                    # A distance goal needs live odometry: missing, zero, nonfinite or old telemetry stops it. Checked
                    # first in every iteration (and MotionCore refuses the lease meanwhile).
                    stale = self._motion_telemetry_problem()
                    if stale:
                        stalled_or_blocked = True
                        blocked_why = f"telemetry_stale: {stale}"
                        break
                cur_tilt = max(abs(float(getattr(t, "pitch_deg", 0.0) or 0.0)), abs(float(getattr(t, "roll_deg", 0.0) or 0.0)))
                if cur_tilt > peak_tilt_deg:
                    peak_tilt_deg = cur_tilt
                # Forward ultrasonic collision protection (when sensor reports valid distance)
                if ly > 0.05 and 0 < t.obstacle_cm < self.config.obstacle_stop_cm:
                    self.motion_hold()
                    stalled_or_blocked = True
                    if self.world_model is not None:
                        self.world_model.record_hazard("obstacle", f"Ultrasonic stop at {t.obstacle_cm}cm")
                    await self.emit_beep("alert", subtitle=f"Obstacle at {t.obstacle_cm}cm!", expression="angry")
                    return

                # Hardware tilt interlock check inside motion loop
                if self.update_safety_interlock(
                    float(getattr(t, "pitch_deg", 0.0) or 0.0), float(getattr(t, "roll_deg", 0.0) or 0.0)
                ):
                    stalled_or_blocked = True  # the interlock already revoked the lease: MotionCore is neutral
                    if self.world_model is not None and hasattr(self.world_model, "record_traversability_outcome"):
                        self.world_model.record_traversability_outcome(
                            crossing_item or self.world_model.floor_surface,
                            kind=crossing_kind,
                            height_used=drive_height,
                            outcome="tilted",
                            max_tilt_deg=peak_tilt_deg,
                        )
                    await self.emit_beep("scared", subtitle="Tilted — stopping!", expression="dizzy")
                    return

                # Visual cupboard/barrier & stall guard (~12 Hz, <5 ms/frame)
                now = time.monotonic()
                if use_visual and now - last_vis_ts >= 0.08:
                    last_vis_ts = now
                    jpg_now = self.link.get_latest_jpeg()
                    _, clearance = self.visual_reflex.update(jpg_now, commanding_motion=True)
                    front_blocks = clearance.blocked_front and not drive_over
                    if ly > 0.05 and (front_blocks or not clearance.valid or self.visual_reflex.stalled_s >= 0.68):
                        self.motion_hold()
                        stalled_or_blocked = True
                        if not clearance.valid:
                            await self.emit_beep("alert", subtitle="Camera unavailable — stopping!", expression="angry")
                            await self._emit_event({"type": "action_blocked", "cmd": "move", "reason": "camera_unavailable", "detail": clearance.reason})
                            return
                        underbelly_snag = (not clearance.blocked_front) and self.visual_reflex.stalled_s >= 0.68
                        if underbelly_snag and not raised_for_clearance:
                            why = f"underbelly snag ({crossing_item or 'floor item'}) — standing tall to clear"
                            if self.world_model is not None:
                                self.world_model.record_hazard("underbelly_snag", why)
                            await self._high_clearance_unstick(
                                reason=why,
                                item_name=crossing_item or self.world_model.floor_surface if self.world_model else "",
                                kind=crossing_kind,
                                escape_dir=clearance.recommended_escape_dir,
                            )
                            return
                        why = "stalled against front barrier" if self.visual_reflex.stalled_s >= 0.68 else clearance.reason
                        if self.world_model is not None:
                            self.world_model.record_hazard("cupboard", why)
                            if hasattr(self.world_model, "record_traversability_outcome"):
                                self.world_model.record_traversability_outcome(
                                    crossing_item or why,
                                    kind=crossing_kind,
                                    height_used=drive_height,
                                    outcome="stalled",
                                    max_tilt_deg=peak_tilt_deg,
                                )
                        await self._escape_obstacle(preferred_dir=clearance.recommended_escape_dir, reason=why)
                        return
                    if reversing and self.config.carpet_climb_assist and not climb_triggered and self.visual_reflex.stalled_s >= 0.52:
                        # Rear paws caught on carpet lip -> automatically engage Carpet Climb Assist!
                        climb_triggered = True
                        stalled_or_blocked = True
                        self.motion_hold()
                        if self.world_model is not None:
                            self.world_model.record_hazard("carpet_lip", "Reverse stalled on rug lip -> climb assist")
                        remaining_s = max(0.9, duration_s - (now - t0) + 0.7)
                        await self._carpet_climb_reverse(duration_s=remaining_s)
                        return

                if target_dist is not None:
                    # Telemetry pose (simulator VIO) or the wheel odometer (physical LZ110: pos is always 0).
                    odom_now = float(getattr(t, "session_odom_m", 0.0) or 0.0)
                    traveled = max(math.hypot(t.pos_x_m - start_x, t.pos_y_m - start_y), abs(odom_now - start_session_odom))
                    # Latency compensation: stop commanding one plant latency before the goal.
                    lead_m = abs(self.motion_core.last_frame.v_cmd) * self.motion_core.current_plant().latency_ly_s
                    if traveled >= target_dist - lead_m:
                        break
                hold_h = drive_height if (raised_for_reverse or raised_for_clearance) else None
                if lateral:
                    ok = self.drive_sticks(ly=ly, lx=lx, rx=rx, height=hold_h, owner="drive")
                else:
                    ok = self.drive_target(v_mps, omega_dps, height=hold_h, owner="drive")
                if not ok:
                    stalled_or_blocked = True  # lease lost: STOP, tilt or a manual takeover
                    blocked_why = "motion lease lost"
                    break
                await asyncio.sleep(0.04)
                # MotionCore vetoed the translation (people rule / geofence): the move is blocked, not done.
                veto = next((c for c in self.motion_core.last_frame.clamps if c.startswith(("people:", "geofence:"))), "")
                if veto and abs(ly) > 0.05:
                    stalled_or_blocked = True
                    blocked_why = veto
                    break
        finally:
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            if raised_for_reverse or raised_for_clearance:
                self.motion_clear_height()
            self.motion_hold()
            elapsed = time.monotonic() - t0
            # Measured displacement only (telemetry pose or wheel odometry). The world pose is not dead-reckoned from
            # the commanded speed: the telemetry loop already integrates the measured wheel odometry.
            tel_end = client.telemetry
            end_session_odom = float(getattr(tel_end, "session_odom_m", 0.0) or 0.0)
            measured_m = max(
                math.hypot(float(getattr(tel_end, "pos_x_m", 0.0) or 0.0) - start_x, float(getattr(tel_end, "pos_y_m", 0.0) or 0.0) - start_y),
                abs(end_session_odom - start_session_odom),
            )
            if (
                self.world_model is not None
                and elapsed > 0.1
                and not stalled_or_blocked
                and self.visual_reflex.stalled_s < 0.25
                and measured_m >= MOVE_CLEARED_MIN_M
            ):
                if ly > 0.05 and elapsed >= 0.45 and hasattr(self.world_model, "record_traversability_outcome"):
                    self.world_model.record_traversability_outcome(
                        crossing_item or self.world_model.floor_surface,
                        kind=crossing_kind,
                        height_used=drive_height,
                        outcome="cleared",
                        max_tilt_deg=peak_tilt_deg,
                    )
        if blocked_why:
            await self._emit_event({"type": "action_blocked", "cmd": "move", "reason": blocked_why.split(":")[0], "detail": blocked_why})

    async def _high_clearance_unstick(
        self,
        *,
        reason: str = "underbelly snag",
        item_name: str = "",
        kind: str = "other",
        escape_dir: str = "left",
    ) -> bool:
        """Raise Beni to MAX leg height (0.96) + SPORT torque to lift belly off a floor snag and step free!"""
        assert self.link.client is not None
        client = self.link.client
        if self._check_live_tilt(client):
            return False

        await self.emit_beep("curious", subtitle="Standing tall to get unstuck!", expression="cool")
        await self._emit_event({"type": "high_clearance_unstick", "reason": reason, "item": item_name, "height": 0.96})

        # Peek behind first so we never back into an obstacle while lifting free!
        rear_blocked = False
        if self._visual_guard_active() and hasattr(self.link, "get_latest_jpeg"):
            rear_peek = await self._head_peek("behind", hold_s=0.58, strength=0.95)
            if rear_peek.get("fresh_frame") and rear_peek.get("blocked"):
                rear_blocked = True

        # SPORT torque: honoured in the simulator; on the physical robot MotionCore holds STANDARD (SPORT would put
        # FOLD on bits 54-55, an unverified encoding).
        unstick_lease = self._motion_lease("unstick")
        unstick_gear = self.motion_core.set_gear(SpeedGear.SPORT, lease=unstick_lease) if unstick_lease is not None else None
        self.motion_height(0.96, owner="unstick")
        await asyncio.sleep(0.24)

        use_visual = self._visual_guard_active()
        if use_visual:
            self.visual_reflex.reset(self.link.get_latest_jpeg())

        freed = False
        tilted = False
        peak_tilt = 0.0
        # If rear is clear, tall step-back + hip sway lifts belly cleanly off snag; if rear blocked, tall pivot out!
        drive_ly = 0.0 if rear_blocked else -0.68
        base_turn = -0.55 if escape_dir == "left" else 0.55
        try:
            for step in range(4):
                seg_end = time.monotonic() + 0.34
                sway = (0.42 if step % 2 == 0 else -0.42) if not rear_blocked else base_turn
                while time.monotonic() < seg_end:
                    t = client.telemetry
                    cur_tilt = max(abs(float(getattr(t, "pitch_deg", 0.0) or 0.0)), abs(float(getattr(t, "roll_deg", 0.0) or 0.0)))
                    if cur_tilt > peak_tilt:
                        peak_tilt = cur_tilt
                    if self._check_live_tilt(client):
                        tilted = True
                        break
                    if not self.drive_sticks(ly=drive_ly, turn=sway * self.yaw_sign, height=0.96, owner="unstick"):
                        tilted = self._tilt_interlock
                        break
                    await asyncio.sleep(0.04)
                if tilted:
                    break
                if use_visual:
                    mot, _ = self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=True)
                    if not mot.stalled_frame and mot.confidence >= 0.25:
                        freed = True
                        break
        finally:
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_clear_height()
            self.motion_hold()
            self.motion_core.restore_bits(unstick_gear)  # compare-and-swap: never clobbers a newer owner's gear

        if self.world_model is not None and hasattr(self.world_model, "record_traversability_outcome"):
            outcome = "tilted" if tilted else ("cleared" if freed else "stalled")
            self.world_model.record_traversability_outcome(
                item_name or self.world_model.floor_surface,
                kind=kind,
                height_used=0.96,
                outcome=outcome,
                max_tilt_deg=peak_tilt,
            )

        if freed:
            await self.emit_beep("affirmative", subtitle="High clearance freed me!", expression="happy")
        elif not tilted:
            # Pivot toward clearer side after lifting clear
            await self._drive_turn(65.0 if escape_dir == "left" else -65.0)
        return freed

    async def _carpet_climb_reverse(self, *, duration_s: float = 2.0) -> None:
        """High-clearance diagonal alternating-hip reverse assist to step cleanly up a thick carpet/rug lip."""
        assert self.link.client is not None
        client = self.link.client
        dur = max(0.9, min(4.5, float(duration_s)))
        await self.emit_beep("affirmative", subtitle="Carpet-climb reverse!", expression="cool")
        await self._emit_event({"type": "carpet_climb_active", "duration_s": round(dur, 2)})

        climb_lease = self._motion_lease("carpet_climb")
        # SPORT is held at STANDARD on the physical robot
        climb_gear = self.motion_core.set_gear(SpeedGear.SPORT, lease=climb_lease) if climb_lease is not None else None
        self.motion_height(0.90, owner="carpet_climb")
        await asyncio.sleep(0.18)

        t0 = time.monotonic()
        aborted = False
        try:
            step = 0
            while time.monotonic() - t0 < dur:
                if self._check_live_tilt(client):
                    aborted = True
                    break
                wiggle = 0.34 if (step % 2 == 0) else -0.34
                seg_end = min(t0 + dur, time.monotonic() + 0.30)
                while time.monotonic() < seg_end:
                    if self._check_live_tilt(client):
                        aborted = True
                        break
                    if not self.drive_sticks(ly=-0.92, turn=wiggle * self.yaw_sign, height=0.90, owner="carpet_climb"):
                        aborted = True
                        break
                    await asyncio.sleep(0.04)
                if aborted:
                    break
                step += 1
        finally:
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_clear_height()
            self.motion_hold()
            self.motion_core.restore_bits(climb_gear)  # compare-and-swap: never clobbers a newer owner's gear
            # No dead reckoning from the commanded speed: the telemetry loop integrates measured wheel odometry.

    async def _escape_obstacle(self, *, preferred_dir: str | None = None, reason: str = "front barrier") -> None:
        """Closed-loop multi-step cupboard/corner escape: back out & turn until front view is genuinely clear."""
        assert self.link.client is not None
        client = self.link.client
        if self._check_live_tilt(client):
            return
        use_visual = self._visual_guard_active()
        has_cam = hasattr(self.link, "get_latest_jpeg") and self.link.get_latest_jpeg() is not None
        if use_visual and not has_cam:
            self.motion_hold()
            await self.emit_beep("alert", subtitle="Camera unavailable — staying stopped!", expression="angry")
            await self._emit_event(
                {"type": "action_blocked", "cmd": "escape_stuck", "reason": "camera_unavailable", "detail": "Refusing blind escape without camera frames."}
            )
            return
        escape_dir = preferred_dir
        if escape_dir not in ("left", "right") and has_cam:
            c = self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=False)[1]
            escape_dir = c.recommended_escape_dir
        escape_dir = escape_dir if escape_dir in ("left", "right") else "left"

        await self.emit_beep("curious", subtitle=f"Obstacle ({reason[:22]}) — looking around!", expression="dizzy")
        await self._emit_event({"type": "obstacle_escape", "reason": reason, "escape_dir": escape_dir})

        # Step 1: Look BEHIND with rotating head BEFORE reversing! Fail CLOSED on missing/stale frame so we never reverse blind.
        rear_blocked = False
        if use_visual and has_cam:
            rear_peek = await self._head_peek("behind", hold_s=0.65, strength=0.95)
            if not rear_peek.get("fresh_frame") or rear_peek.get("blocked"):
                rear_blocked = True
                if self.world_model is not None and rear_peek.get("blocked"):
                    self.world_model.record_hazard("rear_barrier", f"Blocked behind during escape ({rear_peek.get('reason')})", bearing_offset_deg=180.0)
                # Peek left vs right to choose the genuinely clearer pivot side!
                lp = await self._head_peek("left", hold_s=0.42, strength=0.86)
                rp = await self._head_peek("right", hold_s=0.42, strength=0.86)
                if lp.get("fresh_frame") or rp.get("fresh_frame"):
                    escape_dir = "left" if float(lp["risk"]) <= float(rp["risk"]) else "right"

        if not rear_blocked:
            # Reverse clear of the cupboard/wall in TALL high-clearance stance (0.92) so belly clears toys/rug lips!
            self.motion_height(0.92, owner="escape")
            await asyncio.sleep(0.14)
            t_back = time.monotonic() + 0.85
            try:
                while time.monotonic() < t_back:
                    if self._check_live_tilt(client):
                        return
                    if not self.drive_sticks(ly=-0.76, height=0.92, owner="escape"):
                        return
                    await asyncio.sleep(0.04)
            finally:
                self.safety.mark_commanded_motion()
                self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
                self.motion_clear_height()
                self.motion_hold()
            await asyncio.sleep(0.12)

        # Step 2: Closed-loop turn in 55° increments (up to 3 steps = 165°) until front view is genuinely clear!
        step_deg = 55.0 if escape_dir == "left" else -55.0
        escaped_clear = False
        for _attempt in range(3):
            if self._check_live_tilt(client):
                return
            await self._drive_turn(step_deg)
            if has_cam:
                _, cl = self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=False)
                if cl.valid and not cl.blocked_front and cl.front_risk < 0.45:
                    escaped_clear = True
                    break
            elif not use_visual:
                escaped_clear = True
                break

        if escaped_clear:
            if self.world_model is not None:
                self.world_model.front_hazard = {"blocked": False, "what": "", "escape_side": escape_dir}
            await self.emit_beep("affirmative", subtitle=f"Escaped {escape_dir}!", expression="happy")
        else:
            await self.emit_beep("indignant", subtitle="Still stuck — little help?!", expression="angry")
            await self._emit_event(
                {
                    "type": "action_blocked",
                    "cmd": "escape_stuck",
                    "reason": "still_blocked",
                    "detail": f"Front view remained blocked after 3 escape turns ({reason}).",
                }
            )

    async def _survey_room_360(self) -> None:
        """Calm 4-heading 360° panoramic room survey to map objects, cupboards, and people into World Model."""
        if self.world_model is None or not hasattr(self.link, "get_latest_jpeg"):
            await self.emit_beep("curious", subtitle="Camera not ready for room survey", expression="wink")
            return
        await self.emit_beep("curious", subtitle="Starting 360° room survey...", expression="cool")
        for idx in range(4):
            jpg = self.link.get_latest_jpeg()
            if jpg:
                res = await self.world_model.analyze_scene(jpg, reason=f"survey_360_step_{idx + 1}")
                await self._emit_event(
                    {"type": "world_updated", "world": self.world_model.snapshot(), "scan": res, "survey_step": idx + 1}
                )
            if idx < 3:
                await self._drive_turn(90.0)
                await asyncio.sleep(0.25)
        snap = self.world_model.snapshot()
        await self.emit_beep(
            "fanfare",
            subtitle=f"Room mapped! {len(snap.get('objects', []))} objs, {len(snap.get('people', []))} people",
            expression="happy",
        )

    async def _drive_turn(self, degrees: float) -> None:
        """Closed-loop yaw rotation: an omega target on MotionCore, closed on telemetry/sim yaw + FPV visual odometry.

        The per-surface plant table picks the stick (a rug pivot needs ~0.9-1.0, hard floor much less), which
        replaces the old rug speed overrides and anti-stiction boosts.
        """
        assert self.link.client is not None
        client = self.link.client
        target_abs = abs(degrees)
        if target_abs < 1e-3:
            return
        direction = 1.0 if degrees > 0 else -1.0  # + degrees = physically LEFT = +omega (CCW)

        def _raw_hw_yaw() -> float:
            sim = getattr(self.link, "simulator", None)
            if sim is not None and hasattr(sim, "true_yaw_deg"):
                return float(sim.true_yaw_deg)
            if sim is not None and hasattr(sim, "yaw_rad"):  # nebi simulator ground truth
                return math.degrees(float(sim.yaw_rad))
            return float(getattr(client.telemetry, "yaw_deg", 0.0) or 0.0)

        start_pnp_count = int(getattr(getattr(self.world_model, "ekf", None), "accepted_pnp", 0) or 0)
        accumulated = 0.0
        prev_yaw = _raw_hw_yaw()
        max_dur = min(12.0, max(0.8, 1.0 + target_abs / 20.0))
        t0 = time.monotonic()

        use_visual = hasattr(self.link, "get_latest_jpeg") and (
            getattr(self.link, "is_physical", False) or self._force_visual_guard
        )
        if use_visual:
            self.visual_reflex.reset(self.link.get_latest_jpeg())
        last_vis_ts = 0.0

        tilted_abort = False
        try:
            while time.monotonic() - t0 < max_dur:
                if self._check_live_tilt(client):
                    tilted_abort = True
                    break
                cur_yaw = _raw_hw_yaw()
                zenoh_delta = abs(_wrap_angle_deg(cur_yaw - prev_yaw))
                prev_yaw = cur_yaw

                vis_delta = 0.0
                now = time.monotonic()
                if use_visual and now - last_vis_ts >= 0.07:
                    last_vis_ts = now
                    mot, _ = self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=True)
                    if mot.confidence >= 0.40:
                        vis_delta = abs(mot.yaw_delta_deg)

                # Trust raw telemetry/sim yaw when firmware actually publishes it; fall back to visual yaw on LZ110
                accumulated += zenoh_delta if zenoh_delta > 0.20 else vis_delta
                remaining = target_abs - accumulated
                # Latency compensation: stop commanding when the current rate would cover the rest within one latency.
                lead = abs(self.motion_core.last_frame.omega_cmd) * self.motion_core.current_plant().latency_turn_s
                if remaining <= max(TURN_DONE_DEG, lead):
                    break
                omega = max(TURN_MIN_DPS, min(TURN_MAX_DPS, TURN_GAIN_PER_S * remaining))
                if not self.drive_target(0.0, direction * omega, owner="turn"):
                    break  # lease lost: STOP, tilt or a manual takeover
                await asyncio.sleep(0.04)
        finally:
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_hold()
            cur_pnp_count = int(getattr(getattr(self.world_model, "ekf", None), "accepted_pnp", 0) or 0)
            if self.world_model is not None and not tilted_abort and cur_pnp_count == start_pnp_count:
                # Only integrate measured rotation; never fabricate 85% of target if wheels/visual didn't actually turn!
                if accumulated >= 4.0:
                    self.world_model.add_visual_odometry(dyaw_deg=accumulated if degrees > 0 else -accumulated)

    async def _start_follow(self, args: dict[str, Any]) -> dict[str, Any]:
        """Stage-2 follow-me: leased MotionCore targets (follow_runner.py). Firmware follow is never started."""
        from beni_droid.follow_runner import follow_preflight, run_follow

        args = dict(args or {})
        refused, auth = await follow_preflight(self, args)
        if refused is not None:
            return refused
        return await run_follow(self, args, auth)

    async def _stop_follow_neutral(self) -> bool | None:
        """`stop_follow`: the follow task was already cancelled by this new plan; put one neutral frame out under this
        task's lease and report whether it was delivered."""
        from beni_droid.follow_runner import confirm_neutral

        neutral = await confirm_neutral(self, self._motion_lease("stop_follow"))
        if self._follow_status.get("state") is not None:
            reason = self._follow_status.get("reason")
            self._follow_status.update(state="ended", reason="stop_follow" if reason in (None, "", "cancelled") else reason,
                                       neutral_confirmed=neutral)
        await self._emit_event({"type": "follow_stopped", "neutral_confirmed": neutral})
        return neutral

    def follow_status(self) -> dict[str, Any]:
        """The current (or last) follow: state, bound target, reason, whether its ending neutral was delivered."""
        return dict(self._follow_status)

    def _pick_person_target(self, preferred_target_id: int | None = None) -> Any | None:
        if not self.link.connected or self.link.client is None:
            return None
        targets = self.link.client.telemetry.targets
        if preferred_target_id is not None:
            for tg in targets:
                if tg.target_id == preferred_target_id:
                    return tg
        people = [tg for tg in targets if tg.label.lower() == "person"]
        pool = people or list(targets)
        if not pool:
            return None
        # Prefer largest / closest person
        return max(pool, key=lambda tg: tg.width * tg.height)

    async def _scan_for_person(self, max_seconds: float = 3.2) -> Any | None:
        assert self.link.client is not None
        client = self.link.client
        t0 = time.monotonic()
        speed = max(0.75, float(self.config.default_turn_speed))
        try:
            while time.monotonic() - t0 < max_seconds:
                if self._check_live_tilt(client):
                    return None
                person = self._pick_person_target()
                if person is not None:
                    return person
                if not self.drive_sticks(ly=0.0, turn=speed * self.yaw_sign, owner="scan"):
                    return None
                await asyncio.sleep(0.05)
        finally:
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_hold()
        return self._pick_person_target()

    async def _apply_person_speed_policy(self, person_id: str | None) -> None:
        """Apply per-person speed preference from NPC memory (e.g., gentle SOFT gear around a young child)."""
        if self.npc_director is None or not self.link.connected or self.link.client is None or not person_id:
            return
        pol = self.npc_director.get_person_policy(person_id)
        if pol.get("preferred_speed") == "soft":
            with contextlib.suppress(Exception):
                lease = self._motion_lease("come_here")
                if lease is not None:
                    self.motion_core.set_gear(SpeedGear.SOFT, lease=lease)

    async def quick_verify_person(self, person_id: str) -> dict[str, Any]:
        """Active Perception Quick Glance (serialized under `_exec_lock` & `_active_task` so STOP cancels it)."""
        pid = person_id.strip().lower()
        return await self.run_exclusive_motion(f"verify:{pid}", lambda: self._quick_verify_person_impl(pid))

    async def _quick_verify_person_impl(self, person_id: str) -> dict[str, Any]:
        """Inner Active Perception Quick Glance (caller must already hold `_exec_lock` / `_active_task`)."""
        pid = person_id.strip().lower()
        if not pid or self.npc_director is None:
            return {"person_id": pid, "state": "UNKNOWN", "verified": False, "detail": "No belief memory available"}

        bb = self.npc_director.blackboard
        belief = bb.where_is(pid)
        if belief is None or str(belief.get("state")) == "UNKNOWN":
            return {
                "person_id": pid,
                "state": "UNKNOWN",
                "verified": False,
                "belief": belief,
                "detail": f"{pid.title()}'s location is currently unknown.",
            }

        if not self.link.connected or self.link.client is None or self.is_picked_up_or_tilted:
            return {
                "person_id": pid,
                "state": str(belief.get("state") or "ASSUMED_AT_LKP"),
                "verified": False,
                "belief": belief,
                "detail": f"Offline or picked up — keeping {pid.title()} at LKP.",
            }

        # Turn toward believed LKP (using world XY if live, otherwise world_bearing_deg!)
        wx, wy = float(belief.get("x_m", 0.0)), float(belief.get("y_m", 0.0))
        cur_yaw = self._current_yaw_deg()
        if self.world_model is not None and (abs(wx - self.world_model.pose_x_m) > 0.15 or abs(wy - self.world_model.pose_y_m) > 0.15):
            target_yaw = math.degrees(math.atan2(wy - self.world_model.pose_y_m, wx - self.world_model.pose_x_m))
        else:
            target_yaw = float(belief.get("world_bearing_deg", cur_yaw))
        delta = _wrap_angle_deg(target_yaw - cur_yaw)
        if abs(delta) > 12.0:
            await self._drive_turn(delta)

        # Sample live camera targets over 3 quick frames to confirm presence OR falsify LKP -> UNKNOWN!
        client = self.link.client
        found_visible = False
        for _ in range(3):
            await asyncio.sleep(0.14)
            tel_tgs = list(getattr(client.telemetry, "targets", []) or [])
            raw_tgs = [
                {
                    "id": getattr(tg, "target_id", getattr(tg, "track_id", None)),
                    "label": getattr(tg, "label", ""),
                    "cx": getattr(tg, "cx", getattr(tg, "x", 0.5)),
                    "cy": getattr(tg, "cy", getattr(tg, "y", 0.5)),
                    "w": getattr(tg, "width", 0.2),
                    "h": getattr(tg, "height", 0.4),
                    "distance_m": getattr(tg, "distance_m", 0.0),
                    "locked": getattr(tg, "locked", False),
                }
                for tg in tel_tgs
            ]
            jpg = self.link.get_latest_jpeg() if hasattr(self.link, "get_latest_jpeg") else None
            if self.world_model is not None:
                self.world_model.sync_onboard_targets(raw_tgs, jpeg_bytes=jpg, npc_director=self.npc_director)

            # Collect currently visible matched person IDs
            vis_ids: set[str] = set()
            if self.world_model is not None:
                for p in self.world_model.people:
                    if time.time() - float(p.get("last_seen_ts", 0.0)) <= 1.5:
                        kid = str(p.get("known_identity") or p.get("person_id") or "").strip().lower()
                        if kid and not kid.startswith("person_"):
                            vis_ids.add(kid)
            for tg in tel_tgs:
                kid = str(getattr(tg, "known_identity", "") or "").strip().lower()
                if kid:
                    vis_ids.add(kid)
            if pid in vis_ids:
                found_visible = True
                bb.observe_camera_frustum(
                    visible_person_ids=vis_ids,
                    robot_x_m=self.world_model.pose_x_m if self.world_model is not None else 0.0,
                    robot_y_m=self.world_model.pose_y_m if self.world_model is not None else 0.0,
                    robot_yaw_deg=self._current_yaw_deg(),
                )
                break

            obs_cm = float(getattr(client.telemetry, "obstacle_cm", 0.0) or 0.0)
            min_obs_m = (obs_cm / 100.0) if obs_cm > 0 else 9.0
            bb.observe_camera_frustum(
                visible_person_ids=vis_ids,
                robot_x_m=self.world_model.pose_x_m if self.world_model is not None else 0.0,
                robot_y_m=self.world_model.pose_y_m if self.world_model is not None else 0.0,
                robot_yaw_deg=self._current_yaw_deg(),
                min_obstacle_m=min_obs_m,
                required_streak=2,
                confirm_grace_s=0.0,
            )

        updated = bb.where_is(pid) or belief
        st = str(updated.get("state") or ("VISIBLE" if found_visible else "UNKNOWN"))
        return {
            "person_id": pid,
            "state": st,
            "verified": True,
            "found": found_visible or st == "VISIBLE",
            "belief": updated,
            "detail": (
                f"Confirmed {pid.title()} is still there!"
                if (found_visible or st == "VISIBLE")
                else f"Checked {pid.title()}'s last spot — not there anymore (now UNKNOWN)."
            ),
        }

    async def _where_is_person(self, person_id: str) -> None:
        """Active-perception check: glance toward a family member's LKP to confirm or mark UNKNOWN."""
        pid = person_id.strip().lower()
        belief = self.npc_director.blackboard.where_is(pid) if (self.npc_director is not None and pid) else None
        if belief is not None and str(belief.get("state")) != "UNKNOWN":
            check = await self._quick_verify_person_impl(pid)
            final_belief = check.get("belief") or belief
            st = str(check.get("state") or final_belief.get("state") or "ASSUMED_AT_LKP")
            await self._emit_event({"type": "person_located_belief", "person_id": pid, "belief": final_belief, "check": check})
            if st == "UNKNOWN":
                await self.emit_beep("curious", subtitle=f"{pid.title()} moved — location now unknown!", expression="wink")
                return
            pct = int(round(float(final_belief.get("confidence", 0.0)) * 100))
            dist = float(final_belief.get("approx_dist_m") or math.hypot(float(final_belief.get("x_m", 0.0)), float(final_belief.get("y_m", 0.0))))
            act = str(final_belief.get("activity") or "").strip()
            sub = f"{pid.title()}: ~{dist:.1f}m ({act})" if act else f"{pid.title()}: ~{dist:.1f}m ({pct}% conf)"
            await self.emit_beep("happy", subtitle=sub[:60], expression="cool")
            return
        await self._emit_event({"type": "person_located_belief", "person_id": pid, "belief": belief})
        await self.emit_beep("curious", subtitle=f"Not sure where {pid.title()} is right now", expression="wink")

    async def _find_person(self, person_id: str) -> None:
        """NPC Quest: use Blackboard belief first, then scan & walk safely to a named family member."""
        assert self.link.client is not None
        pid = person_id.strip().lower()
        await self._apply_person_speed_policy(pid)

        # 1. If Blackboard has a recent belief for this person, turn there FIRST instead of blind spinning!
        belief = self.npc_director.blackboard.where_is(pid) if (self.npc_director is not None and pid) else None
        if belief is not None and float(belief.get("confidence") or 0.0) >= 0.20 and self.world_model is not None:
            wx, wy = float(belief.get("x_m", 0.0)), float(belief.get("y_m", 0.0))
            if abs(wx) > 0.05 or abs(wy) > 0.05:
                dx = wx - self.world_model.pose_x_m
                dy = wy - self.world_model.pose_y_m
                target_yaw = math.degrees(math.atan2(dy, dx))
                delta = ((target_yaw - self.world_model.pose_yaw_deg + 180.0) % 360.0) - 180.0
                if abs(delta) > 15.0:
                    await self._drive_turn(delta)

        # 2. Run voice-identity-guided room scan/lock targeting this exact person
        target_vid = synthetic_voice_identity(pid)
        orig_vid = self._last_voice_identity
        self._last_voice_identity = target_vid
        try:
            await self._come_here()
        finally:
            self._last_voice_identity = orig_vid

    async def _come_here(self) -> None:
        """Locate the person who called Beni (active speaker) and walk over safely with obstacle guard."""
        assert self.link.client is not None
        spk_id = str((self._last_voice_identity or {}).get("speaker_id") or "").strip().lower()
        await self._apply_person_speed_policy(spk_id)

        # Bind to ONE identified caller (caller_binding.py; never the largest detection).
        from beni_droid.caller_binding import bind_caller

        binding = await bind_caller(self, spk_id=spk_id, transcript_default="come here")
        preferred_id, identity, why_not = binding.target_id, binding.identity, binding.why_not

        person = self._target_by_id(preferred_id) if preferred_id is not None and not why_not else None
        if person is None:
            await self.emit_beep("curious", subtitle="Where are you? I can't tell who called!", expression="wink")
            await self._emit_event(
                {
                    "type": "action_blocked",
                    "cmd": "come_here",
                    "reason": "caller_not_identified",
                    "detail": f"{why_not or 'caller no longer in view'} — staying safely in place.",
                }
            )
            return

        await self._approach_person(person, preferred_id, identity=identity)

    def _live_targets(self) -> list[Any]:
        client = self.link.client
        return list(getattr(getattr(client, "telemetry", None), "targets", None) or []) if client is not None else []

    def _target_by_id(self, target_id: Any) -> Any | None:
        """The live detection with exactly this id (no fallback to anyone else)."""
        if target_id is None:
            return None
        return next((tg for tg in self._live_targets() if getattr(tg, "target_id", None) == target_id), None)

    async def _approach_person(self, person: Any, preferred_id: int | None, *, identity: str | None = None) -> None:
        """Close on the caller to ~0.1 m (approach.py policy). The come-here lease is exempt from the people rule
        only for this target; anyone else, the geofence, the deadman and the speed cap still stop it."""
        from beni_droid.approach import APPROACH_STOP_M, approach_command

        assert self.link.client is not None
        client = self.link.client
        target_id = preferred_id if preferred_id is not None else getattr(person, "target_id", None)
        lease = self._motion_lease("come_here")
        if lease is None:
            await self._emit_event({"type": "action_blocked", "cmd": "come_here", "reason": "motion_owner_busy",
                                    "detail": self.motion_core.owner_reason() or "no motion lease"})
            return
        lease.approach_target = target_id
        lease.approach_identity = identity
        use_visual = self._visual_guard_active()
        if use_visual:
            self.visual_reflex.reset(self.link.get_latest_jpeg())
        last_vis_ts = 0.0
        reached = False
        lost = False
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < 30.0:
                t = client.telemetry
                if self.update_safety_interlock(float(getattr(t, "pitch_deg", 0.0) or 0.0), float(getattr(t, "roll_deg", 0.0) or 0.0)):
                    break
                cur = self._target_by_id(target_id)
                if cur is None or self._motion_targets_age() > APPROACH_MAX_AGE_S:
                    lost = True  # stop when the target is lost or stale (never re-target someone else)
                    break
                now = time.monotonic()
                if use_visual and now - last_vis_ts >= 0.09:
                    last_vis_ts = now
                    _, cl = self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=True)
                    # Close to the caller their body fills the view: only a small target leaves room for a real obstacle.
                    if not cl.valid or (float(getattr(cur, "height", 0.0) or 0.0) < 0.5 and (cl.blocked_front or self.visual_reflex.stalled_s >= 0.72)):
                        self.motion_hold()
                        lease.approach_target = None  # the people exemption never carries into the escape
                        lease.approach_identity = None
                        if cl.valid:
                            await self._escape_obstacle(preferred_dir=cl.recommended_escape_dir, reason=cl.reason)
                        return
                v, omega, rng = approach_command(cur, getattr(t, "obstacle_cm", None))
                if rng is not None and rng <= APPROACH_STOP_M:
                    reached = True
                    break
                if not self.drive_target(v, omega, owner="come_here", lease=lease, source="come_here"):
                    break  # STOP, tilt or a takeover revoked the lease
                await asyncio.sleep(0.05)
        finally:
            lease.approach_target = None
            lease.approach_identity = None
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_hold()

        if reached:
            await self.emit_beep("happy", subtitle="Right here, buddy!", expression="heart")
        elif lost:
            await self.emit_beep("sheepish", subtitle="Lost sight of you — where'd you go?", expression="wink")
            await self._emit_event({"type": "action_blocked", "cmd": "come_here", "reason": "target_lost", "detail": "Lost the caller"})

    async def _go_to(self, target: str) -> None:
        """Navigate to a saved place, 'home', 'dock', or obstacle-aware 'explore'."""
        assert self.link.client is not None
        client = self.link.client
        norm_target = target.strip().lower()

        if norm_target in ("dock", "charger", "charging dock", "base"):
            await client.motion.return_to_dock()
            return

        nav_kw: dict[str, Any] = {"on_relocalize": self._on_relocalize} if self._on_relocalize is not None else {}
        if norm_target in self.places:
            spot = self.places[norm_target]
            await self._navigate_to_xy(spot["x"], spot["y"], label=norm_target, **nav_kw)
            return

        # Fuzzy match saved places ("the kitchen" -> "kitchen")
        if norm_target:
            for name, spot in self.places.items():
                if name in norm_target or norm_target in name:
                    await self._navigate_to_xy(spot["x"], spot["y"], label=name, **nav_kw)
                    return

        # Check World Model remembered objects first -> turn toward its known room bearing!
        if norm_target and norm_target not in EXPLORE_TARGETS and self.world_model is not None and hasattr(self.world_model, "find_object"):
            known_obj = self.world_model.find_object(norm_target)
            if known_obj is not None:
                target_bearing = float(known_obj.get("world_bearing_deg", self.world_model.pose_yaw_deg))
                delta_deg = _wrap_angle_deg(target_bearing - self.world_model.pose_yaw_deg)
                if abs(delta_deg) >= 15.0:
                    await self._drive_turn(delta_deg)

        # "explore" / "over_there" / unknown room area: safe autonomous obstacle-avoiding roam
        await self._explore_safely(duration_s=4.5)

    def _live_pose(self) -> tuple[float, float, float, bool]:
        """Return `(x_m, y_m, yaw_deg, is_firmware_vio)` preferring firmware VIO when non-zero, else fused world_model."""
        client = self.link.client
        t = getattr(client, "telemetry", None) if client is not None else None
        if t is not None and (abs(float(getattr(t, "pos_x_m", 0.0) or 0.0)) > 1e-4 or abs(float(getattr(t, "pos_y_m", 0.0) or 0.0)) > 1e-4):
            return float(t.pos_x_m), float(t.pos_y_m), float(t.yaw_deg), True
        if self.world_model is not None:
            return (
                float(self.world_model.pose_x_m),
                float(self.world_model.pose_y_m),
                float(self.world_model.pose_yaw_deg),
                False,
            )
        if t is not None:
            return float(t.pos_x_m), float(t.pos_y_m), float(t.yaw_deg), False
        return 0.0, 0.0, 0.0, False

    async def start_map_navigation(
        self,
        *,
        gx: float,
        gy: float,
        label: str,
        target_room: str = "",
        waypoints: list[dict[str, Any]] | None = None,
        warnings: list[str] | None = None,
        auto_stand: bool = True,
        is_patrol: bool = False,
        on_relocalize: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Cancel any active task and launch real-time preemptible 6-DoF navigation (<50 ms launch!)."""
        if not self.link.connected or self.link.client is None:
            return {"ok": False, "error": "Not connected to Beni"}
        if self._check_live_tilt(self.link.client):
            self.navigator.push_event("safety_hold", self._tilt_interlock_detail or "Safety tilt interlock active")
            return {"ok": False, "error": self._tilt_interlock_detail or "Safety tilt interlock active"}

        stop_gen = self._stop_gen
        self._launch_gen += 1
        my_launch = self._launch_gen

        has_active = self._active_task is not None and not self._active_task.done()
        has_social = self._social_task is not None and not self._social_task.done()
        trk_active = bool(getattr(self.link.client.telemetry, "tracking_active", False))
        if has_active or has_social or trk_active or self._tracking_active:
            await self.preempt_stop(estop=False, beep=False, user_stop=False)
        else:
            self._tracking_active = False

        if self._stop_gen != stop_gen or self._launch_gen != my_launch:
            return {"ok": False, "cancelled": True, "navigation": self.navigation_status()}

        async def _run() -> None:
            _fresh_operation_lease()
            async with self._exec_lock:
                if self._stop_gen != stop_gen or self._launch_gen != my_launch:
                    return
                self._active_label = f"{'patrol' if is_patrol else 'navigate'}:{label}"
                try:
                    await self._navigate_to_xy(
                        gx,
                        gy,
                        label=label,
                        waypoints=waypoints,
                        target_room=target_room,
                        warnings=warnings,
                        auto_stand=auto_stand,
                        is_patrol=is_patrol,
                        on_relocalize=on_relocalize,
                    )
                except asyncio.CancelledError:
                    self.navigator.mark_cancelled(f"Cancelled route to {label}")
                    await self._emit_event({"type": "nav_updated", "navigation": self.navigation_status()})
                    raise
                finally:
                    self._active_label = "idle"
                    self._last_activity_ts = time.monotonic()

        while self._active_task is not None and not self._active_task.done():
            await self._cancel_and_drain(self._active_task)
            if self._stop_gen != stop_gen or self._launch_gen != my_launch:
                return {"ok": False, "cancelled": True, "navigation": self.navigation_status()}
        self._active_task = asyncio.create_task(_run(), name=f"map-nav:{label}")
        await asyncio.sleep(0.01)
        return {"ok": True, "navigation": self.navigation_status()}

    async def _navigate_to_xy(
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
        """Delegate real-time 20 Hz closed-loop 6-DoF navigation to WaypointNavigator."""
        await self.navigator.navigate_to_xy(
            gx,
            gy,
            label=label,
            waypoints=waypoints,
            target_room=target_room,
            warnings=warnings,
            auto_stand=auto_stand,
            is_patrol=is_patrol,
            on_relocalize=on_relocalize,
        )

    async def _explore_safely(self, duration_s: float = 4.5) -> None:
        assert self.link.client is not None
        client = self.link.client
        use_visual = self._visual_guard_active()
        if use_visual:
            scan = await self._head_scan_for_clear_direction(include_rear=True)
            best = scan.get("best_dir")
            if best == "left":
                await self._drive_turn(60.0)
            elif best == "right":
                await self._drive_turn(-60.0)
            elif best == "behind":
                await self._drive_turn(180.0)
            self.visual_reflex.reset(self.link.get_latest_jpeg())
            if (
                self.world_model is not None
                and hasattr(self.world_model, "front_hazard_is_fresh")
                and self.world_model.front_hazard_is_fresh()
            ):
                fh = self.world_model.front_hazard
                why = f"VLM front hazard: {fh.get('what') or 'cabinet/wall'}"
                self.world_model.record_hazard("cupboard", why)
                await self._escape_obstacle(
                    preferred_dir=str(fh.get("escape_side") or "left"),
                    reason=why,
                )
        last_vis_ts = 0.0
        t0 = time.monotonic()
        aborted = False
        try:
            while time.monotonic() - t0 < duration_s:
                if self._check_live_tilt(client):
                    aborted = True
                    break
                now = time.monotonic()
                if use_visual and now - last_vis_ts >= 0.09:
                    last_vis_ts = now
                    _, cl = self.visual_reflex.update(self.link.get_latest_jpeg(), commanding_motion=True)
                    if not cl.valid:
                        self.motion_hold()
                        aborted = True
                        await self.emit_beep("alert", subtitle="Camera unavailable — stopping explore!", expression="angry")
                        await self._emit_event({"type": "action_blocked", "cmd": "go_to", "reason": "camera_unavailable", "detail": cl.reason})
                        break
                    if cl.blocked_front or self.visual_reflex.stalled_s >= 0.68:
                        self.motion_hold()
                        if self.world_model is not None:
                            self.world_model.record_hazard("cupboard", cl.reason)
                        await self._escape_obstacle(preferred_dir=cl.recommended_escape_dir, reason=cl.reason)
                        continue
                t = client.telemetry
                if 0 < t.obstacle_cm < self.config.obstacle_stop_cm + 22:
                    if not self.drive_target(0.0, -0.82 * PLANNER_DPS_PER_TURN, owner="explore"):
                        aborted = True
                        break
                    await asyncio.sleep(0.25)  # refresh inside the 300 ms deadman
                    self.drive_target(0.0, -0.82 * PLANNER_DPS_PER_TURN, owner="explore")
                    await asyncio.sleep(0.25)
                    continue
                if not self.drive_target(0.48 * PLANNER_MPS_PER_LY, 0.0, owner="explore"):
                    aborted = True
                    break
                await asyncio.sleep(0.06)
        finally:
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_hold()
        if not aborted:
            await self.emit_beep("curious", subtitle="Area scouted!", expression="cool")

    async def _droid_dance(self) -> None:
        """Unmistakable 2.4s beat-synced Star Wars astromech celebration dance (preemptable by stop)."""
        assert self.link.client is not None
        client = self.link.client
        await self.emit_beep("fanfare", subtitle="Droid dance!", expression="music_pulse")
        # Full 10-step joyful bounce + roll + yaw-wiggle sequence (~2.4s) so dance is unmistakable on rug!
        steps = [
            (0.90, 0.70, 0.45, 0.24),
            (0.18, -0.70, -0.45, 0.24),
            (0.90, 0.70, 0.45, 0.24),
            (0.18, -0.70, -0.45, 0.24),
            (0.85, 0.0, 0.65, 0.26),
            (0.22, 0.0, -0.65, 0.26),
            (0.90, 0.75, 0.35, 0.22),
            (0.18, -0.75, -0.35, 0.22),
            (0.88, 0.65, 0.0, 0.22),
            (0.25, -0.65, 0.0, 0.22),
        ]
        tilted = False
        try:
            for h_v, roll_v, rx_v, seg_dur in steps:
                if self._check_live_tilt(client):
                    tilted = True
                    break
                end = time.monotonic() + seg_dur
                while time.monotonic() < end:
                    if self._check_live_tilt(client):
                        tilted = True
                        break
                    if not self.drive_sticks(turn=rx_v * self.yaw_sign, roll=roll_v, height=h_v, owner="dance"):
                        tilted = self._tilt_interlock
                        break
                    await asyncio.sleep(0.04)
                if tilted:
                    break
        except asyncio.CancelledError:
            raise
        finally:
            self.safety.mark_commanded_motion()
            self.active_cmd = (0.0, 0.0, 16.0 / 31.0)
            self.motion_clear_height()
            self.motion_hold()
            if tilted:
                await self._emit_event(
                    {"type": "action_blocked", "cmd": "dance", "reason": "tilt_interlock", "detail": self._tilt_interlock_detail or "Tilted during dance."}
                )

    # ------------------------------------------------------------------ idle droid life

    async def idle_tick(self) -> None:
        """Subtle occasional idle curiosity when Beni is standing around untouched (respects tracking/interlock)."""
        if (
            not self.config.idle_life_enabled
            or self.busy
            or self._tracking_active
            or self._tilt_interlock
            or not self.link.connected
            or self.link.direct_ucp_plaintext
        ):
            return
        if time.monotonic() - self._last_activity_ts < 22.0:
            return
        self._last_activity_ts = time.monotonic()
        client = self.link.client
        if client is None or client.telemetry.robot_state != int(RobotPostureState.BALANCING):
            return
        lease, _why = self.motion_core.try_acquire("idle")  # never preempts anyone: idle life only when motion is free
        if lease is None:
            return
        try:
            # Subtle curious head tilt only — keep steady droid BLUE eyes (no random gold/white wink flash!)
            if self.motion_core.set_sticks(lease=lease, roll=0.22, ry=0.25):
                await asyncio.sleep(0.28)
        finally:
            self.motion_core.release(lease)
