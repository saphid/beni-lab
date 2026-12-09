"""Ultra-responsive 50 Hz Mac Trackpad drive engine, WebSocket hub, and kinematics shaper for Beni.

Designed specifically around physical Beni's (LZ110) non-holonomic two-wheeled balancing dynamics:
- Primary locomotion: forward/reverse velocity (`ly`) + yaw rate (`rx`), auto-corrected by `yaw_sign`
- Secondary expressive/terrain axes: dynamic auto-bank body roll (`roll`), automatic carpet-lip
  reverse stance lift (`height`), and camera gimbal pitch (`ry`)
- Hardware-tuned rug stiction floor + brief breakaway kick for thick ribbed rugs
- Triple-layer deadman safety (client release burst + 250 ms server watchdog + 500 ms pynebi TTL)
- Supports browser Pointer-Lock / Tether / Finger-Flow / Two-Finger Glide AND native macOS
  `MultitouchSupport.framework` glass helper (`scripts/mac_trackpad_pilot.py`) with live HUD mirroring.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from nebi.types import DEFAULT_BODY_HEIGHT, RobotPostureState, SpeedGear

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAC_HELPER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "mac_trackpad_pilot.py"

VALID_STEERING_MAPS = frozenset({"curvature", "agile", "tank"})
GEAR_NAME_TO_ENUM = {
    "soft": SpeedGear.SOFT,
    "slow": SpeedGear.SOFT,
    "standard": SpeedGear.STANDARD,
    "normal": SpeedGear.STANDARD,
    "sport": SpeedGear.SPORT,
    "fast": SpeedGear.SPORT,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _finite_float(val: Any, default: float, lo: float, hi: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return _clamp(f, lo, hi)


@dataclass
class TrackpadConfig:
    """Live-tunable response curve and terrain assist settings for trackpad driving."""

    deadzone: float = 0.06
    expo: float = 0.42
    max_speed: float = 0.85
    max_turn: float = 0.90
    steering_map: str = "curvature"  # "curvature" | "agile" | "tank"
    car_reverse_steer: bool = False
    rug_assist: bool = True
    rug_ly_floor: float = 0.26
    rug_rx_floor: float = 0.36
    breakaway_boost: float = 0.16
    breakaway_ms: float = 95.0
    auto_bank: bool = True
    bank_gain: float = 0.55
    carpet_reverse_lift: bool = True
    reverse_lift_height: float = 0.78
    obstacle_guard: bool = True
    base_height: float = DEFAULT_BODY_HEIGHT
    deadman_ms: int = 260

    def update_from_dict(self, data: dict[str, Any]) -> None:
        if "deadzone" in data:
            self.deadzone = _finite_float(data["deadzone"], self.deadzone, 0.0, 0.30)
        if "expo" in data:
            self.expo = _finite_float(data["expo"], self.expo, 0.0, 1.0)
        if "max_speed" in data:
            self.max_speed = _finite_float(data["max_speed"], self.max_speed, 0.20, 1.0)
        if "max_turn" in data:
            self.max_turn = _finite_float(data["max_turn"], self.max_turn, 0.20, 1.0)
        if "steering_map" in data and str(data["steering_map"]).lower() in VALID_STEERING_MAPS:
            self.steering_map = str(data["steering_map"]).lower()
        if "car_reverse_steer" in data:
            self.car_reverse_steer = bool(data["car_reverse_steer"])
        if "rug_assist" in data:
            self.rug_assist = bool(data["rug_assist"])
        if "rug_ly_floor" in data:
            self.rug_ly_floor = _finite_float(data["rug_ly_floor"], self.rug_ly_floor, 0.0, 0.55)
        if "rug_rx_floor" in data:
            self.rug_rx_floor = _finite_float(data["rug_rx_floor"], self.rug_rx_floor, 0.0, 0.65)
        if "breakaway_boost" in data:
            self.breakaway_boost = _finite_float(data["breakaway_boost"], self.breakaway_boost, 0.0, 0.35)
        if "breakaway_ms" in data:
            self.breakaway_ms = _finite_float(data["breakaway_ms"], self.breakaway_ms, 0.0, 300.0)
        if "auto_bank" in data:
            self.auto_bank = bool(data["auto_bank"])
        if "bank_gain" in data:
            self.bank_gain = _finite_float(data["bank_gain"], self.bank_gain, 0.0, 1.0)
        if "carpet_reverse_lift" in data:
            self.carpet_reverse_lift = bool(data["carpet_reverse_lift"])
        if "obstacle_guard" in data:
            self.obstacle_guard = bool(data["obstacle_guard"])
        if "base_height" in data:
            self.base_height = _finite_float(data["base_height"], self.base_height, 0.05, 0.98)
        if "deadman_ms" in data:
            self.deadman_ms = int(_finite_float(data["deadman_ms"], float(self.deadman_ms), 120.0, 1000.0))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ShapedDrive:
    """Final actuator command produced by `TrackpadShaper`."""

    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    roll: float = 0.0
    height: float = DEFAULT_BODY_HEIGHT
    active: bool = False
    breakaway_active: bool = False
    obstacle_clamped: bool = False
    reverse_lifted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ly": round(self.ly, 4),
            "rx": round(self.rx, 4),
            "ry": round(self.ry, 4),
            "roll": round(self.roll, 4),
            "height": round(self.height, 4),
            "active": self.active,
            "breakaway_active": self.breakaway_active,
            "obstacle_clamped": self.obstacle_clamped,
            "reverse_lifted": self.reverse_lifted,
        }


class TrackpadShaper:
    """Maps a normalized 2D trackpad vector `(x, y)` into crisp, rug-capable Beni actuator axes."""

    def __init__(self, config: TrackpadConfig | None = None) -> None:
        self.config = config or TrackpadConfig()
        self._was_moving: bool = False
        self._motion_started_ts: float = 0.0
        self._last_reverse_ts: float = 0.0

    def reset(self) -> None:
        self._was_moving = False
        self._motion_started_ts = 0.0
        self._last_reverse_ts = 0.0

    def shape(
        self,
        raw_x: float,
        raw_y: float,
        *,
        now: float | None = None,
        ry: float = 0.0,
        height: float | None = None,
        roll: float | None = None,
        turbo: bool = False,
        yaw_sign: float = 1.0,
        obstacle_blocked_front: bool = False,
    ) -> ShapedDrive:
        """Convert normalized trackpad vector (`x` right/left, `y` fwd/rev) into Beni UCP axes."""
        ts = time.monotonic() if now is None else now
        cfg = self.config

        x = _clamp(raw_x, -1.0, 1.0)
        y = _clamp(raw_y, -1.0, 1.0)
        ry_cmd = _clamp(ry, -1.0, 1.0)
        target_height = _clamp(cfg.base_height if height is None else height, 0.05, 0.98)

        mag = math.hypot(x, y)
        dz = cfg.deadzone
        if mag <= dz:
            self._was_moving = False
            # Keep reverse height briefly while decelerating off a carpet lip (220 ms)
            reverse_lifted = False
            if cfg.carpet_reverse_lift and height is None and (ts - self._last_reverse_ts) < 0.22:
                target_height = max(target_height, cfg.reverse_lift_height)
                reverse_lifted = True
            return ShapedDrive(
                ly=0.0,
                rx=0.0,
                ry=ry_cmd,
                roll=_clamp(0.0 if roll is None else roll, -1.0, 1.0),
                height=target_height,
                active=abs(ry_cmd) > 0.02 or (roll is not None and abs(roll) > 0.02),
                breakaway_active=False,
                obstacle_clamped=False,
                reverse_lifted=reverse_lifted,
            )

        # Normalize direction and apply radial deadzone + cubic-linear expo blend
        ux = x / mag
        uy = y / mag
        clamped_mag = min(1.0, mag)
        m = (clamped_mag - dz) / max(1e-6, 1.0 - dz)
        shaped_mag = (1.0 - cfg.expo) * m + cfg.expo * (m * m * m)

        speed_cap = 1.0 if turbo else cfg.max_speed
        turn_cap = 1.0 if turbo else cfg.max_turn

        # Map 2D vector into non-holonomic (ly, rx)
        smap = cfg.steering_map
        if smap == "agile":
            # Higher yaw authority on small lateral drags for tight indoor/rug carving
            ly_unit = uy * shaped_mag
            rx_unit = math.copysign(abs(ux) ** 0.74, ux) * shaped_mag
        elif smap == "tank":
            # Differential wheel mix projected back to (ly, rx)
            left_w = _clamp(uy + ux, -1.0, 1.0)
            right_w = _clamp(uy - ux, -1.0, 1.0)
            ly_unit = 0.5 * (left_w + right_w) * shaped_mag
            rx_unit = 0.5 * (left_w - right_w) * shaped_mag
        else:
            # "curvature": smooth sweeping arcs at speed, crisp in-place spin when |uy| is small
            ly_unit = uy * shaped_mag
            curve_gain = 1.0 - 0.16 * abs(uy)
            rx_unit = ux * shaped_mag * curve_gain

        ly_cmd = _clamp(ly_unit * speed_cap, -1.0, 1.0)
        rx_cmd = _clamp(rx_unit * turn_cap, -1.0, 1.0)

        # Optional car-style reverse steering (flip yaw when backing up)
        if cfg.car_reverse_steer and ly_cmd < -0.05:
            rx_cmd = -rx_cmd

        # Track standstill -> motion transition for rug stiction breakaway pulse
        if not self._was_moving:
            self._was_moving = True
            self._motion_started_ts = ts

        breakaway_active = False
        if cfg.rug_assist:
            elapsed_ms = (ts - self._motion_started_ts) * 1000.0
            in_breakaway = cfg.breakaway_ms > 0.0 and elapsed_ms < cfg.breakaway_ms
            if abs(ly_cmd) > 0.015:
                floor = cfg.rug_ly_floor
                ly_cmd = math.copysign(floor + (1.0 - floor) * abs(ly_cmd), ly_cmd)
                if in_breakaway:
                    ly_cmd = _clamp(ly_cmd + math.copysign(cfg.breakaway_boost, ly_cmd), -1.0, 1.0)
                    breakaway_active = True
            if abs(rx_cmd) > 0.015:
                floor = cfg.rug_rx_floor
                rx_cmd = math.copysign(floor + (1.0 - floor) * abs(rx_cmd), rx_cmd)
                if in_breakaway:
                    rx_cmd = _clamp(rx_cmd + math.copysign(cfg.breakaway_boost, rx_cmd), -1.0, 1.0)
                    breakaway_active = True

        # Front obstacle guard: clamp forward velocity to 0, while ALWAYS allowing turn & reverse
        obstacle_clamped = False
        if cfg.obstacle_guard and obstacle_blocked_front and ly_cmd > 0.0:
            ly_cmd = 0.0
            obstacle_clamped = True

        # Automatic carpet-lip reverse stance lift
        reverse_lifted = False
        if cfg.carpet_reverse_lift and height is None:
            if ly_cmd < -0.15:
                self._last_reverse_ts = ts
                target_height = max(target_height, cfg.reverse_lift_height)
                reverse_lifted = True
            elif (ts - self._last_reverse_ts) < 0.22:
                target_height = max(target_height, cfg.reverse_lift_height)
                reverse_lifted = True

        # Dynamic auto-bank body roll into turns
        if roll is not None:
            roll_cmd = _clamp(roll, -1.0, 1.0)
        elif cfg.auto_bank:
            bank = rx_cmd * cfg.bank_gain * (0.35 + 0.65 * abs(ly_cmd))
            roll_cmd = _clamp(bank, -0.65, 0.65)
        else:
            roll_cmd = 0.0

        # Apply calibrated yaw sign (+1.0 => +rx turns RIGHT; -1.0 => inverted)
        sign = -1.0 if yaw_sign < 0.0 else 1.0
        rx_out = _clamp(rx_cmd * sign, -1.0, 1.0)

        return ShapedDrive(
            ly=ly_cmd,
            rx=rx_out,
            ry=ry_cmd,
            roll=roll_cmd,
            height=target_height,
            active=True,
            breakaway_active=breakaway_active,
            obstacle_clamped=obstacle_clamped,
            reverse_lifted=reverse_lifted,
        )


class TrackpadDriveHub:
    """Dedicated 50 Hz trackpad WebSocket controller attached to `DroidRuntime`.

    Maintains a strict 260 ms deadman watchdog, preempts autonomous voice actions on touch,
    and mirrors native Mac Glass capacitive finger telemetry to any open browser `/trackpad` HUD.
    """

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.config = TrackpadConfig()
        self.shaper = TrackpadShaper(self.config)
        self._clients: dict[WebSocket, dict[str, Any]] = {}
        self._active_driver: WebSocket | None = None
        self._active_source: str = "idle"
        self._last_drive_ts: float = 0.0
        self._last_shaped: ShapedDrive = ShapedDrive()
        self._last_raw: dict[str, float] = {"x": 0.0, "y": 0.0}
        self._last_fingers: list[dict[str, Any]] = []
        self._last_mirror_ts: float = 0.0
        self._cmd_count: int = 0
        self._hz_window_start: float = time.monotonic()
        self._hz_window_count: int = 0
        self._current_hz: float = 0.0
        self._watchdog_task: asyncio.Task[None] | None = None

    @property
    def mac_glass_connected(self) -> bool:
        return any(meta.get("role") == "mac_glass" for meta in self._clients.values())

    def _ensure_watchdog(self) -> None:
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop(), name="beni-trackpad-deadman")

    async def shutdown(self) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watchdog_task
        self._watchdog_task = None
        self._neutralize("shutdown")

    def _is_front_blocked(self) -> bool:
        link = self.runtime.link
        if not link.connected or link.client is None:
            return False
        obs = getattr(link.client.telemetry, "obstacle_cm", 0) or 0
        if 0 < obs < self.runtime.config.obstacle_stop_cm:
            return True
        cl = getattr(self.runtime, "_last_clearance", None)
        if cl is not None and getattr(cl, "blocked_front", False):
            return True
        return False

    def _core(self) -> Any:
        return getattr(getattr(self.runtime, "executor", None), "motion_core", None)

    def _sync_base_height(self) -> None:
        """`config.base_height` is display only: MotionCore's operator height (the default when none)."""
        base = getattr(self._core(), "base_height", None)
        if callable(base):
            with contextlib.suppress(Exception):
                self.config.base_height = float(base())

    def _height_in_force(self) -> float:
        """The body height the robot holds: MotionCore's delivered stance (`stance_heights()[1]`), else what it
        commands; the operator height only without a MotionCore (test doubles)."""
        heights = getattr(self._core(), "stance_heights", None)
        if callable(heights):
            with contextlib.suppress(Exception):
                commanded, delivered = heights()
                for value in (delivered, commanded):
                    if value is not None:
                        return float(value)
        return float(self.config.base_height)

    def _neutralize(self, reason: str = "neutral") -> None:
        self._sync_base_height()
        self._active_driver = None
        self._active_source = "idle"
        self._last_raw = {"x": 0.0, "y": 0.0}
        self._last_shaped = ShapedDrive(height=self.config.base_height)
        self.shaper.reset()
        self.runtime._manual_drive_active = False
        self.runtime._manual_drive_cmd = (0.0, 0.0, float(self.config.base_height))
        # Releasing the manual lease neutralizes only while manual drive still owns motion: if an exclusive
        # autonomous maneuver took over, the manual lease is already revoked and the release never touches its axes.
        ex = getattr(self.runtime, "executor", None)
        if ex is not None and hasattr(ex, "manual_release"):
            with contextlib.suppress(Exception):
                ex.manual_release()  # not a height request: only an explicit `h` sets the operator height
        if reason in ("stop", "estop", "tilt_interlock", "shutdown") and ex is not None and hasattr(ex, "motion_core"):
            ex.motion_core.revoke_all(f"trackpad {reason}")
        logger.debug("Trackpad neutralized (%s)", reason)

    async def _watchdog_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.05)
                if self._active_driver is not None:
                    timeout_s = self.config.deadman_ms / 1000.0
                    if (time.monotonic() - self._last_drive_ts) > timeout_s:
                        self._neutralize("deadman_timeout")
                        await self._broadcast_state(force=True)
                now = time.monotonic()
                dt = now - self._hz_window_start
                if dt >= 0.5:
                    self._current_hz = round(self._hz_window_count / max(dt, 1e-3), 1)
                    self._hz_window_start = now
                    self._hz_window_count = 0
        except asyncio.CancelledError:
            pass

    async def handle_drive(self, ws: WebSocket, msg: dict[str, Any]) -> dict[str, Any]:
        """Process one incoming 2D trackpad drive packet and apply directly to Beni at 50 Hz."""
        now = time.monotonic()
        raw_x = _finite_float(msg.get("x"), 0.0, -1.0, 1.0)
        raw_y = _finite_float(msg.get("y"), 0.0, -1.0, 1.0)
        ry = _finite_float(msg.get("ry"), 0.0, -1.0, 1.0)
        height = None if msg.get("h") is None else _finite_float(msg.get("h"), self.config.base_height, 0.05, 0.98)
        roll = None if msg.get("roll") is None else _finite_float(msg.get("roll"), 0.0, -1.0, 1.0)
        turbo = bool(msg.get("turbo", False))
        source = str(msg.get("mode") or self._clients.get(ws, {}).get("role") or "trackpad")
        fingers = msg.get("fingers")
        if isinstance(fingers, list):
            self._last_fingers = fingers[:6]
        elif self._clients.get(ws, {}).get("role") != "mac_glass":
            self._last_fingers = []

        # An explicit `h` is the operator's height (MotionCore, no lease): an idle packet changes it without taking
        # a manual lease; a driving packet sets it through `manual_drive`. `config.base_height` only mirrors it.
        # A refused idle `h` (plant lease, tilt, no live connection) is dropped, not retried: the packet goes on without
        # it and the reply says `blocked` with the height that stays in force.
        core = self._core()
        height_refused = False
        if height is not None and abs(raw_x) <= self.config.deadzone and abs(raw_y) <= self.config.deadzone \
                and callable(getattr(core, "set_operator_height", None)):
            if not core.set_operator_height(height):
                height_refused, height = True, None
        self._sync_base_height()

        # Preempt any autonomous voice maneuver the instant human touches the trackpad
        npc = getattr(self.runtime, "npc", None)
        has_npc_goals = bool(npc is not None and (npc.goals.active_goal is not None or npc.goals.paused_goals))
        if (abs(raw_x) > self.config.deadzone or abs(raw_y) > self.config.deadzone) and (
            self.runtime.executor.busy or has_npc_goals
        ):
            if npc is not None:
                npc.goals.cancel_all("Trackpad drive preemption")
            if self.runtime.executor.busy:
                await self.runtime.executor.preempt_stop(estop=False, beep=False)

        yaw_sign = float(getattr(self.runtime.executor, "yaw_sign", 1.0))
        shaped = self.shaper.shape(
            raw_x,
            raw_y,
            now=now,
            ry=ry,
            height=height,
            roll=roll,
            turbo=turbo,
            yaw_sign=yaw_sign,
            obstacle_blocked_front=self._is_front_blocked(),
        )

        self._last_raw = {"x": round(raw_x, 4), "y": round(raw_y, 4)}
        self._last_shaped = shaped
        # Only active drive frames or the current driver may refresh the deadman watchdog!
        if shaped.active or self._active_driver is ws:
            self._last_drive_ts = now
        self._cmd_count += 1
        self._hz_window_count += 1

        link = self.runtime.link
        if shaped.active:
            if (
                link.connected
                and link.client is not None
                and hasattr(self.runtime.executor, "_check_live_tilt")
                and self.runtime.executor._check_live_tilt(link.client)
            ):
                self._neutralize("tilt_interlock")
                return {
                    "t": "blocked",
                    "reason": "tilt_interlock",
                    "detail": getattr(self.runtime.executor, "_tilt_interlock_detail", "Tilted / picked up"),
                }
            self._active_driver = ws
            self._active_source = source
            eff_ly = shaped.ly
            eff_turn = shaped.rx
            self.runtime._manual_drive_active = True
            self.runtime._manual_drive_ts = now
            self.runtime._manual_drive_cmd = (float(eff_ly), float(eff_turn), float(shaped.height))
            self.runtime.executor._last_activity_ts = now
            if hasattr(self.runtime.executor, "safety"):
                self.runtime.executor.safety.mark_commanded_motion(now)
            if link.connected and link.client is not None:
                # An explicit `h` is the operator's height; the carpet reverse lift is a temporary floor on the manual
                # lease (never below the operator height); otherwise no height (the lift, if any, ends).
                lift = self.config.reverse_lift_height if shaped.reverse_lifted and height is None else None
                self.runtime.executor.manual_drive(ly=eff_ly, turn=eff_turn, height=height if height is not None else lift,
                                                   ry=shaped.ry, roll=shaped.roll, persist=height is not None, floor=lift is not None)
        else:
            was_active_driver = self._active_driver is ws
            if was_active_driver:
                self._active_driver = None
                self._active_source = "idle"
                self.runtime._manual_drive_active = False
                self.runtime._manual_drive_cmd = (0.0, 0.0, float(shaped.height))
                # Finger lifted: end manual drive (neutral now, then the 2 s manual linger). Releasing a lease that
                # autonomy already took over is a no-op, so this never stomps an exclusive maneuver.
                self.runtime.executor.manual_release()

        # Mirror live state to other viewers (e.g., native Mac Glass -> browser FPV HUD) at <=30 Hz
        if len(self._clients) > 1 and (now - self._last_mirror_ts) >= 0.032:
            self._last_mirror_ts = now
            await self._broadcast_state(exclude=ws)

        ack: dict[str, Any] = {
            "t": "ack",
            "shaped": shaped.to_dict(),
            "hz": self._current_hz,
            "source": self._active_source,
            "mac_glass": self.mac_glass_connected,
        }
        if height_refused:
            ack.update({"t": "blocked", "reason": "height_refused", "height": self._height_in_force(),
                        "operator_height": float(self.config.base_height),
                        "detail": "Height not changed (plant measurement, tilt or no live robot connection)"})
        if "ts" in msg:
            ack["ts"] = msg["ts"]
        return ack

    async def handle_stop(self, ws: WebSocket, *, estop: bool = False) -> None:
        self._last_fingers = []
        npc = getattr(self.runtime, "npc", None)
        if npc is not None:
            npc.goals.cancel_all("Trackpad E-STOP" if estop else "Trackpad stop")
        if estop:
            self._neutralize("estop")
            await self.runtime.executor.preempt_stop(estop=True, beep=True)
        else:
            self._neutralize("stop")
            # Always call preempt_stop (never gate on executor.busy!) so _stop_gen fences any pending launch!
            await self.runtime.executor.preempt_stop(estop=False, beep=False)
        await self._broadcast_state(exclude=ws, force=True)

    async def handle_quick_action(self, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Low-latency posture/gear/stunt shortcuts right from the Trackpad Studio or Mac Glass."""
        act = action.strip().lower()
        params = args or {}
        link = self.runtime.link
        if not link.connected or link.client is None:
            return {"ok": False, "detail": "Not connected to Beni"}
        client = link.client

        if act == "stand":
            self._neutralize("stand")
            ok = await self.runtime.executor._ensure_standing(force=bool(params.get("force", False)))
            return {"ok": ok, "action": "stand"}
        if act == "sit":
            self._neutralize("sit")
            npc = getattr(self.runtime, "npc", None)
            if npc is not None:
                npc.goals.cancel_all("Trackpad sit")
            # An operator sit is manual input: ONE scoped manual lease taken before any await (executor.operator_sit).
            res = await self.runtime.executor.operator_sit(client, label="trackpad sit")
            return {**res, "action": "sit"}

        if act == "gear":
            gear_name = str(params.get("gear", "standard")).lower()
            gear = GEAR_NAME_TO_ENUM.get(gear_name, SpeedGear.STANDARD)
            # Operator gear change under the manual lease (which preempts autonomy and plant runs rather than
            # silently changing their bits). Physical SPORT is held at STANDARD (bits 54-55 FOLD).
            ex = self.runtime.executor
            lease = ex.manual_lease()
            wire = ex.motion_core.set_gear(gear, lease=lease) if lease is not None else None
            return {"ok": wire is not None, "action": "gear", "gear": gear_name}
        if act == "jump":
            self._neutralize("jump")
            if hasattr(self.runtime.executor, "_check_live_tilt") and self.runtime.executor._check_live_tilt(client):
                return {"ok": False, "action": "jump", "reason": "tilt_interlock"}
            if hasattr(self.runtime.executor, "execute_plan"):
                from beni_droid.brain import DroidAction, DroidPlan

                await self.runtime.executor.execute_plan(
                    DroidPlan(
                        transcript="[Trackpad] jump",
                        mood="excited",
                        beep_style="excited",
                        expression="happy",
                        subtitle="Trackpad Jump!",
                        actions=[DroidAction("jump", {})],
                        route="trackpad",
                    )
                )
            else:
                if client.telemetry.robot_state != int(RobotPostureState.BALANCING):
                    await self.runtime.executor._ensure_standing()
                core = self.runtime.executor.motion_core
                lease, _why = core.try_acquire("stunt", preempt=True)
                if lease is not None:
                    try:
                        await core.stunt(lease, "jump")
                    finally:
                        core.release(lease)
            return {"ok": True, "action": "jump"}
        if act == "turn_around":
            self._neutralize("turn_around")
            if hasattr(self.runtime.executor, "_check_live_tilt") and self.runtime.executor._check_live_tilt(client):
                return {"ok": False, "action": "turn_around", "reason": "tilt_interlock"}
            if getattr(link, "is_physical", False) and hasattr(self.runtime.executor, "run_exclusive_motion"):
                # Route physical 180° spin through executor._active_task / _exec_lock so STOP cancels it immediately!
                async def _do_turn_180() -> dict[str, Any]:
                    if client.telemetry.robot_state != int(RobotPostureState.BALANCING):
                        if not await self.runtime.executor._ensure_standing():
                            return {"ok": False, "action": "turn_around", "reason": "not_standing"}
                    await self.runtime.executor._drive_turn(180.0)
                    return {"ok": True, "action": "turn_around"}

                return await self.runtime.executor.run_exclusive_motion("trackpad:turn_around", _do_turn_180)
            if client.telemetry.robot_state != int(RobotPostureState.BALANCING):
                if not await self.runtime.executor._ensure_standing():
                    return {"ok": False, "action": "turn_around", "reason": "not_standing"}
            if getattr(link, "is_physical", False) and hasattr(self.runtime.executor, "_drive_turn"):
                # Physical LZ110 bit 62 (`turn_around()`) is standing long jump, NOT 180° spin!
                await self.runtime.executor._drive_turn(180.0)
            else:  # simulator: bit-62 quick turn as a MotionCore pulse under a stunt lease
                core = self.runtime.executor.motion_core
                lease, why = core.try_acquire("stunt", preempt=True)
                if lease is None:
                    return {"ok": False, "action": "turn_around", "reason": "motion_owner_busy", "detail": why}
                try:
                    ok = await core.stunt(lease, "turn_around")
                finally:
                    core.release(lease)
                if not ok:
                    return {"ok": False, "action": "turn_around", "reason": "refused", "detail": core.last_refusal}
            return {"ok": True, "action": "turn_around"}
        if act == "flip":
            self._neutralize("flip")
            direction = str(params.get("direction", "back")).lower()
            from beni_droid.brain import DroidAction, DroidPlan

            plan = DroidPlan(
                transcript=f"[Trackpad] {direction} flip",
                mood="excited",
                beep_style="excited",
                expression="music_pulse",
                subtitle=f"{direction.title()} flip!",
                actions=[DroidAction("flip", {"direction": direction})],
                route="trackpad",
            )
            return await self.runtime.executor.execute_plan(plan)
        if act == "calibrate_yaw":
            self._neutralize("calibrate_yaw")
            return await self.runtime.executor.calibrate_yaw()
        return {"ok": False, "detail": f"Unknown trackpad action: {act}"}

    def snapshot(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "raw": dict(self._last_raw),
            "shaped": self._last_shaped.to_dict(),
            "fingers": list(self._last_fingers),
            "source": self._active_source,
            "hz": self._current_hz,
            "mac_glass": self.mac_glass_connected,
            "clients": len(self._clients),
            "connection": self.runtime.link.status(),
            "telemetry": self.runtime.link.telemetry_summary(),
            "calibration": self.runtime.executor.calibration_status(),
            "visual_clearance": (
                self.runtime._last_clearance.to_dict() if hasattr(self.runtime, "_last_clearance") else {}
            ),
        }

    async def _broadcast_state(self, *, exclude: WebSocket | None = None, force: bool = False) -> None:
        if not self._clients:
            return
        payload = json.dumps(
            {
                "t": "mirror",
                "raw": self._last_raw,
                "shaped": self._last_shaped.to_dict(),
                "fingers": self._last_fingers,
                "source": self._active_source,
                "hz": self._current_hz,
                "mac_glass": self.mac_glass_connected,
                "force": force,
            }
        )
        dead: list[WebSocket] = []
        for client_ws in list(self._clients):
            if client_ws is exclude:
                continue
            try:
                await client_ws.send_text(payload)
            except Exception:
                dead.append(client_ws)
        for client_ws in dead:
            self._clients.pop(client_ws, None)

    async def serve_websocket(self, ws: WebSocket) -> None:
        await ws.accept()
        self._ensure_watchdog()
        role = ws.query_params.get("role", "browser")
        self._clients[ws] = {"role": role, "connected_at": time.monotonic()}
        await ws.send_text(json.dumps({"t": "hello", **self.snapshot()}))
        if role == "mac_glass":
            await self._broadcast_state(exclude=ws, force=True)

        async def _telemetry_pusher() -> None:
            while True:
                await asyncio.sleep(0.12)  # ~8 Hz HUD telemetry (lightweight, separate from 50 Hz drive)
                if role == "mac_glass":
                    continue
                await ws.send_text(
                    json.dumps(
                        {
                            "t": "tel",
                            "connection": self.runtime.link.status(),
                            "telemetry": self.runtime.link.telemetry_summary(),
                            "calibration": self.runtime.executor.calibration_status(),
                            "visual_clearance": (
                                self.runtime._last_clearance.to_dict()
                                if hasattr(self.runtime, "_last_clearance")
                                else {}
                            ),
                            "mac_glass": self.mac_glass_connected,
                            "hz": self._current_hz,
                            "source": self._active_source,
                        }
                    )
                )

        push_task = asyncio.create_task(_telemetry_pusher(), name="beni-trackpad-tel")
        act_tasks: set[asyncio.Task[None]] = set()
        try:
            while True:
                raw_text = await ws.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = str(msg.get("t") or msg.get("type") or "")
                if mtype in ("d", "drive"):
                    ack = await self.handle_drive(ws, msg)
                    await ws.send_text(json.dumps(ack))
                elif mtype in ("s", "stop"):
                    # Synchronously bump stop_gen & cancel any queued/buffered act tasks BEFORE awaiting handle_stop!
                    if hasattr(self.runtime.executor, "bump_stop_gen"):
                        self.runtime.executor.bump_stop_gen()
                    for t_act in list(act_tasks):
                        t_act.cancel()
                    await self.handle_stop(ws, estop=False)
                    await ws.send_text(json.dumps({"t": "stopped", "estop": False}))
                elif mtype == "estop":
                    if hasattr(self.runtime.executor, "bump_stop_gen"):
                        self.runtime.executor.bump_stop_gen()
                    for t_act in list(act_tasks):
                        t_act.cancel()
                    await self.handle_stop(ws, estop=True)
                    await ws.send_text(json.dumps({"t": "stopped", "estop": True}))
                elif mtype == "cfg":
                    cfg_patch = msg.get("config") if isinstance(msg.get("config"), dict) else msg
                    self.config.update_from_dict(cfg_patch)
                    cfg_msg = json.dumps({"t": "cfg", "config": self.config.to_dict()})
                    for cws in list(self._clients):
                        with contextlib.suppress(Exception):
                            await cws.send_text(cfg_msg)
                elif mtype == "act":
                    # Spawn quick actions asynchronously so the WS reader NEVER head-of-line blocks STOP / E-STOP,
                    # and fence against buffered STOP/E-STOP frames via stop_gen!
                    act_name = str(msg.get("action", ""))
                    act_args = msg.get("args")
                    act_stop_gen = int(getattr(self.runtime.executor, "_stop_gen", 0))

                    async def _run_act(a: str = act_name, p: Any = act_args, s_gen: int = act_stop_gen) -> None:
                        if int(getattr(self.runtime.executor, "_stop_gen", 0)) != s_gen:
                            return
                        res = await self.handle_quick_action(a, p)
                        with contextlib.suppress(Exception):
                            await ws.send_text(json.dumps({"t": "act_res", **res}))

                    t_act = asyncio.create_task(_run_act(), name=f"trackpad-act:{act_name}")
                    act_tasks.add(t_act)
                    t_act.add_done_callback(act_tasks.discard)
                elif mtype == "ping":
                    await ws.send_text(json.dumps({"t": "pong", "ts": msg.get("ts")}))
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("/ws/trackpad ended: %r", exc)
        finally:
            for t_act in list(act_tasks):
                t_act.cancel()
            if act_tasks:
                await asyncio.gather(*list(act_tasks), return_exceptions=True)
            push_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await push_task
            was_driver = self._active_driver is ws
            was_mac = self._clients.get(ws, {}).get("role") == "mac_glass"
            self._clients.pop(ws, None)
            if was_driver:
                self._neutralize("ws_disconnect")
            if was_mac:
                self._last_fingers = []
            if was_driver or was_mac:
                with contextlib.suppress(Exception):
                    await self._broadcast_state(exclude=ws, force=True)


def register_trackpad_routes(app: FastAPI, runtime: Any) -> TrackpadDriveHub:
    """Mount `/trackpad`, `/ws/trackpad`, and helper download routes onto the FastAPI app."""
    hub = TrackpadDriveHub(runtime)
    app.state.trackpad_hub = hub
    runtime.trackpad_hub = hub

    @app.get("/trackpad")
    async def trackpad_page(token: str = "") -> FileResponse:
        resp = FileResponse(STATIC_DIR / "trackpad.html")
        expected = getattr(getattr(runtime, "config", None), "api_token", "")
        if expected and token:
            import hmac

            if hmac.compare_digest(token, expected):
                resp.set_cookie("beni_token", expected, httponly=True, samesite="lax", path="/")
        return resp

    @app.get("/api/trackpad/state")
    async def api_trackpad_state() -> dict[str, Any]:
        return hub.snapshot()

    @app.post("/api/trackpad/config")
    async def api_trackpad_config(body: dict[str, Any]) -> dict[str, Any]:
        hub.config.update_from_dict(body)
        return {"ok": True, "config": hub.config.to_dict()}

    @app.get("/api/trackpad/mac-pilot.py")
    async def api_trackpad_mac_helper() -> PlainTextResponse:
        if not MAC_HELPER_PATH.is_file():
            raise HTTPException(status_code=404, detail="mac_trackpad_pilot.py not found")
        return PlainTextResponse(
            MAC_HELPER_PATH.read_text(encoding="utf-8"),
            media_type="text/x-python",
            headers={"Content-Disposition": 'inline; filename="mac_trackpad_pilot.py"'},
        )

    @app.websocket("/ws/trackpad")
    async def ws_trackpad(ws: WebSocket) -> None:
        expected = getattr(getattr(runtime, "config", None), "api_token", "")
        if expected:
            import hmac

            auth_h = ws.headers.get("authorization", "")
            supplied = (
                ws.query_params.get("token", "")
                or ws.cookies.get("beni_token", "")
                or (auth_h[7:].strip() if auth_h.lower().startswith("bearer ") else "")
            )
            if not supplied or not hmac.compare_digest(supplied, expected):
                await ws.close(code=4401)
                return
        await hub.serve_websocket(ws)

    return hub
