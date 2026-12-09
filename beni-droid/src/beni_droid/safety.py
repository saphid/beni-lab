"""Hardware safety interlock for physical & simulated Beni.

Single source of truth for IMU pickup / carry / shove / tilt detection with
braking-coast grace and sustained calm-setdown hysteresis so Beni NEVER kicks,
spins, or flips while held or shoved, yet never false-aborts during normal braking.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Callable

logger = logging.getLogger(__name__)


class SafetyInterlock:
    """Persistent IMU pickup / carry / shove / tilt safety state machine."""

    def __init__(self, *, is_physical: bool = False) -> None:
        self.is_physical: bool = bool(is_physical)
        self.locked: bool = False
        self.detail: str = ""
        self.flip_grace_until: float = 0.0
        self.posture_grace_until: float = 0.0
        self.picked_up_ts: float = 0.0
        self.calm_grounded_since: float = 0.0
        self.last_cmd_motion_ts: float = -999.0
        self._imu_samples: deque[tuple[float, float, float]] = deque(maxlen=16)
        self._uncommanded_vel_streak: int = 0

    @property
    def in_flip_grace(self) -> bool:
        return time.monotonic() < self.flip_grace_until

    def grant_posture_grace(self, duration_s: float = 3.0, now: float | None = None) -> None:
        """Allow normal chassis pitch (up to ~42°) during intentional stand/sit transitions."""
        t = time.monotonic() if now is None else float(now)
        self.posture_grace_until = max(self.posture_grace_until, t + max(0.5, float(duration_s)))

    def mark_commanded_motion(self, now: float | None = None) -> None:
        self.last_cmd_motion_ts = time.monotonic() if now is None else float(now)

    def clear(self) -> None:
        self.locked = False
        self.detail = ""
        self.calm_grounded_since = 0.0

    def clear_imu_history(self) -> None:
        self._imu_samples.clear()

    def update(
        self,
        pitch_deg: float,
        roll_deg: float,
        *,
        velocity_mps: float = 0.0,
        commanding_motion: bool = False,
        busy: bool = False,
        setdown_calm_s: float | None = None,
        on_engage: Callable[[str], None] | None = None,
        now: float | None = None,
    ) -> bool:
        """Update safety interlock from latest IMU & wheel velocity; returns True while locked."""
        t = time.monotonic() if now is None else float(now)
        if commanding_motion:
            self.last_cmd_motion_ts = t
            self._uncommanded_vel_streak = 0
        in_braking_grace = (not commanding_motion) and ((t - self.last_cmd_motion_ts) <= 1.80)
        if t < self.flip_grace_until:
            return False

        p = float(pitch_deg)
        r = float(roll_deg)
        vel = abs(float(velocity_mps))
        prev = self._imu_samples[-1] if self._imu_samples else None
        self._imu_samples.append((t, p, r))

        delta_deg = 0.0
        tilt_now = max(abs(p), abs(r))
        prev_tilt = 0.0
        if prev is not None and (t - prev[0]) <= 0.5:
            delta_deg = math.hypot(p - prev[1], r - prev[2])
            prev_tilt = max(abs(prev[1]), abs(prev[2]))

        trigger_reason = ""
        in_posture_grace = t < self.posture_grace_until
        tilt_limit = 44.0 if in_posture_grace else 22.0
        # 1. Steep tilt / lift (>= 22° normally, >= 44° during intentional stand/sit pitch transition)
        if tilt_now >= tilt_limit:
            trigger_reason = f"Picked up / tilted (pitch={p:.1f}°, roll={r:.1f}°)"
        elif not commanding_motion and not in_posture_grace:
            # 2. Sudden grab / tip jolt away from level while stationary
            if (not in_braking_grace) and delta_deg >= 11.5 and tilt_now >= 10.0 and tilt_now > prev_tilt:
                trigger_reason = f"Sudden lift/shove jolt (Δ={delta_deg:.1f}°, pitch={p:.1f}°, roll={r:.1f}°)"
            else:
                # 3. Repeated carry sway when truly idle (ignore carpet bounce during active task)
                if not busy and not in_braking_grace:
                    recent = [s for s in self._imu_samples if (t - s[0]) <= 1.6]
                    if len(recent) >= 4:
                        swings = sum(
                            1
                            for i in range(1, len(recent))
                            if (
                                abs(recent[i][2] - recent[i - 1][2]) >= 5.0
                                or math.hypot(recent[i][1] - recent[i - 1][1], recent[i][2] - recent[i - 1][2]) >= 11.0
                            )
                        )
                        if swings >= 3:
                            trigger_reason = f"Carried or jostled ({swings} IMU swings in 1.6s)"
                # 4. Level carry / shove while truly idle & uncommanded (ignore 1.8s braking coast and
                # active rug-navigation maneuvers where busy=True so carpet wheel slip never wipes the EKF!)
                if not trigger_reason and (not busy) and (not in_braking_grace) and vel >= 0.34:
                    trigger_reason = f"Uncommanded motion / pushed or carried (v={vel:.2f} m/s)"

        if trigger_reason:
            was_locked = self.locked
            self.locked = True
            self.detail = trigger_reason
            self.picked_up_ts = t
            self.calm_grounded_since = 0.0
            if not was_locked:
                logger.warning("Safety pickup/tilt interlock ENGAGED: %s", trigger_reason)
                if on_engage is not None:
                    on_engage(trigger_reason)
            return True

        if self.locked:
            req_calm = float(setdown_calm_s) if setdown_calm_s is not None else (2.5 if self.is_physical else 0.0)
            is_calm_level = (
                abs(p) < (17.5 if req_calm > 0 else 18.0)
                and abs(r) < (9.5 if req_calm > 0 else 12.0)
                and (req_calm <= 0.0 or (delta_deg < 5.5 and vel < 0.22))
            )
            if is_calm_level:
                if self.calm_grounded_since <= 0.0:
                    self.calm_grounded_since = t
                if (t - self.calm_grounded_since) >= req_calm:
                    logger.info("Safety pickup/tilt interlock RELEASED (calm & level for %.1fs)", t - self.calm_grounded_since)
                    self.locked = False
                    self.detail = ""
                    self.calm_grounded_since = 0.0
                    return False
            else:
                self.calm_grounded_since = 0.0
            return True

        return False
