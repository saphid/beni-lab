"""Follow-me policy (Stage 2): how fast to trail the followed person, and when to hold. Pure: no I/O, no clock.

Rules (oracle-approved design):
  * stand off at FOLLOW_STANDOFF_M; once holding, resume only beyond FOLLOW_RESUME_M (hysteresis, no stop-go chatter);
  * v = clamp(FOLLOW_GAIN * (range - standoff), 0, FOLLOW_MAX_MPS) while advancing; never reverse;
  * UNKNOWN RANGE HOLDS (the opposite of come-here, which crawls): no valid estimate, no translation;
  * translate only while the person is centred (|cx - 0.5| < CENTERED_ERR); turn toward them at <= MAX_TURN_DPS;
  * unknown bearing (no cx, or exactly 0.0 = nebi's decode of an omitted field): hold and do not turn;
  * invalid box geometry (`motion_core.box_height_ok`: a zero/tiny/garbage source box height, from which nebi fabricates
    a far range) is an unknown range: hold.

The range is `approach.approach_range_m` (the smallest valid estimate: nebi's box-height distance, the ultrasonic when it
looks straight ahead, a box that fills the frame), so anything that says "closer" wins. nebi's `distance_m` is
max(0.6, 1.35 / box height): a short person reads FARTHER than they are, which is why only identified adults may be
followed (`follow_runner.follow_refusal`). MotionCore still applies the people rule's 1.4 m all-round hold to the
followed person and the travel cone to everyone else; this policy is not the safety layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from beni_droid.approach import approach_range_m
from beni_droid.motion_core import box_height_ok, person_bearing_deg

FOLLOW_STANDOFF_M = 2.0
FOLLOW_RESUME_M = 2.3
FOLLOW_MAX_STANDOFF_M = 3.0  # the LLM may ask for 1.2..3.0 m; the standoff is clamped to [2.0, 3.0]
FOLLOW_HYSTERESIS_M = FOLLOW_RESUME_M - FOLLOW_STANDOFF_M
FOLLOW_GAIN = 0.5  # m/s per metre beyond the standoff
FOLLOW_MAX_MPS = 0.30  # MotionCore also caps follow commands at FOLLOW_SPEED_CAP_MPS (and the live cap still wins)
MAX_TURN_DPS = 40.0
TURN_GAIN_DPS = 120.0  # deg/s per unit of (cx - 0.5), as come-here
CENTERED_ERR = 0.28


def clamp_standoff(distance_m: Any) -> float:
    """The requested follow distance clamped to [FOLLOW_STANDOFF_M, FOLLOW_MAX_STANDOFF_M] (invalid -> the default)."""
    try:
        d = float(distance_m)
    except (TypeError, ValueError):
        return FOLLOW_STANDOFF_M
    if not math.isfinite(d):
        return FOLLOW_STANDOFF_M
    return max(FOLLOW_STANDOFF_M, min(FOLLOW_MAX_STANDOFF_M, d))


def _cx(target: Any) -> float | None:
    """The target's horizontal centre, None when its bearing is unknown (`motion_core.person_bearing_deg`: missing,
    non-finite, out of range, or exactly 0.0, which is how nebi decodes an omitted `center_pos_x`)."""
    if person_bearing_deg(target) is None:
        return None
    raw = target.get("cx") if isinstance(target, dict) else getattr(target, "cx", None)
    return float(raw)


@dataclass(frozen=True)
class FollowCommand:
    v_mps: float
    omega_dps: float
    range_m: float | None
    hold: str = ""  # why there is no translation ("" while advancing)


class FollowPolicy:
    """Trail one person at a standoff, with hysteresis. Keeps only the advancing/holding latch between calls."""

    def __init__(self, standoff_m: float = FOLLOW_STANDOFF_M) -> None:
        self.standoff_m = clamp_standoff(standoff_m)
        self.resume_m = self.standoff_m + FOLLOW_HYSTERESIS_M
        self.advancing = False  # start holding: the first move needs range >= resume_m

    def command(self, target: Any, obstacle_cm: Any = None) -> FollowCommand:
        cx = _cx(target)
        if cx is None:
            return FollowCommand(0.0, 0.0, None, "bearing unknown")
        err_x = cx - 0.5  # > 0: person to the right
        omega = max(-MAX_TURN_DPS, min(MAX_TURN_DPS, -err_x * TURN_GAIN_DPS))
        rng = approach_range_m(target, obstacle_cm) if box_height_ok(target) else None
        if rng is None:
            self.advancing = False
            return FollowCommand(0.0, omega, None, "range unknown")
        if self.advancing and rng <= self.standoff_m:
            self.advancing = False
        elif not self.advancing and rng >= self.resume_m:
            self.advancing = True
        if not self.advancing:
            return FollowCommand(0.0, omega, rng, "standoff")
        if abs(err_x) >= CENTERED_ERR:
            return FollowCommand(0.0, omega, rng, "centring")
        v = max(0.0, min(FOLLOW_MAX_MPS, FOLLOW_GAIN * (rng - self.standoff_m)))
        return FollowCommand(v, omega, rng, "")
