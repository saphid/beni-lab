"""Come-here approach policy: how fast to close on the caller, and when to stop.

The owner's rule: approach the caller all the way to ~0.1 m; at most 0.15 m/s inside 1.5 m and 0.08 m/s inside
0.5 m; stop at 0.1 m, on STOP, or when the target is lost. MotionCore exempts the come-here lease from the
people rule only for this one target (anyone else still vetoes), and its situational speed cap still applies.

Range sensing is the weak point: nebi's per-target `distance_m` comes from the box height
(max(0.6, 1.35 / height)), so it never reads below 0.6 m: a reading at that floor means "0.6 m or closer" and counts
as inside the crawl range. The LZ110 ultrasonic reads 0 ("no data"). So the range is the smallest VALID estimate
available; with none, or once the person's box fills most of the frame, the approach assumes it is already close
(crawl speed / stop). The real stop distance needs a bench calibration on the robot.
"""

from __future__ import annotations

import math
from typing import Any

APPROACH_STOP_M = 0.10
SLOW_RANGE_M = 1.5
SLOW_MPS = 0.15
CRAWL_RANGE_M = 0.5
CRAWL_MPS = 0.08
CRUISE_MPS = 0.30
NEBI_DISTANCE_FLOOR_M = 0.6  # nebi's per-target distance_m never reads below this
BOX_CLOSE_HEIGHT = 0.80  # box height (fraction of the frame): treat as inside CRAWL_RANGE_M
BOX_TOUCH_HEIGHT = 0.95  # box height: treat as at APPROACH_STOP_M
MAX_TURN_DPS = 40.0
CENTERED_ERR = 0.28  # translate only while the target is within this much of the image centre (cx - 0.5)


def _f(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def approach_range_m(target: Any, obstacle_cm: Any = None) -> float | None:
    """Best (smallest valid) range estimate to the target in metres, or None if nothing valid is available."""
    ests: list[float] = []
    d = _f(getattr(target, "distance_m", None))
    if d is not None:
        ests.append(min(d, CRAWL_RANGE_M) if d <= NEBI_DISTANCE_FLOOR_M else d)  # at nebi's floor: could be touching
    cm = _f(obstacle_cm)
    cx = _f(getattr(target, "cx", None))
    if cm is not None and (cx is None or abs(cx - 0.5) < 0.15):  # ultrasonic looks straight ahead
        ests.append(cm / 100.0)
    h = _f(getattr(target, "height", None))
    if h is not None and h >= BOX_TOUCH_HEIGHT:
        ests.append(APPROACH_STOP_M)
    elif h is not None and h >= BOX_CLOSE_HEIGHT:
        ests.append(CRAWL_RANGE_M)
    return min(ests) if ests else None


def approach_speed_mps(range_m: float | None) -> float:
    """Forward speed for a range estimate: 0 at/inside the stop distance; unknown range = crawl."""
    if range_m is None:
        return CRAWL_MPS
    if range_m <= APPROACH_STOP_M:
        return 0.0
    if range_m <= CRAWL_RANGE_M:
        return CRAWL_MPS
    if range_m <= SLOW_RANGE_M:
        return SLOW_MPS
    return CRUISE_MPS


def approach_command(target: Any, obstacle_cm: Any = None, *, yaw_sign: float = 1.0) -> tuple[float, float, float | None]:
    """(v_mps, omega_dps (+ = left), range_m) to centre on and close in on `target`."""
    del yaw_sign  # omega is in physical units (+CCW); MotionCore applies the stick sign
    cx = _f(getattr(target, "cx", None))
    err_x = (cx - 0.5) if cx is not None else 0.0  # > 0: person to the right
    omega = max(-MAX_TURN_DPS, min(MAX_TURN_DPS, -err_x * 120.0))
    rng = approach_range_m(target, obstacle_cm)
    v = approach_speed_mps(rng) if abs(err_x) < CENTERED_ERR else 0.0
    return v, omega, rng
