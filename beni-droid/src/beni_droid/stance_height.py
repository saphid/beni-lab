"""The body (stance) height the depth camera sits at, read from MotionCore.

MotionCore is the only writer of body height, and every frame it sends carries that height on whatever connection is
current. The navigator derives the depth camera's lens height from the stance, so it reads MotionCore here rather than
`DroidExecutor.active_cmd[2]`: that tuple is a per-tick mirror which many stop paths still overwrite with 16/31
between ticks, whatever height the robot holds.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from beni_droid.motion_core import DEFAULT_BODY_HEIGHT

logger = logging.getLogger(__name__)

LOG_INTERVAL_S = 60.0
# Heights closer than this count as equal (the 5-bit wire field steps by 1/31 ~ 0.032).
HEIGHT_MATCH_TOL = 0.01


def depth_camera_height_m(stance_h: float) -> float:
    """LZ110 camera height from the stance: ~0.18 m (height 0.0) .. 0.24 m (0.52) .. 0.30 m (0.95)."""
    return max(0.18, min(0.32, 0.18 + float(stance_h) * 0.12))


def stance_height(core: Any) -> tuple[float, str]:
    """`(height, source)`: the height on the last frame MotionCore delivered on the current connection ("delivered"),
    else the height it is commanding but has not delivered yet, e.g. right after a reconnect ("commanded"), else the
    default stance ("default")."""
    commanded, delivered = core.stance_heights()
    if delivered is not None:
        return float(delivered), "delivered"
    if commanded is not None:
        return float(commanded), "commanded"
    return DEFAULT_BODY_HEIGHT, "default"


def executor_stance_height(ex: Any) -> tuple[float, str]:
    """`stance_height` of the executor's MotionCore; `active_cmd[2]` only for an executor without one (test doubles)."""
    core = getattr(ex, "motion_core", None)
    if core is not None and callable(getattr(core, "stance_heights", None)):
        return stance_height(core)
    cmd = tuple(getattr(ex, "active_cmd", ()) or ())
    return (float(cmd[2]), "active_cmd") if len(cmd) >= 3 else (DEFAULT_BODY_HEIGHT, "default")


class StanceHeightLog:
    """Logs, at most once per `log_interval_s`, the stance the depth camera height came from and MotionCore's
    commanded and delivered heights; a WARNING while they differ (a height MotionCore has not delivered yet).
    Read-only: it never changes what the navigator sends."""

    def __init__(
        self,
        *,
        log_interval_s: float = LOG_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        log: logging.Logger | None = None,
    ) -> None:
        self.log_interval_s = float(log_interval_s)
        self._clock = clock
        self._log = log or logger
        self._last_log_ts: float | None = None

    def maybe_log(self, *, core: Any, used: float, source: str, cam_height_m: float) -> bool:
        now = float(self._clock())
        if self._last_log_ts is not None and (now - self._last_log_ts) < self.log_interval_s:
            return False
        self._last_log_ts = now
        commanded, delivered = core.stance_heights() if callable(getattr(core, "stance_heights", None)) else (None, None)
        pending = commanded is not None and (delivered is None or abs(float(commanded) - float(delivered)) > HEIGHT_MATCH_TOL)
        self._log.log(
            logging.WARNING if pending else logging.INFO,
            "Depth stance height %.3f from %s (cam_height_m=%.3f); MotionCore commanded=%s delivered=%s%s",
            float(used),
            source,
            float(cam_height_m),
            "none" if commanded is None else f"{float(commanded):.3f}",
            "none" if delivered is None else f"{float(delivered):.3f}",
            " NOT YET DELIVERED" if pending else "",
        )
        return True


# One per process: the navigator's depth stream logs through this.
NAV_STANCE_HEIGHT_LOG = StanceHeightLog()
