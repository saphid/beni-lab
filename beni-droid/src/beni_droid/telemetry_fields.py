"""Plant-relevant telemetry fields read straight off nebi's `RobotTelemetrySnapshot`.

Kept dependency-free so the navigator flight log, `/api/state` and offline sysid tools all
agree on the same field names.

`sport_mode` comes from `/status/robot/status` (`RobotStatusData.sport_mode`). nebi's simulator
reports it as the wire speed gear + 1 (1=soft, 2=standard, 3=sport); whether the physical LZ110
follows the same mapping, and which joystick bits move it, is exactly what `scripts/gear_probe.py`
measures. Until then the label is a best guess and the raw integer is authoritative.
"""

from __future__ import annotations

import math
from typing import Any

SPORT_MODE_LABELS: dict[int, str] = {1: "soft", 2: "standard", 3: "sport"}


def sport_mode_label(value: Any) -> str:
    """Human label for a raw `sport_mode` int (``"unknown_<n>"`` for unmapped values)."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return SPORT_MODE_LABELS.get(v, f"unknown_{v}")


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def motion_telemetry(t: Any) -> dict[str, Any]:
    """Return the live motion sources we trust on hardware plus the firmware gear report.

    On the physical LZ110 `yaw_deg`/`pos_x_m`/`pos_y_m` are always 0, so these are the only
    on-robot motion signals: `velocity_mps` (noisy +-0.4 m/s while balancing) and the odometers.
    """
    if t is None:
        return {"velocity_mps": None, "session_odom_m": None, "trip_odom_m": None, "sport_mode": None, "sport_mode_label": "unknown"}
    raw_mode = getattr(t, "sport_mode", None)
    mode = int(raw_mode) if isinstance(raw_mode, int | float) and math.isfinite(float(raw_mode)) else None
    return {
        "velocity_mps": round(_finite(getattr(t, "velocity_mps", 0.0)), 3),
        "session_odom_m": round(_finite(getattr(t, "session_odom_m", 0.0)), 3),
        "trip_odom_m": round(_finite(getattr(t, "trip_odom_m", 0.0)), 3),
        "sport_mode": mode,
        "sport_mode_label": sport_mode_label(mode) if mode is not None else "unknown",
    }
