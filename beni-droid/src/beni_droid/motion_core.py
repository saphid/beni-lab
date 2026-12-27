"""MotionCore: the ONE writer of Beni's motion axes, on a dedicated 50 Hz thread.

Every motion producer (navigation, drive moves/turns, patrol recovery, manual drive, tracking, stunts,
plant measurement) holds a `Lease` and sends commands here; nothing else touches the joystick axes
(ly, lx, rx, ry, roll), body height or the gear/nav bits. `scripts/check_axes_writers.py` enforces that.

Commands
  * `set_target(v_mps, omega_dps, ...)`: physical units (m/s, deg/s, +omega = CCW/left). Slew-limited, then
    mapped onto sticks by the per-surface plant inverse (`PlantTable`), with dead-zone and latency
    compensation. Pivots (v ~ 0) and rolling turns use separate tables.
  * `set_sticks(...)`: raw stick passthrough ("unshaped"; plant/sysid and not-yet-migrated legacy moves).
  * A command older than DEADMAN_S is treated as zero: targets ramp to neutral, raw sticks drop to neutral.

Hard clamps, applied on the thread to EVERY outgoing frame whatever its producer:
  tilt/pickup interlock -> neutral and every lease revoked; STOP (stop generation change), a revoked or
  expired lease, or a replaced connection -> neutral (fenced again at dispatch); a situational speed cap
  (0.6 m/s on a clear path, 0.3 m/s with anyone detected within 2 m or at an unknown distance; raw sticks are
  capped through the plant's forward model); the people rule (`people_translation_veto`) and the geofence
  projection on every nonzero OUTGOING translation (after slew and plant inversion). Manual drive is exempt
  from the people rule only; a come-here lease is exempt only for the person it approaches; a follow lease only from
  the travel cone, only for the person it follows (the 1.4 m all-round hold still counts that person).
  Body height: every frame carries `MotionCore.stance_height(delivered)`, a pure function of the state (see
  `_stance`, tilt sampled once, last): tilted, the height last delivered on this endpoint generation (tick or echo;
  DEFAULT_BODY_HEIGHT when none); else a
  TEMPORARY height while the lease that set it is the valid holder; else the OPERATOR height while its connection is
  current; else DEFAULT_BODY_HEIGHT.
  Gear bits: `set_gear` holds SPORT at STANDARD on the physical robot and bits 54-55 never carry FOLD there. On the
  physical robot every frame under the plant lease carries exactly MotionCore's own safe bits 54-57 (`_plant_pin`;
  no plant lease without them, none while the stand/fold latch holds 54-55 at HOLD against them, and none until the
  word nebi echoes between ticks is already that neutral pinned word: `plant_echo_problem`) and the gear probe is
  disabled. In the simulator the plant gear probe
  (`gear_probe_refusal`) may put a field on single frames: current exclusive plant lease, neutral sticks, robot
  BALANCING on fresh telemetry, dropped on the deadman. `plant_audit` counts every plant dispatch that differs
  from its command.

Transport: ONE thread owns the wire. MotionCore's thread runs an asyncio "motor loop"; nebi's `UcpClient`, its
`UcpEndpointSession` and the UDP socket live on that loop (`motor_link.ThreadedUcpClient`, installed into nebi's
client by `motor_link.motor_client_class`), and the 50 Hz tick is a callback on the same loop. The tick fences,
composes and sends the joystick word synchronously, so nebi's heartbeat, its ACK-after-every-reliable-segment and
reconnects can never interleave with it: the session's `joystick_word` is always the last word the tick sent. nebi's
own joystick writes reach MotionCore only as level bits (estop, posture, gear); sticks, triggers, body height and
the stand/fold latch (bit 59, `stand`/`sit`) come only from here. "Delivered" means the datagram left this thread on the
current connection with an empty write buffer; STOP and disconnect report success only after a delivered neutral
word. More than STALL_REVOKE_S without a delivered send revokes every lease. Controllers without nebi's `MotionController` (unit-test doubles) get their
`set_axes`/`neutral` called from the motor thread instead.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import itertools
import json
import logging
import math
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TICK_HZ = 50.0
DEADMAN_S = 0.30
CLEAR_SPEED_CAP_MPS = 0.60  # nobody detected within PEOPLE_NEAR_M
PEOPLE_SPEED_CAP_MPS = 0.30  # anyone within PEOPLE_NEAR_M, or at an unknown distance
PEOPLE_NEAR_M = 2.0
DEFAULT_SPEED_CAP_MPS = CLEAR_SPEED_CAP_MPS
DEFAULT_OMEGA_CAP_DPS = 120.0
HARD_MAX_SPEED_MPS = 1.0  # no lease may raise its cap above this
ACCEL_MPS2 = 0.8
DECEL_MPS2 = 1.6
ALPHA_DPS2 = 300.0
TRANSLATION_EPS_MPS = 0.01
TRANSLATION_EPS_STICK = 0.05
DEFAULT_BODY_HEIGHT = 16.0 / 31.0

# Planner units -> physical units (local_planner.MPPIGridPlanner's kinematic model).
PLANNER_MPS_PER_LY = 0.62
PLANNER_DPS_PER_TURN = 105.0

# ---------------------------------------------------------------------------
# People rule (one strict rule for every producer's translation)
# ---------------------------------------------------------------------------

PERSON_HOLD_DISTANCE_M = 1.40
APPROACH_SOURCE = "come_here"  # the only command source a come-here lease's people exemption applies to
APPROACH_MAX_AGE_S = 0.5  # the approached person's observation must be at most this old, every tick
FOLLOW_SOURCE = "follow"  # the only command source a follow lease's travel-cone exemption applies to
FOLLOW_MAX_AGE_S = 0.5  # the followed person's observation must be at most this old, every tick
FOLLOW_SPEED_CAP_MPS = 0.30  # follow commands never exceed this (the situational and configured caps still win)
# nebi's range is max(0.6, 1.35 / max(0.08, box height)): a zero/tiny/garbage box height fabricates a far range
# (16.88 m for 0). The follow gate counts a person whose SOURCE box height is not finite, at most this fraction of the
# frame (~11 m) or above 1 as of unknown distance (= close).
FOLLOW_MIN_BOX_HEIGHT = 0.12
TRAVEL_CONE_HALF_DEG = 35.0
TRAVEL_CONE_RANGE_M = 3.0
CAMERA_HALF_HFOV_DEG = 45.0  # calibrated 90.2 deg FPV HFOV (local_planner.py)
GEOFENCE_LOOKAHEAD_M = 0.35
UNKNOWN_ROOMS = frozenset({"", "unknown", "none", "null", "?", "n/a"})


def _tget(target: Any, key: str) -> Any:
    return target.get(key) if isinstance(target, dict) else getattr(target, key, None)


def person_distance_m(target: Any) -> float:
    """The detection's distance estimate, or 0.0 when UNKNOWN: missing, non-finite or <= 0, or derived from a source box
    height that is reported but not finite or <= 0. nebi ranges from the box (`max(0.6, 1.35 / max(0.08, height))`) and
    decodes an OMITTED proto3 `height` as 0.0, which it turns into a fabricated 16.88 m."""
    h = _tget(target, "height")
    if h is not None and not isinstance(h, bool):
        try:
            hf = float(h)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(hf) or hf <= 0.0:
            return 0.0
    raw = _tget(target, "distance_m")
    try:
        d = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
    return d if math.isfinite(d) and d > 0.0 else 0.0


def close_person_distances(targets: Any, *, hold_m: float = PERSON_HOLD_DISTANCE_M, unknown_is_close: bool = False) -> list[float]:
    """Distances of detected persons at or nearer than `hold_m` (dicts or DetectedTarget-like objects).

    `unknown_is_close=True` (the motion rule) counts a person with no distance estimate (`person_distance_m`) as close
    (reported as 0.0).
    """
    out: list[float] = []
    for t in targets or []:
        if _tget(t, "label") != "person":
            continue
        d = person_distance_m(t)
        if d <= 0.0:
            if unknown_is_close:
                out.append(0.0)
            continue
        if d <= hold_m:  # inclusive: exactly at the hold distance still holds
            out.append(d)
    return out


def person_bearing_deg(target: Any) -> float | None:
    """Bearing of a detected target from the forward FPV camera (+ = right), None if unknown.

    Exactly 0.0 is UNKNOWN, not the far-left edge: nebi's decoder (`float(item.center_pos_x)`, pinned, not ours) turns
    an OMITTED proto3 `center_pos_x` into 0.0, so field absence and a real 0.0 look the same. Unknown bearing puts a
    bystander IN the travel cone and makes a followed target's frame neutral."""
    raw = _tget(target, "cx")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        cxf = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cxf) or not 0.0 < cxf <= 1.0:
        return None
    return (cxf - 0.5) * 2.0 * CAMERA_HALF_HFOV_DEG


def people_in_travel_cone(targets: Any, ly: float) -> str:
    """Why a translation in direction `ly` would head toward a detected person ("" if not).

    Forward: any person within +-TRAVEL_CONE_HALF_DEG of straight ahead (or of unknown bearing) and within
    TRAVEL_CONE_RANGE_M (or of unknown distance). Backward: the camera only sees the front, so there is no
    rear data; refuse whenever a person of unknown bearing is present (known-bearing people are in front).
    """
    for t in targets or []:
        if _tget(t, "label") != "person":
            continue
        bearing = person_bearing_deg(t)
        d = person_distance_m(t)
        d_known = d > 0.0
        if ly > 0:
            if (bearing is None or abs(bearing) <= TRAVEL_CONE_HALF_DEG) and (not d_known or d <= TRAVEL_CONE_RANGE_M):
                where = "unknown bearing" if bearing is None else f"{bearing:+.0f} deg"
                return f"person ahead ({where}, {d:.2f} m) in the forward travel cone"
        elif ly < 0 and bearing is None:
            return "person at unknown bearing and no rear sensing: refusing backward jog"
    return ""


def target_id_of(target: Any) -> Any:
    tid = _tget(target, "target_id")
    return tid if tid is not None else _tget(target, "id")


def box_height_ok(target: Any) -> bool:
    """The detection's source box height is usable for ranging: finite, > FOLLOW_MIN_BOX_HEIGHT and <= 1."""
    raw = _tget(target, "height")
    if raw is None or isinstance(raw, bool):
        return False
    try:
        h = float(raw)
    except (TypeError, ValueError):
        return False
    return math.isfinite(h) and FOLLOW_MIN_BOX_HEIGHT < h <= 1.0


def follow_gate_targets(targets: Any) -> list[dict[str, Any]]:
    """The people the follow gate reasons about: every detection, with its distance UNKNOWN (None) whenever its source
    box geometry is invalid (`box_height_ok`), so the 1.4 m hold counts it as close and the cone as possibly near."""
    out: list[dict[str, Any]] = []
    for t in targets or []:
        out.append({"label": _tget(t, "label"), "target_id": target_id_of(t), "cx": _tget(t, "cx"),
                    "distance_m": _tget(t, "distance_m") if box_height_ok(t) else None})
    return out


def people_translation_veto(targets: Any, direction: float, *, hold_m: float = PERSON_HOLD_DISTANCE_M) -> str:
    """THE people rule: why translating in `direction` (+ forward, - backward) is vetoed ("" if allowed).

    Strict for every producer: a person within `hold_m` or with an unknown distance blocks translation in
    either direction; forward also stops for anyone in the +-35 deg / 3 m travel cone (or of unknown bearing);
    backward stops for anyone of unknown bearing. Turning in place is never vetoed (turning away is the safe
    response).
    """
    if not direction:
        return ""
    close = close_person_distances(targets, hold_m=hold_m, unknown_is_close=True)
    if close:
        return f"person within {hold_m:.2f} m ({min(close):.2f} m; 0 = distance unknown)"
    return people_in_travel_cone(targets, direction)


# ---------------------------------------------------------------------------
# Plant inverse
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Curve:
    """Monotone piecewise-linear map |stick| -> |response|; zero at and below the first point's stick."""

    points: tuple[tuple[float, float], ...]

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[float, float]], *, responsive: float = 0.0) -> Curve:
        by_stick: dict[float, list[float]] = {}
        for s_raw, r_raw in pairs:
            s, r = abs(float(s_raw)), abs(float(r_raw))
            if math.isfinite(s) and math.isfinite(r) and 0.0 <= s <= 1.0:
                by_stick.setdefault(round(s, 4), []).append(r)
        pts: list[tuple[float, float]] = []
        best = 0.0
        for s in sorted(by_stick):
            vals = sorted(by_stick[s])
            r = vals[len(vals) // 2]
            if r < responsive:
                r = 0.0
            best = max(best, r)  # enforce monotone response
            pts.append((s, best))
        # Collapse the dead zone to its last (largest) zero-response stick.
        zeros = [p for p in pts if p[1] <= 0.0]
        live = [p for p in pts if p[1] > 0.0]
        if not live:
            return cls(points=((1.0, 0.0),))
        edge = zeros[-1][0] if zeros else 0.0
        if edge >= live[0][0]:
            edge = 0.0
        return cls(points=((edge, 0.0), *live))

    @property
    def deadband(self) -> float:
        return self.points[0][0]

    @property
    def max_response(self) -> float:
        return self.points[-1][1]

    @property
    def min_response(self) -> float:
        """Smallest response the plant can actually hold: the first live point past a real dead zone, else 0
        (a curve that starts at the origin is linear down to zero)."""
        return self.points[1][1] if len(self.points) > 1 and self.points[0][0] > 0.0 else 0.0

    def forward(self, stick: float) -> float:
        s = min(1.0, abs(float(stick)))
        pts = self.points
        if s <= pts[0][0]:
            return 0.0
        for (s0, r0), (s1, r1) in itertools.pairwise(pts):
            if s <= s1:
                return r0 + (r1 - r0) * (s - s0) / max(1e-9, s1 - s0)
        # Past the last measurement: extrapolate the last segment's slope, flat if it has none.
        if len(pts) >= 2:
            (s0, r0), (s1, r1) = pts[-2], pts[-1]
            return r1 + (r1 - r0) / max(1e-9, s1 - s0) * (s - s1)
        return pts[-1][1]

    def inverse(self, response: float) -> tuple[float, bool]:
        """(|stick|, saturated) for a wanted |response|.

        Dead-zone compensation (only when there is a dead zone): a wanted response between half and all of the
        smallest measured response maps to that measurement's stick (the plant cannot creep slower); below half
        of it the answer is 0.
        """
        r = abs(float(response))
        pts = self.points
        if r <= 0.0 or len(pts) < 2:
            return 0.0, False
        if r < self.min_response:
            return (pts[1][0], False) if r >= 0.5 * self.min_response else (0.0, False)
        for (s0, r0), (s1, r1) in itertools.pairwise(pts):
            if r <= r1:
                if r1 <= r0:
                    return s1, False
                return s0 + (s1 - s0) * (r - r0) / (r1 - r0), False
        last_s = pts[-1][0]
        if last_s < 1.0 and len(pts) >= 2:
            (s0, r0), (s1, r1) = pts[-2], pts[-1]
            slope = (r1 - r0) / max(1e-9, s1 - s0)
            if slope > 0:
                s = s1 + (r - r1) / slope
                return (min(1.0, s), s >= 1.0)
        return 1.0, True


@dataclass(frozen=True)
class SurfacePlant:
    """Stick <-> physical-unit model for one floor surface."""

    name: str
    forward: Curve  # |ly| -> m/s
    pivot: Curve  # |turn| -> deg/s while standing still
    rolling_gain_dps: float  # deg/s per unit turn stick while rolling
    latency_ly_s: float = 0.0
    latency_turn_s: float = 0.0
    provisional: bool = True
    turn_channel: str = "lx"

    @property
    def rolling_v_min(self) -> float:
        return max(TRANSLATION_EPS_MPS, 0.5 * self.forward.min_response)

    def ly_for(self, v_mps: float) -> tuple[float, bool]:
        mag, sat = self.forward.inverse(abs(v_mps))
        return math.copysign(mag, v_mps) if mag else 0.0, sat

    def turn_mag_for(self, omega_dps: float, *, rolling: bool) -> tuple[float, bool]:
        w = abs(float(omega_dps))
        if w <= 0.0:
            return 0.0, False
        if rolling and self.rolling_gain_dps > 0.0:
            mag = w / self.rolling_gain_dps
            return min(1.0, mag), mag > 1.0
        return self.pivot.inverse(w)

    def predict_v(self, ly: float) -> float:
        return math.copysign(self.forward.forward(abs(ly)), ly) if ly else 0.0

    def predict_omega_mag(self, turn: float, *, rolling: bool) -> float:
        if rolling and self.rolling_gain_dps > 0.0:
            return abs(turn) * self.rolling_gain_dps
        return self.pivot.forward(abs(turn))

    @classmethod
    def from_table(cls, name: str, table: dict[str, Any], *, provisional: bool = True) -> SurfacePlant:
        """Build from one `plant_id.analyze_run` table (the measured format) or the provisional default."""
        resp_ly = 0.03  # plant_id.RESPONSIVE_SPEED_MPS
        resp_turn = 5.0  # plant_id.RESPONSIVE_TURN_DPS
        fwd_pairs = [(r.get("ly"), r.get("speed_mps")) for r in table.get("stick_to_speed") or [] if r.get("speed_mps") is not None]
        db = (table.get("deadband") or {}).get("ly") or {}
        if db.get("lo") is not None:
            fwd_pairs.append((db["lo"], 0.0))
        fit = (table.get("fit") or {}).get("ly") or None
        if len({abs(float(s)) for s, _ in fwd_pairs}) < 2 and fit and fit.get("gain_per_stick"):
            zc = max(0.0, float(fit.get("zero_crossing_stick") or 0.0))
            fwd_pairs = [(zc, 0.0), (1.0, float(fit["gain_per_stick"]) * (1.0 - zc))]
        turn_tables = table.get("stick_to_turn") or {}
        chan = str(table.get("turn_channel") or "")
        if chan not in ("lx", "rx"):
            chan = max(("lx", "rx"), key=lambda c: len(turn_tables.get(c) or []))
        piv_pairs = [(r.get(chan), r.get("turn_dps")) for r in turn_tables.get(chan) or [] if r.get("turn_dps") is not None]
        pdb = (table.get("deadband") or {}).get(f"pivot_{chan}") or {}
        if pdb.get("lo") is not None:
            piv_pairs.append((pdb["lo"], 0.0))
        gains = []
        for r in table.get("rolling") or []:
            if r.get("channel", chan) != chan or r.get("turn_dps") is None:
                continue
            stick = abs(float(r.get(chan) or 0.0))
            if stick > 0.05:
                gains.append(abs(float(r["turn_dps"])) / stick)
        rolling_gain = sorted(gains)[len(gains) // 2] if gains else 0.0
        lat = table.get("latency_s") or {}

        def _lat(kind: str) -> float:
            v = (lat.get(kind) or {}).get("median")
            try:
                f = float(v)
            except (TypeError, ValueError):
                return 0.0
            return max(0.0, min(1.0, f)) if math.isfinite(f) else 0.0

        return cls(
            name=name,
            forward=Curve.from_pairs(fwd_pairs, responsive=resp_ly),
            pivot=Curve.from_pairs(piv_pairs, responsive=resp_turn),
            rolling_gain_dps=float(rolling_gain),
            latency_ly_s=_lat("ly_step"),
            latency_turn_s=_lat(f"pivot_{chan}") or _lat(f"rolling_{chan}"),
            provisional=bool(table.get("provisional", provisional)),
            turn_channel=chan,
        )


SOFT_FLOOR_WORDS = ("rug", "carpet", "mat")
DEFAULT_TABLE_PATH = Path(__file__).with_name("plant_table_default.json")


def is_soft_floor(floor_surface: str, gait_tier: int = 0) -> bool:
    """True on rug/carpet: by the slip-based gait tier, or the camera's floor label."""
    return gait_tier >= 1 or any(w in str(floor_surface or "").lower() for w in SOFT_FLOOR_WORDS)


class PlantTable:
    """Per-surface plant inverse loaded from JSON (multi-surface file, or one analyzer table)."""

    def __init__(self, surfaces: dict[str, SurfacePlant], *, default_surface: str = "hard", aliases: dict[str, str] | None = None,
                 source: str = "", provisional: bool = True) -> None:
        if not surfaces:
            raise ValueError("plant table has no surfaces")
        self.surfaces = dict(surfaces)
        self.default_surface = default_surface if default_surface in surfaces else next(iter(surfaces))
        self.aliases = {str(k).lower(): str(v) for k, v in (aliases or {}).items()}
        self.source = source
        self.provisional = bool(provisional)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> PlantTable:
        if "surfaces" in data:
            prov = bool(data.get("provisional", False))
            surfaces = {str(k): SurfacePlant.from_table(str(k), v, provisional=prov) for k, v in (data.get("surfaces") or {}).items()}
            return cls(surfaces, default_surface=str(data.get("default_surface") or "hard"), aliases=data.get("aliases"), source=source,
                       provisional=prov or any(s.provisional for s in surfaces.values()))
        name = str(data.get("surface") or "measured")
        plant = SurfacePlant.from_table(name, data, provisional=bool(data.get("provisional", False)))
        return cls({name: plant}, default_surface=name, source=source, provisional=plant.provisional)

    @classmethod
    def load(cls, data_dir: Path | str | None = None) -> PlantTable:
        """`<data_dir>/plant_table.json` when present, merged over the shipped provisional default."""
        base = cls.from_dict(json.loads(DEFAULT_TABLE_PATH.read_text(encoding="utf-8")), source=str(DEFAULT_TABLE_PATH))
        if data_dir is None:
            return base
        path = Path(data_dir) / "plant_table.json"
        try:
            if not path.is_file():
                return base
            measured = cls.from_dict(json.loads(path.read_text(encoding="utf-8")), source=str(path))
        except Exception as exc:  # a broken measured table must not take motion down: keep the defaults
            logger.warning("plant table %s unreadable, using provisional defaults: %r", path, exc)
            return base
        merged = {**base.surfaces, **measured.surfaces}
        return cls(merged, default_surface=base.default_surface, aliases={**base.aliases, **measured.aliases},
                   source=f"{path} (+ defaults)", provisional=any(s.provisional for s in merged.values()))

    def select(self, floor_surface: str = "", *, gait_tier: int = 0, simulator: bool = False) -> SurfacePlant:
        if simulator and "sim" in self.surfaces:
            return self.surfaces["sim"]
        label = str(floor_surface or "").strip().lower()
        if label in self.surfaces:
            return self.surfaces[label]
        if label in self.aliases and self.aliases[label] in self.surfaces:
            return self.surfaces[self.aliases[label]]
        if is_soft_floor(label, gait_tier) and "rug" in self.surfaces:
            return self.surfaces["rug"]
        for word, target in self.aliases.items():
            if word and word in label and target in self.surfaces:
                return self.surfaces[target]
        return self.surfaces[self.default_surface]


# ---------------------------------------------------------------------------
# Leases
# ---------------------------------------------------------------------------

MANUAL = "manual"
PLANT = "plant"
PRIORITY: dict[str, int] = {MANUAL: 3, PLANT: 2}
EXCLUSIVE = frozenset({PLANT})
# A physical plant-lease frame whose bits 54-55 the stand/fold latch held at HOLD instead of MotionCore's own bits:
# a bad dispatch (`MotionCore.plant_audit`) that also ends the plant lease.
PIN_LATCH_HOLD = "plant pin: bits 54-55 held at HOLD by the stand/fold latch"
# Physical plant-lease admission refused because the word nebi echoes between ticks is not yet MotionCore's own
# neutral pinned word (`MotionCore.plant_echo_problem`); `acquire_plant` waits a few ticks for one.
PLANT_ECHO_PENDING = "the word the endpoint echoes between ticks is not yet MotionCore's own neutral plant word"
PLANT_ECHO_SETTLE_S = 0.25  # how long `acquire_plant` waits for one tick to put that word on the endpoint


def _neutral_word() -> int:
    """nebi's all-neutral joystick word (centred sticks and roll, no trigger)."""
    from nebi.types import JoystickState

    return int(JoystickState().pack_wire())


class LeaseDenied(RuntimeError):
    """Raised when a motion lease cannot be acquired (reason in the message)."""


_ids = itertools.count(1)
_AMBIENT: contextvars.ContextVar[Lease | None] = contextvars.ContextVar("beni_motion_lease", default=None)


@dataclass(eq=False)
class Lease:
    owner: str
    priority: int
    exclusive: bool
    stop_gen: int
    conn_gen: int
    task: asyncio.Task[Any] | None
    label: str = ""
    linger_s: float = 0.0
    speed_cap_mps: float | None = None
    approach_target: Any = None  # come-here: the one person (target id) this lease may approach
    approach_identity: str | None = None  # ... and who that person is (re-checked every tick when the target reports it)
    follow_target: Any = None  # follow: the one person (target id) exempt from the travel cone (never from the 1.4 m hold)
    follow_identity: str | None = None  # ... and who that person is (re-checked every tick when the target reports it)
    # A LATCHED loss of the followed person, set by every tick that finds it missing, stale, changed or of unknown
    # bearing: while set, every follow frame is neutral, even once the same id is back. Only `MotionCore.rearm_follow`
    # clears it, given visual identity evidence observed after `follow_lost_at`.
    follow_lost: str = ""
    follow_lost_at: float = -math.inf  # time.monotonic() of the latest tick that (re)latched the loss
    needs_fresh_telemetry: bool = False  # distance moves: invalid whenever odometry telemetry is stale
    endpoint: tuple[int, int] | None = None  # (identity, generation) of the UCP endpoint this lease was granted on
    gear_epoch: int = -1  # MotionCore gear epoch after this lease's own last gear/nav change
    id: int = field(default_factory=lambda: next(_ids))
    acquired_at: float = field(default_factory=time.monotonic)
    revoked: str = ""
    core: Any = field(default=None, repr=False)

    @property
    def valid(self) -> bool:
        return self.core is not None and self.core.lease_valid(self)

    @property
    def why_invalid(self) -> str:
        return self.core.lease_problem(self) if self.core is not None else "no core"

    def describe(self) -> str:
        return f"{self.owner}" + (f" ({self.label})" if self.label and self.label != self.owner else "")


_UNSET: Any = object()  # "this gear/nav field was not set" in a GearToken's previous bits


class GearToken(int):
    """What `set_gear`/`set_nav_flag` granted: compares equal to the wire value, and carries what `restore_bits`
    needs for a compare-and-swap undo (owner, lease, connection generation, gear epoch after the change, and the
    bits it replaced)."""

    owner: str
    lease: Lease | None
    conn_gen: int
    epoch: int
    previous: dict[str, Any]

    def __new__(cls, value: int, *, owner: str, lease: Lease | None, conn_gen: int, epoch: int, previous: dict[str, Any]) -> GearToken:
        tok = super().__new__(cls, int(value))
        tok.owner, tok.lease, tok.conn_gen, tok.epoch, tok.previous = owner, lease, int(conn_gen), int(epoch), dict(previous)
        return tok


def ambient_lease() -> Lease | None:
    """The lease bound to the current task context (set by `MotionCore.scope` / `set_ambient_lease`)."""
    return _AMBIENT.get()


def set_ambient_lease(lease: Lease | None) -> None:
    """Bind `lease` to the current task context (nested moves in this task reuse it)."""
    _AMBIENT.set(lease)


# ---------------------------------------------------------------------------
# Commands and frames
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Command:
    mode: str  # "target" | "sticks"
    lease: Lease
    ts: float
    source: str = ""
    v: float = 0.0
    omega: float = 0.0
    ly: float = 0.0
    lx: float = 0.0
    rx: float = 0.0
    turn: float | None = None
    ry: float = 0.0
    roll: float = 0.0
    gear_field: tuple[str, int] | None = None
    restore_gear: tuple[Any, Any] | None = None
    allow_posture_transition: bool = False
    seq: int = 0


@dataclass(frozen=True)
class Frame:
    t: float
    ly: float = 0.0
    lx: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    roll: float = 0.0
    height: float | None = None
    mode: str = "idle"
    source: str = ""
    lease: str = ""
    target_v: float = 0.0
    target_omega: float = 0.0
    v_cmd: float = 0.0
    omega_cmd: float = 0.0
    surface: str = ""
    clamps: tuple[str, ...] = ()
    saturated: bool = False
    gear_field: tuple[str, int] | None = None
    restore_gear: tuple[Any, Any] | None = None
    allow_posture_transition: bool = False
    force_safe_posture: bool = False
    triggers: tuple[tuple[str, Any], ...] = ()  # one-shot pulse bits (jump/stunt/turn_around), sent only by the owner
    latch: int | None = None  # stand/fold latch (bit 59) of a posture sequence step; None = the last confirmed latch
    seq: int = 0

    @property
    def axes(self) -> tuple[float, float, float, float, float]:
        return (self.ly, self.lx, self.rx, self.ry, self.roll)

    @property
    def is_neutral(self) -> bool:
        return not any(abs(a) > 1e-6 for a in self.axes) and not self.triggers

    @property
    def turn(self) -> float:
        return self.lx if abs(self.lx) > abs(self.rx) else self.rx

    def log_fields(self) -> dict[str, Any]:
        """Flight-log extras: target, chosen stick, lease owner, clamp reasons."""
        return {
            "target": {"v": round(self.target_v, 3), "omega": round(self.target_omega, 1)},
            "cmd": {"v": round(self.v_cmd, 3), "omega": round(self.omega_cmd, 1)},
            "stick": {"ly": round(self.ly, 3), "turn": round(self.turn, 3)},
            "lease": self.lease,
            "mode": self.mode,
            "surface": self.surface,
            "clamps": list(self.clamps),
        }


def _finite(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _clip(v: float, lim: float = 1.0) -> float:
    return max(-lim, min(lim, v))


def _slew(cur: float, target: float, up: float, down: float, dt: float) -> float:
    """Move `cur` toward `target`: `up` rate while |speed| grows, `down` rate while it shrinks or reverses."""
    if target == cur:
        return cur
    growing = abs(target) > abs(cur) and (cur == 0.0 or math.copysign(1.0, target) == math.copysign(1.0, cur))
    rate = up if growing else down
    step = rate * dt
    return min(target, cur + step) if target > cur else max(target, cur - step)


# ---------------------------------------------------------------------------
# Transport (the only code that writes the joystick)
# ---------------------------------------------------------------------------


def effective_frame_record(motion: Any, requested: dict[str, Any], *, t: float, seq: Any, error: BaseException | None = None) -> dict[str, Any]:
    """Record the joystick state a test-double controller holds after a send, and whether the frame went out.

    `set_axes`/`neutral` returning 0 (no link) or raising is a drop. Effective axes come from `motion.joystick`
    when it has one, falling back to the requested values.
    """
    joy = getattr(motion, "joystick", None)
    rec: dict[str, Any] = {"t": t}
    for k in ("ly", "lx", "rx", "ry", "roll", "height"):
        v = getattr(joy, k, None) if joy is not None else None
        if isinstance(v, int | float) and not isinstance(v, bool):
            rec[k] = float(v)
        elif k in requested:
            rec[k] = float(requested[k])
    dropped = error is not None or (isinstance(seq, int) and not isinstance(seq, bool) and seq == 0)
    rec["delivered"] = not dropped
    rec["seq"] = seq if isinstance(seq, int) and not isinstance(seq, bool) else None
    if error is not None:
        rec["error"] = repr(error)[:160]
    return rec


class NebiSink:
    """Puts frames on the wire.

    Owner mode (a real nebi `MotionController`): the client's UCP endpoint must be a `motor_link.ThreadedUcpClient`
    bound to this core, i.e. nebi's `UcpClient` living on the motor loop. Each tick composes the word (motion from
    the frame; nebi's level bits from the endpoint's FIFO) and sends it synchronously on the motor thread. There is
    no other path: without such an endpoint the frame is not delivered.
    Call mode (unit-test doubles without nebi's `MotionController`): `set_axes`/`neutral`.
    """

    def __init__(self, link: Any) -> None:
        self.link = link
        self.core: Any = None  # set by MotionCore
        self.last_height: float | None = None
        self.last_axes: tuple[float, ...] | None = None
        self.last_ok = False
        self.last_gear_bits: dict[str, Any] = {}
        self.last_seq = -1
        self.sends = 0
        self._client: Any = None

    @staticmethod
    def owner_mode(motion: Any) -> bool:
        """A real nebi MotionController (or subclass): this core owns its transport."""
        from nebi.domains.motion import MotionController

        return isinstance(motion, MotionController)

    def endpoint(self, client: Any) -> Any:
        """The client's motor-owned UCP endpoint bound to this core, or None."""
        from beni_droid.motor_link import ThreadedUcpClient

        ep = getattr(client, "ucp", None)
        return ep if isinstance(ep, ThreadedUcpClient) and ep.core is self.core and self.core is not None else None

    def close(self) -> None:
        pass

    # -- owner mode ------------------------------------------------------------------------------------------

    @staticmethod
    def compose(ep: Any, frame: Frame, *, physical: bool, gear_bits: dict[str, Any], level: int | None = None,
                notes: list[str] | None = None, pin: dict[str, int] | None = None) -> int:
        """The wire word for `frame` on endpoint `ep` (see `motor_link.compose_word`). For a plant gear-probe frame,
        every rewrite of the requested gear bits is named in `notes` (the probe reports them as its clamps).
        `pin` (a physical plant-lease frame, `MotionCore._plant_pin`): bits 54-57 are exactly those bits, never nebi's
        level bits and never a requested field; a word that would differ raises instead of going out."""
        from nebi.types import JoystickState, PostureCmd

        from beni_droid.motor_link import FOLD_LATCH, GEAR_BITS, POSTURE_BITS, compose_word
        from beni_droid.plant_id import apply_gear_field, posture_is_safe, read_gear_bits

        st = JoystickState(ly=frame.ly, lx=frame.lx, rx=frame.rx, ry=frame.ry, roll=frame.roll)
        if frame.height is not None:  # None only for callers outside the tick: DEFAULT_BODY_HEIGHT
            st.height = float(frame.height)
        take_posture, take_gear = "posture" in gear_bits, "speed_gear" in gear_bits
        for k in ("posture", "speed_gear"):
            if k in gear_bits:
                setattr(st, k, gear_bits[k])
        for k, v in frame.triggers:
            setattr(st, k, v)
        probe = pin is None and (frame.restore_gear is not None or frame.gear_field is not None)
        if pin is None and frame.restore_gear is not None:
            st.posture, st.speed_gear = frame.restore_gear
            take_posture = take_gear = True
        if pin is None and frame.gear_field is not None:
            apply_gear_field(st, frame.gear_field[0], int(frame.gear_field[1]))
            take_posture = take_posture or frame.gear_field[0] == "bits54_55"
            take_gear = take_gear or frame.gear_field[0] == "bits56_57"
        allow_fold = bool(frame.allow_posture_transition and not physical)
        if frame.force_safe_posture and not allow_fold and not posture_is_safe(st.posture):
            st.posture = PostureCmd.HOLD
        want = read_gear_bits(st.pack_wire()) if probe else None  # what the probe asked for (made safe)
        base = ep.level_word if level is None else level  # nebi's level bits never include bit 59
        word = compose_word(base, st.pack_wire(), take_posture=take_posture, take_gear=take_gear, physical=physical,
                            allow_fold=allow_fold)
        if pin is not None:
            word = (word & ~(POSTURE_BITS | GEAR_BITS)) | (int(pin["bits54_55"]) << 54) | (int(pin["bits56_57"]) << 56)
        if want is not None and notes is not None and not notes and want["bits54_55"] == 2 and not (word >> 54) & 0x3:
            notes.append("FOLD never sent on bits 54-55" + (" (physical robot)" if physical else ""))
        # Bit 59 is MotionCore's alone: a posture sequence step, else the latch last CONFIRMED on this wire.
        latch = ep.wire_latch if frame.latch is None else (1 if frame.latch else 0)
        word = (word & ~FOLD_LATCH) | (FOLD_LATCH if latch else 0)
        # Posture sequences, latch edges and every frame while folded carry posture HOLD on bits 54-55: on the
        # physical robot those bits are otherwise the max-speed gear (STANDARD = 1 = nebi's STAND).
        if frame.latch is not None or latch != ep.wire_latch:
            ep.latch_edge_ticks = LATCH_EDGE_HOLD_TICKS
        if latch or ep.latch_edge_ticks > 0:
            if want is not None and notes is not None and word & POSTURE_BITS:
                notes.append("bits 54-55 held at HOLD: " + ("robot folded (stand/fold latch 1)" if latch else "stand/fold latch edge"))
            word &= ~POSTURE_BITS
            ep.latch_edge_ticks = max(0, ep.latch_edge_ticks - 1)
        if want is not None and notes is not None and not notes and read_gear_bits(word) != want:
            notes.append(f"gear bits rewritten on compose ({read_gear_bits(word)} != {want})")
        if pin is not None:  # the final word: MotionCore's own bits (posture HOLD while the latch rule holds it)
            got = read_gear_bits(word)
            if got["bits56_57"] != int(pin["bits56_57"]) or got["bits54_55"] not in (int(pin["bits54_55"]), 0):
                raise RuntimeError(f"plant frame bits 54-57 {got} are not MotionCore's own {pin}: not sent")
            if got["bits54_55"] != int(pin["bits54_55"]):
                # The latch's mandatory HOLD wins (it is safe), but this is not the pinned frame: the dispatch audit
                # marks it bad and the tick ends the plant lease (`PIN_LATCH_HOLD`).
                why = "robot folded (stand/fold latch 1)" if latch else "stand/fold latch edge"
                if notes is not None:
                    notes.append(f"{PIN_LATCH_HOLD} ({why}), not MotionCore's own {pin['bits54_55']}")
        return word

    def _owner_write(self, client: Any, frame: Frame, *, physical: bool, gear_bits: dict[str, Any],
                     pin: dict[str, int] | None = None) -> dict[str, Any]:
        from nebi.types import JoystickState

        ep = self.endpoint(client)
        if ep is None:
            return {"t": frame.t, "delivered": False, "seq": None, "error": "no motor-owned UCP endpoint"}
        core = self.core
        why = core.send_gate() if core is not None else ""
        # The body height is evaluated here, after the gate (which may just have revoked the lease that raised it).
        height = core.stance_height(ep.wire_height) if core is not None else frame.height
        if why:  # a stall (or no delivered neutral since one): never the frame computed before it
            frame = Frame(t=frame.t, height=height, mode="idle", clamps=(*frame.clamps, why), seq=frame.seq)
        elif height != frame.height:
            frame = replace(frame, height=height)
        stance = frame.height  # the ONE height-function value of this frame: sent, reported and logged
        notes: list[str] = []
        word = self.compose(ep, frame, physical=physical, gear_bits=gear_bits, level=ep.take_level(), notes=notes, pin=pin)
        ok = ep.send_word(word)
        if core is not None:
            core.note_send(ok, neutral=frame.is_neutral)
        self.sends += 1
        st = JoystickState.unpack_wire(word)
        rec: dict[str, Any] = {"t": frame.t, "ly": st.ly, "lx": st.lx, "rx": st.rx, "ry": st.ry, "roll": st.roll, "height": st.height,
                               "delivered": ok, "seq": self.sends if ok else None, "frame_hex": f"0x{int(word):016X}", "gen": ep.generation,
                               "sn": ep.last_sent_sn if ok else None, "stance": stance}
        if not ok:
            rec["error"] = "UCP endpoint not ready" if not ep.wire_ready() else "datagram not confirmed"
        if why:
            rec["gated"] = why  # what went out is not the frame the tick computed
        if notes:
            rec["gear_clamps"] = notes
        return rec

    def neutral_on(self, ep: Any, *, physical: bool) -> bool:
        """Motor thread: one neutral word on `ep` now (link replaced or closing), at the height last delivered on it."""
        frame = Frame(t=0.0, height=DEFAULT_BODY_HEIGHT if ep.wire_height is None else ep.wire_height)
        try:
            return bool(ep.send_word(self.compose(ep, frame, physical=physical, gear_bits=dict(self.last_gear_bits))))
        except Exception as exc:
            logger.debug("neutral on a closing endpoint failed: %r", exc)
            return False

    def delivered_height(self, client: Any) -> float | None:
        """The body height last delivered to `client`: its endpoint's `wire_height` (owner mode), else the last
        height a call-mode write confirmed on it. None = nothing delivered on it (this endpoint generation)."""
        ep = self.endpoint(client)
        if ep is not None:
            return ep.wire_height
        return self.last_height if client is not None and client is self._client else None

    # -- call mode (test doubles) ------------------------------------------------------------------------------

    def _apply_bits(self, motion: Any, frame: Frame, *, physical: bool, gear_bits: dict[str, Any], pin: dict[str, int] | None = None) -> None:
        joy = getattr(motion, "joystick", None)
        if joy is None:
            return
        from beni_droid.plant_id import apply_gear_field, posture_is_safe

        if pin is not None and hasattr(joy, "posture"):  # physical plant frame: MotionCore's own bits, nothing else
            for gear_field, value in pin.items():
                apply_gear_field(joy, gear_field, int(value))
            self.last_gear_bits = dict(gear_bits)
            return
        if frame.restore_gear is not None and hasattr(joy, "posture"):
            joy.posture, joy.speed_gear = frame.restore_gear
        elif gear_bits != self.last_gear_bits:
            for k in ("posture", "speed_gear"):
                if k in gear_bits and hasattr(joy, k):
                    setattr(joy, k, gear_bits[k])
        self.last_gear_bits = dict(gear_bits)
        if frame.gear_field is not None:
            apply_gear_field(joy, frame.gear_field[0], int(frame.gear_field[1]))
        if frame.force_safe_posture and hasattr(joy, "posture") and not (frame.allow_posture_transition and not physical) \
                and not posture_is_safe(joy.posture):
            from nebi.types import PostureCmd

            joy.posture = PostureCmd.HOLD

    def _call_write(self, motion: Any, frame: Frame, *, physical: bool, gear_bits: dict[str, Any],
                    pin: dict[str, int] | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {"ly": frame.ly, "lx": frame.lx, "rx": frame.rx, "ry": frame.ry, "roll": frame.roll}
        height_changed = frame.height is not None and (self.last_height is None or abs(frame.height - self.last_height) > 1e-4)
        if height_changed:
            kw["height"] = frame.height
        new_cmd = frame.seq != self.last_seq
        one_shot = new_cmd and (frame.gear_field is not None or frame.restore_gear is not None)
        changed = frame.axes != self.last_axes or height_changed or one_shot or gear_bits != self.last_gear_bits
        self.last_seq = frame.seq
        # Write on any change, on every new non-idle command, and keep retrying until a write is confirmed.
        if not (changed or (new_cmd and frame.mode != "idle") or not self.last_ok):
            return {}
        if not one_shot:
            frame = replace(frame, gear_field=None, restore_gear=None)
        try:
            self._apply_bits(motion, frame, physical=physical, gear_bits=gear_bits, pin=pin)
            if frame.is_neutral and hasattr(motion, "neutral"):
                if "height" in kw:
                    motion.set_axes(height=kw["height"])
                seq = motion.neutral()
            else:
                seq = motion.set_axes(**kw)
        except Exception as exc:
            self.last_ok = False
            return effective_frame_record(motion, kw, t=frame.t, seq=None, error=exc)
        rec = effective_frame_record(motion, kw, t=frame.t, seq=seq)
        joy = getattr(motion, "joystick", None)
        if joy is not None and hasattr(joy, "pack_wire"):
            try:
                rec["frame_hex"] = f"0x{int(joy.pack_wire()):016X}"
            except Exception:
                pass
        self.last_ok = bool(rec["delivered"])
        return rec

    def _neutralize_old(self, old: Any, *, physical: bool) -> None:
        motion = getattr(old, "motion", None)
        try:
            if self.owner_mode(motion):
                ep = self.endpoint(old)
                if ep is not None:
                    self.neutral_on(ep, physical=physical)
            elif hasattr(motion, "neutral"):
                motion.neutral()
            elif motion is not None:
                motion.set_axes(ly=0.0, lx=0.0, rx=0.0, ry=0.0, roll=0.0)
        except Exception as exc:
            logger.debug("neutralizing the replaced client failed: %r", exc)

    # -- entry ------------------------------------------------------------------------------------------------

    def write(self, frame: Frame, *, client: Any, physical: bool, gear_bits: dict[str, Any],
              pin: dict[str, int] | None = None) -> dict[str, Any]:
        if client is None:
            self.last_axes = None
            self.last_ok = False
            return {"t": frame.t, "delivered": False, "seq": None, "error": "not connected"}
        if client is not self._client:  # a new connection: neutralize the old one (best effort), resend everything
            old = self._client
            if old is not None and self.last_axes is not None and any(abs(a) > 1e-6 for a in self.last_axes):
                self._neutralize_old(old, physical=physical)
            self._client = client
            self.last_axes = None
            self.last_height = None
            self.last_ok = False
        motion = client.motion
        if self.owner_mode(motion):
            rec = self._owner_write(client, frame, physical=physical, gear_bits=gear_bits, pin=pin)
            self.last_gear_bits = dict(gear_bits)
        else:
            rec = self._call_write(motion, frame, physical=physical, gear_bits=gear_bits, pin=pin)
        if rec:
            self.last_axes = frame.axes if rec.get("delivered") else None
            self.last_ok = bool(rec.get("delivered"))
            sent_h = rec.get("stance", frame.height)
            if sent_h is not None and rec.get("delivered"):
                self.last_height = sent_h
        return rec

    def evaluates_stance(self, client: Any) -> bool:
        """Owner mode: `_owner_write` evaluates the height function itself, once, after the send gate."""
        motion = getattr(client, "motion", None) if client is not None else None
        return motion is not None and self.owner_mode(motion)


# ---------------------------------------------------------------------------
# MotionCore
# ---------------------------------------------------------------------------

_LIVE: weakref.WeakSet[MotionCore] = weakref.WeakSet()


def close_all() -> None:
    """Stop every live MotionCore thread (test teardown, shutdown)."""
    for core in list(_LIVE):
        core.close()


@dataclass
class TickStats:
    gaps_ms: deque[float] = field(default_factory=lambda: deque(maxlen=3000))
    ticks: int = 0
    max_ms: float = 0.0
    late: int = 0  # ticks more than 2 periods apart
    stalls: int = 0  # no delivered send for > STALL_REVOKE_S while motion was held (every lease revoked)
    idle_expiries: int = 0  # same deadline expiring with nothing held (e.g. first connect before the client attaches)

    def add(self, gap_s: float, period_s: float) -> None:
        ms = gap_s * 1000.0
        self.gaps_ms.append(ms)
        self.ticks += 1
        self.max_ms = max(self.max_ms, ms)
        if gap_s > 2.0 * period_s:
            self.late += 1

    def summary(self) -> dict[str, Any]:
        g = sorted(self.gaps_ms)
        if not g:
            return {"ticks": self.ticks, "p50_ms": None, "p99_ms": None, "max_ms": None, "window_max_ms": None, "late": self.late,
                    "stalls": self.stalls, "idle_expiries": self.idle_expiries}

        def pct(p: float) -> float:
            return round(g[min(len(g) - 1, int(p * (len(g) - 1) + 0.5))], 2)

        return {"ticks": self.ticks, "p50_ms": pct(0.50), "p99_ms": pct(0.99), "window_max_ms": round(g[-1], 2),
                "max_ms": round(self.max_ms, 2), "late": self.late, "stalls": self.stalls, "idle_expiries": self.idle_expiries,
                "window": len(g)}


@dataclass
class _Pulse:
    """A stunt pulse owned by the thread: one delivered neutral frame first, then `frames` trigger frames."""

    lease: Lease
    kind: str
    fields: tuple[tuple[str, Any], ...]
    frames: int
    loop: asyncio.AbstractEventLoop
    fut: asyncio.Future[bool]
    long_jump: bool = False
    phase: str = "neutral"
    sent: int = 0

    def finish(self, ok: bool) -> None:
        try:
            self.loop.call_soon_threadsafe(lambda: self.fut.done() or self.fut.set_result(ok))
        except RuntimeError:
            pass


@dataclass(frozen=True)
class PostureResult:
    """Outcome of `MotionCore.stand`/`sit`. ok only if the target stand/fold latch went out on a delivered send under
    the lease; otherwise "refused" (never started), "interrupted" (STOP, revocation, tilt, takeover, stall, timeout)
    or "unconfirmed" (a send failed). `latch` is the bit-59 value last confirmed on the wire."""

    ok: bool
    outcome: str
    detail: str = ""
    latch: int | None = None


@dataclass
class _Posture:
    """A stand/sit latch sequence owned by the tick. `steps` ([bit 59, delivered frames still needed], ...) is built
    from the confirmed latch at the sequence's first tick."""

    lease: Lease
    kind: str
    rearm: bool
    loop: asyncio.AbstractEventLoop
    fut: asyncio.Future[PostureResult]
    steps: list[list[int]] | None = None

    def finish(self, outcome: str, detail: str = "", latch: int | None = None) -> None:
        res = PostureResult(ok=outcome == "ok", outcome=outcome, detail=detail, latch=latch)
        try:
            self.loop.call_soon_threadsafe(lambda: self.fut.done() or self.fut.set_result(res))
        except RuntimeError:
            pass


MANUAL_LINGER_S = 2.0
MOTOR_SWITCH_INTERVAL_S = 0.0005  # GIL hand-off interval for the service (CPython default 5 ms)


def prefer_motor_latency() -> None:
    """Service start: hand the GIL over every 0.5 ms instead of 5 ms, so CPU-bound Python threads (perception,
    speech) cannot hold the motor loop off for whole switch intervals (wire gate: tick max < 100 ms, no stall
    revocations, with CPU burners running)."""
    sys.setswitchinterval(MOTOR_SWITCH_INTERVAL_S)
NEUTRAL_EPS = 1e-3
STALL_REVOKE_S = 0.10  # a motor tick gap longer than this revokes every lease
LATCH_EDGE_HOLD_TICKS = 10  # frames after a stand/fold latch edge (or posture step) that keep bits 54-55 at HOLD
STAND_RAISE_FRAMES = 5  # stand from latch 0: bit 59 = 1 first (a no-op on a folded robot) so the robot sees 1 -> 0
LATCH_FRAMES = 6  # delivered frames at the target latch (nebi's _set_stand_fold_bit default)
REARM_FRAMES = 3  # sit from latch 1 on a balancing robot: bit 59 = 0 first so the robot sees 0 -> 1


class MotionCore:
    """Single-writer motion executor. See the module docstring."""

    def __init__(
        self,
        link: Any = None,
        *,
        sink: Any = None,
        plant: PlantTable | None = None,
        tilt_locked: Callable[[], bool] = lambda: False,
        stop_gen: Callable[[], int] = lambda: 0,
        conn_gen: Callable[[], int] | None = None,
        is_physical: Callable[[], bool] | None = None,
        yaw_sign: Callable[[], float] = lambda: 1.0,
        targets: Callable[[], Any] = lambda: (),
        targets_age: Callable[[], float] = lambda: 0.0,
        telemetry_problem: Callable[[], str] = lambda: "",
        pose: Callable[[], tuple[float, float, float, bool, str]] | None = None,
        geofence: Callable[[float, float, str], tuple[bool, str]] | None = None,
        geofence_enabled: Callable[[], bool] = lambda: False,
        surface: Callable[[], tuple[str, int]] = lambda: ("", 0),
        on_frame: Callable[[Frame, dict[str, Any]], None] | None = None,
        speed_cap_mps: float = CLEAR_SPEED_CAP_MPS,
        people_speed_cap_mps: float = PEOPLE_SPEED_CAP_MPS,
        people_near_m: float = PEOPLE_NEAR_M,
        omega_cap_dps: float = DEFAULT_OMEGA_CAP_DPS,
        tick_hz: float = TICK_HZ,
        deadman_s: float = DEADMAN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.link = link
        self.sink = sink if sink is not None else NebiSink(link)
        if hasattr(self.sink, "core"):
            self.sink.core = self
        self.plant = plant if plant is not None else PlantTable.load(None)
        self._tilt_locked = tilt_locked
        self._stop_gen = stop_gen
        self._conn_gen = conn_gen or (lambda: int(getattr(link, "connection_gen", 0) or 0))
        self._is_physical = is_physical or (lambda: bool(getattr(link, "is_physical", False)))
        self._yaw_sign = yaw_sign
        self._targets = targets
        self._targets_age = targets_age
        self._telemetry_problem = telemetry_problem
        self._pose = pose
        self._geofence = geofence
        self._geofence_enabled = geofence_enabled
        self._surface = surface
        self.on_frame = on_frame
        self.speed_cap_mps = min(HARD_MAX_SPEED_MPS, max(0.0, float(speed_cap_mps)))
        self.people_speed_cap_mps = min(self.speed_cap_mps, max(0.0, float(people_speed_cap_mps)))
        self.people_near_m = max(0.0, float(people_near_m))
        self.omega_cap_dps = max(0.0, float(omega_cap_dps))
        self.period = 1.0 / max(5.0, min(200.0, float(tick_hz)))
        self.deadman_s = float(deadman_s)
        self.clock = clock
        self._pre_dispatch: Callable[[MotionCore], None] | None = None  # test hook: runs between compute and send

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.motor_ident: int | None = None
        self._tick_now_cb: Callable[[], None] | None = None
        self._early_pending = False
        self._endpoints: weakref.WeakSet[Any] = weakref.WeakSet()
        self.neutral_confirm_sn: int | None = None
        self._last_send: float | None = None  # monotonic time of the last DELIVERED wire send (stall baseline)
        self._stall_neutral = False  # after a stall: neutral frames only until one is delivered
        self._posture: _Posture | None = None  # the running stand/sit sequence (bit 59), owned by the tick
        self._confirmed_latches: dict[tuple[str, int], int] = {}  # robot -> stand/fold latch last confirmed on the wire
        self._holder: Lease | None = None
        self._last_revoke = ""
        self._linger_until = 0.0
        self._linger_priority = 0
        self._cmd: Command | None = None
        self._seq = 0
        self._processed_seq = 0
        self._neutral_confirmed_seq = 0
        self._steps = 0
        # Body height (see `_stance`): (lease, height, floor at the base) of the current TEMPORARY height, and
        # (height, connection key) of the OPERATOR height. Neither is ever cleared by a lease ending or a reconnect:
        # `_stance` compares them lazily.
        self._temp: tuple[Lease, float, bool] | None = None
        self._operator: tuple[float, tuple[Any, ...]] | None = None
        self._gear_bits: dict[str, Any] = {}
        self._gear_epoch = 0
        self._pulse: _Pulse | None = None
        self._plant_audit: dict[str, Any] | None = None  # `plant_audit_begin`: per-dispatch evidence for one window
        self._v = 0.0
        self._w = 0.0
        self._last_step_t: float | None = None
        self.last_frame = Frame(t=0.0)
        self.last_sent: dict[str, Any] | None = None
        self.last_cap_mps = self.speed_cap_mps
        self.stats = TickStats()
        self._waiters: list[tuple[int, asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = []
        self._errors = 0
        self.last_refusal = ""
        self.follow_check: dict[str, Any] | None = None  # this tick's follow people-check evidence (`_follow_veto`)
        _LIVE.add(self)

    # ---- lifecycle (the motor loop) ---------------------------------------------------------------------

    def start(self) -> None:
        """Start the motor thread and its event loop (idempotent; also called lazily by the first command)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if self._stop_evt.is_set():
                return
            ready = threading.Event()
            self._thread = threading.Thread(target=MotionCore._run, args=(weakref.ref(self), self._stop_evt, self.period, ready),
                                            name="beni-motion-core", daemon=True)
            self._thread.start()
        ready.wait(2.0)

    def close(self) -> None:
        """Close every motor-owned endpoint (neutral word, then LEAV) and stop the motor loop."""
        self._stop_evt.set()
        self._kick()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)  # 1.5 s for endpoint cleanup plus 1.5 s for thread exit
        self._thread = None
        close = getattr(self.sink, "close", None)
        if callable(close):
            close()

    async def _close_endpoints(self) -> None:
        for ep in list(self._endpoints):
            with contextlib.suppress(Exception):
                await ep._close_on_motor()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and self._loop is not None

    def motor_loop(self) -> asyncio.AbstractEventLoop | None:
        """The motor event loop (started on demand); None once the core is closed."""
        if not self.running:
            self.start()
        return self._loop if self.running else None

    def on_motor_thread(self) -> bool:
        return self.motor_ident is not None and threading.get_ident() == self.motor_ident

    def register_endpoint(self, ep: Any) -> None:
        self._endpoints.add(ep)

    def endpoint_connected(self, ep: Any) -> None:
        """A connection became active: the no-delivery deadline starts NOW (not at its first delivered send), and a
        delivered neutral must go out on it before any motion or posture frame."""
        self._last_send = time.monotonic()
        self._stall_neutral = True
        self._kick()

    def endpoint_closing(self, ep: Any) -> None:
        """Motor thread, before an endpoint closes: revoke every lease if it is the active one (a reconnect on the same
        endpoint must never resume an old command), then a neutral word on it (best effort)."""
        if getattr(getattr(self.link, "client", None), "ucp", None) is ep:
            self.revoke_all("robot endpoint closing")
        if ep.inner._connected:
            neutral_on = getattr(self.sink, "neutral_on", None)
            if callable(neutral_on):  # carries the height last delivered on `ep` (a non-tick word)
                neutral_on(ep, physical=self._physical())

    def endpoint_lost(self, ep: Any, reason: str) -> None:
        """Motor thread: nebi's UCP link is gone (heartbeat timeout, LEAV, retries): revoke now."""
        if getattr(getattr(self.link, "client", None), "ucp", None) is ep:
            self.revoke_all(f"robot link lost ({reason})")

    def _kick(self) -> None:
        """Run a tick as soon as possible (STOP, new command, revocation)."""
        loop, cb = self._loop, self._tick_now_cb
        if loop is None or cb is None or self._early_pending:
            return
        self._early_pending = True
        try:
            loop.call_soon_threadsafe(cb)
        except RuntimeError:
            self._early_pending = False

    def _stall_expired(self) -> float:
        """Seconds since the last DELIVERED wire send if that exceeds STALL_REVOKE_S (motor thread), else 0."""
        last = self._last_send
        if last is None or not self.on_motor_thread():
            return 0.0
        gap = time.monotonic() - last
        return gap if gap > STALL_REVOKE_S else 0.0

    def _stall_revoke(self, gap: float) -> str:
        """Revoke every lease after a stall; from now on every frame is neutral until a neutral is delivered."""
        self._last_send = None  # one revocation per stall; the neutral latch below covers what follows
        self._stall_neutral = True
        why = f"motor stall ({gap * 1000.0:.0f} ms without a delivered send)"
        with self._lock:
            held = self._holder is not None or self._cmd is not None or self._pulse is not None or self._posture is not None
        if held:
            self.stats.stalls += 1
            logger.warning("MotionCore: %.0f ms without a delivered send: revoking every lease", gap * 1000.0)
            self.revoke_all(why)
        else:
            self.stats.idle_expiries += 1
        return why

    def send_gate(self) -> str:
        """Checked at the final wire-send boundary of every frame. More than STALL_REVOKE_S since the last DELIVERED
        send (the loop stalled, this tick ran long, or sends kept failing) revokes every lease, and the frames that
        follow are neutral until one neutral is delivered. A frozen sender cannot retract the datagram it sent last;
        how long the robot acts on it is its own receiver timeout."""
        gap = self._stall_expired()
        if gap:
            return self._stall_revoke(gap)
        return "awaiting a delivered neutral (new connection or after a stall)" if self._stall_neutral else ""

    def note_send(self, ok: bool, *, neutral: bool) -> None:
        """The sink tried to put a word on the wire: only a delivered send advances the stall baseline (failures keep
        it), and only a delivered neutral ends the post-stall neutral latch."""
        if ok:
            self._last_send = time.monotonic()
            if neutral:
                self._stall_neutral = False

    def before_echo(self, ep: Any) -> None:
        """nebi is about to echo the session word (ACK/heartbeat/handshake) on the motor loop: after a stall,
        dispatch a frame first (the send gate makes it neutral) so the echo carries it."""
        if self._stall_expired():
            self._step()

    @staticmethod
    def _run(ref: weakref.ref[MotionCore], stop_evt: threading.Event, period: float, ready: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        ticks_stopped = asyncio.Event()
        state: dict[str, Any] = {"next": time.monotonic(), "last": None}

        def tick(early: bool = False) -> None:
            core = ref()
            if core is None or stop_evt.is_set():
                ticks_stopped.set()
                return
            now = time.monotonic()
            if early:
                core._early_pending = False
            else:
                if state["last"] is not None:
                    gap = now - state["last"]
                    core.stats.add(gap, period)
                state["last"] = now
                state["next"] += period
                if state["next"] < now - period:  # fell far behind (e.g. machine suspended): resync, don't burst
                    state["next"] = now + period
                loop.call_at(state["next"], tick)
            try:
                core._step()  # the core's own clock (tests inject a fake one); stats and stalls use the real one
            except Exception:
                core._errors += 1
                if core._errors <= 3:
                    logger.exception("MotionCore tick failed")
            del core

        core = ref()
        if core is not None:
            core._loop = loop
            core.motor_ident = threading.get_ident()
            core._tick_now_cb = lambda: tick(True)
        loop.call_soon(tick)
        del core
        ready.set()
        try:
            # Stop producing frames first. A queued tick must not stop the loop before neutral and LEAV go out.
            loop.run_until_complete(ticks_stopped.wait())
            core = ref()
            if core is not None:
                try:
                    loop.run_until_complete(asyncio.wait_for(core._close_endpoints(), timeout=1.5))
                except (Exception, asyncio.CancelledError) as exc:
                    logger.debug("closing motor endpoints failed: %r", exc)
        finally:
            core = ref()
            if core is not None:
                core._loop = None
                core._tick_now_cb = None
            del core
            with contextlib.suppress(Exception):
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    # ---- leases ----------------------------------------------------------------------------------------

    def lease_problem(self, lease: Lease | None, *, check_tilt: bool = True) -> str:
        """Why `lease` may not command motion ("" = valid). `check_tilt=False` leaves out the tilt interlock, for a
        caller that samples tilt itself exactly once (`_stance`)."""
        if lease is None:
            return "no lease"
        with self._lock:
            if lease.revoked:
                return lease.revoked
            if self._holder is not lease:
                return "lease released"
            if lease.task is not None and lease.task.done():
                return "lease owner task finished"
            try:
                if int(self._stop_gen()) != lease.stop_gen:
                    return "STOP (stop generation changed)"
            except Exception:
                return "stop generation unreadable"
            try:
                if int(self._conn_gen()) != lease.conn_gen:
                    return "robot connection replaced"
            except Exception:
                return "connection generation unreadable"
            if check_tilt and self._tilt():
                return "tilt/pickup interlock"
            if lease.endpoint != self._endpoint_key():
                return "robot endpoint closed, replaced or reconnected"
            if lease.needs_fresh_telemetry:
                try:
                    stale = str(self._telemetry_problem() or "")
                except Exception as exc:
                    stale = f"telemetry check failed ({exc!r})"
                if stale:
                    return f"telemetry stale: {stale}"
            return ""

    def _endpoint_key(self) -> tuple[int, int] | None:
        """(identity, generation) of the active motor-owned UCP endpoint; None without one (test doubles)."""
        endpoint = getattr(self.sink, "endpoint", None)
        if not callable(endpoint):
            return None
        ep = endpoint(getattr(self.link, "client", None))
        return None if ep is None else (id(ep), int(ep.generation))

    def require_fresh_telemetry(self, lease: Lease | None) -> str:
        """Admission for moves that stop on odometry: from now on `lease` is invalid (refused, revoked, neutral)
        whenever telemetry is stale. Returns why it is not valid right now ("" = admitted)."""
        if lease is None:
            return "no lease"
        lease.needs_fresh_telemetry = True
        return self.lease_problem(lease)

    def lease_valid(self, lease: Lease | None) -> bool:
        return not self.lease_problem(lease)

    def _tilt(self) -> bool:
        try:
            return bool(self._tilt_locked())
        except Exception:
            return True  # fail closed

    def _current_holder(self) -> Lease | None:
        h = self._holder
        if h is not None:
            why = self.lease_problem(h)
            if why:
                self._drop_holder(h, why)
                return None
        return h

    def _cancel_pulse(self, ok: bool = False) -> None:
        p, self._pulse = self._pulse, None
        if p is not None:
            p.finish(ok)

    def _cancel_posture(self, why: str) -> None:
        """Stop a running stand/sit sequence: the latch stays at the last value CONFIRMED on the wire."""
        po, self._posture = self._posture, None
        if po is not None:
            po.finish("interrupted", why, self.wire_latch())

    def wire_latch(self) -> int | None:
        """The stand/fold latch last delivered on the active endpoint (None without one)."""
        ep = self._active_endpoint()
        return None if ep is None else int(ep.wire_latch)

    def _active_endpoint(self) -> Any:
        endpoint = getattr(self.sink, "endpoint", None)
        return endpoint(getattr(self.link, "client", None)) if callable(endpoint) else None

    def _drop_holder(self, lease: Lease, reason: str) -> None:
        if not lease.revoked:
            lease.revoked = reason
        if self._holder is lease:
            self._holder = None
            self._last_revoke = f"{lease.describe()}: {reason}"
            if self._cmd is not None and self._cmd.lease is lease:
                self._cmd = None
            self._v = self._w = 0.0
            self._seq += 1  # a new (neutral) command: confirmation waits for it
            if self._pulse is not None and self._pulse.lease is lease:
                self._cancel_pulse(False)
            if self._posture is not None and self._posture.lease is lease:
                self._cancel_posture(reason)
            if lease.linger_s > 0:
                self._linger_until = max(self._linger_until, time.monotonic() + lease.linger_s)
                self._linger_priority = max(self._linger_priority, lease.priority)
        self._kick()

    def _linger_text(self) -> str:
        if self._linger_priority >= PRIORITY[MANUAL]:
            return f"manual drive within the last {MANUAL_LINGER_S:.0f}s"
        return "previous motion owner still lingering"

    def owner_reason(self, *, respect_linger: bool = True, exclude: Lease | None = None) -> str:
        """Why another producer currently owns motion ("" if free)."""
        with self._lock:
            h = self._current_holder()
            if h is not None and h is not exclude:
                return f"{h.describe()} owns motion"
            if respect_linger and time.monotonic() < self._linger_until:
                return self._linger_text()
            return ""

    def arbitration_refusal(self, owner: str, *, preempt: bool = True, own: Lease | None = None) -> str:
        """Why `acquire(owner, preempt=...)` would be refused right now ("" if it would be granted, or if `own`
        is the current holder). Never changes any lease."""
        prio = PRIORITY.get(owner, 1)
        with self._lock:
            if self._tilt():
                return "tilt/pickup interlock engaged"
            cur = self._current_holder()
            if cur is not None and cur is own:
                return ""
            if time.monotonic() < self._linger_until and prio < self._linger_priority:
                return self._linger_text()
            if cur is None:
                return ""
            if owner in EXCLUSIVE:
                return f"{cur.describe()} owns motion (exclusive lease needs idle motion)"
            if prio > cur.priority or (prio == cur.priority and preempt and not cur.exclusive):
                return ""
            return f"{cur.describe()} owns motion"

    def acquire(
        self,
        owner: str,
        *,
        preempt: bool = False,
        bind_task: bool = True,
        respect_linger: bool = True,  # kept for callers; the linger is always enforced for lower priorities
        label: str = "",
        linger_s: float = 0.0,
        speed_cap_mps: float | None = None,
        stop_gen: int | None = None,
    ) -> Lease:
        """Take the motion lease or raise LeaseDenied.

        Rules: STOP/tilt/reconnect invalidate leases; a higher-priority owner (manual > plant > autonomy) preempts a
        lower one; an exclusive (plant) lease is granted only when nobody holds motion; equal priority preempts only
        with `preempt=True` and never an exclusive holder; after a lingering lease (manual drive) is released, lower
        priorities are refused for its linger period. `stop_gen` (the STOP generation the caller saw at request
        entry) is checked atomically with the grant: a STOP since then refuses it.
        """
        del respect_linger
        prio = PRIORITY.get(owner, 1)
        task: asyncio.Task[Any] | None = None
        if bind_task:
            try:
                task = asyncio.current_task()
            except RuntimeError:
                task = None
        with self._lock:
            if stop_gen is not None and int(self._stop_gen()) != int(stop_gen):
                raise LeaseDenied("STOP since this request was made")
            why = self.arbitration_refusal(owner, preempt=preempt)
            if not why and owner == PLANT:  # atomic with the grant: no tick sends (and so no echo word changes) meanwhile
                why = self.plant_bits_problem() or self.plant_echo_problem()
            if why:
                raise LeaseDenied(why)
            cur = self._current_holder()
            if cur is not None:
                self._drop_holder(cur, f"preempted by {owner}")
            cap = None
            if speed_cap_mps is not None:
                cap = min(HARD_MAX_SPEED_MPS, max(0.0, _finite(speed_cap_mps, self.speed_cap_mps)))
            lease = Lease(owner=owner, priority=prio, exclusive=owner in EXCLUSIVE, stop_gen=int(self._stop_gen()),
                          conn_gen=int(self._conn_gen()), task=task, label=label or owner, linger_s=float(linger_s),
                          speed_cap_mps=cap, core=self, gear_epoch=self._gear_epoch, endpoint=self._endpoint_key())
            self._holder = lease
            if lease.priority >= self._linger_priority:
                self._linger_until = 0.0
                self._linger_priority = 0
            return lease

    async def acquire_plant(self, *, settle_s: float = PLANT_ECHO_SETTLE_S, **kw: Any) -> Lease:
        """`acquire(PLANT, ...)` that waits out a pending echo word (`plant_echo_problem`): while the only refusal is
        `PLANT_ECHO_PENDING` it retries every tick for at most `settle_s` (idle ticks put MotionCore's own neutral
        word on the wire). Every other refusal, or one still pending after `settle_s`, raises LeaseDenied."""
        deadline = time.monotonic() + max(0.0, float(settle_s))
        while True:
            try:
                return self.acquire(PLANT, **kw)
            except LeaseDenied as exc:
                if PLANT_ECHO_PENDING not in str(exc) or time.monotonic() >= deadline:
                    raise
            self._kick()
            await asyncio.sleep(self.period)

    def try_acquire(self, owner: str, **kw: Any) -> tuple[Lease | None, str]:
        try:
            return self.acquire(owner, **kw), ""
        except LeaseDenied as exc:
            return None, str(exc)

    def release(self, lease: Lease | None) -> None:
        """Give up the lease; output goes to neutral immediately."""
        if lease is None:
            return
        with self._lock:
            if self._holder is lease:
                self._drop_holder(lease, "released")
            elif not lease.revoked:
                lease.revoked = "released"
        self._ensure()

    def revoke_all(self, reason: str) -> None:
        """STOP / E-STOP / tilt / disconnect only: revoke every lease and drop to neutral now."""
        with self._lock:
            h = self._holder
            if h is not None:
                self._drop_holder(h, reason)
            self._cmd = None
            self._v = self._w = 0.0
            self._cancel_pulse(False)
            self._cancel_posture(reason)
            self._seq += 1
        ep = self._active_endpoint()
        if ep is not None:
            ep.discard_levels()  # queued nebi level words never reach the wire after a STOP
        self._ensure()

    # ---- posture: the stand/fold latch (bit 59) is MotionCore's alone ---------------------------------------

    async def stand(self, lease: Lease, *, timeout: float = 1.0) -> PostureResult:
        """Stand up: bit 59 1 -> 0 (from latch 0 it is raised for STAND_RAISE_FRAMES first, a no-op on a folded
        robot). Only call it for a robot known to be folded. See `PostureResult`."""
        return await self._run_posture(lease, "stand", rearm=False, timeout=timeout)

    async def sit(self, lease: Lease, *, rearm: bool = False, timeout: float = 1.0) -> PostureResult:
        """Fold: bit 59 0 -> 1, kept. With the latch already 1, `rearm=True` (the robot is known to be balancing)
        drops it for REARM_FRAMES first so the robot sees a 0 -> 1 edge. See `PostureResult`."""
        return await self._run_posture(lease, "sit", rearm=rearm, timeout=timeout)

    async def _run_posture(self, lease: Lease, kind: str, *, rearm: bool, timeout: float) -> PostureResult:
        why = self.lease_problem(lease)
        if why:
            return PostureResult(False, "refused", f"lease: {why}", self.wire_latch())
        motion = getattr(getattr(self.link, "client", None), "motion", None)
        if motion is None:
            return PostureResult(False, "refused", "not connected")
        if not NebiSink.owner_mode(motion):  # test doubles: their own stand/sit, still behind the lease
            if not self.hold(lease, source=f"posture:{kind}"):
                return PostureResult(False, "refused", f"lease: {self.lease_problem(lease)}")
            await (motion.stand(force=True) if kind == "stand" else motion.sit(force=True))
            why = self.lease_problem(lease)
            return PostureResult(not why, "interrupted" if why else "ok", why)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[PostureResult] = loop.create_future()
        with self._lock:
            why = self.lease_problem(lease)
            if why:
                return PostureResult(False, "refused", f"lease: {why}", self.wire_latch())
            self._cancel_pulse(False)
            self._cancel_posture("superseded by a new posture request")
            self._v = self._w = 0.0
            self._seq += 1
            self._cmd = Command(mode="sticks", lease=lease, ts=self.clock(), source=f"posture:{kind}", seq=self._seq)
            self._posture = _Posture(lease=lease, kind=kind, rearm=bool(rearm), loop=loop, fut=fut)
        self._ensure()
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
        except TimeoutError:
            with self._lock:
                if self._posture is not None and self._posture.fut is fut:
                    self._cancel_posture(f"no confirmed sequence within {timeout:.1f} s")
            await asyncio.sleep(0)
            return fut.result() if fut.done() else PostureResult(False, "interrupted", "timeout", self.wire_latch())

    @staticmethod
    def _posture_steps(kind: str, rearm: bool, latch: int) -> list[list[int]]:
        if kind == "stand":
            return [[1, STAND_RAISE_FRAMES], [0, LATCH_FRAMES]] if latch == 0 else [[0, LATCH_FRAMES]]
        return [[0, REARM_FRAMES], [1, LATCH_FRAMES]] if latch == 1 and rearm else [[1, LATCH_FRAMES]]

    def confirmed_latch(self, ep: Any) -> int | None:
        """The stand/fold latch last confirmed on the wire to `ep`'s robot (this process), or None."""
        return self._confirmed_latches.get(ep.robot_key())

    def note_confirmed_latch(self, ep: Any, latch: int) -> None:
        """Motor thread: `latch` went out on a delivered send to `ep`'s robot. Remembered per robot and persisted in
        nebi's latch store (the only writer: nebi's own saves are disabled for motor-owned clients), so a reconnect,
        a new endpoint or a new process starts from what the robot last RECEIVED."""
        self._confirmed_latches[ep.robot_key()] = int(latch)
        from nebi.latch import save_latch

        save_latch(ep.inner.session.latch_key, bool(latch))

    def scope(self, owner: str, **kw: Any) -> _Scope:
        """Context manager: reuse the task's ambient lease if valid, else acquire one (released on exit)."""
        return _Scope(self, owner, kw)

    # ---- commands --------------------------------------------------------------------------------------

    def _ensure(self) -> None:
        if not self.running and not self._stop_evt.is_set():
            self.start()
        self._kick()

    def _submit(self, cmd: Command) -> bool:
        with self._lock:
            if self.lease_problem(cmd.lease):
                return False
            self._seq += 1
            self._cmd = replace(cmd, seq=self._seq)
        self._ensure()
        return True

    def set_target(self, v_mps: float, omega_dps: float, *, lease: Lease, height: float | None = None, roll: float | None = None,
                   head_pitch: float | None = None, source: str = "") -> bool:
        """Command a body velocity in physical units (+omega = CCW/left). False if the lease is not valid."""
        if height is not None and not self.set_height(height, lease=lease):
            return False
        return self._submit(Command(mode="target", lease=lease, ts=self.clock(), source=source or lease.owner,
                                    v=_finite(v_mps), omega=_finite(omega_dps), roll=_clip(_finite(roll)), ry=_clip(_finite(head_pitch))))

    def set_sticks(self, *, lease: Lease, ly: float = 0.0, lx: float = 0.0, rx: float = 0.0, turn: float | None = None, ry: float = 0.0,
                   roll: float = 0.0, height: float | None = None, source: str = "", gear_field: tuple[str, int] | None = None,
                   restore_gear: tuple[Any, Any] | None = None, allow_posture_transition: bool = False) -> bool:
        """Unshaped mode: raw sticks (`turn` goes on lx on the physical robot, rx in the simulator).

        No plant inverse and no slew, but every clamp still applies (speed cap through the forward model).
        `gear_field`/`restore_gear` are the simulator gear probe's exemption (see `gear_probe_refusal`).
        """
        if (gear_field is not None or restore_gear is not None) and self.gear_probe_refusal(
                lease, gear_field, axes=(ly, lx, rx, ry, roll, turn or 0.0), allow_posture_transition=allow_posture_transition,
                restore_gear=restore_gear):
            return False
        if height is not None and not self.set_height(height, lease=lease):
            return False
        return self._submit(Command(mode="sticks", lease=lease, ts=self.clock(), source=source or lease.owner,
                                    ly=_clip(_finite(ly)), lx=_clip(_finite(lx)), rx=_clip(_finite(rx)),
                                    turn=None if turn is None else _clip(_finite(turn)), ry=_clip(_finite(ry)), roll=_clip(_finite(roll)),
                                    gear_field=gear_field, restore_gear=restore_gear, allow_posture_transition=allow_posture_transition))

    def gear_probe_refusal(self, lease: Lease | None, gear_field: tuple[str, int] | None, *, axes: tuple[Any, ...] = (),
                           allow_posture_transition: bool = False, restore_gear: tuple[Any, Any] | None = None) -> str:
        """Scope of the gear-probe exemption ("" = admitted). Gear fields (`gear_field`, `restore_gear`) bypass
        MotionCore's own gear bits, so they are refused outright on the physical robot (bits 56-57 are the firmware
        nav_flag there) and, in the simulator, admitted ONLY under the current, valid, exclusive plant lease, with
        every stick neutral, and only for bits 56-57 / 54-55 in 0..2 (2 needs `allow_posture_transition`). Each tick
        also drops the field on the deadman, unless the robot reports BALANCING on fresh telemetry
        (`_gear_probe_tick_problem`), and fences it at dispatch like a moving frame. Every other clamp still applies."""
        from beni_droid.plant_id import GEAR_PROBE_PHYSICAL_DISABLED, gear_field_refusal, restore_gear_refusal

        if self._physical():
            return GEAR_PROBE_PHYSICAL_DISABLED
        if lease is None or lease.owner != PLANT or not lease.exclusive:
            return "gear fields are the plant gear probe's alone (exclusive plant lease)"
        why = self.lease_problem(lease)
        if why:
            return f"plant lease: {why}"
        if any(abs(_finite(a)) > 1e-9 for a in axes):
            return "gear probe frames carry neutral sticks only"
        if gear_field is not None:
            why = gear_field_refusal(gear_field[0], gear_field[1], physical=False, allow_posture_transition=allow_posture_transition)
            if why:
                return why
        if restore_gear is not None:
            return restore_gear_refusal(restore_gear, allow_posture_transition=allow_posture_transition)
        return ""

    def plant_bits_problem(self) -> str:
        """Why no plant lease may run here ("" = it may). On the physical robot every plant-lease frame carries
        MotionCore's own bits 54-57, so they must exist and be safe (no FOLD, no auto-jump nav flag), and the
        stand/fold latch must not be holding bits 54-55 at HOLD when MotionCore's own bits 54-55 are not HOLD (the
        latch's HOLD is mandatory, so such a frame could never carry the pinned bits: `PIN_LATCH_HOLD`)."""
        if not self._physical():
            return ""
        with self._lock:
            pin, why = self._plant_pin()
            if why or pin is None or not pin["bits54_55"]:
                return why
            ep = self._active_endpoint()
            if ep is not None and (int(ep.wire_latch) or int(ep.latch_edge_ticks) > 0):
                what = "robot folded (stand/fold latch 1)" if int(ep.wire_latch) else "stand/fold latch edge in progress"
                return (f"{what}: bits 54-55 are held at HOLD, not MotionCore's own {pin['bits54_55']}; "
                        "stand the robot first")
            return ""

    def plant_echo_problem(self) -> str:
        """Physical robot: why the word the active endpoint would echo right now (nebi's ACK/heartbeat copy of the
        session word, `motor_link.ThreadedUcpClient`) is not a neutral word carrying exactly MotionCore's own bits
        54-57 ("" = it is). A plant lease is granted only when it is: under the lease every tick carries the pinned
        bits and neutral-or-commanded sticks, so every echo under the lease is safe by construction (no echo can
        replay an older nav flag, posture or motion). No motor-owned endpoint (test doubles) = no echo to check."""
        if not self._physical():
            return ""
        from beni_droid.motor_link import FOLD_LATCH, HEIGHT_BITS, LEVEL_MASK
        from beni_droid.plant_id import read_gear_bits

        with self._lock:
            pin, why = self._plant_pin()
            if why or pin is None:
                return why or "no MotionCore bits"
            ep = self._active_endpoint()
            if ep is None:
                return ""
            try:
                word = int(ep.inner.session.joystick_word)
            except Exception as exc:  # fail closed
                return f"{PLANT_ECHO_PENDING} (unreadable: {exc!r})"
            got = read_gear_bits(word)
            if got != pin:
                return f"{PLANT_ECHO_PENDING} (bits 54-57 {got} != {pin})"
            # Body height is not motion: it is MotionCore stance (the echo carries wire_height, see _stance).
            if (word ^ _neutral_word()) & ~(LEVEL_MASK | FOLD_LATCH | HEIGHT_BITS) & ((1 << 63) - 1):
                return f"{PLANT_ECHO_PENDING} (sticks or triggers not neutral: 0x{word:016X})"
            return ""

    def _plant_pin(self) -> tuple[dict[str, int] | None, str]:
        from beni_droid.plant_id import own_gear_wire_bits

        return own_gear_wire_bits(self._gear_bits)

    def plant_audit_begin(self, lease: Lease) -> None:
        """Start a dispatch-audit window for `lease`: every dispatch of a command it submits from now on is compared
        with that command (`plant_audit`)."""
        with self._lock:
            self._plant_audit = {"lease": lease, "from_seq": self._seq + 1, "dispatches": 0, "bad": 0, "undelivered": 0, "clamps": []}

    def plant_audit(self, lease: Lease) -> dict[str, Any] | None:
        """The current window for `lease`: {dispatches, bad, undelivered, clamps} (None: no window for it)."""
        with self._lock:
            a = self._plant_audit
            if a is None or a["lease"] is not lease:
                return None
            return {k: (list(v) if isinstance(v, list) else v) for k, v in a.items() if k != "lease"}

    def _audit_dispatch(self, cmd: Command, frame: Frame, rec: dict[str, Any]) -> None:
        """Lock held. Record one dispatch of a plant command: it is bad if it was not delivered, went out through the
        send gate, carried a gear rewrite, sent axes other than the command's, or was clamped while asking for
        motion or a gear field."""
        a = self._plant_audit
        if a is None or a["lease"] is not cmd.lease or cmd.seq < a["from_seq"] or not rec:
            return
        from beni_droid.plant_id import sent_axes_problem

        why: list[str] = []
        if rec.get("delivered") is not True:
            a["undelivered"] += 1
            why.append(f"undelivered ({rec.get('error') or 'send not confirmed'})")
        if rec.get("gated"):
            why.append(f"send gate: {rec['gated']}")
        why += [f"gear: {n}" for n in rec.get("gear_clamps") or []]
        lx, rx = cmd.lx, cmd.rx
        if cmd.turn is not None:
            tlx, trx = self._turn_axes(cmd.turn)
            lx, rx = lx + tlx, rx + trx
        req = {"ly": cmd.ly, "lx": _clip(lx), "rx": _clip(rx), "ry": cmd.ry, "roll": cmd.roll}
        why += sent_axes_problem(rec, req)
        asked = any(abs(v) > 1e-9 for v in req.values()) or cmd.gear_field is not None or cmd.restore_gear is not None
        if asked:
            why += [str(c) for c in frame.clamps]
        a["dispatches"] += 1
        if why:
            a["bad"] += 1
            a["clamps"] += [w for w in why if w not in a["clamps"]][: max(0, 32 - len(a["clamps"]))]

    def _gear_probe_tick_problem(self, cmd: Command, frame: Frame, client: Any, stale: bool) -> str:
        """Per tick, for a frame carrying a gear-probe field: why the field must be dropped ("" = it may go out)."""
        if self._physical():
            from beni_droid.plant_id import GEAR_PROBE_PHYSICAL_DISABLED

            return GEAR_PROBE_PHYSICAL_DISABLED
        if stale:
            return f"deadman (no fresh probe frame for > {self.deadman_s:.2f} s)"
        if not frame.is_neutral:
            return "sticks not neutral"
        if cmd.lease.owner != PLANT or not cmd.lease.exclusive:
            return "not the exclusive plant lease"
        try:
            from nebi.types import RobotPostureState

            state = getattr(getattr(client, "telemetry", None), "robot_state", None)
            if state is None or int(state) != int(RobotPostureState.BALANCING):
                return f"robot not BALANCING (robot_state={state})"
            stale_tel = str(self._telemetry_problem() or "")
        except Exception as exc:  # fail closed
            return f"robot state unreadable ({exc!r})"
        return f"telemetry: {stale_tel}" if stale_tel else ""

    def hold(self, lease: Lease | None, *, source: str = "") -> bool:
        """Command zero motion but keep the lease (hard stop of this producer's motion)."""
        if lease is None:
            return False
        with self._lock:
            if self.lease_problem(lease):
                return False
            self._v = self._w = 0.0
        return self._submit(Command(mode="sticks", lease=lease, ts=self.clock(), source=source or lease.owner))

    def _conn_key(self) -> tuple[Any, ...] | None:
        """Lock held. (connection generation, endpoint identity and generation, client) the operator height belongs
        to; None when unreadable (never "unchanged")."""
        try:
            return (int(self._conn_gen()), self._endpoint_key(), id(getattr(self.link, "client", None)))
        except Exception:
            return None

    def _base(self) -> float:
        """Lock held. The OPERATOR height while its connection is current, else DEFAULT_BODY_HEIGHT."""
        op = self._operator
        if op is not None and op[1] == self._conn_key():
            return op[0]
        return DEFAULT_BODY_HEIGHT

    def _stance(self, delivered: float | None) -> float:
        """Lock held. THE body height of a frame, pure (no state changes). `delivered` = the height last delivered on
        the endpoint generation the frame goes out on (None: nothing yet).

            tilted                                   -> delivered, else DEFAULT_BODY_HEIGHT (never actuate a new height)
            TEMPORARY h whose lease validly holds    -> h (max(h, base) for a floor height: reverse lift, climb assist)
            OPERATOR h of the current connection     -> h
            otherwise                                -> DEFAULT_BODY_HEIGHT

        So a temporary height ends with its lease (release, task end, STOP, preemption, revocation, stall, reconnect)
        whoever cleans up, and every new connection or endpoint generation starts at DEFAULT_BODY_HEIGHT.

        Tilt is sampled exactly ONCE, last, as the override of the untilted candidate (the holder check leaves tilt
        out): two samples could see the interlock engage in between and send the base height while tilted."""
        base = self._base()
        tmp = self._temp
        height = base
        if tmp is not None and self._holder is tmp[0] and not self.lease_problem(tmp[0], check_tilt=False):
            height = max(tmp[1], base) if tmp[2] else tmp[1]
        if self._tilt():
            return DEFAULT_BODY_HEIGHT if delivered is None else delivered
        return height

    def _delivered(self, client: Any) -> float | None:
        fn = getattr(self.sink, "delivered_height", None)
        try:
            return fn(client) if callable(fn) else None
        except Exception:
            return None

    def stance_height(self, delivered: float | None) -> float:
        """`_stance` at the sink's final send boundary (owner mode: after the send gate)."""
        with self._lock:
            return self._stance(delivered)

    def base_height(self) -> float:
        """Read-only: the OPERATOR height of the current connection, else DEFAULT_BODY_HEIGHT (display only; a
        producer ends its own raise with `clear_height`)."""
        with self._lock:
            return self._base()

    def set_height(self, height: float, *, lease: Lease | None, persist: bool = False, floor_base: bool = False) -> bool:
        """TEMPORARY body height under `lease` (needs a valid lease; the deadman does not reset it): it goes out while
        `lease` validly holds motion and ends with it, or with `clear_height(lease)`. `floor_base=True` (reverse lift,
        climb assist) never lowers the stance below the operator height. `persist=True` is `set_operator_height`
        behind a valid lease (explicit user requests only)."""
        h = max(0.0, min(1.0, _finite(height, DEFAULT_BODY_HEIGHT)))
        with self._lock:
            if self.lease_problem(lease):
                return False
            if persist:
                return self.set_operator_height(h)
            self._temp = (lease, h, bool(floor_base))
        self._ensure()
        return True

    def clear_height(self, lease: Lease | None) -> bool:
        """End `lease`'s own TEMPORARY height early (a producer's cleanup; a lease reused across legs keeps its raise
        until this or its end). True if it had one."""
        with self._lock:
            if lease is None or self._temp is None or self._temp[0] is not lease:
                return False
            self._temp = None
        self._ensure()
        return True

    def set_operator_height(self, height: float) -> bool:
        """OPERATOR body height: an explicit user request (brain `height` command, trackpad `h`, WS joystick
        `height`). No lease: it is recorded for the current connection and goes out whenever no temporary height
        holds, until the next operator height or a new connection or endpoint generation. Refused while a plant lease
        holds motion, while tilted (never actuated later), or without a live connection: `link.connected` must read
        true (a client object retained while the link is down is not one; unreadable counts as down)."""
        h = max(0.0, min(1.0, _finite(height, DEFAULT_BODY_HEIGHT)))
        with self._lock:
            try:
                connected = bool(self.link.connected)
            except Exception:
                connected = False
            holder = self._current_holder()
            key = self._conn_key()
            if (not connected or (holder is not None and holder.owner == PLANT) or self._tilt() or key is None
                    or getattr(self.link, "client", None) is None):
                return False
            self._operator = (h, key)
        self._ensure()
        return True

    def stance_heights(self) -> tuple[float | None, float | None]:
        """Read-only: `(commanded, delivered)` body height. `commanded` is the height function's current value (what
        the next frame carries); `delivered` is the height last delivered on the current endpoint generation (owner
        mode: `ep.wire_height`; None = nothing delivered on it yet, e.g. right after a reconnect)."""
        with self._lock:
            client = getattr(self.link, "client", None) if getattr(self.link, "connected", True) else None
            delivered = None if client is None else self._delivered(client)
            return self._stance(delivered), delivered

    def _set_bits(self, bits: dict[str, Any], *, lease: Lease | None, conn_gen: int | None = None) -> tuple[int, dict[str, Any]] | None:
        """Gear/nav bits need the current lease (`lease=None` + `conn_gen` = connection-startup defaults, only on that
        connection and while nobody holds motion). Returns (new epoch, the bits it replaced) or None if refused."""
        with self._lock:
            if lease is not None:
                if self.lease_problem(lease):
                    return None
                if lease.owner == PLANT and self._physical():  # a plant run's bits 54-57 are fixed (`_plant_pin`)
                    return None
            elif conn_gen is None or self._holder is not None or int(self._conn_gen()) != int(conn_gen):
                return None
            previous = {k: self._gear_bits.get(k, _UNSET) for k in bits}
            self._gear_bits.update(bits)
            self._gear_epoch += 1
            if lease is not None:
                lease.gear_epoch = self._gear_epoch
            epoch = self._gear_epoch
        self._ensure()
        return epoch, previous

    def _token(self, value: int, res: tuple[int, dict[str, Any]], lease: Lease | None, conn_gen: int | None) -> GearToken:
        epoch, previous = res
        owner = lease.owner if lease is not None else "startup"
        cg = lease.conn_gen if lease is not None else int(conn_gen or 0)
        return GearToken(value, owner=owner, lease=lease, conn_gen=cg, epoch=epoch, previous=previous)

    def set_gear(self, gear: Any, *, lease: Lease | None = None, conn_gen: int | None = None) -> GearToken | None:
        """Speed gear: a `GearToken` (== the wire value) or None if refused. Physical robot: beni-droid's bits 54-55
        encoding, except SPORT, which would put FOLD (2) on the posture bits and is held at STANDARD. Simulator:
        nebi's SpeedGear field. Undo it with `restore_bits(token)`."""
        from nebi.types import SpeedGear

        from beni_droid.plant_id import posture_is_safe
        from beni_droid.sdk_protocol import speed_gear_bits

        physical = self._physical()
        bits, wire = speed_gear_bits(gear, is_physical=physical)
        if physical and not posture_is_safe(bits.get("posture")):
            logger.warning("gear %r would set bits 54-55 to %r (FOLD) on the physical robot: holding STANDARD", gear, bits.get("posture"))
            bits, wire = speed_gear_bits(SpeedGear.STANDARD, is_physical=True)
        res = self._set_bits(bits, lease=lease, conn_gen=conn_gen)
        return None if res is None else self._token(wire, res, lease, conn_gen)

    @property
    def gear_bits(self) -> dict[str, Any]:
        """Gear/nav joystick fields MotionCore is holding (applied on the next written frame)."""
        with self._lock:
            return dict(self._gear_bits)

    def set_nav_flag(self, nav_flag: Any, *, lease: Lease | None = None, conn_gen: int | None = None) -> GearToken | None:
        """Firmware nav_flag on bits 56-57 (physical robot only): a `GearToken` (== the flag value) or None if
        refused. In the simulator there is no nav flag: a token that changes nothing."""
        from beni_droid.sdk_protocol import nav_flag_bits

        bits, flag = nav_flag_bits(nav_flag, is_physical=self._physical())
        if not bits:
            with self._lock:
                return GearToken(flag, owner=lease.owner if lease else "startup", lease=lease, conn_gen=-1, epoch=-1, previous={})
        res = self._set_bits(bits, lease=lease, conn_gen=conn_gen)
        return None if res is None else self._token(flag, res, lease, conn_gen)

    def restore_bits(self, token: GearToken | None, *, to: dict[str, Any] | None = None) -> bool:
        """Compare-and-swap undo of a gear/nav change: puts back `to` (default: the bits `token` replaced) only if
        nobody changed the bits since `token` (same epoch), on the same connection, and nobody but the token's own
        lease holds motion. A superseded token fails and changes nothing."""
        if token is None or token.epoch < 0:
            return token is not None
        with self._lock:
            if self._gear_epoch != token.epoch or int(self._conn_gen()) != token.conn_gen:
                return False
            if self._holder is not None and self._holder is not token.lease:
                return False
            for k, v in (token.previous if to is None else to).items():
                if v is _UNSET:
                    self._gear_bits.pop(k, None)
                else:
                    self._gear_bits[k] = v
            self._gear_epoch += 1
        self._ensure()
        return True

    def _waiter(self, seq: int) -> asyncio.Future[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._waiters.append((seq, loop, fut))
        return fut

    async def restore_gear(self, restore: tuple[Any, Any], *, lease: Lease, timeout: float = 0.5) -> dict[str, Any]:
        """Simulator gear probe: one neutral restore-only frame putting its saved (posture, speed_gear) back. Exactly a
        `gear_field` frame's admission (`gear_probe_refusal`: never on the physical robot, only under the CURRENT,
        valid, exclusive plant lease), tick guard and dispatch fence; a released or revoked lease is refused."""
        return await self.submit_sticks(lease=lease, restore_gear=restore, timeout=timeout)

    async def submit_sticks(self, *, timeout: float = 0.5, **kw: Any) -> dict[str, Any]:
        """`set_sticks` and wait until the thread has written that frame; returns its effective record."""
        lease = kw["lease"]
        if kw.get("gear_field") is not None or kw.get("restore_gear") is not None:
            why = self.gear_probe_refusal(lease, kw.get("gear_field"), axes=tuple(kw.get(k) or 0.0 for k in ("ly", "lx", "rx", "ry", "roll", "turn")),
                                          allow_posture_transition=bool(kw.get("allow_posture_transition")),
                                          restore_gear=kw.get("restore_gear"))
            if why:
                return {"delivered": False, "seq": None, "error": f"gear probe: {why}", "refused": True}
        with self._lock:
            if not self.set_sticks(**kw):
                return {"delivered": False, "seq": None, "error": f"lease: {self.lease_problem(lease)}"}
            fut = self._waiter(self._seq)
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
        except TimeoutError:
            return {"delivered": False, "seq": None, "error": "frame not written in time"}

    def _wait(self, pred: Callable[[], bool], timeout: float) -> bool:
        if self.on_motor_thread():  # cannot block the loop that has to do the work: run the tick inline
            self._step()
            return pred()
        self._ensure()
        deadline = time.monotonic() + timeout
        with self._cond:
            while not pred():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(rem)
        return True

    def flush(self, timeout: float = 0.5) -> bool:
        """Block until the thread has processed every command submitted so far (tests, shutdown)."""
        target = self._seq
        return self._wait(lambda: self._processed_seq >= target and self._last_step_t is not None, timeout)

    def wait_ticks(self, n: int = 2, timeout: float = 0.2) -> bool:
        """Block until the thread has completed `n` more ticks (whatever the current command is)."""
        target = self._steps + n
        return self._wait(lambda: self._steps >= target, timeout)

    def neutral_confirmed(self) -> bool:
        with self._lock:
            return self._neutral_confirmed_seq >= self._seq

    def stop_now(self, reason: str = "stop", *, timeout: float = 0.1) -> bool:
        """Revoke everything and wait until the transport has confirmed a neutral frame sent after the revoke.
        False if no neutral could be confirmed in time (the thread keeps re-sending neutral every tick)."""
        self.revoke_all(reason)
        target = self._seq
        return self._wait(lambda: self._neutral_confirmed_seq >= target, timeout)

    async def confirm_stop(self, reason: str, *, timeout: float = 0.15) -> bool:
        """`stop_now` for the event loop: revoke, then await a confirmed neutral without blocking the loop."""
        self.revoke_all(reason)
        target = self._seq
        deadline = time.monotonic() + timeout
        while self._neutral_confirmed_seq < target:
            if time.monotonic() >= deadline:
                logger.warning("STOP: no confirmed neutral frame within %.0f ms (%s)", timeout * 1000, reason)
                return False
            await asyncio.sleep(0.005)
        return True

    async def emergency_stop(self) -> bool:
        """E-STOP: revoke every lease, confirm a neutral frame, then nebi's estop edge (bit 58 toggle: a level bit
        that reaches the wire through the motor tick). True if the neutral was confirmed."""
        confirmed = await self.confirm_stop("E-STOP")
        client = getattr(self.link, "client", None)
        if client is not None and hasattr(client.motion, "emergency_stop"):
            await client.motion.emergency_stop()
        return confirmed

    async def stunt(self, lease: Lease, kind: str, *, direction: Any = None, long_jump: bool = False, timeout: float = 1.0) -> bool:
        """Jump / flip / turn-around pulses (official SDK hold frames), built and sent by the MotionCore thread.

        Refused unless the lease is valid; a long jump (forward travel) must also pass the people rule and the
        geofence. The thread first sends (and confirms) a neutral frame, then the trigger frames with zero axes;
        STOP, tilt, revocation or a reconnect cancels the remaining frames. True once every frame was delivered.
        """
        from beni_droid.sdk_protocol import SDK_FLIP_HOLD_FRAMES, SDK_JUMP_HOLD_FRAMES

        self.last_refusal = ""
        if self.lease_problem(lease):
            self.last_refusal = f"lease: {self.lease_problem(lease)}"
            return False
        if kind == "jump" and long_jump:
            why = self._translation_veto(1.0, lease)
            if why:
                self.last_refusal = why
                return False
        client = getattr(self.link, "client", None)
        motion = getattr(client, "motion", None)
        if motion is None:
            self.last_refusal = "not connected"
            return False
        from nebi.types import StuntDirection

        if kind == "jump":
            fields: tuple[tuple[str, Any], ...] = (("jump_trigger", True), ("stunt", StuntDirection.NONE), ("turn_around", bool(long_jump)))
            frames = SDK_JUMP_HOLD_FRAMES
        elif kind == "flip":
            fields = (("stunt", StuntDirection(int(direction))), ("jump_trigger", False), ("turn_around", False))
            frames = SDK_FLIP_HOLD_FRAMES
        elif kind == "turn_around":
            fields, frames = (("turn_around", True),), 5
        else:
            raise ValueError(f"unknown stunt {kind!r}")
        if not NebiSink.owner_mode(motion):  # test doubles: their own pulse API, still behind the lease
            if not self.hold(lease, source=f"stunt:{kind}"):
                return False
            if kind == "jump":
                await motion.jump()
            elif kind == "flip":
                await motion.flip(StuntDirection(int(direction)))
            else:
                await motion.turn_around()
            return self.lease_valid(lease)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        with self._lock:
            if self.lease_problem(lease):
                return False
            self._cancel_pulse(False)
            self._cancel_posture("superseded by a stunt")
            self._v = self._w = 0.0
            self._seq += 1
            self._cmd = Command(mode="sticks", lease=lease, ts=self.clock(), source=f"stunt:{kind}", seq=self._seq)
            self._pulse = _Pulse(lease=lease, kind=kind, fields=fields, frames=int(frames), loop=loop, fut=fut,
                                 long_jump=bool(kind == "jump" and long_jump))
        self._ensure()
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
        except TimeoutError:
            with self._lock:
                if self._pulse is not None and self._pulse.fut is fut:
                    self._cancel_pulse(False)
            return False

    # ---- the tick --------------------------------------------------------------------------------------

    def _physical(self) -> bool:
        try:
            return bool(self._is_physical())
        except Exception:
            return True

    def current_plant(self) -> SurfacePlant:
        """The surface plant the next frame will use."""
        return self._select_plant()

    def _select_plant(self) -> SurfacePlant:
        try:
            label, tier = self._surface()
        except Exception:
            label, tier = "", 0
        sim = getattr(self.link, "simulator", None) is not None or getattr(self.link, "active_flow", "") == "simulator"
        return self.plant.select(label, gait_tier=int(tier or 0), simulator=bool(sim and not self._physical()))

    def _read_targets(self) -> tuple[list[Any], bool]:
        try:
            return list(self._targets() or []), True
        except Exception:
            return [], False

    def situational_cap(self, targets: Any = None) -> float:
        """CLEAR cap, or the PEOPLE cap with anyone detected within `people_near_m` (unknown distance counts)."""
        if targets is None:
            targets, ok = self._read_targets()
            if not ok:
                return self.people_speed_cap_mps
        near = close_person_distances(targets, hold_m=self.people_near_m, unknown_is_close=True)
        return self.people_speed_cap_mps if near else self.speed_cap_mps

    def _bound_target_problem(self, target_id: Any, identity: str | None, targets: list[Any], max_age_s: float) -> str:
        """Why a lease bound to one person (come-here, follow) may not use its exemption this tick: that target must be
        in view now, observed at most `max_age_s` ago, and (when the detection reports one) still the same identity."""
        try:
            age = float(self._targets_age())
        except Exception:
            age = math.inf
        if not math.isfinite(age) or age > max_age_s:
            return f"target observation stale ({age:.2f} s > {max_age_s:.1f} s)"
        match = [t for t in targets if target_id_of(t) == target_id and _tget(t, "label") == "person"]
        if not match:
            return f"target {target_id!r} not in view"
        want = str(identity or "").strip().lower()
        have = str(_tget(match[0], "known_identity") or "").strip().lower()
        if want and have and have != want:
            return f"target identity changed ({have!r} is not {want!r})"
        return ""

    def _approach_problem(self, lease: Lease, targets: list[Any]) -> str:
        """Why a come-here lease may not use its exemption this tick (`_bound_target_problem`, APPROACH_MAX_AGE_S)."""
        return self._bound_target_problem(lease.approach_target, lease.approach_identity, targets, APPROACH_MAX_AGE_S)

    def _follow_problem(self, lease: Lease, targets: list[Any]) -> str:
        """Why a follow command may not move at all this tick (the WHOLE frame goes neutral, both axes): no bound
        target, `_follow_target_problem` now, or a latched loss not yet re-armed (`Lease.follow_lost`)."""
        if lease.follow_target is None:
            return "no bound follow target"
        why = self._follow_target_problem(lease, targets)
        if why:
            return why
        if lease.follow_lost:
            return f"target lost ({lease.follow_lost}); neutral until re-armed on post-loss visual identity"
        return ""

    def _follow_target_problem(self, lease: Lease, targets: list[Any]) -> str:
        """Why the followed person is unusable right now: `_bound_target_problem` (FOLLOW_MAX_AGE_S), the followed id
        not reported exactly once, or its bearing unknown (without a bearing neither the turn nor the cone relief means
        anything)."""
        why = self._bound_target_problem(lease.follow_target, lease.follow_identity, targets, FOLLOW_MAX_AGE_S)
        if why:
            return why
        mine = [t for t in targets if target_id_of(t) == lease.follow_target and _tget(t, "label") == "person"]
        if len(mine) != 1:
            return f"target {lease.follow_target!r} reported {len(mine)} times"
        if person_bearing_deg(mine[0]) is None:
            return f"target {lease.follow_target!r} bearing unknown"
        return ""

    @staticmethod
    def _latch_follow_loss(lease: Lease, why: str) -> None:
        """Latch a loss of the followed person on its lease (the tick, under `_lock`): every later follow frame stays
        neutral, even once the same id is back, until `rearm_follow`."""
        lease.follow_lost = why or "target lost"
        lease.follow_lost_at = time.monotonic()

    def rearm_follow(self, lease: Lease | None, *, evidence_at: Any) -> str:
        """Clear a latched follow loss ("" = armed, else why not). Only the follow runner calls this, once it has
        confirmed fresh independent visual identity of the SAME target: `evidence_at` is that observation's
        time.monotonic() and must be later than the latest tick that saw the target lost. The next tick re-checks the
        target itself (a loss since then latches again)."""
        with self._lock:
            if lease is None or not lease.valid or lease.follow_target is None:
                return "no valid follow lease"
            if not lease.follow_lost:
                return ""
            try:
                ev_t = float(evidence_at)
            except (TypeError, ValueError):
                return "visual evidence undated"
            if not math.isfinite(ev_t) or ev_t <= lease.follow_lost_at:
                return "visual evidence does not post-date the latest loss"
            lease.follow_lost = ""
            return ""

    @staticmethod
    def _dual_binding_problem(lease: Lease | None) -> str:
        """A lease may carry a come-here target or a follow target, never both."""
        if lease is not None and lease.follow_target is not None and lease.approach_target is not None:
            return "lease carries both a follow and a come-here target"
        return ""

    def _follow_veto(self, direction: float, lease: Lease, targets: list[Any]) -> str:
        """The people rule for a follow lease's own follow commands: relief from the TRAVEL CONE only, only for the
        followed target, only while it is fresh, the same identity and of known bearing. Reverse is never exempt; the
        PERSON_HOLD_DISTANCE_M all-round hold counts EVERY person, the followed one included (unknown distance =
        close). Records what it saw in `follow_check` (flight-log evidence of the tick that decided)."""
        check: dict[str, Any] = {"target": lease.follow_target, "direction": 1 if direction > 0 else -1}
        self.follow_check = check
        try:
            check["age_s"] = round(float(self._targets_age()), 3)
        except Exception:
            check["age_s"] = None
        mine = [t for t in targets if target_id_of(t) == lease.follow_target and _tget(t, "label") == "person"]
        if mine:
            check["distance_m"] = _tget(mine[0], "distance_m")
            check["cx"] = _tget(mine[0], "cx")
            check["box_h"] = _tget(mine[0], "height")
        check["people"] = sum(1 for t in targets if _tget(t, "label") == "person")
        if direction < 0:
            check["verdict"] = "follow: reverse is never exempt"
            return check["verdict"]
        why = self._follow_problem(lease, targets)
        if why:
            check["verdict"] = f"follow: {why}"
            return check["verdict"]
        targets = follow_gate_targets(targets)  # invalid box geometry = unknown distance, for EVERY person
        close = close_person_distances(targets, unknown_is_close=True)  # everyone, the followed person too
        if close:
            check["verdict"] = f"people: person within {PERSON_HOLD_DISTANCE_M:.2f} m ({min(close):.2f} m; 0 = distance unknown or box invalid)"
            return check["verdict"]
        others = [t for t in targets if not (target_id_of(t) == lease.follow_target and person_bearing_deg(t) is not None)]
        why = people_in_travel_cone(others, direction)
        if why:
            check["verdict"] = f"people: {why}"
            return check["verdict"]
        why = self._geofence_veto(direction)
        check["verdict"] = why or "ok"
        return why

    def _translation_veto(self, direction: float, lease: Lease | None, source: str = "") -> str:
        """People rule (strict; manual drive exempt; a come-here lease exempt only for its target, only for its own
        approach commands, only while that target is fresh; a follow lease exempt only from the travel cone, only for
        its target, only for its own follow commands: `_follow_veto`) + geofence."""
        if lease is None or lease.owner != MANUAL:
            dual = self._dual_binding_problem(lease)
            if dual:
                return f"people: {dual}"
            targets, ok = self._read_targets()
            if not ok:
                return "people check failed (targets unreadable)"
            if source == FOLLOW_SOURCE:  # never ordinary drive: a follow command needs its bound follow lease
                if lease is None or lease.follow_target is None:
                    return "follow: no bound follow target"
                return self._follow_veto(direction, lease, targets)
            if lease is not None and lease.approach_target is not None and source == APPROACH_SOURCE:
                why = self._approach_problem(lease, targets)
                if why:
                    return f"come-here: {why}"
                targets = [t for t in targets if target_id_of(t) != lease.approach_target]
            why = people_translation_veto(targets, direction)
            if why:
                return f"people: {why}"
        return self._geofence_veto(direction)

    def _geofence_veto(self, direction: float, *, heading_offset_deg: float | None = None) -> str:
        """Project GEOFENCE_LOOKAHEAD_M along the heading. With the fence enabled, an unknown pose/room or a
        missing check fails closed; with it disabled the check (if any) still runs on a localized pose."""
        try:
            enabled = bool(self._geofence_enabled())
        except Exception:
            enabled = True
        if self._geofence is None or self._pose is None:
            return "geofence: active but no pose/geofence check available" if enabled else ""
        try:
            x, y, yaw, localized, room = self._pose()
        except Exception:
            return "geofence: pose unreadable" if enabled else ""
        if not localized:
            return "geofence: active but no localized pose" if enabled else ""
        if str(room or "").strip().lower() in UNKNOWN_ROOMS and enabled:
            return f"geofence: active but current room unknown ({room!r})"
        if heading_offset_deg is not None:  # simulator translation vector (offset from the body heading, CCW +)
            heading, step = yaw + heading_offset_deg, GEOFENCE_LOOKAHEAD_M
        else:
            heading, step = yaw, GEOFENCE_LOOKAHEAD_M * (1.0 if direction > 0 else -1.0)
        px, py = x + math.cos(math.radians(heading)) * step, y + math.sin(math.radians(heading)) * step
        try:
            ok, why = self._geofence(px, py, str(room or ""))
        except Exception as exc:
            return f"geofence: check failed ({exc!r})"
        return "" if ok else f"geofence: {why}"

    def _turn_axes(self, turn: float) -> tuple[float, float]:
        """(lx, rx) for a turn stick: physical LZ110 steers on lx (rx=0), the simulator on rx."""
        return (turn, 0.0) if self._physical() else (0.0, turn)

    def _fence(self, cmd: Command | None, client: Any) -> str:
        """Dispatch-time fence for a non-neutral frame: the lease still valid and the connection unchanged."""
        if cmd is None:
            return "no command"
        why = self.lease_problem(cmd.lease)
        if why:
            return why
        if getattr(self.link, "client", None) is not client:
            return "robot connection replaced"
        return ""

    def step(self, now: float | None = None) -> Frame:
        """Compute, fence and send one frame. Always runs on the motor thread: a call from another thread (tests) is
        marshalled onto the motor loop and waits for it."""
        if not self.on_motor_thread():
            loop = self.motor_loop()
            if loop is not None and not self.on_motor_thread():
                fut: concurrent.futures.Future[Frame] = concurrent.futures.Future()

                def _run() -> None:
                    try:
                        fut.set_result(self._step(now))
                    except BaseException as exc:  # surfaced to the caller
                        fut.set_exception(exc)

                loop.call_soon_threadsafe(_run)
                return fut.result(timeout=5.0)
        return self._step(now)

    def _step(self, now: float | None = None) -> Frame:
        gap = self._stall_expired()
        if gap:  # revoke before computing, so the frame itself is neutral (the send gate re-checks at the boundary)
            self._stall_revoke(gap)
        return self._step_inner(now)

    def _step_inner(self, now: float | None = None) -> Frame:
        t = self.clock() if now is None else float(now)
        with self._lock:
            dt = self.period if self._last_step_t is None else max(0.0, min(0.2, t - self._last_step_t))
            self._last_step_t = t
            self.follow_check = None  # set again only by this tick's own follow people check
            seq = self._seq
            clamps: list[str] = []
            client = getattr(self.link, "client", None) if getattr(self.link, "connected", True) else None
            if self._tilt():
                if self._holder is not None:
                    self._drop_holder(self._holder, "tilt/pickup interlock")
                self._cmd = None
                self._cancel_pulse(False)
                self._cancel_posture("tilt/pickup interlock")
                clamps.append("tilt/pickup interlock")
                seq = self._seq
            cmd = self._cmd
            if cmd is not None and self.lease_problem(cmd.lease):
                why = self.lease_problem(cmd.lease)
                self._drop_holder(cmd.lease, why)
                clamps.append(f"lease: {why}")
                cmd = None
                seq = self._seq
            targets, targets_ok = self._read_targets()
            cap = self.situational_cap(targets if targets_ok else None)
            pulse = self._pulse
            posture = self._posture if cmd is not None and self._posture is not None and self._posture.lease is cmd.lease else None
            if cmd is None:
                self._v = self._w = 0.0
                frame = Frame(t=t, clamps=tuple(clamps), seq=seq, mode="idle")
            else:
                stale = (t - cmd.ts) > self.deadman_s
                if stale and pulse is None and posture is None:
                    clamps.append("deadman")
                plant = self._select_plant()
                if cmd.lease.speed_cap_mps is not None:
                    cap = min(cap, cmd.lease.speed_cap_mps)
                if cmd.source == FOLLOW_SOURCE:
                    cap = min(cap, FOLLOW_SPEED_CAP_MPS)
                ap = (self._approach_problem(cmd.lease, targets) if targets_ok else "targets unreadable") \
                    if cmd.source == APPROACH_SOURCE and cmd.lease.approach_target is not None else ""
                fp = ""
                if cmd.source == FOLLOW_SOURCE:  # no binding, stale, missing, changed, unknown bearing, latched loss
                    if cmd.lease.follow_target is None:
                        fp = "no bound follow target"
                    else:
                        lost = self._follow_target_problem(cmd.lease, targets) if targets_ok else "targets unreadable"
                        if lost:  # latched: neutral from now on until the runner re-arms it on post-loss identity
                            self._latch_follow_loss(cmd.lease, lost)
                        fp = self._follow_problem(cmd.lease, targets) if targets_ok else "targets unreadable"
                dual = self._dual_binding_problem(cmd.lease)
                if dual or fp:  # refused binding, or the followed person went stale, missing or changed: no motion at all
                    clamps.append(f"people: {dual}" if dual else f"follow: {fp}")
                    self._v = self._w = 0.0
                    frame = Frame(t=t, mode="target", source=cmd.source, lease=cmd.lease.describe(), surface=plant.name, clamps=tuple(clamps))
                elif ap:  # the approached person went stale, missing or changed: no motion at all this tick
                    clamps.append(f"come-here: {ap}")
                    self._v = self._w = 0.0
                    frame = Frame(t=t, mode="target", source=cmd.source, lease=cmd.lease.describe(), surface=plant.name, clamps=tuple(clamps))
                elif cmd.mode == "target":
                    frame = self._shape_target(t, dt, cmd, plant, cap, stale, clamps)
                else:
                    frame = self._shape_sticks(t, cmd, plant, cap, stale, clamps)
                frame = replace(frame, seq=seq, force_safe_posture=cmd.lease.owner == PLANT)
                if frame.gear_field is not None or frame.restore_gear is not None:
                    gp = self._gear_probe_tick_problem(cmd, frame, client, stale)
                    if gp:  # MotionCore's own gear bits go out instead; the probe sees the mismatch and this name
                        frame = replace(frame, gear_field=None, restore_gear=None, clamps=(*frame.clamps, f"gear probe field dropped: {gp}"))
                if pulse is not None and pulse.lease is cmd.lease:
                    why = self._translation_veto(1.0, cmd.lease) if pulse.long_jump and pulse.phase == "fire" else ""
                    if why:  # a long jump travels forward: people and geofence re-checked before EVERY trigger frame
                        self.last_refusal = why
                        self._cancel_pulse(False)
                        pulse = None
                        clamps.append(f"long jump aborted: {why}")
                        frame = replace(frame, ly=0.0, lx=0.0, rx=0.0, ry=0.0, roll=0.0, mode="pulse", clamps=tuple(clamps))
                    else:
                        frame = replace(frame, ly=0.0, lx=0.0, rx=0.0, ry=0.0, roll=0.0, mode="pulse",
                                        triggers=pulse.fields if pulse.phase == "fire" else ())
                if posture is not None and not self._stall_neutral:  # starts once a neutral was delivered
                    ep = self._active_endpoint()
                    if ep is None:
                        self._cancel_posture("no motor-owned UCP endpoint")
                    else:
                        if posture.steps is None:  # built from the latch the robot last RECEIVED
                            posture.steps = self._posture_steps(posture.kind, posture.rearm, int(ep.wire_latch))
                        frame = replace(frame, ly=0.0, lx=0.0, rx=0.0, ry=0.0, roll=0.0, mode="posture", latch=posture.steps[0][0])
            self.last_cap_mps = cap
            if self._pre_dispatch is not None:
                self._pre_dispatch(self)
            if not frame.is_neutral or frame.gear_field is not None or frame.restore_gear is not None or frame.latch is not None:
                why = self._fence(cmd, client)
                if why:
                    if cmd is not None:
                        self._drop_holder(cmd.lease, why)
                    self._cmd = None
                    self._cancel_pulse(False)
                    self._cancel_posture(f"fence: {why}")
                    frame = Frame(t=t, clamps=(*frame.clamps, f"fence: {why}"), seq=self._seq, mode="idle")
                    seq = self._seq
            # Every frame carries the height function, evaluated ONCE at dispatch. Owner mode: the sink evaluates it
            # after its send gate and returns that value (`rec["stance"]`), which this frame then reports; call mode
            # (test doubles): here.
            evaluates = getattr(self.sink, "evaluates_stance", None)
            sink_stance = bool(evaluates(client)) if callable(evaluates) else False
            if not sink_stance:
                frame = replace(frame, height=self._stance(self._delivered(client)))
            physical = self._physical()
            pin = None
            if physical and self._holder is not None and self._holder.owner == PLANT:
                pin, why = self._plant_pin()  # every frame under the plant lease: MotionCore's own bits 54-57
                if why:  # unreachable (acquire and _set_bits refuse it); fail closed: no plant lease without them
                    self._drop_holder(self._holder, f"plant bits: {why}")
                    self._cancel_posture(f"plant bits: {why}")
                    frame = Frame(t=t, height=None if sink_stance else self._stance(self._delivered(client)),
                                  clamps=(*frame.clamps, f"plant bits: {why}"), seq=self._seq, mode="idle")
            try:
                rec = self.sink.write(frame, client=client, physical=physical, gear_bits=dict(self._gear_bits), pin=pin)
            except Exception as exc:  # the sink must never kill the thread
                rec = {"t": t, "delivered": False, "seq": None, "error": repr(exc)[:160]}
            if sink_stance:
                # Report the height that went out (or would have): the sink's own evaluation. Nothing was sent if it
                # has none (no endpoint, a failing sink); the report then evaluates it for display only.
                sent = (rec or {}).get("stance")
                frame = replace(frame, height=sent if sent is not None else self._stance(self._delivered(client)))
            if rec and frame.clamps:
                rec["clamps"] = list(frame.clamps)
            if cmd is not None and cmd.lease.owner == PLANT:
                self._audit_dispatch(cmd, frame, rec)
            if pin is not None and self._holder is not None and any(str(n).startswith(PIN_LATCH_HOLD) for n in (rec or {}).get("gear_clamps") or []):
                # The latch held bits 54-55 at HOLD (it must) instead of the pinned bits: this frame was audited bad
                # above, and no plant frame may follow it (admission refuses this state: `plant_bits_problem`).
                self._drop_holder(self._holder, f"plant bits: {PIN_LATCH_HOLD}")
            delivered = bool(rec.get("delivered")) if rec else bool(getattr(self.sink, "last_ok", False))
            if frame.is_neutral and delivered and seq > self._neutral_confirmed_seq:
                self._neutral_confirmed_seq = seq
                self.neutral_confirm_sn = rec.get("sn") if rec else None  # the wire sn of the confirming datagram
            as_computed = delivered and not (rec or {}).get("gated")  # the send gate did not replace the frame
            po = self._posture
            if po is not None and frame.latch is not None and cmd is not None and po.lease is cmd.lease and po.steps:
                if not as_computed:  # never retried: the latch stays at the last value confirmed on the wire
                    self._posture = None
                    po.finish("unconfirmed", str((rec or {}).get("gated") or (rec or {}).get("error") or "send not confirmed"),
                              self.wire_latch())
                else:
                    po.steps[0][1] -= 1
                    if po.steps[0][1] <= 0:
                        po.steps.pop(0)
                    if not po.steps:
                        self._posture = None
                        po.finish("ok", "", self.wire_latch())
            p = self._pulse
            if p is not None and as_computed and cmd is not None and p.lease is cmd.lease:
                if p.phase == "neutral" and frame.is_neutral:
                    p.phase = "fire"
                elif p.phase == "fire" and frame.triggers:
                    p.sent += 1
                    if p.sent >= p.frames:
                        self._pulse = None
                        p.finish(True)
            self.last_frame = frame
            if rec:
                self.last_sent = rec
            self._processed_seq = max(self._processed_seq, seq)
            self._steps += 1
            self._cond.notify_all()
            ready = [w for w in self._waiters if w[0] <= seq]
            self._waiters = [w for w in self._waiters if w[0] > seq]
        for _, loop, fut in ready:
            result = dict(rec or self.last_sent or {"delivered": False})
            try:
                loop.call_soon_threadsafe(lambda f=fut, r=result: f.done() or f.set_result(r))
            except RuntimeError:
                pass
        if self.on_frame is not None:
            try:
                self.on_frame(frame, rec)
            except Exception:
                logger.debug("on_frame callback failed", exc_info=True)
        return frame

    def _outgoing_translation(self, ly: float, cmd: Command, clamps: list[str]) -> float:
        """The people rule and geofence on the stick that actually goes out (after slew and plant inversion)."""
        if abs(ly) < NEUTRAL_EPS:
            return 0.0
        why = self._translation_veto(1.0 if ly > 0 else -1.0, cmd.lease, cmd.source)
        if why:
            clamps.append(why)
            self._v = 0.0  # a safety veto stops translation now, no ramp
            return 0.0
        return ly

    def _sim_translation(self, ly: float, lx: float, plant: SurfacePlant, cap: float, clamps: list[str]) -> tuple[float, float]:
        """Simulator only, a MANUAL stick command with lateral translation (lx is strafe there; the physical robot
        steers on lx; autonomy never strafes). The speed cap applies to the combined translation VECTOR and the
        geofence is projected along it (nebi's simulator: +lx moves toward +y at yaw 0, i.e. +90 deg CCW). Manual
        drive is exempt from the people rule only."""
        vf, vl = plant.predict_v(ly), plant.predict_v(lx)
        speed = math.hypot(vf, vl)
        if speed > cap + 1e-9:
            k = cap / speed
            mf, _ = plant.forward.inverse(abs(vf) * k)
            ml, _ = plant.forward.inverse(abs(vl) * k)
            clamps.append(f"speed cap {cap:.2f} m/s on the translation vector ({speed:.2f} -> {cap:.2f})")
            ly, lx = math.copysign(mf, ly) if mf else 0.0, math.copysign(ml, lx) if ml else 0.0
            vf, vl = plant.predict_v(ly), plant.predict_v(lx)
        if abs(vf) < 1e-9 and abs(vl) < 1e-9:
            return 0.0, 0.0
        why = self._geofence_veto(1.0, heading_offset_deg=math.degrees(math.atan2(vl, vf)))
        if why:
            clamps.append(why)
            return 0.0, 0.0
        return ly, lx

    def _shape_target(self, t: float, dt: float, cmd: Command, plant: SurfacePlant, cap: float, stale: bool, clamps: list[str]) -> Frame:
        tv, tw = (0.0, 0.0) if stale else (cmd.v, cmd.omega)
        if abs(tv) > cap:
            clamps.append(f"speed cap {cap:.2f} m/s")
            tv = math.copysign(cap, tv)
        if abs(self._v) > cap:
            self._v = math.copysign(cap, self._v)  # the cap dropped (someone came near): no lingering overspeed
        if abs(tw) > self.omega_cap_dps:
            clamps.append(f"turn cap {self.omega_cap_dps:.0f} deg/s")
            tw = math.copysign(self.omega_cap_dps, tw)
        self._v = _slew(self._v, tv, ACCEL_MPS2, DECEL_MPS2, dt)
        self._w = _slew(self._w, tw, ALPHA_DPS2, ALPHA_DPS2, dt)
        # Latency compensation: command where the slewed trajectory will be one plant latency from now.
        v_lead = _slew(self._v, tv, ACCEL_MPS2, DECEL_MPS2, plant.latency_ly_s)
        w_lead = _slew(self._w, tw, ALPHA_DPS2, ALPHA_DPS2, plant.latency_turn_s)
        ly, sat_v = plant.ly_for(v_lead)
        ly = self._outgoing_translation(_clip(ly), cmd, clamps)
        rolling = abs(v_lead) >= plant.rolling_v_min and abs(ly) > 0.0
        mag, sat_w = plant.turn_mag_for(w_lead, rolling=rolling)
        turn = -math.copysign(mag, w_lead) * _finite(self._yaw_sign(), 1.0) if mag else 0.0
        lx, rx = self._turn_axes(_clip(turn))
        if sat_v or sat_w:
            clamps.append("plant saturated")
        return Frame(t=t, ly=ly, lx=lx, rx=rx, ry=cmd.ry if not stale else 0.0, roll=cmd.roll if not stale else 0.0,
                     mode="target", source=cmd.source, lease=cmd.lease.describe(), target_v=cmd.v, target_omega=cmd.omega,
                     v_cmd=self._v, omega_cmd=self._w, surface=plant.name, clamps=tuple(clamps), saturated=bool(sat_v or sat_w))

    def _shape_sticks(self, t: float, cmd: Command, plant: SurfacePlant, cap: float, stale: bool, clamps: list[str]) -> Frame:
        self._v = self._w = 0.0
        extra = {"gear_field": cmd.gear_field, "restore_gear": cmd.restore_gear, "allow_posture_transition": cmd.allow_posture_transition}
        if stale:
            return Frame(t=t, mode="sticks", source=cmd.source, lease=cmd.lease.describe(), surface=plant.name, clamps=tuple(clamps), **extra)
        ly, lx, rx = cmd.ly, cmd.lx, cmd.rx
        if cmd.turn is not None:
            tlx, trx = self._turn_axes(cmd.turn)
            lx, rx = lx + tlx, rx + trx
        lx = _clip(lx)
        if not self._physical() and abs(lx) >= NEUTRAL_EPS and cmd.lease.owner != MANUAL:
            clamps.append("sim strafe: lateral translation is manual-only")  # lx is strafe in the simulator
            lx = 0.0
        if not self._physical() and abs(lx) >= NEUTRAL_EPS:
            ly, lx = self._sim_translation(_clip(ly), lx, plant, cap, clamps)
        else:
            pred = plant.predict_v(ly)
            if abs(pred) > cap + 1e-9:
                mag, _ = plant.forward.inverse(cap)
                clamps.append(f"speed cap {cap:.2f} m/s (stick {abs(ly):.2f} -> {mag:.2f})")
                ly = math.copysign(mag, ly)
            ly = self._outgoing_translation(ly, cmd, clamps)
        return Frame(t=t, ly=_clip(ly), lx=_clip(lx), rx=_clip(rx), ry=cmd.ry, roll=cmd.roll, mode="sticks", source=cmd.source,
                     lease=cmd.lease.describe(), target_v=plant.predict_v(cmd.ly), v_cmd=plant.predict_v(ly), surface=plant.name,
                     clamps=tuple(clamps), **extra)

    # ---- introspection -----------------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        with self._lock:
            h = self._current_holder()
            f = self.last_frame
            plant = self._select_plant()
            return {
                "running": self.running,
                "tick_hz": round(1.0 / self.period, 1),
                "tick": self.stats.summary(),
                "transport": self._transport_status(),
                "neutral_confirmed": self._neutral_confirmed_seq >= self._seq,
                "lease": {"owner": h.owner, "label": h.label, "id": h.id, "age_s": round(time.monotonic() - h.acquired_at, 2)} if h else None,
                "last_revoke": self._last_revoke,
                "height": self._height_status(),
                "speed_cap_mps": {"clear": self.speed_cap_mps, "people_near": self.people_speed_cap_mps, "people_near_m": self.people_near_m,
                                  "now": self.last_cap_mps},
                "omega_cap_dps": self.omega_cap_dps,
                "deadman_s": self.deadman_s,
                "surface": plant.name,
                "plant_provisional": plant.provisional,
                "plant_source": self.plant.source,
                "frame": {"mode": f.mode, "ly": round(f.ly, 3), "lx": round(f.lx, 3), "rx": round(f.rx, 3), "ry": round(f.ry, 3),
                          "roll": round(f.roll, 3), "height": None if f.height is None else round(f.height, 3), **f.log_fields()},
                "errors": self._errors,
            }

    def _height_status(self) -> dict[str, Any]:
        client = getattr(self.link, "client", None)
        delivered = None if client is None else self._delivered(client)
        tmp = self._temp
        temp_on = tmp is not None and self._holder is tmp[0] and not self.lease_problem(tmp[0])
        return {"now": round(self._stance(delivered), 3), "delivered": None if delivered is None else round(delivered, 3),
                "temporary": {"owner": tmp[0].describe(), "height": round(tmp[1], 3), "floor": tmp[2]} if tmp is not None and temp_on else None,
                "operator": round(self._base(), 3) if self._operator is not None and self._operator[1] == self._conn_key() else None}

    def _transport_status(self) -> dict[str, Any]:
        client = getattr(self.link, "client", None)
        if not NebiSink.owner_mode(getattr(client, "motion", None)):
            return {"mode": "call" if client is not None else "none"}
        ep = self.sink.endpoint(client) if isinstance(self.sink, NebiSink) else None
        return {"mode": "motor-loop", "endpoint": ep.status() if ep is not None else None}

    def sent_record(self) -> dict[str, Any]:
        """The last written frame's record; before the first write, the last computed frame (delivered unknown)."""
        if self.last_sent:
            return dict(self.last_sent)
        f = self.last_frame
        return {"t": f.t, "ly": f.ly, "lx": f.lx, "rx": f.rx, "ry": f.ry, "roll": f.roll, "delivered": None, "seq": None}

    def flight_log_fields(self) -> dict[str, Any]:
        return self.last_frame.log_fields()


class _Scope:
    """`with core.scope("drive") as lease:` — nested scopes in one task share the outer lease."""

    def __init__(self, core: MotionCore, owner: str, kw: dict[str, Any]) -> None:
        self.core = core
        self.owner = owner
        self.kw = kw
        self.lease: Lease | None = None
        self._token: contextvars.Token[Lease | None] | None = None
        self._owned = False

    def __enter__(self) -> Lease:
        amb = _AMBIENT.get()
        if amb is not None and amb.core is self.core:
            if not self.core.lease_valid(amb):  # this operation was revoked: it may not re-acquire mid-move
                raise LeaseDenied(f"motion lease revoked ({self.core.lease_problem(amb)})")
            self.lease = amb
            return amb
        self.lease = self.core.acquire(self.owner, **self.kw)
        self._owned = True
        self._token = _AMBIENT.set(self.lease)
        return self.lease

    def __exit__(self, *exc: Any) -> None:
        if self._owned:
            self.core.release(self.lease)
            if self._token is not None:
                try:
                    _AMBIENT.reset(self._token)
                except ValueError:  # exited in a different context (e.g. task copy): just clear
                    _AMBIENT.set(None)
        elif self.lease is not None:
            self.core.hold(self.lease)  # nested scope ends: stop this sub-move, keep the outer lease
