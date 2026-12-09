"""Stage-0 plant measurement: gear-bit probe and per-surface system identification.

The measurement loops here run INSIDE the service as executor-owned exclusive motions
(`plant_service.py` starts them via `POST /api/plant/sysid` / `/api/plant/gear_probe`), so operator
STOP/preemption, the tilt/pickup interlock, the people check and the geofence apply exactly as for
other moves. The only motor writes go through `writer(...)`: MotionCore's unshaped (raw stick) mode under
an exclusive plant lease (`plant_service.PlantWriter`), each preceded by a passing `guard(...)` check, except
neutralizing writes. MotionCore still applies its own clamps (tilt, STOP, people, geofence, speed cap).
The CLIs (`scripts/gear_probe.py`, `scripts/sysid.py`) are thin HTTP clients plus the offline analyzer.

Facts this module is built around (see AGENTS.md):
  * On the physical LZ110 telemetry yaw/pos are always 0, so yaw comes only from VLoc fixes
    (~2-3 Hz); forward motion from `session_odom_m` (and the noisy `velocity_mps`).
  * Physical steering today goes on `lx` (nebi's strafe channel) with `rx=0`; sysid measures
    pivots on both `lx` and `rx` to settle which channel the firmware treats as yaw.
  * beni-droid writes "speed gear" into bits 54-55 (nebi: PostureCmd) while nebi writes its
    SpeedGear into bits 56-57. `sport_mode` in `/status/robot/status` is the readback.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import statistics
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from beni_droid.sdk_protocol import NAV_FLAG_AUTO_JUMP
from nebi.types import (
    DEFAULT_BODY_HEIGHT,
    JOY_GEAR_SHIFT,
    JOY_LX_SHIFT,
    JOY_LY_SHIFT,
    JOY_POSTURE_SHIFT,
    JOY_ROLL_SHIFT,
    JOY_RX_SHIFT,
    JOY_RY_SHIFT,
    JOY_STICK6_MASK,
    JOY_STICK11_MASK,
    JoystickState,
    PostureCmd,
    RobotPostureState,
    SpeedGearWire,
)


class Guard(Protocol):
    """Returns an abort reason ("" = safe) before a write; `ly` lets it project the geofence."""

    def __call__(self, *, ly: float = 0.0) -> str: ...


class Writer(Protocol):
    """Writes one raw frame through MotionCore and returns its effective-frame record (`delivered`, axes, ...)."""

    async def __call__(self, *, ly: float = 0.0, lx: float = 0.0, rx: float = 0.0, gear: tuple[str, int] | None = None,
                       restore_gear: tuple[Any, Any] | None = None, allow_posture_transition: bool = False) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Gear probe
# ---------------------------------------------------------------------------

GEAR_FIELDS: dict[str, int] = {"bits54_55": JOY_POSTURE_SHIFT, "bits56_57": JOY_GEAR_SHIFT}
# 3 is not representable through nebi (PostureCmd has 0..2, SpeedGearWire rejects 3).
GEAR_PROBE_VALUES: tuple[int, ...] = (0, 1, 2)
# The probe writes raw values into bits 54-57. On the physical robot bits 56-57 are the firmware nav_flag (0 off,
# 1 obstacle avoidance, 2 auto-jump), not a gear, so there is nothing safe to probe until it is redesigned.
GEAR_PROBE_PHYSICAL_DISABLED = "gear probe disabled on the physical robot: bits 56-57 are the firmware nav_flag; redesign needed"
# The five encoded stick axes of a wire word (ly, lx, rx: 11 bits; ry, roll: 6 bits).
STICK_AXES: dict[str, tuple[int, int]] = {"ly": (JOY_LY_SHIFT, JOY_STICK11_MASK), "lx": (JOY_LX_SHIFT, JOY_STICK11_MASK),
                                         "rx": (JOY_RX_SHIFT, JOY_STICK11_MASK), "ry": (JOY_RY_SHIFT, JOY_STICK6_MASK),
                                         "roll": (JOY_ROLL_SHIFT, JOY_STICK6_MASK)}


def stick_fields(word: int) -> dict[str, int]:
    """The raw encoded value of each of the five stick axes in a wire word."""
    return {k: (int(word) >> shift) & mask for k, (shift, mask) in STICK_AXES.items()}


NEUTRAL_STICKS = stick_fields(JoystickState().pack_wire())


def apply_gear_field(js: JoystickState, field: str, value: int) -> None:
    """Set the joystick field that nebi packs into `field` so `pack_wire()` carries raw `value`."""
    if value not in GEAR_PROBE_VALUES:
        raise ValueError(f"gear probe value must be one of {GEAR_PROBE_VALUES}, got {value}")
    if field == "bits54_55":
        js.posture = PostureCmd(value)
    elif field == "bits56_57":
        js.speed_gear = SpeedGearWire.FROM_WIRE[value]
    else:
        raise ValueError(f"unknown gear field {field!r} (expected one of {sorted(GEAR_FIELDS)})")


def read_gear_bits(word: int) -> dict[str, int]:
    """Decode bits 54-55 and 56-57 of a wire joystick word."""
    return {name: (int(word) >> shift) & 0x3 for name, shift in GEAR_FIELDS.items()}


def describe_frame(word: int) -> dict[str, Any]:
    """Human-readable view of a wire joystick word (what the probe sends)."""
    st = JoystickState.unpack_wire(int(word))
    return {
        "hex": f"0x{int(word):016X}",
        **read_gear_bits(word),
        "sticks": {"ly": st.ly, "lx": st.lx, "rx": st.rx, "ry": st.ry},
        "height": round(st.height, 3),
        "stand_up_fold_bit59": int(st.stand_up_fold),
    }


@dataclass(frozen=True)
class GearProbeStep:
    field: str
    value: int


# Bits 54-55 values the installed nebi SDK packs as a posture *transition* command. HOLD (no-op) and STAND
# (already standing) are kept; FOLD (and any future SIT/LIE-style member) would ask the robot to sit down.
SAFE_POSTURE_NAMES = frozenset({"HOLD", "STAND"})


def posture_transition_name(field: str, value: int) -> str:
    """Name of the posture transition `value` encodes on `field` ("" if it is not one)."""
    if field != "bits54_55":
        return ""
    try:
        name = PostureCmd(value).name
    except ValueError:
        return f"POSTURE_{value}"
    return "" if name in SAFE_POSTURE_NAMES else name


def physical_hazard_name(field: str, value: int) -> str:
    """Why a gear-probe value must never reach the physical robot ("" if none): a posture transition on bits
    54-55 (FOLD) or the firmware's auto-jump nav flag on bits 56-57 (`sdk_protocol.NAV_FLAG_AUTO_JUMP`: no jumps
    unless a person asks for one, and never from a measurement)."""
    if field == "bits56_57" and int(value) == NAV_FLAG_AUTO_JUMP:
        return "nav_flag auto_jump"
    transition = posture_transition_name(field, value)
    return f"PostureCmd.{transition}" if transition else ""


def posture_is_safe(posture: Any) -> bool:
    """True if a bits 54-55 value is a known-safe (non-transition) PostureCmd for the physical robot."""
    try:
        return not posture_transition_name("bits54_55", int(posture))
    except (TypeError, ValueError):
        return False


def gear_field_refusal(field: str, value: Any, *, physical: bool, allow_posture_transition: bool = False) -> str:
    """Why MotionCore may not put the gear-probe value `value` on `field` ("" = allowed). Never on the physical
    robot (`GEAR_PROBE_PHYSICAL_DISABLED`). In the simulator: bits 56-57 / 54-55 in 0..2, where 2 (FOLD on 54-55,
    what the physical firmware reads as auto-jump on 56-57) needs `allow_posture_transition`."""
    if physical:
        return GEAR_PROBE_PHYSICAL_DISABLED
    if field not in GEAR_FIELDS:
        return f"unknown gear field {field!r}"
    try:
        v = int(value)
    except (TypeError, ValueError):
        return f"gear probe value {value!r} is not an integer"
    if v not in GEAR_PROBE_VALUES:
        return f"gear probe value {v} not in {GEAR_PROBE_VALUES}"
    hazard = physical_hazard_name(field, v)
    if hazard and not allow_posture_transition:
        return f"{field}={v} encodes {hazard}"
    return ""


def own_gear_wire_bits(gear_bits: dict[str, Any]) -> tuple[dict[str, int] | None, str]:
    """MotionCore's own bits 54-57 (`gear_bits` = its held `posture`/`speed_gear` fields) as wire values, which
    every physical plant-lease frame carries, or (None, why) if it holds none or they are unsafe there."""
    missing = [k for k in ("posture", "speed_gear") if k not in gear_bits]
    if missing:
        return None, (f"MotionCore holds no {'/'.join(missing)} bits on this connection (the physical connect defaults "
                      "were not applied, e.g. plaintext UCP): set the speed gear and nav flag first")
    try:
        js = JoystickState()
        js.posture, js.speed_gear = gear_bits["posture"], gear_bits["speed_gear"]
        bits = read_gear_bits(js.pack_wire())
    except Exception as exc:  # fail closed
        return None, f"MotionCore's gear bits are unreadable ({exc!r})"
    if posture_transition_name("bits54_55", bits["bits54_55"]):
        return None, f"MotionCore's bits 54-55 = {bits['bits54_55']} encode FOLD"
    if bits["bits56_57"] == NAV_FLAG_AUTO_JUMP:
        return None, "MotionCore's nav flag (bits 56-57) is auto-jump"
    return bits, ""


def safe_base(base: tuple[Any, Any]) -> tuple[Any, Any]:
    """The (posture, speed_gear) a probe frame starts from: an unsafe posture is forced to HOLD by MotionCore."""
    posture, gear = base
    return (posture if posture_is_safe(posture) else PostureCmd.HOLD), gear


def restore_gear_refusal(restore: Any, *, allow_posture_transition: bool = False) -> str:
    """Why the simulator gear probe may not restore `restore` = (posture, speed_gear) ("" = allowed): the raw
    restored bits 54-55 and 56-57 must pass `gear_field_refusal`, exactly like explicit gear fields."""
    try:
        posture, gear = restore
        js = JoystickState()
        js.posture, js.speed_gear = posture, gear
        bits = read_gear_bits(js.pack_wire())
    except Exception as exc:  # fail closed
        return f"restore {restore!r} is not a (posture, speed_gear) pair ({exc!r})"
    for field in ("bits54_55", "bits56_57"):
        why = gear_field_refusal(field, bits[field], physical=False, allow_posture_transition=allow_posture_transition)
        if why:
            return f"restore: {why}"
    return ""


def requested_gear_bits(base: tuple[Any, Any], step: GearProbeStep | None = None) -> dict[str, int]:
    """Bits 54-55 / 56-57 the probe asks for: `base` (made safe) with `step`'s field replaced."""
    js = JoystickState()
    js.posture, js.speed_gear = safe_base(base)
    if step is not None:
        apply_gear_field(js, step.field, step.value)
    return read_gear_bits(js.pack_wire())


STICK_EPS = 2e-3  # wire sticks are 11-bit offset-binary (1/1000 per count)


def check_sent_gear(rec: dict[str, Any], requested: dict[str, int]) -> dict[str, Any]:
    """Compare the word MotionCore actually sent (`rec["frame_hex"]`) with the requested gear bits.

    Returns {"match": bool, "sent": {...} | None, "mismatch": [...], "clamps": [...]}. A record without
    `frame_hex` cannot prove anything and never matches. `clamps` are MotionCore's own names for what it
    changed (frame clamps, gear rewrites, the send gate)."""
    clamps = [str(c) for c in (rec.get("clamps") or [])] + [str(c) for c in (rec.get("gear_clamps") or [])]
    if rec.get("gated"):
        clamps.append(f"send gate: {rec['gated']}")
    hx = rec.get("frame_hex")
    if not hx:
        return {"match": False, "sent": None, "mismatch": ["sent frame unknown (the transport record has no frame_hex)"], "clamps": clamps}
    word = int(str(hx), 16)
    bits = read_gear_bits(word)
    mismatch = [f"{k} sent {bits[k]}, requested {v}" for k, v in requested.items() if bits.get(k) != v]
    moved = [k for k, v in stick_fields(word).items() if v != NEUTRAL_STICKS[k]]
    if moved:  # all five encoded axes must be exactly the packed neutral values
        mismatch.append(f"sticks not neutral ({', '.join(moved)})")
    if mismatch and not clamps:
        clamps.append("unattributed rewrite (MotionCore gave no clamp name)")
    return {"match": not mismatch, "sent": {"hex": f"0x{word:016X}", **bits}, "mismatch": mismatch, "clamps": clamps}


def sent_axes_problem(rec: dict[str, Any], requested: dict[str, float]) -> list[str]:
    """Every one of the five stick axes whose encoded value on the wire differs from the request (absent axes are
    requested as 0). Uses the sent word (`frame_hex`) when the transport reports it, else the reported floats."""
    req = {k: float(requested.get(k, 0.0)) for k in STICK_AXES}
    want = stick_fields(JoystickState(**req).pack_wire())
    hx = rec.get("frame_hex")
    if hx:
        word = int(str(hx), 16)
    else:
        got = {k: rec.get(k) for k in STICK_AXES}
        absent = [k for k, v in got.items() if not isinstance(v, int | float) or isinstance(v, bool)]
        if absent:
            return [f"{k} not reported by the transport" for k in absent]
        word = JoystickState(**{k: float(v) for k, v in got.items()}).pack_wire()
    sent = stick_fields(word)
    st = JoystickState.unpack_wire(word)
    return [f"{k} sent {float(getattr(st, k)):+.3f}, requested {req[k]:+.3f}" for k in STICK_AXES if sent[k] != want[k]]


def check_sent_axes(rec: dict[str, Any], requested: dict[str, float]) -> list[str]:
    """Why the frame MotionCore sent is not the requested raw sticks ([] = it is): not delivered (a frame that never
    left is no measurement evidence), MotionCore's clamp names, a send-gate substitution, and every one of the five
    encoded axes that differs on the wire."""
    if not rec:
        return ["no transport record"]
    why = [] if rec.get("delivered") is True else [f"frame not delivered ({rec.get('error') or 'delivery not confirmed'})"]
    why += [str(c) for c in (rec.get("clamps") or [])]
    if rec.get("gated"):
        why.append(f"send gate: {rec['gated']}")
    return why + sent_axes_problem(rec, requested)


def audit_window_begin(writer: Any) -> None:
    """Open MotionCore's per-dispatch audit window on `writer` (a `PlantWriter`), if it has one."""
    begin = getattr(writer, "audit_begin", None)
    if callable(begin):
        begin()


def audit_window_problems(writer: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """(window, why it is no evidence) for MotionCore's per-dispatch audit since `audit_window_begin`: every tick
    that dispatched one of the writer's commands, compared with that command. A writer without an audit, a window
    without a dispatch, or any dispatch clamped, rewritten or undelivered means the jog/step measured nothing."""
    read = getattr(writer, "audit", None)
    win = read() if callable(read) else None
    if not isinstance(win, dict):
        return None, ["no per-dispatch audit from MotionCore"]
    n, bad = _count(win.get("dispatches")), _count(win.get("bad"))
    if n < 1:
        return win, ["no dispatch audited"]
    if bad < 0:
        return win, ["audit has no explicit integer bad-dispatch count"]
    if bad:
        return win, [f"{bad}/{n} dispatches clamped, rewritten or undelivered", *[str(c) for c in win.get("clamps") or []]]
    return win, []


def gear_probe_plan(*, include_posture_transitions: bool = False) -> list[GearProbeStep]:
    """Each value on bits 56-57 first (nebi's SpeedGear, a level bit), then bits 54-55.

    Bits 54-55 are nebi's PostureCmd and part of the transport's one-shot trigger mask. Values that encode a
    posture transition (FOLD), and bits 56-57 = 2 (auto-jump on the physical firmware), are excluded unless
    `include_posture_transitions`. The probe runs in the simulator only (`GEAR_PROBE_PHYSICAL_DISABLED`).
    """
    return [
        GearProbeStep(f, v)
        for f in ("bits56_57", "bits54_55")
        for v in GEAR_PROBE_VALUES
        if include_posture_transitions or not physical_hazard_name(f, v)
    ]


def gear_probe_dry_frames(height: float = DEFAULT_BODY_HEIGHT) -> list[dict[str, Any]]:
    """Exact frames for every candidate step from a neutral standing state (what each value would encode on the
    physical firmware noted). None is ever sent to the physical robot (`GEAR_PROBE_PHYSICAL_DISABLED`)."""
    out = []
    for step in gear_probe_plan(include_posture_transitions=True):
        js = JoystickState(height=height)
        apply_gear_field(js, step.field, step.value)
        word = js.pack_wire()
        hazard = physical_hazard_name(step.field, step.value)
        note = f"encodes {hazard} on the physical firmware" if hazard else ""
        out.append({"field": step.field, "value": step.value, **describe_frame(word), "physical": False, "note": note})
    return out


def _tilt_ok(tel: Any, limit_deg: float = 15.0) -> bool:
    return abs(float(getattr(tel, "pitch_deg", 0.0) or 0.0)) < limit_deg and abs(float(getattr(tel, "roll_deg", 0.0) or 0.0)) < limit_deg


def _standing(tel: Any) -> bool:
    return int(getattr(tel, "robot_state", -1)) == int(RobotPostureState.BALANCING)


GEAR_PROBE_RESEND_S = 0.05  # re-sent (and re-verified) every 50 ms: well inside MotionCore's 300 ms deadman


async def _hold_and_verify(writer: Writer, tel: Any, hold_s: float, *, guard: Guard, requested: dict[str, int],
                           write_kw: dict[str, Any], label: str) -> dict[str, Any]:
    """Hold one probe frame for `hold_s`: re-check `guard`, re-send the frame (MotionCore drops a gear field on the
    deadman), compare every word actually sent with `requested`, and watch `sport_mode`. Between re-sends MotionCore
    dispatches the frame on every tick; its per-dispatch audit covers those too, so one clamped, rewritten or
    undelivered tick anywhere in the hold makes the step `clamped`.

    Returns the step record fields: `sent` (first and last word sent), `frames_sent`, `frames_clamped`,
    `dispatches`, `dispatches_bad`, `clamped`, `clamps`, `mismatch`, `sport_mode` ({seen, last, abort}) and
    `delivered`."""
    seen: list[int] = []
    clamps: list[str] = []
    mismatch: list[str] = []
    first: dict[str, Any] | None = None
    last: dict[str, Any] | None = None
    n = bad = 0
    abort = ""
    delivered: bool | None = None
    audit_window_begin(writer)
    t_end = time.monotonic() + hold_s
    while True:
        if n and time.monotonic() >= t_end:
            break
        why = guard()
        if why:
            abort = why
            break
        rec = await writer(**write_kw)
        if rec.get("delivered") is False:
            delivered = False
            abort = f"{label} not delivered" + (f" ({rec['error']})" if rec.get("error") else "")
            break
        delivered = True
        n += 1
        chk = check_sent_gear(rec, requested)
        first = first or chk["sent"]
        last = chk["sent"] or last
        if not chk["match"]:
            bad += 1
            for c in chk["clamps"]:
                if c not in clamps:
                    clamps.append(c)
            for m in chk["mismatch"]:
                if m not in mismatch:
                    mismatch.append(m)
        v = getattr(tel, "sport_mode", None)
        if v is not None and (not seen or seen[-1] != int(v)):
            seen.append(int(v))
        await asyncio.sleep(GEAR_PROBE_RESEND_S)
    v = getattr(tel, "sport_mode", None)
    win, audit_why = audit_window_problems(writer)
    if audit_why and n:
        mismatch += [w for w in audit_why[:1] if w not in mismatch]
        clamps += [c for c in audit_why[1:] or audit_why if c not in clamps]
    sport = {"seen": seen, "last": (int(v) if v is not None else None) if not abort else (seen[-1] if seen else None), "abort": abort}
    return {"requested": requested, "sent": {"first": first, "last": last}, "delivered": delivered, "frames_sent": n,
            "frames_clamped": bad, "dispatches": (win or {}).get("dispatches"), "dispatches_bad": (win or {}).get("bad"),
            "clamped": bad > 0 or (n == 0 and not abort) or bool(audit_why and n), "clamps": clamps, "mismatch": mismatch,
            "sport_mode": sport}


NEUTRAL_RETRIES = 3


async def _neutralize(writer: Writer, **kw: Any) -> bool:
    """Send a neutral (and optional restore) frame, retrying; True once a frame is delivered."""
    for _ in range(NEUTRAL_RETRIES):
        try:
            if (await writer(**kw)).get("delivered") is not False:
                return True
        except Exception:  # transport error: retry, then report
            continue
    return False


INCONCLUSIVE_CLAMPED = "inconclusive: clamped by MotionCore"


def gear_probe_verdict(abort: str, baseline: dict[str, Any], steps: list[dict[str, Any]]) -> dict[str, Any]:
    """ok only if nothing aborted AND every word sent (baseline and every step) carried exactly the requested
    gear bits. A clamped step means sport_mode was read back for a frame the robot never received."""
    clamped = (["baseline"] if baseline.get("clamped") else []) + [f"{s['field']}={s['value']}" for s in steps if s.get("clamped")]
    if abort:
        verdict = f"aborted: {abort}"
    elif clamped:
        verdict = f"{INCONCLUSIVE_CLAMPED} ({', '.join(clamped)})"
    else:
        verdict = "measured"
    return {"ok": not abort and not clamped, "abort": abort, "verdict": verdict, "inconclusive": bool(clamped) and not abort,
            "clamped_steps": clamped}


async def run_gear_probe(
    writer: Writer,
    client: Any,
    guard: Guard,
    *,
    hold_s: float = 1.5,
    include_posture_transitions: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Standing-still gear probe. Sticks stay neutral; original gear fields are restored on every exit path.

    Every step records the word MotionCore actually put on the wire (its record's `frame_hex`), not nebi's own
    joystick state, which MotionCore never writes. A step whose sent bits differ from the requested ones is
    `clamped` (with MotionCore's clamp names) and the whole result is not ok: "inconclusive: clamped by MotionCore".

    No `stand()` step: with the guard only the unchanged single-frame stand path could ever be admitted, which
    measures nothing, and stand() is the one call that can reach nebi's bit-59 posture pulse sequence.
    """
    motion = client.motion
    tel = client.telemetry
    why = guard()
    if why:
        return {**gear_probe_verdict(f"preflight: {why}", {}, []), "baseline": {}, "steps": []}
    orig = (motion.joystick.posture, motion.joystick.speed_gear)
    steps: list[dict[str, Any]] = []
    abort = ""
    baseline: dict[str, Any] = {}
    try:
        baseline = await _hold_and_verify(writer, tel, hold_s, guard=guard, requested=requested_gear_bits(orig),
                                          write_kw={"restore_gear": orig}, label="neutral frame")
        b = baseline["sport_mode"]
        abort = b["abort"]
        log(f"baseline sport_mode={b['last']} (seen {b['seen']})" + (f" CLAMPED {baseline['mismatch']} by {baseline['clamps']}" if baseline["clamped"] else ""))
        for step in gear_probe_plan(include_posture_transitions=include_posture_transitions):
            if abort:
                break
            # Isolate each field: every step starts from the original posture/gear values.
            rec = await _hold_and_verify(
                writer, tel, hold_s, guard=guard, requested=requested_gear_bits(orig, step), label=f"gear frame {step.field}={step.value}",
                write_kw={"gear": (step.field, step.value), "restore_gear": orig, "allow_posture_transition": include_posture_transitions})
            abort = rec["sport_mode"]["abort"]
            if not rec["frames_sent"] and rec["delivered"] is None:
                break  # the guard refused before this step's first frame: no step record
            sent = rec["sent"]["last"] or {}
            steps.append({"field": step.field, "value": step.value, "frame": sent, **rec})
            if rec["delivered"] is False:
                break  # latched: skip every remaining step; `finally` retries the neutral/restore frame
            note = f" CLAMPED {rec['mismatch']} by {rec['clamps']}" if rec["clamped"] else ""
            log(f"{step.field}={step.value} sent={sent.get('hex')} -> sport_mode {rec['sport_mode']['last']} "
                f"(seen {rec['sport_mode']['seen']}){note}")
    except asyncio.CancelledError:
        abort = "cancelled (STOP/preempted)"
        raise
    finally:
        # Restore (an unsafe original posture is forced to HOLD by MotionCore), retrying until delivered.
        if not await _neutralize(writer, restore_gear=orig) and not abort:
            abort = "neutral/restore frame not delivered"
    res = {**gear_probe_verdict(abort, baseline, steps), "baseline": baseline, "steps": steps}
    if abort:
        log(f"ABORTED: {abort}")
    elif res["inconclusive"]:
        log(f"INCONCLUSIVE: {res['verdict']}")
    return res


# ---------------------------------------------------------------------------
# System identification: limits, schedule, execution
# ---------------------------------------------------------------------------

DEFAULT_MAX_SPEED_MPS = 0.6
HARD_MAX_SPEED_MPS = 1.0
DEFAULT_MAX_STICK = 1.0
VEL_NOISE_MPS = 0.4          # velocity_mps jitters about +-0.4 m/s while balancing
ODOM_QUANTUM_M = 0.015       # odometer reports 1 cm steps; allow one step plus margin per window
OVERSPEED_WINDOW_S = 0.5


@dataclass(frozen=True)
class PlantLimits:
    max_stick: float = DEFAULT_MAX_STICK
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS


def validate_limits(max_stick: Any = DEFAULT_MAX_STICK, max_speed_mps: Any = DEFAULT_MAX_SPEED_MPS) -> PlantLimits:
    """Reject nonfinite or out-of-policy limits (raises ValueError)."""
    try:
        stick = float(max_stick)
        speed = float(max_speed_mps)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_stick and max_speed_mps must be numbers") from exc
    if not math.isfinite(stick) or not 0.0 < stick <= 1.0:
        raise ValueError(f"max_stick must be finite and in (0, 1], got {max_stick!r}")
    if not math.isfinite(speed) or not 0.0 < speed <= HARD_MAX_SPEED_MPS:
        raise ValueError(f"max_speed_mps must be finite and in (0, {HARD_MAX_SPEED_MPS}], got {max_speed_mps!r}")
    return PlantLimits(max_stick=stick, max_speed_mps=speed)


@dataclass(frozen=True)
class Jog:
    kind: str  # "ly_step" | "pivot_lx" | "pivot_rx" | "rolling_lx" | "rolling_rx"
    ly: float = 0.0
    lx: float = 0.0
    rx: float = 0.0
    duration_s: float = 1.2
    settle_s: float = 1.5

    @property
    def magnitude(self) -> float:
        if self.kind == "ly_step":
            return abs(self.ly)
        if self.kind.endswith("_lx"):
            return abs(self.lx)
        return abs(self.rx)

    @property
    def peak_stick(self) -> float:
        return max(abs(self.ly), abs(self.lx), abs(self.rx))


SYSID_KINDS: tuple[str, ...] = ("ly_step", "pivot_lx", "pivot_rx", "rolling_lx", "rolling_rx")


def default_schedule(*, max_stick: float = DEFAULT_MAX_STICK, kinds: Iterable[str] | None = None) -> list[Jog]:
    """Ascending-magnitude jogs within `max_stick`; each move is paired with its mirror to stay near the start."""
    cap = max(0.0, min(1.0, float(max_stick)))
    want = set(kinds) if kinds else set(SYSID_KINDS)
    bad = want - set(SYSID_KINDS)
    if bad:
        raise ValueError(f"unknown sysid kinds {sorted(bad)} (choose from {', '.join(SYSID_KINDS)})")
    jogs: list[Jog] = []
    for m in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        if m <= cap + 1e-9:
            jogs += [Jog("ly_step", ly=m, duration_s=1.2), Jog("ly_step", ly=-m, duration_s=1.2)]
    for chan in ("lx", "rx"):
        for m in (0.4, 0.6, 0.8, 1.0):
            if m <= cap + 1e-9:
                jogs += [Jog(f"pivot_{chan}", **{chan: m}, duration_s=2.0), Jog(f"pivot_{chan}", **{chan: -m}, duration_s=2.0)]
    for chan in ("lx", "rx"):
        for m in (0.6, 1.0):
            if m <= cap + 1e-9:
                ly = min(0.6, cap)
                jogs += [Jog(f"rolling_{chan}", ly=ly, **{chan: m}, duration_s=1.5), Jog(f"rolling_{chan}", ly=-ly, **{chan: -m}, duration_s=1.5)]
    return [j for j in jogs if j.kind in want]


class JsonlRecorder:
    """Append-only JSONL run log (flushed per line so an abort keeps everything recorded)."""

    def __init__(self, fp: Any) -> None:
        self.fp = fp

    def write(self, rec: dict[str, Any]) -> None:
        self.fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.fp.flush()


class ListRecorder:
    def __init__(self) -> None:
        self.lines: list[dict[str, Any]] = []

    def write(self, rec: dict[str, Any]) -> None:
        self.lines.append(rec)


def _sample(tel: Any, t: float, jog_idx: int, phase: str, sent: dict[str, Any], frame: dict[str, Any] | None = None) -> dict[str, Any]:
    ts = float(getattr(tel, "robot_state_ts", 0.0) or 0.0)
    eff = None
    if frame is not None:  # what the controller held after the send, plus whether it went out
        eff = {k: frame.get(k) for k in ("ly", "lx", "rx", "ry", "roll", "delivered", "seq", "frame_hex", "clamps") if k in frame}
    return {
        "type": "sample",
        "t": round(t, 4),
        "jog": jog_idx,
        "phase": phase,
        "requested": sent,
        "sent": eff if eff is not None else {**sent, "delivered": None},
        "vel": round(float(getattr(tel, "velocity_mps", 0.0) or 0.0), 3),
        "odom": round(float(getattr(tel, "session_odom_m", 0.0) or 0.0), 4),
        "pitch": round(float(getattr(tel, "pitch_deg", 0.0) or 0.0), 1),
        "roll": round(float(getattr(tel, "roll_deg", 0.0) or 0.0), 1),
        "sport_mode": getattr(tel, "sport_mode", None),
        "robot_state": getattr(tel, "robot_state", None),
        "tel_age_s": round(t - ts, 3) if ts else None,
    }


BATTERY_TOPIC = "/status/pmu/osd_status"
BATTERY_MAX_AGE_S = 15.0


def battery_report(tel: Any, *, clock: Callable[[], float] = time.monotonic) -> tuple[int | None, float | None]:
    """(soc, age_s) from an actually received PMU report; (None, None) if none arrived.

    nebi initialises `battery_soc` to 88 before any report, so the SOC alone proves nothing.
    """
    ts = (getattr(tel, "topic_ts", None) or {}).get(BATTERY_TOPIC)
    if not ts:
        return None, None
    try:
        soc = int(getattr(tel, "battery_soc", None))
    except (TypeError, ValueError):
        return None, clock() - float(ts)
    return soc, clock() - float(ts)


def sysid_preflight(tel: Any, *, min_battery: int = 30, clock: Callable[[], float] = time.monotonic) -> str:
    """Return a refusal reason, or "" if the robot may run a measurement."""
    if not _standing(tel):
        return f"robot must be standing/balancing (robot_state={getattr(tel, 'robot_state', None)})"
    if bool(getattr(tel, "charging", False)):
        return "robot is charging"
    soc, age = battery_report(tel, clock=clock)
    if age is None:
        return "no battery report received from the robot yet"
    if age >= BATTERY_MAX_AGE_S:
        return f"battery report stale ({age:.1f}s > {BATTERY_MAX_AGE_S:.0f}s)"
    if soc is None or not 1 <= soc <= 100:
        return f"battery SOC invalid ({getattr(tel, 'battery_soc', None)!r})"
    if soc < min_battery:
        return f"battery {soc}% < {min_battery}%"
    if not _tilt_ok(tel, 10.0):
        return "robot is tilted"
    return ""


class OverspeedMonitor:
    """Whole-run overspeed trip from the first sample: odometry over a sliding window (with one odometer
    quantum of slack, so 1 cm steps don't false-trip) or velocity beyond the cap plus its noise band."""

    def __init__(self, max_speed_mps: float, *, window_s: float = OVERSPEED_WINDOW_S) -> None:
        self.max_speed = float(max_speed_mps)
        self.window_s = float(window_s)
        self._hist: deque[tuple[float, float]] = deque()

    def update(self, t: float, odom: float, vel: float) -> str:
        self._hist.append((t, odom))
        while len(self._hist) > 1 and t - self._hist[0][0] > self.window_s:
            self._hist.popleft()
        t0, o0 = self._hist[0]
        moved = abs(odom - o0)
        if moved > self.max_speed * (t - t0) + ODOM_QUANTUM_M:
            return f"overspeed: odometry {moved:.3f} m in {t - t0:.2f} s exceeds {self.max_speed:.2f} m/s"
        if abs(vel) > self.max_speed + VEL_NOISE_MPS:
            return f"overspeed: velocity {vel:+.2f} m/s exceeds {self.max_speed:.2f} m/s (+{VEL_NOISE_MPS} noise band)"
        return ""


async def run_sysid(
    writer: Writer,
    client: Any,
    guard: Guard,
    schedule: list[Jog],
    recorder: Any,
    *,
    limits: PlantLimits,
    tick_hz: float = 20.0,
    jpeg_fn: Callable[[], bytes | None] | None = None,
    vloc_fn: Callable[[bytes], Awaitable[dict[str, Any] | None]] | None = None,
    vloc_hz: float = 2.5,
    header: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute timed jogs, recording what was sent, telemetry and VLoc fixes. Always ends neutral.

    `guard(ly=...)` runs before every write (STOP/preemption generation, fresh BALANCING telemetry,
    tilt/pickup interlock, people, geofence); any failure, measured overspeed, or cancellation aborts
    the whole run and neutralizes immediately.
    """
    tel = client.telemetry
    cap = limits.max_stick
    period = 1.0 / max(5.0, min(50.0, tick_hz))
    recorder.write({"type": "header", "t": round(time.monotonic(), 4), "wall": round(time.time(), 3), "max_stick": cap,
                    "max_speed_mps": limits.max_speed_mps, "tick_hz": tick_hz, "schedule": [asdict(j) for j in schedule], **(header or {})})

    def _refuse(reason: str) -> dict[str, Any]:
        recorder.write({"type": "abort", "t": round(time.monotonic(), 4), "reason": reason})
        log(f"REFUSED: {reason}")
        return {"ok": False, "abort": reason, "verdict": f"aborted: {reason}", "inconclusive": False, "jogs_run": 0, "clamped_jogs": [],
                "jogs": []}

    over = [j for j in schedule if j.peak_stick > cap + 1e-9]
    if over:
        return _refuse(f"preflight: {len(over)} jog(s) exceed the stick limit {cap}")
    refusal = sysid_preflight(tel) or guard()
    if refusal:
        return _refuse(f"preflight: {refusal}")

    vloc_task: asyncio.Task[None] | None = None
    if jpeg_fn is not None and vloc_fn is not None:
        async def _vloc_loop() -> None:
            last: bytes | None = None
            while True:
                jpg = jpeg_fn()
                if jpg and jpg is not last:
                    last = jpg
                    t_cap = time.monotonic()
                    try:
                        res = await vloc_fn(jpg)
                    except Exception as exc:  # VLoc is best-effort: record and keep going
                        res = {"localized": False, "error": repr(exc)}
                    res = res or {}
                    recorder.write({"type": "vloc", "t_cap": round(t_cap, 4), "t_resp": round(time.monotonic(), 4),
                                    "localized": bool(res.get("localized")), "x_m": res.get("x_m"), "y_m": res.get("y_m"),
                                    "yaw_deg": res.get("yaw_deg"), "inliers": res.get("inliers")})
                await asyncio.sleep(1.0 / max(0.5, vloc_hz))

        vloc_task = asyncio.create_task(_vloc_loop(), name="sysid-vloc")

    monitor = OverspeedMonitor(limits.max_speed_mps)
    abort = ""
    jogs_run = 0
    clamped_jogs: list[int] = []
    evidence: list[dict[str, Any]] = []  # per jog: MotionCore's dispatch audit (what `scripts/sysid.py` verifies)

    def _watch(now: float) -> str:
        return monitor.update(now, float(getattr(tel, "session_odom_m", 0.0) or 0.0), float(getattr(tel, "velocity_mps", 0.0) or 0.0))

    try:
        if (await writer()).get("delivered") is False:
            abort = "neutral frame not delivered"
            schedule = []
        for idx, jog in enumerate(schedule):
            sent = {k: max(-cap, min(cap, float(getattr(jog, k)))) for k in ("ly", "lx", "rx")}
            t0 = time.monotonic()
            recorder.write({"type": "jog_start", "jog": idx, "t": round(t0, 4), "spec": asdict(jog), "sent": sent})
            log(f"jog {idx} {jog.kind} ly={sent['ly']:+.2f} lx={sent['lx']:+.2f} rx={sent['rx']:+.2f} for {jog.duration_s}s")
            clamped: list[str] = []
            n_clamped = 0
            audit_window_begin(writer)  # MotionCore audits every tick that dispatches this jog, not only our sends
            while True:
                now = time.monotonic()
                if now - t0 >= jog.duration_s:
                    break
                abort = guard(ly=sent["ly"]) or _watch(now)
                if abort:
                    break
                frame = await writer(**sent)
                why = check_sent_axes(frame, sent)
                if why:  # the robot did not get the requested sticks: the analyzer must never calibrate on this frame
                    n_clamped += 1
                    clamped += [w for w in why if w not in clamped]
                    frame = {**frame, "clamps": why}
                recorder.write(_sample(tel, now, idx, "jog", sent, frame=frame))
                await asyncio.sleep(period)
            neutral = await writer()
            t1 = time.monotonic()
            jogs_run += 1
            if neutral.get("delivered") is False and not abort:
                abort = "neutral frame not delivered"  # latched: no further nonzero frames, cleanup retries
            win, audit_why = audit_window_problems(writer)
            if audit_why:
                n_clamped = max(n_clamped, int((win or {}).get("bad") or 0), 1)
                clamped += [w for w in audit_why if w not in clamped]
            # The jog is only finalized after its settle window, so an overspeed/abort while coasting, or a
            # neutral frame that never went out, keeps it out of the calibration table.
            end = {"type": "jog_end", "jog": idx, "t": round(t1, 4), "neutral_delivered": neutral.get("delivered"),
                   "clamped_frames": n_clamped, "clamps": clamped, "dispatches": (win or {}).get("dispatches"),
                   "dispatches_bad": (win or {}).get("bad")}
            evidence.append({"jog": idx, "dispatches": (win or {}).get("dispatches"), "dispatches_bad": (win or {}).get("bad"),
                             "clamped": bool(n_clamped)})
            if n_clamped:
                clamped_jogs.append(idx)
                log(f"jog {idx} CLAMPED on {n_clamped} frame(s): {clamped}")
            if not abort:
                zero = {"ly": 0.0, "lx": 0.0, "rx": 0.0}
                while time.monotonic() - t1 < jog.settle_s:
                    now = time.monotonic()
                    abort = guard() or _watch(now)
                    if abort:
                        break
                    recorder.write(_sample(tel, now, idx, "settle", zero))
                    await asyncio.sleep(period)
            recorder.write({**end, "t_settled": round(time.monotonic(), 4), "settled": not abort, "aborted": bool(abort)})
            if abort:
                break
    except asyncio.CancelledError:
        abort = "cancelled (STOP/preempted)"
        raise
    finally:
        if not await _neutralize(writer) and not abort:
            abort = "neutral frame not delivered"
        if vloc_task is not None:
            vloc_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await vloc_task
        if abort:
            recorder.write({"type": "abort", "t": round(time.monotonic(), 4), "reason": abort})
            log(f"ABORTED: {abort}")
    if abort:
        verdict = f"aborted: {abort}"
    elif clamped_jogs:
        verdict = f"{INCONCLUSIVE_CLAMPED} (jogs {clamped_jogs} excluded from the plant table)"
        log(f"INCONCLUSIVE: {verdict}")
    else:
        verdict = "measured"
    return {"ok": not abort and not clamped_jogs, "abort": abort, "verdict": verdict, "inconclusive": bool(clamped_jogs) and not abort,
            "jogs_run": jogs_run, "clamped_jogs": clamped_jogs, "jogs": evidence}


# ---------------------------------------------------------------------------
# Offline analyzer: recorded run -> plant table
# ---------------------------------------------------------------------------

ODOM_MOVE_M = 0.01        # first odometry movement threshold for latency
MIN_SETTLE_S = 0.4        # ignore the first part of a jog when computing steady-state rates
RESPONSIVE_SPEED_MPS = 0.03
RESPONSIVE_TURN_DPS = 5.0


def _unwrap_deg(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in values:
        if not out:
            out.append(v)
            continue
        d = (v - out[-1] + 180.0) % 360.0 - 180.0
        out.append(out[-1] + d)
    return out


def _slope(ts: list[float], ys: list[float]) -> float | None:
    if len(ts) < 2:
        return None
    mt, my = statistics.fmean(ts), statistics.fmean(ys)
    den = sum((t - mt) ** 2 for t in ts)
    if den <= 1e-12:
        return None
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys, strict=True)) / den


def _r(v: float | None, nd: int = 3) -> float | None:
    return None if v is None else round(v, nd)


def _count(v: Any) -> int:
    """A recorded count as an int, -1 if it is missing or not an integer (bools and floats included)."""
    return v if isinstance(v, int) and not isinstance(v, bool) else -1


def analyze_jog(jog_start: dict[str, Any], jog_end: dict[str, Any], samples: list[dict[str, Any]], fixes: list[dict[str, Any]]) -> dict[str, Any]:
    spec = jog_start["spec"]
    sent = jog_start.get("sent") or {k: spec.get(k, 0.0) for k in ("ly", "lx", "rx")}
    t0, t1 = float(jog_start["t"]), float(jog_end["t"])
    js = [s for s in samples if s.get("phase") == "jog" and t0 <= float(s["t"]) <= t1]
    row: dict[str, Any] = {"jog": jog_start["jog"], "kind": spec["kind"], **{k: sent.get(k, 0.0) for k in ("ly", "lx", "rx")},
                           "duration_s": round(t1 - t0, 3), "overspeed": bool(jog_end.get("overspeed")), "aborted": bool(jog_end.get("aborted"))}
    first_move = latency = None
    speed = vel_mean = None
    if js:
        odom0 = float(js[0]["odom"])
        for s in js:
            if abs(float(s["odom"]) - odom0) >= ODOM_MOVE_M:
                first_move = float(s["t"]) - t0
                break
        ws_t = t0 + max(first_move or 0.0, MIN_SETTLE_S)
        win = [s for s in js if float(s["t"]) >= ws_t]
        if len(win) < 3 or float(win[-1]["t"]) - float(win[0]["t"]) < 0.25:
            win = js
        ts = [float(s["t"]) for s in win]
        od = [float(s["odom"]) for s in win]
        a = _slope(ts, od)
        if a is not None:
            speed = abs(a)
            vel_mean = statistics.fmean(abs(float(s["vel"])) for s in win)
            if first_move is not None and speed >= RESPONSIVE_SPEED_MPS / 3:
                # Onset = where the steady-state odometry line crosses the starting odometer reading.
                # Unlike the threshold crossing it is not biased by slow speeds or 1 cm odometer quanta.
                b = statistics.fmean(od) - a * statistics.fmean(ts)
                latency = max(0.0, min(t1 - t0, (odom0 - b) / a - t0))
            else:
                latency = first_move
    row["latency_s"] = _r(latency)
    row["first_move_s"] = _r(first_move)
    row["speed_mps"] = _r(speed)
    row["vel_mean_mps"] = _r(vel_mean)
    # VLoc: only fixes captured after the robot could have started responding.
    fx = [f for f in fixes if f.get("localized") and f.get("yaw_deg") is not None and t0 + min(latency or 0.2, 0.6) <= float(f["t_cap"]) <= t1]
    turn = None
    if len(fx) >= 2:
        ts = [float(f["t_cap"]) for f in fx]
        yaws = _unwrap_deg([float(f["yaw_deg"]) for f in fx])
        turn = _slope(ts, yaws)
        row["vloc_dyaw_deg"] = round(yaws[-1] - yaws[0], 1)
        if fx[0].get("x_m") is not None and fx[-1].get("x_m") is not None:
            row["vloc_dist_m"] = round(math.hypot(float(fx[-1]["x_m"]) - float(fx[0]["x_m"]), float(fx[-1]["y_m"]) - float(fx[0]["y_m"])), 3)
        row["estimate"] = "in_jog_fixes"
    else:
        # Fast pivots blur the camera, so VLoc often has <2 fixes inside the jog. Fall back to the last localized
        # fix before the command and the first after it (taken while settling), and attribute the whole yaw
        # change to the commanded window. A single delta is ambiguous beyond +-180 deg (shortest-path unwrap).
        valid = [f for f in fixes if f.get("localized") and f.get("yaw_deg") is not None]
        t_end = float(jog_end.get("t_settled", t1 + 3.0))
        pre = [f for f in valid if float(f["t_cap"]) < t0]
        post = [f for f in valid if t1 < float(f["t_cap"]) <= t_end]
        if pre and post and t1 > t0:
            a, b = pre[-1], post[0]
            dyaw = _unwrap_deg([float(a["yaw_deg"]), float(b["yaw_deg"])])
            turn = (dyaw[1] - dyaw[0]) / (t1 - t0)
            row["vloc_dyaw_deg"] = round(dyaw[1] - dyaw[0], 1)
            row["estimate"] = "settle_derived"
    row["turn_dps"] = _r(turn, 1)
    row["vloc_fixes"] = len(fx)
    dropped = sum(1 for s in js if (s.get("sent") or {}).get("delivered") is False)
    row["dropped_frames"] = dropped
    # A frame MotionCore clamped (speed cap, people, geofence) is not the commanded stick: never calibrate on it.
    row["clamped_frames"] = max(sum(1 for s in js if (s.get("sent") or {}).get("clamps")), int(jog_end.get("clamped_frames") or 0))
    # Only complete jogs whose every frame went out may calibrate the plant.
    # Only jogs that positively recorded a completed settle and a delivered neutral frame may calibrate.
    # Older logs without these fields stay readable but are marked unverified and excluded.
    # Only jogs whose MotionCore dispatch audit positively covered them (at least one audited dispatch, explicitly zero
    # bad) may calibrate: a log without `dispatches`/`dispatches_bad` (older format, or a writer without the audit)
    # stays readable but is unverified and excluded.
    row["settled"] = jog_end.get("settled")
    row["neutral_delivered"] = jog_end.get("neutral_delivered")
    row["dispatches"] = jog_end.get("dispatches")
    row["dispatches_bad"] = jog_end.get("dispatches_bad")
    row["audited"] = _count(row["dispatches"]) >= 1 and _count(row["dispatches_bad"]) == 0
    row["verified"] = row["settled"] is True and row["neutral_delivered"] is True and row["audited"]
    row["usable"] = bool(js) and not dropped and not row["clamped_frames"] and not row["aborted"] and not row["overspeed"] and row["verified"]
    return row


def _deadband(rows: list[dict[str, Any]], stick_key: str, resp_key: str, thresh: float) -> dict[str, Any]:
    pts = [(abs(float(r[stick_key])), abs(float(r[resp_key]))) for r in rows if r.get(resp_key) is not None]
    if not pts:
        return {"lo": None, "hi": None, "note": "no measurements"}
    resp = sorted(m for m, v in pts if v >= thresh)
    dead = sorted(m for m, v in pts if v < thresh)
    hi = resp[0] if resp else None
    lo = max((m for m in dead if hi is None or m < hi), default=None)
    note = "edge lies between lo and hi"
    if hi is None:
        note = "no response at any tested stick"
    elif lo is None:
        note = "responsive at the smallest tested stick"
    return {"lo": lo, "hi": hi, "note": note}


def _fit(rows: list[dict[str, Any]], stick_key: str, resp_key: str, thresh: float) -> dict[str, Any] | None:
    pts = [(abs(float(r[stick_key])), abs(float(r[resp_key]))) for r in rows if r.get(resp_key) is not None and abs(float(r[resp_key])) >= thresh]
    if len({m for m, _ in pts}) < 2:
        return None
    g = _slope([m for m, _ in pts], [v for _, v in pts])
    if g is None or g <= 0:
        return None
    mean_m, mean_v = statistics.fmean(m for m, _ in pts), statistics.fmean(v for _, v in pts)
    return {"gain_per_stick": round(g, 4), "zero_crossing_stick": round(mean_m - mean_v / g, 3), "n": len(pts)}


def parse_run(lines: Iterable[str | dict[str, Any]]) -> dict[str, Any]:
    header: dict[str, Any] = {}
    starts: dict[int, dict[str, Any]] = {}
    ends: dict[int, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    fixes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for raw in lines:
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                continue
            rec = json.loads(text)
        else:
            rec = raw
        typ = rec.get("type")
        if typ == "header":
            header = rec
        elif typ == "jog_start":
            starts[int(rec["jog"])] = rec
        elif typ == "jog_end":
            ends[int(rec["jog"])] = rec
        elif typ == "sample":
            samples.append(rec)
        elif typ == "vloc":
            fixes.append(rec)
        else:
            events.append(rec)
    return {"header": header, "starts": starts, "ends": ends, "samples": samples, "fixes": fixes, "events": events}


def analyze_run(lines: Iterable[str | dict[str, Any]], *, surface: str | None = None) -> dict[str, Any]:
    """Turn a recorded sysid run (JSONL lines or dicts) into a per-surface plant table."""
    run = parse_run(lines)
    rows = [analyze_jog(run["starts"][i], run["ends"][i], run["samples"], run["fixes"]) for i in sorted(run["starts"]) if i in run["ends"]]
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["usable"]:
            by_kind.setdefault(r["kind"], []).append(r)
    ly_rows = by_kind.get("ly_step", [])
    table: dict[str, Any] = {
        "surface": surface or run["header"].get("surface") or "unknown",
        "source": {k: run["header"].get(k) for k in ("wall", "host", "sim", "mission", "sport_mode", "manual_params", "max_stick", "max_speed_mps") if k in run["header"]},
        "stick_to_speed": [{"ly": r["ly"], "speed_mps": r["speed_mps"], "vel_mean_mps": r["vel_mean_mps"], "latency_s": r["latency_s"],
                            "vloc_dist_m": r.get("vloc_dist_m")} for r in ly_rows],
        "stick_to_turn": {},
        "rolling": [],
        "deadband": {"ly": _deadband(ly_rows, "ly", "speed_mps", RESPONSIVE_SPEED_MPS)},
        "fit": {"ly": _fit(ly_rows, "ly", "speed_mps", RESPONSIVE_SPEED_MPS)},
        "latency_s": {},
        "jogs": rows,
        "excluded_jogs": [r["jog"] for r in rows if not r["usable"]],
        "events": [e for e in run["events"] if e.get("type") in ("abort", "overspeed", "jog_skip")],
    }
    for chan in ("lx", "rx"):
        prow = by_kind.get(f"pivot_{chan}", [])
        table["stick_to_turn"][chan] = [{chan: r[chan], "turn_dps": r["turn_dps"], "vloc_fixes": r["vloc_fixes"], "estimate": r.get("estimate")} for r in prow]
        table["deadband"][f"pivot_{chan}"] = _deadband(prow, chan, "turn_dps", RESPONSIVE_TURN_DPS)
        table["fit"][f"pivot_{chan}"] = _fit(prow, chan, "turn_dps", RESPONSIVE_TURN_DPS)
        for r in by_kind.get(f"rolling_{chan}", []):
            table["rolling"].append({"channel": chan, "ly": r["ly"], chan: r[chan], "speed_mps": r["speed_mps"], "turn_dps": r["turn_dps"]})
    for kind, krows in by_kind.items():
        lats = [r["latency_s"] for r in krows if r["latency_s"] is not None]
        table["latency_s"][kind] = {"median": round(statistics.median(lats), 3), "n": len(lats)} if lats else {"median": None, "n": 0}
    return table
