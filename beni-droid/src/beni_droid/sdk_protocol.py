"""Official Mondo-Robotics/Beni-SDK protocol constants, bitfield helpers, HMS fault table, and parameter APIs.

Derived directly from the official `Mondo-Robotics/Beni-SDK` documentation
(`docs/MONDO SDK User Guide.en.md`, `docs/protocol-reference.en.md`, `docs/hms-fault-codes.en.md`)
so `beni-droid` enforces exact firmware semantics without relying on outdated reverse-engineered
bit assumptions in `nebi-lib`.
"""

from __future__ import annotations

import logging
import math
import struct
from typing import Any

from nebi.types import PostureCmd, SpeedGear

from beni_droid.household import HOUSEHOLD_MEMBERS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Official RcJoystick 64-bit wire layout & stunt timing (50 Hz)
# ---------------------------------------------------------------------------
# Official Beni-SDK bitfield corrections vs legacy nebi/types.py:
#   bits 54..55 : max_speed (0=soft, 1=standard, 2=sport)     [nebi named this `posture`]
#   bits 56..57 : nav_flag  (0=off, 1=obstacle_avoidance, 2=auto_jump) [nebi named this `speed_gear`]
#   bit 60      : pitch_input_is_stick (0=angle ref, 1=stick velocity) [nebi named this `action_button`]
#   bit 61      : third_person_mode                                    [nebi named this `roll_mode`]
#   bit 62      : jump_mode (jump_cmd=1 & jump_mode=1 -> standing long jump when speed < 0.1 m/s)
#                 [nebi wrongly named bit 62 `turn_around`!]
#   bit 63      : no_liveview (inverted preview switch)

JOY_MAX_SPEED_SHIFT = 54
JOY_NAV_FLAG_SHIFT = 56
JOY_PITCH_IS_STICK_BIT = 60
JOY_THIRD_PERSON_BIT = 61
JOY_JUMP_MODE_BIT = 62
JOY_NO_LIVEVIEW_BIT = 63

# Official 50 Hz frame holds & Camera-task cooldowns
SDK_CONTROL_HZ = 50.0
SDK_JUMP_HOLD_FRAMES = 10      # Hold jump_cmd for 10 frames (clear on frame 11)
SDK_FLIP_HOLD_FRAMES = 9       # Hold flip_cmd for 9 frames (clear on frame 10)
SDK_JUMP_COOLDOWN_S = 0.42     # Firmware drops jump requests during cooldown
SDK_FLIP_COOLDOWN_S = 2.50     # Firmware drops flip requests during cooldown
SDK_STUNT_MIN_BATTERY_SOC = 25 # Firmware disables jumps & 4-way flips below 25% (0xF0010005)
SDK_LONG_JUMP_MAX_SPEED_MPS = 0.10  # Standing long jump requires actual & desired speed < 0.1 m/s

NAV_FLAG_OFF = 0
NAV_FLAG_OBSTACLE_AVOIDANCE = 1
NAV_FLAG_AUTO_JUMP = 2

NAV_FLAG_NAMES: dict[int, str] = {
    NAV_FLAG_OFF: "off",
    NAV_FLAG_OBSTACLE_AVOIDANCE: "obstacle_avoidance",
    NAV_FLAG_AUTO_JUMP: "auto_jump",
}

NAV_FLAG_BY_NAME: dict[str, int] = {
    "off": NAV_FLAG_OFF,
    "none": NAV_FLAG_OFF,
    "disabled": NAV_FLAG_OFF,
    "obstacle_avoidance": NAV_FLAG_OBSTACLE_AVOIDANCE,
    "obstacle": NAV_FLAG_OBSTACLE_AVOIDANCE,
    "avoid": NAV_FLAG_OBSTACLE_AVOIDANCE,
    "oa": NAV_FLAG_OBSTACLE_AVOIDANCE,
    "on": NAV_FLAG_OBSTACLE_AVOIDANCE,
    "auto_jump": NAV_FLAG_AUTO_JUMP,
    "auto_jumping": NAV_FLAG_AUTO_JUMP,
    "stair_jump": NAV_FLAG_AUTO_JUMP,
    "stairs": NAV_FLAG_AUTO_JUMP,
}

# Mapping between official 2-bit wire speed gear (0/1/2) and SpeedGear enum
SPEED_GEAR_TO_WIRE: dict[SpeedGear, int] = {
    SpeedGear.SOFT: 0,
    SpeedGear.STANDARD: 1,
    SpeedGear.SPORT: 2,
}

# `nebi.JoystickState.pack_wire()` maps SpeedGear.SOFT->0, STANDARD->1, SPORT->2 at shift 56 (bits 56..57 = nav_flag!)
_NAV_FLAG_TO_NEBI_GEAR_ENUM: dict[int, SpeedGear] = {
    NAV_FLAG_OFF: SpeedGear.SOFT,
    NAV_FLAG_OBSTACLE_AVOIDANCE: SpeedGear.STANDARD,
    NAV_FLAG_AUTO_JUMP: SpeedGear.SPORT,
}

_WIRE_GEAR_TO_NEBI_POSTURE_ENUM: dict[int, PostureCmd] = {
    0: PostureCmd(0),
    1: PostureCmd(1),
    2: PostureCmd(2),
}


def _gear_enum(gear: SpeedGear | str | int) -> SpeedGear:
    if isinstance(gear, SpeedGear):
        return gear
    if isinstance(gear, str):
        return {
            "soft": SpeedGear.SOFT,
            "slow": SpeedGear.SOFT,
            "standard": SpeedGear.STANDARD,
            "normal": SpeedGear.STANDARD,
            "sport": SpeedGear.SPORT,
            "fast": SpeedGear.SPORT,
        }.get(gear.strip().lower(), SpeedGear.STANDARD)
    return {0: SpeedGear.SOFT, 1: SpeedGear.STANDARD, 2: SpeedGear.SPORT}.get(int(gear), SpeedGear.STANDARD)


def speed_gear_bits(gear: SpeedGear | str | int, *, is_physical: bool = True) -> tuple[dict[str, Any], int]:
    """Joystick fields for a speed gear, and its 2-bit wire value. Pure: `MotionCore` writes them.

    Physical Beni: official bits 54..55 (`max_speed`), which nebi packs from `joystick.posture`.
    Simulator: nebi's own `speed_gear` field.
    """
    gear_enum = _gear_enum(gear)
    wire_val = SPEED_GEAR_TO_WIRE.get(gear_enum, 1)
    if is_physical:
        return {"posture": _WIRE_GEAR_TO_NEBI_POSTURE_ENUM.get(wire_val, PostureCmd(1))}, wire_val
    return {"speed_gear": gear_enum}, wire_val


def nav_flag_value(nav_flag: int | str) -> int:
    if isinstance(nav_flag, str):
        return NAV_FLAG_BY_NAME.get(nav_flag.strip().lower(), NAV_FLAG_OBSTACLE_AVOIDANCE)
    return max(0, min(2, int(nav_flag)))


def nav_flag_bits(nav_flag: int | str, *, is_physical: bool = True) -> tuple[dict[str, Any], int]:
    """Joystick fields for the firmware `nav_flag` (bits 56..57: `0=off`, `1=obstacle_avoidance`, `2=auto_jump`).

    nebi packs bits 56..57 from `joystick.speed_gear`. Physical robot only (the simulator has no nav_flag).
    """
    flag_int = nav_flag_value(nav_flag)
    if not is_physical:
        return {}, flag_int
    return {"speed_gear": _NAV_FLAG_TO_NEBI_GEAR_ENUM.get(flag_int, SpeedGear.STANDARD)}, flag_int


# ---------------------------------------------------------------------------
# 2. Official 9-byte mission `mode_params` builders
# ---------------------------------------------------------------------------

def build_manual_mode_params(
    *,
    drive_mode: int = 0,
    speed_radius_priority: int = 0,
    control_orientation: int = 2,
) -> bytes:
    """Build official 9-byte `mode_params` for Camera/Manual (`mission_id=1, sub_mode=0`).

    Note: Per Beni-SDK spec, portrait (`control_orientation=1`) forces `drive_mode=0`.
    Landscape (`control_orientation=2`) is used by default so `drive_mode=1` works if requested.
    """
    dm = 1 if int(drive_mode) else 0
    srp = 1 if int(speed_radius_priority) else 0
    co = max(0, min(2, int(control_orientation)))
    if dm == 1 and co == 1:
        co = 2
    return bytes([dm, 0, srp, 0, co, 0, 0, 0, 0])


def build_follow_mode_params(
    *,
    parallel: bool = False,
    distance_m: float = 2.0,
    angle_deg: int = 0,
    orbit_dir: int = 0,
    routing: int = 0,
) -> bytes:
    """Build official 9-byte `mode_params` for Camera/Follow (`mission_id=1, sub_mode=2`)."""
    mode_b = 1 if parallel else 0
    dist_f = max(0.5, min(6.0, float(distance_m)))
    ang_i = max(-180, min(180, int(angle_deg)))
    return struct.pack("<BfhbB", mode_b, dist_f, ang_i, max(-128, min(127, int(orbit_dir))), max(0, min(255, int(routing))))


# ---------------------------------------------------------------------------
# 3. Official 49-code HMS Fault Reference Table (`docs/hms-fault-codes.en.md`)
# ---------------------------------------------------------------------------

def _fault_entry(
    code: int,
    category: str,
    description: str,
    *,
    blocks_stunts: bool = False,
    blocks_motion: bool = False,
    low_battery: bool = False,
) -> tuple[int, dict[str, Any]]:
    return (
        code,
        {
            "code": code,
            "code_hex": f"0x{code:08X}",
            "category": category,
            "description": description,
            "blocks_stunts": blocks_stunts,
            "blocks_motion": blocks_motion,
            "low_battery": low_battery,
        },
    )


HMS_FAULT_CODES: dict[int, dict[str, Any]] = dict(
    [
        # 0xF001xxxx — System / Storage / Power / Battery
        _fault_entry(0xF0010001, "system", "Insufficient internal-storage space"),
        _fault_entry(0xF0010002, "system", "Insufficient SD-card space"),
        _fault_entry(0xF0010003, "system", "USB mass-storage mode is using the internal disk"),
        _fault_entry(0xF0010004, "power", "Device is charging through a wired connection", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0010005, "power", "Robot battery below 25% (jumps and flips disabled)", blocks_stunts=True, low_battery=True),
        _fault_entry(0xF0010006, "power", "Robot battery below 10% (critical low battery)", blocks_stunts=True, low_battery=True),
        _fault_entry(0xF0010007, "system", "Available space on current storage is below 1 GiB"),
        _fault_entry(0xF0010008, "system", "SD card removed during recording"),
        _fault_entry(0xF0010009, "system", "Device power-off notification", blocks_stunts=True, blocks_motion=True),
        # 0xF002xxxx — Video link
        _fault_entry(0xF0020001, "video", "Weak video-link signal"),
        _fault_entry(0xF0020002, "video", "Severe video-link interference"),
        _fault_entry(0xF0020003, "video", "No video-link data"),
        # 0xF003xxxx — IMU / Motors / Motion / Stand-up
        _fault_entry(0xF0030101, "imu", "No IMU communication feedback for 500 ms", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030102, "imu", "Abnormal IMU data values", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030201, "motor", "No motor communication feedback for 500 ms", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030202, "motor", "Motor temperature exceeds limit", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030203, "motor", "Motor stalled continuously for 1.5s", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030204, "motor", "Motor reports a hardware error code", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030205, "motor", "Sustained joint overload (torque limit exceeded)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030206, "motor", "Sustained overall joint-current overload", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030301, "depth", "DDS timeout without depth frames"),
        _fault_entry(0xF0030401, "motion", "Robot tipped over (grav_z exceeds threshold for 2s)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0030402, "motion", "Control lost (ctrl_cmd stream interrupted >500 ms)"),
        _fault_entry(0xF0030403, "motion", "Flip failed (abnormal attitude or fallen after landing)", blocks_stunts=True),
        _fault_entry(0xF0031001, "motion", "Gimbal reset-command timeout", blocks_stunts=True),
        _fault_entry(0xF0031002, "motion", "Joint reset-command timeout", blocks_stunts=True),
        _fault_entry(0xF0031003, "motion", "Repeated stand-up attempts failed", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0031004, "motion", "Pre-stand wheel self-check abnormal (missing/mismatched wheel)", blocks_stunts=True),
        _fault_entry(0xF0031005, "motion", "Device not activated (stand-up blocked after 5 stand-ups)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0031006, "motion", "Abnormal device inertia during gimbal sweep (possible payload)", blocks_stunts=True),
        _fault_entry(0xF0031007, "motion", "Stationary-standing verification after joint reset failed", blocks_stunts=True, blocks_motion=True),
        # 0xF004xxxx — PMU / Battery pack hardware
        _fault_entry(0xF0040001, "pmu", "Battery-pack overvoltage (OVP)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0040002, "pmu", "Battery-pack undervoltage (UVP)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0040003, "pmu", "Battery-pack overcurrent (OCP)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0040004, "pmu", "Battery-pack overtemperature (OTP)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0040005, "pmu", "Battery-pack undertemperature (LTP)", blocks_stunts=True),
        _fault_entry(0xF0040006, "pmu", "Battery-pack short-circuit protection (SCP)", blocks_stunts=True, blocks_motion=True),
        _fault_entry(0xF0040007, "pmu", "BMS communication error", blocks_stunts=True),
        _fault_entry(0xF0040008, "pmu", "Charging-IC communication error"),
        # 0xF008xxxx — Obstacle avoidance / Collision / Stereo
        _fault_entry(0xF0080001, "nav", "Actual obstacle-avoidance speed exceeds limit"),
        _fault_entry(0xF0080002, "nav", "Ambient light too low for obstacle avoidance"),
        _fault_entry(0xF0080003, "nav", "Obstacle-avoidance software or data abnormal"),
        _fault_entry(0xF0080004, "nav", "Collision-detection service confirmed a collision"),
        _fault_entry(0xF0080005, "nav", "Ambient light too low for automatic stair jumping"),
        _fault_entry(0xF0080006, "nav", "Stereo calibration abnormal (OA and stair jumping unavailable)"),
        _fault_entry(0xF0080007, "nav", "User pitch command exceeds limit (OA restricted)"),
        # 0xF009xxxx / 0xF00Axxxx — Camera & OTA
        _fault_entry(0xF0090001, "camera", "Main camera unavailable"),
        _fault_entry(0xF00A0001, "ota", "Accessory firmware differs from upgrade baseline"),
        _fault_entry(0xF00A0002, "ota", "Firmware upgrade in progress (motion prohibited)", blocks_stunts=True, blocks_motion=True),
    ]
)


def parse_hms_code_int(code: int | str | None) -> int:
    """Normalize an HMS fault code (`0xF0010005`, `'0xF0010005'`, or int) into an unsigned 32-bit int."""
    if code is None:
        return 0
    if isinstance(code, int):
        return code & 0xFFFFFFFF
    s = str(code).strip()
    if not s:
        return 0
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return 0


def decode_hms_fault(code: int | str, *, module_id: int = 0, fallback_message: str = "") -> dict[str, Any]:
    """Decode a 32-bit HMS fault code using the official 49-code table.

    Per Beni-SDK spec (`Complete fault code = (module_id << 16) | fault_code`), if the robot or
    `nebi` reports a 16-bit low code alongside a non-zero `module_id`, reconstruct the full 32-bit code.
    """
    code_int = parse_hms_code_int(code)
    mod_int = int(module_id or 0) & 0xFFFF
    if 0 < code_int <= 0xFFFF and mod_int > 0:
        if mod_int >= 0xF000:
            code_int = (mod_int << 16) | code_int
        elif mod_int <= 0xFF:
            code_int = 0xF0000000 | (mod_int << 16) | code_int
        else:
            code_int = (mod_int << 16) | code_int
    known = HMS_FAULT_CODES.get(code_int)
    if known is not None:
        return dict(known)
    desc = str(fallback_message or "").strip() or f"Unknown HMS fault 0x{code_int:08X}"
    return {
        "code": code_int,
        "code_hex": f"0x{code_int:08X}",
        "category": "unknown",
        "description": desc,
        "blocks_stunts": False,
        "blocks_motion": False,
        "low_battery": False,
    }


def summarize_hms_alerts(alerts: list[Any] | dict[Any, Any] | None) -> dict[str, Any]:
    """Convert `telemetry.hms_alerts` into a structured safety & diagnostic summary."""
    items = list(alerts.values()) if isinstance(alerts, dict) else list(alerts or [])
    decoded: list[dict[str, Any]] = []
    stunt_reasons: list[str] = []
    motion_reasons: list[str] = []
    codes_seen: set[int] = set()

    for al in items:
        if isinstance(al, dict):
            raw_code = al.get("code") or al.get("fault_code") or al.get("code_hex")
            mod_id = int(al.get("module_id", 0) or 0)
            inst = int(al.get("instance_id", al.get("instance", 0)) or 0)
            sev = al.get("severity", "")
            msg_en = str(al.get("message_en") or al.get("message") or "")
            ts = float(al.get("ts", al.get("timestamp", 0.0)) or 0.0)
        else:
            raw_code = getattr(al, "code", None) or getattr(al, "fault_code", None)
            mod_id = int(getattr(al, "module_id", 0) or 0)
            inst = int(getattr(al, "instance_id", getattr(al, "instance", 0)) or 0)
            sev = getattr(al, "severity", "")
            msg_en = str(getattr(al, "message_en", "") or "")
            ts = float(getattr(al, "ts", getattr(al, "timestamp", 0.0)) or 0.0)
        info = decode_hms_fault(raw_code, module_id=mod_id, fallback_message=msg_en)
        code_int = info["code"]
        if code_int == 0:
            continue
        codes_seen.add(code_int)
        entry = {
            **info,
            "module_id": mod_id,
            "instance_id": inst,
            "severity": sev,
            "ts": round(ts, 2) if ts else 0.0,
        }
        decoded.append(entry)
        if info["blocks_stunts"]:
            stunt_reasons.append(f"{info['code_hex']}: {info['description']}")
        if info["blocks_motion"]:
            motion_reasons.append(f"{info['code_hex']}: {info['description']}")

    return {
        "count": len(decoded),
        "active": decoded,
        "stunts_blocked": bool(stunt_reasons),
        "stunt_block_reason": "; ".join(stunt_reasons),
        "motion_blocked": bool(motion_reasons),
        "motion_block_reason": "; ".join(motion_reasons),
        "low_battery_25": 0xF0010005 in codes_seen,
        "low_battery_10": 0xF0010006 in codes_seen,
        "collision_active": 0xF0080004 in codes_seen,
        "flip_failed_active": 0xF0030403 in codes_seen,
        "tipped_over_active": 0xF0030401 in codes_seen,
    }


# ---------------------------------------------------------------------------
# 4. Official Manual Runtime Parameters (`/cmd/parameter/*`) & Tracking Params
# ---------------------------------------------------------------------------

MANUAL_PARAM_SPECS: dict[int, dict[str, Any]] = {
    1: {"id": 1, "name": "max_speed_mps", "label": "Maximum speed", "unit": "m/s", "min": 0.0, "max": 8.0},
    2: {"id": 2, "name": "max_turn_deg_s", "label": "Maximum turning angular velocity", "unit": "deg/s", "min": 30.0, "max": 250.0},
    3: {"id": 3, "name": "accel_response", "label": "Acceleration response", "unit": "level", "min": 1.0, "max": 3.0, "allowed": (1.0, 2.0, 3.0)},
    16: {"id": 16, "name": "chassis_coord_weight", "label": "Body/chassis coordination weight", "unit": "ratio", "min": 0.0, "max": 1.0},
    17: {"id": 17, "name": "filter_param", "label": "Filter parameter", "unit": "alpha", "min": 0.01, "max": 1.0},
    18: {"id": 18, "name": "min_turn_setting", "label": "Minimum-turn setting", "unit": "bool", "min": 0.0, "max": 1.0, "allowed": (0.0, 1.0)},
}

MANUAL_PARAM_BY_NAME: dict[str, int] = {spec["name"]: pid for pid, spec in MANUAL_PARAM_SPECS.items()}

TRACKING_PARAM_HUMAN_HEIGHT_ID = 1  # 0.1..3.0 m (reference human height for distance estimation)
TRACKING_PARAM_UWB_FOLLOW_ID = 2    # 0.0=off, 1.0=on (remote-controller positioning in Follow)

# Reference human height (tracking param 1) per household member, from the roster (`reference_height_m`).
HOUSEHOLD_REFERENCE_HEIGHT_M: dict[str, float] = {
    pid: float(m["reference_height_m"]) for pid, m in HOUSEHOLD_MEMBERS.items()
}


def validate_manual_param(param_id: int, value: float) -> tuple[bool, str]:
    """Validate an official Manual runtime parameter before sending `/cmd/parameter/update_req`."""
    spec = MANUAL_PARAM_SPECS.get(int(param_id))
    if spec is None:
        return False, f"Unsupported manual param_id={param_id} (valid: {sorted(MANUAL_PARAM_SPECS)})"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False, f"Invalid non-numeric value {value!r}"
    if not math.isfinite(v):
        return False, "Parameter value must be finite (NaN/Inf rejected)"
    if v < spec["min"] or v > spec["max"]:
        return False, f"{spec['name']} value {v} out of range [{spec['min']}, {spec['max']}]"
    allowed = spec.get("allowed")
    if allowed is not None and all(abs(v - a) > 1e-4 for a in allowed):
        return False, f"{spec['name']} value {v} must be one of {allowed}"
    return True, ""


async def query_manual_params(client: Any, param_ids: list[int] | None = None, *, timeout: float = 1.2) -> dict[str, Any]:
    """Query official Manual runtime parameters (`mode_type=1`) over Zenoh `/cmd/parameter/query_req`."""
    bus = getattr(client, "_bus", None) or getattr(getattr(client, "system", None), "_bus", None)
    if bus is None or not getattr(bus, "is_open", True):
        return {"ok": False, "error": "Robot Zenoh bus unavailable", "params": {}}
    ids = list(param_ids) if param_ids else sorted(MANUAL_PARAM_SPECS.keys())
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for pid in ids:
        spec = MANUAL_PARAM_SPECS.get(int(pid))
        name = spec["name"] if spec else f"param_{pid}"
        try:
            rsp = await bus.request(
                "/cmd/parameter/query_req",
                "/cmd/parameter/query_rsp",
                timeout=timeout,
                mode_type=1,
                param_id=int(pid),
            )
            ret = int(getattr(rsp.data, "ret_code", -1))
            if ret == 0:
                val = round(float(getattr(rsp.data, "param_value", 0.0)), 4)
                results[name] = {"param_id": int(pid), "value": val, "unit": spec["unit"] if spec else ""}
            else:
                errors[name] = f"ret_code={ret}"
        except Exception as exc:
            errors[name] = str(exc)
    return {"ok": bool(results) and not errors, "params": results, "errors": errors}


async def update_manual_param(
    client: Any,
    param_id: int | str,
    value: float,
    *,
    confirm_readback: bool = True,
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Update an official Manual parameter (`mode_type=1`) with SDK-required validation & post-write readback."""
    pid = MANUAL_PARAM_BY_NAME.get(str(param_id).strip().lower(), -1) if isinstance(param_id, str) and not param_id.isdigit() else int(param_id)
    ok, err = validate_manual_param(pid, value)
    if not ok:
        return {"ok": False, "param_id": pid, "error": err}

    bus = getattr(client, "_bus", None) or getattr(getattr(client, "system", None), "_bus", None)
    if bus is None or not getattr(bus, "is_open", True):
        return {"ok": False, "param_id": pid, "error": "Robot Zenoh bus unavailable"}

    val_f = float(value)
    try:
        rsp = await bus.request(
            "/cmd/parameter/update_req",
            "/cmd/parameter/update_rsp",
            timeout=timeout,
            mode_type=1,
            param_id=pid,
            param_value=val_f,
        )
        ret = int(getattr(rsp.data, "ret_code", -1))
    except Exception as exc:
        return {"ok": False, "param_id": pid, "error": f"update_req failed: {exc}"}

    if ret != 0:
        ret_lbl = {1: "invalid", 2: "unsupported", 3: "storage_error"}.get(ret, f"ret_code={ret}")
        return {"ok": False, "param_id": pid, "ret_code": ret, "error": f"Robot rejected update ({ret_lbl})"}

    confirmed_val: float | None = None
    if confirm_readback:
        q = await query_manual_params(client, [pid], timeout=timeout)
        spec_name = MANUAL_PARAM_SPECS[pid]["name"]
        if spec_name in q.get("params", {}):
            confirmed_val = float(q["params"][spec_name]["value"])

    return {
        "ok": True,
        "param_id": pid,
        "name": MANUAL_PARAM_SPECS[pid]["name"],
        "requested_value": val_f,
        "confirmed_value": confirmed_val,
        "ret_code": 0,
    }


async def set_tracking_human_height(client: Any, height_m: float, *, timeout: float = 1.5) -> dict[str, Any]:
    """Set official `/cmd/tracking/param_update_req` `param_id=1` (reference human height, 0.1..3.0 m)."""
    h = float(height_m)
    if not math.isfinite(h) or h < 0.1 or h > 3.0:
        return {"ok": False, "error": f"height_m={height_m} out of official range [0.1, 3.0]"}
    tr = getattr(client, "tracking", None)
    if tr is None or not hasattr(tr, "update_tracking_param"):
        return {"ok": False, "error": "Robot tracking controller unavailable"}
    try:
        res = await tr.update_tracking_param(param_id=TRACKING_PARAM_HUMAN_HEIGHT_ID, value=h, timeout=timeout)
        ret = int(res.get("ret_code", -1)) if isinstance(res, dict) else 0
        return {"ok": ret == 0, "param_id": TRACKING_PARAM_HUMAN_HEIGHT_ID, "height_m": round(h, 2), "ret_code": ret}
    except Exception as exc:
        return {"ok": False, "param_id": TRACKING_PARAM_HUMAN_HEIGHT_ID, "error": str(exc)}


async def set_tracking_uwb_follow(client: Any, enabled: bool, *, timeout: float = 1.5) -> dict[str, Any]:
    """Set official `/cmd/tracking/param_update_req` `param_id=2` (UWB remote-controller follow switch 0.0/1.0)."""
    tr = getattr(client, "tracking", None)
    if tr is None or not hasattr(tr, "update_tracking_param"):
        return {"ok": False, "error": "Robot tracking controller unavailable"}
    val = 1.0 if enabled else 0.0
    try:
        res = await tr.update_tracking_param(param_id=TRACKING_PARAM_UWB_FOLLOW_ID, value=val, timeout=timeout)
        ret = int(res.get("ret_code", -1)) if isinstance(res, dict) else 0
        return {"ok": ret == 0, "param_id": TRACKING_PARAM_UWB_FOLLOW_ID, "enabled": bool(enabled), "ret_code": ret}
    except Exception as exc:
        return {"ok": False, "param_id": TRACKING_PARAM_UWB_FOLLOW_ID, "error": str(exc)}


# Calibrated indoor living-room Manual runtime parameters for LZ110 (vs factory 3.0 m/s / 170 deg/s / 0.025 filter):
# - max_speed_mps=1.10: smooth, high-resolution stick control around furniture & kids
# - max_turn_deg_s=125.0: crisp yaw without carpet overshoot
# - accel_response=1.0: gentle soft acceleration ramp
# - filter_param=0.14: cuts 50 Hz joystick lag from ~800 ms (0.025) to ~140 ms (5.5x tighter closed-loop control!)
# - min_turn_setting=1.0: tightest minimum turning radius around toys & dining chairs
INDOOR_MANUAL_PARAMS: dict[int, float] = {
    1: 1.10,   # max_speed_mps
    2: 125.0,  # max_turn_deg_s
    3: 1.0,    # accel_response (soft)
    17: 0.14,  # filter_param (responsive steering filter)
    18: 1.0,   # min_turn_setting (tight turn radius)
}


async def apply_indoor_steering_profile(
    client: Any,
    *,
    overrides: dict[int, float] | None = None,
    timeout: float = 1.2,
) -> dict[str, Any]:
    """Apply calm, responsive indoor steering parameters over Zenoh `/cmd/parameter/update_req`."""
    targets = dict(INDOOR_MANUAL_PARAMS)
    if overrides:
        targets.update({int(k): float(v) for k, v in overrides.items()})
    applied: dict[str, float] = {}
    failed: dict[str, str] = {}
    for pid, val in targets.items():
        res = await update_manual_param(client, pid, val, confirm_readback=False, timeout=timeout)
        name = MANUAL_PARAM_SPECS.get(pid, {}).get("name", f"param_{pid}")
        if res.get("ok"):
            applied[name] = float(val)
        else:
            failed[name] = str(res.get("error") or "failed")
    return {"ok": bool(applied) and not failed, "applied": applied, "failed": failed}
