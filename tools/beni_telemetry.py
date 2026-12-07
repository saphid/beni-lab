#!/usr/bin/env python3
"""Pure-stdlib Protobuf telemetry decoder for Mondo Robotics Beni (lz110).

Schemas are extracted directly from embedded `FileDescriptorProto` descriptors
in `V26.10.28.04` firmware (`md_videotrans`, verified identical in `md_busmon`
and `md_blackbox_viewer`). Enum names, bitmasks, and physical units are
verified against `V26.10.28.04` producer/consumer binaries (`md_sys`,
`md_control`, `md_camera_a350`, `md_audio`, `md_function_v2`, `md_netmanager`,
`md_videotrans`, `tracking_select_wait`, `hmsctl`, and `/md/etc/hms/fault_lookup.json`).

Pure Python standard library only (`python3 -I` compatible, zero third-party
dependencies, no `eval`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Exceptions & Limits
# ---------------------------------------------------------------------------

MAX_PAYLOAD_BYTES = 16 * 1024 * 1024  # 16 MiB defensive cap (matches md_netmanager)
MAX_REPEATED_ITEMS = 65536


class TelemetryDecodeError(ValueError):
    """Raised when a telemetry protobuf payload is malformed or truncated."""


# ---------------------------------------------------------------------------
# Topic Constants
# ---------------------------------------------------------------------------

TOPIC_PMU_OSD_STATUS = "device/status/pmu/osd_status"
TOPIC_ROBOT_STATUS = "device/status/robot/status"
TOPIC_STORAGE_STATUS = "device/status/storage/status"
TOPIC_CAMERA_STATUS = "device/status/camera/status"
TOPIC_CAMERA_CAPTURE_CONTROLS = "device/status/camera/capture_controls"
TOPIC_SCHEDULER_STATUS = "device/status/scheduler/status"
TOPIC_AUDIO_STATUS = "device/status/audio/status"
TOPIC_MIC_STATUS = "device/status/mic/status"
TOPIC_TRACKING_STATUS = "device/status/tracking/status"
TOPIC_TRACKING_TARGET_DATA = "device/data/tracking/target_data"
TOPIC_VT_PERF_DATA = "device/data/vt/perf_data"
TOPIC_VOICE_LANGUAGE = "device/status/capability/voice_language"
TOPIC_HMS_ACTIVE_SNAPSHOT = "device/status/hms/active_snapshot"
TOPIC_HMS_EVENT_BROADCAST = "device/status/hms/event_broadcast"


# ---------------------------------------------------------------------------
# Firmware-Verified Enums, Bitmasks & Lookup Tables (V26.10.28.04)
# ---------------------------------------------------------------------------

# Verified from md_sys .rodata @ 0x58098c & /md/etc/hms/fault_lookup.json
PMU_ABNORMAL_FLAG_BITS: dict[int, str] = {
    0: "PACK_OVP",
    1: "PACK_UVP",
    2: "PACK_OCP",
    3: "PACK_OTP",
    4: "PACK_LTP",
    5: "PACK_SCP",
    6: "BMS_COMM_ERR",
    7: "CHGIC_COMM_ERR",
}

# Verified from ControlCtrlCmd.loco_profile / open_ineb
ROBOT_SPORT_MODES: dict[int, str] = {
    0: "CHILL",
    1: "NORMAL",
    2: "SPORT",
}

# Verified from md_sys storage publisher
STORAGE_TYPES: dict[int, str] = {
    0: "INTERNAL",
    1: "SD_CARD",
}

# Verified from md_camera_a350 / cam_cli
CAMERA_REC_STATES: dict[int, str] = {
    0: "IDLE",
    1: "RECORDING",
    2: "FAULT",
}

# Verified from md_camera_a350 capture_controls (live Auto=1; Pro/Manual=2)
CAPTURE_CONTROL_MODES: dict[int, str] = {
    0: "UNSPECIFIED",
    1: "AUTO",
    2: "MANUAL",
}

# Verified from md_function_v2 config_p0.json ("camera_manual") & scheduler/mod.rs
SCHEDULER_MODES: dict[int, str] = {
    0: "IDLE",
    1: "CAMERA",
}

SCHEDULER_CAMERA_SUB_MODES: dict[int, str] = {
    0: "MANUAL",
}

# Verified from md_audio mic_service.cpp (0x4379c4 CMP #2, 0x437a4c CMP #1)
MIC_ACTIVE_KINDS: dict[int, str] = {
    0: "NONE",
    1: "BUILTIN",
    2: "BLUETOOTH",
}

# Verified from tracking_select_wait (0x40226c..0x4022c8)
TRACKING_STATUSES: dict[int, str] = {
    0: "IDLE",
    1: "TRACKING",
    2: "LOST",
}

TRACKING_TARGET_TYPES: dict[int, str] = {
    0: "PERSON",
    1: "DOG",
}

TRACKING_ID_NONE = 255

# Verified from md_videotrans ucp/src/ucp.c
VT_UCP_CONN_STATES: dict[int, str] = {
    0: "DISCONNECTED",
    1: "CONNECTED",
}

# Verified from md_audio @ 0x4dd270 (CMP w0, #1 -> "zh-CN", else "en-US")
VOICE_LANGUAGES: dict[int, str] = {
    0: "UNSPECIFIED",
    1: "zh-CN",
    2: "en-US",
}

VOICE_LANGUAGE_MASK_BITS: dict[int, str] = {
    0: "zh-CN",
    1: "en-US",
}

# Verified from hmsctl @ 0x26a70 (CMP #2 -> READY, CMP #1 -> RECOVERING, else INVALID)
HMS_RECOVERY_STATES: dict[int, str] = {
    0: "INVALID",
    1: "RECOVERING",
    2: "READY",
}

# Verified from hmsctl ("severity 0-3" / "InfoWarningErrorFatal")
HMS_SEVERITIES: dict[int, str] = {
    0: "Info",
    1: "Warning",
    2: "Error",
    3: "Fatal",
}

# Verified from /md/etc/hms/fault_lookup.json ("modules")
HMS_MODULES: dict[int, str] = {
    0xF001: "system",
    0xF002: "video_trans",
    0xF003: "control",
    0xF004: "battery",
    0xF005: "dongle_4g",
    0xF006: "remote",
    0xF007: "freezer",
    0xF008: "perception",
    0xF009: "imaging",
    0xF00A: "upgrade",
}

# Key fault code names from /md/etc/hms/fault_lookup.json + Mondo Beni-SDK HMS table
HMS_FAULT_NAMES: dict[int, str] = {
    0xF0010001: "storage_low",
    0xF0010002: "sd_low",
    0xF0010003: "usb_storage_in_use",
    0xF0010004: "wired_charging",
    0xF0010005: "battery_below_25_percent",
    0xF0010006: "battery_below_10_percent",
    0xF0010007: "active_storage_below_1gib",
    0xF0010008: "sd_removed_during_recording",
    0xF0010009: "battery_power_down",
    0xF0010010: "fan_abnormal",
    0xF0010011: "system_over_temperature",
    0xF0010012: "log_export_in_progress",
    0xF0020001: "signal_weak",
    0xF0020002: "signal_interference",
    0xF0020003: "signal_no_liveview_data",
    0xF0030101: "pnc_imu_offline",
    0xF0030102: "pnc_imu_data_abnormal",
    0xF0030201: "pnc_motor_offline",
    0xF0030202: "pnc_motor_over_temp",
    0xF0030203: "pnc_motor_stall",
    0xF0030204: "pnc_motor_hw_error",
    0xF0030205: "pnc_motor_overcurrent_standup",
    0xF0030206: "pnc_total_current_overload",
    0xF0030301: "pnc_depth_offline",
    0xF0030401: "pnc_fall_overtilt",
    0xF0030402: "pnc_rc_lost",
    0xF0030403: "pnc_flip_failed",
    0xF0031001: "pnc_gimbal_homing_timeout",
    0xF0031002: "pnc_joint_reset_failed",
    0xF0031003: "pnc_recover_failed",
    0xF0031004: "pnc_wheel_check_failed",
    0xF0031005: "pnc_unactivated_stand_limit",
    0xF0031006: "pnc_payload_overload",
    0xF0031007: "pnc_joint_reset_verification_failed",
    0xF0040001: "pack_ovp",
    0xF0040002: "pack_uvp",
    0xF0040003: "pack_ocp",
    0xF0040004: "pack_otp",
    0xF0040005: "pack_ltp",
    0xF0040006: "pack_scp",
    0xF0040007: "bms_comm_err",
    0xF0040008: "chgic_comm_err",
    0xF0040009: "pack_health_low",
    0xF004000A: "pack_permanent_failure",
    0xF0080001: "obstacle_avoidance_speed_exceeded",
    0xF0080002: "obstacle_avoidance_low_light",
    0xF0080003: "obstacle_avoidance_software_data_error",
    0xF0080004: "collision_detected",
    0xF0080005: "jump_auto_low_light",
    0xF0080006: "obstacle_avoidance_stereo_calibration_abnormal",
    0xF0080007: "obstacle_avoidance_pitch_command_exceeded",
    0xF008000C: "obstacle_avoidance_grass_environment_hint",
    0xF0090001: "main_camera_unavailable",
    0xF0090002: "lens_soiling_detected",
    0xF0090003: "soiling_detection_unavailable",
    0xF0090004: "otp_calibration_files_missing",
    0xF00A0001: "firmware_version_mismatch",
    0xF00A0002: "upgrade_in_progress",
}

HMS_RECOVERY_HINTS: dict[str, str] = {
    "info": "Informational: no action needed.",
    "auto": "Clears automatically once resolved; restart robot if persistent.",
    "confirm": "Requires explicit acknowledgment to clear.",
    "user": "Requires fixing the underlying hardware/storage condition, then clearing.",
}

_HMS_FW_INSTANCE_PARTS: dict[int, str] = {
    0x0200: "hip motor",
    0x0201: "knee motor",
    0x0202: "wheel motor",
    0x023F: "gimbal motor",
    0x0300: "X5 main controller",
    0x0301: "A350 vision SoC",
    0x0500: "power board (PMU)",
    0x0701: "remote UWB radio",
    0x0702: "remote MCU",
    0x0A00: "battery BMS",
}
_HMS_IMU_INSTANCE_PARTS: dict[int, str] = {0: "gimbal", 1: "body"}

# (recovery_kind, English summary, optional instance->component map)
# Cross-checked against Mondo-Robotics/Beni-SDK hms-fault-codes.en.md and lukaville/nebi (Apache-2.0).
HMS_FAULT_CATALOG: dict[int, tuple[str, str, dict[int, str] | None]] = {
    0xF0010001: ("info", "Internal storage running low.", None),
    0xF0010002: ("info", "SD card running low.", None),
    0xF0010003: ("auto", "Storage mounted over USB; some functions paused.", None),
    0xF0010004: ("auto", "Charging cable plugged in; standing up blocked.", None),
    0xF0010005: ("auto", "Battery under 25%; jumps restricted.", None),
    0xF0010006: ("auto", "Battery under 10%; driving restricted.", None),
    0xF0010007: ("user", "Available space on active storage below 1 GiB.", None),
    0xF0010008: ("auto", "SD card removed during recording.", None),
    0xF0010009: ("info", "Robot is powering off.", None),
    0xF0010010: ("auto", "Cooling fan fault.", None),
    0xF0010011: ("auto", "System over-temperature.", None),
    0xF0010012: ("auto", "Log export in progress.", None),
    0xF0020001: ("auto", "Video link weak.", None),
    0xF0020002: ("auto", "Video link interference.", None),
    0xF0020003: ("auto", "Video link failed (no liveview data).", None),
    0xF0030101: ("info", "Orientation sensor (IMU) offline.", _HMS_IMU_INSTANCE_PARTS),
    0xF0030102: ("info", "Orientation sensor (IMU) data abnormal.", _HMS_IMU_INSTANCE_PARTS),
    0xF0030201: ("info", "Motor offline.", None),
    0xF0030202: ("info", "Motor over-temperature.", None),
    0xF0030203: ("info", "Motor/joint stalled or blocked.", {6: "gimbal"}),
    0xF0030204: ("info", "Motor hardware fault.", None),
    0xF0030205: ("info", "Motor overcurrent during stand-up.", None),
    0xF0030206: ("info", "Total motor current overload.", None),
    0xF0030301: ("auto", "Depth camera timeout (no depth frames).", None),
    0xF0030401: ("info", "Robot tipped over / overtilt.", None),
    0xF0030402: ("info", "Control stream interrupted (ctrl_cmd lost).", None),
    0xF0030403: ("info", "Flip failed (abnormal attitude).", None),
    0xF0031001: ("confirm", "Gimbal could not return home.", None),
    0xF0031002: ("user", "Legs could not return home.", None),
    0xF0031003: ("user", "Stand-up failed; fold robot flat and free legs.", None),
    0xF0031004: ("info", "Wheel fault.", None),
    0xF0031005: ("user", "Robot is not activated.", None),
    0xF0031006: ("info", "Abnormal device inertia (check top payload).", None),
    0xF0031007: ("confirm", "Legs could not return home; retry on flat ground.", None),
    0xF0040001: ("auto", "Battery over-voltage protection (OVP).", None),
    0xF0040002: ("auto", "Battery under-voltage protection (UVP).", None),
    0xF0040003: ("auto", "Battery over-current protection (OCP).", None),
    0xF0040004: ("auto", "Battery over-temperature protection (OTP).", None),
    0xF0040005: ("auto", "Battery low-temperature protection (LTP).", None),
    0xF0040006: ("auto", "Battery short-circuit protection (SCP).", None),
    0xF0040007: ("auto", "BMS communication error.", None),
    0xF0040008: ("auto", "Charger IC communication error.", None),
    0xF0040009: ("info", "Battery health low.", None),
    0xF004000A: ("user", "Battery permanent failure.", None),
    0xF0080001: ("auto", "Obstacle avoidance limited at current speed.", None),
    0xF0080002: ("auto", "Obstacle avoidance limited in low light.", None),
    0xF0080003: ("auto", "Obstacle avoidance unavailable.", None),
    0xF0080004: ("auto", "Bump detected.", None),
    0xF0080005: ("auto", "Too dark for automatic stair climbing.", None),
    0xF0080006: ("auto", "Obstacle avoidance & auto-jump disabled: stereo calibration abnormal.", None),
    0xF0080007: ("auto", "Obstacle avoidance limited while pitched.", None),
    0xF008000C: ("info", "Obstacle avoidance restricting driving.", None),
    0xF0090001: ("auto", "Main camera unavailable.", None),
    0xF0090002: ("auto", "Lens soiling/fog detected.", None),
    0xF0090003: ("auto", "Soiling detection unavailable.", None),
    0xF0090004: ("auto", "Camera OTP calibration files missing.", None),
    0xF00A0001: ("confirm", "Firmware version mismatch across modules.", _HMS_FW_INSTANCE_PARTS),
    0xF00A0002: ("auto", "Firmware upgrade in progress.", None),
}

# Verified from V26.10.28.04 md_hmsd @ 0xbb608 & hmsctl @ 0x2694c / 0x27848 (1-based)
HMS_EVENT_KINDS: dict[int, str] = {
    0: "INVALID",
    1: "ASSERT",
    2: "CLEAR",
    3: "UPDATE",
}

# Verified from V26.10.28.04 hmsctl @ 0x26a30 (1-based)
HMS_EVENT_ORIGINS: dict[int, str] = {
    0: "INVALID",
    1: "LIVE",
    2: "RESYNC",
    3: "LEASE_EXPIRE",
}


def describe_hms_fault(fault_code: int, instance_id: int = 0) -> dict[str, str]:
    """Return recovery kind, plain-English summary, and hint for an HMS fault code."""
    code = fault_code & 0xFFFFFFFF
    entry = HMS_FAULT_CATALOG.get(code)
    if entry is None:
        mod_prefix = (code >> 16) & 0xFFFF
        mod_name = HMS_MODULES.get(mod_prefix, f"0x{mod_prefix:04X}")
        return {
            "recovery": "",
            "summary": f"Unknown {mod_name} fault 0x{code:08X}",
            "recovery_hint": "",
        }
    recovery, summary, parts = entry
    if parts and instance_id in parts:
        summary = f"{summary} ({parts[instance_id]})"
    return {
        "recovery": recovery,
        "summary": summary,
        "recovery_hint": HMS_RECOVERY_HINTS.get(recovery, ""),
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Protobuf Wire Helpers
# ---------------------------------------------------------------------------


def _enum_name(table: dict[int, str], value: int) -> str:
    return table.get(value, f"UNKNOWN({value})")


def _decode_bitmask(bit_table: dict[int, str], mask: int) -> list[str]:
    names: list[str] = []
    if mask == 0:
        return names
    for bit in sorted(bit_table):
        if mask & (1 << bit):
            names.append(bit_table[bit])
    known_mask = 0
    for bit in bit_table:
        known_mask |= 1 << bit
    unknown_bits = mask & ~known_mask
    bit_idx = 0
    while unknown_bits:
        if unknown_bits & 1:
            names.append(f"BIT_{bit_idx}")
        unknown_bits >>= 1
        bit_idx += 1
    return names


def _ensure_bytes(buf: Any) -> bytes:
    if isinstance(buf, bytes):
        raw = buf
    elif isinstance(buf, (bytearray, memoryview)):
        raw = bytes(buf)
    else:
        raise TelemetryDecodeError(f"expected bytes-like payload, got {type(buf).__name__}")
    if len(raw) > MAX_PAYLOAD_BYTES:
        raise TelemetryDecodeError(f"payload length {len(raw)} exceeds {MAX_PAYLOAD_BYTES} bytes")
    return raw


def decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode an unsigned base-128 protobuf varint (up to uint64)."""
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        if shift == 63 and b > 0x01:
            raise TelemetryDecodeError("varint exceeds uint64 range")
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise TelemetryDecodeError("varint overflow (>10 bytes)")
    raise TelemetryDecodeError("truncated varint")


def zigzag_decode_32(val: int) -> int:
    """Decode a protobuf sint32 (32-bit ZigZag)."""
    v = val & 0xFFFFFFFF
    return (v >> 1) ^ -(v & 1)


def decode_float32(raw: bytes) -> float | None:
    if len(raw) != 4:
        raise TelemetryDecodeError(f"expected 4 bytes for float32, got {len(raw)}")
    val = struct.unpack("<f", raw)[0]
    return val if math.isfinite(val) else None


def _format_mac(raw: bytes) -> str:
    if len(raw) == 6:
        return ":".join(f"{b:02X}" for b in raw)
    return raw.hex()


def _parse_packed_varints(buf: bytes) -> list[int]:
    pos = 0
    n = len(buf)
    out: list[int] = []
    while pos < n:
        if len(out) >= MAX_REPEATED_ITEMS:
            raise TelemetryDecodeError("repeated field exceeds maximum item count")
        val, pos = decode_varint(buf, pos)
        out.append(val)
    return out


def _unknown_field_record(fnum: int, wtype: int, val: Any) -> dict[str, Any]:
    if isinstance(val, bytes):
        return {"field": fnum, "wire_type": wtype, "hex": val.hex()}
    return {"field": fnum, "wire_type": wtype, "value": int(val)}


def pb_parse_fields(
    buf: bytes, *, allow_truncated: bool = False
) -> tuple[list[tuple[int, int, Any]], bool]:
    """Parse protobuf wire fields.

    Always rejects structural wire errors (field number 0, unsupported wire types
    3/4/6/7, varint > uint64). When `allow_truncated=True`, stops cleanly at an
    incomplete trailing field and returns `truncated=True`.
    """
    pos = 0
    n = len(buf)
    fields: list[tuple[int, int, Any]] = []
    truncated = False

    while pos < n:
        try:
            tag, next_pos = decode_varint(buf, pos)
        except TelemetryDecodeError as exc:
            if allow_truncated and "truncated" in str(exc):
                truncated = True
                break
            raise

        fnum = tag >> 3
        wtype = tag & 0x07
        if fnum == 0:
            raise TelemetryDecodeError("invalid protobuf field number 0")
        if wtype not in (0, 1, 2, 5):
            raise TelemetryDecodeError(f"unsupported protobuf wire type {wtype} on field {fnum}")

        if wtype == 0:
            try:
                val, next_pos = decode_varint(buf, next_pos)
            except TelemetryDecodeError as exc:
                if allow_truncated and "truncated" in str(exc):
                    truncated = True
                    break
                raise
        elif wtype == 1:
            if next_pos + 8 > n:
                if allow_truncated:
                    truncated = True
                    break
                raise TelemetryDecodeError(f"truncated fixed64 on field {fnum}")
            val = buf[next_pos : next_pos + 8]
            next_pos += 8
        elif wtype == 2:
            try:
                ln, next_pos = decode_varint(buf, next_pos)
            except TelemetryDecodeError as exc:
                if allow_truncated and "truncated" in str(exc):
                    truncated = True
                    break
                raise
            if ln > MAX_PAYLOAD_BYTES:
                raise TelemetryDecodeError(f"length-delimited field {fnum} exceeds limit ({ln})")
            if next_pos + ln > n:
                if allow_truncated:
                    truncated = True
                    break
                raise TelemetryDecodeError(
                    f"truncated length-delimited field {fnum}: need {ln} bytes, have {n - next_pos}"
                )
            val = buf[next_pos : next_pos + ln]
            next_pos += ln
        else:  # wtype == 5
            if next_pos + 4 > n:
                if allow_truncated:
                    truncated = True
                    break
                raise TelemetryDecodeError(f"truncated fixed32 on field {fnum}")
            val = buf[next_pos : next_pos + 4]
            next_pos += 4

        fields.append((fnum, wtype, val))
        pos = next_pos

    return fields, truncated


def _decode_wire_header(buf: bytes) -> dict[str, Any]:
    """Decode `md.protocol.common.WireHeader` ({1: uint32 seq_num})."""
    fields, _ = pb_parse_fields(buf, allow_truncated=False)
    header: dict[str, Any] = {"seq_num": 0}
    unknown: list[dict[str, Any]] = []
    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            header["seq_num"] = int(val)
        else:
            unknown.append(_unknown_field_record(fnum, wtype, val))
    if unknown:
        header["unknown_fields"] = unknown
    return header


def _unwrap_envelope(
    plaintext: bytes, *, allow_truncated: bool = False
) -> tuple[dict[str, Any], bytes, bool, list[dict[str, Any]], dict[str, int] | None]:
    """Unwrap outer telemetry envelope: field 1 = WireHeader (optional), field 2 = data.

    When `allow_truncated=True`, if field 2's length prefix declares more bytes
    than remain in `plaintext`, returns the available prefix of field 2 together
    with `truncated=True` and truncation metadata.
    """
    raw = _ensure_bytes(plaintext)
    pos = 0
    n = len(raw)
    header: dict[str, Any] = {"seq_num": 0}
    data_chunks: list[bytes] = []
    unknown_outer: list[dict[str, Any]] = []
    truncated = False
    trunc_info: dict[str, int] | None = None

    while pos < n:
        try:
            tag, next_pos = decode_varint(raw, pos)
        except TelemetryDecodeError as exc:
            if allow_truncated and "truncated" in str(exc):
                truncated = True
                break
            raise

        fnum = tag >> 3
        wtype = tag & 0x07
        if fnum == 0:
            raise TelemetryDecodeError("invalid outer protobuf field number 0")
        if wtype not in (0, 1, 2, 5):
            raise TelemetryDecodeError(f"unsupported outer protobuf wire type {wtype} on field {fnum}")

        if wtype == 0:
            try:
                val, next_pos = decode_varint(raw, next_pos)
            except TelemetryDecodeError as exc:
                if allow_truncated and "truncated" in str(exc):
                    truncated = True
                    break
                raise
            unknown_outer.append(_unknown_field_record(fnum, wtype, val))
            pos = next_pos
        elif wtype == 1:
            if next_pos + 8 > n:
                if allow_truncated:
                    truncated = True
                    break
                raise TelemetryDecodeError(f"truncated outer fixed64 on field {fnum}")
            unknown_outer.append(_unknown_field_record(fnum, wtype, raw[next_pos : next_pos + 8]))
            pos = next_pos + 8
        elif wtype == 5:
            if next_pos + 4 > n:
                if allow_truncated:
                    truncated = True
                    break
                raise TelemetryDecodeError(f"truncated outer fixed32 on field {fnum}")
            unknown_outer.append(_unknown_field_record(fnum, wtype, raw[next_pos : next_pos + 4]))
            pos = next_pos + 4
        else:  # wtype == 2
            try:
                ln, next_pos = decode_varint(raw, next_pos)
            except TelemetryDecodeError as exc:
                if allow_truncated and "truncated" in str(exc):
                    truncated = True
                    break
                raise
            if ln > MAX_PAYLOAD_BYTES:
                raise TelemetryDecodeError(f"outer length-delimited field {fnum} exceeds limit ({ln})")
            if next_pos + ln > n:
                if allow_truncated:
                    truncated = True
                    if fnum == 2:
                        avail = raw[next_pos:n]
                        data_chunks.append(avail)
                        trunc_info = {
                            "declared_data_bytes": ln,
                            "available_data_bytes": len(avail),
                        }
                    break
                raise TelemetryDecodeError(
                    f"truncated outer field {fnum}: need {ln} bytes, have {n - next_pos}"
                )
            chunk = raw[next_pos : next_pos + ln]
            pos = next_pos + ln
            if fnum == 1:
                header = _decode_wire_header(chunk)
            elif fnum == 2:
                data_chunks.append(chunk)
            else:
                unknown_outer.append(_unknown_field_record(fnum, wtype, chunk))

    return header, b"".join(data_chunks), truncated, unknown_outer, trunc_info


def _build_result(
    topic: str,
    message_name: str,
    header: dict[str, Any],
    data: dict[str, Any],
    truncated: bool,
    unknown_outer: list[dict[str, Any]],
    unknown_data: list[dict[str, Any]],
    trunc_info: dict[str, int] | None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "topic": topic,
        "message": message_name,
        "header": header,
        "data": data,
        "truncated": truncated,
    }
    if trunc_info is not None:
        res["truncation"] = trunc_info
    if unknown_outer:
        res["unknown_outer_fields"] = unknown_outer
    if unknown_data:
        res["unknown_fields"] = unknown_data
    return res


def _fmt_float(val: Any, fmt: str, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return f"{format(val, fmt)}{suffix}"
    return "n/a"


# ---------------------------------------------------------------------------
# Per-Topic Decoders (all 13 verified schemas)
# ---------------------------------------------------------------------------


def decode_pmu_osd_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.PmuOsdStatus` (`device/status/pmu/osd_status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    soc = 0
    power_bits = 0
    abnormal_flags = 0
    unk: list[dict[str, Any]] = []
    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            soc = int(val)
        elif fnum == 2 and wtype == 0:
            power_bits = int(val)
        elif fnum == 3 and wtype == 0:
            abnormal_flags = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "soc": soc,
        "power_bits": power_bits,
        "power_bits_hex": f"0x{power_bits:02x}",
        "abnormal_flags": abnormal_flags,
        "abnormal_flags_hex": f"0x{abnormal_flags:04x}",
        "abnormal_flag_names": _decode_bitmask(PMU_ABNORMAL_FLAG_BITS, abnormal_flags),
    }
    return _build_result(
        TOPIC_PMU_OSD_STATUS,
        "md.protocol.status.PmuOsdStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_robot_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.RobotStatus` (`device/status/robot/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    robot_state = 0
    velocity = 0
    trip_odom_dis = 0.0
    obstacle_dis = 0
    pitch_angle = 0
    gimbal_angle = 0
    roll_angle = 0
    height = 0
    sport_mode = 0
    abnormal_flags = 0
    session_odom_dis = 0.0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            robot_state = int(val)
        elif fnum == 2 and wtype == 0:
            velocity = zigzag_decode_32(int(val))
        elif fnum == 3 and wtype == 5:
            trip_odom_dis = decode_float32(val)
        elif fnum == 4 and wtype == 0:
            obstacle_dis = int(val)
        elif fnum == 5 and wtype == 0:
            pitch_angle = zigzag_decode_32(int(val))
        elif fnum == 6 and wtype == 0:
            gimbal_angle = zigzag_decode_32(int(val))
        elif fnum == 7 and wtype == 0:
            roll_angle = zigzag_decode_32(int(val))
        elif fnum == 8 and wtype == 0:
            height = int(val)
        elif fnum == 9 and wtype == 0:
            sport_mode = int(val)
        elif fnum == 10 and wtype == 0:
            abnormal_flags = int(val)
        elif fnum == 11 and wtype == 5:
            session_odom_dis = decode_float32(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "robot_state": robot_state,
        "velocity": velocity,
        "velocity_mps": round(velocity / 100.0, 3),
        "trip_odom_dis": trip_odom_dis,
        "obstacle_dis": obstacle_dis,
        "pitch_angle": pitch_angle,
        "pitch_deg": round(pitch_angle / 10.0, 1),
        "gimbal_angle": gimbal_angle,
        "gimbal_deg": round(gimbal_angle / 10.0, 1),
        "roll_angle": roll_angle,
        "roll_deg": round(roll_angle / 10.0, 1),
        "height": height,
        "height_mm": height,
        "sport_mode": sport_mode,
        "sport_mode_name": _enum_name(ROBOT_SPORT_MODES, sport_mode),
        "abnormal_flags": abnormal_flags,
        "abnormal_flags_hex": f"0x{abnormal_flags:04x}",
        "session_odom_dis": session_odom_dis,
    }
    return _build_result(
        TOPIC_ROBOT_STATUS,
        "md.protocol.status.RobotStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_storage_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.StorageStatus` (`device/status/storage/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    internal_used_space = 0
    internal_total_space = 0
    sd_used_space = 0
    sd_total_space = 0
    storage_type = 0
    sd_status = 0
    sd_transfer_speed = 0
    sd_fs_type = 0
    internal_threshold_alert = 0
    sd_threshold_alert = 0
    internal_exported_to_host = 0
    msd_active = 0
    recording_min_free_space_mb = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if wtype == 0:
            iv = int(val)
            if fnum == 1:
                internal_used_space = iv
            elif fnum == 2:
                internal_total_space = iv
            elif fnum == 3:
                sd_used_space = iv
            elif fnum == 4:
                sd_total_space = iv
            elif fnum == 5:
                storage_type = iv
            elif fnum == 6:
                sd_status = iv
            elif fnum == 7:
                sd_transfer_speed = iv
            elif fnum == 8:
                sd_fs_type = iv
            elif fnum == 9:
                internal_threshold_alert = iv
            elif fnum == 10:
                sd_threshold_alert = iv
            elif fnum == 11:
                internal_exported_to_host = iv
            elif fnum == 12:
                msd_active = iv
            elif fnum == 13:
                recording_min_free_space_mb = iv
            else:
                unk.append(_unknown_field_record(fnum, wtype, val))
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    kib_per_gib = 1024.0 * 1024.0
    data: dict[str, Any] = {
        "internal_used_space": internal_used_space,
        "internal_used_gib": round(internal_used_space / kib_per_gib, 2),
        "internal_total_space": internal_total_space,
        "internal_total_gib": round(internal_total_space / kib_per_gib, 2),
        "sd_used_space": sd_used_space,
        "sd_used_gib": round(sd_used_space / kib_per_gib, 2),
        "sd_total_space": sd_total_space,
        "sd_total_gib": round(sd_total_space / kib_per_gib, 2),
        "storage_type": storage_type,
        "storage_type_name": _enum_name(STORAGE_TYPES, storage_type),
        "sd_status": sd_status,
        "sd_transfer_speed": sd_transfer_speed,
        "sd_fs_type": sd_fs_type,
        "internal_threshold_alert": internal_threshold_alert,
        "sd_threshold_alert": sd_threshold_alert,
        "internal_exported_to_host": bool(internal_exported_to_host),
        "internal_exported_to_host_raw": internal_exported_to_host,
        "msd_active": bool(msd_active),
        "msd_active_raw": msd_active,
        "recording_min_free_space_mb": recording_min_free_space_mb,
    }
    return _build_result(
        TOPIC_STORAGE_STATUS,
        "md.protocol.status.StorageStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


_CAMERA_STATUS_FIELD_NAMES: dict[int, str] = {
    1: "rec_state",
    2: "cur_rec_width",
    3: "cur_rec_height",
    4: "cur_rec_bitrate",
    5: "cur_snap_width",
    6: "cur_snap_height",
    7: "camera_width",
    8: "camera_height",
    9: "rec_frame_rate",
    10: "vt_width",
    11: "vt_height",
    12: "vt_frame_rate",
    13: "vt_bitrate",
    14: "eis_status",
    15: "pro_shutter_idx",
    16: "pro_iso_idx",
    17: "pro_ev_idx",
    18: "pro_wb_idx",
    19: "rec_duration_s",
    20: "zoom_data",
    21: "current_mode",
    22: "current_preset",
    23: "cur_lux",
    24: "lux_level",
    25: "current_profile_id",
    26: "recording_state",
    27: "record_response_version",
}


def decode_camera_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.CameraStatus` (`device/status/camera/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    data: dict[str, Any] = {name: 0 for name in _CAMERA_STATUS_FIELD_NAMES.values()}
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        fname = _CAMERA_STATUS_FIELD_NAMES.get(fnum)
        if fname is not None and wtype == 0:
            data[fname] = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data["rec_state_name"] = _enum_name(CAMERA_REC_STATES, data["rec_state"])
    data["recording_state_name"] = _enum_name(CAMERA_REC_STATES, data["recording_state"])
    if data["zoom_data"] > 0:
        data["zoom_ratio"] = round(data["zoom_data"] / 10.0, 1)
    else:
        data["zoom_ratio"] = 0.0

    return _build_result(
        TOPIC_CAMERA_STATUS,
        "md.protocol.status.CameraStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_capture_controls_status(
    plaintext: bytes, *, allow_truncated: bool = False
) -> dict[str, Any]:
    """Decode `md.protocol.status.CaptureControlsStatus` (`device/status/camera/capture_controls`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    is_pro_mode = False
    shutter_mode = 0
    iso_mode = 0
    wb_mode = 0
    ev_mode = 0
    shutter_ns = 0
    iso = 0
    wb_kelvin = 0
    ev_compensation = 0.0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            is_pro_mode = bool(int(val))
        elif fnum == 2 and wtype == 0:
            shutter_mode = int(val)
        elif fnum == 3 and wtype == 0:
            iso_mode = int(val)
        elif fnum == 4 and wtype == 0:
            wb_mode = int(val)
        elif fnum == 5 and wtype == 0:
            ev_mode = int(val)
        elif fnum == 6 and wtype == 0:
            shutter_ns = int(val)
        elif fnum == 7 and wtype == 0:
            iso = int(val)
        elif fnum == 8 and wtype == 0:
            wb_kelvin = int(val)
        elif fnum == 9 and wtype == 5:
            ev_compensation = decode_float32(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "is_pro_mode": is_pro_mode,
        "shutter_mode": shutter_mode,
        "shutter_mode_name": _enum_name(CAPTURE_CONTROL_MODES, shutter_mode),
        "iso_mode": iso_mode,
        "iso_mode_name": _enum_name(CAPTURE_CONTROL_MODES, iso_mode),
        "wb_mode": wb_mode,
        "wb_mode_name": _enum_name(CAPTURE_CONTROL_MODES, wb_mode),
        "ev_mode": ev_mode,
        "ev_mode_name": _enum_name(CAPTURE_CONTROL_MODES, ev_mode),
        "shutter_ns": shutter_ns,
        "shutter_ms": round(shutter_ns / 1_000_000.0, 3),
        "iso": iso,
        "wb_kelvin": wb_kelvin,
        "ev_compensation": ev_compensation,
    }
    return _build_result(
        TOPIC_CAMERA_CAPTURE_CONTROLS,
        "md.protocol.status.CaptureControlsStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_scheduler_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.SchedulerStatus` (`device/status/scheduler/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    current_mode = 0
    sub_mode = 0
    request_source = 0
    is_locked = 0
    is_paused = 0
    timestamp_ns = 0
    sub_mode_state = b""
    ego_active = 0
    obstacle_avoidance_flags = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            current_mode = int(val)
        elif fnum == 2 and wtype == 0:
            sub_mode = int(val)
        elif fnum == 3 and wtype == 0:
            request_source = int(val)
        elif fnum == 4 and wtype == 0:
            is_locked = int(val)
        elif fnum == 5 and wtype == 0:
            is_paused = int(val)
        elif fnum == 6 and wtype == 0:
            timestamp_ns = int(val)
        elif fnum == 7 and wtype == 2:
            sub_mode_state = bytes(val)
        elif fnum == 8 and wtype == 0:
            ego_active = int(val)
        elif fnum == 9 and wtype == 0:
            obstacle_avoidance_flags = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    if current_mode == 1:
        sub_mode_name = _enum_name(SCHEDULER_CAMERA_SUB_MODES, sub_mode)
    elif current_mode == 0 and sub_mode == 0:
        sub_mode_name = "NONE"
    else:
        sub_mode_name = f"UNKNOWN({sub_mode})"
    data: dict[str, Any] = {
        "current_mode": current_mode,
        "current_mode_name": _enum_name(SCHEDULER_MODES, current_mode),
        "sub_mode": sub_mode,
        "sub_mode_name": sub_mode_name,
        "request_source": request_source,
        "is_locked": bool(is_locked),
        "is_locked_raw": is_locked,
        "is_paused": bool(is_paused),
        "is_paused_raw": is_paused,
        "timestamp_ns": timestamp_ns,
        "timestamp_s": round(timestamp_ns / 1_000_000_000.0, 3),
        "sub_mode_state_hex": sub_mode_state.hex(),
        "ego_active": bool(ego_active),
        "ego_active_raw": ego_active,
        "obstacle_avoidance_flags": obstacle_avoidance_flags,
        "obstacle_avoidance_flags_hex": f"0x{obstacle_avoidance_flags:04x}",
    }
    return _build_result(
        TOPIC_SCHEDULER_STATUS,
        "md.protocol.status.SchedulerStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_audio_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.AudioStatus` (`device/status/audio/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    record_enabled = 0
    record_executor_version = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            record_enabled = int(val)
        elif fnum == 2 and wtype == 0:
            record_executor_version = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "record_enabled": bool(record_enabled),
        "record_enabled_raw": record_enabled,
        "record_executor_version": record_executor_version,
    }
    return _build_result(
        TOPIC_AUDIO_STATUS,
        "md.protocol.status.AudioStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_mic_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.MicStatus` (`device/status/mic/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    active_kind = 0
    active_mac = b""
    switching = 0
    target_mac = b""
    last_event_kind = 0
    last_event_reason = 0
    result_seq = 0
    input_valid = 0
    input_level = 0
    record_audio_enabled = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            active_kind = int(val)
        elif fnum == 2 and wtype == 2:
            active_mac = bytes(val)
        elif fnum == 3 and wtype == 0:
            switching = int(val)
        elif fnum == 4 and wtype == 2:
            target_mac = bytes(val)
        elif fnum == 5 and wtype == 0:
            last_event_kind = int(val)
        elif fnum == 6 and wtype == 0:
            last_event_reason = int(val)
        elif fnum == 7 and wtype == 0:
            result_seq = int(val)
        elif fnum == 8 and wtype == 0:
            input_valid = int(val)
        elif fnum == 9 and wtype == 0:
            input_level = int(val)
        elif fnum == 10 and wtype == 0:
            record_audio_enabled = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "active_kind": active_kind,
        "active_kind_name": _enum_name(MIC_ACTIVE_KINDS, active_kind),
        "active_mac": _format_mac(active_mac),
        "active_mac_hex": active_mac.hex(),
        "switching": bool(switching),
        "switching_raw": switching,
        "target_mac": _format_mac(target_mac),
        "target_mac_hex": target_mac.hex(),
        "last_event_kind": last_event_kind,
        "last_event_reason": last_event_reason,
        "result_seq": result_seq,
        "input_valid": bool(input_valid),
        "input_valid_raw": input_valid,
        "input_level": input_level,
        "record_audio_enabled": bool(record_audio_enabled),
        "record_audio_enabled_raw": record_audio_enabled,
    }
    return _build_result(
        TOPIC_MIC_STATUS,
        "md.protocol.status.MicStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_tracking_status(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.TrackingStatus` (`device/status/tracking/status`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    status = 0
    tracking_id = 0
    target_type = 0
    horizontal_dis = 0
    horizontal_speed = 0
    uwb_follow_enabled = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            status = int(val)
        elif fnum == 2 and wtype == 0:
            tracking_id = int(val)
        elif fnum == 3 and wtype == 0:
            target_type = int(val)
        elif fnum == 4 and wtype == 0:
            horizontal_dis = int(val)
        elif fnum == 5 and wtype == 0:
            horizontal_speed = int(val)
        elif fnum == 6 and wtype == 0:
            uwb_follow_enabled = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "status": status,
        "status_name": _enum_name(TRACKING_STATUSES, status),
        "tracking_id": tracking_id,
        "has_target": tracking_id != TRACKING_ID_NONE,
        "target_type": target_type,
        "target_type_name": _enum_name(TRACKING_TARGET_TYPES, target_type),
        "horizontal_dis": horizontal_dis,
        "horizontal_speed": horizontal_speed,
        "uwb_follow_enabled": bool(uwb_follow_enabled),
        "uwb_follow_enabled_raw": uwb_follow_enabled,
    }
    return _build_result(
        TOPIC_TRACKING_STATUS,
        "md.protocol.status.TrackingStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def _decode_tracking_target_info(buf: bytes) -> dict[str, Any]:
    """Decode `md.protocol.common.TrackingTargetInfo`."""
    fields, _ = pb_parse_fields(buf, allow_truncated=False)
    target: dict[str, Any] = {
        "id": 0,
        "center_pos_x": 0.0,
        "center_pos_y": 0.0,
        "width": 0.0,
        "height": 0.0,
        "target_state": 0,
        "reserved_state_flags": 0,
    }
    unk: list[dict[str, Any]] = []
    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            target["id"] = int(val)
        elif fnum == 2 and wtype == 5:
            target["center_pos_x"] = decode_float32(val)
        elif fnum == 3 and wtype == 5:
            target["center_pos_y"] = decode_float32(val)
        elif fnum == 4 and wtype == 5:
            target["width"] = decode_float32(val)
        elif fnum == 5 and wtype == 5:
            target["height"] = decode_float32(val)
        elif fnum == 6 and wtype == 0:
            target["target_state"] = int(val)
        elif fnum == 7 and wtype == 0:
            target["reserved_state_flags"] = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))
    if unk:
        target["unknown_fields"] = unk
    return target


def decode_tracking_target_data(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.data.TrackingTargetData` (`device/data/tracking/target_data`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    target_count = 0
    targets: list[dict[str, Any]] = []
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            target_count = int(val)
        elif fnum == 2 and wtype == 2:
            if len(targets) >= MAX_REPEATED_ITEMS:
                raise TelemetryDecodeError("targets exceeds maximum item count")
            targets.append(_decode_tracking_target_info(val))
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "target_count": target_count,
        "targets": targets,
    }
    return _build_result(
        TOPIC_TRACKING_TARGET_DATA,
        "md.protocol.data.TrackingTargetData",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_vt_perf_data(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.data.VtPerfData` (`device/data/vt/perf_data`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    ucp_conn = 0
    wifi_conn = 0
    rssi = 0
    resv = 0
    tx_bitrate = 0
    rx_bitrate = 0
    tx_throughput = 0
    rx_throughput = 0
    video_delay = 0
    hb_ps = 0
    fps = 0
    video_trans_mode = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if wtype == 0:
            iv = int(val)
            if fnum == 1:
                ucp_conn = zigzag_decode_32(iv)
            elif fnum == 2:
                wifi_conn = zigzag_decode_32(iv)
            elif fnum == 3:
                rssi = zigzag_decode_32(iv)
            elif fnum == 4:
                resv = zigzag_decode_32(iv)
            elif fnum == 5:
                tx_bitrate = iv
            elif fnum == 6:
                rx_bitrate = iv
            elif fnum == 7:
                tx_throughput = iv
            elif fnum == 8:
                rx_throughput = iv
            elif fnum == 9:
                video_delay = iv
            elif fnum == 10:
                hb_ps = iv
            elif fnum == 11:
                fps = iv
            elif fnum == 12:
                video_trans_mode = iv
            else:
                unk.append(_unknown_field_record(fnum, wtype, val))
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "ucp_conn": ucp_conn,
        "ucp_conn_name": _enum_name(VT_UCP_CONN_STATES, ucp_conn),
        "wifi_conn": wifi_conn,
        "rssi": rssi,
        "rssi_dbm": rssi,
        "resv": resv,
        "tx_bitrate": tx_bitrate,
        "tx_bitrate_mbps": round(tx_bitrate / 10.0, 1),
        "rx_bitrate": rx_bitrate,
        "rx_bitrate_mbps": round(rx_bitrate / 10.0, 1),
        "tx_throughput": tx_throughput,
        "rx_throughput": rx_throughput,
        "video_delay": video_delay,
        "hb_ps": hb_ps,
        "fps": fps,
        "video_trans_mode": video_trans_mode,
    }
    return _build_result(
        TOPIC_VT_PERF_DATA,
        "md.protocol.data.VtPerfData",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_voice_language_status(
    plaintext: bytes, *, allow_truncated: bool = False
) -> dict[str, Any]:
    """Decode `md.protocol.status.VoiceLanguageStatus` (`device/status/capability/voice_language`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    version = 0
    source_monotonic_ns = 0
    supported_mask = 0
    current_language = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            version = int(val)
        elif fnum == 2 and wtype == 0:
            source_monotonic_ns = int(val)
        elif fnum == 3 and wtype == 0:
            supported_mask = int(val)
        elif fnum == 4 and wtype == 0:
            current_language = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    data: dict[str, Any] = {
        "version": version,
        "source_monotonic_ns": source_monotonic_ns,
        "source_monotonic_s": round(source_monotonic_ns / 1_000_000_000.0, 3),
        "supported_mask": supported_mask,
        "supported_languages": _decode_bitmask(VOICE_LANGUAGE_MASK_BITS, supported_mask),
        "current_language": current_language,
        "current_language_name": _enum_name(VOICE_LANGUAGES, current_language),
    }
    return _build_result(
        TOPIC_VOICE_LANGUAGE,
        "md.protocol.status.VoiceLanguageStatus",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_hms_active_snapshot(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.HmsActiveSnapshot` (`device/status/hms/active_snapshot`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)
    at_offset = 0
    count = 0
    module_ids: list[int] = []
    fault_codes: list[int] = []
    instance_ids: list[int] = []
    severities: list[int] = []
    first_assert_ts: list[int] = []
    last_update_ts: list[int] = []
    daemon_instance_id = 0
    state_revision = 0
    recovery_state = 0
    ret_code = 0
    request_id = 0
    unk: list[dict[str, Any]] = []

    repeated_map: dict[int, list[int]] = {
        3: module_ids,
        4: fault_codes,
        5: instance_ids,
        6: severities,
        7: first_assert_ts,
        8: last_update_ts,
    }

    for fnum, wtype, val in fields:
        if fnum in repeated_map:
            dst = repeated_map[fnum]
            if wtype == 0:
                if len(dst) >= MAX_REPEATED_ITEMS:
                    raise TelemetryDecodeError(f"repeated field {fnum} exceeds maximum item count")
                dst.append(int(val))
            elif wtype == 2:
                vals = _parse_packed_varints(val)
                if len(dst) + len(vals) > MAX_REPEATED_ITEMS:
                    raise TelemetryDecodeError(f"repeated field {fnum} exceeds maximum item count")
                dst.extend(vals)
            else:
                unk.append(_unknown_field_record(fnum, wtype, val))
        elif wtype == 0:
            iv = int(val)
            if fnum == 1:
                at_offset = iv
            elif fnum == 2:
                count = iv
            elif fnum == 9:
                daemon_instance_id = iv
            elif fnum == 10:
                state_revision = iv
            elif fnum == 11:
                recovery_state = iv
            elif fnum == 12:
                ret_code = iv
            elif fnum == 13:
                request_id = iv
            else:
                unk.append(_unknown_field_record(fnum, wtype, val))
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    # Build structured per-fault records from the parallel arrays
    n_faults = max(
        len(module_ids),
        len(fault_codes),
        len(instance_ids),
        len(severities),
        len(first_assert_ts),
        len(last_update_ts),
    )
    faults: list[dict[str, Any]] = []
    for i in range(n_faults):
        mod_id = module_ids[i] if i < len(module_ids) else 0
        fcode = fault_codes[i] if i < len(fault_codes) else 0
        inst_id = instance_ids[i] if i < len(instance_ids) else 0
        sev = severities[i] if i < len(severities) else 0
        first_ts = first_assert_ts[i] if i < len(first_assert_ts) else 0
        last_ts = last_update_ts[i] if i < len(last_update_ts) else 0
        desc = describe_hms_fault(fcode, inst_id)
        faults.append(
            {
                "module_id": mod_id,
                "module_id_hex": f"0x{mod_id:04X}",
                "module_name": _enum_name(HMS_MODULES, mod_id),
                "fault_code": fcode,
                "fault_code_hex": f"0x{fcode:08X}",
                "fault_name": HMS_FAULT_NAMES.get(fcode, f"UNKNOWN(0x{fcode:08X})"),
                "instance_id": inst_id,
                "severity": sev,
                "severity_name": _enum_name(HMS_SEVERITIES, sev),
                "recovery": desc["recovery"],
                "summary": desc["summary"],
                "recovery_hint": desc["recovery_hint"],
                "first_assert_ts": first_ts,
                "last_update_ts": last_ts,
            }
        )

    data: dict[str, Any] = {
        "at_offset": at_offset,
        "count": count,
        "module_ids": module_ids,
        "fault_codes": fault_codes,
        "instance_ids": instance_ids,
        "severities": severities,
        "severity_names": [_enum_name(HMS_SEVERITIES, s) for s in severities],
        "first_assert_ts": first_assert_ts,
        "last_update_ts": last_update_ts,
        "faults": faults,
        "daemon_instance_id": daemon_instance_id,
        "state_revision": state_revision,
        "recovery_state": recovery_state,
        "recovery_state_name": _enum_name(HMS_RECOVERY_STATES, recovery_state),
        "ret_code": ret_code,
        "ret_code_name": "OK" if ret_code == 0 else f"ERR({ret_code})",
        "request_id": request_id,
    }
    return _build_result(
        TOPIC_HMS_ACTIVE_SNAPSHOT,
        "md.protocol.status.HmsActiveSnapshot",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


def decode_hms_event_broadcast(plaintext: bytes, *, allow_truncated: bool = False) -> dict[str, Any]:
    """Decode `md.protocol.status.HmsEventBroadcast` (`device/status/hms/event_broadcast`)."""
    header, body, outer_trunc, unk_outer, trunc_info = _unwrap_envelope(
        plaintext, allow_truncated=allow_truncated
    )
    fields, inner_trunc = pb_parse_fields(body, allow_truncated=allow_truncated)

    offset = 0
    module_id = 0
    fault_code = 0
    instance_id = 0
    kind = 0
    severity = 0
    timestamp_ms = 0
    daemon_instance_id = 0
    state_revision = 0
    origin = 0
    recovery_state = 0
    unk: list[dict[str, Any]] = []

    for fnum, wtype, val in fields:
        if fnum == 1 and wtype == 0:
            offset = int(val)
        elif fnum == 2 and wtype == 0:
            module_id = int(val)
        elif fnum == 3 and wtype == 0:
            fault_code = int(val)
        elif fnum == 4 and wtype == 0:
            instance_id = int(val)
        elif fnum == 5 and wtype == 0:
            kind = int(val)
        elif fnum == 6 and wtype == 0:
            severity = int(val)
        elif fnum == 7 and wtype == 0:
            timestamp_ms = int(val)
        elif fnum == 8 and wtype == 0:
            daemon_instance_id = int(val)
        elif fnum == 9 and wtype == 0:
            state_revision = int(val)
        elif fnum == 10 and wtype == 0:
            origin = int(val)
        elif fnum == 11 and wtype == 0:
            recovery_state = int(val)
        else:
            unk.append(_unknown_field_record(fnum, wtype, val))

    desc = describe_hms_fault(fault_code, instance_id)
    data: dict[str, Any] = {
        "offset": offset,
        "module_id": module_id,
        "module_id_hex": f"0x{module_id:04X}",
        "module_name": _enum_name(HMS_MODULES, module_id),
        "fault_code": fault_code,
        "fault_code_hex": f"0x{fault_code:08X}",
        "fault_name": HMS_FAULT_NAMES.get(fault_code, f"UNKNOWN(0x{fault_code:08X})"),
        "instance_id": instance_id,
        "kind": kind,
        "kind_name": _enum_name(HMS_EVENT_KINDS, kind),
        "severity": severity,
        "severity_name": _enum_name(HMS_SEVERITIES, severity),
        "recovery": desc["recovery"],
        "summary": desc["summary"],
        "recovery_hint": desc["recovery_hint"],
        "timestamp_ms": timestamp_ms,
        "daemon_instance_id": daemon_instance_id,
        "state_revision": state_revision,
        "origin": origin,
        "origin_name": _enum_name(HMS_EVENT_ORIGINS, origin),
        "recovery_state": recovery_state,
        "recovery_state_name": _enum_name(HMS_RECOVERY_STATES, recovery_state),
    }
    return _build_result(
        TOPIC_HMS_EVENT_BROADCAST,
        "md.protocol.status.HmsEventBroadcast",
        header,
        data,
        outer_trunc or inner_trunc,
        unk_outer,
        unk,
        trunc_info,
    )


# ---------------------------------------------------------------------------
# Dispatcher & Registry
# ---------------------------------------------------------------------------

TOPIC_DECODERS: dict[str, Callable[..., dict[str, Any]]] = {
    TOPIC_PMU_OSD_STATUS: decode_pmu_osd_status,
    TOPIC_ROBOT_STATUS: decode_robot_status,
    TOPIC_STORAGE_STATUS: decode_storage_status,
    TOPIC_CAMERA_STATUS: decode_camera_status,
    TOPIC_CAMERA_CAPTURE_CONTROLS: decode_capture_controls_status,
    TOPIC_SCHEDULER_STATUS: decode_scheduler_status,
    TOPIC_AUDIO_STATUS: decode_audio_status,
    TOPIC_MIC_STATUS: decode_mic_status,
    TOPIC_TRACKING_STATUS: decode_tracking_status,
    TOPIC_TRACKING_TARGET_DATA: decode_tracking_target_data,
    TOPIC_VT_PERF_DATA: decode_vt_perf_data,
    TOPIC_VOICE_LANGUAGE: decode_voice_language_status,
    TOPIC_HMS_ACTIVE_SNAPSHOT: decode_hms_active_snapshot,
    TOPIC_HMS_EVENT_BROADCAST: decode_hms_event_broadcast,
}

SUPPORTED_TOPICS: tuple[str, ...] = tuple(TOPIC_DECODERS.keys())


def _canonical_topic(topic: str) -> str:
    return topic.lstrip("/")


def decode_telemetry(
    topic: str,
    plaintext: bytes,
    *,
    allow_truncated: bool = False,
) -> dict[str, Any] | None:
    """Decode a decrypted Beni telemetry payload by Zenoh topic name.

    Returns `None` for unsupported topics. Raises `TelemetryDecodeError` for
    malformed or truncated protobuf bytes (unless `allow_truncated=True`, in
    which case leading complete fields are decoded and `result["truncated"]`
    is set to `True`).
    """
    decoder = TOPIC_DECODERS.get(_canonical_topic(topic))
    if decoder is None:
        return None
    return decoder(plaintext, allow_truncated=allow_truncated)


# ---------------------------------------------------------------------------
# Compact Human-Readable Live Summary Formatter
# ---------------------------------------------------------------------------


def format_summary(topic: str, decoded: dict[str, Any]) -> str:
    """Format a decoded telemetry payload into a compact one-line live summary."""
    canon = _canonical_topic(topic)
    d = decoded.get("data", {}) if isinstance(decoded, dict) else {}
    trunc_suffix = " [truncated]" if decoded.get("truncated") else ""

    if canon == TOPIC_PMU_OSD_STATUS:
        flags = d.get("abnormal_flag_names") or []
        abn = f"{d.get('abnormal_flags_hex', '0x0000')}({','.join(flags)})" if flags else d.get("abnormal_flags_hex", "0x0000")
        return f"soc={d.get('soc', 0)}% power={d.get('power_bits_hex', '0x00')} abnormal={abn}{trunc_suffix}"

    if canon == TOPIC_ROBOT_STATUS:
        return (
            f"state={d.get('robot_state', 0)} mode={d.get('sport_mode_name', '?')} "
            f"v={d.get('velocity_mps', 0.0):.2f}m/s h={d.get('height_mm', 0)}mm "
            f"pitch={d.get('pitch_deg', 0.0):+.1f}deg gimbal={d.get('gimbal_deg', 0.0):+.1f}deg "
            f"roll={d.get('roll_deg', 0.0):+.1f}deg "
            f"odom={_fmt_float(d.get('trip_odom_dis', 0.0), '.2f', 'm')}/{_fmt_float(d.get('session_odom_dis', 0.0), '.2f', 'm')}"
            f"{trunc_suffix}"
        )

    if canon == TOPIC_STORAGE_STATUS:
        msd = "on" if d.get("msd_active") else "off"
        exp = "yes" if d.get("internal_exported_to_host") else "no"
        return (
            f"active={d.get('storage_type_name', '?')} "
            f"int={d.get('internal_used_gib', 0.0):.1f}/{d.get('internal_total_gib', 0.0):.1f}GiB "
            f"sd={d.get('sd_used_gib', 0.0):.1f}/{d.get('sd_total_gib', 0.0):.1f}GiB"
            f"(st={d.get('sd_status', 0)},fs={d.get('sd_fs_type', 0)}) "
            f"msd={msd} exported={exp} min_free={d.get('recording_min_free_space_mb', 0)}MB"
            f"{trunc_suffix}"
        )

    if canon == TOPIC_CAMERA_STATUS:
        parts = [
            f"rec={d.get('rec_state_name', '?')}",
            f"{d.get('cur_rec_width', 0)}x{d.get('cur_rec_height', 0)}@{d.get('rec_frame_rate', 0)}fps"
            f"({d.get('cur_rec_bitrate', 0)}Mbps)",
            f"cam={d.get('camera_width', 0)}x{d.get('camera_height', 0)}",
            f"vt={d.get('vt_width', 0)}x{d.get('vt_height', 0)}@{d.get('vt_frame_rate', 0)}fps",
        ]
        if d.get("zoom_ratio", 0.0) > 0:
            parts.append(f"zoom={d['zoom_ratio']:.1f}x")
        if d.get("rec_duration_s", 0) > 0:
            parts.append(f"dur={d['rec_duration_s']}s")
        return " ".join(parts) + trunc_suffix

    if canon == TOPIC_CAMERA_CAPTURE_CONTROLS:
        pro = "on" if d.get("is_pro_mode") else "off"
        return (
            f"pro={pro} "
            f"shutter={d.get('shutter_ms', 0.0):.3f}ms({d.get('shutter_mode_name', '?')}) "
            f"iso={d.get('iso', 0)}({d.get('iso_mode_name', '?')}) "
            f"wb={d.get('wb_kelvin', 0)}K({d.get('wb_mode_name', '?')}) "
            f"ev={_fmt_float(d.get('ev_compensation', 0.0), '+.1f')}({d.get('ev_mode_name', '?')})"
            f"{trunc_suffix}"
        )

    if canon == TOPIC_SCHEDULER_STATUS:
        locked = "yes" if d.get("is_locked") else "no"
        paused = "yes" if d.get("is_paused") else "no"
        return (
            f"mode={d.get('current_mode_name', '?')}({d.get('current_mode', 0)}) "
            f"sub={d.get('sub_mode_name', '?')}({d.get('sub_mode', 0)}) "
            f"src={d.get('request_source', 0)} locked={locked} paused={paused} "
            f"t={d.get('timestamp_s', 0.0):.1f}s{trunc_suffix}"
        )

    if canon == TOPIC_AUDIO_STATUS:
        rec = "on" if d.get("record_enabled") else "off"
        return f"record={rec} exec_ver={d.get('record_executor_version', 0)}{trunc_suffix}"

    if canon == TOPIC_MIC_STATUS:
        sw = "yes" if d.get("switching") else "no"
        valid = "yes" if d.get("input_valid") else "no"
        return (
            f"active={d.get('active_kind_name', '?')}({d.get('active_mac', '')}) "
            f"switching={sw} valid={valid} level={d.get('input_level', 0)}{trunc_suffix}"
        )

    if canon == TOPIC_TRACKING_STATUS:
        tid = "none" if not d.get("has_target", True) else str(d.get("tracking_id", 0))
        uwb = "on" if d.get("uwb_follow_enabled") else "off"
        return (
            f"status={d.get('status_name', '?')} id={tid} "
            f"type={d.get('target_type_name', '?')} "
            f"dist={d.get('horizontal_dis', 0)} speed={d.get('horizontal_speed', 0)} uwb={uwb}"
            f"{trunc_suffix}"
        )

    if canon == TOPIC_TRACKING_TARGET_DATA:
        targets = d.get("targets") or []
        ids = ",".join(str(t.get("id", "?")) for t in targets[:5])
        id_part = f" ids=[{ids}]" if ids else ""
        return f"targets={d.get('target_count', len(targets))}{id_part}{trunc_suffix}"

    if canon == TOPIC_VT_PERF_DATA:
        return (
            f"ucp={d.get('ucp_conn_name', '?')}({d.get('ucp_conn', 0)}) "
            f"wifi={d.get('wifi_conn', 0)} rssi={d.get('rssi_dbm', 0)}dBm "
            f"phy={d.get('tx_bitrate_mbps', 0.0):.1f}/{d.get('rx_bitrate_mbps', 0.0):.1f}Mbps "
            f"tx={d.get('tx_throughput', 0)}kbps rx={d.get('rx_throughput', 0)}kbps "
            f"delay={d.get('video_delay', 0)}ms hb={d.get('hb_ps', 0)}/s fps={d.get('fps', 0)} "
            f"mode={d.get('video_trans_mode', 0)}{trunc_suffix}"
        )

    if canon == TOPIC_VOICE_LANGUAGE:
        langs = ",".join(d.get("supported_languages") or [])
        return (
            f"lang={d.get('current_language_name', '?')}({d.get('current_language', 0)}) "
            f"supported=[{langs}] v={d.get('version', 0)} t={d.get('source_monotonic_s', 0.0):.1f}s"
            f"{trunc_suffix}"
        )

    if canon == TOPIC_HMS_ACTIVE_SNAPSHOT:
        faults = d.get("faults") or []
        head = (
            f"recovery={d.get('recovery_state_name', '?')}({d.get('recovery_state', 0)}) "
            f"active={d.get('count', len(faults))} rev={d.get('state_revision', 0)} "
            f"offset={d.get('at_offset', 0)} ret={d.get('ret_code', 0)}"
        )
        if faults:
            brief = ",".join(
                f"{f.get('fault_name', f.get('fault_code_hex', '?'))}:{f.get('severity_name', '?')}"
                for f in faults[:4]
            )
            if len(faults) > 4:
                brief += f",+{len(faults) - 4}"
            return f"{head} faults=[{brief}]{trunc_suffix}"
        return head + trunc_suffix

    if canon == TOPIC_HMS_EVENT_BROADCAST:
        return (
            f"{d.get('kind_name', '?')} {d.get('fault_name', d.get('fault_code_hex', '?'))}"
            f":{d.get('severity_name', '?')} inst={d.get('instance_id', 0)} "
            f"rev={d.get('state_revision', 0)} ({d.get('summary', '')}){trunc_suffix}"
        )

    return json.dumps(d, sort_keys=True) + trunc_suffix


# ---------------------------------------------------------------------------
# Built-in Self-Test (Captured Physical Beni RAARD026A9205738 V26.10.28.04)
# ---------------------------------------------------------------------------

_SELFTEST_COMPLETE_VECTORS: tuple[tuple[str, str], ...] = (
    (TOPIC_PMU_OSD_STATUS, "12060851100b1800"),
    (TOPIC_ROBOT_STATUS, "121e080010001d00000000200028cb0130a410382a406e480050005d00000000"),
    (TOPIC_STORAGE_STATUS, "121d0800108080801018002000280030003800400348005000580160016832"),
    (TOPIC_CAMERA_CAPTURE_CONTROLS, "121a0800100118012001280130f7e8af0238af3d40f1234d00000000"),
    (TOPIC_AUDIO_STATUS, "120408011002"),
    (TOPIC_TRACKING_STATUS, "120d080010ff011800200028003000"),
    (TOPIC_TRACKING_TARGET_DATA, "12020800"),
    (TOPIC_VT_PERF_DATA, "121b080210001853200028901c30c60a38ae26400048005031583a6001"),
    (TOPIC_VOICE_LANGUAGE, "120d08011097afb19a943d18032002"),
)

_SELFTEST_TRUNCATED_PREFIX_VECTORS: tuple[tuple[str, str], ...] = (
    (TOPIC_CAMERA_STATUS, "124a080010801e18f010206428003000388020408018483c50c00758d005603c"),
    (TOPIC_SCHEDULER_STATUS, "12250801100018032001280030bba2b9d2933d3a0e0001000180000000000000"),
    (TOPIC_MIC_STATUS, "1220080112060000000000001800220600000000000028003000380040014825"),
)


def run_selftest() -> int:
    """Run built-in offline verification against real captured samples."""
    failures: list[str] = []

    for topic, hx in _SELFTEST_COMPLETE_VECTORS:
        try:
            decoded = decode_telemetry(topic, bytes.fromhex(hx))
            if decoded is None or decoded.get("truncated") is not False:
                failures.append(f"{topic}: unexpected decode result")
                continue
            summary = format_summary(topic, decoded)
            print(f"[PASS] {topic}: {summary}")
        except Exception as exc:
            failures.append(f"{topic}: {exc}")

    for topic, hx in _SELFTEST_TRUNCATED_PREFIX_VECTORS:
        raw = bytes.fromhex(hx)
        # Strict mode must reject truncated prefix
        try:
            decode_telemetry(topic, raw, allow_truncated=False)
            failures.append(f"{topic}: strict mode failed to reject truncated prefix")
            continue
        except TelemetryDecodeError:
            pass
        # Prefix mode must decode leading fields cleanly
        try:
            decoded = decode_telemetry(topic, raw, allow_truncated=True)
            if decoded is None or decoded.get("truncated") is not True:
                failures.append(f"{topic}: allow_truncated did not flag truncated=True")
                continue
            summary = format_summary(topic, decoded)
            print(f"[PASS] {topic} (prefix): {summary}")
        except Exception as exc:
            failures.append(f"{topic} (prefix): {exc}")

    # Synthetic HMS active snapshot (empty READY snapshot)
    hms_empty = bytes.fromhex("120458026000")  # recovery_state=2 (READY), ret_code=0
    hms_dec = decode_telemetry(TOPIC_HMS_ACTIVE_SNAPSHOT, hms_empty)
    if hms_dec is None or hms_dec["data"]["recovery_state_name"] != "READY":
        failures.append("hms/active_snapshot: failed empty snapshot check")
    else:
        print(f"[PASS] {TOPIC_HMS_ACTIVE_SNAPSHOT}: {format_summary(TOPIC_HMS_ACTIVE_SNAPSHOT, hms_dec)}")

    # Synthetic HMS event broadcast (kind=1 ASSERT, origin=1 LIVE, 0xF0030101 body IMU)
    hms_evt_inner = (
        b"\x08\x01"                          # offset=1
        b"\x10\x83\xe0\x03"                  # module_id=0xF003
        b"\x18\x81\x82\x8c\x80\x0f"          # fault_code=0xF0030101
        b"\x20\x01"                          # instance_id=1 (body)
        b"\x28\x01"                          # kind=1 (ASSERT)
        b"\x30\x03"                          # severity=3 (Fatal)
        b"\x50\x01"                          # origin=1 (LIVE)
        b"\x58\x02"                          # recovery_state=2 (READY)
    )
    hms_evt = bytes([0x12, len(hms_evt_inner)]) + hms_evt_inner
    hms_evt_dec = decode_telemetry(TOPIC_HMS_EVENT_BROADCAST, hms_evt)
    if (
        hms_evt_dec is None
        or hms_evt_dec["data"]["kind_name"] != "ASSERT"
        or hms_evt_dec["data"]["origin_name"] != "LIVE"
        or hms_evt_dec["data"]["fault_name"] != "pnc_imu_offline"
    ):
        failures.append("hms/event_broadcast: failed synthetic event check")
    else:
        print(f"[PASS] {TOPIC_HMS_EVENT_BROADCAST}: {format_summary(TOPIC_HMS_EVENT_BROADCAST, hms_evt_dec)}")

    # Unsupported topic returns None
    if decode_telemetry("device/status/unknown/topic", b"\x12\x00") is not None:
        failures.append("unsupported topic did not return None")

    # Malformed wire type must raise TelemetryDecodeError even with allow_truncated=True
    for bad in (b"\x00", b"\x0b", b"\x12\x01\x0e"):
        try:
            decode_telemetry(TOPIC_PMU_OSD_STATUS, bad, allow_truncated=True)
            failures.append(f"malformed payload {bad.hex()} was not rejected")
        except TelemetryDecodeError:
            pass

    if failures:
        for msg in failures:
            print(f"[FAIL] {msg}", file=sys.stderr)
        return 1
    print(f"selftest OK ({len(SUPPORTED_TOPICS)} topics supported)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pure-stdlib Protobuf telemetry decoder for Mondo Robotics Beni (V26.10.28.04)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Run built-in verification against captured Beni samples")
    sub.add_parser("topics", help="List supported telemetry topics")

    p_dec = sub.add_parser("decode", help="Decode a hex-encoded plaintext telemetry protobuf")
    p_dec.add_argument("--topic", required=True, help="Zenoh topic name (e.g. device/status/pmu/osd_status)")
    p_dec.add_argument("--hex", required=True, dest="hex_payload", help="Hex-encoded decrypted protobuf bytes")
    p_dec.add_argument(
        "--allow-truncated",
        action="store_true",
        help="Decode leading complete fields of a truncated log prefix",
    )
    p_dec.add_argument(
        "--summary",
        action="store_true",
        help="Print compact one-line live monitoring summary instead of JSON",
    )

    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        return run_selftest()

    if args.cmd == "topics":
        for topic in SUPPORTED_TOPICS:
            print(topic)
        return 0

    if args.cmd == "decode":
        cleaned = "".join(args.hex_payload.split())
        try:
            raw = bytes.fromhex(cleaned)
        except ValueError as exc:
            print(f"error: invalid hex payload: {exc}", file=sys.stderr)
            return 2

        try:
            decoded = decode_telemetry(args.topic, raw, allow_truncated=args.allow_truncated)
        except TelemetryDecodeError as exc:
            print(f"error: decode failed: {exc}", file=sys.stderr)
            return 1

        if decoded is None:
            print(f"error: unsupported topic: {args.topic}", file=sys.stderr)
            return 2

        if args.summary:
            print(format_summary(args.topic, decoded))
        else:
            print(json.dumps(decoded, indent=2, sort_keys=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
