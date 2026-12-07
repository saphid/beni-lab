#!/usr/bin/env python3
"""Offline Beni OTA Firmware Verifier & Bare-Metal Recovery Readiness Auditor.

Read-only static verification tool for Mondo Beni (`lz110` / `sisyphus`) OTA
ZIP archives. Performs zero network I/O, never modifies archives, and never
contacts live hardware.

Capabilities:
  1. `verify-zip <path.zip>`:
     - Rejects zip-slip, Windows drive paths, UNIX symlinks/special files,
       encrypted ZIP entries, duplicate archive entries, and deflate bombs.
     - Parses and schema-validates the `0000` TOML upgrade manifest.
     - Verifies every declared blob is present and matches its declared byte size
       (and streamed SHA-256 + decompressed byte count when `--verify-sha256` is set).
     - Optional `--inspect-x5` inspects the nested `0300` X5 package (`gpt.conf`,
       `data.json`, bootloader donor images `miniboot.img`/`uboot.img`/`hbre.img`,
       `vbmeta.img`, `boot.img`, `system.img`, `mondo.img`, `ota_process`).
     - Classifies MCU blast-radius risk (`0500` PMU = HIGH, `0A00` BMS = CRITICAL,
       `0504` IP2369 = OPAQUE), `dm-verity` transition, and Official LAN SDK tier.
     - Optional `--from-version <ver>` evaluates upgrade/downgrade transition safety.
  2. `audit-archive <dir> [dir2 ...]`:
     - Scans one or more firmware archive directories and produces a bare-metal
       recovery readiness matrix (bootloader donor `V26.10.28.04`, latest
       `lz110` `dm-verity` + SDK v2 kit, A3 blank-NAND donor, and optional
       unit-unique eMMC ISP backup check `--isp-backup-dir`).
  3. `selftest`:
     - Builds synthetic in-memory/temp OTA ZIPs and verifies all positive and
       negative checks deterministically.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import tomllib
import zipfile
import zlib
from typing import Any


# Blast-radius risk classification derived from static firmware & bootloader analysis.
PART_RISK_CATALOG: dict[str, dict[str, str]] = {
    "0200": {"role": "ESC_Hip", "risk": "low", "recovery": "Resident 12 KiB bootloader; rescuable via motor_rescue.sh"},
    "0201": {"role": "ESC_Knee", "risk": "low", "recovery": "Resident 12 KiB bootloader; rescuable via motor_rescue.sh"},
    "0202": {"role": "ESC_Wheel", "risk": "low", "recovery": "Resident 12 KiB bootloader; rescuable via motor_rescue.sh"},
    "023F": {"role": "ESC_Gimbal", "risk": "low", "recovery": "Resident 12 KiB bootloader; rescuable via motor_rescue.sh"},
    "0300": {"role": "X5Core", "risk": "medium", "recovery": "A/B slotted eMMC; automatic rollback (180s verity gate on V26.11+)"},
    "0301": {"role": "A350", "risk": "low", "recovery": "X5 out-of-band GPIO 466 BootROM recovery; unbrickable while X5 lives"},
    "0500": {"role": "PMU", "risk": "high", "recovery": "Gates X5 & motor rails (5ms boot window); mid-flash drop needs shell-open UART/SWD"},
    "0503": {"role": "UWB_Base", "risk": "low", "recovery": "Non-fatal to X5; V1 DFU supports resume_offset"},
    "0504": {"role": "IP2369", "risk": "opaque", "recovery": "Opaque charger IC blob; do not modify outside official OTA"},
    "0701": {"role": "RC_UWB", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0702": {"role": "RC_MCU", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0711": {"role": "RC_UWB_1", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0712": {"role": "RC_MCU_1", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0721": {"role": "RC_UWB_2", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0722": {"role": "RC_MCU_2", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0731": {"role": "RC_UWB_3", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0732": {"role": "RC_MCU_3", "risk": "low", "recovery": "Remote accessory; non-fatal to robot"},
    "0800": {"role": "Dongle", "risk": "medium", "recovery": "Cellular/radio dongle"},
    "0900": {"role": "Treat_Launcher", "risk": "low", "recovery": "Top payload accessory via /dev/ttyPAYLOAD"},
    "0A00": {"role": "BatteryOS_BMS", "risk": "critical", "recovery": "In-place erase (0x91); mid-burn failure can open discharge FETs permanently"},
}

_MEMBER_RE = re.compile(
    r"\A(?P<product>[A-Za-z0-9-]+)_(?P<part>[0-9A-Fa-f]{4})_V(?P<version>[0-9.]+)_(?P<date>[0-9]{8})\.(?P<build>[A-Za-z0-9_-]+)\.(?P<kind>fw|cfg)\.(?P<enc>[A-Za-z0-9_-]+)\.(?P<sig>[A-Za-z0-9_-]+)\Z"
)

_VER_TUPLE_RE = re.compile(r"\A[Vv]?(\d+)\.(\d+)\.(\d+)\.(\d+)\Z")
_PART_HEX_RE = re.compile(r"\A[0-9A-Fa-f]{4}\Z")
_SHA256_DECL_RE = re.compile(r"\Asha256:[0-9A-Fa-f]{64}\Z")

BOOTLOADER_IMAGES = ("miniboot.img", "uboot.img", "hbre.img")
CORE_X5_IMAGES = ("vbmeta.img", "boot.img", "system.img", "mondo.img", "ota_process")

MAX_CFG_BYTES = 1024 * 1024          # 1 MiB cap for 0000 TOML & data.json
MAX_GPT_BYTES = 256 * 1024           # 256 KiB cap for gpt.conf
MAX_0300_STREAM_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard cap for nested 0300 X5 ZIP
MAX_SINGLE_BLOB_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard cap for streamed SHA-256

ISP_EXT_CSD_EXACT_BYTES = 512        # JEDEC eMMC EXT_CSD register size
ISP_UDA_MIN_BYTES = 1024 * 1024      # 1 MiB minimum sanity threshold for binary eMMC dump
_ISP_DOC_EXTS = (".txt", ".md", ".json", ".log", ".yaml", ".yml", ".toml", ".cfg", ".csv")


class VerifyError(Exception):
    """Raised on fatal verification/input errors."""


def parse_version_tuple(version_str: str) -> tuple[int, int, int, int] | None:
    if not isinstance(version_str, str):
        return None
    m = _VER_TUPLE_RE.match(version_str.strip())
    if not m:
        return None
    return tuple(int(g) for g in m.groups())  # type: ignore[return-value]


def _is_safe_member_name(name: str, *, allow_dir: bool = False) -> bool:
    if not isinstance(name, str) or not name:
        return False
    if "\\" in name or ":" in name or name.startswith("/"):
        return False
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in name):
        return False
    is_dir = name.endswith("/")
    if is_dir and not allow_dir:
        return False
    trimmed = name[:-1] if is_dir else name
    if not trimmed:
        return False
    parts = trimmed.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            return False
    return True


def _check_zipinfo_safety(info: zipfile.ZipInfo, *, allow_dir: bool = False) -> str | None:
    """Return error description if ZipInfo violates archive safety rules, else None."""
    if not _is_safe_member_name(info.filename, allow_dir=allow_dir):
        return f"unsafe archive path rejected: {info.filename!r}"
    if info.flag_bits & 0x1:
        return f"encrypted ZIP entry rejected: {info.filename!r}"
    unix_mode = info.external_attr >> 16
    if unix_mode != 0:
        ftype = stat.S_IFMT(unix_mode)
        if ftype != 0:
            is_dir_entry = info.filename.endswith("/")
            if is_dir_entry:
                if not allow_dir or ftype != stat.S_IFDIR:
                    return f"non-directory UNIX file mode 0o{unix_mode:o} on dir entry rejected: {info.filename!r}"
            elif ftype != stat.S_IFREG:
                return f"non-regular UNIX file mode 0o{unix_mode:o} rejected: {info.filename!r}"
    return None


def _read_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    """Read a ZIP member strictly bounded to max_bytes and matching info.file_size."""
    if info.file_size < 0 or info.file_size > max_bytes:
        raise VerifyError(
            f"member {info.filename!r} declared size {info.file_size} exceeds {max_bytes}-byte cap"
        )
    buf = bytearray()
    with zf.open(info, "r") as fh:
        while True:
            chunk = fh.read(min(65536, max_bytes + 1 - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise VerifyError(
                    f"member {info.filename!r} decompressed stream exceeded {max_bytes}-byte cap (possible zip bomb)"
                )
    if len(buf) != info.file_size:
        raise VerifyError(
            f"member {info.filename!r} actual decompressed size {len(buf)} != ZIP header size {info.file_size}"
        )
    return bytes(buf)


def _sha256_zip_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int
) -> tuple[str, int]:
    """Stream-hash a ZIP member with a hard decompressed byte cap; returns (hex, actual_bytes)."""
    h = hashlib.sha256()
    total = 0
    with zf.open(info, "r") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise VerifyError(
                    f"member {info.filename!r} decompressed stream exceeded {max_bytes}-byte cap (possible zip bomb)"
                )
            h.update(chunk)
    return h.hexdigest(), total


def _classify_lz110_profile(product: str, version_str: str) -> dict[str, Any]:
    vt = parse_version_tuple(version_str)
    if product != "lz110" or vt is None:
        return {
            "dm_verity_expected": None,
            "ota_gate": "unknown",
            "sdk_tier": "unknown",
            "sdk_topic_count": 0,
            "bootloader_donor_expected": False,
        }
    dm_verity = vt >= (26, 11, 11, 1)
    ota_gate = "180s_verity_and_apps_ready" if dm_verity else "ungated_immediate_confirm"
    if vt >= (26, 12, 4, 1):
        sdk_tier = "lan_sdk_v2"
        sdk_topics = 127
    elif vt >= (26, 11, 21, 2):
        sdk_tier = "lan_sdk_v1"
        sdk_topics = 119
    else:
        sdk_tier = "none"
        sdk_topics = 0
    return {
        "dm_verity_expected": dm_verity,
        "ota_gate": ota_gate,
        "sdk_tier": sdk_tier,
        "sdk_topic_count": sdk_topics,
        "bootloader_donor_expected": vt <= (26, 10, 28, 4),
    }


def _inspect_x5_nested_zip(
    zf: zipfile.ZipFile, info_0300: zipfile.ZipInfo, max_stream_bytes: int
) -> dict[str, Any]:
    """Inspect nested 0300 X5 ZIP entries, data.json, and gpt.conf with strict bounds."""
    out: dict[str, Any] = {
        "member": info_0300.filename,
        "ok": False,
        "unsafe_paths": [],
        "duplicate_paths": [],
        "entries": {},
        "has_bootloaders": False,
        "bootloader_images": [],
        "missing_core_images": [],
        "data_json": None,
        "gpt_partitions": [],
    }
    cap = min(max_stream_bytes, MAX_0300_STREAM_BYTES)
    if info_0300.file_size > cap:
        out["error"] = f"0300 declared size {info_0300.file_size} exceeds {cap}-byte cap"
        return out
    try:
        with zf.open(info_0300, "r") as raw_fh:
            head = raw_fh.read(4)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, NotImplementedError, OSError) as exc:
        out["error"] = f"failed reading 0300 header: {exc}"
        return out

    if head[:2] != b"PK":
        out["error"] = f"0300 payload is not a ZIP archive (magic={head.hex()})"
        return out

    try:
        with tempfile.NamedTemporaryFile(prefix="beni-fw-0300-", suffix=".zip") as tf:
            streamed = 0
            with zf.open(info_0300, "r") as src:
                while True:
                    buf = src.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    streamed += len(buf)
                    if streamed > cap:
                        out["error"] = f"0300 decompressed stream exceeded {cap}-byte cap"
                        return out
                    tf.write(buf)
            if streamed != info_0300.file_size:
                out["error"] = (
                    f"0300 actual streamed size {streamed} != ZIP header size {info_0300.file_size}"
                )
                return out
            tf.flush()
            tf.seek(0)
            with zipfile.ZipFile(tf, "r") as inner:
                seen_inner: dict[str, zipfile.ZipInfo] = {}
                for info in inner.infolist():
                    err = _check_zipinfo_safety(info, allow_dir=True)
                    if err is not None:
                        out["unsafe_paths"].append(err)
                        continue
                    if info.filename in seen_inner:
                        out["duplicate_paths"].append(info.filename)
                        continue
                    seen_inner[info.filename] = info
                    out["entries"][info.filename] = info.file_size

                bl_present = [b for b in BOOTLOADER_IMAGES if b in out["entries"]]
                out["bootloader_images"] = bl_present
                out["has_bootloaders"] = len(bl_present) == len(BOOTLOADER_IMAGES)
                out["missing_core_images"] = [c for c in CORE_X5_IMAGES if c not in out["entries"]]

                meta_ok = True
                if "data.json" in seen_inner:
                    try:
                        dj_raw = _read_member_bounded(inner, seen_inner["data.json"], MAX_CFG_BYTES)
                        out["data_json"] = json.loads(dj_raw.decode("utf-8"))
                    except (VerifyError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError) as exc:
                        out["data_json_error"] = str(exc)
                        meta_ok = False
                if "gpt.conf" in seen_inner:
                    try:
                        gpt_raw = _read_member_bounded(inner, seen_inner["gpt.conf"], MAX_GPT_BYTES)
                        gpt_txt = gpt_raw.decode("utf-8", errors="replace")
                        parts = []
                        for line in gpt_txt.splitlines():
                            s = line.strip()
                            if not s or s.startswith("#"):
                                continue
                            parts.append(s.split(":", 1)[0].strip())
                        out["gpt_partitions"] = parts
                    except (VerifyError, zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError) as exc:
                        out["gpt_conf_error"] = str(exc)
                        meta_ok = False

                out["ok"] = (
                    not out["unsafe_paths"]
                    and not out["duplicate_paths"]
                    and not out["missing_core_images"]
                    and meta_ok
                )
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, NotImplementedError, OSError) as exc:
        out["error"] = f"failed inspecting nested 0300 ZIP: {exc}"
        return out
    return out


def verify_ota_zip(
    zip_path: str,
    *,
    verify_sha256: bool = False,
    inspect_x5: bool = False,
    from_version: str | None = None,
) -> dict[str, Any]:
    """Verify a Beni OTA ZIP package offline and return structured analysis."""
    if not isinstance(zip_path, str) or not zip_path:
        raise VerifyError("zip_path must be a non-empty string")
    try:
        st = os.stat(zip_path)
    except OSError as exc:
        raise VerifyError(f"OTA ZIP not found or unreadable: {zip_path} ({exc})") from exc
    if not stat.S_ISREG(st.st_mode):
        raise VerifyError(f"OTA ZIP path is not a regular file: {zip_path}")

    from_t: tuple[int, int, int, int] | None = None
    if from_version is not None:
        from_t = parse_version_tuple(from_version)
        if from_t is None:
            raise VerifyError(
                f"invalid --from-version {from_version!r} (expected V<yy>.<mm>.<dd>.<bb>, e.g. V26.10.28.04)"
            )

    report: dict[str, Any] = {
        "path": os.path.abspath(zip_path),
        "file_size": st.st_size,
        "ok": False,
        "errors": [],
        "warnings": [],
        "unsafe_paths": [],
        "product": None,
        "package_version": None,
        "package_id": None,
        "created_at": None,
        "profile": {},
        "parts": {},
        "risk_summary": {"critical": [], "high": [], "opaque": []},
    }

    try:
        zf_ctx = zipfile.ZipFile(zip_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        report["errors"].append(f"corrupt ZIP archive: {exc}")
        return report

    with zf_ctx as zf:
        infos = zf.infolist()
        by_part: dict[str, tuple[zipfile.ZipInfo, dict[str, str]]] = {}
        cfg_member: tuple[zipfile.ZipInfo, dict[str, str]] | None = None
        products: set[str] = set()
        seen_names: set[str] = set()

        for info in infos:
            safety_err = _check_zipinfo_safety(info, allow_dir=False)
            if safety_err is not None:
                report["unsafe_paths"].append(info.filename)
                report["errors"].append(safety_err)
                continue
            if info.filename in seen_names:
                report["errors"].append(f"duplicate ZIP member rejected: {info.filename!r}")
                continue
            seen_names.add(info.filename)

            m = _MEMBER_RE.match(info.filename)
            if not m:
                report["warnings"].append(f"unrecognized member filename format: {info.filename}")
                continue
            gd = m.groupdict()
            products.add(gd["product"])
            part = gd["part"].upper()
            if part == "0000" and gd["kind"] == "cfg":
                if cfg_member is not None:
                    report["errors"].append(f"duplicate 0000 manifest rejected: {info.filename!r}")
                else:
                    cfg_member = (info, gd)
            else:
                if part in by_part:
                    report["errors"].append(f"duplicate firmware blob for part {part}: {info.filename!r}")
                else:
                    by_part[part] = (info, gd)

        if cfg_member is None:
            if len(products) == 1:
                report["product"] = next(iter(products))
            report["errors"].append("missing 0000 TOML upgrade manifest")
            return report

        cfg_info, cfg_gd = cfg_member
        report["product"] = cfg_gd["product"]
        if len(products) > 1:
            report["errors"].append(f"mixed product prefixes in archive rejected: {sorted(products)}")

        if cfg_gd["enc"] != "plain":
            report["errors"].append(
                f"0000 manifest {cfg_info.filename!r} is encrypted (enc={cfg_gd['enc']!r}) "
                "and cannot be parsed offline"
            )
            return report

        try:
            cfg_raw = _read_member_bounded(zf, cfg_info, MAX_CFG_BYTES)
            manifest = tomllib.loads(cfg_raw.decode("utf-8"))
        except (
            VerifyError,
            UnicodeDecodeError,
            tomllib.TOMLDecodeError,
            zipfile.BadZipFile,
            zlib.error,
            EOFError,
            RuntimeError,
            NotImplementedError,
            OSError,
        ) as exc:
            report["errors"].append(f"failed to read/parse 0000 TOML manifest: {exc}")
            return report

        pkg = manifest.get("package")
        if not isinstance(pkg, dict):
            report["errors"].append("invalid 0000 manifest: [package] table missing or not a table")
            return report
        pkg_ver_raw = pkg.get("version")
        if not isinstance(pkg_ver_raw, str) or not pkg_ver_raw.strip():
            report["errors"].append("invalid 0000 manifest: [package].version must be a non-empty string")
            return report
        pkg_ver = pkg_ver_raw.strip()
        report["package_version"] = pkg_ver
        pkg_id = pkg.get("package_id")
        created_at = pkg.get("created_at")
        report["package_id"] = None if pkg_id is None else str(pkg_id)
        report["created_at"] = None if created_at is None else str(created_at)
        report["profile"] = _classify_lz110_profile(str(report["product"] or ""), pkg_ver)

        fw_list = manifest.get("firmwares")
        if not isinstance(fw_list, list) or not fw_list:
            report["errors"].append("invalid 0000 manifest: [[firmwares]] must be a non-empty array")
            return report

        declared_parts: set[str] = set()
        for idx, fw in enumerate(fw_list):
            if not isinstance(fw, dict):
                report["errors"].append(f"invalid 0000 manifest: firmwares[{idx}] is not a table")
                continue
            part_raw = fw.get("part")
            if not isinstance(part_raw, str) or not _PART_HEX_RE.match(part_raw):
                report["errors"].append(f"invalid 0000 manifest: firmwares[{idx}].part={part_raw!r}")
                continue
            part = part_raw.upper()
            if part in declared_parts:
                report["errors"].append(f"duplicate [[firmwares]] entry for part {part}")
                continue
            declared_parts.add(part)

            decl_size = fw.get("size")
            size_valid = isinstance(decl_size, int) and not isinstance(decl_size, bool) and decl_size >= 0
            if not size_valid:
                report["errors"].append(
                    f"invalid 0000 manifest: part {part} size must be a non-negative integer, got {decl_size!r}"
                )

            decl_cksum = fw.get("checksum")
            cksum_valid = isinstance(decl_cksum, str) and bool(_SHA256_DECL_RE.match(decl_cksum))
            if not cksum_valid:
                report["errors"].append(
                    f"invalid 0000 manifest: part {part} checksum must match sha256:<64 hex>, got {decl_cksum!r}"
                )

            dev_type = str(fw.get("device_type", ""))
            risk_info = PART_RISK_CATALOG.get(
                part, {"role": dev_type or "UNKNOWN", "risk": "unknown", "recovery": "Unclassified"}
            )
            entry: dict[str, Any] = {
                "device_type": dev_type,
                "role": risk_info["role"],
                "risk": risk_info["risk"],
                "recovery": risk_info["recovery"],
                "declared_size": decl_size if size_valid else None,
                "declared_checksum": decl_cksum if isinstance(decl_cksum, str) else None,
                "present": False,
                "size_ok": False,
                "sha256_ok": None,
            }

            if risk_info["risk"] in report["risk_summary"]:
                report["risk_summary"][risk_info["risk"]].append(part)

            found = by_part.get(part)
            if found is None:
                report["errors"].append(f"manifest part {part} ({dev_type}) missing from ZIP")
            else:
                zinfo, gd = found
                entry["present"] = True
                entry["filename"] = zinfo.filename
                entry["blob_version"] = gd["version"]
                entry["actual_size"] = zinfo.file_size
                entry["encryption"] = gd["enc"]
                entry["signature_tag"] = gd["sig"]
                entry["size_ok"] = size_valid and (zinfo.file_size == decl_size)
                if size_valid and not entry["size_ok"]:
                    report["errors"].append(
                        f"part {part} size mismatch: actual={zinfo.file_size}, manifest={decl_size}"
                    )
                if verify_sha256:
                    if not cksum_valid:
                        entry["sha256_ok"] = False
                    else:
                        expected_hex = decl_cksum.split(":", 1)[1].lower()
                        stream_cap = min(
                            decl_size if size_valid else MAX_SINGLE_BLOB_BYTES,
                            MAX_SINGLE_BLOB_BYTES,
                        )
                        try:
                            actual_hex, actual_bytes = _sha256_zip_member(zf, zinfo, stream_cap)
                            entry["actual_sha256"] = actual_hex
                            entry["streamed_bytes"] = actual_bytes
                            if actual_bytes != zinfo.file_size or (size_valid and actual_bytes != decl_size):
                                entry["size_ok"] = False
                                entry["sha256_ok"] = False
                                report["errors"].append(
                                    f"part {part} decompressed byte count mismatch: streamed={actual_bytes}, "
                                    f"zip_header={zinfo.file_size}, manifest={decl_size}"
                                )
                            else:
                                entry["sha256_ok"] = (actual_hex == expected_hex)
                                if not entry["sha256_ok"]:
                                    report["errors"].append(
                                        f"part {part} SHA-256 mismatch: actual={actual_hex}, expected={expected_hex}"
                                    )
                        except (
                            VerifyError,
                            zipfile.BadZipFile,
                            zlib.error,
                            EOFError,
                            RuntimeError,
                            NotImplementedError,
                            OSError,
                        ) as exc:
                            entry["size_ok"] = False
                            entry["sha256_ok"] = False
                            report["errors"].append(f"part {part} SHA-256 verification failed: {exc}")
            report["parts"][part] = entry

        undeclared = sorted(set(by_part.keys()) - declared_parts)
        if undeclared:
            report["warnings"].append(f"ZIP contains parts not listed in 0000 manifest: {undeclared}")

        if inspect_x5 and "0300" in by_part:
            zinfo_0300 = by_part["0300"][0]
            decl_0300 = report["parts"].get("0300", {}).get("declared_size")
            cap_0300 = decl_0300 if isinstance(decl_0300, int) and decl_0300 >= 0 else MAX_0300_STREAM_BYTES
            x5_res = _inspect_x5_nested_zip(zf, zinfo_0300, cap_0300)
            report["x5_inspection"] = x5_res
            if not x5_res.get("ok"):
                report["errors"].append(
                    f"0300 X5 inspection failed: "
                    f"{x5_res.get('error') or x5_res.get('data_json_error') or x5_res.get('gpt_conf_error') or x5_res.get('missing_core_images') or x5_res.get('unsafe_paths') or x5_res.get('duplicate_paths')}"
                )

    # Upgrade/downgrade safety advisories for lz110
    if report["product"] == "lz110":
        prof = report["profile"]
        to_t = parse_version_tuple(str(report["package_version"] or ""))
        if prof.get("dm_verity_expected") and prof.get("sdk_tier") == "none":
            report["warnings"].append(
                "UPGRADE_TRAP: This build enables mondo.img dm-verity (blocking rollback to V26.10.28.04) "
                "WITHOUT Official LAN SDK (md_open). Skip to V26.12.04.01+ instead."
            )
        if from_t is not None and to_t is not None:
            if from_t <= (26, 10, 28, 4) and to_t >= (26, 11, 11, 1):
                report["warnings"].append(
                    f"ONE_WAY_VERITY_TRANSITION: Upgrading {from_version} -> {report['package_version']} "
                    "enables dm-verity on mondo.img and requires pre-formatted exFAT on /mnt/internal."
                )
            elif from_t >= (26, 11, 11, 1) and to_t <= (26, 10, 28, 4):
                report["warnings"].append(
                    f"DOWNGRADE_BLOCKED_BY_VERITY: Target {report['package_version']} predates dm-verity "
                    f"while current {from_version} enforces dm-verity on mondo.img."
                )
        if "0500" in report["parts"]:
            p500_ver = report["parts"]["0500"].get("blob_version", "")
            p500_t = parse_version_tuple(p500_ver) if p500_ver else None
            if p500_t is not None and p500_t > (26, 10, 26, 1):
                if from_t is None or from_t < (26, 12, 4, 1):
                    report["warnings"].append(
                        f"HIGH_RISK_PMU_UPDATE: Includes updated 0500 PMU firmware ({p500_ver}); "
                        "ensure >=50% battery and uninterrupted power."
                    )

    report["ok"] = len(report["errors"]) == 0
    return report


def _audit_isp_backup_dir(isp_backup_dir: str) -> dict[str, Any]:
    """Strictly verify a unit-unique eMMC ISP backup directory (non-symlink binary files)."""
    isp_status: dict[str, Any] = {
        "checked": True,
        "ready": False,
        "note": "Required BEFORE any invasive hardware/shell-open work (captures mbr, /private, /blackbox/tee).",
    }
    if not os.path.isdir(isp_backup_dir):
        isp_status["error"] = f"directory not found: {isp_backup_dir}"
        return isp_status

    abs_dir = os.path.abspath(isp_backup_dir)
    isp_status["dir"] = abs_dir
    uda_candidates: list[dict[str, Any]] = []
    ext_csd_candidates: list[dict[str, Any]] = []

    try:
        names = sorted(os.listdir(abs_dir))
    except OSError as exc:
        isp_status["error"] = f"cannot list directory: {exc}"
        return isp_status

    for name in names:
        low = name.lower()
        if any(low.endswith(ext) for ext in _ISP_DOC_EXTS):
            continue
        fpath = os.path.join(abs_dir, name)
        try:
            lst = os.lstat(fpath)
        except OSError:
            continue
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            continue
        size = lst.st_size
        if "ext_csd" in low and size == ISP_EXT_CSD_EXACT_BYTES:
            ext_csd_candidates.append({"name": name, "size": size})
        elif ("uda" in low or "emmc" in low) and "ext_csd" not in low and size >= ISP_UDA_MIN_BYTES:
            uda_candidates.append({"name": name, "size": size})

    # Require distinct regular files for UDA and EXT_CSD
    has_uda = len(uda_candidates) > 0
    has_ext_csd = len(ext_csd_candidates) > 0
    isp_status["uda_files"] = uda_candidates[:10]
    isp_status["ext_csd_files"] = ext_csd_candidates[:10]
    isp_status["has_uda_dump"] = has_uda
    isp_status["has_ext_csd"] = has_ext_csd
    isp_status["ready"] = has_uda and has_ext_csd
    return isp_status


def audit_recovery_archive(
    archive_dirs: list[str],
    *,
    isp_backup_dir: str | None = None,
    verify_sha256: bool = False,
    inspect_x5: bool = False,
) -> dict[str, Any]:
    """Audit one or more firmware archive dirs against bare-metal recovery requirements."""
    found_by_real: dict[str, str] = {}
    scanned_dirs: list[str] = []
    missing_dirs: list[str] = []

    for root in archive_dirs:
        if not os.path.isdir(root):
            missing_dirs.append(os.path.abspath(root))
            continue
        scanned_dirs.append(os.path.abspath(root))
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                if fn.lower().endswith(".zip"):
                    full = os.path.join(dirpath, fn)
                    real = os.path.realpath(full)
                    found_by_real.setdefault(real, full)

    releases: list[dict[str, Any]] = []
    lz110_versions: dict[str, dict[str, Any]] = {}
    bootloader_donors: list[str] = []
    sdk_v2_builds: list[str] = []
    a3_donors: list[str] = []

    for zp in sorted(found_by_real.values()):
        try:
            res = verify_ota_zip(zp, verify_sha256=verify_sha256, inspect_x5=inspect_x5)
        except VerifyError as exc:
            releases.append(
                {
                    "path": os.path.abspath(zp),
                    "ok": False,
                    "product": None,
                    "version": None,
                    "sdk_tier": None,
                    "dm_verity": None,
                    "part_count": 0,
                    "errors": [str(exc)],
                }
            )
            continue

        summary = {
            "path": res["path"],
            "ok": res["ok"],
            "product": res["product"],
            "version": res["package_version"],
            "sdk_tier": res["profile"].get("sdk_tier"),
            "dm_verity": res["profile"].get("dm_verity_expected"),
            "part_count": len(res["parts"]),
            "errors": res["errors"],
        }
        releases.append(summary)
        if res["ok"] and res["product"] == "lz110" and res["package_version"]:
            ver = res["package_version"]
            lz110_versions[ver] = summary
            parts = set(res["parts"].keys())
            if res["profile"].get("bootloader_donor_expected") and "0300" in parts:
                if not inspect_x5 or res.get("x5_inspection", {}).get("has_bootloaders"):
                    bootloader_donors.append(ver)
            if res["profile"].get("sdk_tier") == "lan_sdk_v2" and {"0300", "0900"} <= parts:
                sdk_v2_builds.append(ver)
            if "0301" in parts:
                a3_donors.append(ver)

    if isp_backup_dir is not None:
        isp_status = _audit_isp_backup_dir(isp_backup_dir)
    else:
        isp_status = {
            "checked": False,
            "ready": False,
            "note": "Required BEFORE any invasive hardware/shell-open work (captures mbr, /private, /blackbox/tee).",
        }

    checklist = {
        "lz110_bootloader_donor_V26_10_28_04": {
            "ready": len(bootloader_donors) > 0,
            "matches": sorted(set(bootloader_donors)),
            "detail": "Unique retail-signed miniboot.img/uboot.img/hbre.img donor for lz110 (0300 verified)",
        },
        "lz110_latest_sdk_v2_kit": {
            "ready": len(sdk_v2_builds) > 0,
            "matches": sorted(set(sdk_v2_builds)),
            "detail": "Matched dm-verity X5 (0300) + Official LAN SDK v2 (127 topics) + Treat Launcher (0900)",
        },
        "a350_blank_nand_recovery_kit": {
            "ready": len(a3_donors) > 0,
            "matches": sorted(set(a3_donors)),
            "detail": "0301 A350 full SPI-NAND image set",
        },
        "unit_unique_emmc_isp_backup": isp_status,
    }

    software_archive_ready = (
        checklist["lz110_bootloader_donor_V26_10_28_04"]["ready"]
        and checklist["lz110_latest_sdk_v2_kit"]["ready"]
        and checklist["a350_blank_nand_recovery_kit"]["ready"]
    )
    bare_metal_ready = software_archive_ready and bool(isp_status["ready"])

    return {
        "scanned_dirs": scanned_dirs,
        "missing_dirs": missing_dirs,
        "verification_mode": {
            "verify_sha256": verify_sha256,
            "inspect_x5": inspect_x5,
        },
        "total_zips_found": len(releases),
        "lz110_builds_verified": sorted(lz110_versions.keys()),
        "software_archive_ready": software_archive_ready,
        "bare_metal_recovery_ready": bare_metal_ready,
        "checklist": checklist,
        "releases": releases,
    }


# ---------------------------------------------------------------------------
# Built-In Deterministic Self-Test
# ---------------------------------------------------------------------------


def _make_synthetic_ota(
    path: str,
    *,
    version: str = "26.12.04.01",
    tamper_sha: bool = False,
    zip_slip: bool = False,
    include_bootloaders: bool = False,
    include_a3: bool = True,
    include_tl: bool = True,
) -> None:
    x5_bio = io.BytesIO()
    with zipfile.ZipFile(x5_bio, "w", compression=zipfile.ZIP_DEFLATED) as x5z:
        x5z.writestr("gpt.conf", "miniboot_a:0:12M\nboot_a:12M:64M\n")
        x5z.writestr("data.json", json.dumps({"version": version}))
        for img in CORE_X5_IMAGES:
            x5z.writestr(img, b"SYNTH_" + img.encode("ascii"))
        if include_bootloaders:
            for bl in BOOTLOADER_IMAGES:
                x5z.writestr(bl, b"SYNTH_" + bl.encode("ascii"))
    x5_bytes = x5_bio.getvalue()

    pmu_bytes = b"SYNTH_PMU_BLOB"
    a3_bytes = b"SYNTH_A3_BLOB"
    tl_bytes = b"SYNTH_TL_BLOB"
    x5_sha = hashlib.sha256(x5_bytes).hexdigest()
    pmu_sha = hashlib.sha256(pmu_bytes).hexdigest()
    a3_sha = hashlib.sha256(a3_bytes).hexdigest()
    tl_sha = hashlib.sha256(tl_bytes).hexdigest()
    if tamper_sha:
        pmu_sha = "0" * 64

    blocks = [
        "[package]\n"
        f"version = '{version}'\n"
        f"package_id = 'synthetic_{version}'\n"
        "created_at = '2026-12-07T00:00:00Z'\n",
        "[[firmwares]]\n"
        "part = '0300'\n"
        "device_type = 'X5'\n"
        f"size = {len(x5_bytes)}\n"
        f"checksum = 'sha256:{x5_sha}'\n"
        "priority = 0\n"
        "required = true\n",
        "[[firmwares]]\n"
        "part = '0500'\n"
        "device_type = 'CHARGER'\n"
        f"size = {len(pmu_bytes)}\n"
        f"checksum = 'sha256:{pmu_sha}'\n"
        "priority = 0\n"
        "required = true\n",
    ]
    if include_a3:
        blocks.append(
            "[[firmwares]]\n"
            "part = '0301'\n"
            "device_type = 'A3'\n"
            f"size = {len(a3_bytes)}\n"
            f"checksum = 'sha256:{a3_sha}'\n"
            "priority = 0\n"
            "required = true\n"
        )
    if include_tl:
        blocks.append(
            "[[firmwares]]\n"
            "part = '0900'\n"
            "device_type = 'TL'\n"
            f"size = {len(tl_bytes)}\n"
            f"checksum = 'sha256:{tl_sha}'\n"
            "priority = 0\n"
            "required = true\n"
        )
    cfg_toml = "\n".join(blocks)

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"lz110_0000_V{version}_20261204.mass.cfg.plain.unsign", cfg_toml)
        zf.writestr(f"lz110_0300_V{version}_20261204.mass.fw.plain.unsign", x5_bytes)
        zf.writestr("lz110_0500_V26.11.20.01_20261204.mass.fw.plain.unsign", pmu_bytes)
        if include_a3:
            zf.writestr(f"lz110_0301_V{version}_20261204.mass.fw.plain.unsign", a3_bytes)
        if include_tl:
            zf.writestr("lz110_0900_V26.12.03.02_20261204.mass.fw.plain.unsign", tl_bytes)
        if zip_slip:
            zf.writestr("../evil.bin", b"boom")


def _run_selftest() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="beni-fw-verify-test-") as td:
        z_good = os.path.join(td, "v12.zip")
        z_donor = os.path.join(td, "v10.zip")
        z_bad_sha = os.path.join(td, "badsha.zip")
        z_slip = os.path.join(td, "slip.zip")
        z_trap = os.path.join(td, "v11_trap.zip")

        _make_synthetic_ota(z_good, version="26.12.04.01", include_bootloaders=False)
        _make_synthetic_ota(z_donor, version="26.10.28.04", include_bootloaders=True, include_tl=False)
        _make_synthetic_ota(z_bad_sha, version="26.12.04.01", tamper_sha=True)
        _make_synthetic_ota(z_slip, version="26.12.04.01", zip_slip=True)
        _make_synthetic_ota(z_trap, version="26.11.19.01", include_bootloaders=False)

        r_good = verify_ota_zip(z_good, verify_sha256=True, inspect_x5=True, from_version="v26.10.28.04")
        if not r_good["ok"] or r_good["profile"]["sdk_tier"] != "lan_sdk_v2":
            raise VerifyError(f"good v12 failed: {r_good}")
        if not any("ONE_WAY_VERITY_TRANSITION" in w for w in r_good["warnings"]):
            raise VerifyError("missing ONE_WAY_VERITY_TRANSITION warning")
        if not any("HIGH_RISK_PMU_UPDATE" in w for w in r_good["warnings"]):
            raise VerifyError("missing HIGH_RISK_PMU_UPDATE warning")

        r_donor = verify_ota_zip(z_donor, verify_sha256=True, inspect_x5=True, from_version="V26.12.04.01")
        if not r_donor["ok"] or not r_donor["x5_inspection"]["has_bootloaders"]:
            raise VerifyError(f"bootloader donor failed: {r_donor}")
        if not any("DOWNGRADE_BLOCKED_BY_VERITY" in w for w in r_donor["warnings"]):
            raise VerifyError("missing DOWNGRADE_BLOCKED_BY_VERITY warning")

        r_bad = verify_ota_zip(z_bad_sha, verify_sha256=True)
        if r_bad["ok"] or not any("SHA-256 mismatch" in e for e in r_bad["errors"]):
            raise VerifyError("tampered SHA-256 was not rejected")

        r_slip = verify_ota_zip(z_slip)
        if r_slip["ok"] or not r_slip["unsafe_paths"]:
            raise VerifyError("zip-slip path was not rejected")

        r_trap = verify_ota_zip(z_trap)
        if not any("UPGRADE_TRAP" in w for w in r_trap["warnings"]):
            raise VerifyError("V26.11.19.01 upgrade trap warning missing")

        return {
            "status": "ok",
            "checks": [
                "valid_v26_12_04_01_sha256_and_x5",
                "bootloader_donor_v26_10_28_04_and_downgrade_warning",
                "tampered_sha256_rejected",
                "zip_slip_rejected",
                "v26_11_19_01_upgrade_trap_flagged",
            ],
        }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _cli_version_arg(raw: str) -> str:
    if parse_version_tuple(raw) is None:
        raise argparse.ArgumentTypeError(
            f"invalid version {raw!r} (expected V<yy>.<mm>.<dd>.<bb>, e.g. V26.10.28.04)"
        )
    return raw


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="beni_fw_verify.py",
        description="Offline Beni OTA firmware package verifier & recovery readiness auditor.",
        allow_abbrev=False,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Run deterministic offline self-test")

    p_vz = sub.add_parser("verify-zip", help="Verify an OTA ZIP package offline")
    p_vz.add_argument("zip_path", help="Path to OTA .zip file")
    p_vz.add_argument("--verify-sha256", action="store_true", help="Stream and verify SHA-256 of every declared part")
    p_vz.add_argument("--inspect-x5", action="store_true", help="Inspect nested 0300 X5 ZIP contents")
    p_vz.add_argument(
        "--from-version",
        type=_cli_version_arg,
        default=None,
        help="Current robot firmware version for transition advisories (e.g. V26.10.28.04)",
    )

    p_aa = sub.add_parser("audit-archive", help="Audit firmware archive directories for bare-metal recovery readiness")
    p_aa.add_argument("dirs", nargs="+", help="One or more archive directories to scan")
    p_aa.add_argument("--isp-backup-dir", default=None, help="Optional directory containing unit-unique eMMC ISP dump")
    p_aa.add_argument("--verify-sha256", action="store_true", help="Verify SHA-256 checksums of all scanned ZIPs")
    p_aa.add_argument("--inspect-x5", action="store_true", help="Inspect nested 0300 X5 ZIPs (confirms bootloader images)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        print(json.dumps(_run_selftest(), indent=2))
        return 0

    if args.cmd == "verify-zip":
        res = verify_ota_zip(
            args.zip_path,
            verify_sha256=args.verify_sha256,
            inspect_x5=args.inspect_x5,
            from_version=args.from_version,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "audit-archive":
        res = audit_recovery_archive(
            args.dirs,
            isp_backup_dir=args.isp_backup_dir,
            verify_sha256=args.verify_sha256,
            inspect_x5=args.inspect_x5,
        )
        print(json.dumps(res, indent=2))
        if args.isp_backup_dir is not None:
            return 0 if res["bare_metal_recovery_ready"] else 1
        return 0 if res["software_archive_ready"] else 1

    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerifyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
