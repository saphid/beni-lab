#!/usr/bin/env python3
"""Offline Virtual Beni Digital Twin (MD-TS + Zenoh + 19 RPCs + Telemetry + HMS + HTTP/TLS).

Provides a wire-faithful, strictly local simulation of a Mondo Beni (`lz110`)
robot so clients, controllers, autonomy stacks, and CI suites can be tested
100% offline before touching physical hardware.

Supports two transport modes:
  1. In-process `LoopbackBus` (zero external dependencies; works under `python3 -I -O`).
  2. Real `eclipse-zenoh` TCP listener (`serve --listen tcp/127.0.0.1:7449`), so
     external tools (`beni_e2e_client.py`, `beni-droid`, Rust/Python SDKs) talk
     to Virtual Beni over the exact encrypted MD-TS wire protocol.

Security & safety:
  - Strictly localhost/loopback only (enforced on Zenoh, HTTP, and HTTPS binds).
  - Uses fresh ephemeral X25519 + P-256 test identities generated per instance.
  - Never touches real device keys, live hardware, or non-loopback interfaces.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hmac
import http.server
import importlib.util
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable


def _load_sibling(module_name: str, filename: str) -> Any:
    """Load a sibling module safely even under `python3 -I`."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling module {filename} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return mod


bec = _load_sibling("beni_e2e_client", "beni_e2e_client.py")
btele = _load_sibling("beni_telemetry", "beni_telemetry.py")


# ---------------------------------------------------------------------------
# Strict Input & Loopback Validators
# ---------------------------------------------------------------------------

# RFC 1035 single DNS label (1..63 ASCII chars; safe for X.509 CN, SAN DNS, and 64-byte wire buffer)
_DEVICE_SN_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z")
_CORE_BOARD_SN_RE = re.compile(r"\A[ -~]{1,64}\Z")
_ZENOH_TCP_RE = re.compile(r"\Atcp/(?:\[([^\]]+)\]|([^/:]+)):([0-9]+)\Z")


def validate_device_sn(device_sn: str) -> str:
    if not isinstance(device_sn, str) or not _DEVICE_SN_RE.match(device_sn):
        raise ValueError(
            "device_sn must be a single RFC 1035 DNS label (1..63 ASCII letters/digits/hyphens, "
            f"no leading/trailing hyphen), got {device_sn!r}"
        )
    return device_sn


def validate_core_board_sn(core_board_sn: str) -> str:
    if not isinstance(core_board_sn, str) or not _CORE_BOARD_SN_RE.match(core_board_sn):
        raise ValueError(
            f"core_board_sn must be 1..64 printable ASCII characters, got {core_board_sn!r}"
        )
    return core_board_sn


def validate_loopback_host(host: str) -> str:
    if not isinstance(host, str) or not host:
        raise ValueError(f"host must be a non-empty loopback address, got {host!r}")
    if host.lower() == "localhost":
        return host
    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(f"non-loopback or invalid bind host rejected: {host!r}") from exc
    if not ip.is_loopback:
        raise ValueError(f"only loopback bind hosts are permitted, got {host!r}")
    return host


def validate_port(port: int, *, allow_zero: bool = True) -> int:
    lo = 0 if allow_zero else 1
    if isinstance(port, bool) or not isinstance(port, int) or not (lo <= port <= 65535):
        raise ValueError(f"port must be {lo}..65535, got {port!r}")
    return port


def validate_zenoh_loopback_endpoint(endpoint: str) -> str:
    if not isinstance(endpoint, str):
        raise ValueError(f"Zenoh endpoint must be a string, got {endpoint!r}")
    m = _ZENOH_TCP_RE.match(endpoint.strip())
    if not m:
        raise ValueError(
            f"Zenoh --listen endpoint must have form tcp/<loopback-host>:<port>, got {endpoint!r}"
        )
    host = m.group(1) or m.group(2)
    port = int(m.group(3), 10)
    validate_loopback_host(host)
    validate_port(port, allow_zero=False)
    return endpoint.strip()


# ---------------------------------------------------------------------------
# Hardware & Firmware Profiles (verified against physical Beni + archived OTAs)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FirmwareProfile:
    name: str
    fw_bytes: tuple[int, int, int, int]      # [year, month, day, build]
    loader_bytes: tuple[int, int, int, int]
    hw_version: str
    batch_id: str
    dm_verity: bool
    sdk_tier: str
    sdk_topic_count: int
    local_http_version: int
    trajectory_replay_version: int
    module_versions: dict[int, tuple[bytes, bytes]]  # receiver -> (loader_le, fw_le)


def _le_ver(year: int, month: int, day: int, build: int) -> bytes:
    return bytes([build & 0xFF, day & 0xFF, month & 0xFF, year & 0xFF])


def _u16_le_ver(val: int) -> bytes:
    return struct.pack("<HI", val & 0xFFFF, 0)[:4]


FIRMWARE_PROFILES: dict[str, FirmwareProfile] = {
    "V26.10.28.04": FirmwareProfile(
        name="V26.10.28.04",
        fw_bytes=(26, 10, 28, 4),
        loader_bytes=(0, 0, 0, 0),
        hw_version="0x3001",
        batch_id="lz100-PRE-20260601-001",
        dm_verity=False,
        sdk_tier="none",
        sdk_topic_count=0,
        local_http_version=2,
        trajectory_replay_version=2,
        module_versions={
            0x0300: (bytes(4), _le_ver(26, 10, 27, 45)),              # X5Core
            0x0301: (bytes(4), _le_ver(26, 10, 27, 45)),              # A350
            0x0500: (_le_ver(26, 3, 17, 0), _le_ver(26, 10, 26, 1)),  # PMU
            0x0A00: (bytes(4), _u16_le_ver(0x0013)),                  # BatteryOS_NB401
            0x0200: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),  # ESC_Hip
            0x0201: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),  # ESC_Knee
            0x0202: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),  # ESC_Wheel
            0x023F: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),  # ESC_Gimbal
        },
    ),
    "V26.12.04.01": FirmwareProfile(
        name="V26.12.04.01",
        fw_bytes=(26, 12, 4, 1),
        loader_bytes=(0, 0, 0, 0),
        hw_version="0x3001",
        batch_id="lz100-PRE-20260601-001",
        dm_verity=True,
        sdk_tier="lan_sdk_v2",
        sdk_topic_count=127,
        local_http_version=2,
        trajectory_replay_version=2,
        module_versions={
            0x0300: (bytes(4), _le_ver(26, 11, 20, 6)),               # X5Core (matches 12.04.01 OTA)
            0x0301: (bytes(4), _le_ver(26, 11, 20, 6)),               # A350 (matches 12.04.01 OTA)
            0x0500: (_le_ver(26, 3, 17, 0), _le_ver(26, 11, 20, 1)),  # Updated PMU
            0x0A00: (bytes(4), _u16_le_ver(0x0013)),                  # BatteryOS_NB401
            0x0200: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),
            0x0201: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),
            0x0202: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),
            0x023F: (_le_ver(26, 8, 4, 32), _le_ver(26, 9, 12, 77)),
            0x0900: (_le_ver(26, 11, 1, 0), _le_ver(26, 12, 3, 2)),   # Treat Launcher (12.04.01 OTA)
        },
    ),
}

# Verified lz110 eMMC partition sizes matching live Beni-205738 & gpt.conf:
# name -> (part_type, size_bytes), part_type: 1=A/B slotted, 0=singleton
LZ110_PARTITIONS: dict[str, tuple[int, int]] = {
    "miniboot": (0, 2359296),
    "uboot": (1, 2097152),
    "ubootenv": (0, 262144),
    "misc": (0, 4096),
    "hbre": (1, 157286400),
    "vbmeta": (1, 16384),
    "boot": (1, 15728640),
    "system": (1, 262144000),
    "mondo": (1, 1073741824),
    "private": (0, 20971520),
    "internal": (0, 34359738368),
    "blackbox": (0, 25137696256),
}

# Live-accurate default param_center values for all 23 whitelisted keys
DEFAULT_PARAM_VALUES: dict[tuple[int, int], Any] = {
    (1, 1): 1,              # activate_state (u8)
    (1, 2): "VirtualBeni",  # custom_name (utf8, type 12)
    (1, 5): "0,1,2|111",    # tracking_view_rotation (utf8, type 11)
    (1, 6): "0,1|11",       # circle_dir_rotation (utf8, type 11)
    (1, 11): 80,            # stick_sens_left (u8, live default 0x50 = 80)
    (1, 12): 80,            # stick_sens_forward (u8, live default 0x50 = 80)
    (2, 1): 10,             # zoom_data (u32 -> 1.0x)
    (2, 2): 0,              # pro_mode
    (2, 3): 2,              # record_profile_id
    (2, 4): 1,              # eis_level
    (2, 5): 0,              # eis_horizon_lock
    (2, 6): 1,              # transmission_mode
    (2, 7): 0,              # pro_shutter_idx
    (2, 8): 0,              # pro_iso_idx
    (2, 9): 0,              # pro_ev_idx
    (2, 10): 0,             # pro_wb_idx
    (2, 11): 0,             # fov_index
    (2, 12): 0,             # distortion_index
    (2, 13): 0,             # timelapse_index
    (2, 14): 0,             # pre_record_index
    (2, 15): 0,             # beauty_index
    (2, 16): 0,             # loop_record_index
    (2, 17): 1,             # record_audio_enabled
}

DEFAULT_CAMERA_PROFILES: tuple[tuple[int, str, int, int], ...] = (
    (1, "4K", 60, 1),
    (2, "4K", 30, 1),
    (3, "2.7K", 60, 1),
    (4, "2.7K", 30, 1),
    (5, "1080P", 120, 1),
    (6, "1080P", 60, 1),
    (7, "1080P", 30, 1),
    (8, "720P", 30, 1),
)

DEFAULT_ISO_VALUES: tuple[int, ...] = (
    100, 125, 160, 200, 250, 320, 400, 500, 640, 800,
    1000, 1250, 1600, 2000, 2500, 3200, 4000, 5000, 6400,
    8000, 10000, 12800, 16000, 20000, 25600,
)


# ---------------------------------------------------------------------------
# Ephemeral P-256 TEE Identity Generator & Signer (2-Cert Leaf + SubCA Chain)
# ---------------------------------------------------------------------------


def _parse_canonical_der_pos_int(buf: bytes, pos: int, end: int) -> tuple[bytes, int]:
    """Parse one canonical positive non-zero DER INTEGER (1..32 bytes value)."""
    if pos + 2 > end or buf[pos] != 0x02:
        raise ValueError("expected DER INTEGER tag")
    length = buf[pos + 1]
    if (length & 0x80) or not (1 <= length <= 33):
        raise ValueError(f"invalid DER INTEGER length: {length}")
    val_start = pos + 2
    val_end = val_start + length
    if val_end > end:
        raise ValueError("truncated DER INTEGER value")
    raw = buf[val_start:val_end]
    if raw[0] & 0x80:
        raise ValueError("negative DER INTEGER rejected")
    if len(raw) > 1 and raw[0] == 0x00 and not (raw[1] & 0x80):
        raise ValueError("non-minimal DER INTEGER leading zero")
    stripped = raw.lstrip(b"\x00")
    if not (1 <= len(stripped) <= 32):
        raise ValueError("DER ECDSA scalar must be 1..32 non-zero bytes")
    return stripped.rjust(32, b"\x00"), val_end


def _der_sig_to_raw_p256_rs(der_sig: bytes) -> bytes:
    """Convert canonical ASN.1 DER P-256 ECDSA signature to 64-byte raw (r || s)."""
    if not isinstance(der_sig, (bytes, bytearray)):
        raise ValueError("DER signature must be bytes")
    buf = bytes(der_sig)
    if len(buf) < 8 or buf[0] != 0x30:
        raise ValueError("invalid DER ECDSA signature header")
    seq_len_byte = buf[1]
    if seq_len_byte & 0x80:
        raise ValueError("unexpected long-form DER sequence length for P-256 ECDSA")
    pos = 2
    end = pos + seq_len_byte
    if end != len(buf):
        raise ValueError("DER sequence length does not match buffer length")
    r, pos = _parse_canonical_der_pos_int(buf, pos, end)
    s, pos = _parse_canonical_der_pos_int(buf, pos, end)
    if pos != end:
        raise ValueError("trailing bytes after DER ECDSA s integer")
    return r + s


class EphemeralTeeIdentity:
    """Ephemeral P-256 SubCA + Leaf certificate chain matching Beni's TEE layout."""

    OPENSSL_TIMEOUT_S = 15.0

    def __init__(self, device_sn: str) -> None:
        self.device_sn = validate_device_sn(device_sn)
        self.fqdn = f"{self.device_sn}.lz100.mondorobotics.internal"
        self._tmpdir = tempfile.mkdtemp(prefix="vbeni-tee-")
        os.chmod(self._tmpdir, 0o700)
        self.leaf_key_path = os.path.join(self._tmpdir, "leaf.key")
        self.leaf_cert_pem_path = os.path.join(self._tmpdir, "leaf.pem")
        self.chain_pem_path = os.path.join(self._tmpdir, "chain.pem")
        self.subca_cert_pem_path = os.path.join(self._tmpdir, "subca.pem")
        self.leaf_der: bytes = b""
        self.chain_pem: bytes = b""
        self.subca_pem: bytes = b""
        self._openssl_ok = False
        try:
            self._generate()
        except BaseException:
            self.close()
            raise

    def _generate(self) -> None:
        if shutil.which("openssl") is None:
            raise RuntimeError("openssl CLI not found on PATH; cannot generate ephemeral P-256 identity")
        td = self._tmpdir
        ca_key = os.path.join(td, "subca.key")
        ca_cnf = os.path.join(td, "subca.cnf")
        ca_srl = os.path.join(td, "subca.srl")
        leaf_csr = os.path.join(td, "leaf.csr")
        leaf_ext = os.path.join(td, "leaf.ext")
        leaf_der_path = os.path.join(td, "leaf.der")

        with open(ca_cnf, "w", encoding="utf-8") as fh:
            fh.write(
                "[req]\n"
                "distinguished_name = dn\n"
                "x509_extensions = v3_ca\n"
                "prompt = no\n"
                "[dn]\n"
                "C = CN\n"
                "O = VirtualBeniTest\n"
                "CN = Virtual LZ100 Sub CA\n"
                "[v3_ca]\n"
                "subjectKeyIdentifier = hash\n"
                "authorityKeyIdentifier = keyid:always\n"
                "basicConstraints = critical, CA:true, pathlen:0\n"
                "keyUsage = critical, digitalSignature, cRLSign, keyCertSign\n"
            )
        with open(leaf_ext, "w", encoding="utf-8") as fh:
            fh.write(
                "basicConstraints = CA:FALSE\n"
                "keyUsage = critical, digitalSignature, keyEncipherment\n"
                "extendedKeyUsage = serverAuth, clientAuth\n"
                "authorityKeyIdentifier = keyid\n"
                f"subjectAltName = DNS:{self.fqdn}\n"
            )

        def _ossl(*args: str) -> None:
            try:
                res = subprocess.run(
                    ["openssl", *args],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.OPENSSL_TIMEOUT_S,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"openssl {args[0]} timed out after {self.OPENSSL_TIMEOUT_S}s") from exc
            if res.returncode != 0:
                raise RuntimeError(f"openssl {args[0]} failed: {res.stderr.strip()}")

        _ossl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", ca_key)
        os.chmod(ca_key, 0o600)
        _ossl(
            "req", "-new", "-x509", "-key", ca_key, "-config", ca_cnf,
            "-days", "30", "-sha256", "-out", self.subca_cert_pem_path,
        )
        _ossl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", self.leaf_key_path)
        os.chmod(self.leaf_key_path, 0o600)
        _ossl(
            "req", "-new", "-key", self.leaf_key_path,
            "-subj", f"/O=LZ100/OU=virtual-test/CN={self.device_sn}",
            "-out", leaf_csr,
        )
        _ossl(
            "x509", "-req", "-in", leaf_csr,
            "-CA", self.subca_cert_pem_path, "-CAkey", ca_key,
            "-CAcreateserial", "-CAserial", ca_srl,
            "-out", self.leaf_cert_pem_path, "-days", "30", "-sha256",
            "-extfile", leaf_ext,
        )
        _ossl("x509", "-in", self.leaf_cert_pem_path, "-outform", "DER", "-out", leaf_der_path)

        with open(leaf_der_path, "rb") as fh:
            self.leaf_der = fh.read()
        with open(self.leaf_cert_pem_path, "rb") as fh:
            leaf_pem = fh.read()
        with open(self.subca_cert_pem_path, "rb") as fh:
            self.subca_pem = fh.read()
        self.chain_pem = leaf_pem + self.subca_pem
        with open(self.chain_pem_path, "wb") as fh:
            fh.write(self.chain_pem)

        # Remove intermediate CA key and CSR/config files immediately
        for stale in (ca_key, ca_cnf, ca_srl, leaf_csr, leaf_ext, leaf_der_path):
            try:
                if os.path.lexists(stale):
                    os.unlink(stale)
            except OSError:
                pass
        self._openssl_ok = True

    def sign_challenge_raw_rs(self, challenge: bytes) -> bytes:
        """Sign challenge with ECDSA-SHA256 using leaf key, returning 64-byte raw r||s."""
        if not self._openssl_ok or not os.path.isfile(self.leaf_key_path):
            raise RuntimeError("ephemeral TEE identity is closed or not initialized")
        try:
            res = subprocess.run(
                ["openssl", "dgst", "-sha256", "-sign", self.leaf_key_path],
                input=challenge,
                capture_output=True,
                check=False,
                timeout=self.OPENSSL_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("openssl dgst -sign timed out") from exc
        if res.returncode != 0:
            raise RuntimeError(f"openssl dgst -sign failed: {res.stderr.decode('utf-8', 'replace')}")
        return _der_sig_to_raw_p256_rs(res.stdout)

    def close(self) -> None:
        self._openssl_ok = False
        if os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Protobuf Wire Helpers for Telemetry & RPC Responses
# ---------------------------------------------------------------------------


def _zigzag_encode_32(n: int) -> int:
    n &= 0xFFFFFFFF
    return ((n << 1) ^ (0xFFFFFFFF if (n & 0x80000000) else 0)) & 0xFFFFFFFF


def _pb_fixed32_field(field_num: int, val_float: float) -> bytes:
    tag = bec.encode_varint((field_num << 3) | 5)
    return tag + struct.pack("<f", val_float)


def _encode_param_value(ptype: int, value: Any) -> bytes:
    if ptype == 2:  # uint8
        return bytes([int(value) & 0xFF])
    if ptype == 5:  # uint32 LE
        return struct.pack("<I", int(value) & 0xFFFFFFFF)
    if ptype in (11, 12):  # utf8 string (both type 11 & 12 on Beni)
        return str(value).encode("utf-8")[:128]
    raise ValueError(f"unsupported param type {ptype}")


# ---------------------------------------------------------------------------
# Zenoh Server Transport (optional; uses eclipse-zenoh when serving live TCP)
# ---------------------------------------------------------------------------


class ZenohServerTransport:
    """Zenoh router listener accepting strictly loopback TCP connections."""

    def __init__(self, listen_endpoint: str) -> None:
        clean_ep = validate_zenoh_loopback_endpoint(listen_endpoint)
        try:
            import zenoh  # type: ignore
        except ImportError as exc:
            raise bec.MdTsError(
                "eclipse-zenoh is required for --listen serve mode "
                "(try ~/.cache/beni-lab/tools-venv/bin/python3)"
            ) from exc
        conf = zenoh.Config()
        conf.insert_json5("mode", json.dumps("router"))
        conf.insert_json5("listen/endpoints", json.dumps([clean_ep]))
        conf.insert_json5("scouting/multicast/enabled", "false")
        conf.insert_json5("scouting/gossip/enabled", "false")
        self._session = zenoh.open(conf)
        self._subs: list[Any] = []
        self._encoding = zenoh.Encoding("application/protobuf")

    def subscribe(self, key_expr: str, callback: Callable[[str, bytes], None]) -> Any:
        def _cb(sample: Any) -> None:
            callback(str(sample.key_expr), sample.payload.to_bytes())

        sub = self._session.declare_subscriber(key_expr, _cb)
        self._subs.append(sub)
        return sub

    def publish(self, topic: str, payload: bytes) -> None:
        self._session.put(topic, payload, encoding=self._encoding)

    def close(self) -> None:
        for sub in self._subs:
            try:
                sub.undeclare()
            except Exception:
                pass
        self._subs.clear()
        try:
            self._session.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Virtual Beni Robot State Machine & Responder
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ActiveHmsFault:
    module_id: int
    fault_code: int
    instance_id: int
    severity: int
    first_assert_ts: int
    last_update_ts: int


class VirtualBeniRobot:
    """Full offline Virtual Beni (`lz110`) digital twin."""

    def __init__(
        self,
        transport: bec.PubSubTransport,
        *,
        profile: str = "V26.10.28.04",
        device_sn: str = "VBENI026TEST0001",
        core_board_sn: str = "MZHXVIRTUAL00001",
        crypto: bec._CryptoBackend | None = None,
        client_priv: bytes | None = None,
        device_priv: bytes | None = None,
        key_id: bytes | None = None,
        key_version: int = 1,
        auto_battery_hms: bool = True,
    ) -> None:
        if profile not in FIRMWARE_PROFILES:
            raise ValueError(f"unknown profile {profile!r}; choose from {sorted(FIRMWARE_PROFILES)}")
        if isinstance(key_version, bool) or not isinstance(key_version, int) or not (1 <= key_version <= 0xFFFFFFFF):
            raise ValueError(f"key_version must be 1..0xFFFFFFFF, got {key_version!r}")

        self.profile = FIRMWARE_PROFILES[profile]
        self.device_sn = validate_device_sn(device_sn)
        self.core_board_sn = validate_core_board_sn(core_board_sn)
        self.crypto = crypto or bec.get_crypto_backend()
        self.transport = transport
        self.auto_battery_hms = auto_battery_hms

        # Ephemeral X25519 keypair & pairing metadata (explicit None checks so b"" fails cleanly)
        self._device_priv = os.urandom(32) if device_priv is None else bytes(device_priv)
        self._client_priv = os.urandom(32) if client_priv is None else bytes(client_priv)
        self.key_id = os.urandom(16) if key_id is None else bytes(key_id)
        if len(self._device_priv) != 32 or len(self._client_priv) != 32:
            raise ValueError("X25519 private keys must be exact 32 bytes")
        if len(self.key_id) != 16:
            raise ValueError("key_id must be exact 16 bytes")
        self._device_pub = self.crypto.x25519_public_from_private(self._device_priv)
        self._client_pub = self.crypto.x25519_public_from_private(self._client_priv)
        self.key_version = key_version

        # Dynamic robot state (guarded by _lock)
        self._lock = threading.Lock()
        self._closed = False
        self._session: bec.MdTsSession | None = None
        self._session_confirmed = False
        self._telem_seq = 0
        self.activation_state = 1  # active
        self.activation_ts = 1763300000
        self.params: dict[tuple[int, int], Any] = dict(DEFAULT_PARAM_VALUES)
        self.accessories: list[dict[str, Any]] = [
            {
                "type": 1,
                "host_id": 0x0701,
                "flags": 0,
                "paired_timestamp": 1700000000,
                "sn": "VRC0126TEST00001",
            }
        ]
        self.pnl_mode = 0
        self.pre_record_enabled = False
        self.pre_record_duration_s = 30
        self.game_menu_slots = [16, 18, 17, 21, 0]
        self.game_menu_others = [20]
        self.trajectories: list[dict[str, Any]] = []
        self.wifi_mode = 1  # AP
        self.wifi_switch_valid = False
        self.wifi_switch_pending = False
        self.wifi_switch_result = 0

        # Physical telemetry state
        self.battery_soc = 81
        self.power_bits = 0x0B
        self.pmu_abnormal_flags = 0
        self.robot_state = 0
        self.velocity_mps = 0.0
        self.trip_odom_dis = 0.0
        self.session_odom_dis = 0.0
        self.pitch_deg = 0.0
        self.gimbal_deg = 0.0
        self.roll_deg = 0.0
        self.height_mm = 110
        self.sport_mode = 0

        # HMS fault state
        self._hms_faults: dict[tuple[int, int], ActiveHmsFault] = {}
        self._hms_revision = 0
        self._hms_offset = 0
        self._hms_recovery_state = 2  # READY
        self._hms_daemon_id = 1

        # Fault-injection hooks for testing client resilience
        self._rpc_delays: dict[str, float] = {}
        self._rpc_drops: dict[str, int] = {}
        self._pending_timers: set[threading.Timer] = set()
        self.rpc_counts: dict[str, int] = {}

        # Optional loopback HTTP (:8010) and HTTPS (:8084) servers
        self._config_server: http.server.ThreadingHTTPServer | None = None
        self._config_thread: threading.Thread | None = None
        self.config_port: int | None = None
        self._https_server: http.server.ThreadingHTTPServer | None = None
        self._https_thread: threading.Thread | None = None
        self.https_port: int | None = None

        # Ephemeral P-256 TEE leaf + SubCA identity; clean up if subscribe fails
        self.tee = EphemeralTeeIdentity(self.device_sn)
        try:
            self.transport.subscribe("app/**", self._on_app_sample)
        except BaseException:
            self.tee.close()
            raise

    @property
    def client_key_material(self) -> bec.E2eKeyMaterial:
        return bec.E2eKeyMaterial(
            key_id=self.key_id,
            key_version=self.key_version,
            private_key=self._client_priv,
            device_public_key=self._device_pub,
            public_key=self._client_pub,
            device_sn=self.device_sn,
        )

    def write_client_key_file(self, path: str, *, force: bool = False) -> None:
        """Atomically write an ephemeral 0600 key-file (rejects symlinks/FIFOs/clobbering)."""
        if not isinstance(path, str) or not path:
            raise ValueError("key file path must be a non-empty string")
        abs_path = os.path.abspath(path)
        parent = os.path.dirname(abs_path)
        if not os.path.isdir(parent):
            raise FileNotFoundError(f"parent directory does not exist: {parent}")

        try:
            st = os.lstat(abs_path)
            if stat.S_ISLNK(st.st_mode):
                raise PermissionError(f"refusing to write key file through symlink: {abs_path}")
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"refusing to write key file to non-regular path: {abs_path}")
            if not force:
                raise FileExistsError(
                    f"key file already exists (pass --force / force=True to overwrite): {abs_path}"
                )
        except FileNotFoundError:
            pass

        payload = {
            "deviceSn": self.device_sn,
            "keyId": self.key_id.hex(),
            "keyVersion": self.key_version,
            "privateKey": base64.b64encode(self._client_priv).decode("ascii"),
            "publicKey": base64.b64encode(self._client_pub).decode("ascii"),
            "devicePublicKey": base64.b64encode(self._device_pub).decode("ascii"),
        }
        base = os.path.basename(abs_path)
        tmp = os.path.join(parent, f".{base}.tmp.{os.getpid()}.{secrets.token_hex(8)}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        for opt in ("O_NOFOLLOW", "O_CLOEXEC"):
            flags |= getattr(os, opt, 0)
        fd = os.open(tmp, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd = -1
                json.dump(payload, fh, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, abs_path)
        finally:
            if fd >= 0:
                os.close(fd)
            if os.path.lexists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    # --- Loopback HTTP (:8010) and Local HTTPS (:8084 auth gate) ---

    def start_config_http(self, host: str = "127.0.0.1", port: int = 0) -> int:
        clean_host = validate_loopback_host(host)
        clean_port = validate_port(port, allow_zero=True)
        with self._lock:
            if self._closed:
                raise RuntimeError("VirtualBeniRobot is closed")
            if self._config_server is not None:
                assert self.config_port is not None
                return self.config_port
            robot = self

            class _ConfigHandler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def do_GET(self) -> None:
                    if self.path == "/config/v1/local/health":
                        body = json.dumps(
                            {
                                "code": 0,
                                "service": "config_agent_localpush",
                                "virtual": True,
                                "profile": robot.profile.name,
                                "device_sn": robot.device_sn,
                            }
                        ).encode("utf-8")
                        self.send_response(200)
                    else:
                        body = b'{"code":404,"error":"NOT_FOUND"}'
                        self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, fmt: str, *args: object) -> None:
                    pass

            srv = http.server.ThreadingHTTPServer((clean_host, clean_port), _ConfigHandler)
            self._config_server = srv
            self.config_port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self._config_thread = t
            return self.config_port

    def start_local_https(self, host: str = "127.0.0.1", port: int = 0) -> int:
        """Start loopback TLS 1.3 auth-gate mimicking Beni's md_lz_https (:8080/:8084)."""
        clean_host = validate_loopback_host(host)
        clean_port = validate_port(port, allow_zero=True)
        with self._lock:
            if self._closed:
                raise RuntimeError("VirtualBeniRobot is closed")
            if self._https_server is not None:
                assert self.https_port is not None
                return self.https_port

            class _HttpsHandler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def do_GET(self) -> None:
                    body = json.dumps(
                        {"code": 401, "error": "AUTH_REQUIRED", "message": "Bearer token required"}
                    ).encode("utf-8")
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", "Bearer")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, fmt: str, *args: object) -> None:
                    pass

            srv = http.server.ThreadingHTTPServer((clean_host, clean_port), _HttpsHandler)
            try:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_3
                ctx.load_cert_chain(certfile=self.tee.chain_pem_path, keyfile=self.tee.leaf_key_path)
                srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
            except BaseException:
                srv.server_close()
                raise
            self._https_server = srv
            self.https_port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self._https_thread = t
            return self.https_port

    # --- Fault Injection & Telemetry Controls ---

    def inject_rpc_delay(self, topic: str, delay_s: float) -> None:
        if isinstance(delay_s, bool) or not isinstance(delay_s, (int, float)) or not math.isfinite(delay_s) or delay_s < 0:
            raise ValueError("delay_s must be a finite non-negative number")
        with self._lock:
            if delay_s == 0:
                self._rpc_delays.pop(topic, None)
            else:
                self._rpc_delays[topic] = float(delay_s)

    def drop_next_rpc(self, topic: str, count: int = 1) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a non-negative integer")
        with self._lock:
            if count == 0:
                self._rpc_drops.pop(topic, None)
            else:
                self._rpc_drops[topic] = count

    def _publish_encrypted_if_session(self, topic: str, plaintext: bytes) -> bool:
        with self._lock:
            sess = self._session
            if self._closed or sess is None or not self._session_confirmed or not sess.established:
                return False
            env = sess.encrypt_message(topic, plaintext)
        self.transport.publish(topic, bec.wrap_zenoh_encrypted(env))
        return True

    def _next_telem_seq(self) -> int:
        with self._lock:
            self._telem_seq += 1
            return self._telem_seq

    def encode_hms_active_snapshot(self) -> bytes:
        seq = self._next_telem_seq()
        with self._lock:
            faults = list(self._hms_faults.values())
            offset = self._hms_offset
            rev = self._hms_revision
            rec_state = self._hms_recovery_state
            daemon_id = self._hms_daemon_id
        inner = bec.pb_varint_field(1, offset) + bec.pb_varint_field(2, len(faults))
        if faults:
            inner += (
                bec.pb_bytes_field(3, b"".join(bec.encode_varint(f.module_id) for f in faults))
                + bec.pb_bytes_field(4, b"".join(bec.encode_varint(f.fault_code) for f in faults))
                + bec.pb_bytes_field(5, b"".join(bec.encode_varint(f.instance_id) for f in faults))
                + bec.pb_bytes_field(6, b"".join(bec.encode_varint(f.severity) for f in faults))
                + bec.pb_bytes_field(7, b"".join(bec.encode_varint(f.first_assert_ts) for f in faults))
                + bec.pb_bytes_field(8, b"".join(bec.encode_varint(f.last_update_ts) for f in faults))
            )
        inner += (
            bec.pb_varint_field(9, daemon_id)
            + bec.pb_varint_field(10, rev)
            + bec.pb_varint_field(11, rec_state)
            + bec.pb_varint_field(12, 0)
            + bec.pb_varint_field(13, 0)
        )
        return bec.pb_bytes_field(1, bec._wire_header(seq)) + bec.pb_bytes_field(2, inner)

    def inject_hms_fault(
        self,
        fault_code: int,
        *,
        instance_id: int = 0,
        severity: int = 3,
        module_id: int | None = None,
    ) -> dict[str, Any]:
        """Assert an HMS fault and emit event_broadcast + active_snapshot if connected."""
        if isinstance(fault_code, bool) or not isinstance(fault_code, int) or not (0 <= fault_code <= 0xFFFFFFFF):
            raise ValueError(f"fault_code must be uint32, got {fault_code!r}")
        if isinstance(instance_id, bool) or not isinstance(instance_id, int) or not (0 <= instance_id <= 0xFFFFFFFF):
            raise ValueError(f"instance_id must be uint32, got {instance_id!r}")
        if isinstance(severity, bool) or not isinstance(severity, int) or not (0 <= severity <= 3):
            raise ValueError(f"severity must be 0..3, got {severity!r}")
        if module_id is None:
            mod_id = (fault_code >> 16) & 0xFFFF
        elif isinstance(module_id, bool) or not isinstance(module_id, int) or not (0 <= module_id <= 0xFFFF):
            raise ValueError(f"module_id must be uint16, got {module_id!r}")
        else:
            mod_id = module_id

        now_ms = int(time.time() * 1000)
        key = (fault_code, instance_id)
        with self._lock:
            existing = self._hms_faults.get(key)
            self._hms_revision += 1
            self._hms_offset += 1
            if existing is None:
                kind = 1  # ASSERT
                self._hms_faults[key] = ActiveHmsFault(
                    module_id=mod_id,
                    fault_code=fault_code,
                    instance_id=instance_id,
                    severity=severity,
                    first_assert_ts=now_ms,
                    last_update_ts=now_ms,
                )
            else:
                kind = 3  # UPDATE
                existing.module_id = mod_id
                existing.severity = severity
                existing.last_update_ts = now_ms
            offset = self._hms_offset
            rev = self._hms_revision
            daemon_id = self._hms_daemon_id
            rec_state = self._hms_recovery_state

        evt_seq = self._next_telem_seq()
        evt_inner = (
            bec.pb_varint_field(1, offset)
            + bec.pb_varint_field(2, mod_id)
            + bec.pb_varint_field(3, fault_code)
            + bec.pb_varint_field(4, instance_id)
            + bec.pb_varint_field(5, kind)
            + bec.pb_varint_field(6, severity)
            + bec.pb_varint_field(7, now_ms)
            + bec.pb_varint_field(8, daemon_id)
            + bec.pb_varint_field(9, rev)
            + bec.pb_varint_field(10, 1)  # LIVE
            + bec.pb_varint_field(11, rec_state)
        )
        evt_pt = bec.pb_bytes_field(1, bec._wire_header(evt_seq)) + bec.pb_bytes_field(2, evt_inner)
        self._publish_encrypted_if_session(btele.TOPIC_HMS_EVENT_BROADCAST, evt_pt)
        self._publish_encrypted_if_session(btele.TOPIC_HMS_ACTIVE_SNAPSHOT, self.encode_hms_active_snapshot())
        return {"fault_code": f"0x{fault_code:08X}", "instance_id": instance_id, "revision": rev, "kind": kind}

    def clear_hms_fault(self, fault_code: int, *, instance_id: int = 0) -> bool:
        """Clear an active HMS fault and emit CLEAR event + updated active_snapshot."""
        if isinstance(fault_code, bool) or not isinstance(fault_code, int) or not (0 <= fault_code <= 0xFFFFFFFF):
            raise ValueError(f"fault_code must be uint32, got {fault_code!r}")
        if isinstance(instance_id, bool) or not isinstance(instance_id, int) or not (0 <= instance_id <= 0xFFFFFFFF):
            raise ValueError(f"instance_id must be uint32, got {instance_id!r}")
        now_ms = int(time.time() * 1000)
        key = (fault_code, instance_id)
        with self._lock:
            removed = self._hms_faults.pop(key, None)
            if removed is None:
                return False
            self._hms_revision += 1
            self._hms_offset += 1
            offset = self._hms_offset
            rev = self._hms_revision
            daemon_id = self._hms_daemon_id
            rec_state = self._hms_recovery_state

        evt_seq = self._next_telem_seq()
        evt_inner = (
            bec.pb_varint_field(1, offset)
            + bec.pb_varint_field(2, removed.module_id)
            + bec.pb_varint_field(3, fault_code)
            + bec.pb_varint_field(4, instance_id)
            + bec.pb_varint_field(5, 2)  # CLEAR
            + bec.pb_varint_field(6, removed.severity)
            + bec.pb_varint_field(7, now_ms)
            + bec.pb_varint_field(8, daemon_id)
            + bec.pb_varint_field(9, rev)
            + bec.pb_varint_field(10, 1)  # LIVE
            + bec.pb_varint_field(11, rec_state)
        )
        evt_pt = bec.pb_bytes_field(1, bec._wire_header(evt_seq)) + bec.pb_bytes_field(2, evt_inner)
        self._publish_encrypted_if_session(btele.TOPIC_HMS_EVENT_BROADCAST, evt_pt)
        self._publish_encrypted_if_session(btele.TOPIC_HMS_ACTIVE_SNAPSHOT, self.encode_hms_active_snapshot())
        return True

    def set_battery_soc(
        self, soc: int, *, power_bits: int | None = None, abnormal_flags: int | None = None
    ) -> None:
        if isinstance(soc, bool) or not isinstance(soc, int) or not (0 <= soc <= 100):
            raise ValueError(f"soc must be int 0..100, got {soc!r}")
        if power_bits is not None:
            if isinstance(power_bits, bool) or not isinstance(power_bits, int) or not (0 <= power_bits <= 0xFF):
                raise ValueError(f"power_bits must be uint8, got {power_bits!r}")
        if abnormal_flags is not None:
            if isinstance(abnormal_flags, bool) or not isinstance(abnormal_flags, int) or not (0 <= abnormal_flags <= 0xFFFF):
                raise ValueError(f"abnormal_flags must be uint16, got {abnormal_flags!r}")
        with self._lock:
            self.battery_soc = soc
            if power_bits is not None:
                self.power_bits = power_bits
            if abnormal_flags is not None:
                self.pmu_abnormal_flags = abnormal_flags
        self.publish_pmu_status()
        if self.auto_battery_hms:
            if soc < 25:
                self.inject_hms_fault(0xF0010005, severity=2)
            else:
                self.clear_hms_fault(0xF0010005)
            if soc < 10:
                self.inject_hms_fault(0xF0010006, severity=3)
            else:
                self.clear_hms_fault(0xF0010006)

    def publish_pmu_status(self) -> bool:
        seq = self._next_telem_seq()
        with self._lock:
            inner = (
                bec.pb_varint_field(1, self.battery_soc)
                + bec.pb_varint_field(2, self.power_bits)
                + bec.pb_varint_field(3, self.pmu_abnormal_flags)
            )
        pt = bec.pb_bytes_field(1, bec._wire_header(seq)) + bec.pb_bytes_field(2, inner)
        return self._publish_encrypted_if_session(btele.TOPIC_PMU_OSD_STATUS, pt)

    def publish_robot_status(self) -> bool:
        seq = self._next_telem_seq()
        with self._lock:
            vel_cm = int(round(self.velocity_mps * 100.0))
            pitch_d10 = int(round(self.pitch_deg * 10.0))
            gimbal_d10 = int(round(self.gimbal_deg * 10.0))
            roll_d10 = int(round(self.roll_deg * 10.0))
            inner = (
                bec.pb_varint_field(1, self.robot_state)
                + bec.pb_varint_field(2, _zigzag_encode_32(vel_cm))
                + _pb_fixed32_field(3, self.trip_odom_dis)
                + bec.pb_varint_field(4, 0)
                + bec.pb_varint_field(5, _zigzag_encode_32(pitch_d10))
                + bec.pb_varint_field(6, _zigzag_encode_32(gimbal_d10))
                + bec.pb_varint_field(7, _zigzag_encode_32(roll_d10))
                + bec.pb_varint_field(8, self.height_mm)
                + bec.pb_varint_field(9, self.sport_mode)
                + bec.pb_varint_field(10, 0)
                + _pb_fixed32_field(11, self.session_odom_dis)
            )
        pt = bec.pb_bytes_field(1, bec._wire_header(seq)) + bec.pb_bytes_field(2, inner)
        return self._publish_encrypted_if_session(btele.TOPIC_ROBOT_STATUS, pt)

    def publish_telemetry_tick(self) -> None:
        self.publish_pmu_status()
        self.publish_robot_status()
        self._publish_encrypted_if_session(btele.TOPIC_HMS_ACTIVE_SNAPSHOT, self.encode_hms_active_snapshot())

    # --- MD-TS Handshake & All 19 Read-Only RPC Handlers ---

    def _send_rpc_reply(self, sess: bec.MdTsSession, rsp_topic: str, rsp_pt: bytes) -> None:
        with self._lock:
            if self._closed or self._session is not sess or not self._session_confirmed or not sess.established:
                return
            rsp_env = sess.encrypt_message(rsp_topic, rsp_pt)
        self.transport.publish(rsp_topic, bec.wrap_zenoh_encrypted(rsp_env))

    def _on_app_sample(self, topic: str, wire_payload: bytes) -> None:
        if topic == bec.TOPIC_APP_SESSION:
            self._handle_session_msg(wire_payload)
            return

        with self._lock:
            if self._closed:
                return
            sess = self._session
            confirmed = self._session_confirmed
        if sess is None or not confirmed or not sess.established:
            return

        try:
            env = bec.unwrap_zenoh_encrypted(wire_payload)
            pt = sess.decrypt_message(topic, env)
        except bec.MdTsError:
            return

        with self._lock:
            if self._closed or self._session is not sess:
                return
            self.rpc_counts[topic] = self.rpc_counts.get(topic, 0) + 1
            drops = self._rpc_drops.get(topic, 0)
            if drops > 0:
                if drops == 1:
                    self._rpc_drops.pop(topic, None)
                else:
                    self._rpc_drops[topic] = drops - 1
                return
            delay = self._rpc_delays.get(topic, 0.0)

        try:
            req_fields = dict((f, v) for f, _, v in bec.pb_parse_fields(pt))
            hdr_raw = req_fields.get(1, b"")
            inner_raw = req_fields.get(2, b"")
            if not isinstance(hdr_raw, bytes) or not isinstance(inner_raw, bytes):
                return
            seq = bec._decode_wire_header(hdr_raw)["seq_num"]
            rsp = self._dispatch_rpc(topic, seq, inner_raw)
        except (bec.MdTsError, RuntimeError, ValueError):
            return

        if rsp is None:
            return
        rsp_topic, rsp_data = rsp
        rsp_pt = bec.pb_bytes_field(1, bec._wire_header(seq)) + bec.pb_bytes_field(2, rsp_data)

        if delay > 0:
            timer: threading.Timer | None = None

            def _delayed_send() -> None:
                try:
                    self._send_rpc_reply(sess, rsp_topic, rsp_pt)
                finally:
                    with self._lock:
                        if timer is not None:
                            self._pending_timers.discard(timer)

            timer = threading.Timer(delay, _delayed_send)
            timer.daemon = True
            with self._lock:
                if self._closed:
                    return
                self._pending_timers.add(timer)
            timer.start()
            return

        self._send_rpc_reply(sess, rsp_topic, rsp_pt)

    def _handle_session_msg(self, wire_payload: bytes) -> None:
        # Try ClientHello first (supports re-handshake session displacement like md_netmanager)
        try:
            hs_raw = bec.unwrap_zenoh_handshake(wire_payload)
        except bec.MdTsError:
            hs_raw = None

        if hs_raw is not None:
            try:
                kid, kver, rand_c = bec.parse_client_hello(hs_raw)
            except bec.MdTsError:
                return
            if not hmac.compare_digest(kid, self.key_id) or kver != self.key_version:
                return
            rand_s = os.urandom(32)
            sid = os.urandom(8)
            while sid == b"\x00" * 8:
                sid = os.urandom(8)
            sess = bec.MdTsSession(
                local_priv=self._device_priv,
                peer_pub=self._client_pub,
                key_id=kid,
                key_version=kver,
                role=bec.ROLE_SERVER,
                rand_c=rand_c,
                rand_s=rand_s,
                session_id=sid,
                crypto=self.crypto,
            )
            with self._lock:
                if self._closed:
                    return
                self._session = sess
                self._session_confirmed = False
            sh_raw = bec.build_server_hello(kid, kver, rand_s, sid)
            self.transport.publish(bec.TOPIC_DEV_SESSION, bec.wrap_zenoh_handshake(sh_raw))
            return

        # Otherwise handle ClientConfirm
        with self._lock:
            if self._closed:
                return
            sess = self._session
            already_confirmed = self._session_confirmed
        if sess is None or already_confirmed or sess.established:
            return
        try:
            env = bec.unwrap_zenoh_encrypted(wire_payload)
            sess.verify_client_confirm(env)
            sc_env = sess.build_server_confirm()
        except bec.MdTsError:
            return
        # Ensure ServerConfirm is emitted before any counter>=1 telemetry can fire
        with self._lock:
            if self._closed or self._session is not sess:
                return
            self.transport.publish(bec.TOPIC_DEV_SESSION, bec.wrap_zenoh_encrypted(sc_env))
            self._session_confirmed = True
        self._publish_encrypted_if_session(btele.TOPIC_HMS_ACTIVE_SNAPSHOT, self.encode_hms_active_snapshot())

    def _dispatch_rpc(self, topic: str, seq: int, inner_raw: bytes) -> tuple[str, bytes] | None:
        inner = dict((f, v) for f, _, v in bec.pb_parse_fields(inner_raw)) if inner_raw else {}

        if topic == bec.TOPIC_GET_VERSION_REQ:
            p = self.profile
            return bec.TOPIC_GET_VERSION_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, 1)
                + bec.pb_varint_field(3, 0)
                + bec.pb_bytes_field(4, p.hw_version.encode("ascii").ljust(16, b"\x00"))
                + bec.pb_bytes_field(5, bytes(p.loader_bytes))
                + bec.pb_bytes_field(6, bytes(p.fw_bytes))
                + bec.pb_varint_field(7, 0)
            )

        if topic == bec.TOPIC_GET_CRYPTO_INFO_REQ:
            return bec.TOPIC_GET_CRYPTO_INFO_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, 2)
                + bec.pb_varint_field(3, 1)
                + bec.pb_bytes_field(4, self.profile.batch_id.encode("ascii"))
            )

        if topic == bec.TOPIC_GET_PARTITION_SIZE_REQ:
            # Enforce exact md_videotrans wire format: 32-byte name, present u8 slot, 3 zero reserved bytes
            raw_name = inner.get(1)
            slot = inner.get(2)
            resv = inner.get(3)
            if (
                not isinstance(raw_name, bytes)
                or len(raw_name) != 32
                or not isinstance(slot, int)
                or not (0 <= slot <= 255)
                or resv != b"\x00\x00\x00"
            ):
                return bec.TOPIC_GET_PARTITION_SIZE_RSP, (
                    bec.pb_varint_field(1, 1) + bec.pb_varint_field(2, 1)
                )
            name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
            pinfo = LZ110_PARTITIONS.get(name)
            if pinfo is None:
                return bec.TOPIC_GET_PARTITION_SIZE_RSP, (
                    bec.pb_varint_field(1, 2) + bec.pb_varint_field(2, 1)
                )
            ptype, size_bytes = pinfo
            return bec.TOPIC_GET_PARTITION_SIZE_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, 1)
                + bec.pb_varint_field(3, ptype)
                + bec.pb_varint_field(4, slot)
                + bec.pb_varint_field(5, size_bytes)
            )

        if topic == bec.TOPIC_GET_MODULE_VERSION_REQ:
            raw_sender = inner.get(1)
            sender = raw_sender if isinstance(raw_sender, int) else bec.DEFAULT_MODULE_SENDER
            receiver = int(inner.get(2, 0)) if isinstance(inner.get(2), int) else 0
            mver = self.profile.module_versions.get(receiver)
            if mver is None:
                return bec.TOPIC_GET_MODULE_VERSION_RSP, (
                    bec.pb_varint_field(1, 1)
                    + bec.pb_varint_field(2, sender)
                    + bec.pb_varint_field(3, receiver)
                )
            ldr_b, fw_b = mver
            return bec.TOPIC_GET_MODULE_VERSION_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, sender)
                + bec.pb_varint_field(3, receiver)
                + bec.pb_bytes_field(7, ldr_b)
                + bec.pb_bytes_field(8, fw_b)
            )

        if topic == bec.TOPIC_ROBOT_SN_REQ:
            sn_type = int(inner.get(1, 0)) if isinstance(inner.get(1), int) else 0
            sn_b = self.device_sn.encode("ascii")
            return bec.TOPIC_ROBOT_SN_RSP, (
                bec.pb_varint_field(1, sn_type)
                + bec.pb_varint_field(2, len(sn_b))
                + bec.pb_bytes_field(3, sn_b.ljust(128, b"\x00"))
            )

        if topic == bec.TOPIC_CORE_BOARD_SN_REQ:
            return bec.TOPIC_CORE_BOARD_SN_RSP, (
                bec.pb_varint_field(1, 0) + bec.pb_bytes_field(2, self.core_board_sn.encode("ascii"))
            )

        if topic == bec.TOPIC_ACTIVATION_STATE_REQ:
            with self._lock:
                act_state, act_ts = self.activation_state, self.activation_ts
            return bec.TOPIC_ACTIVATION_STATE_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, act_state)
                + bec.pb_varint_field(3, act_ts)
            )

        if topic == bec.TOPIC_LOCAL_TLS_IDENTITY_REQ:
            return bec.TOPIC_LOCAL_TLS_IDENTITY_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_bytes_field(2, self.device_sn.encode("ascii").ljust(64, b"\x00"))
                + bec.pb_varint_field(3, len(self.tee.chain_pem))
                + bec.pb_bytes_field(4, self.tee.chain_pem)
            )

        if topic == bec.TOPIC_GET_PARAMETER_REQ:
            cat = int(inner.get(1, 0)) if isinstance(inner.get(1), int) else 0
            pid = int(inner.get(2, 0)) if isinstance(inner.get(2), int) else 0
            spec = bec.PARAM_CENTER_CATALOG.get((cat, pid))
            if spec is None:
                return bec.TOPIC_GET_PARAMETER_RSP, (
                    bec.pb_varint_field(1, 2)
                    + bec.pb_varint_field(2, cat)
                    + bec.pb_varint_field(3, pid)
                )
            _, ptype = spec
            with self._lock:
                val = self.params.get((cat, pid), "" if ptype in (11, 12) else 0)
            raw_v = _encode_param_value(ptype, val)
            return bec.TOPIC_GET_PARAMETER_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, cat)
                + bec.pb_varint_field(3, pid)
                + bec.pb_varint_field(4, ptype)
                + bec.pb_varint_field(5, len(raw_v))
                + bec.pb_bytes_field(6, raw_v.ljust(128, b"\x00"))
            )

        if topic == bec.TOPIC_CAP_HW_SNAPSHOT_REQ:
            profs_inner = b""
            for pid, res_txt, num, den in DEFAULT_CAMERA_PROFILES:
                fps = bec.pb_varint_field(1, num) + bec.pb_varint_field(2, den)
                pmsg = (
                    bec.pb_varint_field(1, pid)
                    + bec.pb_bytes_field(2, res_txt.encode("ascii"))
                    + bec.pb_bytes_field(3, fps)
                )
                profs_inner += bec.pb_bytes_field(2, pmsg)
            profs_cap = bec.pb_varint_field(1, 1) + bec.pb_bytes_field(2, profs_inner)
            packed_iso = b"".join(bec.encode_varint(v) for v in DEFAULT_ISO_VALUES)
            iso_cap = bec.pb_varint_field(1, 1) + bec.pb_bytes_field(2, bec.pb_bytes_field(1, packed_iso))
            return bec.TOPIC_CAP_HW_SNAPSHOT_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_bytes_field(2, profs_cap)
                + bec.pb_bytes_field(3, iso_cap)
            )

        if topic == bec.TOPIC_CAP_SW_SNAPSHOT_REQ:
            vl = bec.pb_varint_field(1, 2) + bec.pb_varint_field(2, 3)  # zh-CN + en-US
            return bec.TOPIC_CAP_SW_SNAPSHOT_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_bytes_field(2, bec.pb_varint_field(1, 1))
                + bec.pb_bytes_field(6, bec.pb_varint_field(1, self.profile.local_http_version))
                + bec.pb_bytes_field(7, vl)
                + bec.pb_bytes_field(8, bec.pb_varint_field(1, self.profile.trajectory_replay_version))
            )

        if topic == bec.TOPIC_PING_REQ:
            pdata = inner.get(1, b"")
            if not isinstance(pdata, bytes) or len(pdata) != bec.PING_DATA_WIRE_LEN:
                return bec.TOPIC_PING_RSP, bec.pb_varint_field(1, 1)
            return bec.TOPIC_PING_RSP, (
                bec.pb_varint_field(1, 0) + bec.pb_bytes_field(2, pdata)
            )

        if topic == bec.TOPIC_DEVICE_ATTEST_REQ:
            chal = inner.get(1, b"")
            if not isinstance(chal, bytes) or len(chal) != bec.ATTEST_CHALLENGE_LEN:
                return bec.TOPIC_DEVICE_ATTEST_RSP, bec.pb_varint_field(1, 1)
            sig_raw = self.tee.sign_challenge_raw_rs(chal)
            return bec.TOPIC_DEVICE_ATTEST_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, len(self.tee.leaf_der))
                + bec.pb_bytes_field(3, self.tee.leaf_der)
                + bec.pb_bytes_field(4, sig_raw)
            )

        if topic == bec.TOPIC_ACCESSORY_LIST_REQ:
            filter_type = int(inner.get(1, 0)) if isinstance(inner.get(1), int) else 0
            with self._lock:
                acc_snap = [dict(a) for a in self.accessories]
            entries_buf = bytearray()
            count = 0
            for acc in acc_snap:
                if filter_type != 0 and acc["type"] != filter_type:
                    continue
                sn_b = str(acc["sn"]).encode("ascii")[:240]
                body = (
                    bytes([acc["type"] & 0xFF])
                    + struct.pack(">H", acc["host_id"] & 0xFFFF)
                    + bytes([acc.get("flags", 0) & 0xFF])
                    + struct.pack("<I", acc.get("paired_timestamp", 0) & 0xFFFFFFFF)
                    + bytes([len(sn_b)])
                    + sn_b
                )
                entries_buf.append(len(body))
                entries_buf.extend(body)
                count += 1
            return bec.TOPIC_ACCESSORY_LIST_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, count)
                + bec.pb_varint_field(3, len(entries_buf))
                + bec.pb_bytes_field(4, bytes(entries_buf))
            )

        if topic == bec.TOPIC_PNL_MODE_QUERY_REQ:
            with self._lock:
                pnl_mode = self.pnl_mode
            return bec.TOPIC_PNL_MODE_QUERY_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_varint_field(2, pnl_mode)
                + bec.pb_varint_field(3, 0)
                + bec.pb_varint_field(4, 0)
            )

        if topic == bec.TOPIC_CAMERA_PRE_RECORD_GET_REQ:
            with self._lock:
                pr_en, pr_dur = self.pre_record_enabled, self.pre_record_duration_s
            return bec.TOPIC_CAMERA_PRE_RECORD_GET_RSP, (
                bec.pb_varint_field(2, 0)
                + bec.pb_varint_field(3, 1 if pr_en else 0)
                + bec.pb_varint_field(4, pr_dur)
            )

        if topic == bec.TOPIC_GAME_MENU_GET_REQ:
            with self._lock:
                slots_b = bytes(self.game_menu_slots)
                others_b = bytes(self.game_menu_others)
            cfg = (
                bec.pb_varint_field(1, 1)
                + bec.pb_varint_field(2, 1)
                + bec.pb_varint_field(3, 2751014557)
                + bec.pb_bytes_field(4, slots_b)
                + bec.pb_bytes_field(5, others_b)
            )
            return bec.TOPIC_GAME_MENU_GET_RSP, (
                bec.pb_varint_field(1, 0)
                + bec.pb_bytes_field(2, cfg)
                + bec.pb_bytes_field(3, slots_b)
                + bec.pb_varint_field(4, 0)
            )

        if topic == bec.TOPIC_TRAJECTORY_CATALOG_REQ:
            req_ver = int(inner.get(1, 0)) if isinstance(inner.get(1), int) else 0
            fmt_ver = self.profile.trajectory_replay_version
            if req_ver != fmt_ver:
                return bec.TOPIC_TRAJECTORY_CATALOG_RSP, (
                    bec.pb_varint_field(1, 0)
                    + bec.pb_varint_field(8, fmt_ver)
                    + bec.pb_varint_field(9, 1)
                )
            with self._lock:
                trjs = [dict(t) for t in self.trajectories]
            rsp_data = bec.pb_varint_field(1, len(trjs))
            for trj in trjs:
                id_b = str(trj["id"]).encode("utf-8")
                nm_b = str(trj["name"]).encode("utf-8")
                desc = (
                    bec.pb_varint_field(1, len(id_b))
                    + bec.pb_bytes_field(2, id_b)
                    + bec.pb_varint_field(3, len(nm_b))
                    + bec.pb_bytes_field(4, nm_b)
                    + bec.pb_varint_field(5, int(trj.get("sample_count", 0)))
                )
                rsp_data += bec.pb_bytes_field(7, desc)
            rsp_data += bec.pb_varint_field(8, fmt_ver) + bec.pb_varint_field(9, 0)
            return bec.TOPIC_TRAJECTORY_CATALOG_RSP, rsp_data

        if topic == bec.TOPIC_WIFI_SWITCH_RESULT_REQ:
            with self._lock:
                w_val = self.wifi_switch_valid
                w_pend = self.wifi_switch_pending
                w_res = self.wifi_switch_result
                w_mode = self.wifi_mode
            return bec.TOPIC_WIFI_SWITCH_RESULT_RSP, (
                bec.pb_varint_field(1, 1 if w_val else 0)
                + bec.pb_varint_field(2, 1 if w_pend else 0)
                + bec.pb_varint_field(3, w_res)
                + bec.pb_varint_field(4, w_mode)
                + bec.pb_bytes_field(5, b"\x00\x00\x00\x00")
            )

        return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._session_confirmed = False
            timers = list(self._pending_timers)
            self._pending_timers.clear()
            cfg_srv, cfg_t = self._config_server, self._config_thread
            https_srv, https_t = self._https_server, self._https_thread
            self._config_server = None
            self._config_thread = None
            self._https_server = None
            self._https_thread = None

        for tmr in timers:
            try:
                tmr.cancel()
            except Exception:
                pass
        for srv, thr in ((cfg_srv, cfg_t), (https_srv, https_t)):
            if srv is not None:
                try:
                    srv.shutdown()
                except Exception:
                    pass
                try:
                    srv.server_close()
                except Exception:
                    pass
            if thr is not None:
                try:
                    thr.join(timeout=2.0)
                except Exception:
                    pass
        try:
            self.transport.close()
        except Exception:
            pass
        try:
            self.tee.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Built-In Comprehensive Self-Test (Both Profiles + Dynamic Attestation + TLS)
# ---------------------------------------------------------------------------


def _verify_local_https_auth_gate(
    port: int, chain_pem: bytes, expected_fqdn: str
) -> dict[str, Any]:
    """Verify TLS 1.3 partial-chain trust + SNI + 401 AUTH_REQUIRED against Virtual Beni."""
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx.load_verify_locations(cadata=chain_pem.decode("ascii"))
    ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    ctx.check_hostname = True
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as raw_sock:
        with ctx.wrap_socket(raw_sock, server_hostname=expected_fqdn) as tls_sock:
            tls_sock.sendall(
                f"GET / HTTP/1.1\r\nHost: {expected_fqdn}\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            resp = bytearray()
            while len(resp) < 65536:
                chunk = tls_sock.recv(4096)
                if not chunk:
                    break
                resp.extend(chunk)
            cipher = tls_sock.cipher()
    header_part = bytes(resp).split(b"\r\n\r\n", 1)[0].decode("iso-8859-1", errors="replace")
    status_line = header_part.splitlines()[0] if header_part else ""
    return {
        "tls_version": cipher[1] if cipher else None,
        "status_line": status_line,
        "has_bearer_challenge": "WWW-Authenticate: Bearer" in header_part,
        "ok": status_line.startswith("HTTP/1.1 401 ") and "WWW-Authenticate: Bearer" in header_part,
    }


def _run_selftest(crypto_pref: str) -> dict[str, Any]:
    crypto = bec.get_crypto_backend(crypto_pref)
    results: dict[str, Any] = {"status": "ok", "crypto_backend": crypto.name, "profiles": {}}

    for prof_name in ("V26.10.28.04", "V26.12.04.01"):
        bus = bec.LoopbackBus()
        robot = VirtualBeniRobot(bus, profile=prof_name, crypto=crypto)
        try:
            cfg_port = robot.start_config_http("127.0.0.1", 0)
            https_port = robot.start_local_https("127.0.0.1", 0)
            client = bec.BeniE2eClient(bus, robot.client_key_material, crypto=crypto, timeout=2.0)
            try:
                client.handshake()
                # Inject an HMS fault before probing
                robot.inject_hms_fault(0xF0030101, instance_id=1, severity=3)
                probe = client.tier1_probe(
                    partitions=tuple(LZ110_PARTITIONS.keys()),
                    include_all_params=True,
                    include_modules=True,
                    include_extended=True,
                    include_pem=True,
                    hms_seconds=0.0,
                    config_host="127.0.0.1",
                    config_port=cfg_port,
                )
                if not probe["extended"]["device_attest"]["signature_verified"]:
                    raise RuntimeError(f"{prof_name}: dynamic P-256 attestation failed")
                if not probe["ping"]["echo_match"]:
                    raise RuntimeError(f"{prof_name}: ping echo failed")
                if not probe["config_agent_health"]["ok"]:
                    raise RuntimeError(f"{prof_name}: :8010 config_agent health failed")
                if len(probe["parameters"]) != len(bec.PARAM_CENTER_CATALOG):
                    raise RuntimeError(f"{prof_name}: expected all 23 param_center keys")
                if probe["parameters"]["md_sys.rc.tracking_view_rotation"]["value"] != "0,1,2|111":
                    raise RuntimeError(f"{prof_name}: type-11 param_center string decode mismatch")

                chain_pem = probe["local_tls_identity"]["chain_pem"].encode("ascii")
                https_check = _verify_local_https_auth_gate(https_port, chain_pem, robot.tee.fqdn)
                if not https_check["ok"]:
                    raise RuntimeError(f"{prof_name}: local HTTPS TLS verification failed: {https_check}")

                # Verify clear_hms_fault broadcasts cleared snapshot
                cleared_snaps: list[dict[str, Any]] = []

                def _on_hms(topic: str, pt: bytes) -> None:
                    if topic == btele.TOPIC_HMS_ACTIVE_SNAPSHOT:
                        dec = btele.decode_telemetry(topic, pt)
                        if dec is not None:
                            cleared_snaps.append(dec["data"])

                client.add_listener(_on_hms)
                try:
                    robot.clear_hms_fault(0xF0030101, instance_id=1)
                finally:
                    client.remove_listener(_on_hms)
                if not cleared_snaps or cleared_snaps[-1]["count"] != 0:
                    raise RuntimeError(f"{prof_name}: HMS clear snapshot not observed")

                results["profiles"][prof_name] = {
                    "firmware_version": probe["version"]["firmware_version"],
                    "dm_verity": robot.profile.dm_verity,
                    "sdk_tier": robot.profile.sdk_tier,
                    "partitions_checked": len(probe["partitions"]),
                    "modules_checked": len(probe["modules"]),
                    "params_checked": len(probe["parameters"]),
                    "attest_verified": probe["extended"]["device_attest"]["signature_verified"],
                    "https_tls_check": https_check,
                    "config_health_ok": probe["config_agent_health"]["ok"],
                }
            finally:
                client.close()
        finally:
            robot.close()
    return results


# ---------------------------------------------------------------------------
# CLI Argument Validators & Entry Point
# ---------------------------------------------------------------------------


def _cli_device_sn(raw: str) -> str:
    try:
        return validate_device_sn(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _cli_zenoh_listen(raw: str) -> str:
    try:
        return validate_zenoh_loopback_endpoint(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _cli_port_or_zero(raw: str) -> int:
    try:
        v = int(raw, 10)
        return validate_port(v, allow_zero=True)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"port must be 0..65535, got {raw!r}") from exc


def _cli_pos_float(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite positive number, got {raw!r}")
    return v


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="beni_virtual_robot.py",
        description="Offline Virtual Beni (lz110) Digital Twin for pre-deploy testing (loopback only).",
        allow_abbrev=False,
    )
    ap.add_argument(
        "--crypto-backend",
        choices=("auto", "cryptography", "openssl"),
        default="auto",
        help="Crypto backend selection (default: auto)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Run full offline virtual robot verification across all profiles")

    p_srv = sub.add_parser("serve", help="Run standalone Virtual Beni over loopback Zenoh TCP + HTTP/HTTPS")
    p_srv.add_argument(
        "--listen",
        type=_cli_zenoh_listen,
        default="tcp/127.0.0.1:7449",
        help="Loopback Zenoh TCP listen endpoint (default: tcp/127.0.0.1:7449)",
    )
    p_srv.add_argument(
        "--profile",
        choices=sorted(FIRMWARE_PROFILES.keys()),
        default="V26.10.28.04",
        help="Simulated firmware profile (default: V26.10.28.04)",
    )
    p_srv.add_argument(
        "--device-sn",
        type=_cli_device_sn,
        default="VBENI026TEST0001",
        help="Simulated robot SN (RFC 1035 DNS label, default: VBENI026TEST0001)",
    )
    p_srv.add_argument(
        "--write-key-file",
        required=True,
        help="Path to write ephemeral 0600 E2eKeyMaterial JSON for beni_e2e_client.py",
    )
    p_srv.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --write-key-file if it already exists",
    )
    p_srv.add_argument(
        "--config-port",
        type=_cli_port_or_zero,
        default=18010,
        help="Loopback port for simulated :8010 config_agent (0 to disable, default: 18010)",
    )
    p_srv.add_argument(
        "--https-port",
        type=_cli_port_or_zero,
        default=18084,
        help="Loopback port for simulated local HTTPS auth-gate (0 to disable, default: 18084)",
    )
    p_srv.add_argument(
        "--tick-seconds",
        type=_cli_pos_float,
        default=1.0,
        help="Telemetry broadcast interval in seconds (default: 1.0)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        res = _run_selftest(args.crypto_backend)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "serve":
        crypto = bec.get_crypto_backend(args.crypto_backend)
        transport = ZenohServerTransport(args.listen)
        robot: VirtualBeniRobot | None = None
        stop_event = threading.Event()

        def _handle_sig(_signum: int, _frame: Any) -> None:
            stop_event.set()

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
        prev_sigint = signal.signal(signal.SIGINT, _handle_sig)
        try:
            robot = VirtualBeniRobot(
                transport,
                profile=args.profile,
                device_sn=args.device_sn,
                crypto=crypto,
            )
            robot.write_client_key_file(args.write_key_file, force=args.force)
            cfg_p = robot.start_config_http("127.0.0.1", args.config_port) if args.config_port > 0 else None
            https_p = robot.start_local_https("127.0.0.1", args.https_port) if args.https_port > 0 else None
            print(
                json.dumps(
                    {
                        "status": "serving",
                        "profile": robot.profile.name,
                        "device_sn": robot.device_sn,
                        "zenoh_listen": args.listen,
                        "key_file": args.write_key_file,
                        "config_http": f"http://127.0.0.1:{cfg_p}" if cfg_p else None,
                        "local_https": f"https://127.0.0.1:{https_p}" if https_p else None,
                    },
                    indent=2,
                ),
                flush=True,
            )
            while not stop_event.wait(args.tick_seconds):
                robot.publish_telemetry_tick()
            return 0
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
            if robot is not None:
                robot.close()
            else:
                transport.close()

    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (bec.MdTsError, ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
