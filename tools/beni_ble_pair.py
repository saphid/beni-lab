#!/usr/bin/env python3
"""BLE MD-TS key-provisioning and key-activation CLI for Mondo Robotics Beni (lz110).

Implements the verified V26.10.28.04 BLE pairing and BLE MD-TS activation protocol
from md_netmanager:
  - GATT service 0000fff0-0000-1000-8000-00805f9b34fb (write fff1, read fff2, notify fff3)
  - BLE wire framing: 0x55 | total_len | flags | cmd_type | payload | crc8(poly=0x2F, init=0x99)
  - Cleartext pairing messages (flags=0x00, cmd_type=0x55 in / 0x56 out):
      * PAIR_REQ     (0x01, 55 B payload -> 60 B frame)
      * PAIR_ACK     (0x02, 55 B payload -> 60 B frame)
      * PAIR_PENDING (0x03, 24 B payload -> 29 B frame)
      * PAIR_ERR     (0x7F, 25 B payload -> 30 B frame)
  - Pending pairing refresh every 30.5 s (md_netmanager 0x41b198 enforces a 30 s
    window and 0x43adf4 does not extend expire_time before expiry).
  - Immediate BLE MD-TS handshake (CHANNEL_BLE=1) on the same connection to promote
    newly paired keys from state=1 to state=2 (ACTIVE for Zenoh, 0x4e2950):
      * ClientHello   (0x04, 55 B cleartext, flags=0x00, cmd=0x55)
      * ServerHello   (0x05, 63 B cleartext, flags=0x00, cmd=0x56)
      * ClientConfirm (0x06, 87 B encrypted envelope, flags=0x04, cmd=0x55, hdr 55 5c 04 55)
      * ServerConfirm (0x07, 87 B encrypted envelope, flags=0x04, cmd=0x56, hdr 55 5c 04 56)

`bleak` is imported lazily only for live BLE subcommands (`scan`, `pair`, `activate`),
so `selftest` and protocol unit tests run cleanly under isolated system `python3 -I`.
Private key material is never printed to stdout or stderr.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import hmac
import importlib.util
import json
import math
import os
import re
import secrets
import stat
import struct
import sys
import tempfile
import time
from typing import Any, Protocol


def _load_e2e_module() -> Any:
    existing = sys.modules.get("beni_e2e_client")
    if existing is not None:
        return existing
    sibling = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beni_e2e_client.py")
    spec = importlib.util.spec_from_file_location("beni_e2e_client", sibling)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot locate sibling beni_e2e_client.py at {sibling}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["beni_e2e_client"] = mod
    spec.loader.exec_module(mod)
    return mod


e2e = _load_e2e_module()


# ---------------------------------------------------------------------------
# Protocol Constants (verified from V26.10.28.04 md_netmanager)
# ---------------------------------------------------------------------------

UUID_SVC = "0000fff0-0000-1000-8000-00805f9b34fb"
UUID_WRITE = "0000fff1-0000-1000-8000-00805f9b34fb"
UUID_NOTIFY = "0000fff3-0000-1000-8000-00805f9b34fb"

BLE_FRAME_MAGIC = 0x55
BLE_FRAME_OVERHEAD = 5  # magic + total_len + flags + cmd_type + crc8
BLE_MAX_PAYLOAD_LEN = 250  # total_len fits in uint8 (250 + 5 = 255)
BLE_FLAGS_CLEARTEXT = 0x00
BLE_FLAGS_ENCRYPTED = 0x04
BLE_CMD_C2S = 0x55
BLE_CMD_S2C = 0x56

BLE_CRC8_POLY = 0x2F
BLE_CRC8_INIT = 0x99

PAIR_PROTO_VER = 0x01
PAIR_SUB_VER = 0x01
PAIR_HEADER_LEN = 23  # proto_ver(1) + sub_ver(1) + msg_type(1) + key_id(16) + key_ver(4)

MSG_PAIR_REQ = 0x01
MSG_PAIR_ACK = 0x02
MSG_PAIR_PENDING = 0x03
MSG_CLIENT_HELLO = e2e.MSG_CLIENT_HELLO      # 0x04
MSG_SERVER_HELLO = e2e.MSG_SERVER_HELLO      # 0x05
MSG_CLIENT_CONFIRM = e2e.MSG_CLIENT_CONFIRM  # 0x06
MSG_SERVER_CONFIRM = e2e.MSG_SERVER_CONFIRM  # 0x07
MSG_PAIR_ERR = 0x7F

PAIR_REQ_LEN = 55      # 23 + 32 (client_pub)
PAIR_ACK_LEN = 55      # 23 + 32 (device_pub)
PAIR_PENDING_LEN = 24  # 23 + 1  (status)
PAIR_ERR_LEN = 25      # 23 + 2  (err_code)

BLE_AAD_LEN = 0x23  # 35 bytes
BLE_CONFIRM_HDR_C2S = bytes([0x55, 0x5C, 0x04, 0x55])
BLE_CONFIRM_HDR_S2C = bytes([0x55, 0x5C, 0x04, 0x56])

PAIR_REFRESH_INTERVAL_S = 30.5
DEFAULT_WAIT_SECONDS = 305.0
DEFAULT_CONNECT_TIMEOUT_S = 20.0
DEFAULT_HANDSHAKE_TIMEOUT_S = 10.0

_BLE_ADDR_RE = re.compile(
    r"\A(?:[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}|"
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12})\Z"
)
_PRINTABLE_ASCII_RE = re.compile(r"\A[\x20-\x7e]{1,64}\Z")


class BlePairError(Exception):
    """Base error for BLE pairing, framing, crypto, or file security failures."""


class BleProtocolError(BlePairError):
    """Wire framing, CRC, or protocol state-machine failure."""


class BleAuthError(BlePairError):
    """Cryptographic authentication or handshake verification failure."""


class BleTimeoutError(BlePairError):
    """Timed out waiting for a BLE response or user confirmation."""


# ---------------------------------------------------------------------------
# CRC-8 (poly=0x2F, init=0x99, MSB-first; matches md_netmanager 0x41cac0/0x4eeda0)
# ---------------------------------------------------------------------------


def _build_crc8_table(poly: int = BLE_CRC8_POLY) -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c << 1) ^ poly) & 0xFF if (c & 0x80) else (c << 1) & 0xFF
        table.append(c)
    return tuple(table)


BLE_CRC8_TABLE: tuple[int, ...] = _build_crc8_table()


def ble_crc8(data: bytes | bytearray | memoryview) -> int:
    """Compute Beni BLE CRC-8 (MSB-first, poly 0x2F, init 0x99, xorout 0x00)."""
    crc = BLE_CRC8_INIT
    tbl = BLE_CRC8_TABLE
    for b in data:
        crc = tbl[crc ^ b]
    return crc


# ---------------------------------------------------------------------------
# BLE Wire Framing & Incremental Streaming Reassembler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BleFrame:
    """Decoded and CRC-verified Beni BLE wire frame."""

    flags: int
    cmd_type: int
    payload: bytes
    raw_header: bytes  # 4-byte [0x55, total_len, flags, cmd_type]


def encode_ble_frame(
    payload: bytes,
    *,
    cmd_type: int = BLE_CMD_C2S,
    flags: int = BLE_FLAGS_CLEARTEXT,
) -> bytes:
    """Encode payload into a CRC-protected Beni BLE wire frame."""
    if not isinstance(payload, (bytes, bytearray)):
        raise BleProtocolError("payload must be bytes")
    if len(payload) > BLE_MAX_PAYLOAD_LEN:
        raise BleProtocolError(
            f"BLE payload length {len(payload)} exceeds max {BLE_MAX_PAYLOAD_LEN}"
        )
    if not (0 <= flags <= 0xFF) or not (0 <= cmd_type <= 0xFF):
        raise BleProtocolError("BLE flags and cmd_type must be uint8")
    total_len = len(payload) + BLE_FRAME_OVERHEAD
    header = bytes([BLE_FRAME_MAGIC, total_len, flags, cmd_type])
    body = header + bytes(payload)
    return body + bytes([ble_crc8(body)])


def decode_ble_frame(frame: bytes) -> BleFrame:
    """Strictly decode a single complete Beni BLE wire frame."""
    if len(frame) < BLE_FRAME_OVERHEAD:
        raise BleProtocolError(f"BLE frame too short: {len(frame)} bytes")
    if frame[0] != BLE_FRAME_MAGIC:
        raise BleProtocolError(f"invalid BLE magic: 0x{frame[0]:02x}")
    total_len = frame[1]
    if total_len < BLE_FRAME_OVERHEAD or total_len != len(frame):
        raise BleProtocolError(
            f"BLE frame length mismatch: header={total_len}, actual={len(frame)}"
        )
    expected_crc = ble_crc8(frame[:-1])
    if frame[-1] != expected_crc:
        raise BleProtocolError(
            f"BLE CRC-8 mismatch: got=0x{frame[-1]:02x}, expected=0x{expected_crc:02x}"
        )
    return BleFrame(
        flags=frame[2],
        cmd_type=frame[3],
        payload=frame[4:-1],
        raw_header=frame[:4],
    )


def chunk_ble_frame(frame: bytes, mtu: int | None = None) -> list[bytes]:
    """Split a BLE frame into ATT write chunks of max(20, mtu - 3) bytes."""
    if not frame:
        return []
    chunk_sz = max(20, (mtu if mtu is not None and mtu > 3 else 23) - 3)
    return [frame[i : i + chunk_sz] for i in range(0, len(frame), chunk_sz)]


class BleFrameParser:
    """Streaming BLE notification reassembler with magic & CRC-8 resync."""

    def __init__(self, *, max_buffer_bytes: int = 4096) -> None:
        if max_buffer_bytes < 256:
            raise ValueError("max_buffer_bytes must be >= 256")
        self._buf = bytearray()
        self._max_buffer_bytes = max_buffer_bytes
        self.crc_errors = 0
        self.resync_bytes = 0

    @property
    def buffered_bytes(self) -> int:
        return len(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def feed(self, chunk: bytes | bytearray | memoryview) -> list[BleFrame]:
        if chunk:
            self._buf.extend(chunk)
        frames: list[BleFrame] = []
        while len(self._buf) >= BLE_FRAME_OVERHEAD:
            if self._buf[0] != BLE_FRAME_MAGIC:
                idx = self._buf.find(bytes([BLE_FRAME_MAGIC]))
                if idx == -1:
                    self.resync_bytes += len(self._buf)
                    self._buf.clear()
                    break
                self.resync_bytes += idx
                del self._buf[:idx]
                if len(self._buf) < BLE_FRAME_OVERHEAD:
                    break
            flen = self._buf[1]
            if flen < BLE_FRAME_OVERHEAD:
                self.resync_bytes += 1
                del self._buf[0]
                continue
            if len(self._buf) < flen:
                break
            pkt = bytes(self._buf[:flen])
            if ble_crc8(pkt[:-1]) != pkt[-1]:
                self.crc_errors += 1
                self.resync_bytes += 1
                del self._buf[0]
                continue
            del self._buf[:flen]
            frames.append(
                BleFrame(
                    flags=pkt[2],
                    cmd_type=pkt[3],
                    payload=pkt[4:-1],
                    raw_header=pkt[:4],
                )
            )
        if len(self._buf) > self._max_buffer_bytes:
            drop = len(self._buf) - self._max_buffer_bytes
            self.resync_bytes += drop
            del self._buf[:drop]
        return frames


# ---------------------------------------------------------------------------
# Pairing Message Codecs (PAIR_REQ / PAIR_ACK / PAIR_PENDING / PAIR_ERR)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairReqMsg:
    key_id: bytes
    key_version: int
    client_pub: bytes


@dataclass(frozen=True)
class PairAckMsg:
    key_id: bytes
    key_version: int
    device_pub: bytes


@dataclass(frozen=True)
class PairPendingMsg:
    key_id: bytes
    key_version: int
    status: int


@dataclass(frozen=True)
class PairErrMsg:
    key_id: bytes
    key_version: int
    err_code: int


def _validate_key_header_fields(key_id: bytes, key_version: int) -> None:
    if len(key_id) != 16 or key_id == b"\x00" * 16:
        raise BleProtocolError("key_id must be 16 non-zero bytes")
    if not (1 <= key_version <= 0xFFFFFFFF):
        raise BleProtocolError("key_version must be uint32 >= 1")


def _encode_pair_header(msg_type: int, key_id: bytes, key_version: int) -> bytes:
    _validate_key_header_fields(key_id, key_version)
    return bytes([PAIR_PROTO_VER, PAIR_SUB_VER, msg_type]) + key_id + struct.pack(">I", key_version)


def _decode_pair_header(payload: bytes) -> tuple[int, bytes, int]:
    if len(payload) < PAIR_HEADER_LEN:
        raise BleProtocolError(f"pairing payload shorter than 23 B: {len(payload)}")
    if payload[0] != PAIR_PROTO_VER or payload[1] != PAIR_SUB_VER:
        raise BleProtocolError(f"unexpected pairing version header: {payload[:2].hex()}")
    msg_type = payload[2]
    key_id = payload[3:19]
    key_version = struct.unpack(">I", payload[19:23])[0]
    _validate_key_header_fields(key_id, key_version)
    return msg_type, key_id, key_version


def build_pair_req(key_id: bytes, key_version: int, client_pub: bytes) -> bytes:
    if len(client_pub) != 32 or client_pub == b"\x00" * 32:
        raise BleProtocolError("client_pub must be 32 non-zero bytes")
    payload = _encode_pair_header(MSG_PAIR_REQ, key_id, key_version) + client_pub
    if len(payload) != PAIR_REQ_LEN:
        raise BleProtocolError(f"internal error: PAIR_REQ len {len(payload)} != {PAIR_REQ_LEN}")
    return payload


def parse_pair_req(payload: bytes) -> PairReqMsg:
    if len(payload) != PAIR_REQ_LEN:
        raise BleProtocolError(f"PAIR_REQ must be {PAIR_REQ_LEN} bytes, got {len(payload)}")
    mtype, key_id, key_ver = _decode_pair_header(payload)
    if mtype != MSG_PAIR_REQ:
        raise BleProtocolError(f"expected PAIR_REQ (0x01), got 0x{mtype:02x}")
    client_pub = payload[23:55]
    if client_pub == b"\x00" * 32:
        raise BleProtocolError("PAIR_REQ has all-zero client_pub")
    return PairReqMsg(key_id=key_id, key_version=key_ver, client_pub=client_pub)


def build_pair_ack(key_id: bytes, key_version: int, device_pub: bytes) -> bytes:
    if len(device_pub) != 32 or device_pub == b"\x00" * 32:
        raise BleProtocolError("device_pub must be 32 non-zero bytes")
    payload = _encode_pair_header(MSG_PAIR_ACK, key_id, key_version) + device_pub
    if len(payload) != PAIR_ACK_LEN:
        raise BleProtocolError(f"internal error: PAIR_ACK len {len(payload)} != {PAIR_ACK_LEN}")
    return payload


def parse_pair_ack(payload: bytes) -> PairAckMsg:
    if len(payload) != PAIR_ACK_LEN:
        raise BleProtocolError(f"PAIR_ACK must be {PAIR_ACK_LEN} bytes, got {len(payload)}")
    mtype, key_id, key_ver = _decode_pair_header(payload)
    if mtype != MSG_PAIR_ACK:
        raise BleProtocolError(f"expected PAIR_ACK (0x02), got 0x{mtype:02x}")
    device_pub = payload[23:55]
    if device_pub == b"\x00" * 32:
        raise BleProtocolError("PAIR_ACK has all-zero device_pub")
    return PairAckMsg(key_id=key_id, key_version=key_ver, device_pub=device_pub)


def build_pair_pending(key_id: bytes, key_version: int, status: int = 0x00) -> bytes:
    if not (0 <= status <= 0xFF):
        raise BleProtocolError("PAIR_PENDING status must be uint8")
    payload = _encode_pair_header(MSG_PAIR_PENDING, key_id, key_version) + bytes([status])
    if len(payload) != PAIR_PENDING_LEN:
        raise BleProtocolError(
            f"internal error: PAIR_PENDING len {len(payload)} != {PAIR_PENDING_LEN}"
        )
    return payload


def parse_pair_pending(payload: bytes) -> PairPendingMsg:
    if len(payload) != PAIR_PENDING_LEN:
        raise BleProtocolError(
            f"PAIR_PENDING must be {PAIR_PENDING_LEN} bytes, got {len(payload)}"
        )
    mtype, key_id, key_ver = _decode_pair_header(payload)
    if mtype != MSG_PAIR_PENDING:
        raise BleProtocolError(f"expected PAIR_PENDING (0x03), got 0x{mtype:02x}")
    return PairPendingMsg(key_id=key_id, key_version=key_ver, status=payload[23])


def build_pair_err(key_id: bytes, key_version: int, err_code: int) -> bytes:
    if not (0 <= err_code <= 0xFFFF):
        raise BleProtocolError("PAIR_ERR err_code must be uint16")
    payload = _encode_pair_header(MSG_PAIR_ERR, key_id, key_version) + struct.pack(">H", err_code)
    if len(payload) != PAIR_ERR_LEN:
        raise BleProtocolError(f"internal error: PAIR_ERR len {len(payload)} != {PAIR_ERR_LEN}")
    return payload


def parse_pair_err(payload: bytes) -> PairErrMsg:
    if len(payload) != PAIR_ERR_LEN:
        raise BleProtocolError(f"PAIR_ERR must be {PAIR_ERR_LEN} bytes, got {len(payload)}")
    mtype, key_id, key_ver = _decode_pair_header(payload)
    if mtype != MSG_PAIR_ERR:
        raise BleProtocolError(f"expected PAIR_ERR (0x7F), got 0x{mtype:02x}")
    err_code = struct.unpack(">H", payload[23:25])[0]
    return PairErrMsg(key_id=key_id, key_version=key_ver, err_code=err_code)


def parse_pairing_message(
    payload: bytes,
) -> PairReqMsg | PairAckMsg | PairPendingMsg | PairErrMsg:
    mtype, _, _ = _decode_pair_header(payload)
    if mtype == MSG_PAIR_REQ:
        return parse_pair_req(payload)
    if mtype == MSG_PAIR_ACK:
        return parse_pair_ack(payload)
    if mtype == MSG_PAIR_PENDING:
        return parse_pair_pending(payload)
    if mtype == MSG_PAIR_ERR:
        return parse_pair_err(payload)
    raise BleProtocolError(f"unsupported pairing message type: 0x{mtype:02x}")


# ---------------------------------------------------------------------------
# BLE MD-TS Handshake Crypto (CHANNEL_BLE = 1, 35-byte AAD, 00*8 || be32(cnt))
# ---------------------------------------------------------------------------


def build_ble_aad(
    *,
    direction: int,
    session_id: bytes,
    counter: int,
    ble_hdr4: bytes,
) -> bytes:
    """Build exact 35-byte MD-TS-AAD for BLE channel (CHANNEL_BLE = 1)."""
    if direction not in (e2e.ROLE_CLIENT, e2e.ROLE_SERVER):
        raise BleProtocolError(f"invalid BLE AAD direction: {direction}")
    if len(session_id) != 8 or session_id == b"\x00" * 8:
        raise BleProtocolError("session_id must be 8 non-zero bytes")
    if not (0 <= counter <= e2e.MAX_COUNTER):
        raise BleProtocolError(f"counter out of range: {counter}")
    if len(ble_hdr4) != 4:
        raise BleProtocolError(f"ble_hdr4 must be 4 bytes, got {len(ble_hdr4)}")
    aad = (
        e2e.LABEL_AAD
        + bytes([e2e.PROTO_VERSION, e2e.CIPHER_SUITE, e2e.CHANNEL_BLE, direction, 0x01])
        + session_id
        + struct.pack(">II", 0, counter)
        + ble_hdr4
    )
    if len(aad) != BLE_AAD_LEN:
        raise BleProtocolError(f"internal error: BLE AAD len {len(aad)} != {BLE_AAD_LEN}")
    return aad


def make_ble_nonce(counter: int) -> bytes:
    """Build 12-byte AES-GCM nonce: 00*8 || be32(counter)."""
    if not (0 <= counter <= e2e.MAX_COUNTER):
        raise BleProtocolError(f"counter out of range: {counter}")
    return b"\x00" * 8 + struct.pack(">I", counter)


def derive_ble_session_keys(
    crypto: Any,
    *,
    local_priv: bytes,
    peer_pub: bytes,
    role: int,
    key_id: bytes,
    key_version: int,
    rand_c: bytes,
    rand_s: bytes,
    session_id: bytes,
) -> tuple[bytes, bytes, bytes]:
    """Derive (transcript_hash, key_c2s, key_s2c) for BLE channel (CHANNEL_BLE=1)."""
    if role not in (e2e.ROLE_CLIENT, e2e.ROLE_SERVER):
        raise BleProtocolError(f"invalid role: {role}")
    try:
        local_pub = crypto.x25519_public_from_private(local_priv)
        shared = crypto.x25519_exchange(local_priv, peer_pub)
    except e2e.MdTsAuthError as exc:
        raise BleAuthError(str(exc)) from exc
    except e2e.MdTsError as exc:
        raise BleProtocolError(str(exc)) from exc

    if role == e2e.ROLE_CLIENT:
        client_pub, device_pub = local_pub, peer_pub
    else:
        client_pub, device_pub = peer_pub, local_pub

    try:
        th = e2e.compute_transcript_hash(
            channel_type=e2e.CHANNEL_BLE,
            key_id=key_id,
            key_version=key_version,
            client_pub=client_pub,
            device_pub=device_pub,
            rand_c=rand_c,
            rand_s=rand_s,
            session_id=session_id,
        )
    except e2e.MdTsError as exc:
        raise BleProtocolError(str(exc)) from exc

    salt = hashlib.sha256(rand_c + rand_s).digest()

    def _derive_dir(direction: int) -> bytes:
        info = (
            e2e.LABEL_KEY
            + bytes([e2e.PROTO_VERSION, e2e.CIPHER_SUITE, e2e.CHANNEL_BLE, direction])
            + th
        )
        if len(info) != 46:
            raise BleProtocolError(f"internal error: HKDF info len {len(info)} != 46")
        return e2e.hkdf_sha256(shared, salt, info, 32)

    return th, _derive_dir(e2e.ROLE_CLIENT), _derive_dir(e2e.ROLE_SERVER)


class BleMdTsSession:
    """MD-TS BLE handshake session (supports both Client and Server roles)."""

    def __init__(
        self,
        *,
        local_priv: bytes,
        peer_pub: bytes,
        key_id: bytes,
        key_version: int,
        role: int,
        rand_c: bytes,
        rand_s: bytes,
        session_id: bytes,
        crypto: Any,
    ) -> None:
        self._crypto = crypto
        self.role = role
        self.key_id = key_id
        self.key_version = key_version
        self.session_id = session_id
        th, key_c2s, key_s2c = derive_ble_session_keys(
            crypto,
            local_priv=local_priv,
            peer_pub=peer_pub,
            role=role,
            key_id=key_id,
            key_version=key_version,
            rand_c=rand_c,
            rand_s=rand_s,
            session_id=session_id,
        )
        self.transcript_hash = th
        self._key_c2s = key_c2s
        self._key_s2c = key_s2c
        self._client_confirm_done = False
        self._server_confirm_done = False

    @property
    def established(self) -> bool:
        return self._client_confirm_done and self._server_confirm_done

    def _confirm_plaintext(self, msg_type: int) -> bytes:
        pt = (
            bytes([e2e.PROTO_VERSION, e2e.CIPHER_SUITE, msg_type])
            + self.key_id
            + struct.pack(">I", self.key_version)
            + self.transcript_hash
        )
        if len(pt) != e2e.CONFIRM_PLAINTEXT_LEN:
            raise BleProtocolError("internal error: unexpected confirm plaintext length")
        return pt

    def _verify_confirm_envelope(
        self,
        *,
        envelope: bytes,
        expected_hdr4: bytes,
        actual_hdr4: bytes,
        direction: int,
        key: bytes,
        expected_msg_type: int,
    ) -> None:
        if len(envelope) != e2e.CONFIRM_ENVELOPE_LEN:
            raise BleAuthError(
                f"invalid BLE confirm envelope length: {len(envelope)} "
                f"(expected {e2e.CONFIRM_ENVELOPE_LEN})"
            )
        if not hmac.compare_digest(actual_hdr4, expected_hdr4):
            raise BleAuthError(
                f"unexpected BLE confirm header {actual_hdr4.hex()} "
                f"(expected {expected_hdr4.hex()})"
            )
        env_sid = envelope[:8]
        counter_hi, counter = struct.unpack(">II", envelope[8:16])
        if not hmac.compare_digest(env_sid, self.session_id):
            raise BleAuthError("BLE confirm session_id mismatch")
        if counter_hi != 0 or counter != 0:
            raise BleAuthError(f"BLE confirm counter must be 0, got ({counter_hi}, {counter})")
        aad = build_ble_aad(
            direction=direction,
            session_id=self.session_id,
            counter=0,
            ble_hdr4=actual_hdr4,
        )
        try:
            pt = self._crypto.aes_256_gcm_decrypt(key, make_ble_nonce(0), aad, envelope[16:])
        except e2e.MdTsError as exc:
            raise BleAuthError(f"BLE confirm decryption/auth failed: {exc}") from exc
        expected_pt = self._confirm_plaintext(expected_msg_type)
        if not hmac.compare_digest(pt, expected_pt):
            raise BleAuthError("BLE confirm plaintext mismatch")

    def build_client_confirm(self) -> bytes:
        """Build 87-byte encrypted BLE ClientConfirm envelope (counter 0)."""
        if self.role != e2e.ROLE_CLIENT:
            raise BleProtocolError("build_client_confirm requires ROLE_CLIENT")
        if self._client_confirm_done:
            raise BleProtocolError("ClientConfirm already built")
        pt = self._confirm_plaintext(MSG_CLIENT_CONFIRM)
        aad = build_ble_aad(
            direction=e2e.ROLE_CLIENT,
            session_id=self.session_id,
            counter=0,
            ble_hdr4=BLE_CONFIRM_HDR_C2S,
        )
        ct = self._crypto.aes_256_gcm_encrypt(self._key_c2s, make_ble_nonce(0), aad, pt)
        env = self.session_id + struct.pack(">II", 0, 0) + ct
        if len(env) != e2e.CONFIRM_ENVELOPE_LEN:
            raise BleProtocolError("internal error: unexpected ClientConfirm envelope length")
        self._client_confirm_done = True
        return env

    def verify_client_confirm(
        self, envelope: bytes, *, ble_hdr4: bytes = BLE_CONFIRM_HDR_C2S
    ) -> None:
        if self.role != e2e.ROLE_SERVER:
            raise BleProtocolError("verify_client_confirm requires ROLE_SERVER")
        if self._client_confirm_done:
            raise BleAuthError("duplicate ClientConfirm")
        self._verify_confirm_envelope(
            envelope=envelope,
            expected_hdr4=BLE_CONFIRM_HDR_C2S,
            actual_hdr4=ble_hdr4,
            direction=e2e.ROLE_CLIENT,
            key=self._key_c2s,
            expected_msg_type=MSG_CLIENT_CONFIRM,
        )
        self._client_confirm_done = True

    def build_server_confirm(self) -> bytes:
        """Build 87-byte encrypted BLE ServerConfirm envelope (counter 0)."""
        if self.role != e2e.ROLE_SERVER:
            raise BleProtocolError("build_server_confirm requires ROLE_SERVER")
        if not self._client_confirm_done:
            raise BleProtocolError("cannot build ServerConfirm before ClientConfirm is verified")
        if self._server_confirm_done:
            raise BleProtocolError("ServerConfirm already built")
        pt = self._confirm_plaintext(MSG_SERVER_CONFIRM)
        aad = build_ble_aad(
            direction=e2e.ROLE_SERVER,
            session_id=self.session_id,
            counter=0,
            ble_hdr4=BLE_CONFIRM_HDR_S2C,
        )
        ct = self._crypto.aes_256_gcm_encrypt(self._key_s2c, make_ble_nonce(0), aad, pt)
        env = self.session_id + struct.pack(">II", 0, 0) + ct
        if len(env) != e2e.CONFIRM_ENVELOPE_LEN:
            raise BleProtocolError("internal error: unexpected ServerConfirm envelope length")
        self._server_confirm_done = True
        return env

    def verify_server_confirm(
        self, envelope: bytes, *, ble_hdr4: bytes = BLE_CONFIRM_HDR_S2C
    ) -> None:
        if self.role != e2e.ROLE_CLIENT:
            raise BleProtocolError("verify_server_confirm requires ROLE_CLIENT")
        if not self._client_confirm_done:
            raise BleProtocolError("cannot verify ServerConfirm before ClientConfirm is sent")
        if self._server_confirm_done:
            raise BleAuthError("duplicate ServerConfirm")
        self._verify_confirm_envelope(
            envelope=envelope,
            expected_hdr4=BLE_CONFIRM_HDR_S2C,
            actual_hdr4=ble_hdr4,
            direction=e2e.ROLE_SERVER,
            key=self._key_s2c,
            expected_msg_type=MSG_SERVER_CONFIRM,
        )
        self._server_confirm_done = True


# ---------------------------------------------------------------------------
# Secure 0600 Atomic Key-File Writer (no symlinks, secure parent dir, no-clobber)
# ---------------------------------------------------------------------------


def _check_parent_dir_security(parent: str, *, create_missing: bool) -> None:
    if not parent:
        raise BlePairError("invalid output path with empty parent directory")
    if os.path.lexists(parent):
        st_dir = os.lstat(parent)
        if stat.S_ISLNK(st_dir.st_mode):
            raise BlePairError(f"refusing symlink parent directory: {parent}")
        if not stat.S_ISDIR(st_dir.st_mode):
            raise BlePairError(f"parent path is not a directory: {parent}")
        if hasattr(os, "geteuid") and st_dir.st_uid != os.geteuid():
            raise BlePairError(f"refusing parent directory not owned by current user: {parent}")
        mode = stat.S_IMODE(st_dir.st_mode)
        if (mode & 0o022) != 0:
            raise BlePairError(
                f"refusing group- or world-writable parent directory {parent} (mode {oct(mode)}); "
                f"run `chmod go-w {parent}`"
            )
        return

    # Parent does not exist yet: walk up to deepest existing ancestor to refuse
    # symlinks along the path or group/world-writable/untrusted ancestors.
    cur = parent
    missing_parts: list[str] = []
    while cur and not os.path.lexists(cur):
        head, tail = os.path.split(cur)
        if head == cur:
            break
        missing_parts.append(tail)
        cur = head
    if not cur or not os.path.lexists(cur):
        raise BlePairError(f"cannot resolve parent directory ancestor for {parent}")
    st_anc = os.lstat(cur)
    if stat.S_ISLNK(st_anc.st_mode) or not stat.S_ISDIR(st_anc.st_mode):
        raise BlePairError(f"refusing non-directory or symlink ancestor: {cur}")
    anc_mode = stat.S_IMODE(st_anc.st_mode)
    if (anc_mode & 0o022) != 0:
        raise BlePairError(
            f"refusing group- or world-writable ancestor directory {cur} (mode {oct(anc_mode)})"
        )
    if hasattr(os, "geteuid") and st_anc.st_uid != os.geteuid():
        raise BlePairError(
            f"refusing to create secret directory under ancestor not owned by current user: {cur}"
        )

    if create_missing:
        build = cur
        for part in reversed(missing_parts):
            build = os.path.join(build, part)
            os.mkdir(build, 0o700)
            os.chmod(build, 0o700)


def validate_output_path(path: str, *, force: bool = False) -> str:
    """Validate secret key output path before BLE work or writing."""
    if not path or path.endswith(os.sep):
        raise BlePairError(f"invalid output file path: {path!r}")
    expanded = os.path.expanduser(path)
    abs_path = os.path.abspath(expanded)

    # Check the target path itself (before resolving symlinks via realpath).
    if os.path.lexists(abs_path):
        st = os.lstat(abs_path)
        if stat.S_ISLNK(st.st_mode):
            raise BlePairError(f"refusing to write through symlink: {abs_path}")
        if not stat.S_ISREG(st.st_mode):
            raise BlePairError(f"refusing non-regular output path: {abs_path}")
        if not force:
            raise BlePairError(
                f"output file already exists: {abs_path} (pass --force to overwrite)"
            )

    parent = os.path.dirname(abs_path)
    _check_parent_dir_security(parent, create_missing=False)
    return abs_path


def write_secret_json_0600(path: str, obj: dict[str, Any], *, force: bool = False) -> str:
    """Atomically write a secret JSON file with 0600 permissions.

    Refuses symlinks, non-regular targets, insecure parent directories, and
    overwriting existing files unless `force=True`.
    """
    abs_path = validate_output_path(path, force=force)
    parent = os.path.dirname(abs_path)
    _check_parent_dir_security(parent, create_missing=True)

    # Re-verify parent after potential creation.
    _check_parent_dir_security(parent, create_missing=False)

    base = os.path.basename(abs_path)
    tmp_path = os.path.join(parent, f".{base}.tmp.{os.getpid()}.{secrets.token_hex(8)}")
    open_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(tmp_path, open_flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            json.dump(obj, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())

        if not force:
            # Atomic no-clobber link on POSIX; fails with FileExistsError if target
            # raced into existence (including as a symlink).
            try:
                os.link(tmp_path, abs_path)
            except FileExistsError as exc:
                raise BlePairError(
                    f"output file already exists: {abs_path} (pass --force to overwrite)"
                ) from exc
            os.unlink(tmp_path)
        else:
            if os.path.lexists(abs_path):
                st = os.lstat(abs_path)
                if stat.S_ISLNK(st.st_mode):
                    raise BlePairError(f"refusing to overwrite symlink: {abs_path}")
                if not stat.S_ISREG(st.st_mode):
                    raise BlePairError(f"refusing to overwrite non-regular file: {abs_path}")
            os.replace(tmp_path, abs_path)

        # fsync parent directory for durability
        try:
            dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if fd >= 0:
            os.close(fd)
        if os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return abs_path


# ---------------------------------------------------------------------------
# Async BLE GATT Transport Abstraction (Bleak & In-Process Mock Server)
# ---------------------------------------------------------------------------


class BleFrameTransport(Protocol):
    @property
    def mtu_size(self) -> int: ...

    @property
    def is_connected(self) -> bool: ...

    async def send_frame(self, frame: bytes) -> None: ...

    async def recv_frame(self, timeout: float) -> BleFrame: ...


def _import_bleak() -> tuple[Any, Any, type[Exception]]:
    try:
        from bleak import BleakClient, BleakScanner
        from bleak.exc import BleakError
    except ImportError as exc:
        raise BlePairError(
            "`bleak` is not installed in this Python interpreter; "
            "run with /home/saphid/.cache/beni-lab/tools-venv/bin/python3 "
            "or install bleak"
        ) from exc
    return BleakClient, BleakScanner, BleakError


class BleakFrameTransport:
    """Bleak-backed GATT transport for Beni service fff0 (write fff1, notify fff3)."""

    def __init__(self, client: Any, *, use_write_response: bool) -> None:
        self._client = client
        self._use_write_response = use_write_response
        self._parser = BleFrameParser()
        self._queue: asyncio.Queue[BleFrame] = asyncio.Queue()

    @property
    def mtu_size(self) -> int:
        mtu = getattr(self._client, "mtu_size", None)
        return int(mtu) if mtu else 23

    @property
    def is_connected(self) -> bool:
        return bool(getattr(self._client, "is_connected", False))

    def on_notify(self, _sender: object, data: bytearray) -> None:
        for frame in self._parser.feed(data):
            self._queue.put_nowait(frame)

    async def send_frame(self, frame: bytes) -> None:
        for chunk in chunk_ble_frame(frame, self.mtu_size):
            await self._client.write_gatt_char(
                UUID_WRITE, chunk, response=self._use_write_response
            )

    async def recv_frame(self, timeout: float) -> BleFrame:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise BleTimeoutError(f"timed out after {timeout:.1f}s waiting for BLE frame") from exc


# ---------------------------------------------------------------------------
# Protocol Coroutines (shared by live BLE and offline selftest/tests)
# ---------------------------------------------------------------------------


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


async def run_ble_pairing(
    transport: BleFrameTransport,
    *,
    crypto: Any,
    client_priv: bytes,
    client_pub: bytes,
    key_id: bytes,
    key_version: int = 1,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    refresh_interval: float = PAIR_REFRESH_INTERVAL_S,
    quiet: bool = False,
) -> PairAckMsg:
    """Send PAIR_REQ and wait for PAIR_ACK, refreshing every 30.5 s on PAIR_PENDING."""
    pair_req_frame = encode_ble_frame(
        build_pair_req(key_id, key_version, client_pub),
        cmd_type=BLE_CMD_C2S,
        flags=BLE_FLAGS_CLEARTEXT,
    )
    deadline = time.monotonic() + wait_seconds
    attempt = 0
    prompted_button = False

    while True:
        now = time.monotonic()
        if now >= deadline:
            raise BleTimeoutError(
                f"timed out after {wait_seconds:.1f}s waiting for PAIR_ACK "
                "(physical button confirmation on Beni)"
            )
        if not transport.is_connected:
            raise BlePairError("BLE disconnected while waiting for PAIR_ACK")

        attempt += 1
        if not quiet:
            _log(
                f"[*] Sending PAIR_REQ #{attempt} (60 B, mtu={transport.mtu_size}, "
                f"key_id={key_id.hex()}, key_ver={key_version})..."
            )
        await transport.send_frame(pair_req_frame)
        next_refresh = min(time.monotonic() + refresh_interval, deadline)

        while True:
            remaining = next_refresh - time.monotonic()
            if remaining <= 0:
                if not quiet and time.monotonic() < deadline:
                    _log(
                        f"[*] 30s PAIR_PENDING window elapsed; refreshing PAIR_REQ "
                        f"(attempt {attempt + 1})..."
                    )
                break
            try:
                frame = await transport.recv_frame(remaining)
            except BleTimeoutError:
                if not transport.is_connected:
                    raise BlePairError("BLE disconnected while waiting for PAIR_ACK") from None
                if not quiet and time.monotonic() < deadline:
                    _log(
                        f"[*] 30s PAIR_PENDING window elapsed; refreshing PAIR_REQ "
                        f"(attempt {attempt + 1})..."
                    )
                break

            if frame.flags != BLE_FLAGS_CLEARTEXT or frame.cmd_type != BLE_CMD_S2C:
                continue
            if len(frame.payload) < PAIR_HEADER_LEN or frame.payload[:2] != b"\x01\x01":
                continue
            if frame.payload[2] not in (MSG_PAIR_ACK, MSG_PAIR_PENDING, MSG_PAIR_ERR):
                continue

            try:
                msg = parse_pairing_message(frame.payload)
            except BleProtocolError:
                continue
            if not hmac.compare_digest(msg.key_id, key_id) or msg.key_version != key_version:
                continue

            if isinstance(msg, PairPendingMsg):
                if not quiet and not prompted_button:
                    _log(
                        f"[PENDING] PAIR_PENDING status=0x{msg.status:02x} — "
                        "hold Beni's physical button for ~2 seconds to approve pairing!"
                    )
                    prompted_button = True
                elif not quiet:
                    _log(
                        f"[PENDING] PAIR_PENDING status=0x{msg.status:02x} "
                        "(window active; hold Beni's physical button for ~2s)"
                    )
                continue

            if isinstance(msg, PairErrMsg):
                raise BleProtocolError(f"PAIR_ERR 0x{msg.err_code:04x}")

            if isinstance(msg, PairAckMsg):
                # Validate peer public key via X25519 exchange (rejects low-order points).
                try:
                    crypto.x25519_exchange(client_priv, msg.device_pub)
                except e2e.MdTsError as exc:
                    raise BleAuthError(f"invalid device_pub in PAIR_ACK: {exc}") from exc
                if not quiet:
                    _log(
                        f"[ACK] PAIR_ACK received! device_pub={msg.device_pub.hex()[:16]}..."
                    )
                return msg


async def run_ble_mdts_handshake(
    transport: BleFrameTransport,
    *,
    km: Any,
    crypto: Any,
    timeout: float = DEFAULT_HANDSHAKE_TIMEOUT_S,
    quiet: bool = False,
) -> BleMdTsSession:
    """Complete BLE MD-TS handshake (0x04 -> 0x05 -> 0x06 -> 0x07) to promote key to state=2."""
    rand_c = os.urandom(32)
    ch_payload = e2e.build_client_hello(km.key_id, km.key_version, rand_c)
    ch_frame = encode_ble_frame(ch_payload, cmd_type=BLE_CMD_C2S, flags=BLE_FLAGS_CLEARTEXT)
    if not quiet:
        _log("[*] Sending BLE ClientHello (0x04)...")
    await transport.send_frame(ch_frame)

    # Wait for ServerHello (0x05)
    deadline = time.monotonic() + timeout
    sh_rand_s: bytes | None = None
    sh_session_id: bytes | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BleTimeoutError("timed out waiting for BLE ServerHello (0x05)")
        frame = await transport.recv_frame(remaining)
        if frame.flags != BLE_FLAGS_CLEARTEXT or frame.cmd_type != BLE_CMD_S2C:
            continue
        if len(frame.payload) == PAIR_ERR_LEN and frame.payload[:3] == bytes(
            [PAIR_PROTO_VER, PAIR_SUB_VER, MSG_PAIR_ERR]
        ):
            err = parse_pair_err(frame.payload)
            raise BleProtocolError(f"PAIR_ERR 0x{err.err_code:04x} during BLE handshake")
        if len(frame.payload) == e2e.SERVER_HELLO_LEN and frame.payload[:3] == bytes(
            [e2e.PROTO_VERSION, e2e.CIPHER_SUITE, MSG_SERVER_HELLO]
        ):
            try:
                sh_kid, sh_kver, rand_s, session_id = e2e.parse_server_hello(frame.payload)
            except e2e.MdTsError as exc:
                raise BleProtocolError(f"malformed BLE ServerHello: {exc}") from exc
            if not hmac.compare_digest(sh_kid, km.key_id) or sh_kver != km.key_version:
                continue
            sh_rand_s = rand_s
            sh_session_id = session_id
            break

    if sh_rand_s is None or sh_session_id is None:
        raise BleProtocolError("missing BLE ServerHello")
    if not quiet:
        _log(f"[*] Received BLE ServerHello (0x05) session_id={sh_session_id.hex()}")

    session = BleMdTsSession(
        local_priv=km.private_key,
        peer_pub=km.device_public_key,
        key_id=km.key_id,
        key_version=km.key_version,
        role=e2e.ROLE_CLIENT,
        rand_c=rand_c,
        rand_s=sh_rand_s,
        session_id=sh_session_id,
        crypto=crypto,
    )
    cc_env = session.build_client_confirm()
    cc_frame = encode_ble_frame(cc_env, cmd_type=BLE_CMD_C2S, flags=BLE_FLAGS_ENCRYPTED)
    if not quiet:
        _log("[*] Sending BLE ClientConfirm (0x06, 87 B, flags=0x04)...")
    await transport.send_frame(cc_frame)

    # Wait for ServerConfirm (0x07)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BleTimeoutError("timed out waiting for BLE ServerConfirm (0x07)")
        frame = await transport.recv_frame(remaining)
        if frame.flags == BLE_FLAGS_CLEARTEXT and frame.cmd_type == BLE_CMD_S2C:
            if len(frame.payload) == PAIR_ERR_LEN and frame.payload[:3] == bytes(
                [PAIR_PROTO_VER, PAIR_SUB_VER, MSG_PAIR_ERR]
            ):
                err = parse_pair_err(frame.payload)
                raise BleProtocolError(f"PAIR_ERR 0x{err.err_code:04x} after ClientConfirm")
            continue
        if frame.flags == BLE_FLAGS_ENCRYPTED and frame.cmd_type == BLE_CMD_S2C:
            session.verify_server_confirm(frame.payload, ble_hdr4=frame.raw_header)
            if not quiet:
                _log("[OK] BLE ServerConfirm verified — key promoted to state=2 (ACTIVE for Zenoh)")
            return session


async def run_ble_activate_on_transport(
    transport: BleFrameTransport,
    *,
    km: Any,
    crypto: Any,
    timeout: float = DEFAULT_HANDSHAKE_TIMEOUT_S,
    quiet: bool = False,
) -> BleMdTsSession:
    """Run PAIR_REQ (expecting immediate PAIR_ACK) + BLE MD-TS handshake to promote state=1 -> 2."""
    pair_req_frame = encode_ble_frame(
        build_pair_req(km.key_id, km.key_version, km.public_key),
        cmd_type=BLE_CMD_C2S,
        flags=BLE_FLAGS_CLEARTEXT,
    )
    if not quiet:
        _log(
            f"[*] Sending PAIR_REQ for existing key_id={km.key_id.hex()} "
            f"key_ver={km.key_version}..."
        )
    await transport.send_frame(pair_req_frame)

    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BleTimeoutError("timed out waiting for immediate PAIR_ACK during activate")
        frame = await transport.recv_frame(remaining)
        if frame.flags != BLE_FLAGS_CLEARTEXT or frame.cmd_type != BLE_CMD_S2C:
            continue
        if len(frame.payload) < PAIR_HEADER_LEN or frame.payload[:2] != b"\x01\x01":
            continue
        if frame.payload[2] not in (MSG_PAIR_ACK, MSG_PAIR_PENDING, MSG_PAIR_ERR):
            continue
        try:
            msg = parse_pairing_message(frame.payload)
        except BleProtocolError:
            continue
        if not hmac.compare_digest(msg.key_id, km.key_id) or msg.key_version != km.key_version:
            continue
        if isinstance(msg, PairPendingMsg):
            raise BleProtocolError(
                "robot returned PAIR_PENDING instead of PAIR_ACK; this key is not yet "
                "authorized on Beni (run `pair` first)"
            )
        if isinstance(msg, PairErrMsg):
            raise BleProtocolError(f"PAIR_ERR 0x{msg.err_code:04x} during activate")
        if isinstance(msg, PairAckMsg):
            if not hmac.compare_digest(msg.device_pub, km.device_public_key):
                raise BleAuthError(
                    "PAIR_ACK device_pub does not match devicePublicKey in key file"
                )
            if not quiet:
                _log("[*] Immediate PAIR_ACK matched key file; starting BLE MD-TS handshake...")
            break

    return await run_ble_mdts_handshake(
        transport, km=km, crypto=crypto, timeout=timeout, quiet=quiet
    )


# ---------------------------------------------------------------------------
# Live BLE Subcommand Handlers (lazy bleak import)
# ---------------------------------------------------------------------------


def _is_beni_ble_device(name: str | None, service_uuids: list[str] | tuple[str, ...]) -> bool:
    if name and name.lower().startswith("beni-"):
        return True
    for uuid in service_uuids:
        u = uuid.lower()
        if u == UUID_SVC or u == "fff0" or u.startswith("0000fff0-"):
            return True
    return False


async def cmd_scan(timeout: float) -> list[dict[str, Any]]:
    _, BleakScanner, BleakError = _import_bleak()
    try:
        discovered = await BleakScanner.discover(timeout=timeout, return_adv=True)
    except (BleakError, asyncio.TimeoutError) as exc:
        raise BlePairError(f"BLE scan failed: {exc}") from exc
    matches: list[dict[str, Any]] = []
    for _addr, (device, adv) in discovered.items():
        name = getattr(device, "name", None) or getattr(adv, "local_name", None) or ""
        uuids = list(getattr(adv, "service_uuids", None) or [])
        if _is_beni_ble_device(name, uuids):
            matches.append(
                {
                    "address": device.address,
                    "name": name,
                    "rssi": getattr(adv, "rssi", None),
                    "service_uuids": uuids,
                }
            )
    matches.sort(key=lambda d: (-(d["rssi"] if d["rssi"] is not None else -999), d["address"]))
    return matches


async def _open_bleak_transport(
    client: Any,
) -> BleakFrameTransport:
    svc = client.services.get_service(UUID_SVC)
    if svc is None:
        avail = [s.uuid for s in client.services]
        raise BleProtocolError(f"GATT service {UUID_SVC} not found (available: {avail})")
    w_char = svc.get_characteristic(UUID_WRITE)
    n_char = svc.get_characteristic(UUID_NOTIFY)
    if w_char is None or n_char is None:
        raise BleProtocolError(
            f"missing required GATT characteristics under {UUID_SVC} "
            f"(write={w_char is not None}, notify={n_char is not None})"
        )
    use_resp = "write" in (w_char.properties or [])
    transport = BleakFrameTransport(client, use_write_response=use_resp)
    await client.start_notify(UUID_NOTIFY, transport.on_notify)
    return transport


async def cmd_pair(
    *,
    address: str,
    out_path: str,
    device_sn: str,
    wait_seconds: float,
    refresh_interval: float,
    skip_activate: bool,
    force: bool,
    connect_timeout: float,
    handshake_timeout: float,
    crypto_backend: str,
) -> dict[str, Any]:
    # Validate output path security BEFORE connecting to BLE or asking user to press button.
    validated_out = validate_output_path(out_path, force=force)
    crypto = e2e.get_crypto_backend(crypto_backend)
    BleakClient, _, BleakError = _import_bleak()

    client_priv = os.urandom(32)
    client_pub = crypto.x25519_public_from_private(client_priv)
    key_id = os.urandom(16)
    while key_id == b"\x00" * 16:
        key_id = os.urandom(16)
    key_ver = 1

    _log(
        f"[*] Crypto backend: {crypto.name}; fresh key_id={key_id.hex()} "
        f"key_ver={key_ver} client_pub={client_pub.hex()[:16]}..."
    )
    _log(f"[*] Connecting to {address}...")

    activated = False
    session_id_hex: str | None = None
    saved_path: str

    try:
        async with BleakClient(address, timeout=connect_timeout) as client:
            transport = await _open_bleak_transport(client)
            try:
                ack = await run_ble_pairing(
                    transport,
                    crypto=crypto,
                    client_priv=client_priv,
                    client_pub=client_pub,
                    key_id=key_id,
                    key_version=key_ver,
                    wait_seconds=wait_seconds,
                    refresh_interval=refresh_interval,
                )

                key_doc = {
                    "deviceSn": device_sn,
                    "bleAddress": address,
                    "provisionedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "keyId": key_id.hex(),
                    "keyVersion": key_ver,
                    "privateKey": client_priv.hex(),
                    "publicKey": client_pub.hex(),
                    "devicePublicKey": ack.device_pub.hex(),
                }
                saved_path = write_secret_json_0600(validated_out, key_doc, force=force)
                km = e2e.E2eKeyMaterial.from_json_file(saved_path, crypto)
                _log(
                    f"[OK] Saved 0600 key bundle to {saved_path} and validated with "
                    f"beni_e2e_client (key_id={km.key_id.hex()})"
                )

                if not skip_activate:
                    sess = await run_ble_mdts_handshake(
                        transport, km=km, crypto=crypto, timeout=handshake_timeout
                    )
                    activated = sess.established
                    session_id_hex = sess.session_id.hex()
            finally:
                try:
                    await client.stop_notify(UUID_NOTIFY)
                except Exception:
                    pass
    except (BleakError, asyncio.TimeoutError) as exc:
        raise BlePairError(f"BLE pairing connection error: {exc}") from exc

    return {
        "status": "ok",
        "address": address,
        "out": saved_path,
        "device_sn": device_sn,
        "key_id": key_id.hex(),
        "key_version": key_ver,
        "public_key": client_pub.hex(),
        "device_public_key": ack.device_pub.hex(),
        "activated": activated,
        "session_id": session_id_hex,
        "crypto_backend": crypto.name,
    }


async def cmd_activate(
    *,
    address: str,
    key_file: str,
    connect_timeout: float,
    handshake_timeout: float,
    crypto_backend: str,
) -> dict[str, Any]:
    crypto = e2e.get_crypto_backend(crypto_backend)
    km = e2e.E2eKeyMaterial.from_json_file(key_file, crypto)
    BleakClient, _, BleakError = _import_bleak()

    _log(
        f"[*] Loaded key_id={km.key_id.hex()} key_ver={km.key_version} "
        f"(backend={crypto.name}); connecting to {address}..."
    )
    try:
        async with BleakClient(address, timeout=connect_timeout) as client:
            transport = await _open_bleak_transport(client)
            try:
                sess = await run_ble_activate_on_transport(
                    transport, km=km, crypto=crypto, timeout=handshake_timeout
                )
            finally:
                try:
                    await client.stop_notify(UUID_NOTIFY)
                except Exception:
                    pass
    except (BleakError, asyncio.TimeoutError) as exc:
        raise BlePairError(f"BLE activation connection error: {exc}") from exc

    return {
        "status": "ok",
        "address": address,
        "key_file": os.path.abspath(os.path.expanduser(key_file)),
        "key_id": km.key_id.hex(),
        "key_version": km.key_version,
        "activated": sess.established,
        "session_id": sess.session_id.hex(),
        "crypto_backend": crypto.name,
    }


# ---------------------------------------------------------------------------
# In-Process Mock Beni BLE Server (for offline selftest & unit tests)
# ---------------------------------------------------------------------------


class MockBeniBleServer:
    """In-process simulator of md_netmanager BLE pairing + BLE MD-TS activation.

    Models:
      - Streaming BLE frame reassembly (chunks from client -> server)
      - Chunked notifications (server -> client, configurable MTU)
      - Pairing state machine:
          * state=0 (unpaired): responds PAIR_PENDING until `approve_after_reqs`
            PAIR_REQ frames have arrived (simulating 30s expiry + refresh + 2s button press),
            then promotes key to state=1 and replies PAIR_ACK.
          * state>=1 (already authorized with matching client_pub): immediate PAIR_ACK.
      - BLE MD-TS handshake (0x04 -> 0x05 -> 0x06 -> 0x07): verifies ClientConfirm
        and promotes key state from 1 -> 2 (ACTIVE for Zenoh).
    """

    def __init__(
        self,
        *,
        crypto: Any,
        device_priv: bytes | None = None,
        mtu: int = 23,
        approve_after_reqs: int = 1,
        tamper_server_confirm: bool = False,
        inject_notify_junk: bool = False,
    ) -> None:
        self.crypto = crypto
        self.device_priv = device_priv or hashlib.sha256(b"mock-beni-ble-device").digest()
        self.device_pub = crypto.x25519_public_from_private(self.device_priv)
        self.mtu = mtu
        self.approve_after_reqs = approve_after_reqs
        self.tamper_server_confirm = tamper_server_confirm
        self.inject_notify_junk = inject_notify_junk

        self.pair_req_count = 0
        self.authorized: dict[tuple[bytes, int], dict[str, Any]] = {}
        self._active_key: tuple[bytes, int] | None = None
        self._rx_parser = BleFrameParser()
        self._tx_parser = BleFrameParser()
        self._client_q: asyncio.Queue[BleFrame] = asyncio.Queue()
        self._connected = True
        self._hs_session: BleMdTsSession | None = None

    @property
    def mtu_size(self) -> int:
        return self.mtu

    @property
    def is_connected(self) -> bool:
        return self._connected

    def key_state(self, key_id: bytes, key_version: int) -> int:
        rec = self.authorized.get((key_id, key_version))
        return int(rec["state"]) if rec is not None else 0

    def _emit_to_client(self, frame_bytes: bytes) -> None:
        raw = frame_bytes
        if self.inject_notify_junk:
            # Prefix with non-0x55 garbage + fake 0x55 frame with bad CRC to test resync
            bad_frame = bytes([0x55, 0x06, 0x00, 0x56, 0xAA, 0x00])
            raw = b"\x00\xde\xad" + bad_frame + frame_bytes
        for chunk in chunk_ble_frame(raw, self.mtu):
            for parsed in self._tx_parser.feed(chunk):
                self._client_q.put_nowait(parsed)

    async def send_frame(self, frame: bytes) -> None:
        for chunk in chunk_ble_frame(frame, self.mtu):
            for parsed in self._rx_parser.feed(chunk):
                self._handle_client_frame(parsed)

    async def recv_frame(self, timeout: float) -> BleFrame:
        try:
            return await asyncio.wait_for(self._client_q.get(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise BleTimeoutError("mock server recv timed out") from exc

    def _handle_client_frame(self, frame: BleFrame) -> None:
        if frame.cmd_type != BLE_CMD_C2S:
            return
        if frame.flags == BLE_FLAGS_CLEARTEXT:
            if len(frame.payload) < 3 or frame.payload[:2] != b"\x01\x01":
                return
            mtype = frame.payload[2]
            if mtype == MSG_PAIR_REQ:
                req = parse_pair_req(frame.payload)
                self.pair_req_count += 1
                k = (req.key_id, req.key_version)
                existing = self.authorized.get(k)
                if existing is not None:
                    if not hmac.compare_digest(existing["client_pub"], req.client_pub):
                        err = build_pair_err(req.key_id, req.key_version, 0x0700)
                        self._emit_to_client(
                            encode_ble_frame(err, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                        )
                        return
                    self._active_key = k
                    ack = build_pair_ack(req.key_id, req.key_version, self.device_pub)
                    self._emit_to_client(
                        encode_ble_frame(ack, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                    )
                    return

                if self.pair_req_count < self.approve_after_reqs:
                    pend = build_pair_pending(req.key_id, req.key_version, status=0x00)
                    self._emit_to_client(
                        encode_ble_frame(pend, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                    )
                    return

                # Simulate button approval: first send PAIR_PENDING then PAIR_ACK
                pend = build_pair_pending(req.key_id, req.key_version, status=0x00)
                self._emit_to_client(
                    encode_ble_frame(pend, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                )
                self.authorized[k] = {"client_pub": req.client_pub, "state": 1}
                self._active_key = k
                ack = build_pair_ack(req.key_id, req.key_version, self.device_pub)
                self._emit_to_client(
                    encode_ble_frame(ack, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                )
            elif mtype == MSG_CLIENT_HELLO:
                kid, kver, rand_c = e2e.parse_client_hello(frame.payload)
                k = (kid, kver)
                rec = self.authorized.get(k)
                if rec is None:
                    err = build_pair_err(kid, kver, 0x0401)
                    self._emit_to_client(
                        encode_ble_frame(err, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                    )
                    return
                rand_s = os.urandom(32)
                session_id = os.urandom(8)
                while session_id == b"\x00" * 8:
                    session_id = os.urandom(8)
                self._hs_session = BleMdTsSession(
                    local_priv=self.device_priv,
                    peer_pub=rec["client_pub"],
                    key_id=kid,
                    key_version=kver,
                    role=e2e.ROLE_SERVER,
                    rand_c=rand_c,
                    rand_s=rand_s,
                    session_id=session_id,
                    crypto=self.crypto,
                )
                self._active_key = k
                sh = e2e.build_server_hello(kid, kver, rand_s, session_id)
                self._emit_to_client(
                    encode_ble_frame(sh, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
                )
        elif frame.flags == BLE_FLAGS_ENCRYPTED:
            if self._hs_session is None or self._active_key is None:
                return
            self._hs_session.verify_client_confirm(frame.payload, ble_hdr4=frame.raw_header)
            sc_env = self._hs_session.build_server_confirm()
            if self.tamper_server_confirm:
                sc_env = sc_env[:-1] + bytes([sc_env[-1] ^ 0x01])
            self.authorized[self._active_key]["state"] = 2
            self._emit_to_client(
                encode_ble_frame(sc_env, cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_ENCRYPTED)
            )


# ---------------------------------------------------------------------------
# Offline Self-Test (no BLE hardware, no bleak required)
# ---------------------------------------------------------------------------


def _ref_crc8_bit_by_bit(data: bytes) -> int:
    crc = BLE_CRC8_INIT
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ BLE_CRC8_POLY) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


async def _run_selftest_async(crypto_backend: str) -> dict[str, Any]:
    crypto = e2e.get_crypto_backend(crypto_backend)

    # 1. Verify CRC-8 table & vectors against bit-by-bit reference
    if ble_crc8(b"") != BLE_CRC8_INIT:
        raise BlePairError("CRC-8 empty-buffer vector failed")
    expected_prefix = (
        0x00, 0x2F, 0x5E, 0x71, 0xBC, 0x93, 0xE2, 0xCD,
        0x57, 0x78, 0x09, 0x26, 0xEB, 0xC4, 0xB5, 0x9A,
    )
    if BLE_CRC8_TABLE[:16] != expected_prefix:
        raise BlePairError("CRC-8 table prefix mismatch")
    for sample in (b"\x55\x05\x00\x55", b"MD-TS-BLE", bytes(range(64))):
        if ble_crc8(sample) != _ref_crc8_bit_by_bit(sample):
            raise BlePairError("CRC-8 table mismatch vs bit-by-bit reference")

    # 2. Frame encode/decode, 1-byte reassembly, and CRC-error resync
    good_f1 = encode_ble_frame(b"\x01\x02\x03\x04", cmd_type=BLE_CMD_S2C, flags=BLE_FLAGS_CLEARTEXT)
    good_f2 = encode_ble_frame(b"beni-ble", cmd_type=BLE_CMD_C2S, flags=BLE_FLAGS_ENCRYPTED)
    if decode_ble_frame(good_f1).payload != b"\x01\x02\x03\x04":
        raise BlePairError("decode_ble_frame failed")
    # Build corrupted 0x55 frame whose payload contains good_f1 to prove 1-byte resync!
    fake_corrupt = bytes([0x55, len(good_f1) + 5, 0x00, 0x56]) + good_f1
    fake_corrupt += bytes([ble_crc8(fake_corrupt) ^ 0xFF])
    stream = b"\x00\xfe\xed" + fake_corrupt + b"\x55\x02" + good_f2
    parser = BleFrameParser()
    out_frames: list[BleFrame] = []
    for i in range(len(stream)):
        out_frames.extend(parser.feed(stream[i : i + 1]))
    if len(out_frames) != 2 or out_frames[0].payload != b"\x01\x02\x03\x04" or out_frames[1].payload != b"beni-ble":
        raise BlePairError("streaming BLE frame reassembly/resync failed")
    if parser.crc_errors < 1:
        raise BlePairError("expected CRC error counter >= 1 during resync test")

    # 3. Pairing codecs round-trip
    kid = hashlib.sha256(b"selftest-kid").digest()[:16]
    c_priv = hashlib.sha256(b"selftest-cpriv").digest()
    c_pub = crypto.x25519_public_from_private(c_priv)
    d_priv = hashlib.sha256(b"selftest-dpriv").digest()
    d_pub = crypto.x25519_public_from_private(d_priv)

    if parse_pairing_message(build_pair_req(kid, 1, c_pub)) != PairReqMsg(kid, 1, c_pub):
        raise BlePairError("PAIR_REQ codec mismatch")
    if parse_pairing_message(build_pair_ack(kid, 1, d_pub)) != PairAckMsg(kid, 1, d_pub):
        raise BlePairError("PAIR_ACK codec mismatch")
    if parse_pairing_message(build_pair_pending(kid, 1, 0)) != PairPendingMsg(kid, 1, 0):
        raise BlePairError("PAIR_PENDING codec mismatch")
    if parse_pairing_message(build_pair_err(kid, 1, 0x0700)) != PairErrMsg(kid, 1, 0x0700):
        raise BlePairError("PAIR_ERR codec mismatch")

    # 4. Full simulated pair (with refresh after PAIR_PENDING) + 0600 file + BLE MD-TS activation
    server = MockBeniBleServer(
        crypto=crypto,
        device_priv=d_priv,
        mtu=23,
        approve_after_reqs=2,
        inject_notify_junk=True,
    )
    ack = await run_ble_pairing(
        server,
        crypto=crypto,
        client_priv=c_priv,
        client_pub=c_pub,
        key_id=kid,
        key_version=1,
        wait_seconds=2.0,
        refresh_interval=0.05,
        quiet=True,
    )
    if not hmac.compare_digest(ack.device_pub, d_pub):
        raise BlePairError("simulated PAIR_ACK device_pub mismatch")
    if server.pair_req_count != 2 or server.key_state(kid, 1) != 1:
        raise BlePairError("expected 2 PAIR_REQ attempts and key state=1 before handshake")

    with tempfile.TemporaryDirectory() as td:
        key_path = os.path.join(td, "selftest-key.json")
        key_doc = {
            "deviceSn": "SELFTEST0001",
            "bleAddress": "38:B1:4E:20:04:FD",
            "provisionedAt": "2026-12-06T00:00:00Z",
            "keyId": kid.hex(),
            "keyVersion": 1,
            "privateKey": c_priv.hex(),
            "publicKey": c_pub.hex(),
            "devicePublicKey": ack.device_pub.hex(),
        }
        write_secret_json_0600(key_path, key_doc)
        km = e2e.E2eKeyMaterial.from_json_file(key_path, crypto)

        # Promote state=1 -> state=2 via BLE MD-TS handshake on same connection
        sess = await run_ble_mdts_handshake(server, km=km, crypto=crypto, timeout=2.0, quiet=True)
        if not sess.established or server.key_state(kid, 1) != 2:
            raise BlePairError("BLE MD-TS handshake did not promote key to state=2")

        # 5. Simulate `activate` subcommand flow (PAIR_REQ -> immediate PAIR_ACK -> MD-TS handshake)
        sess2 = await run_ble_activate_on_transport(
            server, km=km, crypto=crypto, timeout=2.0, quiet=True
        )
        if not sess2.established:
            raise BlePairError("BLE activate flow failed")

    # 6. Verify tampered ServerConfirm is rejected
    bad_server = MockBeniBleServer(
        crypto=crypto,
        device_priv=d_priv,
        mtu=23,
        approve_after_reqs=1,
        tamper_server_confirm=True,
    )
    await run_ble_pairing(
        bad_server,
        crypto=crypto,
        client_priv=c_priv,
        client_pub=c_pub,
        key_id=kid,
        key_version=1,
        wait_seconds=2.0,
        refresh_interval=0.1,
        quiet=True,
    )
    bad_km = e2e.E2eKeyMaterial(
        key_id=kid, key_version=1, private_key=c_priv, device_public_key=d_pub
    ).validated(crypto)
    tamper_rejected = False
    try:
        await run_ble_mdts_handshake(bad_server, km=bad_km, crypto=crypto, timeout=2.0, quiet=True)
    except BleAuthError:
        tamper_rejected = True
    if not tamper_rejected:
        raise BlePairError("tampered ServerConfirm was not rejected")

    return {
        "status": "ok",
        "crypto_backend": crypto.name,
        "crc8_table_verified": True,
        "frame_resync_crc_errors": parser.crc_errors,
        "pair_refresh_attempts": server.pair_req_count,
        "promoted_key_state": server.key_state(kid, 1),
        "session_id": sess.session_id.hex(),
        "activate_session_id": sess2.session_id.hex(),
        "tamper_rejected": tamper_rejected,
    }


def _run_selftest(crypto_backend: str = "auto") -> dict[str, Any]:
    return asyncio.run(_run_selftest_async(crypto_backend))


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Entrypoint
# ---------------------------------------------------------------------------


def _finite_positive_float(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(v) or v <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return v


def _ble_address_arg(raw: str) -> str:
    s = raw.strip()
    if not _BLE_ADDR_RE.match(s):
        raise argparse.ArgumentTypeError(
            f"invalid BLE address {raw!r} (expected XX:XX:XX:XX:XX:XX or UUID)"
        )
    return s.upper()


def _device_sn_arg(raw: str) -> str:
    if raw == "":
        return ""
    if not _PRINTABLE_ASCII_RE.match(raw):
        raise argparse.ArgumentTypeError("device-sn must be 1..64 printable ASCII characters")
    return raw


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Mondo Beni BLE MD-TS key-provisioning and activation CLI (V26.10.28.04)"
    )
    ap.add_argument(
        "--crypto-backend",
        choices=("auto", "cryptography", "openssl"),
        default="auto",
        help="Crypto backend selection (default: auto)",
    )
    ap.add_argument(
        "--connect-timeout",
        type=_finite_positive_float,
        default=DEFAULT_CONNECT_TIMEOUT_S,
        help=f"BLE GATT connection timeout in seconds (default: {DEFAULT_CONNECT_TIMEOUT_S})",
    )
    ap.add_argument(
        "--handshake-timeout",
        type=_finite_positive_float,
        default=DEFAULT_HANDSHAKE_TIMEOUT_S,
        help=f"BLE MD-TS handshake step timeout in seconds (default: {DEFAULT_HANDSHAKE_TIMEOUT_S})",
    )

    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser(
        "scan", help="Passive BLE scan filtering for service fff0 or Beni-* devices"
    )
    p_scan.add_argument(
        "--timeout",
        type=_finite_positive_float,
        default=5.0,
        help="Scan duration in seconds (default: 5.0)",
    )

    p_pair = sub.add_parser(
        "pair",
        help="Provision a fresh X25519 keypair over BLE, save 0600 JSON, and activate (state=2)",
    )
    p_pair.add_argument("--address", required=True, type=_ble_address_arg, help="Beni BLE MAC")
    p_pair.add_argument("--out", required=True, help="Output path for 0600 key JSON file")
    p_pair.add_argument(
        "--device-sn",
        default="",
        type=_device_sn_arg,
        help="Optional robot serial number to record in the key JSON",
    )
    p_pair.add_argument(
        "--wait-seconds",
        type=_finite_positive_float,
        default=DEFAULT_WAIT_SECONDS,
        help=f"Total seconds to wait for physical button approval (default: {DEFAULT_WAIT_SECONDS})",
    )
    p_pair.add_argument(
        "--refresh-interval",
        type=_finite_positive_float,
        default=PAIR_REFRESH_INTERVAL_S,
        help=(
            f"Seconds between PAIR_REQ refreshes while PAIR_PENDING "
            f"(default: {PAIR_REFRESH_INTERVAL_S})"
        ),
    )
    p_pair.add_argument(
        "--skip-activate",
        action="store_true",
        help="Skip immediate BLE MD-TS handshake after PAIR_ACK (leaves key in state=1)",
    )
    p_pair.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing regular file at --out",
    )

    p_act = sub.add_parser(
        "activate",
        help="Promote an existing paired 0600 key file from state=1 to state=2 via BLE MD-TS",
    )
    p_act.add_argument("--address", required=True, type=_ble_address_arg, help="Beni BLE MAC")
    p_act.add_argument("--key-file", required=True, help="Path to existing 0600 key JSON file")

    sub.add_parser(
        "selftest",
        help="Run completely offline CRC-8, BLE framing, pairing, and MD-TS handshake tests",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        res = _run_selftest(args.crypto_backend)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "scan":
        devices = asyncio.run(cmd_scan(args.timeout))
        print(json.dumps({"status": "ok", "devices": devices}, indent=2))
        return 0

    if args.cmd == "pair":
        res = asyncio.run(
            cmd_pair(
                address=args.address,
                out_path=args.out,
                device_sn=args.device_sn,
                wait_seconds=args.wait_seconds,
                refresh_interval=args.refresh_interval,
                skip_activate=args.skip_activate,
                force=args.force,
                connect_timeout=args.connect_timeout,
                handshake_timeout=args.handshake_timeout,
                crypto_backend=args.crypto_backend,
            )
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "activate":
        res = asyncio.run(
            cmd_activate(
                address=args.address,
                key_file=args.key_file,
                connect_timeout=args.connect_timeout,
                handshake_timeout=args.handshake_timeout,
                crypto_backend=args.crypto_backend,
            )
        )
        print(json.dumps(res, indent=2))
        return 0

    raise BlePairError(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (BlePairError, e2e.MdTsError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
