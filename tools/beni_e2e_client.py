#!/usr/bin/env python3
"""Read-only MD-TS E2E Zenoh client for Mondo Robotics Beni (lz110).

Implements the exact MD-TS transport security protocol statically verified from
md_netmanager / md_videotrans (V26.10.28.04 & V26.11.19.01):
  - X25519 static-static ECDH (rejects all-zero shared secrets)
  - SHA-256 transcript hash ("MD-TS-HS\\0")
  - HKDF-SHA256 directional key derivation ("MD-TS-KEY\\0") -> key_c2s / key_s2c
  - AES-256-GCM record protection ("MD-TS-AAD\\0", 12-byte counter nonce)
  - Outer Zenoh protobuf wrapper:
      * Cleartext handshake (Hello 0x04 / 0x05): field 5 (0x2a)
      * Encrypted confirm (0x06 / 0x07) & business frames: field 3=1 (0x18 0x01) + field 4 (0x22)
  - Read-only common queries:
      * app/cmd/common/get_version_req        -> device/cmd/common/get_version_rsp
      * app/cmd/common/get_crypto_info_req    -> device/cmd/common/get_crypto_info_rsp
      * app/cmd/common/get_partition_size_req -> device/cmd/common/get_partition_size_rsp
      * app/cmd/common/get_module_version_req -> device/cmd/common/get_module_version_rsp

Crypto backend uses `cryptography` when installed, or falls back to system
OpenSSL `libcrypto` via ctypes (pure stdlib, compatible with python3 -I and
eclipse-zenoh virtualenvs without extra crypto packages).

Note on session state: all application commands exposed by this tool are
strictly read-only (no mutating, reset, OTA, or drive commands), and private
key material is never printed. However, completing the 4-message handshake on
`app/security/session` creates a new transport-security session on the robot
and will displace any active Mondo app E2E session.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import ctypes
import ctypes.util
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
import queue
import re
import stat
import struct
import sys
import threading
import time
from typing import Any, Callable, Protocol


# ---------------------------------------------------------------------------
# MD-TS Protocol Constants (verified from md_netmanager & md_videotrans)
# ---------------------------------------------------------------------------

PROTO_VERSION = 0x01
CIPHER_SUITE = 0x01

CHANNEL_BLE = 0x01
CHANNEL_ZENOH = 0x02

ROLE_CLIENT = 0x00  # App -> Robot
ROLE_SERVER = 0x01  # Robot -> App

MSG_CLIENT_HELLO = 0x04
MSG_SERVER_HELLO = 0x05
MSG_CLIENT_CONFIRM = 0x06
MSG_SERVER_CONFIRM = 0x07

LABEL_HS = b"MD-TS-HS\x00"      # 9 bytes
LABEL_KEY = b"MD-TS-KEY\x00"    # 10 bytes
LABEL_AAD = b"MD-TS-AAD\x00"    # 10 bytes
ZENOH_ENCODING = b"application/protobuf"  # 20 bytes

TOPIC_APP_SESSION = "app/security/session"
TOPIC_DEV_SESSION = "device/security/session"

TOPIC_GET_VERSION_REQ = "app/cmd/common/get_version_req"
TOPIC_GET_VERSION_RSP = "device/cmd/common/get_version_rsp"
TOPIC_GET_CRYPTO_INFO_REQ = "app/cmd/common/get_crypto_info_req"
TOPIC_GET_CRYPTO_INFO_RSP = "device/cmd/common/get_crypto_info_rsp"
TOPIC_GET_PARTITION_SIZE_REQ = "app/cmd/common/get_partition_size_req"
TOPIC_GET_PARTITION_SIZE_RSP = "device/cmd/common/get_partition_size_rsp"
TOPIC_GET_MODULE_VERSION_REQ = "app/cmd/common/get_module_version_req"
TOPIC_GET_MODULE_VERSION_RSP = "device/cmd/common/get_module_version_rsp"

MAX_COUNTER = 0xFFFFFFFE         # Conservative cap strictly below 2^32 - 1
MAX_PLAINTEXT_BYTES = 0x1000000  # 16 MiB cap from md_netmanager
CONFIRM_PLAINTEXT_LEN = 0x37     # 55 bytes
CONFIRM_ENVELOPE_LEN = 0x57      # 16 + 55 + 16 = 87 bytes
CLIENT_HELLO_LEN = 0x37          # 3 + 16 + 4 + 32 = 55 bytes
SERVER_HELLO_LEN = 0x3F          # 3 + 16 + 4 + 32 + 8 = 63 bytes
MAX_QUEUE_ITEMS = 64

_URLSAFE_B64_RE = re.compile(r"\A[A-Za-z0-9_-]+={0,2}\Z")
_PRINTABLE_ASCII_RE = re.compile(r"\A[\x20-\x7e]{1,31}\Z")

# Partitions that exist as A/B slots on X5 eMMC (md_sys 0x4272a8 expects slot 1=A or 2=B;
# singleton partitions like private/internal/blackbox/misc/miniboot expect slot 0=NONE).
AB_PARTITIONS = frozenset({"mondo", "hbre", "system", "boot", "vbmeta", "uboot"})
PARTITION_NAME_WIRE_LEN = 32
PARTITION_RESERVED_WIRE = b"\x00\x00\x00"


class MdTsError(Exception):
    """Base error for MD-TS cryptographic, framing, or protocol failures."""


class MdTsAuthError(MdTsError):
    """Authentication tag, confirm check, or replay verification failure."""


class MdTsTimeoutError(MdTsError):
    """Timed out waiting for a handshake or RPC response."""


# ---------------------------------------------------------------------------
# Crypto Primitives: HKDF-SHA256 (stdlib) + X25519 & AES-256-GCM
# ---------------------------------------------------------------------------


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256 using pure Python stdlib."""
    if length <= 0 or length > 255 * 32:
        raise MdTsError(f"invalid HKDF output length: {length}")
    prk = hmac.new(salt or (b"\x00" * 32), ikm, hashlib.sha256).digest()
    okm = bytearray()
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


class _CryptoBackend(Protocol):
    name: str

    def x25519_public_from_private(self, private_key: bytes) -> bytes: ...
    def x25519_exchange(self, private_key: bytes, peer_public_key: bytes) -> bytes: ...
    def aes_256_gcm_encrypt(self, key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> bytes: ...
    def aes_256_gcm_decrypt(self, key: bytes, nonce: bytes, aad: bytes, ct_and_tag: bytes) -> bytes: ...


class _CryptographyLibBackend:
    """Backend using python-cryptography when available."""

    name = "cryptography"

    def __init__(self) -> None:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.asymmetric.x25519 import (
            X25519PrivateKey,
            X25519PublicKey,
        )
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        self._InvalidTag = InvalidTag
        self._X25519PrivateKey = X25519PrivateKey
        self._X25519PublicKey = X25519PublicKey
        self._AESGCM = AESGCM
        self._Encoding = Encoding
        self._PublicFormat = PublicFormat

    def x25519_public_from_private(self, private_key: bytes) -> bytes:
        if len(private_key) != 32:
            raise MdTsError("X25519 private key must be 32 bytes")
        priv = self._X25519PrivateKey.from_private_bytes(private_key)
        return priv.public_key().public_bytes(self._Encoding.Raw, self._PublicFormat.Raw)

    def x25519_exchange(self, private_key: bytes, peer_public_key: bytes) -> bytes:
        if len(private_key) != 32 or len(peer_public_key) != 32:
            raise MdTsError("X25519 keys must be 32 bytes")
        priv = self._X25519PrivateKey.from_private_bytes(private_key)
        pub = self._X25519PublicKey.from_public_bytes(peer_public_key)
        try:
            shared = priv.exchange(pub)
        except ValueError as exc:
            raise MdTsAuthError("X25519 key exchange rejected peer public key") from exc
        if len(shared) != 32 or shared == b"\x00" * 32:
            raise MdTsAuthError("X25519 shared secret is all-zero (low-order point)")
        return shared

    def aes_256_gcm_encrypt(self, key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> bytes:
        if len(key) != 32 or len(nonce) != 12:
            raise MdTsError("AES-256-GCM requires 32-byte key and 12-byte nonce")
        if len(plaintext) > MAX_PLAINTEXT_BYTES:
            raise MdTsError("plaintext exceeds 16 MiB limit")
        return self._AESGCM(key).encrypt(nonce, plaintext, aad)

    def aes_256_gcm_decrypt(self, key: bytes, nonce: bytes, aad: bytes, ct_and_tag: bytes) -> bytes:
        if len(key) != 32 or len(nonce) != 12 or len(ct_and_tag) < 16:
            raise MdTsAuthError("invalid AES-256-GCM input lengths")
        if len(ct_and_tag) - 16 > MAX_PLAINTEXT_BYTES:
            raise MdTsAuthError("ciphertext exceeds 16 MiB limit")
        try:
            return self._AESGCM(key).decrypt(nonce, ct_and_tag, aad)
        except self._InvalidTag as exc:
            raise MdTsAuthError("AES-256-GCM authentication failed") from exc


class _OpenSslCtypesBackend:
    """Pure-stdlib OpenSSL libcrypto EVP backend (zero pip dependencies)."""

    name = "openssl-ctypes"

    EVP_PKEY_X25519 = 1034  # 0x40a
    EVP_CTRL_AEAD_SET_IVLEN = 0x9
    EVP_CTRL_GCM_GET_TAG = 0x10
    EVP_CTRL_GCM_SET_TAG = 0x11

    def __init__(self) -> None:
        libname = ctypes.util.find_library("crypto")
        if not libname:
            for candidate in ("libcrypto.so.3", "libcrypto.so.1.1", "libcrypto.dylib"):
                try:
                    ctypes.CDLL(candidate)
                    libname = candidate
                    break
                except OSError:
                    continue
        if not libname:
            raise MdTsError("system OpenSSL libcrypto not found")
        lib = ctypes.CDLL(libname)

        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_size_t = ctypes.c_size_t
        c_char_p = ctypes.c_char_p
        c_size_t_p = ctypes.POINTER(c_size_t)
        c_int_p = ctypes.POINTER(c_int)

        lib.ERR_clear_error.argtypes = []
        lib.ERR_clear_error.restype = None

        lib.EVP_PKEY_new_raw_private_key.argtypes = [c_int, c_void_p, c_char_p, c_size_t]
        lib.EVP_PKEY_new_raw_private_key.restype = c_void_p
        lib.EVP_PKEY_new_raw_public_key.argtypes = [c_int, c_void_p, c_char_p, c_size_t]
        lib.EVP_PKEY_new_raw_public_key.restype = c_void_p
        lib.EVP_PKEY_get_raw_public_key.argtypes = [c_void_p, c_char_p, c_size_t_p]
        lib.EVP_PKEY_get_raw_public_key.restype = c_int
        lib.EVP_PKEY_free.argtypes = [c_void_p]
        lib.EVP_PKEY_free.restype = None

        lib.EVP_PKEY_CTX_new.argtypes = [c_void_p, c_void_p]
        lib.EVP_PKEY_CTX_new.restype = c_void_p
        lib.EVP_PKEY_CTX_free.argtypes = [c_void_p]
        lib.EVP_PKEY_CTX_free.restype = None
        lib.EVP_PKEY_derive_init.argtypes = [c_void_p]
        lib.EVP_PKEY_derive_init.restype = c_int
        lib.EVP_PKEY_derive_set_peer.argtypes = [c_void_p, c_void_p]
        lib.EVP_PKEY_derive_set_peer.restype = c_int
        lib.EVP_PKEY_derive.argtypes = [c_void_p, c_char_p, c_size_t_p]
        lib.EVP_PKEY_derive.restype = c_int

        lib.EVP_CIPHER_CTX_new.argtypes = []
        lib.EVP_CIPHER_CTX_new.restype = c_void_p
        lib.EVP_CIPHER_CTX_free.argtypes = [c_void_p]
        lib.EVP_CIPHER_CTX_free.restype = None
        lib.EVP_aes_256_gcm.argtypes = []
        lib.EVP_aes_256_gcm.restype = c_void_p
        lib.EVP_CIPHER_CTX_ctrl.argtypes = [c_void_p, c_int, c_int, c_void_p]
        lib.EVP_CIPHER_CTX_ctrl.restype = c_int

        lib.EVP_EncryptInit_ex.argtypes = [c_void_p, c_void_p, c_void_p, c_char_p, c_char_p]
        lib.EVP_EncryptInit_ex.restype = c_int
        lib.EVP_EncryptUpdate.argtypes = [c_void_p, c_char_p, c_int_p, c_char_p, c_int]
        lib.EVP_EncryptUpdate.restype = c_int
        lib.EVP_EncryptFinal_ex.argtypes = [c_void_p, c_char_p, c_int_p]
        lib.EVP_EncryptFinal_ex.restype = c_int

        lib.EVP_DecryptInit_ex.argtypes = [c_void_p, c_void_p, c_void_p, c_char_p, c_char_p]
        lib.EVP_DecryptInit_ex.restype = c_int
        lib.EVP_DecryptUpdate.argtypes = [c_void_p, c_char_p, c_int_p, c_char_p, c_int]
        lib.EVP_DecryptUpdate.restype = c_int
        lib.EVP_DecryptFinal_ex.argtypes = [c_void_p, c_char_p, c_int_p]
        lib.EVP_DecryptFinal_ex.restype = c_int

        self._lib = lib

    @staticmethod
    def _zero_buf(buf: Any) -> None:
        if buf is not None:
            ctypes.memset(ctypes.addressof(buf), 0, ctypes.sizeof(buf))

    def x25519_public_from_private(self, private_key: bytes) -> bytes:
        if len(private_key) != 32:
            raise MdTsError("X25519 private key must be 32 bytes")
        pkey = self._lib.EVP_PKEY_new_raw_private_key(
            self.EVP_PKEY_X25519, None, private_key, 32
        )
        if not pkey:
            self._lib.ERR_clear_error()
            raise MdTsError("EVP_PKEY_new_raw_private_key failed")
        try:
            out = ctypes.create_string_buffer(32)
            out_len = ctypes.c_size_t(32)
            rc = self._lib.EVP_PKEY_get_raw_public_key(pkey, out, ctypes.byref(out_len))
            if rc != 1 or out_len.value != 32:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_PKEY_get_raw_public_key failed")
            return out.raw
        finally:
            self._lib.EVP_PKEY_free(pkey)

    def x25519_exchange(self, private_key: bytes, peer_public_key: bytes) -> bytes:
        if len(private_key) != 32 or len(peer_public_key) != 32:
            raise MdTsError("X25519 keys must be 32 bytes")
        priv = self._lib.EVP_PKEY_new_raw_private_key(
            self.EVP_PKEY_X25519, None, private_key, 32
        )
        if not priv:
            self._lib.ERR_clear_error()
            raise MdTsError("EVP_PKEY_new_raw_private_key failed")
        pub = None
        ctx = None
        secret = None
        try:
            pub = self._lib.EVP_PKEY_new_raw_public_key(
                self.EVP_PKEY_X25519, None, peer_public_key, 32
            )
            if not pub:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_PKEY_new_raw_public_key failed")
            ctx = self._lib.EVP_PKEY_CTX_new(priv, None)
            if not ctx:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_PKEY_CTX_new failed")
            if self._lib.EVP_PKEY_derive_init(ctx) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_PKEY_derive_init failed")
            if self._lib.EVP_PKEY_derive_set_peer(ctx, pub) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_PKEY_derive_set_peer failed")
            secret = ctypes.create_string_buffer(32)
            secret_len = ctypes.c_size_t(32)
            if self._lib.EVP_PKEY_derive(ctx, secret, ctypes.byref(secret_len)) != 1:
                self._lib.ERR_clear_error()
                raise MdTsAuthError("EVP_PKEY_derive failed")
            raw_secret = secret.raw
            if secret_len.value != 32 or raw_secret == b"\x00" * 32:
                raise MdTsAuthError("X25519 shared secret is all-zero (low-order point)")
            return raw_secret
        finally:
            self._zero_buf(secret)
            if ctx:
                self._lib.EVP_PKEY_CTX_free(ctx)
            if pub:
                self._lib.EVP_PKEY_free(pub)
            self._lib.EVP_PKEY_free(priv)

    def aes_256_gcm_encrypt(self, key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> bytes:
        if len(key) != 32 or len(nonce) != 12:
            raise MdTsError("AES-256-GCM requires 32-byte key and 12-byte nonce")
        if len(plaintext) > MAX_PLAINTEXT_BYTES:
            raise MdTsError("plaintext exceeds 16 MiB limit")
        ctx = self._lib.EVP_CIPHER_CTX_new()
        if not ctx:
            self._lib.ERR_clear_error()
            raise MdTsError("EVP_CIPHER_CTX_new failed")
        try:
            if self._lib.EVP_EncryptInit_ex(ctx, self._lib.EVP_aes_256_gcm(), None, None, None) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_EncryptInit_ex(cipher) failed")
            if self._lib.EVP_CIPHER_CTX_ctrl(ctx, self.EVP_CTRL_AEAD_SET_IVLEN, 12, None) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_CTRL_AEAD_SET_IVLEN failed")
            if self._lib.EVP_EncryptInit_ex(ctx, None, None, key, nonce) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_EncryptInit_ex(key/iv) failed")
            out_len = ctypes.c_int(0)
            if aad:
                if self._lib.EVP_EncryptUpdate(ctx, None, ctypes.byref(out_len), aad, len(aad)) != 1:
                    self._lib.ERR_clear_error()
                    raise MdTsError("EVP_EncryptUpdate(AAD) failed")
            ct_buf = ctypes.create_string_buffer(max(len(plaintext), 1))
            ct_len = ctypes.c_int(0)
            if plaintext:
                if self._lib.EVP_EncryptUpdate(
                    ctx, ct_buf, ctypes.byref(ct_len), plaintext, len(plaintext)
                ) != 1:
                    self._lib.ERR_clear_error()
                    raise MdTsError("EVP_EncryptUpdate(pt) failed")
            fin_buf = ctypes.create_string_buffer(16)
            fin_len = ctypes.c_int(0)
            if self._lib.EVP_EncryptFinal_ex(ctx, fin_buf, ctypes.byref(fin_len)) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_EncryptFinal_ex failed")
            if ct_len.value + fin_len.value != len(plaintext):
                raise MdTsError("unexpected AES-GCM ciphertext length")
            tag_buf = ctypes.create_string_buffer(16)
            if self._lib.EVP_CIPHER_CTX_ctrl(ctx, self.EVP_CTRL_GCM_GET_TAG, 16, tag_buf) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_CTRL_GCM_GET_TAG failed")
            return ct_buf.raw[: ct_len.value] + fin_buf.raw[: fin_len.value] + tag_buf.raw
        finally:
            self._lib.EVP_CIPHER_CTX_free(ctx)

    def aes_256_gcm_decrypt(self, key: bytes, nonce: bytes, aad: bytes, ct_and_tag: bytes) -> bytes:
        if len(key) != 32 or len(nonce) != 12 or len(ct_and_tag) < 16:
            raise MdTsAuthError("invalid AES-256-GCM input lengths")
        ct_size = len(ct_and_tag) - 16
        if ct_size > MAX_PLAINTEXT_BYTES:
            raise MdTsAuthError("ciphertext exceeds 16 MiB limit")
        ct = ct_and_tag[:ct_size]
        tag = ct_and_tag[ct_size:]
        ctx = self._lib.EVP_CIPHER_CTX_new()
        if not ctx:
            self._lib.ERR_clear_error()
            raise MdTsError("EVP_CIPHER_CTX_new failed")
        pt_buf = None
        fin_buf = None
        try:
            if self._lib.EVP_DecryptInit_ex(ctx, self._lib.EVP_aes_256_gcm(), None, None, None) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_DecryptInit_ex(cipher) failed")
            if self._lib.EVP_CIPHER_CTX_ctrl(ctx, self.EVP_CTRL_AEAD_SET_IVLEN, 12, None) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_CTRL_AEAD_SET_IVLEN failed")
            if self._lib.EVP_DecryptInit_ex(ctx, None, None, key, nonce) != 1:
                self._lib.ERR_clear_error()
                raise MdTsError("EVP_DecryptInit_ex(key/iv) failed")
            out_len = ctypes.c_int(0)
            if aad:
                if self._lib.EVP_DecryptUpdate(ctx, None, ctypes.byref(out_len), aad, len(aad)) != 1:
                    self._lib.ERR_clear_error()
                    raise MdTsError("EVP_DecryptUpdate(AAD) failed")
            pt_buf = ctypes.create_string_buffer(max(ct_size, 1))
            pt_len = ctypes.c_int(0)
            if ct:
                if self._lib.EVP_DecryptUpdate(ctx, pt_buf, ctypes.byref(pt_len), ct, ct_size) != 1:
                    self._lib.ERR_clear_error()
                    raise MdTsAuthError("EVP_DecryptUpdate(ct) failed")
            tag_buf = ctypes.create_string_buffer(tag, 16)
            if self._lib.EVP_CIPHER_CTX_ctrl(ctx, self.EVP_CTRL_GCM_SET_TAG, 16, tag_buf) != 1:
                self._lib.ERR_clear_error()
                raise MdTsAuthError("EVP_CTRL_GCM_SET_TAG failed")
            fin_buf = ctypes.create_string_buffer(16)
            fin_len = ctypes.c_int(0)
            if self._lib.EVP_DecryptFinal_ex(ctx, fin_buf, ctypes.byref(fin_len)) != 1:
                self._lib.ERR_clear_error()
                raise MdTsAuthError("AES-256-GCM authentication failed")
            if pt_len.value + fin_len.value != ct_size:
                raise MdTsAuthError("unexpected AES-GCM plaintext length")
            return pt_buf.raw[: pt_len.value] + fin_buf.raw[: fin_len.value]
        finally:
            self._zero_buf(pt_buf)
            self._zero_buf(fin_buf)
            self._lib.EVP_CIPHER_CTX_free(ctx)


def get_crypto_backend(prefer: str = "auto") -> _CryptoBackend:
    """Return an X25519 + AES-256-GCM backend."""
    if prefer == "cryptography":
        try:
            return _CryptographyLibBackend()
        except ImportError as exc:
            raise MdTsError(
                "crypto backend 'cryptography' is not installed in this Python interpreter "
                "(use --crypto-backend openssl or auto)"
            ) from exc
    if prefer == "openssl":
        return _OpenSslCtypesBackend()
    if prefer != "auto":
        raise MdTsError(f"unknown crypto backend: {prefer}")
    try:
        return _CryptographyLibBackend()
    except ImportError:
        return _OpenSslCtypesBackend()


# ---------------------------------------------------------------------------
# E2E Key Material Loading (safe 0600 + owner + non-blocking checks)
# ---------------------------------------------------------------------------


def _decode_bytes(val: Any, expected_len: int, field_name: str) -> bytes:
    if isinstance(val, (bytes, bytearray)):
        raw = bytes(val)
    elif isinstance(val, str):
        s = val.strip()
        hex_cand = s[2:] if s.lower().startswith("0x") else s
        if len(hex_cand) == expected_len * 2 and all(c in "0123456789abcdefABCDEF" for c in hex_cand):
            raw = bytes.fromhex(hex_cand)
        else:
            padded = s + ("=" * ((4 - len(s) % 4) % 4))
            try:
                raw = base64.b64decode(padded, validate=True)
            except (binascii.Error, ValueError):
                if not _URLSAFE_B64_RE.match(s):
                    raise MdTsError(f"cannot decode {field_name} as hex or base64")
                try:
                    raw = base64.urlsafe_b64decode(padded)
                except (binascii.Error, ValueError) as exc:
                    raise MdTsError(f"cannot decode {field_name} as hex or base64") from exc
    else:
        raise MdTsError(f"{field_name} must be hex/base64 string or bytes")
    if len(raw) != expected_len:
        raise MdTsError(f"{field_name} decoded to {len(raw)} bytes, expected {expected_len}")
    return raw


@dataclass(frozen=True)
class E2eKeyMaterial:
    """Static X25519 key material for one Beni robot."""

    key_id: bytes
    key_version: int
    private_key: bytes = field(repr=False)
    device_public_key: bytes
    public_key: bytes = b""
    device_sn: str = ""

    def validated(self, crypto: _CryptoBackend) -> "E2eKeyMaterial":
        if len(self.key_id) != 16 or self.key_id == b"\x00" * 16:
            raise MdTsError("key_id must be 16 non-zero bytes")
        if not (1 <= self.key_version <= 0xFFFFFFFF):
            raise MdTsError("key_version must be uint32 >= 1")
        if len(self.private_key) != 32:
            raise MdTsError("private_key must be 32 bytes")
        if len(self.device_public_key) != 32 or self.device_public_key == b"\x00" * 32:
            raise MdTsError("device_public_key must be 32 non-zero bytes")
        derived_pub = crypto.x25519_public_from_private(self.private_key)
        if self.public_key and not hmac.compare_digest(self.public_key, derived_pub):
            raise MdTsError("public_key does not match X25519(private_key)")
        # Fail fast on low-order / invalid peer public keys before sending ClientHello
        crypto.x25519_exchange(self.private_key, self.device_public_key)
        return E2eKeyMaterial(
            key_id=self.key_id,
            key_version=self.key_version,
            private_key=self.private_key,
            device_public_key=self.device_public_key,
            public_key=derived_pub,
            device_sn=self.device_sn,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], crypto: _CryptoBackend) -> "E2eKeyMaterial":
        def pick(*names: str) -> Any:
            for n in names:
                if n in data and data[n] is not None:
                    return data[n]
            raise MdTsError(f"missing required key field (tried: {', '.join(names)})")

        key_id = _decode_bytes(pick("keyId", "key_id"), 16, "key_id")
        kv_raw = data.get("keyVersion", data.get("key_version", 1))
        if isinstance(kv_raw, str):
            kv_raw = kv_raw.strip()
            try:
                key_version = int(kv_raw, 16) if kv_raw.lower().startswith("0x") else int(kv_raw)
            except ValueError as exc:
                raise MdTsError("key_version must be an integer") from exc
        elif isinstance(kv_raw, int) and not isinstance(kv_raw, bool):
            key_version = kv_raw
        else:
            raise MdTsError("key_version must be an integer")
        private_key = _decode_bytes(pick("privateKey", "private_key"), 32, "private_key")
        device_public_key = _decode_bytes(
            pick("devicePublicKey", "device_public_key", "peerPublicKey", "peer_public_key"),
            32,
            "device_public_key",
        )
        pub_raw = data.get("publicKey", data.get("public_key"))
        public_key = _decode_bytes(pub_raw, 32, "public_key") if pub_raw else b""
        device_sn = str(data.get("deviceSn", data.get("device_sn", data.get("sn", ""))))
        return cls(
            key_id=key_id,
            key_version=key_version,
            private_key=private_key,
            device_public_key=device_public_key,
            public_key=public_key,
            device_sn=device_sn,
        ).validated(crypto)

    @classmethod
    def from_json_file(
        cls,
        path: str,
        crypto: _CryptoBackend,
        *,
        allow_insecure_perms: bool = False,
    ) -> "E2eKeyMaterial":
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise MdTsError(f"cannot open key file {path}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise MdTsError(f"key file is not a regular file: {path}")
            if not allow_insecure_perms:
                if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
                    raise MdTsError(f"refusing key file not owned by current user: {path}")
                if (stat.S_IMODE(st.st_mode) & 0o077) != 0:
                    raise MdTsError(
                        f"refusing key file with insecure mode {oct(stat.S_IMODE(st.st_mode))}; "
                        f"run `chmod 600 {path}`"
                    )
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                try:
                    obj = json.load(fh)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise MdTsError(f"invalid JSON in key file {path}: {exc}") from exc
        finally:
            if fd >= 0:
                os.close(fd)
        if not isinstance(obj, dict):
            raise MdTsError("key file JSON root must be an object")
        return cls.from_dict(obj, crypto)


# ---------------------------------------------------------------------------
# Minimal Protobuf Codec (pure stdlib, exact schemas from md_videotrans)
# ---------------------------------------------------------------------------


def encode_varint(value: int) -> bytes:
    if value < 0 or value > 0xFFFFFFFFFFFFFFFF:
        raise MdTsError(f"varint out of uint64 range: {value}")
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        if shift == 63 and b > 0x01:
            raise MdTsError("varint exceeds uint64 range")
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise MdTsError("varint overflow")
    raise MdTsError("truncated varint")


def pb_varint_field(field_num: int, value: int) -> bytes:
    return encode_varint((field_num << 3) | 0) + encode_varint(value)


def pb_bytes_field(field_num: int, payload: bytes) -> bytes:
    return encode_varint((field_num << 3) | 2) + encode_varint(len(payload)) + payload


def pb_parse_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    fields: list[tuple[int, int, Any]] = []
    while pos < n:
        tag, pos = decode_varint(buf, pos)
        fnum, wtype = tag >> 3, tag & 0x7
        if fnum == 0:
            raise MdTsError("invalid protobuf field number 0")
        if wtype == 0:
            val, pos = decode_varint(buf, pos)
        elif wtype == 1:
            if pos + 8 > n:
                raise MdTsError("truncated fixed64")
            val, pos = buf[pos : pos + 8], pos + 8
        elif wtype == 2:
            ln, pos = decode_varint(buf, pos)
            if pos + ln > n:
                raise MdTsError("truncated length-delimited field")
            val, pos = buf[pos : pos + ln], pos + ln
        elif wtype == 5:
            if pos + 4 > n:
                raise MdTsError("truncated fixed32")
            val, pos = buf[pos : pos + 4], pos + 4
        else:
            raise MdTsError(f"unsupported protobuf wire type {wtype}")
        fields.append((fnum, wtype, val))
    return fields


# Outer Zenoh security wire wrappers (verified from md_videotrans 0x4276f0 / 0x428618 / 0x4296f4)


def wrap_zenoh_handshake(raw_handshake: bytes) -> bytes:
    """Wrap cleartext ClientHello/ServerHello as protobuf field 5 (0x2a)."""
    return pb_bytes_field(5, raw_handshake)


def unwrap_zenoh_handshake(wire_payload: bytes) -> bytes:
    """Extract raw handshake bytes from strict protobuf field 5 (0x2a)."""
    if not wire_payload or wire_payload[0] != 0x2A:
        raise MdTsError("handshake payload must start with field 5 tag (0x2a)")
    ln, pos = decode_varint(wire_payload, 1)
    if pos + ln != len(wire_payload):
        raise MdTsError("trailing or truncated bytes in handshake wrapper")
    return wire_payload[pos:]


def wrap_zenoh_encrypted(envelope: bytes) -> bytes:
    """Wrap MD-TS AES-GCM envelope as field 3=1 (0x18 0x01) + field 4 (0x22)."""
    return b"\x18\x01" + pb_bytes_field(4, envelope)


def unwrap_zenoh_encrypted(wire_payload: bytes) -> bytes:
    """Extract MD-TS AES-GCM envelope from strict 18 01 22 <varint len> <envelope>."""
    if len(wire_payload) < 4 or wire_payload[:3] != b"\x18\x01\x22":
        raise MdTsAuthError("payload does not have strict MD-TS encrypted prefix (18 01 22)")
    ln, pos = decode_varint(wire_payload, 3)
    if pos + ln != len(wire_payload):
        raise MdTsAuthError("trailing or truncated bytes in encrypted wrapper")
    return wire_payload[pos:]


# ---------------------------------------------------------------------------
# MD-TS Handshake & Session State Machine
# ---------------------------------------------------------------------------


def build_client_hello(key_id: bytes, key_version: int, rand_c: bytes) -> bytes:
    if len(key_id) != 16 or key_id == b"\x00" * 16:
        raise MdTsError("key_id must be 16 non-zero bytes")
    if not (1 <= key_version <= 0xFFFFFFFF):
        raise MdTsError("key_version must be uint32 >= 1")
    if len(rand_c) != 32:
        raise MdTsError("rand_c must be 32 bytes")
    return (
        bytes([PROTO_VERSION, CIPHER_SUITE, MSG_CLIENT_HELLO])
        + key_id
        + struct.pack(">I", key_version)
        + rand_c
    )


def parse_client_hello(raw: bytes) -> tuple[bytes, int, bytes]:
    if len(raw) != CLIENT_HELLO_LEN:
        raise MdTsError(f"ClientHello must be {CLIENT_HELLO_LEN} bytes, got {len(raw)}")
    if raw[0] != PROTO_VERSION or raw[1] != CIPHER_SUITE or raw[2] != MSG_CLIENT_HELLO:
        raise MdTsError(f"unexpected ClientHello header: {raw[:3].hex()}")
    key_id = raw[3:19]
    key_version = struct.unpack(">I", raw[19:23])[0]
    rand_c = raw[23:55]
    if key_id == b"\x00" * 16 or key_version == 0:
        raise MdTsError("ClientHello has zero key_id or key_version")
    return key_id, key_version, rand_c


def build_server_hello(
    key_id: bytes, key_version: int, rand_s: bytes, session_id: bytes
) -> bytes:
    if len(key_id) != 16 or key_id == b"\x00" * 16:
        raise MdTsError("key_id must be 16 non-zero bytes")
    if not (1 <= key_version <= 0xFFFFFFFF):
        raise MdTsError("key_version must be uint32 >= 1")
    if len(rand_s) != 32:
        raise MdTsError("rand_s must be 32 bytes")
    if len(session_id) != 8 or session_id == b"\x00" * 8:
        raise MdTsError("session_id must be 8 non-zero bytes")
    return (
        bytes([PROTO_VERSION, CIPHER_SUITE, MSG_SERVER_HELLO])
        + key_id
        + struct.pack(">I", key_version)
        + rand_s
        + session_id
    )


def parse_server_hello(raw: bytes) -> tuple[bytes, int, bytes, bytes]:
    if len(raw) != SERVER_HELLO_LEN:
        raise MdTsError(f"ServerHello must be {SERVER_HELLO_LEN} bytes, got {len(raw)}")
    if raw[0] != PROTO_VERSION or raw[1] != CIPHER_SUITE or raw[2] != MSG_SERVER_HELLO:
        raise MdTsError(f"unexpected ServerHello header: {raw[:3].hex()}")
    key_id = raw[3:19]
    key_version = struct.unpack(">I", raw[19:23])[0]
    rand_s = raw[23:55]
    session_id = raw[55:63]
    if key_id == b"\x00" * 16 or key_version == 0 or session_id == b"\x00" * 8:
        raise MdTsError("ServerHello has zero key_id, key_version, or session_id")
    return key_id, key_version, rand_s, session_id


def compute_transcript_hash(
    *,
    channel_type: int,
    key_id: bytes,
    key_version: int,
    client_pub: bytes,
    device_pub: bytes,
    rand_c: bytes,
    rand_s: bytes,
    session_id: bytes,
) -> bytes:
    """Compute the 32-byte MD-TS-HS SHA-256 transcript hash (168-byte input)."""
    if channel_type not in (CHANNEL_BLE, CHANNEL_ZENOH):
        raise MdTsError(f"invalid channel_type: {channel_type}")
    if len(key_id) != 16 or key_id == b"\x00" * 16:
        raise MdTsError("key_id must be 16 non-zero bytes")
    if not (1 <= key_version <= 0xFFFFFFFF):
        raise MdTsError("key_version must be uint32 >= 1")
    if len(client_pub) != 32 or len(device_pub) != 32:
        raise MdTsError("client_pub and device_pub must be 32 bytes")
    if len(rand_c) != 32 or len(rand_s) != 32:
        raise MdTsError("rand_c and rand_s must be 32 bytes")
    if len(session_id) != 8 or session_id == b"\x00" * 8:
        raise MdTsError("session_id must be 8 non-zero bytes")
    payload = (
        LABEL_HS
        + bytes([PROTO_VERSION, CIPHER_SUITE, channel_type])
        + key_id
        + struct.pack(">I", key_version)
        + client_pub
        + device_pub
        + rand_c
        + rand_s
        + session_id
    )
    if len(payload) != 0xA8:
        raise MdTsError(f"internal error: transcript length {len(payload)} != 168")
    return hashlib.sha256(payload).digest()


def build_zenoh_aad(
    *,
    direction: int,
    session_id: bytes,
    counter: int,
    topic: str,
) -> bytes:
    """Build exact MD-TS-AAD Zenoh AAD (len(topic) + 55 bytes)."""
    if direction not in (ROLE_CLIENT, ROLE_SERVER):
        raise MdTsError(f"invalid direction: {direction}")
    if len(session_id) != 8 or session_id == b"\x00" * 8:
        raise MdTsError("invalid session_id")
    if not (0 <= counter <= MAX_COUNTER):
        raise MdTsError(f"counter out of range: {counter}")
    try:
        topic_b = topic.encode("ascii")
    except UnicodeEncodeError as exc:
        raise MdTsError("topic must be ASCII") from exc
    if not (1 <= len(topic_b) <= 0xFFFF):
        raise MdTsError("topic length must be 1..65535 bytes")
    aad = (
        LABEL_AAD
        + bytes([PROTO_VERSION, CIPHER_SUITE, CHANNEL_ZENOH, direction, 0x01])
        + session_id
        + struct.pack(">II", 0, counter)
        + struct.pack(">H", len(topic_b))
        + topic_b
        + struct.pack(">H", len(ZENOH_ENCODING))
        + ZENOH_ENCODING
    )
    if len(aad) != len(topic_b) + 0x37:
        raise MdTsError("internal error: unexpected AAD length")
    return aad


def _gcm_nonce(counter: int) -> bytes:
    if not (0 <= counter <= MAX_COUNTER):
        raise MdTsError(f"counter out of range: {counter}")
    return struct.pack(">QI", 0, counter)


class _ReplayWindow:
    """64-packet sliding-window replay detector for post-confirm data frames."""

    def __init__(self, width: int = 64) -> None:
        self._width = width
        self._highest = 0  # counter 0 is Confirm; data starts at 1
        self._bitmap = 0

    def check_and_mark(self, counter: int) -> None:
        if counter <= 0 or counter > MAX_COUNTER:
            raise MdTsAuthError(f"invalid data counter: {counter}")
        if counter > self._highest:
            shift = counter - self._highest
            if shift >= self._width:
                self._bitmap = 1
            else:
                self._bitmap = ((self._bitmap << shift) | 1) & ((1 << self._width) - 1)
            self._highest = counter
            return
        delta = self._highest - counter
        if delta >= self._width:
            raise MdTsAuthError(f"stale counter rejected: {counter} (highest={self._highest})")
        mask = 1 << delta
        if self._bitmap & mask:
            raise MdTsAuthError(f"replayed counter rejected: {counter}")
        self._bitmap |= mask


class MdTsSession:
    """MD-TS Zenoh E2E session (supports both Client and Server roles)."""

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
        channel_type: int = CHANNEL_ZENOH,
        crypto: _CryptoBackend | None = None,
    ) -> None:
        if role not in (ROLE_CLIENT, ROLE_SERVER):
            raise MdTsError(f"invalid role: {role}")
        if channel_type != CHANNEL_ZENOH:
            raise MdTsError("MdTsSession currently implements Zenoh channel (2)")
        if len(key_id) != 16 or key_id == b"\x00" * 16:
            raise MdTsError("key_id must be 16 non-zero bytes")
        if not (1 <= key_version <= 0xFFFFFFFF):
            raise MdTsError("key_version must be uint32 >= 1")
        if len(rand_c) != 32 or len(rand_s) != 32:
            raise MdTsError("rand_c and rand_s must be 32 bytes")
        if len(session_id) != 8 or session_id == b"\x00" * 8:
            raise MdTsError("session_id must be 8 non-zero bytes")

        self._crypto = crypto or get_crypto_backend()
        self.role = role
        self.channel_type = channel_type
        self.key_id = key_id
        self.key_version = key_version
        self.session_id = session_id

        local_pub = self._crypto.x25519_public_from_private(local_priv)
        if role == ROLE_CLIENT:
            client_pub, device_pub = local_pub, peer_pub
        else:
            client_pub, device_pub = peer_pub, local_pub

        self.transcript_hash = compute_transcript_hash(
            channel_type=channel_type,
            key_id=key_id,
            key_version=key_version,
            client_pub=client_pub,
            device_pub=device_pub,
            rand_c=rand_c,
            rand_s=rand_s,
            session_id=session_id,
        )

        shared = self._crypto.x25519_exchange(local_priv, peer_pub)
        salt = hashlib.sha256(rand_c + rand_s).digest()
        info_prefix = LABEL_KEY + bytes([PROTO_VERSION, CIPHER_SUITE, channel_type])
        self._keys: tuple[bytes, bytes] = (
            hkdf_sha256(shared, salt, info_prefix + bytes([0]) + self.transcript_hash, 32),
            hkdf_sha256(shared, salt, info_prefix + bytes([1]) + self.transcript_hash, 32),
        )

        self._tx_counter = 0
        self._client_confirm_done = False
        self._server_confirm_done = False
        self._replay = _ReplayWindow()
        self._lock = threading.Lock()

    @property
    def established(self) -> bool:
        with self._lock:
            return self._client_confirm_done and self._server_confirm_done

    def _build_confirm_plaintext(self, msg_type: int) -> bytes:
        pt = (
            bytes([PROTO_VERSION, CIPHER_SUITE, msg_type])
            + self.key_id
            + struct.pack(">I", self.key_version)
            + self.transcript_hash
        )
        if len(pt) != CONFIRM_PLAINTEXT_LEN:
            raise MdTsError("internal error: unexpected Confirm plaintext length")
        return pt

    def _encrypt_raw(self, topic: str, plaintext: bytes, counter: int) -> bytes:
        direction = self.role
        aad = build_zenoh_aad(
            direction=direction,
            session_id=self.session_id,
            counter=counter,
            topic=topic,
        )
        ct_and_tag = self._crypto.aes_256_gcm_encrypt(
            self._keys[direction], _gcm_nonce(counter), aad, plaintext
        )
        return self.session_id + struct.pack(">II", 0, counter) + ct_and_tag

    def _decrypt_raw(
        self, topic: str, envelope: bytes, *, expected_counter: int | None = None
    ) -> tuple[int, bytes]:
        if len(envelope) < 32:
            raise MdTsAuthError("MD-TS envelope shorter than 32 bytes")
        env_sid = envelope[:8]
        counter_hi, counter = struct.unpack(">II", envelope[8:16])
        if not hmac.compare_digest(env_sid, self.session_id):
            raise MdTsAuthError("session_id mismatch")
        if counter_hi != 0:
            raise MdTsAuthError("non-zero upper 32 bits in envelope counter")
        if counter > MAX_COUNTER:
            raise MdTsAuthError(f"counter exceeds maximum allowed value: {counter}")
        if expected_counter is not None and counter != expected_counter:
            raise MdTsAuthError(f"unexpected counter {counter}, expected {expected_counter}")

        peer_dir = ROLE_SERVER if self.role == ROLE_CLIENT else ROLE_CLIENT
        aad = build_zenoh_aad(
            direction=peer_dir,
            session_id=self.session_id,
            counter=counter,
            topic=topic,
        )
        pt = self._crypto.aes_256_gcm_decrypt(
            self._keys[peer_dir], _gcm_nonce(counter), aad, envelope[16:]
        )
        return counter, pt

    def _verify_confirm_plaintext(self, pt: bytes, expected_msg_type: int) -> None:
        if len(pt) != CONFIRM_PLAINTEXT_LEN:
            raise MdTsAuthError(f"invalid Confirm plaintext length: {len(pt)}")
        if pt[0] != PROTO_VERSION or pt[1] != CIPHER_SUITE or pt[2] != expected_msg_type:
            raise MdTsAuthError(f"unexpected Confirm header: {pt[:3].hex()}")
        key_id = pt[3:19]
        key_ver = struct.unpack(">I", pt[19:23])[0]
        thash = pt[23:55]
        if not hmac.compare_digest(key_id, self.key_id):
            raise MdTsAuthError("Confirm key_id mismatch")
        if key_ver != self.key_version:
            raise MdTsAuthError("Confirm key_version mismatch")
        if not hmac.compare_digest(thash, self.transcript_hash):
            raise MdTsAuthError("Confirm transcript_hash mismatch")

    def build_client_confirm(self) -> bytes:
        """Build encrypted 87-byte ClientConfirm envelope (counter 0, client role)."""
        with self._lock:
            if self.role != ROLE_CLIENT:
                raise MdTsError("build_client_confirm requires ROLE_CLIENT")
            if self._tx_counter != 0 or self._client_confirm_done:
                raise MdTsError("ClientConfirm already sent")
            pt = self._build_confirm_plaintext(MSG_CLIENT_CONFIRM)
            env = self._encrypt_raw(TOPIC_APP_SESSION, pt, counter=0)
            if len(env) != CONFIRM_ENVELOPE_LEN:
                raise MdTsError("internal error: unexpected ClientConfirm length")
            self._tx_counter = 1
            self._client_confirm_done = True
            return env

    def verify_client_confirm(self, envelope: bytes) -> None:
        """Verify encrypted 87-byte ClientConfirm envelope (counter 0, server role)."""
        with self._lock:
            if self.role != ROLE_SERVER:
                raise MdTsError("verify_client_confirm requires ROLE_SERVER")
            if self._client_confirm_done:
                raise MdTsAuthError("duplicate ClientConfirm")
            if len(envelope) != CONFIRM_ENVELOPE_LEN:
                raise MdTsAuthError(f"invalid ClientConfirm envelope length: {len(envelope)}")
            _, pt = self._decrypt_raw(TOPIC_APP_SESSION, envelope, expected_counter=0)
            self._verify_confirm_plaintext(pt, MSG_CLIENT_CONFIRM)
            self._client_confirm_done = True

    def build_server_confirm(self) -> bytes:
        """Build encrypted 87-byte ServerConfirm envelope (counter 0, server role)."""
        with self._lock:
            if self.role != ROLE_SERVER:
                raise MdTsError("build_server_confirm requires ROLE_SERVER")
            if not self._client_confirm_done:
                raise MdTsError("cannot send ServerConfirm before ClientConfirm is verified")
            if self._tx_counter != 0 or self._server_confirm_done:
                raise MdTsError("ServerConfirm already sent")
            pt = self._build_confirm_plaintext(MSG_SERVER_CONFIRM)
            env = self._encrypt_raw(TOPIC_DEV_SESSION, pt, counter=0)
            if len(env) != CONFIRM_ENVELOPE_LEN:
                raise MdTsError("internal error: unexpected ServerConfirm length")
            self._tx_counter = 1
            self._server_confirm_done = True
            return env

    def verify_server_confirm(self, envelope: bytes) -> None:
        """Verify encrypted 87-byte ServerConfirm envelope (counter 0, client role)."""
        with self._lock:
            if self.role != ROLE_CLIENT:
                raise MdTsError("verify_server_confirm requires ROLE_CLIENT")
            if not self._client_confirm_done:
                raise MdTsError("cannot verify ServerConfirm before ClientConfirm is sent")
            if self._server_confirm_done:
                raise MdTsAuthError("duplicate ServerConfirm")
            if len(envelope) != CONFIRM_ENVELOPE_LEN:
                raise MdTsAuthError(f"invalid ServerConfirm envelope length: {len(envelope)}")
            _, pt = self._decrypt_raw(TOPIC_DEV_SESSION, envelope, expected_counter=0)
            self._verify_confirm_plaintext(pt, MSG_SERVER_CONFIRM)
            self._server_confirm_done = True

    def encrypt_message(self, topic: str, plaintext: bytes) -> bytes:
        """Encrypt a Zenoh business payload (requires established session)."""
        with self._lock:
            if not (self._client_confirm_done and self._server_confirm_done):
                raise MdTsError("session handshake not yet established")
            if self._tx_counter > MAX_COUNTER:
                raise MdTsError("MD-TS transmit counter exhausted")
            counter = self._tx_counter
            env = self._encrypt_raw(topic, plaintext, counter=counter)
            self._tx_counter += 1
            return env

    def decrypt_message(self, topic: str, envelope: bytes) -> bytes:
        """Decrypt and replay-check a Zenoh business payload."""
        with self._lock:
            if not (self._client_confirm_done and self._server_confirm_done):
                raise MdTsError("session handshake not yet established")
            counter, pt = self._decrypt_raw(topic, envelope)
            self._replay.check_and_mark(counter)
            return pt


# ---------------------------------------------------------------------------
# Read-Only Common Protobuf Builders & Decoders (verified from md_videotrans)
# ---------------------------------------------------------------------------


def _wire_header(seq_num: int) -> bytes:
    return pb_varint_field(1, seq_num)


def _decode_wire_header(buf: bytes) -> dict[str, int]:
    out = {"seq_num": 0}
    for fnum, wtype, val in pb_parse_fields(buf):
        if fnum == 1 and wtype == 0:
            out["seq_num"] = int(val)
    return out


def _safe_ascii_or_hex(raw: bytes) -> str:
    trimmed = raw.rstrip(b"\x00")
    if trimmed and all(32 <= b < 127 for b in trimmed):
        return trimmed.decode("ascii")
    return raw.hex()


def _format_version_quad(raw: bytes) -> str:
    """Format fixed 4-byte [major, minor, patch, build] version arrays as AA.BB.CC.DD."""
    if len(raw) == 4:
        return f"{raw[0]:02d}.{raw[1]:02d}.{raw[2]:02d}.{raw[3]:02d}"
    return _safe_ascii_or_hex(raw)


def default_slot_for_partition(name: str) -> int:
    """Return default md_sys partition slot (1=A for A/B partitions, 0=NONE for singletons)."""
    return 1 if name in AB_PARTITIONS else 0


def encode_get_version_req(seq_num: int) -> bytes:
    return pb_bytes_field(1, _wire_header(seq_num)) + pb_bytes_field(2, b"")


def decode_get_version_rsp(buf: bytes) -> dict[str, Any]:
    header: dict[str, int] = {"seq_num": 0}
    data: dict[str, Any] = {}
    for fnum, wtype, val in pb_parse_fields(buf):
        if fnum == 1 and wtype == 2:
            header = _decode_wire_header(val)
        elif fnum == 2 and wtype == 2:
            for df, dw, dv in pb_parse_fields(val):
                if df == 1 and dw == 0:
                    data["ret_code"] = dv
                elif df == 2 and dw == 0:
                    data["major_version"] = dv
                elif df == 3 and dw == 0:
                    data["minor_version"] = dv
                elif df == 4 and dw == 2:
                    data["hardware_version"] = _safe_ascii_or_hex(dv)
                    data["hardware_version_hex"] = dv.hex()
                elif df == 5 and dw == 2:
                    data["loader_version"] = _format_version_quad(dv)
                    data["loader_version_hex"] = dv.hex()
                elif df == 6 and dw == 2:
                    data["firmware_version"] = _format_version_quad(dv)
                    data["firmware_version_hex"] = dv.hex()
                elif df == 7 and dw == 0:
                    data["is_mass_product"] = dv
    return {"header": header, "data": data}


def encode_get_crypto_info_req(seq_num: int) -> bytes:
    return pb_bytes_field(1, _wire_header(seq_num)) + pb_bytes_field(2, b"")


def decode_get_crypto_info_rsp(buf: bytes) -> dict[str, Any]:
    header: dict[str, int] = {"seq_num": 0}
    data: dict[str, Any] = {}
    for fnum, wtype, val in pb_parse_fields(buf):
        if fnum == 1 and wtype == 2:
            header = _decode_wire_header(val)
        elif fnum == 2 and wtype == 2:
            for df, dw, dv in pb_parse_fields(val):
                if df == 1 and dw == 0:
                    data["ret_code"] = dv
                elif df == 2 and dw == 0:
                    data["cmd_version"] = dv
                elif df == 3 and dw == 0:
                    data["is_encrypted"] = dv
                elif df == 4 and dw == 2:
                    data["batch_id"] = _safe_ascii_or_hex(dv)
                elif df == 5 and dw == 2:
                    data["reserved_hex"] = dv.hex()
    return {"header": header, "data": data}


def encode_get_partition_size_req(seq_num: int, name: str, slot: int | None = None) -> bytes:
    """Encode CommonGetPartitionSizeReq matching md_videotrans 0x6369ac strict checks:
    field 1: exact 32-byte NUL-padded ASCII name
    field 2: required present uint8 slot (0=NONE, 1=A, 2=B)
    field 3: exact 3-byte zero reserved buffer
    """
    if not _PRINTABLE_ASCII_RE.match(name):
        raise MdTsError("partition name must be 1..31 printable ASCII characters")
    resolved_slot = default_slot_for_partition(name) if slot is None else slot
    if not isinstance(resolved_slot, int) or isinstance(resolved_slot, bool) or not (0 <= resolved_slot <= 255):
        raise MdTsError("slot must be uint8 (0..255)")
    padded_name = name.encode("ascii").ljust(PARTITION_NAME_WIRE_LEN, b"\x00")
    inner = (
        pb_bytes_field(1, padded_name)
        + pb_varint_field(2, resolved_slot)
        + pb_bytes_field(3, PARTITION_RESERVED_WIRE)
    )
    return pb_bytes_field(1, _wire_header(seq_num)) + pb_bytes_field(2, inner)


def decode_get_partition_size_rsp(buf: bytes) -> dict[str, Any]:
    header: dict[str, int] = {"seq_num": 0}
    data: dict[str, Any] = {}
    for fnum, wtype, val in pb_parse_fields(buf):
        if fnum == 1 and wtype == 2:
            header = _decode_wire_header(val)
        elif fnum == 2 and wtype == 2:
            for df, dw, dv in pb_parse_fields(val):
                if df == 1 and dw == 0:
                    data["ret_code"] = dv
                elif df == 2 and dw == 0:
                    data["cmd_version"] = dv
                elif df == 3 and dw == 0:
                    data["part_type"] = dv
                elif df == 4 and dw == 0:
                    data["slot"] = dv
                elif df == 5 and dw == 0:
                    data["size_bytes"] = dv
    return {"header": header, "data": data}


def encode_get_module_version_req(
    seq_num: int, sender: int | None = None, receiver: int | None = None
) -> bytes:
    inner = b""
    if sender is not None:
        if not (0 <= sender <= 0xFFFFFFFF):
            raise MdTsError("sender must be uint32")
        inner += pb_varint_field(1, sender)
    if receiver is not None:
        if not (0 <= receiver <= 0xFFFFFFFF):
            raise MdTsError("receiver must be uint32")
        inner += pb_varint_field(2, receiver)
    return pb_bytes_field(1, _wire_header(seq_num)) + pb_bytes_field(2, inner)


def decode_get_module_version_rsp(buf: bytes) -> dict[str, Any]:
    header: dict[str, int] = {"seq_num": 0}
    data: dict[str, Any] = {}
    for fnum, wtype, val in pb_parse_fields(buf):
        if fnum == 1 and wtype == 2:
            header = _decode_wire_header(val)
        elif fnum == 2 and wtype == 2:
            for df, dw, dv in pb_parse_fields(val):
                if df == 1 and dw == 0:
                    data["ret_code"] = dv
                elif df == 2 and dw == 0:
                    data["sender"] = dv
                elif df == 3 and dw == 0:
                    data["receiver"] = dv
                elif df == 4 and dw == 0:
                    data["major_version"] = dv
                elif df == 5 and dw == 0:
                    data["minor_version"] = dv
                elif df == 6 and dw == 2:
                    data["hardware_version"] = _safe_ascii_or_hex(dv)
                elif df == 7 and dw == 2:
                    data["loader_version"] = _format_version_quad(dv)
                    data["loader_version_hex"] = dv.hex()
                elif df == 8 and dw == 2:
                    data["firmware_version"] = _format_version_quad(dv)
                    data["firmware_version_hex"] = dv.hex()
                elif df == 9 and dw == 0:
                    data["is_mass_product"] = dv
    return {"header": header, "data": data}


# ---------------------------------------------------------------------------
# Transport Abstraction (Real eclipse-zenoh + Offline In-Process Loopback)
# ---------------------------------------------------------------------------


class PubSubTransport(Protocol):
    def subscribe(self, key_expr: str, callback: Callable[[str, bytes], None]) -> Any: ...
    def publish(self, topic: str, payload: bytes) -> None: ...
    def close(self) -> None: ...


class ZenohTransport:
    """Real eclipse-zenoh transport (connects to beni_bridge.py tcp/127.0.0.1:7448)."""

    def __init__(self, endpoint: str, mode: str = "client") -> None:
        try:
            import zenoh  # type: ignore
        except ImportError as exc:
            raise MdTsError(
                "eclipse-zenoh is not installed in this Python interpreter "
                "(try ~/.cache/beni-lab/tools-venv/bin/python3)"
            ) from exc
        self._zenoh = zenoh
        try:
            conf = zenoh.Config()
            conf.insert_json5("mode", json.dumps(mode))
            conf.insert_json5("connect/endpoints", json.dumps([endpoint]))
            conf.insert_json5("scouting/multicast/enabled", "false")
            if mode == "peer":
                conf.insert_json5("listen/endpoints", "[]")
            self._session = zenoh.open(conf)
        except Exception as exc:
            raise MdTsError(f"failed to open Zenoh session to {endpoint}: {exc}") from exc
        self._subs: list[Any] = []
        self._encoding = zenoh.Encoding("application/protobuf")

    def subscribe(self, key_expr: str, callback: Callable[[str, bytes], None]) -> Any:
        def _cb(sample: Any) -> None:
            callback(str(sample.key_expr), sample.payload.to_bytes())

        try:
            sub = self._session.declare_subscriber(key_expr, _cb)
        except Exception as exc:
            raise MdTsError(f"failed to subscribe to {key_expr}: {exc}") from exc
        self._subs.append(sub)
        return sub

    def publish(self, topic: str, payload: bytes) -> None:
        try:
            self._session.put(topic, payload, encoding=self._encoding)
        except Exception as exc:
            raise MdTsError(f"failed to publish to {topic}: {exc}") from exc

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


class LoopbackBus:
    """Thread-safe in-process pub/sub bus for offline self-tests."""

    def __init__(self) -> None:
        self._subs: list[tuple[str, Callable[[str, bytes], None]]] = []
        self._lock = threading.Lock()

    @staticmethod
    def _matches(pattern: str, topic: str) -> bool:
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            return topic == prefix or topic.startswith(prefix + "/")
        return pattern == topic

    def subscribe(self, key_expr: str, callback: Callable[[str, bytes], None]) -> Any:
        entry = (key_expr, callback)
        with self._lock:
            self._subs.append(entry)
        return entry

    def publish(self, topic: str, payload: bytes) -> None:
        with self._lock:
            targets = [cb for pat, cb in self._subs if self._matches(pat, topic)]
        for cb in targets:
            cb(topic, payload)

    def close(self) -> None:
        with self._lock:
            self._subs.clear()


# ---------------------------------------------------------------------------
# High-Level Read-Only Beni E2E Client
# ---------------------------------------------------------------------------


def _put_bounded(q: queue.Queue[bytes], item: bytes) -> None:
    """Enqueue into a bounded queue, dropping oldest on overflow."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class BeniE2eClient:
    """MD-TS E2E client exposing strictly read-only Beni queries."""

    def __init__(
        self,
        transport: PubSubTransport,
        key_material: E2eKeyMaterial,
        *,
        crypto: _CryptoBackend | None = None,
        timeout: float = 5.0,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise MdTsError("timeout must be a finite positive number")
        self._transport = transport
        self._crypto = crypto or get_crypto_backend()
        self._key = key_material.validated(self._crypto)
        self._timeout = timeout
        self._session: MdTsSession | None = None
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._session_rx: queue.Queue[bytes] = queue.Queue(maxsize=MAX_QUEUE_ITEMS)
        self._pending_rpcs: dict[str, list[queue.Queue[bytes]]] = {}
        self._listeners: list[Callable[[str, bytes], None]] = []
        self._q_lock = threading.Lock()
        self._transport.subscribe("device/**", self._on_device_sample)

    @property
    def session(self) -> MdTsSession | None:
        with self._q_lock:
            return self._session

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def add_listener(self, cb: Callable[[str, bytes], None]) -> None:
        with self._q_lock:
            self._listeners.append(cb)

    def remove_listener(self, cb: Callable[[str, bytes], None]) -> None:
        with self._q_lock:
            try:
                self._listeners.remove(cb)
            except ValueError:
                pass

    def _on_device_sample(self, topic: str, wire_payload: bytes) -> None:
        if topic == TOPIC_DEV_SESSION:
            _put_bounded(self._session_rx, wire_payload)
            return
        with self._q_lock:
            sess = self._session
        if sess is None or not sess.established:
            return
        try:
            env = unwrap_zenoh_encrypted(wire_payload)
            plaintext = sess.decrypt_message(topic, env)
        except MdTsError:
            return
        with self._q_lock:
            rpc_queues = list(self._pending_rpcs.get(topic, ()))
            listeners = list(self._listeners)
        for q in rpc_queues:
            _put_bounded(q, plaintext)
        for cb in listeners:
            try:
                cb(topic, plaintext)
            except Exception:
                pass

    def handshake(self, *, rand_c: bytes | None = None) -> MdTsSession:
        """Execute full 4-message MD-TS Zenoh handshake (ClientHello -> ServerConfirm)."""
        client_rand = rand_c if rand_c is not None else os.urandom(32)
        if len(client_rand) != 32:
            raise MdTsError("rand_c must be 32 bytes")

        # Invalidate any prior session before starting a new handshake
        with self._q_lock:
            self._session = None

        # Drain any stale session messages
        while True:
            try:
                self._session_rx.get_nowait()
            except queue.Empty:
                break

        # 1. Send ClientHello (0x04) wrapped in field 5 (0x2a)
        hello_raw = build_client_hello(self._key.key_id, self._key.key_version, client_rand)
        self._transport.publish(TOPIC_APP_SESSION, wrap_zenoh_handshake(hello_raw))

        # 2. Wait for ServerHello (0x05) wrapped in field 5 (0x2a)
        deadline = time.monotonic() + self._timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise MdTsTimeoutError("timed out waiting for MD-TS ServerHello")
            try:
                msg = self._session_rx.get(timeout=rem)
            except queue.Empty as exc:
                raise MdTsTimeoutError("timed out waiting for MD-TS ServerHello") from exc
            try:
                sh_raw = unwrap_zenoh_handshake(msg)
                sh_kid, sh_kver, rand_s, session_id = parse_server_hello(sh_raw)
            except MdTsError:
                continue
            if not hmac.compare_digest(sh_kid, self._key.key_id) or sh_kver != self._key.key_version:
                continue
            break

        sess = MdTsSession(
            local_priv=self._key.private_key,
            peer_pub=self._key.device_public_key,
            key_id=self._key.key_id,
            key_version=self._key.key_version,
            role=ROLE_CLIENT,
            rand_c=client_rand,
            rand_s=rand_s,
            session_id=session_id,
            crypto=self._crypto,
        )

        # Install session object early so post-confirm business frames are accepted
        # immediately once verify_server_confirm flips `established` to True.
        with self._q_lock:
            self._session = sess

        try:
            # 3. Send encrypted ClientConfirm (0x06, counter 0) wrapped in field 3=1 + field 4
            cc_env = sess.build_client_confirm()
            self._transport.publish(TOPIC_APP_SESSION, wrap_zenoh_encrypted(cc_env))

            # 4. Wait for encrypted ServerConfirm (0x07, counter 0) wrapped in field 3=1 + field 4
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise MdTsTimeoutError("timed out waiting for MD-TS ServerConfirm")
                try:
                    msg = self._session_rx.get(timeout=rem)
                except queue.Empty as exc:
                    raise MdTsTimeoutError("timed out waiting for MD-TS ServerConfirm") from exc
                try:
                    sc_env = unwrap_zenoh_encrypted(msg)
                except MdTsError:
                    continue
                # Ignore stale/other-session envelopes before authenticating ours
                if len(sc_env) < 8 or not hmac.compare_digest(sc_env[:8], sess.session_id):
                    continue
                sess.verify_server_confirm(sc_env)
                break
        except Exception:
            with self._q_lock:
                if self._session is sess:
                    self._session = None
            raise

        return sess

    def _rpc(
        self,
        req_topic: str,
        rsp_topic: str,
        req_payload: bytes,
        decoder: Callable[[bytes], dict[str, Any]],
        expected_seq: int,
    ) -> dict[str, Any]:
        with self._q_lock:
            sess = self._session
        if sess is None or not sess.established:
            raise MdTsError("call handshake() before issuing queries")

        q: queue.Queue[bytes] = queue.Queue(maxsize=MAX_QUEUE_ITEMS)
        with self._q_lock:
            self._pending_rpcs.setdefault(rsp_topic, []).append(q)

        try:
            env = sess.encrypt_message(req_topic, req_payload)
            self._transport.publish(req_topic, wrap_zenoh_encrypted(env))

            deadline = time.monotonic() + self._timeout
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise MdTsTimeoutError(f"timed out waiting for {rsp_topic} (seq={expected_seq})")
                try:
                    raw_rsp = q.get(timeout=rem)
                except queue.Empty as exc:
                    raise MdTsTimeoutError(
                        f"timed out waiting for {rsp_topic} (seq={expected_seq})"
                    ) from exc
                try:
                    decoded = decoder(raw_rsp)
                except MdTsError:
                    continue
                rsp_seq = decoded.get("header", {}).get("seq_num")
                if rsp_seq == expected_seq:
                    return decoded
        finally:
            with self._q_lock:
                qlist = self._pending_rpcs.get(rsp_topic)
                if qlist is not None:
                    try:
                        qlist.remove(q)
                    except ValueError:
                        pass
                    if not qlist:
                        del self._pending_rpcs[rsp_topic]

    def get_version(self) -> dict[str, Any]:
        seq = self._next_seq()
        return self._rpc(
            TOPIC_GET_VERSION_REQ,
            TOPIC_GET_VERSION_RSP,
            encode_get_version_req(seq),
            decode_get_version_rsp,
            seq,
        )

    def get_crypto_info(self) -> dict[str, Any]:
        seq = self._next_seq()
        return self._rpc(
            TOPIC_GET_CRYPTO_INFO_REQ,
            TOPIC_GET_CRYPTO_INFO_RSP,
            encode_get_crypto_info_req(seq),
            decode_get_crypto_info_rsp,
            seq,
        )

    def get_partition_size(self, name: str, slot: int | None = None) -> dict[str, Any]:
        seq = self._next_seq()
        return self._rpc(
            TOPIC_GET_PARTITION_SIZE_REQ,
            TOPIC_GET_PARTITION_SIZE_RSP,
            encode_get_partition_size_req(seq, name, slot),
            decode_get_partition_size_rsp,
            seq,
        )

    def get_module_version(
        self, sender: int | None = None, receiver: int | None = None
    ) -> dict[str, Any]:
        seq = self._next_seq()
        return self._rpc(
            TOPIC_GET_MODULE_VERSION_REQ,
            TOPIC_GET_MODULE_VERSION_RSP,
            encode_get_module_version_req(seq, sender, receiver),
            decode_get_module_version_rsp,
            seq,
        )

    def close(self) -> None:
        self._transport.close()


# ---------------------------------------------------------------------------
# Built-In Offline Loopback Self-Test (Simulated Robot Responder)
# ---------------------------------------------------------------------------


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise MdTsError(f"selftest assertion failed: {msg}")


def _run_selftest(crypto_pref: str) -> dict[str, Any]:
    crypto = get_crypto_backend(crypto_pref)
    client_priv = hashlib.sha256(b"beni-selftest-client-priv").digest()
    device_priv = hashlib.sha256(b"beni-selftest-device-priv").digest()
    client_pub = crypto.x25519_public_from_private(client_priv)
    device_pub = crypto.x25519_public_from_private(device_priv)
    key_id = hashlib.sha256(b"beni-selftest-key-id").digest()[:16]
    key_version = 1

    bus = LoopbackBus()
    server_state: dict[str, Any] = {"session": None}

    def on_app_msg(topic: str, wire_payload: bytes) -> None:
        if topic == TOPIC_APP_SESSION:
            if server_state["session"] is None:
                ch_raw = unwrap_zenoh_handshake(wire_payload)
                kid, kver, rand_c = parse_client_hello(ch_raw)
                _require(kid == key_id and kver == key_version, "ClientHello key_id/version")
                rand_s = os.urandom(32)
                sid = os.urandom(8)
                while sid == b"\x00" * 8:
                    sid = os.urandom(8)
                server_state["session"] = MdTsSession(
                    local_priv=device_priv,
                    peer_pub=client_pub,
                    key_id=kid,
                    key_version=kver,
                    role=ROLE_SERVER,
                    rand_c=rand_c,
                    rand_s=rand_s,
                    session_id=sid,
                    crypto=crypto,
                )
                sh_raw = build_server_hello(kid, kver, rand_s, sid)
                bus.publish(TOPIC_DEV_SESSION, wrap_zenoh_handshake(sh_raw))
            else:
                sess: MdTsSession = server_state["session"]
                env = unwrap_zenoh_encrypted(wire_payload)
                sess.verify_client_confirm(env)
                sc_env = sess.build_server_confirm()
                bus.publish(TOPIC_DEV_SESSION, wrap_zenoh_encrypted(sc_env))
            return

        sess = server_state["session"]
        _require(sess is not None and sess.established, "server session must be established")
        pt = sess.decrypt_message(topic, unwrap_zenoh_encrypted(wire_payload))
        req_fields = dict((f, v) for f, _, v in pb_parse_fields(pt))
        seq = _decode_wire_header(req_fields.get(1, b""))["seq_num"]

        if topic == TOPIC_GET_VERSION_REQ:
            rsp_data = (
                pb_varint_field(1, 0)
                + pb_varint_field(2, 1)
                + pb_varint_field(3, 0)
                + pb_bytes_field(4, b"0x3001".ljust(16, b"\x00"))
                + pb_bytes_field(5, bytes([0, 0, 0, 0]))
                + pb_bytes_field(6, bytes([26, 10, 28, 4]))
                + pb_varint_field(7, 0)
            )
            rsp = pb_bytes_field(1, _wire_header(seq)) + pb_bytes_field(2, rsp_data)
            bus.publish(
                TOPIC_GET_VERSION_RSP,
                wrap_zenoh_encrypted(sess.encrypt_message(TOPIC_GET_VERSION_RSP, rsp)),
            )
        elif topic == TOPIC_GET_CRYPTO_INFO_REQ:
            rsp_data = (
                pb_varint_field(1, 0)
                + pb_varint_field(2, 2)
                + pb_varint_field(3, 1)
                + pb_bytes_field(4, b"lz100-PRE-20260601-001")
            )
            rsp = pb_bytes_field(1, _wire_header(seq)) + pb_bytes_field(2, rsp_data)
            bus.publish(
                TOPIC_GET_CRYPTO_INFO_RSP,
                wrap_zenoh_encrypted(sess.encrypt_message(TOPIC_GET_CRYPTO_INFO_RSP, rsp)),
            )
        elif topic == TOPIC_GET_PARTITION_SIZE_REQ:
            inner_fields = dict((f, v) for f, _, v in pb_parse_fields(req_fields.get(2, b"")))
            _require(
                isinstance(inner_fields.get(1), bytes) and len(inner_fields[1]) == 32,
                "get_partition_size_req name must be 32 bytes",
            )
            _require(
                isinstance(inner_fields.get(2), int) and 0 <= inner_fields[2] <= 255,
                "get_partition_size_req slot must be present uint8",
            )
            _require(
                inner_fields.get(3) == b"\x00\x00\x00",
                "get_partition_size_req reserved must be 3 zero bytes",
            )
            rsp_data = (
                pb_varint_field(1, 0)
                + pb_varint_field(2, 1)
                + pb_varint_field(3, 1)
                + pb_varint_field(4, inner_fields[2])
                + pb_varint_field(5, 1073741824)
            )
            rsp = pb_bytes_field(1, _wire_header(seq)) + pb_bytes_field(2, rsp_data)
            bus.publish(
                TOPIC_GET_PARTITION_SIZE_RSP,
                wrap_zenoh_encrypted(sess.encrypt_message(TOPIC_GET_PARTITION_SIZE_RSP, rsp)),
            )
        elif topic == TOPIC_GET_MODULE_VERSION_REQ:
            rsp_data = (
                pb_varint_field(1, 0)
                + pb_varint_field(2, 0)
                + pb_varint_field(3, 7)
                + pb_bytes_field(7, bytes([0, 0, 0, 1]))
                + pb_bytes_field(8, bytes([26, 10, 19, 52]))
            )
            rsp = pb_bytes_field(1, _wire_header(seq)) + pb_bytes_field(2, rsp_data)
            bus.publish(
                TOPIC_GET_MODULE_VERSION_RSP,
                wrap_zenoh_encrypted(sess.encrypt_message(TOPIC_GET_MODULE_VERSION_RSP, rsp)),
            )

    bus.subscribe("app/**", on_app_msg)
    km = E2eKeyMaterial(
        key_id=key_id,
        key_version=key_version,
        private_key=client_priv,
        device_public_key=device_pub,
        public_key=client_pub,
        device_sn="SELFTEST-BENI",
    )
    client = BeniE2eClient(bus, km, crypto=crypto, timeout=2.0)
    try:
        sess = client.handshake()
        ver = client.get_version()
        cinfo = client.get_crypto_info()
        psize = client.get_partition_size("mondo")
        mver = client.get_module_version(sender=0, receiver=7)
        _require(ver["data"].get("firmware_version") == "26.10.28.04", "firmware_version mismatch")
        _require(ver["data"].get("loader_version") == "00.00.00.00", "loader_version mismatch")
        _require(cinfo["data"].get("is_encrypted") == 1, "is_encrypted mismatch")
        _require(cinfo["data"].get("batch_id") == "lz100-PRE-20260601-001", "batch_id mismatch")
        _require(psize["data"].get("slot") == 1, "default A/B slot mismatch")
        _require(psize["data"].get("size_bytes") == 1073741824, "size_bytes mismatch")
        _require(mver["data"].get("firmware_version") == "26.10.19.52", "module_version mismatch")
        return {
            "status": "ok",
            "crypto_backend": crypto.name,
            "session_id": sess.session_id.hex(),
            "version": ver["data"],
            "crypto_info": cinfo["data"],
            "partition_size": psize["data"],
            "module_version": mver["data"],
        }
    finally:
        client.close()


# ---------------------------------------------------------------------------
# CLI Argument Validators & Entry Point
# ---------------------------------------------------------------------------


def _finite_positive_float(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite positive number, got {raw!r}")
    return v


def _finite_nonneg_float(raw: str) -> float:
    try:
        v = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"must be a finite non-negative number, got {raw!r}")
    return v


def _uint32_arg(raw: str) -> int:
    try:
        v = int(raw, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if not (0 <= v <= 0xFFFFFFFF):
        raise argparse.ArgumentTypeError(f"must be uint32 (0..4294967295), got {v}")
    return v


def _uint8_arg(raw: str) -> int:
    try:
        v = int(raw, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if not (0 <= v <= 255):
        raise argparse.ArgumentTypeError(f"must be uint8 (0..255), got {v}")
    return v


def _ascii_partition_name(raw: str) -> str:
    if not _PRINTABLE_ASCII_RE.match(raw):
        raise argparse.ArgumentTypeError(
            "partition name must be 1..31 printable ASCII characters"
        )
    return raw


def _load_telemetry_module() -> Any | None:
    """Load sibling tools/beni_telemetry.py safely even under python3 -I."""
    import importlib.util

    telem_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beni_telemetry.py")
    if not os.path.isfile(telem_path):
        return None
    spec = importlib.util.spec_from_file_location("beni_telemetry", telem_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["beni_telemetry"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop("beni_telemetry", None)
        return None
    return mod


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="beni_e2e_client.py",
        description=(
            "Read-only MD-TS E2E Zenoh client for Mondo Beni. "
            "Note: completing the handshake on app/security/session establishes a new "
            "session on the robot and will displace an active Mondo app session."
        ),
        allow_abbrev=False,
    )
    ap.add_argument(
        "--connect",
        default="tcp/127.0.0.1:7448",
        help="Zenoh endpoint (default: tcp/127.0.0.1:7448 via beni_bridge.py)",
    )
    ap.add_argument(
        "--mode",
        choices=("client", "peer"),
        default="client",
        help="Zenoh session mode (default: client)",
    )
    ap.add_argument(
        "--key-file",
        help="Path to 0600 JSON file containing E2eKeyMaterial (keyId, privateKey, devicePublicKey)",
    )
    ap.add_argument(
        "--crypto-backend",
        choices=("auto", "cryptography", "openssl"),
        default="auto",
        help="Crypto backend selection (default: auto)",
    )
    ap.add_argument(
        "--timeout",
        type=_finite_positive_float,
        default=5.0,
        help="Handshake and RPC timeout in seconds (default: 5.0)",
    )
    ap.add_argument(
        "--settle-seconds",
        type=_finite_nonneg_float,
        default=2.0,
        help="Initial Zenoh declaration settle delay before handshake (default: 2.0)",
    )

    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Run offline client<->server MD-TS loopback test")

    p_info = sub.add_parser(
        "info",
        help="Run read-only pre-flight queries (version, crypto_info, partition sizes)",
    )
    p_info.add_argument(
        "--partitions",
        nargs="+",
        type=_ascii_partition_name,
        default=["mondo", "system", "boot", "private"],
        help="Partition names to query (default: mondo system boot private)",
    )

    sub.add_parser("get-version", help="Query common/get_version_req")
    sub.add_parser("get-crypto-info", help="Query common/get_crypto_info_req")

    p_part = sub.add_parser("get-partition-size", help="Query common/get_partition_size_req")
    p_part.add_argument(
        "name",
        type=_ascii_partition_name,
        help="Partition name (e.g. mondo, system, private)",
    )
    p_part.add_argument(
        "--slot",
        type=_uint8_arg,
        default=None,
        help="Optional slot index (0=NONE, 1=A, 2=B; auto-selected by partition type if omitted)",
    )

    p_mod = sub.add_parser("get-module-version", help="Query common/get_module_version_req")
    p_mod.add_argument("--sender", type=_uint32_arg, default=None, help="Optional sender module ID")
    p_mod.add_argument("--receiver", type=_uint32_arg, default=None, help="Optional receiver module ID")

    p_listen = sub.add_parser(
        "listen", help="Complete handshake and print decrypted device/** telemetry"
    )
    p_listen.add_argument(
        "--duration",
        type=_finite_nonneg_float,
        default=10.0,
        help="Seconds to listen (default: 10.0)",
    )
    fmt_group = p_listen.add_mutually_exclusive_group()
    fmt_group.add_argument(
        "--summary",
        action="store_true",
        help="Print compact one-line decoded summaries using beni_telemetry.py",
    )
    fmt_group.add_argument(
        "--raw",
        action="store_true",
        help="Print raw hex prefixes instead of decoded telemetry objects",
    )
    p_listen.add_argument(
        "--limit-per-topic",
        type=_uint32_arg,
        default=3,
        help="Maximum lines printed per topic (0 = unlimited, default: 3)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        res = _run_selftest(args.crypto_backend)
        print(json.dumps(res, indent=2))
        return 0

    if not args.key_file:
        ap.error("--key-file is required for live commands")

    crypto = get_crypto_backend(args.crypto_backend)
    km = E2eKeyMaterial.from_json_file(args.key_file, crypto)
    transport = ZenohTransport(args.connect, mode=args.mode)
    client: BeniE2eClient | None = None
    try:
        client = BeniE2eClient(transport, km, crypto=crypto, timeout=args.timeout)
        if args.settle_seconds > 0:
            time.sleep(args.settle_seconds)
        sess = client.handshake()

        if args.cmd == "get-version":
            out = client.get_version()
        elif args.cmd == "get-crypto-info":
            out = client.get_crypto_info()
        elif args.cmd == "get-partition-size":
            out = client.get_partition_size(args.name, slot=args.slot)
        elif args.cmd == "get-module-version":
            out = client.get_module_version(sender=args.sender, receiver=args.receiver)
        elif args.cmd == "info":
            partitions: dict[str, Any] = {}
            for pname in args.partitions:
                try:
                    partitions[pname] = client.get_partition_size(pname)["data"]
                except MdTsError as exc:
                    partitions[pname] = {"error": str(exc)}
            out = {
                "session_id": sess.session_id.hex(),
                "crypto_backend": crypto.name,
                "version": client.get_version()["data"],
                "crypto_info": client.get_crypto_info()["data"],
                "partitions": partitions,
            }
        elif args.cmd == "listen":
            counts: dict[str, int] = {}
            counts_lock = threading.Lock()
            telem_mod = None if args.raw else _load_telemetry_module()
            limit = args.limit_per_topic

            def _on_msg(topic: str, pt: bytes) -> None:
                with counts_lock:
                    n = counts.get(topic, 0) + 1
                    counts[topic] = n
                if limit != 0 and n > limit:
                    return
                if telem_mod is not None:
                    try:
                        decoded = telem_mod.decode_telemetry(topic, pt)
                    except Exception as exc:
                        print(
                            json.dumps({"topic": topic, "len": len(pt), "decode_error": str(exc)}),
                            flush=True,
                        )
                        return
                    if decoded is not None:
                        if args.summary:
                            print(
                                f"{topic}: {telem_mod.format_summary(topic, decoded)}",
                                flush=True,
                            )
                        else:
                            print(
                                json.dumps(
                                    {"topic": topic, "len": len(pt), "decoded": decoded},
                                    allow_nan=False,
                                ),
                                flush=True,
                            )
                        return
                print(
                    json.dumps({"topic": topic, "len": len(pt), "prefix_hex": pt[:32].hex()}),
                    flush=True,
                )

            client.add_listener(_on_msg)
            try:
                time.sleep(args.duration)
            finally:
                client.remove_listener(_on_msg)
            with counts_lock:
                counts_copy = dict(counts)
            out = {"session_id": sess.session_id.hex(), "topic_counts": counts_copy}
        else:
            raise MdTsError(f"unknown command: {args.cmd}")

        print(json.dumps(out, indent=2))
        return 0
    finally:
        if client is not None:
            client.close()
        else:
            transport.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (MdTsError, ValueError, UnicodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
