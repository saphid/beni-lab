#!/usr/bin/env python3
"""Download the latest official Mondo Beni firmware package using the owner's own account.

Contract reconstructed from open_ineb (github.com/k5njm/open_ineb, rev 096c8ea),
tools/fetch_ota.py + docs/ota_api.md, cross-checked against lab evidence for the
US host. Full contract table (confirmed vs inferred):
~/.local/share/beni-lab/analysis/download-path/DRAFT-download-path.md

Pure Python standard library (no third-party packages).
Never prints tokens, passwords, verification codes, oss paths, or signed URLs.
"""

import argparse
import base64
import binascii
import getpass
import hashlib
import http.client
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


REGIONS = {
    "us": "https://us-api.mondorobotics.com",
    "global": "https://global-api.mondorobotics.com",
}

APP_HEADERS = {
    "X-App-Package": "com.mondorobotics.mondo.app",
    "X-App-Version": "1.0.85",
    "X-App-Build-Id": "1000085",
}

LATEST_ROUTE = "/app/v1/files/package/latest"
LIST_ROUTE = "/app/v1/files/package/list"
DOWNLOAD_URL_ROUTE = "/app/v1/files/getDownloadUrl"

FILE_TYPE_FIRMWARE = 1
API_TIMEOUT = 30
DOWNLOAD_TIMEOUT = 60
DOWNLOAD_ATTEMPTS = 3

# DER-encoded OID 1.2.840.113549.1.1.1 (rsaEncryption)
_RSA_ENCRYPTION_OID = bytes.fromhex("2a864886f70d010101")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_NETWORK_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    OSError,
)


class UserError(Exception):
    pass


class SessionExpired(Exception):
    pass


def validate_url(url, allowed_schemes, label):
    if not isinstance(url, str) or not url.strip():
        raise UserError(f"{label} must be a non-empty URL")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise UserError(f"{label} contains invalid whitespace or control characters")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in allowed_schemes or not parsed.netloc:
        schemes = "/".join(sorted(allowed_schemes))
        raise UserError(f"{label} must use {schemes} with a host")
    return url


def _sanitize_error_msg(msg, secrets_to_redact=()):
    if msg is None:
        return None
    text = str(msg)
    for secret in secrets_to_redact:
        if not secret:
            continue
        secret_str = str(secret)
        text = text.replace(secret_str, "<redacted>")
        quoted = urllib.parse.quote(secret_str, safe="")
        if quoted and quoted != secret_str:
            text = text.replace(quoted, "<redacted>")
    text = _URL_RE.sub("<redacted-url>", text)
    return text


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_schemes, strip_headers_cross_host=()):
        super().__init__()
        self._allowed_schemes = tuple(s.lower() for s in allowed_schemes)
        self._strip_headers = {h.lower() for h in strip_headers_cross_host}

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed_old = urllib.parse.urlsplit(req.full_url)
        parsed_new = urllib.parse.urlsplit(newurl)
        if parsed_old.scheme.lower() == "https" and parsed_new.scheme.lower() != "https":
            raise UserError("refusing redirect downgrade from HTTPS")
        if parsed_new.scheme.lower() not in self._allowed_schemes or not parsed_new.netloc:
            raise UserError("redirected to a disallowed URL scheme")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if (
            parsed_new.netloc.lower() != parsed_old.netloc.lower()
            or parsed_new.scheme.lower() != parsed_old.scheme.lower()
        ):
            for key in list(new_req.headers.keys()):
                if key.lower() in self._strip_headers:
                    del new_req.headers[key]
            for key in list(new_req.unredirected_hdrs.keys()):
                if key.lower() in self._strip_headers:
                    del new_req.unredirected_hdrs[key]
        return new_req


def _unwrap(body):
    if not isinstance(body, dict):
        return None, None, None
    code = body.get("code")
    msg = body.get("msg") or body.get("message")
    data = body.get("data")
    base = body.get("base")
    if isinstance(base, dict):
        if code is None:
            code = base.get("code")
        if msg is None:
            msg = base.get("msg") or base.get("message")
    return code, msg, data


def _der_read(data, offset):
    if offset < 0 or offset + 2 > len(data):
        raise UserError("RSA public key: truncated DER element")
    tag = data[offset]
    length_byte = data[offset + 1]
    offset += 2
    if length_byte & 0x80:
        count = length_byte & 0x7F
        if count == 0:
            raise UserError("RSA public key: indefinite DER length is not supported")
        if count > 4 or offset + count > len(data):
            raise UserError("RSA public key: invalid DER length")
        length = int.from_bytes(data[offset:offset + count], "big")
        offset += count
    else:
        length = length_byte
    if offset + length > len(data):
        raise UserError("RSA public key: truncated DER value")
    return tag, data[offset:offset + length], offset + length


def _parse_der_positive_int(raw):
    if not raw or (raw[0] & 0x80):
        raise UserError("RSA public key: invalid ASN.1 integer")
    return int.from_bytes(raw, "big")


def parse_rsa_public_key_pem(pem):
    """Strict DER parse of an RSA public key (SPKI-wrapped or bare PKCS#1) -> (n, e)."""
    if not isinstance(pem, str) or not pem.strip():
        raise UserError("RSA public key: empty or non-string PEM")
    lines = [
        line.strip()
        for line in pem.strip().splitlines()
        if line.strip() and not line.strip().startswith("-----")
    ]
    if not lines:
        raise UserError("RSA public key: missing base64 body")
    try:
        der = base64.b64decode("".join(lines), validate=True)
    except (binascii.Error, ValueError):
        raise UserError("RSA public key: invalid base64 encoding") from None
    if not der:
        raise UserError("RSA public key: empty DER payload")

    tag, node, end = _der_read(der, 0)
    if tag != 0x30 or end != len(der):
        raise UserError("RSA public key: unexpected DER structure")

    tag_a, val_a, off_a = _der_read(node, 0)
    tag_b, val_b, off_b = _der_read(node, off_a)
    if off_b != len(node):
        raise UserError("RSA public key: trailing data in DER SEQUENCE")

    if tag_a == 0x30 and tag_b == 0x03:
        # SubjectPublicKeyInfo: AlgorithmIdentifier SEQUENCE + BIT STRING
        oid_tag, oid_val, _ = _der_read(val_a, 0)
        if oid_tag != 0x06 or oid_val != _RSA_ENCRYPTION_OID:
            raise UserError("RSA public key: unsupported algorithm OID (expected rsaEncryption)")
        if len(val_b) < 2 or val_b[0] != 0:
            raise UserError("RSA public key: invalid SPKI BIT STRING")
        inner_tag, inner_node, inner_end = _der_read(val_b[1:], 0)
        if inner_tag != 0x30 or inner_end != len(val_b) - 1:
            raise UserError("RSA public key: unexpected SPKI inner DER structure")
        tag_n, n_bytes, off_n = _der_read(inner_node, 0)
        tag_e, e_bytes, off_e = _der_read(inner_node, off_n)
        if tag_n != 0x02 or tag_e != 0x02 or off_e != len(inner_node):
            raise UserError("RSA public key: unexpected RSAPublicKey DER structure")
    elif tag_a == 0x02 and tag_b == 0x02:
        # Bare PKCS#1 RSAPublicKey
        n_bytes, e_bytes = val_a, val_b
    else:
        raise UserError("RSA public key: unexpected DER structure")

    n = _parse_der_positive_int(n_bytes)
    e = _parse_der_positive_int(e_bytes)
    # Mondo's live /account/v1/rsa/pub-key serves a 1024-bit RSA key over TLS.
    if n <= 0 or n.bit_length() < 1024 or e < 3 or (e & 1) == 0 or e >= n:
        raise UserError("RSA public key: invalid modulus or public exponent (minimum 1024-bit RSA required)")
    return n, e


def _mgf1_sha256(seed, length):
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:length])


def rsa_oaep_sha256_encrypt(message, modulus, exponent, key_bytes):
    """RSAES-OAEP (SHA-256 + MGF1-SHA256) public-key encryption, pure stdlib."""
    hash_len = 32
    max_len = key_bytes - 2 * hash_len - 2
    if max_len < 0:
        raise UserError("RSA public key is too small for RSA-OAEP-SHA256")
    if len(message) > max_len:
        raise UserError("password too long for RSA-OAEP-SHA256 encryption")
    label_hash = hashlib.sha256(b"").digest()
    db = label_hash + b"\x00" * (max_len - len(message)) + b"\x01" + message
    seed = os.urandom(hash_len)
    masked_db = bytes(a ^ b for a, b in zip(db, _mgf1_sha256(seed, len(db))))
    masked_seed = bytes(a ^ b for a, b in zip(seed, _mgf1_sha256(masked_db, hash_len)))
    encoded = b"\x00" + masked_seed + masked_db
    cipher = pow(int.from_bytes(encoded, "big"), exponent, modulus)
    return cipher.to_bytes(key_bytes, "big")


def encrypt_password(password, pem):
    modulus, exponent = parse_rsa_public_key_pem(pem)
    key_bytes = (modulus.bit_length() + 7) // 8
    cipher = rsa_oaep_sha256_encrypt(password.encode("utf-8"), modulus, exponent, key_bytes)
    return base64.b64encode(cipher).decode("ascii")


class MondoAPI:
    def __init__(self, base_url, token=None, refresh_token=None):
        validate_url(base_url, ("http", "https"), "base_url")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.refresh_token = refresh_token
        self._headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **APP_HEADERS,
        }
        self._opener = urllib.request.build_opener(
            _SafeRedirectHandler(("http", "https"), strip_headers_cross_host=("authorization",))
        )

    def _request_headers(self, authenticated):
        headers = dict(self._headers)
        if authenticated and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def request(self, method, path, payload=None, authenticated=True, redact=()):
        url = self.base_url + path
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers=self._request_headers(authenticated),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=API_TIMEOUT) as response:
                status = response.status
                raw = response.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                raw = exc.read()
            except _NETWORK_ERRORS:
                raw = b""
            finally:
                exc.close()
        except UserError:
            raise
        except _NETWORK_ERRORS as exc:
            raise UserError(f"network error contacting {path} ({type(exc).__name__})") from None

        if status == 401 and authenticated:
            raise SessionExpired(f"HTTP 401 from {path}")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise UserError(f"non-JSON response (HTTP {status}) from {path}") from None
        code, msg, data = _unwrap(body)
        if code == 10007 and authenticated:
            raise SessionExpired(f"application code 10007 from {path} (session credential refresh required)")
        if status >= 400 or (code is not None and code != 0):
            hint = ""
            if status in (403, 404) and path.startswith("/app/v1/files"):
                hint = " (region wrong? this owner's iPhone used the US service; try --region us)"
            elif path.startswith("/account/v1/verify"):
                hint = " (credential rejected: check password/code, account, and login region)"
            safe_msg = _sanitize_error_msg(
                msg,
                (*redact, self.token, self.refresh_token),
            )
            raise UserError(f"HTTP {status} code={code} msg={safe_msg!r} from {path}{hint}")
        return data if isinstance(data, (dict, list)) else {}

    def rsa_public_key(self):
        data = self.request("GET", "/account/v1/rsa/pub-key", authenticated=False)
        pem = data.get("public_key") if isinstance(data, dict) else None
        if not pem:
            raise UserError("no public_key in /account/v1/rsa/pub-key response")
        return pem

    def _exchange_flow_token(self, flow_token):
        data = self.request(
            "POST",
            "/account/v1/login",
            {"flow_token": flow_token},
            authenticated=False,
            redact=(flow_token,),
        )
        token = data.get("access_token") if isinstance(data, dict) else None
        if not token:
            raise UserError("login response contained no access_token")
        self.token = token
        self.refresh_token = data.get("refresh_token") or self.refresh_token
        return data

    def login_password(self, email, password, login_region, scene="login"):
        pem = self.rsa_public_key()
        encrypted = encrypt_password(password, pem)
        data = self.request(
            "POST",
            "/account/v1/verify/pwd",
            {
                "account": email,
                "password": encrypted,
                "region": login_region,
                "scene": scene,
            },
            authenticated=False,
            redact=(password, encrypted),
        )
        flow_token = data.get("flow_token") if isinstance(data, dict) else None
        if not flow_token:
            raise UserError("verify/pwd response contained no flow_token")
        return self._exchange_flow_token(flow_token)

    def send_email_code(self, email, login_region, scene="login"):
        return self.request(
            "POST",
            "/account/v1/verify/email/code/send",
            {
                "account": email,
                "region": login_region,
                "scene": scene,
            },
            authenticated=False,
        )

    def login_email_code(self, email, code, login_region, scene="login"):
        data = self.request(
            "POST",
            "/account/v1/verify/email/code/verify",
            {
                "account": email,
                "code": code,
                "region": login_region,
                "scene": scene,
            },
            authenticated=False,
            redact=(code,),
        )
        flow_token = data.get("flow_token") if isinstance(data, dict) else None
        if not flow_token:
            raise UserError(
                "email-code verify returned no flow_token "
                "(these routes are community-documented but unverified; try --password)"
            )
        return self._exchange_flow_token(flow_token)

    def refresh_session(self):
        if not self.refresh_token:
            raise SessionExpired("no refresh token available")
        data = self.request(
            "POST",
            "/account/v1/login/refresh",
            {"refresh_token": self.refresh_token},
            authenticated=False,
            redact=(self.refresh_token,),
        )
        token = data.get("access_token") if isinstance(data, dict) else None
        if not token:
            raise SessionExpired("token refresh returned no access_token")
        self.token = token
        self.refresh_token = data.get("refresh_token") or self.refresh_token
        return data

    def latest_package(self, board_id, batch_id, partition_size, product_code=None, device_sn=None):
        body = {
            "board_id": board_id,
            "batch_id": batch_id,
            "mondo_partition_size": partition_size,
            "app_build_number": "1000085",
            "os_version": "Android 15",
        }
        if product_code:
            body["product_code"] = product_code
        if device_sn:
            body["device_sn"] = device_sn
        data = self.request("POST", LATEST_ROUTE, body)
        if not isinstance(data, dict):
            raise UserError("latest response data is not a JSON object")
        return data

    def list_packages(self, board_id="", batch_id="", partition_size="", page=1, page_size=20):
        return self.request(
            "POST",
            LIST_ROUTE,
            {
                "board_id": board_id,
                "batch_id": batch_id,
                "mondo_partition_size": partition_size,
                "page": page,
                "page_size": page_size,
            },
        )

    def get_download_url(self, sub_path, file_type=FILE_TYPE_FIRMWARE):
        data = self.request(
            "POST",
            DOWNLOAD_URL_ROUTE,
            {
                "type": file_type,
                "sub_path": sub_path,
            },
            redact=(sub_path,),
        )
        if not isinstance(data, dict):
            raise UserError("getDownloadUrl response data is not a JSON object")
        return data


def load_token_file(path):
    path = Path(path).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise UserError(f"cannot read token file {path}: {type(exc).__name__}") from None
    if not isinstance(data, dict) or not data.get("access_token"):
        raise UserError(f"token file {path} contains no access_token; delete it or log in again")
    return data


def save_token_file(path, api):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "access_token": api.token,
        "refresh_token": api.refresh_token,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    tmp_path = None
    descriptor = None
    for _ in range(8):
        candidate = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            descriptor = os.open(candidate, open_flags, 0o600)
            tmp_path = candidate
            break
        except FileExistsError:
            continue
    if descriptor is None or tmp_path is None:
        raise UserError(f"could not create temporary token file in {path.parent}")
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = None
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def hash_file(path):
    """Return (sha256_hex, md5_hex) computed in a single streaming pass."""
    sha256_hasher = hashlib.sha256()
    md5_hasher = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha256_hasher.update(block)
            md5_hasher.update(block)
    return sha256_hasher.hexdigest(), md5_hasher.hexdigest()


def load_sidecar(path):
    path = Path(path).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UserError(f"sidecar not found: {path}") from None
    except (OSError, ValueError) as exc:
        raise UserError(f"cannot read sidecar {path}: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise UserError(f"sidecar {path} is not a JSON object")
    if data.get("fileSize") is not None:
        raw_size = data["fileSize"]
        if isinstance(raw_size, bool):
            raise UserError(f"sidecar {path} has invalid fileSize")
        try:
            parsed_size = int(raw_size)
        except (TypeError, ValueError):
            raise UserError(f"sidecar {path} has invalid fileSize") from None
        if parsed_size <= 0:
            raise UserError(f"sidecar {path} has non-positive fileSize")
        data["fileSize"] = parsed_size
    return data


def _parse_content_range(header):
    if not header:
        return None
    match = _CONTENT_RANGE_RE.fullmatch(header.strip())
    if not match:
        return None
    range_start = int(match.group(1))
    range_end = int(match.group(2))
    total_text = match.group(3)
    range_total = None if total_text == "*" else int(total_text)
    if range_end < range_start:
        return None
    if range_total is not None and range_end >= range_total:
        return None
    return range_start, range_end, range_total


def _open_part_file(path, append):
    if path.is_symlink():
        raise UserError(f"refusing to write through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    flags |= os.O_APPEND if append else os.O_TRUNC
    descriptor = os.open(path, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        return os.fdopen(descriptor, "ab" if append else "wb", buffering=0)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def _validate_http_headers(headers):
    if not isinstance(headers, dict):
        raise UserError("signed_headers must be a JSON object")
    clean = {}
    for raw_k, raw_v in headers.items():
        if not isinstance(raw_k, str) or not isinstance(raw_v, str):
            raise UserError("signed_headers contains a non-string header name or value")
        key = raw_k.strip()
        val = raw_v.strip()
        if not key or any(ord(c) <= 32 or ord(c) >= 127 or c == ":" for c in key):
            raise UserError("signed_headers contains an invalid header name")
        if any(c in ("\r", "\n", "\x00") for c in val):
            raise UserError("signed_headers contains an invalid header value")
        try:
            val.encode("latin-1")
        except UnicodeEncodeError:
            raise UserError("signed_headers contains a non-Latin-1 header value") from None
        clean[key] = val
    return clean


def report_progress(done, total, elapsed, transferred=None):
    moved = done if transferred is None else max(0, transferred)
    rate = moved / elapsed if elapsed > 0 else 0
    if total:
        pct = min(100.0, done * 100.0 / total)
        eta = max(0, total - done) / rate if rate > 0 else 0
        line = (
            f"\rDownloading {done / 1e6:,.1f}/{total / 1e6:,.1f} MB ({pct:.1f}%) "
            f"{rate / 1e6:.1f} MB/s ETA {int(eta // 60)}:{int(eta % 60):02d}   "
        )
    else:
        line = f"\rDownloading {done / 1e6:,.1f} MB {rate / 1e6:.1f} MB/s   "
    print(line, end="", file=sys.stderr, flush=True)


def download_package(url, signed_headers, out_path, expected_size):
    """Stream the presigned HTTPS URL to out_path (mode 0600) with Range resume."""
    validate_url(url, ("https",), "download_url")
    if expected_size is not None and expected_size <= 0:
        raise UserError("expected package size must be positive")
    base_headers = _validate_http_headers(signed_headers)
    strip_on_cross_host = tuple(
        k for k in base_headers if k.lower() not in ("user-agent", "accept")
    )
    opener = urllib.request.build_opener(
        _SafeRedirectHandler(("https",), strip_headers_cross_host=strip_on_cross_host)
    )

    attempt = 0
    while True:
        attempt += 1
        if out_path.is_symlink():
            raise UserError(f"refusing to write through symlink: {out_path}")
        start = out_path.stat().st_size if out_path.exists() else 0
        if expected_size is not None:
            if start > expected_size:
                raise UserError(
                    f"{out_path} is larger than the advertised package "
                    f"({start:,} > {expected_size:,}); delete it and re-run"
                )
            if start == expected_size:
                return start

        headers = dict(base_headers)
        if start:
            headers["Range"] = f"bytes={start}-"
        append = bool(start)
        state = {"last": 0.0, "t0": time.time(), "done": start, "attempt_start": start}
        declared_total = expected_size
        attempt_expected = None
        attempt_written = 0

        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with opener.open(req, timeout=DOWNLOAD_TIMEOUT) as response:
                status = response.status
                if status not in (200, 206):
                    hint = (
                        " — the presigned URL may have expired; re-run to resolve a fresh one"
                        if status == 403
                        else ""
                    )
                    raise UserError(f"download HTTP {status}{hint}")

                length_hdr = response.headers.get("Content-Length")
                content_length = int(length_hdr) if length_hdr and length_hdr.isdecimal() else None

                if status == 206:
                    if not start:
                        raise UserError("server returned unexpected HTTP 206 without a Range request")
                    parsed_range = _parse_content_range(response.headers.get("Content-Range"))
                    if parsed_range is None:
                        raise UserError(
                            "server returned HTTP 206 with missing or invalid Content-Range; "
                            f"delete {out_path} and re-run"
                        )
                    range_start, range_end, range_total = parsed_range
                    if range_start != start:
                        raise UserError(
                            f"server returned mismatched Content-Range start ({range_start} != {start}); "
                            f"delete {out_path} and re-run"
                        )
                    if expected_size is not None and range_total is not None and range_total != expected_size:
                        raise UserError(
                            f"Content-Range total ({range_total:,}) != expected size ({expected_size:,})"
                        )
                    attempt_expected = range_end - range_start + 1
                    if content_length is not None and content_length != attempt_expected:
                        raise UserError(
                            f"Content-Length ({content_length:,}) != Content-Range span ({attempt_expected:,})"
                        )
                    if declared_total is None:
                        declared_total = range_total if range_total is not None else (range_end + 1)
                else:
                    if start:
                        start = 0
                        append = False
                        state["done"] = 0
                        state["attempt_start"] = 0
                    if expected_size is not None and content_length is not None and content_length != expected_size:
                        raise UserError(
                            f"Content-Length ({content_length:,}) != expected size ({expected_size:,})"
                        )
                    attempt_expected = content_length
                    if declared_total is None and content_length and content_length > 0:
                        declared_total = content_length

                try:
                    part_handle = _open_part_file(out_path, append=append)
                except OSError as exc:
                    raise UserError(
                        f"cannot open {out_path} ({type(exc).__name__}: {exc.strerror or exc})"
                    ) from None
                try:
                    while True:
                        chunk = response.read(256 * 1024)
                        if not chunk:
                            break
                        try:
                            view = memoryview(chunk)
                            while view:
                                written = part_handle.write(view)
                                if not written:
                                    raise OSError("short write")
                                view = view[written:]
                        except OSError as exc:
                            raise UserError(
                                f"failed writing {out_path} ({type(exc).__name__}: {exc.strerror or exc})"
                            ) from None
                        attempt_written += len(chunk)
                        state["done"] += len(chunk)
                        now = time.time()
                        if now - state["last"] >= 0.25:
                            state["last"] = now
                            report_progress(
                                state["done"],
                                declared_total,
                                now - state["t0"],
                                state["done"] - state["attempt_start"],
                            )
                finally:
                    try:
                        part_handle.close()
                    except OSError as exc:
                        raise UserError(
                            f"failed closing {out_path} ({type(exc).__name__}: {exc.strerror or exc})"
                        ) from None
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            if code == 416:
                if expected_size is not None and out_path.exists() and out_path.stat().st_size == expected_size:
                    return expected_size
                raise UserError(
                    "server rejected the Range request (HTTP 416); "
                    f"delete {out_path} and re-run"
                ) from None
            hint = (
                " — the presigned URL may have expired; re-run to resolve a fresh one"
                if code == 403
                else ""
            )
            raise UserError(f"download HTTP {code}{hint}") from None
        except UserError:
            raise
        except _NETWORK_ERRORS as exc:
            if attempt >= DOWNLOAD_ATTEMPTS:
                partial = out_path.stat().st_size if out_path.exists() else 0
                raise UserError(
                    f"download interrupted ({type(exc).__name__}); "
                    f"re-run to resume from {partial:,} bytes"
                ) from None
            print(
                f"\ndownload interrupted ({type(exc).__name__}); "
                f"retry {attempt}/{DOWNLOAD_ATTEMPTS - 1} in {5 * attempt}s",
                file=sys.stderr,
            )
            time.sleep(5 * attempt)
            continue

        final_size = out_path.stat().st_size if out_path.exists() else 0
        if declared_total is not None and final_size > declared_total:
            raise UserError(
                f"download exceeded expected size ({final_size:,} > {declared_total:,}); "
                f"delete {out_path} and re-run"
            )
        short_vs_total = declared_total is not None and final_size < declared_total
        short_vs_attempt = attempt_expected is not None and attempt_written < attempt_expected
        if short_vs_total or short_vs_attempt:
            if attempt >= DOWNLOAD_ATTEMPTS:
                target_desc = f"{declared_total:,}" if declared_total is not None else "declared"
                raise UserError(
                    f"download ended short ({final_size:,} of {target_desc} bytes); "
                    "re-run to resume"
                )
            print("\nconnection ended early; resuming", file=sys.stderr)
            time.sleep(2 * attempt)
            continue
        return final_size


def _sanitize_filename_component(value):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    cleaned = cleaned.strip("._")
    return cleaned


def file_name_for(pkg, sub_path):
    name = ""
    if sub_path:
        raw_name = Path(str(sub_path).replace("\\", "/")).name
        if raw_name and raw_name not in (".", "..") and not any(ch in "/\\" or ord(ch) < 32 for ch in raw_name):
            name = _sanitize_filename_component(raw_name)
    if not name:
        version = _sanitize_filename_component(pkg.get("package_version") or pkg.get("version") or "")
        name = f"beni_firmware_{version}.zip" if version else "beni_firmware.zip"
    if "." not in name:
        name += ".zip"
    return name


def describe_expiration(expiration):
    if expiration is None:
        return ""
    try:
        if isinstance(expiration, (int, float)) and not isinstance(expiration, bool):
            expires_at = float(expiration)
            if expires_at > 1e12:
                expires_at /= 1000.0
        else:
            moment = datetime.fromisoformat(str(expiration).strip().replace("Z", "+00:00"))
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            expires_at = moment.timestamp()
    except (TypeError, ValueError):
        return ""
    delta = int(expires_at - time.time())
    if delta <= 0:
        return " (expiration already passed!)"
    return f" (expires in ~{delta // 60} min {delta % 60} s)"


def _first(row, *names):
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    return ""


def _size_text(row):
    value = _first(row, "file_size", "size")
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def extract_rows(data):
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("list", "items", "packages", "records", "rows", "results"):
            value = data.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return [row for row in value if isinstance(row, dict)]
    return []


def print_package_table(data):
    rows = extract_rows(data)
    if not rows:
        keys = sorted(data.keys()) if isinstance(data, dict) else []
        print(
            f"package/list returned no recognisable rows (response shape unconfirmed); "
            f"data keys: {keys or 'n/a'}",
            file=sys.stderr,
        )
        return
    headers = ["version", "size", "status", "product", "board", "partition", "published", "sha256"]
    getters = [
        lambda row: str(_first(row, "package_version", "version")),
        _size_text,
        lambda row: str(_first(row, "status_name", "package_status")),
        lambda row: str(_first(row, "product_code")),
        lambda row: str(_first(row, "board_id")),
        lambda row: str(_first(row, "mondo_partition_size")),
        lambda row: str(_first(row, "publish_time", "create_time")),
        lambda row: str(_first(row, "sha256", "sha_256"))[:10],
    ]
    table = [[getter(row) for getter in getters] for row in rows]
    widths = [max(len(headers[i]), *(len(line[i]) for line in table)) for i in range(len(headers))]

    def render(cells):
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    print(render(headers), file=sys.stderr)
    print(render(["-" * width for width in widths]), file=sys.stderr)
    for cells in table:
        print(render(cells), file=sys.stderr)


def renew_session(api, credentials, token_file, login_region):
    if api.refresh_token:
        try:
            api.refresh_session()
        except (UserError, SessionExpired):
            pass
        else:
            if token_file:
                save_token_file(token_file, api)
            print("session refreshed via /account/v1/login/refresh", file=sys.stderr)
            return True
    if credentials and credentials.get("kind") == "password":
        password = credentials.get("password")
        if password is None:
            password = _read_secret("Mondo account password: ")
            credentials["password"] = password
        api.login_password(credentials["email"], password, login_region)
        if token_file:
            save_token_file(token_file, api)
        print("session renewed by re-login", file=sys.stderr)
        return True
    return False


def call_with_renewal(api, credentials, token_file, login_region, call):
    """Run an authenticated API call; on session expiry renew once and retry once."""
    try:
        return call()
    except SessionExpired:
        pass
    if renew_session(api, credentials, token_file, login_region):
        try:
            return call()
        except SessionExpired:
            pass
    raise UserError(
        "session expired or rejected and could not be renewed; "
        "re-run with --password (or delete the --token-file cache)"
    )


def _read_secret(prompt):
    try:
        if sys.stdin.isatty():
            value = getpass.getpass(prompt)
        else:
            line = sys.stdin.readline()
            if line == "":
                raise EOFError
            value = line.rstrip("\r\n")
    except EOFError:
        raise UserError("unexpected EOF reading secret from stdin") from None
    if not value:
        raise UserError("empty secret provided")
    return value


def print_dry_run(args, base_url):
    email = args.email or "<account-email>"
    steps = []
    if args.verification_code:
        steps.append(
            (
                "POST",
                "/account/v1/verify/email/code/send",
                {"account": email, "region": args.login_region, "scene": "login"},
                "INFERRED body (route community-documented, never verified live)",
            )
        )
        steps.append(
            (
                "POST",
                "/account/v1/verify/email/code/verify",
                {"account": email, "code": "<redacted>", "region": args.login_region, "scene": "login"},
                "INFERRED body (route community-documented, never verified live)",
            )
        )
    else:
        steps.append(("GET", "/account/v1/rsa/pub-key", None, None))
        steps.append(
            (
                "POST",
                "/account/v1/verify/pwd",
                {
                    "account": email,
                    "password": "<redacted: base64 RSA-OAEP-SHA256(password)>",
                    "region": args.login_region,
                    "scene": "login",
                },
                None,
            )
        )
    steps.append(("POST", "/account/v1/login", {"flow_token": "<redacted>"}, None))
    latest_body = {
        "board_id": args.board_id,
        "batch_id": args.batch_id,
        "mondo_partition_size": args.partition_size,
        "app_build_number": "1000085",
        "os_version": "Android 15",
    }
    if args.product_code:
        latest_body["product_code"] = args.product_code
    if args.device_sn:
        latest_body["device_sn"] = args.device_sn
    steps.append(("POST", LATEST_ROUTE, latest_body, None))
    if args.list_packages:
        steps.append(
            (
                "POST",
                LIST_ROUTE,
                {
                    "board_id": "",
                    "batch_id": "",
                    "mondo_partition_size": "",
                    "page": 1,
                    "page_size": args.page_size,
                },
                "response row shape INFERRED (table written to stderr)",
            )
        )
    steps.append(
        (
            "POST",
            DOWNLOAD_URL_ROUTE,
            {"type": FILE_TYPE_FIRMWARE, "sub_path": "<redacted: oss_path from the latest step>"},
            None,
        )
    )
    steps.append(
        (
            "GET",
            "<presigned HTTPS download_url from the previous step>",
            "<signed URL and headers never printed; Range resume into 0600 .part file>",
            None,
        )
    )
    steps.append(
        (
            "local",
            "single-pass sha256 + md5, size/digest verification, atomic publish to target, provenance JSON on stdout",
            None,
            None,
        )
    )

    print("DRY RUN — no requests will be sent")
    print(f"base URL : {base_url}")
    print(f"region   : {args.region}    login region field: {args.login_region}")
    if args.token_file:
        print(f"token file: {args.token_file.expanduser()} (mode 0600; cache reused if present, never logged)")
    print()
    for index, (verb, path, body, note) in enumerate(steps, 1):
        print(f"{index}. {verb} {path}")
        if body is not None:
            print(f"   body: {json.dumps(body)}")
        if note:
            print(f"   note: {note}")
    print()
    print("auth on /app/v1/files/* calls: Authorization: Bearer <access_token> (value never printed)")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Examples:\n"
            "  %(prog)s --email owner@example.com --password --verify\n"
            "  %(prog)s --email owner@example.com --verification-code --list\n"
            "  %(prog)s --dry-run --list\n"
            "\n"
            "Password login is the community-verified flow. The email verification-code\n"
            "routes come from open_ineb's documented history but were never run against\n"
            "the live API; if they fail, use --password."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--region",
        choices=sorted(REGIONS),
        default="us",
        help="vendor API host (default: us; this owner's iPhone used us-api)",
    )
    parser.add_argument("--base-url", default=None, help="override the API base URL (testing)")
    parser.add_argument("--email", default=None, help="Mondo account email")
    parser.add_argument(
        "--password",
        action="store_true",
        help="log in with the account password (prompted securely or read from stdin, never echoed)",
    )
    parser.add_argument(
        "--verification-code",
        action="store_true",
        dest="verification_code",
        help="log in with an emailed verification code (prompted securely; routes unverified — prefer --password)",
    )
    parser.add_argument(
        "--login-region",
        default="US",
        help="region field sent to login routes (default: US, the only value confirmed in community code)",
    )
    parser.add_argument("--out", type=Path, default=Path("."), help="output directory for the package (default: ./)")
    parser.add_argument(
        "--list",
        dest="list_packages",
        action="store_true",
        help="also call package/list and print a release metadata table to stderr",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="require at least one expected sha256 digest (API or --sidecar); any digest mismatch always fails",
    )
    parser.add_argument(
        "--sidecar",
        type=Path,
        default=None,
        help="local .zip.meta JSON sidecar to verify against (optional)",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="reuse/cache the access token here (written atomically mode 0600, never logged)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the exact request plan with secrets redacted; send nothing",
    )
    parser.add_argument(
        "--board-id",
        default="0x3001",
        help="board id (default: 0x3001, matches the recovered package)",
    )
    parser.add_argument(
        "--batch-id",
        default="lz100-PRE-20260601-001",
        help="batch id (default matches the recovered package)",
    )
    parser.add_argument("--partition-size", default="1GB")
    parser.add_argument(
        "--product-code",
        default=None,
        help="e.g. lz110 for production Beni (omitted by default, as in the community client)",
    )
    parser.add_argument("--device-sn", default=None)
    parser.add_argument("--page-size", type=int, default=20, help="page size for --list (default: 20)")
    args = parser.parse_args()

    if args.password and args.verification_code:
        raise UserError("choose only one of --password / --verification-code")
    if args.page_size <= 0:
        raise UserError("--page-size must be a positive integer")
    base_url = validate_url((args.base_url or REGIONS[args.region]).rstrip("/"), ("http", "https"), "--base-url")

    if args.dry_run:
        print_dry_run(args, base_url)
        return

    sidecar = load_sidecar(args.sidecar) if args.sidecar else None

    api = MondoAPI(base_url)
    token_file = args.token_file.expanduser() if args.token_file else None
    if token_file:
        cached = load_token_file(token_file)
        if cached:
            api.token = cached.get("access_token")
            api.refresh_token = cached.get("refresh_token")
            print(f"using cached token from {token_file} (value never displayed)", file=sys.stderr)

    credentials = None
    if api.token and args.password:
        if not args.email:
            raise UserError("--email is required with --password")
        credentials = {"kind": "password", "email": args.email, "password": None}
    if not api.token:
        if not args.email:
            raise UserError("--email is required (or supply --token-file with a cached token)")
        if args.password:
            password = _read_secret("Mondo account password: ")
            credentials = {"kind": "password", "email": args.email, "password": password}
            api.login_password(args.email, password, args.login_region)
        elif args.verification_code:
            print(
                "note: email-code login routes are community-documented but were never "
                "verified against the live API; if these fail, use --password instead",
                file=sys.stderr,
            )
            try:
                api.send_email_code(args.email, args.login_region)
            except UserError as exc:
                raise UserError(f"{exc}\nThe email verification-code flow is unverified; try --password.") from None
            print(f"a verification code was requested for {args.email}", file=sys.stderr)
            code = _read_secret("Email verification code: ")
            api.login_email_code(args.email, code, args.login_region)
        else:
            raise UserError("provide --password or --verification-code (or --token-file with a cached token)")
        if token_file:
            save_token_file(token_file, api)
            print(f"token cached to {token_file} (mode 0600, never logged)", file=sys.stderr)

    def call(fn):
        return call_with_renewal(api, credentials, token_file, args.login_region, fn)

    pkg = call(
        lambda: api.latest_package(
            args.board_id,
            args.batch_id,
            args.partition_size,
            args.product_code,
            args.device_sn,
        )
    )
    version = str(pkg.get("package_version") or pkg.get("version") or "unknown")
    raw_size = pkg.get("file_size")
    if raw_size is None:
        raw_size = pkg.get("size")
    expected_size = None
    if raw_size is not None and not isinstance(raw_size, bool):
        try:
            parsed_size = int(raw_size)
        except (TypeError, ValueError):
            parsed_size = None
        if parsed_size is not None:
            if parsed_size < 0:
                raise UserError(f"API reported negative package size ({parsed_size})")
            if parsed_size > 0:
                expected_size = parsed_size

    api_sha256 = str(pkg.get("sha256") or pkg.get("sha_256") or "").strip().lower() or None
    sub_path = pkg.get("oss_path") or pkg.get("ossPath") or ""
    if not sub_path:
        raise UserError(
            "latest response contained no oss_path; the server may require "
            "--product-code or --device-sn (see the DRAFT note's open questions)"
        )
    print(
        f"latest package: version={version} "
        f"size={f'{expected_size:,}' if expected_size else '?'} "
        f"sha256={api_sha256 or '?'}",
        file=sys.stderr,
    )

    if args.list_packages:
        print_package_table(call(lambda: api.list_packages(page_size=args.page_size)))

    dl_data = call(lambda: api.get_download_url(sub_path))
    url = dl_data.get("download_url") or dl_data.get("downloadUrl")
    if not url:
        raise UserError("getDownloadUrl response contained no download_url")
    validate_url(url, ("https",), "download_url")
    method = str(dl_data.get("method") or "GET").upper()
    if method != "GET":
        raise UserError(f"getDownloadUrl returned method {method}; only GET download is implemented")
    signed_headers = dl_data.get("signed_headers") or dl_data.get("signedHeaders") or {}
    if not isinstance(signed_headers, dict):
        raise UserError("getDownloadUrl returned non-object signed_headers")
    print(
        f"resolved presigned download URL{describe_expiration(dl_data.get('expiration'))} (URL never printed)",
        file=sys.stderr,
    )

    out_dir = args.out.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / file_name_for(pkg, sub_path)
    part_tag = _sanitize_filename_component(api_sha256[:12] if api_sha256 else version) or "download"
    part_path = target.with_name(f"{target.name}.{part_tag}.part")

    downloaded_to_part = False
    if os.path.lexists(target):
        if target.is_symlink():
            raise UserError(f"refusing to use symlink target: {target}")
        existing = target.stat().st_size
        if expected_size is not None:
            if existing != expected_size:
                raise UserError(
                    f"{target} already exists with unexpected size ({existing:,} != {expected_size:,}); "
                    "inspect or delete it"
                )
            print(f"{target} already complete; skipping download and verifying", file=sys.stderr)
            final_size = existing
            verify_path = target
        else:
            raise UserError(
                f"{target} exists but the API reported no size; delete it to re-download cleanly"
            )
    else:
        final_size = download_package(url, signed_headers, part_path, expected_size)
        print("", file=sys.stderr)
        if expected_size is not None and final_size != expected_size:
            raise UserError(
                f"size mismatch after download: {final_size:,} != {expected_size:,}; "
                f"delete {part_path} and re-run"
            )
        verify_path = part_path
        downloaded_to_part = True

    computed_sha, computed_md5 = hash_file(verify_path)
    expected_sources = []
    if api_sha256:
        expected_sources.append(("API", api_sha256))
    if sidecar is not None:
        sidecar_version = str(sidecar.get("version") or "").strip()
        if sidecar_version and sidecar_version != version:
            print(
                f"warning: sidecar version {sidecar_version} != API version {version}; "
                "skipping sidecar digests",
                file=sys.stderr,
            )
        else:
            sidecar_sha = str(sidecar.get("sha256") or "").strip().lower()
            if sidecar_sha:
                expected_sources.append(("sidecar", sidecar_sha))
            sidecar_md5 = str(sidecar.get("md5") or "").strip().lower()
            if sidecar_md5 and sidecar_md5 != computed_md5:
                raise UserError(
                    f"sidecar md5 does not match {verify_path}; delete it and re-run; do not install"
                )
            sidecar_size = sidecar.get("fileSize")
            if sidecar_size is not None:
                if sidecar_size != final_size:
                    raise UserError(
                        f"sidecar fileSize ({sidecar_size:,}) does not match downloaded size ({final_size:,})"
                    )
                if expected_size is not None and sidecar_size != expected_size:
                    raise UserError(
                        f"sidecar fileSize ({sidecar_size:,}) does not match API-reported size ({expected_size:,})"
                    )

    verified = False
    mismatches = [(source, expected) for source, expected in expected_sources if computed_sha != expected]
    if mismatches:
        source, expected = mismatches[0]
        raise UserError(
            f"sha256 mismatch vs {source}: computed {computed_sha}, expected {expected}. "
            f"Delete {verify_path} and re-run; do not install this file."
        )
    if expected_sources:
        verified = True
        print(
            "sha256 matches " + " and ".join(source for source, _ in expected_sources) + " digest(s)",
            file=sys.stderr,
        )
    if args.verify and not expected_sources:
        raise UserError(
            "--verify given but no expected sha256 available (API response and sidecar both empty)"
        )

    if downloaded_to_part:
        os.chmod(part_path, 0o600)
        os.replace(part_path, target)

    provenance = {
        "version": version,
        "package_name": pkg.get("package_name"),
        "file_size_api_reported": expected_size,
        "bytes_on_disk": final_size,
        "sha256_api_reported": api_sha256,
        "sha256_computed": computed_sha,
        "sha256_verified": verified,
        "md5_computed": computed_md5,
        "region": args.region,
        "base_url": base_url,
        "routes": {
            "latest": LATEST_ROUTE,
            "list": LIST_ROUTE if args.list_packages else None,
            "download_url": DOWNLOAD_URL_ROUTE,
        },
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "output_file": str(target),
    }
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\ninterrupted; re-run to resume a partial download")
    except (UserError, OSError) as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(f"internal error ({type(error).__name__})")
