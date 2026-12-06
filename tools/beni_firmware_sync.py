#!/usr/bin/env python3
"""Daily Mondo Beni firmware watcher and local archiver.

Checks POST /app/v1/files/package/latest and POST /app/v1/files/package/list,
tracks catalog diffs in append-only catalog-history.jsonl and atomic index.json,
and archives new firmware packages with verified SHA-256/MD5 digests and
best-effort 0000 release manifest extraction.

Pure Python standard library only (`python3 -I` safe).
Never prints, logs, or persists passwords, tokens, ossPath, or presigned URLs.
"""

import argparse
import errno
import fcntl
import getpass
import hashlib
import importlib.util
import json
import os
import re
import secrets
import sys
import time
import tomllib
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def _load_fetch_module():
    module_name = "beni_fetch_firmware"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    module_path = Path(__file__).resolve().parent / "beni_fetch_firmware.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_fetch = _load_fetch_module()

MondoAPI = _fetch.MondoAPI
UserError = _fetch.UserError
SessionExpired = _fetch.SessionExpired
REGIONS = _fetch.REGIONS
LATEST_ROUTE = _fetch.LATEST_ROUTE
LIST_ROUTE = _fetch.LIST_ROUTE
DOWNLOAD_URL_ROUTE = _fetch.DOWNLOAD_URL_ROUTE
FILE_TYPE_FIRMWARE = _fetch.FILE_TYPE_FIRMWARE
download_package = _fetch.download_package
hash_file = _fetch.hash_file
save_token_file = _fetch.save_token_file
load_token_file = _fetch.load_token_file
file_name_for = _fetch.file_name_for
extract_rows = _fetch.extract_rows
validate_url = _fetch.validate_url
describe_expiration = _fetch.describe_expiration
_sanitize_filename_component = _fetch._sanitize_filename_component
_sanitize_error_msg = _fetch._sanitize_error_msg


EXIT_OK = 0
EXIT_ERROR = 1
EXIT_AUTH_REQUIRED = 3
EXIT_AUTH_COOLDOWN = 4

DEFAULT_ARCHIVE_DIR = Path("~/.local/share/beni-lab/firmware-archive")
DEFAULT_STATE_DIR = Path("~/.local/share/beni-lab/state")
DEFAULT_AUTH_COOLDOWN_MINUTES = 60
MAX_CONSECUTIVE_AUTH_FAILURES = 2
REFRESH_FAILURE_SKIP_WINDOW_SECONDS = 300
DEFAULT_MAX_DOWNLOADS = 1
DEFAULT_PAGE_SIZE = 50
DEFAULT_MAX_PAGES = 20
DEFAULT_BOARD_ID = "0x3001"
DEFAULT_BATCH_ID = "lz100-PRE-20260601-001"
DEFAULT_PARTITION_SIZE = "1GB"
DEFAULT_STAGING_PRODUCT = "lz110"

MAX_MANIFEST_BYTES = 2 * 1024 * 1024
FORBIDDEN_STORAGE_PREFIXES = (
    Path("/mnt/data_drive"),
    Path("/srv/data"),
)

_VERSION_IN_NAME_RE = re.compile(r"(V\d+(?:\.\d+)+)")
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
_MANIFEST_MEMBER_RE = re.compile(r"_0000_.*\.cfg\.", re.IGNORECASE)
_CODE_RE = re.compile(r"\bcode=(\d+)\b")
_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b")
_VERIFY_PWD_PATH = "/account/v1/verify/pwd"


class AuthRequiredError(UserError):
    """Raised when no valid/refreshable session exists and no password source is configured."""


class AuthCooldownError(UserError):
    """Raised when password login is blocked by the lockout-prevention cooldown guard."""


def _utc_now():
    now = datetime.now(timezone.utc)
    return now.timestamp(), now.isoformat(timespec="seconds")


def _format_epoch_utc(epoch):
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat(timespec="seconds")


def _first(mapping, *keys):
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value not in (None, ""):
            return value
    return None


def _parse_optional_int(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _check_mountinfo_forbidden(resolved):
    """Best-effort check of /proc/self/mountinfo for mounts backed by forbidden paths."""
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        return
    try:
        lines = mountinfo.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    best_mount = None
    best_len = -1
    for line in lines:
        parts = line.split(" - ", 1)
        if len(parts) != 2:
            continue
        left = parts[0].split()
        right = parts[1].split()
        if len(left) < 5 or len(right) < 2:
            continue
        mount_root = left[3]
        mount_point = Path(left[4].replace("\\040", " "))
        mount_source = right[1]
        try:
            resolved.relative_to(mount_point)
        except ValueError:
            continue
        mp_len = len(mount_point.parts)
        if mp_len > best_len:
            best_len = mp_len
            best_mount = (mount_point, mount_root, mount_source)
    if best_mount is None:
        return
    mount_point, mount_root, mount_source = best_mount
    target_probe = resolved
    while not target_probe.exists() and target_probe != target_probe.parent:
        target_probe = target_probe.parent
    try:
        resolved_dev = os.stat(target_probe).st_dev
    except OSError:
        resolved_dev = None
    for forbidden in FORBIDDEN_STORAGE_PREFIXES:
        forb_str = str(forbidden)
        if resolved_dev is not None and forbidden.exists():
            try:
                if os.stat(forbidden).st_dev == resolved_dev:
                    raise UserError(
                        f"path ({resolved}) shares device with failing storage {forbidden}"
                    )
            except OSError:
                pass
        source_path = mount_source.split(":", 1)[1] if ":" in mount_source else mount_source
        source_matches = source_path == forb_str or source_path.startswith(forb_str + "/")
        root_matches = mount_root == forb_str or mount_root.startswith(forb_str + "/")
        if root_matches or source_matches:
            raise UserError(
                f"path ({resolved}) is mounted from failing storage {forbidden} via {mount_point}"
            )


def _check_safe_storage_path(path, label, forbid_git=False):
    expanded = Path(path).expanduser()
    if os.path.lexists(expanded) and expanded.is_symlink():
        raise UserError(f"{label} ({expanded}) must not be a symlink")
    resolved = expanded.resolve()
    for forbidden in FORBIDDEN_STORAGE_PREFIXES:
        try:
            resolved.relative_to(forbidden)
        except ValueError:
            continue
        raise UserError(f"{label} ({resolved}) must not be placed under failing mount {forbidden}")
    _check_mountinfo_forbidden(resolved)
    if forbid_git:
        for candidate in (resolved, *resolved.parents):
            if (candidate / ".git").exists():
                raise UserError(
                    f"{label} ({resolved}) must not be inside a git repository ({candidate})"
                )
    return resolved


def _ensure_private_dir(path):
    path = Path(path)
    if path.is_symlink():
        raise UserError(f"refusing to use symlink directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def _atomic_write_text(path, text, mode=0o600):
    path = Path(path)
    if os.path.lexists(path) and path.is_symlink():
        raise UserError(f"refusing to write through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    tmp_path = None
    descriptor = None
    for _ in range(8):
        candidate = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            descriptor = os.open(candidate, open_flags, mode)
            tmp_path = candidate
            break
        except FileExistsError:
            continue
    if descriptor is None or tmp_path is None:
        raise UserError(f"could not create temporary file in {path.parent}")
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = None
            handle.write(text)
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


def _atomic_write_json(path, payload, mode=0o600):
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False) + "\n", mode=mode)


def _append_jsonl(path, payload, mode=0o600):
    path = Path(path)
    if os.path.lexists(path) and path.is_symlink():
        raise UserError(f"refusing to append through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    line = (json.dumps(payload, separators=(",", ":"), sort_keys=False) + "\n").encode("utf-8")
    descriptor = os.open(path, flags, mode)
    try:
        os.fchmod(descriptor, mode)
        view = memoryview(line)
        while view:
            written = os.write(descriptor, view)
            if not written:
                raise OSError("short write appending jsonl")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_json_file(path, label, default=None):
    path = Path(path)
    if os.path.lexists(path) and path.is_symlink():
        raise UserError(f"refusing to read symlink {label}: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default
    except OSError as exc:
        raise UserError(f"cannot read {label} {path}: {type(exc).__name__}") from None
    try:
        data = json.loads(raw)
    except ValueError:
        raise UserError(f"corrupt JSON in {label} {path}") from None
    if not isinstance(data, dict):
        raise UserError(f"{label} {path} must be a JSON object")
    return data


class SyncLock:
    """Non-blocking exclusive flock guard for sync concurrency safety."""

    def __init__(self, lock_path):
        self.lock_path = Path(lock_path)
        self._fd = None

    def acquire(self):
        if os.path.lexists(self.lock_path) and self.lock_path.is_symlink():
            raise UserError(f"refusing to lock symlink: {self.lock_path}")
        _ensure_private_dir(self.lock_path.parent)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.lock_path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                return False
            raise UserError(f"failed acquiring lock {self.lock_path}: {type(exc).__name__}") from None
        self._fd = fd
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        return True

    def release(self):
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def _load_auth_state(auth_state_path):
    return _read_json_file(auth_state_path, "auth state", default={})


def _check_auth_cooldown(auth_state_path, cooldown_minutes, force_auth=False, now_epoch=None):
    if force_auth:
        return
    state = _load_auth_state(auth_state_path)
    consecutive = state.get("consecutive_failures")
    if isinstance(consecutive, int) and not isinstance(consecutive, bool) and consecutive >= MAX_CONSECUTIVE_AUTH_FAILURES:
        last_code = state.get("last_auth_failure_code")
        raise AuthCooldownError(
            f"password login latched after {consecutive} consecutive auth failures "
            f"(last failure code={last_code}); verify credentials and pass --force-auth to override"
        )
    if cooldown_minutes <= 0:
        return
    last_epoch = state.get("last_auth_failure_epoch")
    stored_until = state.get("cooldown_until_epoch")
    now = time.time() if now_epoch is None else float(now_epoch)
    cooldown_sec = float(cooldown_minutes) * 60.0
    candidates = []
    if isinstance(last_epoch, (int, float)) and not isinstance(last_epoch, bool):
        clamped_last = min(float(last_epoch), now)
        candidates.append(clamped_last + cooldown_sec)
    if isinstance(stored_until, (int, float)) and not isinstance(stored_until, bool):
        # Clamp against extreme forward clock skew while still honoring stored cooldown.
        candidates.append(min(float(stored_until), now + cooldown_sec))
    if not candidates:
        return
    until_epoch = max(candidates)
    if now < until_epoch:
        remaining_sec = max(1, int(until_epoch - now + 0.999))
        remaining_min = max(1, (remaining_sec + 59) // 60)
        last_code = state.get("last_auth_failure_code")
        until_utc = _format_epoch_utc(until_epoch)
        raise AuthCooldownError(
            f"password login blocked by auth-failure cooldown guard "
            f"(last failure code={last_code}, ~{remaining_min} min remaining until {until_utc}); "
            "pass --force-auth to override after verifying credentials"
        )


def _record_auth_failure(auth_state_path, api_code, cooldown_minutes, now_epoch=None):
    now, now_utc = _utc_now() if now_epoch is None else (float(now_epoch), _format_epoch_utc(now_epoch))
    try:
        prev = _load_auth_state(auth_state_path)
    except UserError:
        prev = {}
    consecutive = prev.get("consecutive_failures")
    if not isinstance(consecutive, int) or isinstance(consecutive, bool) or consecutive < 0:
        consecutive = 0
    until_epoch = now + max(0.0, float(cooldown_minutes) * 60.0)
    payload = {
        "last_auth_failure_utc": now_utc,
        "last_auth_failure_epoch": now,
        "last_auth_failure_code": api_code,
        "consecutive_failures": consecutive + 1,
        "cooldown_until_utc": _format_epoch_utc(until_epoch),
        "cooldown_until_epoch": until_epoch,
        "last_auth_success_utc": prev.get("last_auth_success_utc"),
        "last_refresh_failure_epoch": prev.get("last_refresh_failure_epoch"),
        "last_refresh_failure_token_hash": prev.get("last_refresh_failure_token_hash"),
    }
    _atomic_write_json(auth_state_path, payload, mode=0o600)


def _record_auth_success(auth_state_path, now_epoch=None):
    _, now_utc = _utc_now() if now_epoch is None else (float(now_epoch), _format_epoch_utc(now_epoch))
    payload = {
        "last_auth_failure_utc": None,
        "last_auth_failure_epoch": None,
        "last_auth_failure_code": None,
        "consecutive_failures": 0,
        "cooldown_until_utc": None,
        "cooldown_until_epoch": None,
        "last_auth_success_utc": now_utc,
        "last_refresh_failure_epoch": None,
        "last_refresh_failure_token_hash": None,
    }
    _atomic_write_json(auth_state_path, payload, mode=0o600)


def _token_fingerprint(token):
    if not token:
        return None
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()[:16]


def _record_refresh_failure(auth_state_path, refresh_token, now_epoch=None):
    now = time.time() if now_epoch is None else float(now_epoch)
    try:
        prev = _load_auth_state(auth_state_path)
    except UserError:
        prev = {}
    payload = dict(prev)
    payload["last_refresh_failure_epoch"] = now
    payload["last_refresh_failure_token_hash"] = _token_fingerprint(refresh_token)
    _atomic_write_json(auth_state_path, payload, mode=0o600)


def _was_refresh_recently_rejected(auth_state_path, refresh_token, now_epoch=None):
    fp = _token_fingerprint(refresh_token)
    if not fp:
        return False
    try:
        state = _load_auth_state(auth_state_path)
    except UserError:
        return False
    if state.get("last_refresh_failure_token_hash") != fp:
        return False
    ts = state.get("last_refresh_failure_epoch")
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        return False
    now = time.time() if now_epoch is None else float(now_epoch)
    return 0.0 <= (now - float(ts)) <= REFRESH_FAILURE_SKIP_WINDOW_SECONDS


def _extract_error_code(error_text):
    match = _CODE_RE.search(str(error_text))
    return int(match.group(1)) if match else None


def _is_refresh_auth_rejection(error_text):
    text = str(error_text)
    code = _extract_error_code(text)
    if code is not None and (code == 10007 or 40000 <= code < 50000):
        return True
    http_match = _HTTP_STATUS_RE.search(text)
    if http_match and int(http_match.group(1)) in (401, 403):
        return True
    return False


def _read_password(password_stdin, password_prompt):
    if password_stdin:
        line = sys.stdin.readline()
        if line == "":
            raise UserError("unexpected EOF reading password from stdin")
        value = line.rstrip("\r\n")
        if not value:
            raise UserError("empty password provided on stdin")
        return value
    if password_prompt:
        if not sys.stdin.isatty():
            raise UserError("--password requires a TTY (use --password-stdin for non-interactive input)")
        value = getpass.getpass("Mondo account password: ")
        if not value:
            raise UserError("empty password provided")
        return value
    return None


def _load_cached_session(token_file):
    path = Path(token_file).expanduser()
    if os.path.lexists(path) and path.is_symlink():
        raise UserError(f"refusing to read symlink token file: {path}")
    try:
        data = load_token_file(path)
    except UserError as exc:
        if "contains no access_token" not in str(exc):
            raise
        raw_data = _read_json_file(path, "token file", default={}) or {}
        refresh_token = raw_data.get("refresh_token") or None
        if refresh_token:
            return None, refresh_token
        return None, None
    if data is None:
        return None, None
    return data.get("access_token") or None, data.get("refresh_token") or None


class SessionManager:
    """Handles token loading, refresh-first renewal, cooldown guard, and password login."""

    def __init__(
        self,
        api,
        token_file,
        auth_state_path,
        email,
        login_region,
        password_stdin,
        password_prompt,
        auth_cooldown_minutes,
        force_auth,
        redactor,
    ):
        self.api = api
        self.token_file = Path(token_file)
        self.auth_state_path = Path(auth_state_path)
        self.email = email
        self.login_region = login_region
        self.password_stdin = password_stdin
        self.password_prompt = password_prompt
        self.auth_cooldown_minutes = auth_cooldown_minutes
        self.force_auth = force_auth
        self.redactor = redactor
        self._password_cache = None
        self._refresh_attempted = False
        self._password_login_attempted = False

    def _track_tokens(self):
        if self.api.token:
            self.redactor.add(self.api.token)
        if self.api.refresh_token:
            self.redactor.add(self.api.refresh_token)

    def _try_refresh(self):
        if not self.api.refresh_token or self._refresh_attempted:
            return False
        if (self.password_stdin or self.password_prompt) and _was_refresh_recently_rejected(
            self.auth_state_path, self.api.refresh_token
        ):
            self._refresh_attempted = True
            print(
                "skipping redundant /account/v1/login/refresh (already rejected in this cycle)",
                file=sys.stderr,
            )
            return False
        self._refresh_attempted = True
        try:
            self.api.refresh_session()
        except SessionExpired:
            _record_refresh_failure(self.auth_state_path, self.api.refresh_token)
            print(
                "session refresh via /account/v1/login/refresh expired/rejected; falling back if password auth is enabled",
                file=sys.stderr,
            )
            return False
        except UserError as exc:
            if _is_refresh_auth_rejection(str(exc)):
                _record_refresh_failure(self.auth_state_path, self.api.refresh_token)
                print(
                    "session refresh via /account/v1/login/refresh rejected; falling back if password auth is enabled",
                    file=sys.stderr,
                )
                return False
            raise
        self._track_tokens()
        save_token_file(self.token_file, self.api)
        _record_auth_success(self.auth_state_path)
        print("session refreshed via /account/v1/login/refresh", file=sys.stderr)
        return True

    def _try_password_login(self):
        if self._password_login_attempted:
            return False
        _check_auth_cooldown(
            self.auth_state_path,
            self.auth_cooldown_minutes,
            force_auth=self.force_auth,
        )
        if not (self.password_stdin or self.password_prompt):
            raise AuthRequiredError(
                "no valid session token and refresh unavailable/failed; "
                "re-run with --email and --password-stdin (or --password)"
            )
        if not self.email:
            raise UserError("--email is required when password login is needed")
        if self._password_cache is None:
            self._password_cache = _read_password(self.password_stdin, self.password_prompt)
            self.redactor.add(self._password_cache)
        self._password_login_attempted = True
        try:
            self.api.login_password(self.email, self._password_cache, self.login_region)
        except UserError as exc:
            err_text = str(exc)
            # Only record cooldown/latch once password verification or login exchange is reached;
            # pre-submission failures (e.g. network errors fetching /account/v1/rsa/pub-key)
            # do not submit credentials and should exit 1 without latching.
            if "/account/v1/rsa/pub-key" in err_text or "RSA public key" in err_text:
                raise
            code = _extract_error_code(err_text)
            failure_code = code if code is not None else "unknown"
            _record_auth_failure(
                self.auth_state_path,
                failure_code,
                self.auth_cooldown_minutes,
            )
            detail = "incorrect account or password (code=40021)" if failure_code == 40021 else f"code={failure_code}"
            raise AuthCooldownError(
                f"password login failed ({detail}); "
                f"auth-failure cooldown active for {self.auth_cooldown_minutes} min "
                f"in {self.auth_state_path}"
            ) from None
        self._track_tokens()
        save_token_file(self.token_file, self.api)
        _record_auth_success(self.auth_state_path)
        self._refresh_attempted = False
        print("session authenticated via password login and cached (mode 0600)", file=sys.stderr)
        return True

    def ensure_session(self):
        access_token, refresh_token = _load_cached_session(self.token_file)
        if access_token or refresh_token:
            self.api.token = access_token
            self.api.refresh_token = refresh_token
            self._track_tokens()
            if (self.password_stdin or self.password_prompt) and _was_refresh_recently_rejected(
                self.auth_state_path, refresh_token
            ):
                self._refresh_attempted = True
                self._try_password_login()
                return
            if access_token:
                print(
                    f"loaded cached session token from {self.token_file} (value never displayed)",
                    file=sys.stderr,
                )
                return
            if self._try_refresh():
                return
        self._try_password_login()

    def call(self, fn):
        try:
            return fn()
        except SessionExpired:
            pass
        if self._try_refresh():
            try:
                return fn()
            except SessionExpired:
                pass
        if self._try_password_login():
            try:
                return fn()
            except SessionExpired:
                pass
        raise AuthRequiredError("session expired or rejected and could not be renewed")


def summarize_catalog_row(row):
    """Build a strictly allowlisted catalog summary dict (ZERO ossPath/URLs/secrets)."""
    version = str(_first(row, "package_version", "version") or "unknown").strip() or "unknown"
    size = _parse_optional_int(_first(row, "file_size", "size"))
    status = _parse_optional_int(_first(row, "package_status", "status"))
    status_name = _first(row, "status_name")
    status_name = str(status_name).strip() if status_name is not None else None
    package_name = _first(row, "package_name")
    package_name = str(package_name).strip() if package_name is not None else None
    product = _first(row, "product_code", "package_name")
    product = str(product).strip() if product is not None else None
    board = _first(row, "board_id")
    board = str(board).strip() if board is not None else None
    batch = _first(row, "batch_id")
    batch = str(batch).strip() if batch is not None else None
    partition = _first(row, "mondo_partition_size")
    partition = str(partition).strip() if partition is not None else None
    published = _first(row, "publish_time", "create_time")
    published = str(published).strip() if published is not None else None
    sha256_raw = _first(row, "sha256", "sha_256")
    sha256_norm = str(sha256_raw).strip().lower() if sha256_raw is not None else ""
    sha256 = sha256_norm if _SHA256_HEX_RE.fullmatch(sha256_norm) else None
    package_id = _first(row, "package_id", "id")
    firmware_count = _parse_optional_int(_first(row, "firmware_count"))
    return {
        "package_id": package_id,
        "version": version,
        "package_name": package_name,
        "size": size,
        "status": status,
        "status_name": status_name,
        "product": product,
        "board": board,
        "batch": batch,
        "partition": partition,
        "published": published,
        "sha256": sha256,
        "firmware_count": firmware_count,
    }


def _row_identity_key(summary):
    sha256 = summary.get("sha256")
    if sha256:
        return f"sha256:{sha256}"
    return "|".join(
        [
            str(summary.get("version") or ""),
            str(summary.get("board") or ""),
            str(summary.get("partition") or ""),
            str(summary.get("package_id") or ""),
            str(summary.get("size") or ""),
        ]
    )


def _row_sort_key(summary):
    return (
        str(summary.get("version") or ""),
        str(summary.get("sha256") or ""),
        str(summary.get("board") or ""),
        str(summary.get("partition") or ""),
        str(summary.get("package_id") or ""),
    )


def fetch_all_packages(session, api, board_id="", batch_id="", partition_size="", page_size=50, max_pages=20):
    all_rows = []
    seen_fingerprints = set()
    page = 1
    truncated = False
    while page <= max_pages:
        current_page = page
        data = session.call(
            lambda p=current_page: api.list_packages(
                board_id=board_id,
                batch_id=batch_id,
                partition_size=partition_size,
                page=p,
                page_size=page_size,
            )
        )
        rows = extract_rows(data)
        if not rows:
            break
        added_this_page = 0
        for row in rows:
            summary = summarize_catalog_row(row)
            fingerprint = (
                _row_identity_key(summary),
                summary.get("status"),
                summary.get("status_name"),
                summary.get("published"),
            )
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)
            all_rows.append(row)
            added_this_page += 1
        if added_this_page == 0:
            break
        has_explicit_pagination = False
        if isinstance(data, dict):
            has_more = data.get("has_more")
            if has_more is None:
                has_more = data.get("has_next")
            if has_more is not None:
                has_explicit_pagination = True
                if has_more is False:
                    break
            total = _parse_optional_int(_first(data, "total", "total_count", "totalCount"))
            if total is not None:
                has_explicit_pagination = True
                if len(all_rows) >= total:
                    break
            total_pages = _parse_optional_int(_first(data, "total_pages", "totalPages", "pages"))
            if total_pages is not None:
                has_explicit_pagination = True
                if page >= total_pages:
                    break
        if not has_explicit_pagination and len(rows) < page_size:
            break
        if page == max_pages:
            truncated = True
            break
        page += 1
    return all_rows, truncated


def _extract_version_from_filename(filename):
    match = _VERSION_IN_NAME_RE.search(str(filename))
    return match.group(1) if match else "unknown"


def _scan_dir_for_archives(directory, source_kind, cached_by_path):
    """Discover verified firmware zip archives in a release or seed directory."""
    discovered = []
    root = Path(directory).expanduser()
    if not root.exists():
        print(f"warning: archive/seed directory does not exist, skipping: {root}", file=sys.stderr)
        return discovered
    if root.is_symlink() or not root.is_dir():
        print(f"warning: archive/seed path is not a regular directory, skipping: {root}", file=sys.stderr)
        return discovered

    candidate_dirs = [root]
    try:
        for child in sorted(root.iterdir()):
            if child.is_dir() and not child.is_symlink():
                candidate_dirs.append(child)
    except OSError:
        pass

    seen_zip_paths = set()

    for current_dir in candidate_dirs:
        prov_path = current_dir / "provenance.json"
        if prov_path.is_file() and not prov_path.is_symlink():
            try:
                prov = _read_json_file(prov_path, "provenance", default=None)
            except UserError:
                prov = None
            if prov:
                sha = str(_first(prov, "sha256_computed", "sha256") or "").strip().lower()
                expected_bytes = _parse_optional_int(_first(prov, "bytes_on_disk", "archive_bytes", "size"))
                zip_candidate = None
                for name_key in ("filename", "file_name"):
                    fname = prov.get(name_key)
                    if isinstance(fname, str) and fname.strip():
                        cand = current_dir / Path(fname).name
                        if cand.is_file() and not cand.is_symlink():
                            zip_candidate = cand
                            break
                if zip_candidate is None and isinstance(prov.get("output_file"), str):
                    cand = current_dir / Path(prov["output_file"]).name
                    if cand.is_file() and not cand.is_symlink():
                        zip_candidate = cand
                if zip_candidate is None:
                    zips = [p for p in sorted(current_dir.glob("*.zip")) if p.is_file() and not p.is_symlink()]
                    if len(zips) == 1:
                        zip_candidate = zips[0]
                if zip_candidate is not None and _SHA256_HEX_RE.fullmatch(sha):
                    try:
                        st = zip_candidate.stat()
                    except OSError:
                        st = None
                    if st is not None and (expected_bytes is None or st.st_size == expected_bytes):
                        resolved_zip = str(zip_candidate.resolve())
                        seen_zip_paths.add(resolved_zip)
                        version = str(prov.get("version") or "").strip() or _extract_version_from_filename(
                            zip_candidate.name
                        )
                        discovered.append(
                            {
                                "version": version,
                                "sha256": sha,
                                "md5": str(_first(prov, "md5_computed", "md5") or "").strip().lower() or None,
                                "size": st.st_size,
                                "mtime_ns": st.st_mtime_ns,
                                "status": _parse_optional_int(_first(prov, "status", "package_status")),
                                "status_name": _first(prov, "status_name"),
                                "product": _first(prov, "product", "package_name"),
                                "board": _first(prov, "board", "board_id"),
                                "partition": _first(prov, "partition", "mondo_partition_size"),
                                "source": source_kind,
                                "filename": zip_candidate.name,
                                "path": resolved_zip,
                                "release_dir": str(current_dir.resolve()) if source_kind == "downloaded" else None,
                                "archived_at_utc": _first(prov, "fetched_at_utc", "verified_utc"),
                            }
                        )

        try:
            zips = [p for p in sorted(current_dir.glob("*.zip")) if p.is_file() and not p.is_symlink()]
        except OSError:
            zips = []
        for zip_path in zips:
            resolved_zip = str(zip_path.resolve())
            if resolved_zip in seen_zip_paths:
                continue
            try:
                st = zip_path.stat()
            except OSError:
                continue
            cached = cached_by_path.get(resolved_zip)
            if (
                cached
                and cached.get("size") == st.st_size
                and cached.get("mtime_ns") == st.st_mtime_ns
                and cached.get("sha256")
            ):
                entry = dict(cached)
                entry["source"] = cached.get("source") or source_kind
                seen_zip_paths.add(resolved_zip)
                discovered.append(entry)
                continue
            computed_sha, computed_md5 = hash_file(zip_path)
            seen_zip_paths.add(resolved_zip)
            discovered.append(
                {
                    "version": _extract_version_from_filename(zip_path.name),
                    "sha256": computed_sha,
                    "md5": computed_md5,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "status": None,
                    "status_name": None,
                    "product": None,
                    "board": None,
                    "partition": None,
                    "source": source_kind,
                    "filename": zip_path.name,
                    "path": resolved_zip,
                    "release_dir": str(current_dir.resolve()) if source_kind == "downloaded" else None,
                    "archived_at_utc": None,
                }
            )
    return discovered


def _load_known_archives(archive_dir, prev_index, seed_dirs):
    """Build authoritative list of currently present archived & seeded releases."""
    cached_by_path = {}
    for list_key in ("archived", "seed_cache"):
        for item in prev_index.get(list_key) or []:
            if isinstance(item, dict) and item.get("path"):
                cached_by_path[str(item["path"])] = item

    merged = {}
    seed_cache_map = {}

    def register(entry):
        if entry.get("path"):
            seed_cache_map[str(entry["path"])] = {
                "path": str(entry["path"]),
                "size": entry.get("size"),
                "mtime_ns": entry.get("mtime_ns"),
                "sha256": entry.get("sha256"),
                "md5": entry.get("md5"),
                "version": entry.get("version"),
                "source": entry.get("source"),
            }
        sha = entry.get("sha256")
        key = f"sha256:{sha}" if sha else f"path:{entry.get('path')}"
        existing = merged.get(key)
        if existing is None:
            merged[key] = entry
        elif existing.get("source") != "downloaded" and entry.get("source") == "downloaded":
            merged[key] = entry

    # Keep previously indexed entries whose backing file still exists with matching size.
    for item in prev_index.get("archived") or []:
        if not isinstance(item, dict):
            continue
        p_str = item.get("path")
        if not p_str:
            continue
        p = Path(p_str)
        if p.is_symlink() or not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if item.get("size") is not None and st.st_size != item.get("size"):
            continue
        register(dict(item))

    # Auto-recognize existing releases inside <archive-dir>/releases/
    releases_root = Path(archive_dir) / "releases"
    if releases_root.is_dir() and not releases_root.is_symlink():
        for entry in _scan_dir_for_archives(releases_root, "downloaded", cached_by_path):
            register(entry)

    # Scan user-supplied --seed-dir directories
    seeded_count = 0
    for seed_dir in seed_dirs:
        for entry in _scan_dir_for_archives(seed_dir, "seed", cached_by_path):
            if entry.get("source") == "seed":
                seeded_count += 1
            register(entry)

    records = sorted(
        merged.values(),
        key=lambda e: (str(e.get("version") or ""), str(e.get("sha256") or "")),
    )
    seed_cache = sorted(seed_cache_map.values(), key=lambda e: str(e.get("path") or ""))
    return records, seeded_count, seed_cache


def _find_archived_match(summary, known_records):
    cand_sha = summary.get("sha256")
    if cand_sha:
        for rec in known_records:
            if rec.get("sha256") == cand_sha:
                return rec
        return None
    cand_ver = summary.get("version")
    cand_size = summary.get("size")
    if cand_ver and cand_ver != "unknown":
        if cand_size:
            for rec in known_records:
                if rec.get("version") == cand_ver and rec.get("size") == cand_size:
                    return rec
            return None
        for rec in known_records:
            if rec.get("version") == cand_ver:
                return rec
    return None


def compute_catalog_diff(prev_index, latest_summary, catalog_summaries):
    prev_latest = prev_index.get("latest") if isinstance(prev_index, dict) else None
    prev_catalog = prev_index.get("catalog") if isinstance(prev_index, dict) else None

    if prev_latest is None and prev_catalog is None:
        return {
            "changed": True,
            "event": "initial_snapshot",
            "changes": {
                "latest_changed": {"previous": None, "current": latest_summary},
                "added": catalog_summaries,
                "removed": [],
                "status_transitions": [],
                "metadata_changes": [],
            },
        }

    prev_latest = prev_latest if isinstance(prev_latest, dict) else None
    prev_catalog = prev_catalog if isinstance(prev_catalog, list) else []

    prev_latest_key = (
        (prev_latest.get("version"), prev_latest.get("sha256")) if prev_latest else None
    )
    curr_latest_key = (
        (latest_summary.get("version"), latest_summary.get("sha256")) if latest_summary else None
    )
    latest_changed = None
    if prev_latest_key != curr_latest_key:
        latest_changed = {"previous": prev_latest, "current": latest_summary}

    prev_map = {_row_identity_key(row): row for row in prev_catalog if isinstance(row, dict)}
    curr_map = {_row_identity_key(row): row for row in catalog_summaries}

    added = [curr_map[k] for k in sorted(curr_map.keys() - prev_map.keys())]
    removed = [prev_map[k] for k in sorted(prev_map.keys() - curr_map.keys())]

    status_transitions = []
    metadata_changes = []
    for key in sorted(curr_map.keys() & prev_map.keys()):
        old = prev_map[key]
        new = curr_map[key]
        if old.get("status") != new.get("status") or old.get("status_name") != new.get("status_name"):
            status_transitions.append(
                {
                    "version": new.get("version"),
                    "sha256": new.get("sha256"),
                    "from_status": old.get("status"),
                    "to_status": new.get("status"),
                    "from_status_name": old.get("status_name"),
                    "to_status_name": new.get("status_name"),
                }
            )
        elif old != new:
            metadata_changes.append(
                {
                    "version": new.get("version"),
                    "sha256": new.get("sha256"),
                    "previous": old,
                    "current": new,
                }
            )

    changed = bool(latest_changed or added or removed or status_transitions or metadata_changes)
    return {
        "changed": changed,
        "event": "catalog_changed" if changed else "no_change",
        "changes": {
            "latest_changed": latest_changed,
            "added": added,
            "removed": removed,
            "status_transitions": status_transitions,
            "metadata_changes": metadata_changes,
        },
    }


def _extract_release_manifest(zip_path, release_dir):
    """Best-effort extract 0000 release manifest TOML and produce a safe summary dict."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            target_info = None
            for info in infos:
                if info.is_dir():
                    continue
                base = Path(info.filename).name
                if _MANIFEST_MEMBER_RE.search(base) or base == "0000-release-manifest.toml":
                    target_info = info
                    break
            if target_info is None:
                return {"zip_member_count": len(infos), "manifest_found": False}
            if target_info.file_size > MAX_MANIFEST_BYTES:
                return {
                    "zip_member_count": len(infos),
                    "manifest_found": True,
                    "member_name": Path(target_info.filename).name,
                    "skipped_reason": f"member exceeds {MAX_MANIFEST_BYTES} byte safety cap",
                }
            with zf.open(target_info, "r") as zfp:
                raw_bytes = zfp.read(MAX_MANIFEST_BYTES + 1)
            if len(raw_bytes) > MAX_MANIFEST_BYTES:
                return {
                    "zip_member_count": len(infos),
                    "manifest_found": True,
                    "member_name": Path(target_info.filename).name,
                    "skipped_reason": f"member exceeds {MAX_MANIFEST_BYTES} byte safety cap",
                }
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        return {"manifest_found": False, "error": type(exc).__name__}

    member_name = Path(target_info.filename).name
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "zip_member_count": len(infos),
            "manifest_found": True,
            "member_name": member_name,
            "parsed": False,
        }

    manifest_out = Path(release_dir) / "0000-release-manifest.toml"
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        _atomic_write_text(manifest_out, text, mode=0o600)
        return {
            "zip_member_count": len(infos),
            "manifest_found": True,
            "member_name": member_name,
            "manifest_file": manifest_out.name,
            "parsed": False,
        }

    _atomic_write_text(manifest_out, text, mode=0o600)
    pkg_tbl = parsed.get("package") if isinstance(parsed.get("package"), dict) else {}
    firmwares = parsed.get("firmwares") if isinstance(parsed.get("firmwares"), list) else []
    parts = []
    for fw in firmwares:
        if not isinstance(fw, dict):
            continue
        parts.append(
            {
                "part": fw.get("part"),
                "device_type": fw.get("device_type"),
                "size": fw.get("size"),
                "required": fw.get("required"),
            }
        )
    return {
        "zip_member_count": len(infos),
        "manifest_found": True,
        "member_name": member_name,
        "manifest_file": manifest_out.name,
        "parsed": True,
        "package_version": pkg_tbl.get("version"),
        "package_id": pkg_tbl.get("package_id"),
        "created_at": pkg_tbl.get("created_at"),
        "firmware_entry_count": len(parts),
        "parts": parts,
    }


def _matches_staging_filter(summary, board_id, staging_product):
    if summary.get("status") != 2:
        return False
    row_board = summary.get("board")
    if board_id and row_board and row_board != board_id:
        return False
    row_product = summary.get("product") or summary.get("package_name")
    if staging_product and row_product and row_product.lower() != staging_product.lower():
        return False
    return True


def select_download_candidates(latest_raw, list_rows, args):
    """Return ordered list of raw package dicts to consider archiving."""
    if args.version:
        target_version = args.version.strip()
        matches = [
            row
            for row in list_rows
            if summarize_catalog_row(row).get("version") == target_version
        ]
        if not matches and isinstance(latest_raw, dict):
            if summarize_catalog_row(latest_raw).get("version") == target_version:
                matches.append(latest_raw)
        if not matches:
            available = sorted({summarize_catalog_row(r).get("version") for r in list_rows})
            raise UserError(
                f"requested --version {target_version!r} not found in catalog "
                f"(available: {', '.join(available) or 'none'})"
            )
        if len(matches) > 1:
            board_matches = [
                r
                for r in matches
                if summarize_catalog_row(r).get("board") in (None, args.board_id)
                and summarize_catalog_row(r).get("partition") in (None, args.partition_size)
            ]
            if board_matches:
                matches = board_matches
        return [matches[0]]

    candidates = []
    seen_keys = set()

    if isinstance(latest_raw, dict) and (latest_raw.get("oss_path") or latest_raw.get("ossPath")):
        summary = summarize_catalog_row(latest_raw)
        candidates.append(latest_raw)
        seen_keys.add(_row_identity_key(summary))

    if args.include_staging:
        staging_product = args.product_code or args.staging_product
        staging_rows = []
        for row in list_rows:
            summary = summarize_catalog_row(row)
            if not _matches_staging_filter(summary, args.board_id, staging_product):
                continue
            key = _row_identity_key(summary)
            if key in seen_keys:
                continue
            if not (row.get("oss_path") or row.get("ossPath")):
                continue
            seen_keys.add(key)
            staging_rows.append((summary, row))
        staging_rows.sort(
            key=lambda pair: (
                str(pair[0].get("published") or ""),
                str(pair[0].get("version") or ""),
            ),
            reverse=True,
        )
        candidates.extend(row for _, row in staging_rows)

    return candidates


def archive_package(session, api, raw_pkg, archive_dir, region, redactor, allow_unverified=False):
    """Download, verify, extract manifest, and atomically archive one firmware package."""
    summary = summarize_catalog_row(raw_pkg)
    version = summary["version"]
    expected_size = summary["size"]
    if expected_size is not None and expected_size <= 0:
        raise UserError(f"API reported non-positive package size ({expected_size}) for {version}")
    api_sha256 = summary["sha256"]
    if not api_sha256 and expected_size is None and not allow_unverified:
        raise UserError(
            f"refusing to archive {version} without API sha256 or file_size "
            "(pass --allow-unverified to override)"
        )

    sub_path = raw_pkg.get("oss_path") or raw_pkg.get("ossPath") or ""
    if not sub_path:
        raise UserError(f"package {version} metadata contains no download path")
    redactor.add(sub_path)

    dl_data = session.call(lambda: api.get_download_url(sub_path))
    url = dl_data.get("download_url") or dl_data.get("downloadUrl")
    if not url:
        raise UserError(f"getDownloadUrl response for {version} contained no download URL")
    redactor.add(url)
    validate_url(url, ("https",), "download_url")
    method = str(dl_data.get("method") or "GET").upper()
    if method != "GET":
        raise UserError(f"getDownloadUrl returned unsupported method {method}")
    signed_headers = dl_data.get("signed_headers") or dl_data.get("signedHeaders") or {}
    if not isinstance(signed_headers, dict):
        raise UserError("getDownloadUrl returned non-object signed_headers")
    for val in signed_headers.values():
        if isinstance(val, str) and val:
            redactor.add(val)

    print(
        f"archiving {version}: resolved presigned download URL"
        f"{describe_expiration(dl_data.get('expiration'))} (URL never printed)",
        file=sys.stderr,
    )

    sanitized_ver = _sanitize_filename_component(version) or "unknown"
    tmp_dir = _ensure_private_dir(Path(archive_dir) / "tmp")
    part_tag = _sanitize_filename_component(api_sha256[:12] if api_sha256 else sanitized_ver) or "download"
    part_path = tmp_dir / f"beni_firmware_{sanitized_ver}_{part_tag}.part"
    if not api_sha256 and os.path.lexists(part_path):
        if part_path.is_symlink():
            raise UserError(f"refusing to remove symlink part file: {part_path}")
        try:
            part_path.unlink()
        except OSError:
            pass

    final_size = download_package(url, signed_headers, part_path, expected_size)
    print("", file=sys.stderr)
    if expected_size is not None and final_size != expected_size:
        try:
            part_path.unlink()
        except OSError:
            pass
        raise UserError(
            f"size mismatch after download for {version}: {final_size:,} != {expected_size:,}"
        )

    computed_sha, computed_md5 = hash_file(part_path)
    if api_sha256 and computed_sha != api_sha256:
        try:
            part_path.unlink()
        except OSError:
            pass
        raise UserError(
            f"sha256 mismatch for {version}: computed {computed_sha}, expected {api_sha256}"
        )

    filename = f"beni_firmware_{sanitized_ver}_{computed_sha[:12]}.zip"
    releases_root = _ensure_private_dir(Path(archive_dir) / "releases")
    release_dir = _ensure_private_dir(releases_root / f"{sanitized_ver}_{computed_sha[:12]}")
    target_zip = release_dir / filename
    if os.path.lexists(target_zip) and target_zip.is_symlink():
        raise UserError(f"refusing to replace symlink target: {target_zip}")

    os.chmod(part_path, 0o600)
    os.replace(part_path, target_zip)

    manifest_summary = _extract_release_manifest(target_zip, release_dir)
    _, fetched_at_utc = _utc_now()
    provenance = {
        "version": version,
        "package_name": summary["package_name"],
        "product": summary["product"],
        "board": summary["board"],
        "batch": summary["batch"],
        "partition": summary["partition"],
        "status": summary["status"],
        "status_name": summary["status_name"],
        "published": summary["published"],
        "file_size_api_reported": expected_size,
        "bytes_on_disk": final_size,
        "sha256_api_reported": api_sha256,
        "sha256_computed": computed_sha,
        "sha256_verified": bool(api_sha256 and computed_sha == api_sha256),
        "md5_computed": computed_md5,
        "region": region,
        "fetched_at_utc": fetched_at_utc,
        "filename": filename,
        "manifest_summary": manifest_summary,
    }
    _atomic_write_json(release_dir / "provenance.json", provenance, mode=0o600)

    st = target_zip.stat()
    record = {
        "version": version,
        "sha256": computed_sha,
        "md5": computed_md5,
        "size": final_size,
        "mtime_ns": st.st_mtime_ns,
        "status": summary["status"],
        "status_name": summary["status_name"],
        "product": summary["product"],
        "board": summary["board"],
        "partition": summary["partition"],
        "source": "downloaded",
        "filename": filename,
        "path": str(target_zip.resolve()),
        "release_dir": str(release_dir.resolve()),
        "archived_at_utc": fetched_at_utc,
    }
    return record, provenance


def print_dry_run(args, base_url, archive_dir, state_dir, token_file):
    plan = {
        "status": "dry_run",
        "network_calls": 0,
        "region": args.region,
        "base_url": base_url,
        "login_region": args.login_region,
        "archive_dir": str(archive_dir),
        "state_dir": str(state_dir),
        "token_file": str(token_file),
        "lock_file": str(state_dir / "sync.lock"),
        "auth_state_file": str(state_dir / "auth-state.json"),
        "auth_cooldown_minutes": args.auth_cooldown_minutes,
        "force_auth": bool(args.force_auth),
        "check_only": bool(args.check_only),
        "include_staging": bool(args.include_staging),
        "target_version": args.version,
        "max_downloads": args.max_downloads,
        "page_size": args.page_size,
        "seed_dirs": [str(Path(d).expanduser()) for d in args.seed_dir],
        "latest_query": {
            "route": LATEST_ROUTE,
            "board_id": args.board_id,
            "batch_id": args.batch_id,
            "mondo_partition_size": args.partition_size,
            "product_code": args.product_code,
        },
        "list_query": {
            "route": LIST_ROUTE,
            "board_id": args.list_board_id,
            "batch_id": args.list_batch_id,
            "mondo_partition_size": args.list_partition_size,
            "page_size": args.page_size,
            "max_pages": args.max_pages,
        },
        "auth_flow": [
            "1. Acquire non-blocking exclusive flock on sync.lock",
            "2. Reuse cached session-token.json (mode 0600)",
            "3. On expiry, refresh via POST /account/v1/login/refresh FIRST",
            "4. Before password login, enforce auth-state.json cooldown guard (code=40021)",
            "5. Never log or store passwords, tokens, ossPath, or presigned URLs",
        ],
    }
    print(json.dumps(plan, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--region", choices=sorted(REGIONS), default="us", help="vendor API region (default: us)")
    parser.add_argument("--base-url", default=None, help="override API base URL (testing)")
    parser.add_argument("--email", default=None, help="Mondo account email (needed only if password login runs)")
    parser.add_argument(
        "--password-stdin",
        action="store_true",
        help="read one password line from stdin ONLY if token is missing and refresh fails",
    )
    parser.add_argument(
        "--password",
        action="store_true",
        help="prompt interactively on a TTY ONLY if token is missing and refresh fails",
    )
    parser.add_argument("--login-region", default="US", help="region field for login routes (default: US)")
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=DEFAULT_ARCHIVE_DIR,
        help=f"local firmware archive root (default: {DEFAULT_ARCHIVE_DIR})",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help=f"lock and auth-state directory (default: {DEFAULT_STATE_DIR})",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="session token cache path (default: <state-dir>/session-token.json, mode 0600)",
    )
    parser.add_argument(
        "--seed-dir",
        action="append",
        default=[],
        help="existing verified firmware directory to index for deduplication (repeatable)",
    )
    parser.add_argument(
        "--include-staging",
        action="store_true",
        help="also archive unpublished (status=2) matching-board/lz110 builds from package/list",
    )
    parser.add_argument(
        "--staging-product",
        default=DEFAULT_STAGING_PRODUCT,
        help=f"product filter for --include-staging when --product-code is unset (default: {DEFAULT_STAGING_PRODUCT})",
    )
    parser.add_argument(
        "--max-downloads",
        type=int,
        default=DEFAULT_MAX_DOWNLOADS,
        help=f"maximum new firmware packages to download per run (default: {DEFAULT_MAX_DOWNLOADS})",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="archive a specific firmware version from package/list (e.g. V26.11.19.01)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="query latest + list, update index.json and catalog-history.jsonl, download nothing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="make zero network calls and zero writes; print plan JSON and exit 0",
    )
    parser.add_argument(
        "--auth-cooldown-minutes",
        type=int,
        default=DEFAULT_AUTH_COOLDOWN_MINUTES,
        help=f"refuse password login attempts for N minutes after code=40021 (default: {DEFAULT_AUTH_COOLDOWN_MINUTES})",
    )
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="allow archiving a package when the API provides neither sha256 nor file_size",
    )
    parser.add_argument(
        "--force-auth",
        action="store_true",
        help="override active auth-failure cooldown guard (manual recovery only)",
    )
    parser.add_argument("--board-id", default=DEFAULT_BOARD_ID, help=f"board id for latest (default: {DEFAULT_BOARD_ID})")
    parser.add_argument("--batch-id", default=DEFAULT_BATCH_ID, help=f"batch id for latest (default: {DEFAULT_BATCH_ID})")
    parser.add_argument(
        "--partition-size",
        default=DEFAULT_PARTITION_SIZE,
        help=f"partition size for latest (default: {DEFAULT_PARTITION_SIZE})",
    )
    parser.add_argument("--product-code", default=None, help="optional product_code for latest")
    parser.add_argument("--device-sn", default=None, help="optional device_sn for latest")
    parser.add_argument("--list-board-id", default="", help="board_id filter for package/list (default: empty = all)")
    parser.add_argument("--list-batch-id", default="", help="batch_id filter for package/list (default: empty = all)")
    parser.add_argument(
        "--list-partition-size",
        default="",
        help="mondo_partition_size filter for package/list (default: empty = all)",
    )
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE, help=f"package/list page size (default: {DEFAULT_PAGE_SIZE})")
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES, help=f"safety cap on package/list pages (default: {DEFAULT_MAX_PAGES})")
    return parser


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.password_stdin and args.password:
        raise UserError("choose only one of --password-stdin / --password")
    if args.max_downloads < 0:
        raise UserError("--max-downloads must be >= 0")
    if args.page_size <= 0:
        raise UserError("--page-size must be a positive integer")
    if args.max_pages <= 0:
        raise UserError("--max-pages must be a positive integer")
    if args.auth_cooldown_minutes < 0:
        raise UserError("--auth-cooldown-minutes must be >= 0")

    base_url = validate_url((args.base_url or REGIONS[args.region]).rstrip("/"), ("http", "https"), "--base-url")
    archive_dir = _check_safe_storage_path(args.archive_dir, "--archive-dir", forbid_git=True)
    state_dir = _check_safe_storage_path(args.state_dir, "--state-dir", forbid_git=True)
    token_file = _check_safe_storage_path(
        args.token_file if args.token_file is not None else (state_dir / "session-token.json"),
        "--token-file",
        forbid_git=True,
    )

    if args.dry_run:
        print_dry_run(args, base_url, archive_dir, state_dir, token_file)
        return EXIT_OK

    redactor = set()
    lock = SyncLock(state_dir / "sync.lock")
    if not lock.acquire():
        print(f"another beni_firmware_sync instance holds {lock.lock_path}; exiting cleanly", file=sys.stderr)
        print(
            json.dumps(
                {
                    "status": "locked",
                    "locked": True,
                    "lock_file": str(lock.lock_path),
                },
                indent=2,
            )
        )
        return EXIT_OK

    try:
        _ensure_private_dir(archive_dir)
        _ensure_private_dir(state_dir)
        auth_state_path = state_dir / "auth-state.json"
        index_path = archive_dir / "index.json"
        history_path = archive_dir / "catalog-history.jsonl"

        api = MondoAPI(base_url)
        session = SessionManager(
            api=api,
            token_file=token_file,
            auth_state_path=auth_state_path,
            email=args.email,
            login_region=args.login_region,
            password_stdin=args.password_stdin,
            password_prompt=args.password,
            auth_cooldown_minutes=args.auth_cooldown_minutes,
            force_auth=args.force_auth,
            redactor=redactor,
        )
        session.ensure_session()

        latest_raw = session.call(
            lambda: api.latest_package(
                args.board_id,
                args.batch_id,
                args.partition_size,
                args.product_code,
                args.device_sn,
            )
        )
        if isinstance(latest_raw, dict):
            raw_oss = latest_raw.get("oss_path") or latest_raw.get("ossPath")
            if raw_oss:
                redactor.add(str(raw_oss))

        list_rows, catalog_truncated = fetch_all_packages(
            session=session,
            api=api,
            board_id=args.list_board_id,
            batch_id=args.list_batch_id,
            partition_size=args.list_partition_size,
            page_size=args.page_size,
            max_pages=args.max_pages,
        )
        for row in list_rows:
            raw_oss = row.get("oss_path") or row.get("ossPath")
            if raw_oss:
                redactor.add(str(raw_oss))

        latest_summary = summarize_catalog_row(latest_raw) if isinstance(latest_raw, dict) else None
        catalog_summaries = sorted(
            (summarize_catalog_row(row) for row in list_rows),
            key=_row_sort_key,
        )

        prev_index = _read_json_file(index_path, "index", default={}) or {}
        known_records, seeded_count, seed_cache = _load_known_archives(archive_dir, prev_index, args.seed_dir)

        _, checked_at_utc = _utc_now()
        if catalog_truncated:
            print(
                f"warning: package/list hit --max-pages={args.max_pages} cap; "
                "skipping catalog diff/history update to avoid false removals",
                file=sys.stderr,
            )
            diff = {
                "changed": False,
                "event": "truncated_skipped",
                "changes": {
                    "latest_changed": None,
                    "added": [],
                    "removed": [],
                    "status_transitions": [],
                    "metadata_changes": [],
                },
            }
            stored_catalog = prev_index.get("catalog") if isinstance(prev_index.get("catalog"), list) else catalog_summaries
            stored_latest = prev_index.get("latest") if isinstance(prev_index.get("latest"), dict) else None
        else:
            diff = compute_catalog_diff(prev_index, latest_summary, catalog_summaries)
            if diff["changed"]:
                history_entry = {
                    "recorded_at_utc": checked_at_utc,
                    "event": diff["event"],
                    "region": args.region,
                    "latest": latest_summary,
                    "catalog_count": len(catalog_summaries),
                    "changes": diff["changes"],
                }
                _append_jsonl(history_path, history_entry, mode=0o600)
            stored_catalog = catalog_summaries
            stored_latest = latest_summary

        def write_index():
            payload = {
                "schema_version": 1,
                "last_sync_utc": checked_at_utc,
                "region": args.region,
                "latest": stored_latest,
                "catalog": stored_catalog,
                "archived": known_records,
                "seed_cache": seed_cache,
            }
            _atomic_write_json(index_path, payload, mode=0o600)

        write_index()

        downloaded = []
        skipped_archived = []
        deferred = 0

        if not args.check_only:
            candidates = select_download_candidates(latest_raw, list_rows, args)
            for cand in candidates:
                cand_summary = summarize_catalog_row(cand)
                existing = _find_archived_match(cand_summary, known_records)
                if existing is not None:
                    skipped_archived.append(
                        {
                            "version": cand_summary["version"],
                            "sha256": cand_summary["sha256"] or existing.get("sha256"),
                            "source": existing.get("source"),
                        }
                    )
                    continue
                if len(downloaded) >= args.max_downloads:
                    deferred += 1
                    continue
                record, _ = archive_package(
                    session=session,
                    api=api,
                    raw_pkg=cand,
                    archive_dir=archive_dir,
                    region=args.region,
                    redactor=redactor,
                    allow_unverified=args.allow_unverified,
                )
                known_records = [
                    r for r in known_records if r.get("sha256") != record["sha256"]
                ]
                known_records.append(record)
                known_records.sort(
                    key=lambda e: (str(e.get("version") or ""), str(e.get("sha256") or ""))
                )
                seed_cache = [
                    s for s in seed_cache if s.get("path") != record["path"]
                ]
                seed_cache.append(
                    {
                        "path": record["path"],
                        "size": record["size"],
                        "mtime_ns": record["mtime_ns"],
                        "sha256": record["sha256"],
                        "md5": record["md5"],
                        "version": record["version"],
                        "source": record["source"],
                    }
                )
                write_index()
                downloaded.append(
                    {
                        "version": record["version"],
                        "sha256": record["sha256"],
                        "bytes_on_disk": record["size"],
                        "release_dir": record["release_dir"],
                        "filename": record["filename"],
                    }
                )

        summary_out = {
            "status": "ok",
            "checked_at_utc": checked_at_utc,
            "region": args.region,
            "check_only": bool(args.check_only),
            "archive_dir": str(archive_dir),
            "latest": latest_summary,
            "catalog_count": len(catalog_summaries),
            "catalog_truncated": catalog_truncated,
            "catalog_changed": diff["changed"],
            "changes_summary": {
                "event": diff["event"],
                "latest_changed": diff["changes"]["latest_changed"] is not None,
                "added_count": len(diff["changes"]["added"]),
                "removed_count": len(diff["changes"]["removed"]),
                "status_transitions_count": len(diff["changes"]["status_transitions"]),
                "metadata_changes_count": len(diff["changes"]["metadata_changes"]),
            },
            "seeded_count": seeded_count,
            "downloaded": downloaded,
            "skipped_already_archived": skipped_archived,
            "deferred_by_max_downloads": deferred,
        }
        print(json.dumps(summary_out, indent=2))
        return EXIT_OK
    except AuthCooldownError as exc:
        print(_sanitize_error_msg(str(exc), redactor), file=sys.stderr)
        return EXIT_AUTH_COOLDOWN
    except AuthRequiredError as exc:
        print(_sanitize_error_msg(str(exc), redactor), file=sys.stderr)
        return EXIT_AUTH_REQUIRED
    except (UserError, OSError) as exc:
        print(_sanitize_error_msg(str(exc), redactor), file=sys.stderr)
        return EXIT_ERROR
    finally:
        lock.release()


def main():
    try:
        rc = run()
    except KeyboardInterrupt:
        sys.exit("\ninterrupted")
    except AuthCooldownError as exc:
        print(_sanitize_error_msg(str(exc)), file=sys.stderr)
        sys.exit(EXIT_AUTH_COOLDOWN)
    except AuthRequiredError as exc:
        print(_sanitize_error_msg(str(exc)), file=sys.stderr)
        sys.exit(EXIT_AUTH_REQUIRED)
    except (UserError, OSError) as exc:
        print(_sanitize_error_msg(str(exc)), file=sys.stderr)
        sys.exit(EXIT_ERROR)
    except Exception as exc:
        print(f"internal error ({type(exc).__name__})", file=sys.stderr)
        sys.exit(EXIT_ERROR)
    sys.exit(rc)


if __name__ == "__main__":
    main()
