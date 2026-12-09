#!/usr/bin/env bash
# Daily Mondo Beni firmware watcher/archiver wrapper for systemd --user.
#
# First attempts sync using the cached session token (and /account/v1/login/refresh
# if expired) with no password. ONLY if the script exits with code 3
# (EXIT_AUTH_REQUIRED — session missing/unrefreshable and NOT in cooldown) does this
# wrapper run $BENI_PASSWORD_CMD and stream its output in-memory over a pipe into
# `beni_firmware_sync.py --password-stdin`.
#
# Never stores or prints passwords or tokens.

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SYNC_SCRIPT="${SCRIPT_DIR}/beni_firmware_sync.py"
PYTHON_BIN="${BENI_PYTHON_BIN:-python3}"

# Credentials for a re-login (only needed when the cached session token is gone, exit 3).
# BENI_EMAIL      - the Mondo account email (or pass --email).
# BENI_PASSWORD_CMD - a command that prints the account password to stdout, e.g. your
#                   own secret-manager read ("op read op://.../password", "pass show ...",
#                   "cat ~/.config/beni/password"). Leave empty to disable auto re-login.
PASSWORD_CMD="${BENI_PASSWORD_CMD:-}"

DEFAULT_SEED_DIRS=(
  "${HOME}/.local/share/beni-lab/firmware-capture-20261120/verified"
  "${HOME}/.local/share/beni-lab/firmware-live-20261206"
)

SEED_ARGS=()
for seed_dir in "${DEFAULT_SEED_DIRS[@]}"; do
  if [[ -d "$seed_dir" && ! -L "$seed_dir" ]]; then
    SEED_ARGS+=(--seed-dir "$seed_dir")
  fi
done

has_email=0
has_password_flag=0
for arg in "$@"; do
  case "$arg" in
    --email|--email=*)
      has_email=1
      ;;
    --password-stdin|--password)
      has_password_flag=1
      ;;
  esac
done

EMAIL_ARGS=()
if [[ "$has_email" -eq 0 && -n "${BENI_EMAIL:-}" ]]; then
  EMAIL_ARGS+=(--email "$BENI_EMAIL")
  has_email=1
fi

# Pass 1: use cached token or refresh token; no password unless a re-login is needed.
set +e
"$PYTHON_BIN" -I "$SYNC_SCRIPT" "${SEED_ARGS[@]}" "${EMAIL_ARGS[@]}" "$@"
rc=$?
set -e

if [[ "$rc" -eq 0 ]]; then
  exit 0
fi

# Exit 3 = EXIT_AUTH_REQUIRED (token missing/unrefreshable, NOT in auth cooldown).
# Exit 4 = EXIT_AUTH_COOLDOWN (do NOT retry or touch the secret store).
if [[ "$rc" -ne 3 || "$has_password_flag" -eq 1 ]]; then
  exit "$rc"
fi

if [[ "$has_email" -eq 0 ]]; then
  echo "beni-firmware-sync: a re-login is needed but no account email is set (BENI_EMAIL or --email)" >&2
  exit 1
fi
if [[ -z "$PASSWORD_CMD" ]]; then
  echo "beni-firmware-sync: a re-login is needed but BENI_PASSWORD_CMD is not set; pass --password-stdin or set it" >&2
  exit "$rc"
fi

# Pass 2: stream the password in-memory via a pipe straight into --password-stdin.
# Capture PIPESTATUS so an early clean Python exit (e.g. lock held or refresh succeeded)
# does not fail the unit due to the producer receiving SIGPIPE (141).
set +e
eval "$PASSWORD_CMD" \
  | "$PYTHON_BIN" -I "$SYNC_SCRIPT" "${SEED_ARGS[@]}" "${EMAIL_ARGS[@]}" --password-stdin "$@"
pipe_status=("${PIPESTATUS[@]}")
set -e
if [[ "${pipe_status[1]}" -ne 0 && "${pipe_status[0]}" -ne 0 && "${pipe_status[0]}" -ne 141 ]]; then
  echo "beni-firmware-sync: BENI_PASSWORD_CMD failed (rc=${pipe_status[0]})" >&2
fi
exit "${pipe_status[1]}"
