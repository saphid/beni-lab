#!/bin/bash
# Unattended scan from a Mac: join the robot's SoftAP, run run_scan.py, then always rejoin the home Wi-Fi.
# Needs (env): BENI_SOFTAP_SSID (the robot's hotspot, e.g. "Beni-XXXXXX"), BENI_HOME_SSID (your Wi-Fi to return to).
# Layout: $BENI_MAC_SCAN_DIR (default ~/beni-mac-scan) holds wifi_helper (built from wifi_helper.swift), run_scan.py,
# .venv, pkg/ (PYTHONPATH with beni_scanner + nebi) and a 0600 .beni_pass file with the SoftAP password (deleted on exit).
set -u
BASE="${BENI_MAC_SCAN_DIR:-$HOME/beni-mac-scan}"
OUT="$BASE/out"
PASS_FILE="$BASE/.beni_pass"
HOME_SSID="${BENI_HOME_SSID:?set BENI_HOME_SSID to the Wi-Fi network to return to}"
ROBOT_SSID="${BENI_SOFTAP_SSID:?set BENI_SOFTAP_SSID to the robot hotspot name (Beni-XXXXXX)}"
mkdir -p "$OUT"
rm -f "$OUT/done.marker" "$OUT/summary.json"

log() {
  echo "[$(date -u +%H:%M:%S)] $*"
}

# Back on a normal network: en0 has an IPv4 address that is neither the robot's SoftAP subnet nor link-local.
on_home_wifi() {
  ifconfig en0 | grep "inet " | grep -vqE "inet (192\.168\.7\.|169\.254\.)"
}

restore_wifi() {
  rm -f "$PASS_FILE"
  if on_home_wifi; then
    log "Already on home Wi-Fi"
    touch "$OUT/done.marker"
    return 0
  fi
  log "Restoring Wi-Fi back to $HOME_SSID ..."
  "$BASE/wifi_helper" disassociate 2>&1 || true
  sleep 1
  networksetup -setairportnetwork en0 "$HOME_SSID" 2>&1 || true
  for i in $(seq 1 10); do
    if on_home_wifi; then
      log "Home Wi-Fi restored"
      break
    fi
    sleep 1
  done
  if ! on_home_wifi; then
    log "Cycling airport power to force auto-rejoin ..."
    networksetup -setairportpower en0 off 2>&1 || true
    sleep 2
    networksetup -setairportpower en0 on 2>&1 || true
    for i in $(seq 1 15); do
      if on_home_wifi; then
        log "Home Wi-Fi restored after power cycle"
        break
      fi
      sleep 1
    done
  fi
  ifconfig en0 | grep "inet " || true
  touch "$OUT/done.marker"
  log "Wrapper complete."
}

trap restore_wifi EXIT INT TERM

# Independent hard 115-second failsafe watchdog
(
  sleep 115
  if ! on_home_wifi; then
    "$BASE/wifi_helper" disassociate >/dev/null 2>&1 || true
    networksetup -setairportnetwork en0 "$HOME_SSID" >/dev/null 2>&1 || true
    sleep 4
    if ! on_home_wifi; then
      networksetup -setairportpower en0 off >/dev/null 2>&1 || true
      sleep 2
      networksetup -setairportpower en0 on >/dev/null 2>&1 || true
    fi
  fi
) </dev/null >/dev/null 2>&1 &

log "Starting unattended Beni scan on $(hostname)"
"$BASE/wifi_helper" status || true

log "Scanning & joining $ROBOT_SSID ..."
if ! "$BASE/wifi_helper" join "$ROBOT_SSID" "$PASS_FILE" 2>&1; then
  log "ERROR: failed to join $ROBOT_SSID"
  exit 1
fi
rm -f "$PASS_FILE"

log "Waiting for DHCP IP on 192.168.7.x ..."
for i in $(seq 1 12); do
  if ifconfig en0 | grep -q "inet 192\.168\.7\."; then
    ifconfig en0 | grep "inet "
    break
  fi
  sleep 1
done

ping -c 3 -W 1000 192.168.7.1 2>&1 || true

log "Running run_scan.py (max 68s) ..."
PYTHONPATH="$BASE/pkg" perl -e 'alarm shift; exec @ARGV' 68 \
  "$BASE/.venv/bin/python" -u "$BASE/run_scan.py" 2>&1 || log "run_scan.py exited with status $?"

log "Exiting wrapper (trap will restore Wi-Fi) ..."
