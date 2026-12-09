# Beni Room Scanner

Guided connection studio and autonomous room-scanning web app for the Beni robot, built on [`nebi-lib`](https://github.com/lukaville/nebi) (`AsyncNebiClient`, `NebiBleClient`, `MockNebiRobot`) and FastAPI.

## Features

- **Connection Studio**: Live Bluetooth + LAN + SoftAP + USB-C discovery radar, host readiness diagnostics, 6-stage live pipeline, interactive **3–5s physical button hold** prompt for first-time BLE pairing, copyable hotspot credentials fallback, and 1-click **3D Simulator** mode.
- **Autonomous Room Scanner**:
  - **Full Room Explorer**: Automatically stands Beni up, runs 360° camera sweeps at multiple stations, picks open obstacle-free corridors between stations, and guards transit with live ultrasonic obstacle checks.
  - **360° Panorama**: Stationary full-circle sweep with optional up/down gimbal elevation passes.
  - **Manual Guided Capture**: Drive with on-screen D-pad or quick actions and snap waypoints or 360° sweeps anywhere.
- **Spatial Scan Explorer**:
  - Interactive zoomable **2D Top-Down Room Map** showing stations, robot path, obstacle hits, clickable camera FOV cones, and AI-detected people/pets.
  - Feathered **360° Stitched Panorama Viewer** (drag-to-pan per station + JPG download).
  - Filterable **Captured Frames Gallery** + full-resolution **Lightbox** with AI detection overlays.
  - Persistent scan library (`scans/`) with **Floorplan PNG** and **Export ZIP** downloads.

## Setup

```bash
cd beni-scanner            # from your checkout of this repo
uv venv && uv pip install -e '.[dev]'    # or: python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

## Run

```bash
.venv/bin/beni-scanner --host 127.0.0.1 --port 8484
```

Use `--host 0.0.0.0` only if other devices on your network should reach the UI. To start pre-connected to the
built-in 3D simulator:

```bash
.venv/bin/beni-scanner --host 127.0.0.1 --port 8484 --sim
```

## Unattended scan from a Mac

`scripts/mac/run_wrapper.sh` joins the robot's own hotspot, runs `scripts/mac/run_scan.py`, and always rejoins your
Wi-Fi afterwards. It reads `BENI_SOFTAP_SSID` (the robot hotspot, `Beni-XXXXXX`), `BENI_HOME_SSID` (the network to
return to) and `BENI_MAC_SCAN_DIR` (default `~/beni-mac-scan`); see the header of the script for the expected layout.
`scripts/house_map_ctl.py` drives a whole-house mapping run through a local beni-droid service and writes to
`scans/` (override with `BENI_SCAN_ROOT`).

## Tests

```bash
.venv/bin/pytest -q
```
