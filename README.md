# Beni Lab

Hardware, autonomy and spatial-intelligence projects for **Beni**, the LZ110 wheeled-leg quadruped companion robot
by Mondo Robotics.

> Unofficial hobby project. It is not affiliated with or endorsed by Mondo Robotics. It drives a real robot around
> real people: read the safety invariants in [`beni-droid/AGENTS.md`](beni-droid/AGENTS.md) before you run anything
> against hardware.

## Projects

- [`beni-droid/`](beni-droid/) is the companion runtime. It has two layers:
  - **System 1** is a fast local reflex: 2.5D depth MPPI navigation, adaptive rug locomotion, ArUco + VLoc
    localization, and wake-word-free addressee detection.
  - **System 2** is optional and asynchronous: an LLM for spatial understanding and custom multi-step instructions.

  It ships with a simulator, so `scripts/dev` and `scripts/smoke` run fully offline.
- [`beni-scanner/`](beni-scanner/) is a supervised multi-room 3D scan capture and export pipeline. It feeds Beni's
  metric Frame-A map.
- [`dock-design/`](dock-design/) holds the BeniDock charging dock, versions v1–v18. It has parametric CAD and build
  scripts, STLs, PCBs (gerbers, BOM and CPL for JLCPCB), interlock firmware, and design specs.
- [`firmware/`](firmware/) is reverse-engineering research on Beni's own OTA firmware and encrypted control
  protocol: interoperability tools (an MD-TS end-to-end client, telemetry decoder, offline virtual robot, firmware
  verifier), the architecture and catalog analysis, and SHA-256 inventories. The vendor's firmware images are not
  redistributed here; see [`firmware/README.md`](firmware/README.md).

## Architecture at a glance

| Service | Default | Role |
| --- | --- | --- |
| `beni-droid` | `:8485` | Runtime: 20 Hz navigation, ArUco 6-DoF, YuNet head-gaze, addressee detection, safety interlocks, web console (`/`, `/floorplan`, `/trackpad`). |
| Local STT | `:8486` | `beni_droid.local_stt_server` (Parakeet, no cloud STT). |
| Local VLM | `:8487` | Small vision-language model, e.g. Gemma on MLX. |
| Local VLoc + depth | `:8488` | `beni_droid.local_vloc_server`: 6-DoF visual localization (DINOv2 + DISK + LightGlue + PnP) and metric depth (Depth-Anything-V2 Metric Indoor). |
| System 2 (optional) | — | Any OpenAI-compatible endpoint (`BENI_SYSTEM2_API_BASE` + `BENI_SYSTEM2_API_KEY`). |

All services default to `127.0.0.1`. To run them on other hosts, point the `BENI_*` URL variables at those hosts
([`beni-droid/README.md`](beni-droid/README.md#configuration)).

## Your data stays local

Beni learns who lives with it from a household roster: names, roles, age groups and heights. It also stores camera
frames, voiceprints and maps. None of this belongs in git:

- The roster is a JSON file outside the repo (`BENI_HOUSEHOLD_FILE`, or `household.json` in the data dir). Its
  format is in [`beni-droid/README.md`](beni-droid/README.md#household-roster). The bundled
  `household.example.json` is a fictional family for the simulator and the tests. The live service refuses to
  start on it.
- Runtime data (`beni-droid/data/`), scans (`beni-scanner/scans/`), `.env` files and `household.json` are
  gitignored.

## Connecting to Beni

Beni runs a Wi-Fi SoftAP at `192.168.7.0/24`, with the robot at `192.168.7.1` and UCP on `:8010`. The runtime needs
a route to that network. Either join the SoftAP directly, or use a small Linux box that joins the SoftAP and NATs it
onto your LAN, then add a static route on the host that runs `beni-droid`.

The one-time button pairing runs over BLE. Beni advertises service `0000fff0` with the name `Beni-<id>`, and only
while no app is connected over Wi-Fi. Until the controller identity is paired, the app falls back to direct UCP
plaintext mode. In that mode driving works, but `/status/robot/status` never arrives, so posture, IMU, height and
`obstacle_dis` are all missing, and navigation fails with "Could not stand up".

## Hardware notes (LZ110)

- It has two balancing wheels and can't strafe. Yaw steering runs on `lx` (`rx=0`) through
  `DroidExecutor.apply_drive_axes()`.
- Suspension height is set through the joystick height field:
  - `0.52` is normal,
  - `0.82` grips rugs,
  - `0.92` climbs over lips.
- The speed-gear encoding is unverified. beni-droid writes bits 54–55, while nebi's SpeedGear uses bits 56–57.
  `beni-droid/scripts/gear_probe.py` measures which one the firmware's `sport_mode` follows.
- All coordinates share one right-handed metric **Frame A**: `+X` east, `+Y` north, `+Z` up, with yaw
  counter-clockwise.

## License

[MIT](LICENSE).

`dock-design/ref/open-beni/` contains meshes and textures from
[Mondo-Robotics/open-beni](https://github.com/Mondo-Robotics/open-beni). They are MIT-licensed, and that license is
in [`dock-design/ref/open-beni/LICENSE`](dock-design/ref/open-beni/LICENSE). The MakerWorld reference mesh used for
dock fit checks is not included; see [`dock-design/ref/makerworld/README.md`](dock-design/ref/makerworld/README.md).
