# Independent Beni app and firmware: what can run today

## App: working simulation backend

From the lab repo, with the populated `beni-control` virtual environment and its OpenBeni assets, run:

```sh
repos/beni-control/.venv/bin/python tools/beni_sim_console.py --steps 50 --vx 0.15 --head-yaw 0.1
```

This creates a fresh in-process MuJoCo simulation; it never opens a socket or imports a physical robot transport. It accepts forward speed (`m/s`), yaw rate (`rad/s`), head yaw, body pitch and roll (`rad`), and height (`m`). The controller applies policy limits and velocity slew limits. Each JSON result labels its source, requested command, simulated time, all named model sensors, and positions and velocities for eight simulated joints. The 50-step smoke run covered 0.5 simulated seconds and returned 23 scalar readings across seven sensors: base and head acceleration, angular rate, and quaternion, plus base linear velocity. The named model camera is not in this numeric sensor array. No battery percentage, camera image, or raw physical measurement is fabricated.

## App: retail hardware permissions and evidence

For offline work without a device, the [JSONL replay utility](beni-replay.md) preserves each snapshot's original source and never executes saved commands. The [inventory checker](firmware-inventory-check.md) validates the published release metadata without needing the private firmware ZIP.

| Capability | App design decision | Test that would justify enabling it |
|---|---|---|
| Camera preview | Keep replay and live video separate. One previously verified H.265 preview does not enumerate every lens. | Supported paired transport and a stationary per-lens cover test; label source and timestamp. |
| Power and tracking | Represent unknown values as unavailable, not zero. Keep accessory charge separate from robot charge. | Timestamped paired robot reading and matching documented third-party sample; app-only UI observations are not a telemetry API. |
| IMU, joint states, odometry | Expose measured values with units, reference frame, source, and age. Never display simulated ground truth as retail telemetry. | A documented read endpoint plus a repeatable correlation against an independent observation. |
| Motion, head, recording, LEDs, audio, haptics | Gate each output independently; a device model, firmware string, or advertised name is not a write capability. No write transport in this prototype. | Supported SDK, paired authorization with a stated scope, documented limits, explicit operator action and stop-on-disconnect behavior. |

Split a future app into `Simulator`, `Replay`, and `Paired hardware` adapters. Give each a capability list; default absent capabilities to disabled. Record request, acknowledgement, and observation separately. Deliver a replay dashboard and read-only pairing before enabling physical writes. See the [sensor/output evidence matrix](sensors-and-outputs.md) for individual claims and their limits.

## Firmware: separate a developer build from a retail install

The archive is a **binary update**, not a reproducible source or board-support release. Start an independent firmware version on a supported development board or virtual target, not by modifying the retail package. Own the application and telemetry schema; use an appropriately licensed OS/BSP for that exact board. Build a signed image from pinned sources, publish an SBOM and hashes, and test upgrade, interrupted upgrade, and rollback on the development target. Keep power management and motion disabled until drivers, units, limits, and watchdogs have hardware validation. The simulator app can run against recorded sensor data before any board is attached.

For retail deployment, the missing deliverables are a documented board revision and peripheral map, redistributable drivers/firmware, a vendor-authorized installation or developer-signing route, and a tested recovery path for the multi-controller system. No such route was demonstrated by our archive inspection. The [OpenBeni project](https://github.com/Mondo-Robotics/open-beni) provides a model, training source, and policy export; exporting a policy is not equivalent to installing a replacement OS. Do not assume the retail ZIP, its audio/models, or its binaries inherit the simulation project's license. There is no tested custom retail firmware or all-sensors retail adapter in this repo.
