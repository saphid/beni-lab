# What this Beni exposes over Wi-Fi

## On the robot, November 19 (UTC)

| What we checked | What actually came back |
|---|---|
| Camera, session starting 10:22:21 | 1,206 H.265 frames, all 960 × 720. All 1,269 Annex-B NAL headers found had HEVC layer ID 0. This is one observed video stream, not a census of physical sensors. The 10:10 session decoded 1920 × 1440. Resolution alone cannot identify the camera. |
| Status, same session | One Zenoh peer. Subscribed to `device/status/**` for 12 seconds. Zero status sample callbacks while the transport remained active. |
| Tracking and video performance, session starting 10:24:22 | One peer. Subscribed separately to `device/data/tracking/target_data` and `device/data/vt/perf_data` for ten seconds. Zero samples on each. These are outside the status wildcard. |
| Advertised capabilities | [98 distinct inbound `device/` names](wifi-advertised-topics-2026-11-19.txt): 66 `cmd`, 29 `status`, 2 `data`, 1 `security`. Exactly the same set appears in the [November 17 capture](robot-link-2026-11-17/zenoh-session-declarations.jsonl). Many `cmd` names are **responses**, not requests. |
| Battery | The earlier [PMU-only subscription](battery-2026-11-19.md) also returned zero samples. No robot or accessory battery percentage verified. |

These were local Wi-Fi sessions. They sent normal session management, subscriptions and seed/acknowledgement heartbeats. No stick frames, movement, photo/record commands, microphone activation, settings changes, authentication attempts, malformed inputs or public relay. The clients exited. Zero samples in these windows does not tell us whether normal pairing, app mode, a state change or another condition is required. Local raw evidence on the lab host: `~/.cache/beni-lab/link/wifi-capabilities-20261119T102221Z-AhiOH6/` and `~/.cache/beni-lab/link/wifi-data-20261119T102422Z-jPxQ7W/`. The private footage is not included here.

## Hardware versus data in the Android app

Mondo's [product description](https://www.mondorobotics.com/zh-cn/pages/beni-camera-robot) distinguishes the gimbal camera from front and rear perception hardware; its [manufacturer campaign](https://www.kickstarter.com/projects/228081765/mondo-beni-worlds-first-vlogging-robot) also describes binocular sensing. This supports multiple physical sensors, **not** independently selectable Wi-Fi streams. No named raw left/right, rear, depth-image or point-cloud feed appeared in the 98 declarations. Stream IDs or other operating modes could exist outside this observation.

The following come from qualified fields in the actual Android 1.0.85 `libapp.so` (see [binary provenance](battery-2026-11-19.md)), not a lower-version API spec or readings from the robot. `strings -el` recovers the field names; `nm -D --defined-only` and `c++filt` on `libmondo_native.so` expose the receive callbacks.

| Capability | App evidence | Interpretation |
|---|---|---|
| Video and stills | `CameraStatusData.vt_width`, `vt_height`, `vt_bitrate`, `vt_frame_rate`; separate `cur_rec_width`, `cur_rec_height`, `cur_snap_width`, `cur_snap_height`; lux, exposure, EIS and zoom fields | Transmission settings are distinct from recording and photo settings. A resolution change is not proof of switching lenses. |
| Obstacle perception and body state | `RobotStatusData.obstacle_dis`, `pitch_angle`, `roll_angle`, `gimbal_angle`, `velocity`, session/trip odometry; `SchedulerStatusData.obstacle_avoidance_flags` | Evidence for processed distance and robot state, not raw sensor images or a map. Units not established by names. |
| Tracked subjects | `TrackingTargetDataData.target_count`, `TrackingTargetInfo.id`, `center_pos_x`, `center_pos_y`, `width`, `height`; tracking status also has target type, horizontal distance/speed and UWB-follow state | A promising route to **bounding boxes**, not necessarily a second image. No coordinates, units or samples observed. |
| Link performance | `VtPerfDataData.fps`, `rssi`, `video_delay`, `tx_bitrate`, `rx_bitrate`, throughput and connection-state fields | Would permit robot-reported diagnostics; don't substitute PC-side signal strength for robot RSSI. |
| Audio | Separate `native_rx_audio_callback` and `native_rx_video_callback`; `MicStatusData.input_level`, `input_valid`, `record_audio_enabled` | App has audio reception and mic status code. No live audio verified in this test. Opus stereo references describe audio, not stereo vision. |
| Storage, media and health | `StorageStatusData` includes internal/SD total and used space, SD status and transfer speed; media catalog changes, health snapshots/events and OTA progress were advertised | Not a successful listing, file download, fault read or update. No storage or OTA action issued. |
| Other advertised families | PMU, UWB remote, joystick, camera capture controls and replay catalog, game/tug, scheduler, accessory activation, language, microphone lists and learning-policy status | See the full list for exact names. A command response name does not prove entitlement to use its operation. |

## Repository scope

- [beni-control](https://github.com/Riti0208/beni-control): local hardware receiver at `384db55` verifies video; simulator and mock-robot outputs are not physical telemetry. Its `docs/apk-comms.md` describes Android **1.0.35**, not the 1.0.85 binary examined above.
- [bobot](https://github.com/meatspace2k4/bobot): owner reports real head/drive controls with physical remote-assisted stand-up and H.265 video. Its iPhone capture notes describe additional TLS connections and encrypted app traffic. Neither a successful retail media download nor an independent raw sensor feed was demonstrated here. Motion was not retested.
- [OpenBeni](https://github.com/Mondo-Robotics/open-beni) provides models/policies and simulation. The Microduck repos in this workspace cover different hardware. Neither is evidence that Beni's physical sensors can be read over Wi-Fi.

## Offline robustness check (not firmware fuzzing)

`python3 -B tools/check_wifi_framing.py` runs against the checked-out Python UCP packet splitter, entirely in memory. It checked 10,000 intact synthetic datagrams and 10,000 final-packet truncations against expected boundaries. For 20,000 bit-mutation/noise cases, 9,228 decoded completely, 428 returned a packet prefix plus trailing bytes, and 10,344 returned no packet. All preserved byte boundaries and round trips without unexpected exceptions. This checks framing, not payload semantics or the robot's response. **No fuzz input went to Beni.**

To distinguish physical cameras on this setup without commanding motion, compare the already verified live view while briefly occluding each lens individually with a card. A stream changing identifies a contributing lens for that mode; no change does not prove the sensor is unused internally. A second useful test is a normally paired app showing tracking overlays, compared against a timestamped read-only session; don't infer bounding-box values from the schema alone.
