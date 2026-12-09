# Beni: sensors, outputs and evidence of control

Retail Beni, November 19, 2026. **Received** means data from this physical unit. **Declared** means Beni named a topic, not that it delivered a value. **App** means a field or feature exists in Mondo Android 1.0.85. **Model** means OpenBeni's simulator, not a retail interface. No capability below was exercised by moving the robot or changing settings in this investigation.

## Paired iPhone display, November 19

The Mondo 1.0.105 device drawer showed `Beni-000000`, `Local Connected`, and **45%**, then **44%** at approximately 22:01 AEDT (11:01 UTC). The same card showed **35% at 22:12 AEDT**. This was the number beside the battery icon on the robot card, not the iPhone's status indicator and not a decoded PMU packet. The displayed charge fell during observation; charging status, adapter output and the cause of the drop are unknown.

The paired app showed a live image in portrait and landscape. Its Video Settings panel showed 16:9 selected (also offered 9:16), 4K selected (also 3K and 1080p), and 60 fps selected (also 30). These are recording choices, not measured preview resolution. Capture settings showed pre-record disabled, level enabled and Standard EIS. The Display tab showed Stability First selected rather than Clarity First and target-frame overlays enabled. No explicit lens/source selector was visible in the inspected More Functions, App Setting, Video Settings, Capture or Display screens. A second sensor feed was not demonstrated. No robot or camera setting was changed.

With Charles 1.7.1 active on that iPhone, its session search returned no visible match for `192.168.7.1` before or after the live-view check, and none for `mondorobotics.com` afterward. Other hosts were present; no unrelated request details were opened. This is an observation about the proxy log, not proof that Mondo sent no traffic: the lab has separately verified the local UDP/UCP video path. A separate USB remote-interface packet count did not run because macOS denied capture permission. No packet trace was obtained; the temporary interface was removed.

## What the robot returned in the direct Wi-Fi test

From 10:32:43 to 10:32:55 UTC, the lab host was a peer of Beni over `wlo1` and subscribed to **11 exact names** under `device/status/`: `camera/status`, `pmu/osd_status`, `robot/status`, `tracking/status`, `scheduler/status`, `storage/status`, `audio/status`, `mic/status`, `uwb/rc_status_list`, `rc/joystick_raw`, and `hms/active_snapshot`. **Zero samples on each.** The link was up at both five and ten seconds. Silence is not an error response and does not establish why a value was not published.

Across the full 21-second bridge run (not just the subscription window), Beni returned 1,205 reassembled UCP type-1 video messages (15,756,569 payload bytes), 42 type-0 messages and 109 type-3 messages. The host counted, but did not save or decode, the video in this run. Among the inbound session frames were the same [98 advertised names](../evidence/wifi-advertised-topics-2026-11-19.txt). There were no motor, light, sound, recording, configuration, or authentication commands. The bridge sent normal handshake, subscription and seed/ack traffic; this was a **live read test, not firmware fuzzing**. A malformed input cannot be assumed read-only.

Raw local session on the lab host: `~/.cache/beni-lab/link/sensors-20261119T103241Z-fmmfxR/` (`samples.log`, `bridge.log`, `frames.jsonl`). SHA-256 of `frames.jsonl`: `07990749a34ea4e9e4a8793c105e5055709be142e6d10708a41318b9f1aeac30`.

## Inputs and derived readings

| Input | Best evidence | Wi-Fi result / limitation |
|---|---|---|
| Gimbal camera and body perception sensors | Manufacturer distinguishes filming from obstacle perception. The model names a body camera `depth_front`. | **Received:** one H.265 live view at 960×720 and, in another session, 1920×1440. Lens identity not independently established. No separately named left, right, rear, depth or point-cloud feed in the 98 declarations. |
| Exposure and illumination | App: camera lux, exposure, shutter, ISO, white balance and stabilization status. | No live lux/exposure value. Camera-derived lux does not prove a dedicated light sensor. |
| Obstacle distance | App: `RobotStatusData.obstacle_dis`; scheduler obstacle-avoidance flags. | Processed distance/status, not a ranging image; sensor technology and units not established by these fields. |
| Subject detection and tracking | App: target count, IDs, box centers and dimensions, target type, horizontal speed/distance and UWB-follow state. | Declared target-data and tracking-status topics; [separate target subscription](../evidence/wifi-capabilities-2026-11-19.md) produced zero samples. |
| Inertial sensing and odometry | Model: body and head accelerometers, gyros and orientation, plus base velocity. App: pitch, roll, gimbal angle, speed and trip/session odometry. | Processed state fields, not confirmed raw IMU, encoder, motor-current or torque streams. The model does not prove a particular physical IMU count. |
| UWB tracker, remote and buttons | Manufacturer lists a motion tracker; app: receiver type/index, RSSI, accessory battery and charging, joystick input, calibration and function-key mode. | Remote/joystick topics declared, zero live samples. Tracker charge is not Beni's charge. A Bluetooth game controller is an app input, not a sensor inside Beni. |
| Microphone / audio input | App: audio receive callback, microphone source, input validity/level, recording flag, and saved accessory list. | Audio and mic topics declared; no verified live audio or level. Internal mic count, raw channels and physical source not established. |
| Power, storage, diagnostics | App: robot state of charge, power bits, abnormal flags, internal/SD usage, media-catalog changes, health snapshots/events. | Paired app displayed 35% at 22:12 AEDT; direct Wi-Fi subscription returned no battery sample. No charging state, storage capacity reading or fault report verified. |
| Radio and video-link diagnostics | App: connection state, RSSI, bitrates, throughput, frame rate and delay. | Wi-Fi association and video received; no sample on the earlier exact video-performance subscription. Host-measured signal strength is not robot-reported RSSI. |
| Game telemetry | App: tug force for two participants, rope position/velocity and timing. | Game/tug status declared. Could be calculated game state; no evidence of a physical load cell or exposed force sensor. |

## Outputs and controls

| Output or control | What supports it | What is not established |
|---|---|---|
| Wheels, leg posture and head/gimbal movement | Manufacturer pilot/tracker modes; `bobot` reports owner-tested remote-assisted driving and head control. Model has two wheel axes, four leg axes, head yaw and roll. | Not individually verified Wi-Fi actuators; a model motor is not a supported retail torque command. No actuation attempted. |
| Video preview, capture and recording | Live preview received. App distinguishes preview, still and record dimensions, frame rates, zoom, EIS, presets, manual exposure, pre-record and trajectory replay. | No shutter, recording, zoom, replay or source-switch commands sent. A setting named “mode” is not evidence of a selectable body camera. |
| Speaker / voice | App speaker-play response and voice-language capability; robot declared speaker/audio responses. | Playback and language selection were not exercised. Audio playback is distinct from microphone capture. |
| LEDs and panel | `bobot` catalogs an LED-control topic. Beni declared panel-mode query/control response names. | No LED command, panel change or independently addressed light verified. `pnl` alone does not establish an arbitrary pixel display or the meaning of a mode. |
| Remote haptics | App has separate vibration get/set response levels; corresponding response names were declared. | Accessory output, not a verified chassis vibration motor. Not activated. |
| Follow, games and policy modes | Tracking controls and game, scheduler, snapback, tug and learning-policy status are named. | High-level behaviors, not extra physical actuators or evidence that a user can upload a retail policy. No mode change tested. |
| Media, storage and outbound telemetry | Camera preview and topic declarations received. Media catalog, storage operations, health reports and link statistics are named. | No verified Wi-Fi file export, SD write or flash/update operation in this check. USB media access is separate. |

No verified raw radar, LiDAR, GNSS, magnetometer, ultrasonic, touch/bumper, thermal-imaging or force-array **Wi-Fi stream** was identified in these sources. That is not a claim those parts are absent. The lowest-risk way to identify the live-view lens is a stationary individual lens-cover test. For the battery or an accessory, a timestamped reading in a normally paired app is a better next comparison than more unauthenticated subscriptions.

Sources: [Mondo product description](https://www.mondorobotics.com/zh-cn/pages/beni-camera-robot), [Mondo support](https://www.mondorobotics.com/zh-cn/pages/support), [OpenBeni model](../repos/open-beni/assets/beni_base/mjcf/beni.xml) at `4545b86`, [bobot topic catalog](https://github.com/meatspace2k4/bobot/blob/main/topics.md), [local APK findings and previous Wi-Fi trials](../evidence/wifi-capabilities-2026-11-19.md), and [battery-field provenance](../evidence/battery-2026-11-19.md).
