# Physical Beni link from the lab host (2026-11-17)

the lab host joined Beni's own Wi-Fi (`Beni-000000`, robot at 192.168.7.1) on `wlo1`. No phone was on that network.

## Verified on the robot

- **UCP and video.** `ucp:sync` gets `ucp:ack`. Beni then streams H.265 at 960×720 and about 60 fps as reliable UCP type 1. [beni-camera-first-frame.jpg](beni-camera-first-frame.jpg) is a frame from that stream.
- **beni-control fix.** beni-control acknowledged only packets that arrived exactly in order, so one lost packet stalled the stream. The fix and a regression test are commit `384db55` on the local branch `the lab host-hardware` in `../beni-control`; 38 tests pass. `beni-real --video PATH` saves the camera stream.
- **Zenoh session.** Beni opens a Zenoh session over UCP type 3 once the link is opened with `A4` + generation. The `A7` data frames must carry the same generation. Beni is a zenoh-pico peer: it subscribes to `app/**` and declares 99 `device/...` keys ([zenoh-session-declarations.jsonl](zenoh-session-declarations.jsonl)). The wire spec reverse-engineered from the official app is in [zenoh-over-ucp.md](zenoh-over-ucp.md).
- **Unencrypted requests.** Plain protobuf requests (`ping`, `get_version`, `robot/sn`, `device_activation_state`) got no reply. That fits [meatspace2k4/bobot](https://github.com/meatspace2k4/bobot)'s capture showing that the app's commands and telemetry are end-to-end encrypted with a pairing key provisioned over BLE or the cloud.
- **Driving.** With Beni sitting, gentle turns did not move it. That held for beni-control's control word, for the app's captured idle frame, and with the "pilot" bit set. bobot stands Beni with the **physical remote** first, and its unencrypted stick frames then drive it.

## To drive Beni

1. Take the phone off Beni's Wi-Fi.
2. Stand Beni up with its remote. Make sure it is unplugged from USB and has clear floor around it.
3. Send the app-format stick frames from the lab host: `~/.cache/beni-lab/tools/stick_test.py` (gentle) or bobot's SDK.

Standing Beni up or reading its telemetry from software needs the pairing key. That is the next problem to solve.

OpenBeni (`repos/open-beni`) has no real-robot interface. It supplies the model and policy used by beni-control's simulator.
