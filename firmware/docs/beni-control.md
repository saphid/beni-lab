# Beni control guide

Status as investigated on November 19, 2026. Choose the row for the operation you want. A camera frame proves video reception; a declared topic proves a name was advertised; neither proves the robot accepted a command.

For cameras, sensor telemetry, audio, storage and tracking, see the [Wi-Fi inventory, Android field names and live subscription results](../evidence/wifi-capabilities-2026-11-19.md).

For the hardware-facing view, see [sensors, outputs and evidence of control](sensors-and-outputs.md), including the 11-topic live read and the distinction between robot and accessory outputs.

For OTA, see [firmware delivery evidence](../evidence/firmware-delivery-2026-11-19.md) and the [verified iPhone package and offline contents](../evidence/firmware-contents-2026-11-20.md). For an independent client and firmware feasibility, see the [implementation guide](independent-beni.md).

| Goal | Path | Evidence and limit |
|---|---|---|
| Drive, track, film | Pair the Mondo phone app normally; use Pilot Mode for manual control or the supplied motion tracker. See Mondo’s [Pilot and tracker tutorials, EP4–6](https://www.mondorobotics.com/pages/support/product-tutorials). | Manufacturer-supported. The [app](https://www.mondorobotics.com/pages/app) also provides live view and recording. Use a fully assembled, untethered robot in clear space for movement; do not test motion in the wheel-off USB setup. |
| Use a gamepad or automate the phone UI | Use a supported Bluetooth gamepad via the companion app ([manufacturer specs](https://www.mondorobotics.com/zh-cn/pages/beni-camera-robot)). For UI automation the Android phone, **not Beni**, is the ADB target; first verify that ordinary app control works. | A phone-mediated route is not a robot shell. No end-to-end phone automation or gamepad test on this unit is recorded here. |
| Work on PC controls without hardware | Use the [local simulator commands](../README.md#start-here). The robot endpoint for this setup is loopback UDP port 9870; stop with Space and quit with Esc. | Simulator only. [OpenBeni](https://github.com/Mondo-Robotics/open-beni) supplies models and policies, not a verified retail firmware installer. |
| Receive physical camera video on a PC | See the [Wi-Fi session and saved camera frame](../evidence/robot-link-2026-11-17/README.md). The linked `beni-control` checkout on the lab host at `384db55` can save H.265. | Lab verified. `beni-real --video` appends to the specified path and **also sends controller heartbeats**; it is not a passive sniffer. Review the [controller loop](../repos/beni-control/src/beni_control/real_main.py) before use. Do not point teleop at it while intending to use the simulator. |
| Drive from a PC | [bobot](https://github.com/meatspace2k4/bobot) reports physical remote-assisted stand-up followed by gamepad drive and head control over Wi-Fi. | Owner-reported, not locally reproduced. Our seated test did not move Beni. The authors distinguish working drive/video from protected app commands and telemetry. Do not expose a robot controller or camera relay on a public network. |
| Inspect telemetry capabilities | Read the [saved session](../evidence/robot-link-2026-11-17/zenoh-session-declarations.jsonl) and [transport analysis](../evidence/robot-link-2026-11-17/zenoh-over-ucp.md) offline. | Lab verified session establishment and declarations. Plain version/identity requests received no reply; no verified application telemetry read follows from the declarations. |
| Check the robot battery | See the [live PMU subscription and app field names](../evidence/battery-2026-11-19.md). | Beni advertised the power-management status topic but sent no sample in ten seconds. The motion tracker and microphone have separate battery fields. |
| Copy recordings | On the Mac the retail USB connection mounted `Beni` as an ExFAT volume. Copy wanted recordings from `DCIM`, then eject the volume before disconnecting. | Lab observed media, not a firmware filesystem. The one-byte `.internal-recovery.*` file seen on this unit was not a recovery image. |
| Inspect USB identity | On the Mac run `ioreg -r -n 'Beni AfterSales Auth' -c IOUSBHostDevice -w0 -l -d 2`. For a portable offline check, use the fixture command below. | Lab saw `3a29:0013`, one `Authorized Debug` configuration. Interfaces 0 and 1 are grouped: 0 has two bulk endpoints, 1 has none of its own; 2 is mass storage. No standard ADB, USB serial console, or alternate identity was observed. The recorded blocked reconnect lasted only 2.4 seconds after the second enumeration. |
| Diagnose, update, or install firmware | For a retail fault, use [Mondo after-sales support](https://www.mondorobotics.com/pages/support/warranty-policy). See the [APK, service-client and driver investigation](../evidence/usb-debug-2026-11-19.md). | No verified owner USB service client, firmware image download, firmware shell, or custom-policy installation procedure. Ask whether Mondo supplies a read-only diagnostic client for this exact configuration. Do not treat a filename, USB label, or SDK proposal as an installer. |

## What other investigators demonstrated

- **Physical Beni:** [bobot](https://github.com/meatspace2k4/bobot) is the strongest independent evidence here for PC control of actual hardware. Its authors describe the initial state, input device, and observed motion. That is different from a successful Wi-Fi handshake or a simulator responding to the same controls.
- **Controller development:** [Riti0208/beni-control](https://github.com/Riti0208/beni-control) separates the simulated controller, mock robot and physical backend. Record which backend was used. This lab's camera fix lives in the adjacent checkout, not in this parent repository.
- **Simulation, not hardware access:** [Samge0/motrixlab-beni](https://github.com/Samge0/motrixlab-beni) ports Beni's velocity-tracking task to another simulator. It is useful for testing a policy without moving a real robot, not evidence that the policy can be installed on retail Beni.
- **Comparable USB devices:** [gPhoto's camera guide](https://gphoto.sourceforge.io/doc/manual/using-gphoto2.html) separates port discovery, model detection and an actual capability query. [OpenKinect](https://github.com/OpenKinect/libfreenect) documents capabilities by observable output, such as receiving RGB and depth frames. Apply that evidence standard here, not those projects' device-specific drivers or commands. The missing evidence for Beni USB is a known client returning an identifiable result, such as the firmware version, on the service interface rather than over Wi-Fi.

## Reproduce the offline USB check

From a clean checkout with Python 3, no other packages or hardware are needed:

```sh
python3 -B tools/check_usb_descriptors.py
```

The [fixture](../evidence/beni-usb-descriptors.txt) contains only the saved configuration and BOS (capability) blocks, no device serial or media. The runner checks the original topology, every strict truncation and every single-byte substitution, then runs 10,000 seeded multi-splice cases per block. Splices repair the outer total-length field so malformed inner records reach the decoder. It never opens a device or socket.

On this run, 704 of the 20,000 splice cases decoded and 19,296 were rejected by length checks; none raised an unexpected exception. This is a bounds check on the **host parser**, not a semantic USB conformance test and not fuzzing of the robot. Counts for the earlier substitution campaign are in the [USB investigation](../evidence/usb-debug-2026-11-19.md#offline-descriptor-checks).
