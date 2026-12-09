# Mondo Android firmware download attempt — 2026-11-20

**Result:** No firmware was obtained. The official app crashed before a firmware screen could be used. No request URL, candidate version, firmware size, digest, or payload was observed. Nothing was sent to or installed on Beni.

On the Apple Silicon MacBook Pro, `adb devices -l` initially listed no devices. I created a separate Pixel 6 AVD (`BeniLab35`, Android 15 / API 35, Google APIs, ARM64) using the Mac's existing SDK licenses. The AVD booted with hardware acceleration. The unmodified APK matched the lab copy: `com.mondorobotics.mondo.app`, version `1.0.85` (1000085), SHA-256 `5e245c0353d25bac4cdf37182cc8a617d93c2d1a0832501b3dbce144d0e33412`. This digest identifies the **app**, not the firmware.

`adb install` returned `Success`. On each of two launches of the declared main activity, `am start -W` returned `Status: ok`, but the process exited three seconds later. Android's crash buffer showed `SIGSEGV (SEGV_MAPERR)` at `0x3dc` for the Mondo process both times (PIDs 3320 and 4067). Activity Manager recorded two `APP CRASH(NATIVE)` exits; the Android launcher was foreground afterward. The public Downloads directory was empty. These observations establish a reproducible startup failure on this AVD, **not** its cause, an authentication failure, or that the vendor has no release available.

The task emulator was shut down; its setup remains on the Mac under `~/Library/Caches/beni-lab/android`. The next independent test is the unmodified app on a physical Android handset using the owner's normal session. Check for a download-only offer before any action to transfer or install an update. No physical Android handset appeared in the Mac's ADB list during this test.
## Physical handset follow-up — November 20, 01:00 UTC

The MacBook Pro and the lab host listed no ADB device or advertised ADB mDNS service. USB inventories on the fleet hosts and nursedroid did not identify an Android handset; the lab host's RNDIS device exposed Ethernet interfaces only. The MacBook Air was not inspected (SSH denied). Tailscale listed a Pixel 3 as offline, last seen July 28, 2026 at 22:11 UTC. This is not a power-state reading. No app was launched on a physical phone; no firmware was obtained.

T3 watch owner: this beni-lab thread. Watch ID: `scheduled-task:command:mcp:a6f834c0-ed55-4a1e-8968-8ab7230c9525:schedule-task:beni-android-handset-nov20-watch`. Resume on an authorized physical Android handset; use download-only. First scheduled check November 20 at 05:00 UTC; interval four hours; maximum three scheduled checks. Scheduled checks used: **0/3**.

## Second emulator — November 20, 01:44 UTC

The handset watch was paused before its first run. A fresh Pixel 7 profile (`BeniLabPlay36`) booted Android 16 / API 36 on ARM64 with Google's Play Store image, build type `user`. ADB verified the Play Store was installed. This run used automatic graphics selection rather than forcing software rendering. The US download linked by Mondo's app page still reported the same APK size and ETag as the local copy. No APK or device identity was modified.

Installation succeeded. Android accepted the main activity launch, but the app process (PID 3081) exited after three seconds. The crash buffer recorded `SIGSEGV (SEGV_MAPERR)` at `0x3dc`, the same signature as on the Android 15 image. Activity Manager recorded `APP CRASH(NATIVE)` and the home launcher resumed. The Downloads directory was empty, and the task emulator was shut down. Firmware Center was not reached, no firmware request or payload was observed, and no robot operation was performed. This does not identify the cause or establish that every emulator fails.

The [firmware delivery note](firmware-delivery-2026-11-19.md) now links the vendor manual and its documented download-only workflow; that evidence is independent of these runtime failures.

## Play distribution check — November 20

On the same Android 16 Play Store emulator, opening `market://details?id=com.mondorobotics.mondo.app` explicitly in `com.android.vending` launched Play's `UnauthenticatedMainActivity`. The screen offered **Sign in**; it showed neither a Mondo install button nor an incompatibility message. The Play-delivered app was not installed or tested. The emulator was then shut down.

The [public US Google Play listing](https://play.google.com/store/apps/details?id=com.mondorobotics.mondo.app&hl=en&gl=US) identifies Mondo Robotics as publisher. Its public page metadata contained `1.0.105` next to SDK values `37` and `26` (`8.0`). In contrast, `aapt dump badging` on the official website APK reports `1.0.85`, min SDK `26`, target SDK `37`, native ABI `arm64-v8a`. The store listing's version is not a measurement of what Google would deliver to this particular emulator. The [vendor FAQ](https://www.mondorobotics.com/pages/app) specifies Android **phones** running Android 9 or later. None of these sources promises emulator support.
### Target SDK control — November 20, 02:04 UTC

A fresh Pixel 7 Google APIs emulator (`BeniLabTarget37`) reported SDK `37` and ABI `arm64-v8a`, matching the website APK's target and native ABI. Installation succeeded. The app (PID 2886) again exited after three seconds with `SIGSEGV (SEGV_MAPERR)` at `0x3dc`; the Android launcher resumed. Downloads was empty. The emulator was shut down. Matching the target SDK did not resolve the startup failure. The crash signature alone does not distinguish an app defect, a dependency failure, or deliberate emulator handling. No firmware or OTA URL was obtained.
### Physical Pixel 3 and same-package emulator control — November 20, 03:09 UTC

The owner's USB-authorized Pixel 3 was awake and unlocked on Android 12. Mondo was not installed. Google Play offered **Install** and delivered `com.mondorobotics.mondo.app` version `1.0.105` (`1000105`); Android reported installer `com.android.vending`, min SDK 29, target SDK 37. The min SDK of this installed variant is not the website APK's min SDK. The declared main activity started. After the nearby-devices permission, the app reached its United States login screen, offering verification-code or password login and an agreement to terms. No owner session was present, and no matching Mondo credential was found in the accessible Apps and Common Web vaults. The phone was left at login. No sign-up, pairing, transfer, or upgrade was started; neither a package offer nor firmware bytes were observed.

For a control, only the four installed **application APKs** (base, ARM64, English, xxhdpi; no private account data) were copied from the phone to private storage on the Mac. They installed successfully together in the task Android 16 Play Store emulator after removing its old website build. The identical binaries crashed there after two seconds (`SIGSEGV`, `SEGV_MAPERR`, `0x3dc`); the Android launcher resumed and the emulator was shut down. This establishes different behavior for the same Play package on these two environments, not the mechanism or a claim about every emulator.
### Signed-in firmware check — November 20, 03:20–03:23 UTC

After the owner completed human verification, the official Play build accepted email verification and displayed the existing Beni as **Offline**. No new account or pairing was created. In **More Functions → Firmware center**, the app showed **Version unavailable** and **Unable to load firmware information. Please try again.** Retry returned the same result on Android-validated Wi-Fi. No candidate version, **Download now** action, or package was shown. **Upgrade all** was not pressed. This error does not establish that the vendor has no update, or that downloading always requires a live robot.

Using **Reconnect** on the existing device card with one-time location permission returned **Reconnection failed**. The Pixel's Wi-Fi scan listed seven entries and none had a Beni-named SSID. This is a visibility check, not a battery or power-state reading. The Pixel remained signed in on **More Functions**. No firmware was downloaded or sent to the robot.
