# Beni / X5 (LZ110) firmware security research — owner right-to-repair writeup

**Device:** Mondo Beni (model "Beni" / internal **X5**, SoC platform **LZ110**;
the smaller sibling is "Beni Lite" / **LZ100**). Quadruped companion robot.
**Firmware analysed:** **26.10.28.04** (0300 partition set V26.10.27.45), the
version actually installed on the owner's unit. **Not** V26.11 — that distinction
matters for several findings below.
**Date:** 2026-12-10. **Author:** device owner (right-to-repair investigation).

---

## Purpose and scope

This is a **defensive, coordinated-disclosure** record. The owner bought this
robot, it stopped standing after a vendor firmware update (the cause turned out to
be a mechanically reversed leg, not firmware), and the investigation that followed
was aimed squarely at **owner repair, backup, and independent control** of hardware
the owner possesses. There is no third-party target: every action described here
was performed on the owner's own device and on firmware images the owner is
entitled to run.

The goal of *this* document is a **complete, honest record** — positive findings
*and* negative ones — so that:

1. the owner understands the real security posture of a device living in their home, and
2. the vendor (Mondo Robotics) has enough detail to locate and fix the one issue
   that warrants it.

**Everything below is static, read-only analysis** of firmware images the owner
pulled from their own robot (and from the official app). No partition was flashed
or modified during this analysis. Scratch copies were deleted after each pass; the
repository keeps findings, not extracted images.

## Responsible disclosure

- **One finding warrants prompt vendor notification: an unauthenticated
  USB-to-root path in the `md_usbd` host daemon** (see §7). It is reachable only
  over an *internal* USB link (the robot must be opened), but it bypasses every
  software gate — no OTA, no flash, no TEE, no pairing. The owner should report it
  to Mondo Robotics through their security/support channel.
- **Exploit specifics for `md_usbd` are intentionally withheld from this public
  document.** The mechanism and severity are described at a level sufficient for the
  vendor to find and fix the code; the exact wire-format trigger sequence (protocol
  magic, frame/header byte layout, and the opcode/subtype that selects the shell
  handler) is **deliberately omitted** and marked as such in §7. This is a
  coordinated-disclosure withholding, not an oversight.
- The other confirmed finding — the **hbre OTA path** (§1) — is a property of how
  the owner's installed version (26.10.x) handles updates. Notably, **the newer
  V26.11 firmware already hardens this** (it adds the partition allowlist and a
  dm-verity-protected `mondo` that 26.10.x lacks). So for this specific issue,
  *updating the robot is a mitigation*, and the owner should be told that plainly.
- Nothing in this document is a working, copy-pasteable exploit. Where a step would
  cross from "explain the weakness" into "hand someone a payload," it is described
  and then stopped.

## How confidence is marked

Each finding carries a confidence tag and whether a **clean-room re-check** (an
independent analysis pass that did not share the first pass's conclusions)
re-confirmed it:

- **CONFIRMED** — binary/-config evidence, and independently re-verified.
- **ROBUST NEGATIVE** — evidence that an attack path is *closed*; high confidence.
- **NEGATIVE-LEANING / CORRECTED** — an earlier "it works" claim that a clean-room
  check weakened or overturned.
- **MEDIUM** — statically supported but not proven on a live device.

---

## Device & firmware baseline

- **Installed firmware: 26.10.28.04.** Confirmed from the robot's own
  `last_package.toml` (installed 2026-11-16; 0300 partition set V26.10.27.45) in a
  genuine firmware package pulled live from the device. This is **older than
  V26.11**, and several V26.11 hardening features are simply absent here.
- **How firmware was obtained (capability, not secret):** the owner authenticated
  to the robot's own on-device update service over the robot's Wi-Fi using a bearer
  credential **extracted from the official Mondo app the owner installed** — no
  vendor contact, no cloud account scraping. With that, the robot's update daemon
  served a genuine, signed `all_in_one.zip` (≈623 MB) containing the real
  partition images (`boot`, `system`, `mondo`, `hbre`, `vbmeta`, `miniboot`,
  `uboot`, `ota_process`, `data.json`). This is the owner reading their own device's
  firmware — the credential value, the Wi-Fi key, and any account identifiers are
  **not** reproduced here.
- **Partition/verification model (the backdrop for §1 and §10):** AVB / `vbmeta`
  descriptors cover **only** `boot` (hash) and `system` (dm-verity hashtree). On
  26.10.x, **`hbre` and `mondo` are not covered by vbmeta** — `hbre` mounts at
  `/usr/hobot` as plain `ro` ext4, and `mondo` (mounted `/md`) is a normal writable
  ext4. Anti-rollback covers only `miniboot`/`uboot`/`vbmeta`. This is the single
  structural fact that makes `hbre` and `mondo` the soft spots.

---

## 1. hbre OTA path — CONFIRMED (independently re-verified)

**Claim:** On 26.10.28.04, the stock update pipeline will flash the `hbre`
partition with **no partition allowlist and no cryptographic signature on `hbre`**,
writing the inactive A/B slot, and then **self-marks that slot good on first boot**,
disabling the bootloader's automatic rollback. Combined, these let a locally-built
`hbre` image be installed through the device's own updater.

Three stock behaviours, each evidenced from the real pulled firmware (binaries
carry full debug symbols; build path `/builds/sysdev/linux-userspace/.../hbre/otaupdate`):

1. **No partition allowlist.** `ota_process` builds its flash set purely from
   `data.json` (`update_partition[]` + `partition_info{}`). The target device path
   is formed by concatenating the JSON partition name **verbatim** into
   `/dev/block/platform/by-name/<name>_a|_b`; only `part_type` (AB/BAK/GOLDEN) is
   validated. The strings `hbre` and `mondo` **appear nowhere in the `ota_process`
   binary**, yet both are flashed in a normal update — direct proof that no
   hardcoded name list gates them.
2. **No signature on `hbre`.** `hbre` and `mondo` are absent from `vbmeta`; `hbre`
   is plain `ro` ext4 with no dm-verity. The only per-partition integrity check is
   an **MD5 taken from `data.json`** and compared after burn — i.e. an
   attacker-supplied digest, not a vendor signature.
3. **Inactive-slot write + self-marked-good.** The updater writes
   `update_slot = cur_slot ^ 1` and leaves the active slot bootable. Then
   `/etc/init.d/S99ota_update_check.sh` runs `ota_tool -b` on **every eMMC boot**,
   which calls `otaMarkOTASuccessful()` on the normal-boot path — clearing U-Boot's
   try/rollback counter, so a freshly flashed slot **never auto-rolls-back**.

**Independent re-confirmation.** A clean-room pass built a **no-patch** package
(stock `ota_process`, the update tool's own version-patch made a verified no-op) and
ran the toolchain's structural verifier: **EXIT 0 with no override flags** — all
0300 partitions (`miniboot`/`uboot`/`vbmeta`/`boot`/`system`/`hbre`/`mondo`) verify,
`mondo` dm-verity *not* covered. This confirms the package is structurally sound
*without* any of the deliberate jailbreak edits a third-party tool would add.

**Version contrast (important for disclosure).** The third-party "BeniBust" tool
targets **V26.11**, where Mondo *added* a "LZ100 mondo OTA" partition allowlist
(`"unsupported partition %s in LZ100 mondo OTA"`) and a dm-verity-protected,
`shared_blocks` `mondo`. **26.10.28.04 has none of those strings or protections.**
So:
- On 26.10.x the allowlist-defeating patch is **unnecessary** — the stock,
  unpatched `ota_process` already admits a package whose `data.json` declares `hbre`.
- **Updating to V26.11 hardens the device** against this path. That is the
  owner-facing mitigation.

**Confidence:** HIGH that the allowlist is absent and `hbre`/`mondo` are
unsigned/unverified on 26.10.x (binary + config + re-verified build).
**MEDIUM** that an unpatched `hbre` package actually completes a flash end-to-end —
that requires a careful, supervised on-device test which was **not performed** (and
must not be, un-supervised: see §10 on the disabled rollback).

**Related caveat (BeniBust bug):** on the 26.10.x partition set, BeniBust's repack
**drops `miniboot.img`/`uboot.img`** (its inner-zip order list is hardcoded to the
V26.11 set), which the 26.10.x `data.json` references — so its build fails
verification until patched. This was corrected locally and reported upstream.

---

## 2. Third-party "BeniBust" SDK — trust audit: CLEAN

Because the owner evaluated a third-party jailbreak SDK (`a-bissell/BeniBust`,
Apache-2.0) as a possible repair/backup tool, its code was audited for anything that
would betray the owner.

**Verdict: clean.** No phone-home, no vendor contact (every network target is the
caller-supplied `--host`, the robot's own AP, or USB; the lone `8.8.8.8` reference
is a no-packet local-IP lookup). No `eval`/`exec`/`pickle`/`shell=True`. Only the
**owner's own SSH public key** is written to `authorized_keys`. The media token is
saved atomically at mode `0600`. The partition-dump path protects the pristine copy
(`.partial` staging + size/sha validation, read-only `dd`). Install **defers A/B
slot choice to the robot's own update daemon** rather than forcing a slot.

**The one caveat worth flagging:** BeniBust forces past the device's **battery and
posture gates** (`ignore_battery=True`, `ignore_posture=True`). Those gates exist to
prevent a mid-flash power loss or a flash while the robot is balancing. An owner
using the tool must therefore guarantee charge and a safe posture themselves.

**Confidence:** HIGH (full source audit). An additional adversarial exfiltration
audit was attempted but only partially completed; the portion that ran found token
handling sound.

---

## 3. USB-C boot modes — mixed (capable port, gated pre-root)

From the real 26.10.x `uboot.img` / `miniboot.img` / `boot.img`:

- **U-Boot exposes fastboot, DFU, and recovery**, selected by a boot "reason":
  full Android `fastboot` (flash/erase/getvar/set_active/`flashing lock|unlock`/`oem`
  over USB2 and USB3), DFU that can write eMMC, and a recovery entry
  (`btype reboot recovery`).
- **Device lock state is in efuse.** Flashing AVB-covered partitions
  (`boot`/`system`/`vbmeta`) is lock-gated — **but `hbre` is not AVB-covered, so
  `fastboot flash hbre` works regardless of lock state.**
- **Entering fastboot needs a `misc` flag** set via `btype reboot fastboot` /
  `reboot bootloader` — i.e. it needs an on-device shell. **No unauthenticated
  cold-boot key combo was found.**
- **`miniboot` DFU is auth-gated** ("DOWNLOAD … AUTH FAILED", secure-boot efuse) —
  not usable pre-root.

**Confidence:** HIGH (bootloader strings/handlers). **Net:** the port is powerful,
but there is no *pre-root* bootloader door — entering the useful modes needs a flag
only software-with-access can set.

---

## 4. Hidden default USB gadget — CONFIRMED

The external battery-bay USB-C port is **designed** to expose far more than a host
PC sees. `/md/etc/md_usb_gadget.json` (stock) declares for the USB2 gadget:

- `adb.enabled: true` (`/usr/bin/adbd`),
- `rndis.enabled: true` → a **wired USB network to the robot at `192.168.123.1/24`**,
- `msd.enabled: true` (mass storage),
- product string **"BeniLite ADB MSD RNDIS (USB2.0)"**.

In other words, if this default were live, an owner could reach the robot's own
update service over the cable (`192.168.123.1:8085`) and `adb shell` straight in —
no Wi-Fi dependency.

**Why a host PC instead only sees "AfterSales Auth" + storage:** a single
plaintext file, `/md/etc/authorized_debug_profile`, containing the one line
`auth_only_service`. Per `/etc/init.d/S99md_adb_guard.sh`, when that profile is
present the `md_sys` process owns the gadget and presents only the **auth-gated
`ffs.debug_auth`** interface ("Beni AfterSales Auth", VID `0x3a29` / PID `0x13`) plus
mass storage, and "legacy ADB recovery is disabled for this image."

**It is a mode selector, not a signature.** On 26.10.x `mondo` is writable ext4, so
the file *could* be flipped — **but only by something that can already write `/md`**
(root, or an offline/OTA edit). There is **no confirmed pre-root way to flip it from
the host** (see §5, §6). This file *also* gates `sshd` and the serial console/getty,
not just adb.

**Confidence:** HIGH (config + init-script evidence).

---

## 5. AfterSales USB auth (device-mode debug unlock) — ROBUST NEGATIVE

The vendor's intended debug-unlock path — the `ffs.debug_auth` interface the host PC
sees — is **TEE/TrustZone-backed and not forgeable by an owner.**

- `md_debug_authd` → `libkeymanager_ca.so` is an **OP-TEE Client App** (TEEC_* calls)
  that invokes a signed bootstrap TA
  (`system:/lib/optee_armtz/12340001-…​.ta`, magic `HSTO`).
- The TA verifies a **KMC (Mondo Key Management Center) JWS token inside the secure
  world**, **device-bound** (`lz100-debug-device-binding-v1`, no cross-device replay)
  with **trusted-time leases** (`authorized` ≤ 900 s, `debug-open` permanent).
- `md_sys` only adds the real `ffs.adb` function on a **TEE eventfd grant**
  ("Factory debug is unlocked: direct ADB service enabled until reboot") — **not** on
  any file content.
- There is no static secret and no skippable normal-world verification.

**Conclusion:** an owner **without Mondo's KMC private key cannot forge a debug-auth
token**; the AfterSales USB channel is a genuinely robust lock. This is a *good*
security property and is recorded as such.

**Confidence:** HIGH; **independently re-confirmed** by a dedicated clean-room pass.

---

## 6. "Delete the marker file" unlock — NEGATIVE-LEANING / CORRECTED

An early hypothesis held that simply **deleting** `/md/etc/authorized_debug_profile`
would yield an unauthenticated adb shell. A clean-room re-check **substantially
weakened this.**

- `md_sys` **ignores the file entirely** — its debug-auth gate is **compiled in**
  (`authorized_debug_owner.cpp` / `xkm_check_debug_auth`), independent of the file.
  Only two shell scripts existence-check it.
- Deleting it (A) makes `mdctl.sh require_adb_authorization` short-circuit, letting
  `mdctl adb recover|restart` skip the TEE lease check; and (B) drops
  `S99md_adb_guard.sh` to a legacy watchdog — **but that watchdog only acts if adb is
  unhealthy.** On a healthy device `md_sys` keeps authorized adb healthy, so the
  guard stays idle.
- Only on an `md_sys`-adb **health failure** would the guard stop `md_sys` and bring
  up a gadget with `ffs.adb` alone (no `ffs.debug_auth`, no lease) — a *structurally*
  unauthenticated gadget.
- **Unproven final link:** whether that `adbd` then grants a shell without host
  RSA-key authentication (its own `ro.adb.secure` policy) — this lives in the `adbd`
  binary, not in the scripts, and was **not** demonstrated.
- It still requires an **offline `mondo` write** to delete the file in the first place.

**Conclusion:** this is **not** a clean "delete file → root adb" crack. It is a
weak, conditional, multi-assumption chain that needs offline write access and an
unproven `adbd` policy. Recorded as corrected / negative-leaning so it is not
over-claimed.

**Confidence:** the correction is HIGH-confidence; the residual "it might work under
failure conditions" path is LOW/unproven.

---

## 7. `md_usbd` unauthenticated root over the internal USB link — CONFIRMED (headline)

**This is the finding that warrants vendor notification. Exploit wire-format is
withheld (see below).**

`/bin/md_usbd` (from `mondo.img`; Rust, aarch64, ~3 MB) is the robot's **USB *host***
daemon. Static analysis is unambiguous on the following:

- **Runs as root with no privilege drop.** Launched from init
  (`/etc/init.d/S98usb_host`), no `su`; the binary imports no
  `setuid`/`setgid`/`prctl`/`capset` — only `getuid`. Any shell it spawns is a
  **root** shell.
- **Peer identification is by USB vendor-ID only.** It enumerates the attached USB
  device and matches **`host_config.vendor_id`** from
  `/etc/md_usb_daemon_config.json` — **no product-ID, no serial, no certificate, no
  pairing, no crypto handshake.** It then claims a vendor-specific interface
  (`bInterfaceClass == 0xFF`) with one bulk-IN and one bulk-OUT endpoint.
  *(Correction to an earlier note: the configured vendor-ID on this firmware is
  `0x3a29`, not `0x3902`. `0x3902` is the decimal-14594 value seen in the config and
  in the automount exception of §9; the binary matches `0x3a29`.)*
- **Framed control protocol ("MUTP").** The peer and daemon exchange framed messages.
  An inbound **shell-open request** causes the daemon to `forkpty` a shell
  (`/bin/sh`, also `/bin/zsh`/`/bin/bash`/`/usr/bin/*` per an allowlist) and hand the
  peer an interactive **root PTY** — i.e. the daemon is a **reverse-shell *server***
  and the attached USB device is the client. It additionally exposes **FileTransfer**
  (push/pull files) and **LogManager** (log pull).
- **The trust model is the whole bug.** The *only* guards are (1) the vendor-ID
  match and (2) a **shell-path allowlist** ("Shell path not allowed:") — and
  `/bin/sh` is explicitly on the allowlist. The request payload carries a `robot_sn`
  field, **but there is no serial-mismatch/reject logic** — it is never enforced.
  Any device that presents the right vendor-ID and vendor interface can open a root
  shell.

> **Withheld pending vendor remediation:** the exact MUTP protocol magic value, the
> frame/header byte layout, and the opcode/subtype bytes that select the shell
> handler are **(exact wire-format trigger sequence withheld pending vendor
> remediation)**. The description above is sufficient for the vendor to locate the
> dispatch path and the missing authentication; it is intentionally not sufficient to
> assemble a working trigger from this document.

**Port topology (why this is internal, not the port your PC touches).** The X5 SOM
(Horizon `drobotics,sunrise5-dwc3`) has **two separate DWC3 USB controllers**:

- **`35300000.usb`** — USB2, the **external battery-bay USB-C** that a host PC sees
  (the `0x3a29` adb/MSD/RNDIS gadget of §4). This is *gadget* (device) mode.
- **`35100000.usb`** — USB3, **GPIO-gated, the internal "A3" companion link** (next
  to the camera/sensor nodes in the device tree). `md_usbd` runs as **host** on this
  controller. The init script states these are different controllers and that
  switching `35100000` to host "does not affect adb."

So the root ingress is **on an internal link**, reachable only by opening the
robot's body to the A3 connector — **not** via the external USB-C as shipped. That
physical requirement is the sole thing standing between this daemon and trivial
remote-style root.

**Impact / severity.** An attacker (or a repairing owner) with physical access to
the internal A3 connector can present a USB gadget advertising the expected vendor-ID
and vendor interface (e.g. a Linux/Pi ConfigFS composite), speak MUTP, and obtain an
**unauthenticated root shell on the X5 main compute** plus arbitrary file read/write
— **with no OTA, no flash, no TEE unlock, and no brick risk.** For the owner this is
actually the *safest* repair/root path (it sidesteps the §1/§10 flash risk entirely);
for the vendor it is a missing-authentication flaw on a root-privileged daemon that
trusts a USB vendor-ID. The unenforced `robot_sn` field suggests device-binding was
intended but never wired up — a natural place for the fix.

**Confidence:** CONFIRMED (binary + config). The exact interface class/endpoint
layout a gadget must present to be *selected* by the daemon is the one detail not yet
pinned (would require disassembling the interface-selection logic or observing a real
A3 enumeration) — it does not affect the severity conclusion.

---

## 8. Wi-Fi / BLE Zenoh control surface — NEGATIVE

The app↔robot control plane is a Zenoh pub/sub surface (~**1548** app-level `/cmd`
topics: camera, audio, motion, Wi-Fi provisioning, storage ops, factory reset, logs),
bootstrapped over Wi-Fi or over BLE (MD-TS pairing leads to the *same* session).

- **All of it is application-level and E2E-encrypted** with a pairing key derived
  from BLE or the cloud. (A BLE/GATT surface is only present in the unprovisioned
  setup state; in normal AP operation the robot does not advertise.)
- **There is no arbitrary-file-write RPC and no enable-debug RPC** anywhere in that
  surface. `factory_reset` wipes; `storage/op` is app storage. Neither flips the
  debug profile of §4 nor writes `/md`.

**Conclusion:** the network/radio control plane is **not** a soft door to debug or
to the filesystem. The only non-root channel that writes `/md` is the OTA itself
(§1) — i.e. the jailbreak path, not a separate easy door.

**Confidence:** HIGH (topic inventory + absence of a write/debug RPC).

---

## 9. USB mass-storage *insertion* (robot as host) — NEGATIVE

Inserting a USB stick *into* the robot is **not** a write/unlock vector.
`99-usb-automount.rules` → `/usr/bin/usb-mount.sh` mounts a plain `sd*` stick
read-write at `/media/<label>` and **nothing scans or processes its contents** — no
auto-update, no "magic file," no debug-enable. The udev rule's single exception
(`3902:781b`) exists only so the kernel does **not** auto-mount the mass-storage side
of the internal A3 companion, leaving that device for `md_usbd` (§7) to claim; it is
not an access surface in itself.

**Confidence:** HIGH (udev rule + mount script).

---

## 10. Recovery-channel analysis

Relevant because the owner's installed 26.10.x has a **dangerous flash-risk
property**: its `S99ota_update_check.sh` runs `ota_tool -b` **unconditionally**, so a
freshly flashed slot is marked good on first boot no matter how broken it is. **U-Boot
will not auto-roll-back a bad flash, and a power-cycle won't recover it.** (V26.11
arms this gate; 26.10.x does not.) Any `hbre` flash on this firmware therefore needs a
*pre-established* recovery channel. The channels, as analysed:

- **USB-C (external): no pre-root door.** Over the cable in normal mode the robot
  exposes only the TEE-locked AfterSales Auth interface (§5) and the exFAT media disk
  — no fastboot, adb, DFU, serial, or USB-net. Not a recovery channel as shipped.
- **Bootloader fastboot:** can flash `hbre` even when locked, but **needs the `misc`
  flag set from a shell** to enter (§3) — so it is a *post-root* recovery net, not a
  cold-start rescue.
- **UART / serial console:** the realistic true fallback, but per the owner's
  teardown the compute SoC and UART/SWD pads are in the **head** (the body PMU board
  exposes no TX/RX/SWD header), so a serial console means opening the head. The body's
  head-side port flap is an SD-card slot only.
- **Inactive-slot write:** the OTA path writes the *inactive* slot and leaves the
  active slot bootable, which *should* allow recovery by booting the good slot and
  re-flashing — but that is an assumption, not a guarantee, and does not substitute
  for a real out-of-band channel.
- **`vbmeta` coverage** (restated): only `boot` + `system` are AVB-verified, so on
  26.10.x `mondo` and `hbre` are unverified and writable — which is exactly why the
  §1 and §7 paths exist, and why a bad `hbre` has no automatic safety net here.

**Owner-facing bottom line:** the **internal `md_usbd` path (§7) is the least risky
root/recovery route** because it needs no flash at all; any `hbre` flash on 26.10.x
should not be attempted without a tested UART-to-U-Boot fallback or an explicit,
written acceptance of the no-rollback risk.

---

## Summary table

| # | Area | Verdict | Confidence | Clean-room re-confirmed |
|---|------|---------|------------|--------------------------|
| 1 | hbre OTA path (no allowlist / no sig / self-marked-good) | **Open on 26.10.x; fixed in V26.11** | HIGH (flash completion MEDIUM) | Yes (no-patch build verifies clean) |
| 2 | BeniBust SDK trust | **Clean** (caveat: bypasses battery/posture gate) | HIGH | Partial |
| 3 | USB-C bootloader modes | Capable but **no pre-root door** | HIGH | — |
| 4 | Hidden default USB gadget (adb+RNDIS+MSD) | **Confirmed**, suppressed by one plaintext file | HIGH | — |
| 5 | AfterSales USB auth (TEE/KMC) | **Robust negative** — not forgeable | HIGH | Yes |
| 6 | "Delete marker file" unlock | **Corrected / negative-leaning** | correction HIGH; path LOW | Yes |
| 7 | `md_usbd` unauthenticated root (internal A3 link) | **Confirmed — headline; disclose to vendor** | CONFIRMED | Yes |
| 8 | Wi-Fi/BLE Zenoh control surface | **Negative** — no file-write/debug RPC | HIGH | — |
| 9 | USB stick insertion (host mode) | **Negative** — just automounts | HIGH | — |
| 10 | Recovery channels (26.10 rollback disabled) | No pre-root out-of-band channel; §7 safest | HIGH | — |

---

## Acknowledgements and handling

All analysis was static and read-only on firmware the device owner is entitled to
run; no partition was flashed or modified. Home location data, credential/token
values, Wi-Fi keys, and account identifiers are deliberately excluded from this
document — it concerns the device and its firmware only. The single
unauthenticated-root finding (§7) is disclosed here at the mechanism level with its
exploit wire-format withheld, pending vendor remediation.
