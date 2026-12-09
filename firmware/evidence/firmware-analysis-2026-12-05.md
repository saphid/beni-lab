# Beni firmware analysis — 2026-12-05

Consolidation of three parallel static-analysis workstreams over the captured
V26.10.28.04 package (`~/.local/share/beni-lab/firmware-capture-20261120/verified/`,
outer SHA-256 `96a0612a…4fd6aa`, re-verified). Method: static analysis only —
no firmware executed, no device contacted, no vendor API called. Full drafts
with per-claim evidence live in private analysis dirs; this note is the lab record.

- Completeness: `~/.local/share/beni-lab/analysis/completeness/FINDINGS.md`
- Download path: `~/.local/share/beni-lab/analysis/download-path/DRAFT-download-path.md`
  + script `tools/beni_fetch_firmware.py` (untracked, not committed)
- Architecture: `~/.local/share/beni-lab/analysis/contents/DRAFT-architecture.md`

## 1. Completeness verdict

**A complete UPDATE package for all 10 in-field targets — not a whole-robot
factory image.** Per-target factory capability:

| Target | Factory-flash a blank device? | Basis |
|---|---|---|
| X5 (main SoC, eMMC) | **NO — update-only** | No GPT/MBR blob; 6 of 20 partitions have no image (`mbr`, `misc`, `ubootenv`, `private`, `internal`, `blackbox`); `ota_process` is a Linux ELF presupposing a provisioned system |
| A3 (coprocessor, SPI-NAND) | **YES** | Full blank-chip chain: BootROM/SPL (production re-signed `.pro.enc`), preboot.itb (ATF/OP-TEE/SCP/U-Boot), boot.itb, 8 UBIs × 2 geometries, on-device `gen_spinand_header`; SHA256SUMS 25/25 verified |
| Dongle (4G modem) | **YES at file level** | QFIL-style complete set (14 files: sbl1/rpm/tz/appsboot + programmers + partition tables + boot/recovery/system/userdata); internals not re-verified (no RAR backend on the lab host) |
| MCUs (ESC/CHARGER/CB/IP2369/RC-UWB/RC-BTN/BAT) | Blobs complete; **programming tooling not in package** | 6 of 7 classifiable with evidence; 0504 opaque/encrypted; blank-MCU flashing needs a vendor programmer |

X5 partition coverage (`gpt.conf`, bytes): 20 partitions; 7 image entries
(miniboot+bak1, uboot, vbmeta, boot, system, hbre, mondo) → 14 A/B slots;
6 singletons without images. All 7 image MD5s re-verified.

Manifest: `package_id upgrade_20261028_26102804`, 19 entries / 10 distinct
payloads (9 byte-identical duplicates by CRC), all `required=true`,
**no signature field anywhere**; strategy `max_concurrent=2`.

MCU classification: ESC = Cortex-M `lz_zhu_p0/p1/p2` variants; CHARGER =
FreeRTOS-10.3.1 on `cms32c030` + IP2369 diag; CB = UWB SDK V3.0.5 (AoA/FRanging)
+ sk6805 LEDs; RC-UWB = UWB SDK + IMU factory test; RC-BTN = `mBRC-MCU`;
BAT = valid Cortex-M vector table (BMS); IP2369 (0504) = opaque (entropy 6.914;
prior "lzma magic" re-verified as false positive).

## 2. Download path — latest firmware

Contract reconstructed from open_ineb rev `096c8ea` (`tools/fetch_ota.py`,
`docs/ota_api.md`) + lab captures. Flow:

1. `GET /account/v1/rsa/pub-key` → PEM
2. `POST /account/v1/verify/pwd` {account, password=base64(RSA-OAEP-SHA256), region, scene:"login"} → flow_token
3. `POST /account/v1/login` {flow_token} → access_token / refresh_token
4. `POST /app/v1/files/package/latest` {board_id:"0x3001", batch_id:"lz100-PRE-20260601-001", mondo_partition_size:"1GB", …} → version / sha256 / file_size / oss_path
5. `POST /app/v1/files/getDownloadUrl` {type:1, sub_path:<oss_path>} → presigned download_url
6. GET presigned URL (Range resume) → local sha256/md5 check → provenance JSON

Password flow CONFIRMED-IN-CODE; `latest`/`getDownloadUrl` CONFIRMED (docs +
2026-11-20 iPhone 200 log on us-api.mondorobotics.com); email-code routes
INFERRED (in open_ineb history, never run live). Envelope ambiguity
(top-level `code` vs `base.code`) — script accepts both. **No authenticated
request has been made by this work**; dry-run only.

To run live, Sam provides: account email + password (hidden prompt; via
a secret store when ready), region `us` (default, matches the iPhone capture),
optionally `--sidecar` to cross-check against the captured V26.10.28.04.

## 3. Architecture — how Beni works

Two SoCs + MCU cluster + 4G dongle:

- **X5** (D-Robotics/Horizon "x5", `Mondo X5 LZ110 P2 board`, boardid 0x3001):
  ARM64 Linux 6.1.83-rt28 PREEMPT_RT, Buildroot sysvinit, 18 `md_*` services
  (`md_sys, md_relay, md_hmsd, md_blackbox, md_analytics, md_netmanager,
  md_videotrans, md_camera, md_audio, md_control, md_pnl, md_function_v2,
  md_media_server, md_pose_estimate, md_aruco_localization, md_gateway,
  md_upgrade, md_snapback`). system/hbre/mondo ext4; vbmeta **unsigned**
  (dm-verity over system only); A/B + efuse anti-rollback.
- **hbre** = Horizon board-runtime extension (cam-service, hrut_* DDR/SOC/
  thermal tools, DNN/HB runtime libs). **mondo** = product payload: md_*
  daemons, configs, 26 .onnx + 6 .hbm models, 299 .wav, motion/HMS/game configs.
- **A3** (`IM LZ110 A350 Board`, `im,argosv3` — identity from strings only):
  ARM64 Linux 6.6.17-rt23, systemd (165 units), weston, camera coprocessor
  (`md_camera_a350`, `camera_service`, DSP remoteproc, ICM42670 IMU), reduced
  md_bus footprint (4 apps). Boot is signature-authenticated (signed SPL /
  preboot.itb, OP-TEE) — unlike X5.
- **md_bus** (Rust, `libmd_bus.so`): internal message bus. Ring transport over
  shared memory for local daemons; **xchip transport over USB** for the A3
  (X5 = USB host); 130 static routes (`md_bus_routing.json`, byte-identical on
  both SoCs); protobuf everywhere (descriptors embedded; 382 KB catalog
  recovered); zenoh 1.10.1 + iceoryx2/FastDDS shm for camera/DDS domains.
- **X5↔A3 link**: USB host (dwc3_usb3, GPIO400), `md_relay` bridge, NFS
  (192.168.123.1/.2; /mnt/internal rw + /private ro exports), ADB/fastboot
  proxy for A3 flashing.
- **X5 gadget**: ADB + MSD (exports internal+sdcard) + RNDIS 192.168.123.1,
  vendor 0x3a29 "BeniLite".
- **MCU cluster** (`md_upgrade_config.LZ110.toml`): PMU/BAT on ttyS6 @460800,
  RCs on ttyS7 @921600, ESCs on ttyS2/3/4 @3,000,000 (left hip/knee/wheel +
  right trio + gimbal; identical blob configured by node address — inferred),
  CB camera bar. Upgrade lease order: A350 → ttyS6 → motor → sys ports.
- **Cloud**: EMQX MQTT `cn-mqtttest.mondorobotics.com:8883` (test infra in
  this build), aliyun-ish `oasistest.mondorobotics.com`, Tencent TRRO teleop
  SDK present but disabled (`trro_enable:0`), mTLS config agent with pinned
  roots. Device identity from board_id + `/private/lz100_sn_tree.json`.
- **OTA**: two engines — X5 `ota_process` (A/B slots, hpatch deltas,
  efuse/veeprom anti-rollback, MD5; no RSA-verify strings) + `md_upgrade`
  daemon for peripherals/A3 (stages x5 → peripherals, max_parallel=4).
  Config says `enable_signature_check=true` with
  `/etc/md_upgrade/signing_key.pub` — **key absent from system.img** (open
  question). HMS fault 0xF00A0001 on version mismatch.
- **App-side link** (prior live evidence): zenoh-pico 1.9.0 over UCP frames
  0xA4–0xA7 (`evidence/robot-link-2026-11-17/`); version mismatch vs robot
  zenoh 1.10.1 flagged.

## Modification surface (ranked)

1. **X5 mondo/system configs** — mondo partition has no verified dm-verity
   (verity covers system only); root fs is writable bash; full config tree
   editable. Low risk, reversible via A/B.
2. **X5 vbmeta unsigned** — repacking system needs only a regenerated
   dm-verity hash in vbmeta; no AVB signature to break. Bootloader/miniboot
   signing status not verified from bytes.
3. **`mdctl enable|disable`** — runtime + persistent service toggles on both
   SoCs (A3 `md-app@` units + `md_autostart.list`).
4. **Gated root access** — SSH (`S50sshd`) and root console (`S66console`)
   lease-gated behind `authorized_debug_profile` + md_sys lease; ADB enabled
   by default in retail behind the RNDIS/MSD gadget with a 30 s watchdog
   (`S99md_adb_guard.sh`). Telnet is a disabled stub.
5. **A3 debug surface** — `a3con` (ttyS5 console), `a3ctl`, factory-test
   scripts, `tuning_tool`, perfetto, `debug-shell.service`, `factory-reset.target`.
6. **Peripheral update trust** — manifest has no signature field; config
   claims signature check with an absent key. What a device actually accepts
   for MCU/A3 updates is unresolved.

## Corrections to prior evidence

1. A3 "update ZIP" → **factory-capable complete NAND package** (primary correction).
2. 0504 "lzma magic @0x1745" → false positive; opaque/encrypted blob.
3. A3 kernel version now recorded: 6.6.17-rt23.
4. miniboot effectively A/B (`miniboot` + `miniboot_bak1`).
5. X5 inner ZIP flat; A3 inner ZIP directory-prefixed.
6. UBI magic observed as ASCII `UBI#`/`UBI!`; kernel-constant equivalence
   inconclusive (ARM64 encoding) — no vendor-variant claim made.

## 4. Live verification & 62-build catalog update — 2026-12-06

Follow-up live API verification, automated daily archiver rollout, and full
static audit of `V26.11.19.01`–`V26.12.04.01` and all 24 live CDN builds in the
62-entry Mondo catalog corrected several Dec 5 assumptions:

### Critical corrections to §1–§3 above

1. **X5 `vbmeta.img` IS signed with AVB 1.0 `SHA256_RSA2048` on 100% of X5 builds (23/23)** —
   retracting the Dec 5 claim that `vbmeta` was unsigned. Every archived X5 build
   embeds the matching 520-byte RSA-2048 public key inside `uboot.img`
   (Key B `5e2bf979f436…` at `0x116b10` across all `lz110` builds; `rollback_index=0`,
   `flags=0`). Modifying `system.img` or `boot.img` without an unlocked bootloader
   will fail AVB signature verification.
2. **Hardening inflection at `V26.11.11.01` (`V26.10.28.04` → `V26.11.11.01`–`V26.12.04.01`):**
   - `V26.11.11.01+` drops X5 `miniboot`, `uboot`, and `hbre` from the OTA ZIP
     (leaving only `vbmeta`, `boot`, `system`, `mondo`).
   - `mondo.img` (`/md`) switches from writable unverified ext4 to read-only
     `shared_blocks` + `dm-verity` (`lz100_mondo_system_verity_v1`), with the
     root hash pinned inside AVB-signed `system.img:/etc/lz100-mondo-verity.conf`.
   - `S99ota_update_check.sh` gates OTA confirmation on `lz100-mondo-check` and
     `/run/lz100-mondo-apps-ready`.
   - `ota_process` adds RSA-SHA256 ZIP signature hooks referencing
     `/usr/hobot/share/ota/public_key.pem` (775 B RSA-4096 PKCS#1, `b7ff2a27…`,
     shipped in `hbre.img` from `V25.12.04.01` onward), though through
     `V26.12.04.01` all published/staging ZIPs remain `.plain.unsign` with
     `require_scheme_a_signature = false`, `/etc/md_upgrade/signing_key.pub`
     still absent, and `md_upgrade` RSA/AES stubs unimplemented.
3. **USB gadget `0x3a29:0x0013` ("Beni AfterSales Auth"):** When
   `/md/etc/authorized_debug_profile` (`auth_only_service`) is present,
   `md_debug_authd` switches USB from `0x0010` (ADB+MSD+RNDIS) to `0x0013`
   (`ffs.debug_auth` + MSD) and gates SSH/console/ADB behind an OP-TEE
   KeyManager lease (`xkm_debug_auth_ca_*`).
4. **Mondo API auth (live-verified 2026-12-06):**
   - `us-api.mondorobotics.com` and `global-api.mondorobotics.com` resolve to
     the same AWS API Gateway; `/account/v1/rsa/pub-key` serves a **1024-bit**
     RSA SPKI key (`e=65537`), password is raw RSA-OAEP-SHA256 (8–16 chars,
     upper+lower), and top-level envelope is `{"code", "msg", "timestamp", "data"}`.
   - `package/list` works without `device_sn`/`product_code` (62 catalog entries;
     24 live CDN builds archived & verified including 6/6 `lz110` builds
     `V26.10.28.04` through staging `V26.12.04.01`; 38 mid-era `sisyphus` builds
     return CDN HTTP 404).
5. **E2E transport security (`MD-TS`, statically verified from `md_netmanager` & `md_videotrans`):**
   - Static-static **X25519** + SHA-256 transcript (`MD-TS-HS\0`, 168 B) +
     **HKDF-SHA256** (`MD-TS-KEY\0`, 46 B info → `key_c2s` / `key_s2c`) +
     **AES-256-GCM** (`MD-TS-AAD\0`, 12 B counter nonce `00*8 || be32(counter)`).
   - Outer Zenoh protobuf wrapper: cleartext ClientHello (`0x04`) / ServerHello (`0x05`)
     in field 5 (`0x2a`), encrypted ClientConfirm (`0x06`) / ServerConfirm (`0x07`)
     and business messages in field 3=`1` + field 4 (`0x18 0x01 0x22`).
6. **Physical Beni profile (from `Mondo.imazingapp` live-probed `现采` logs, 2026-11-16–20):**
   - `RAARD000A0000000` (`lz110`): `boardId=0x3001`, `batchId=lz100-PRE-20260601-001`,
     `mondoPartitionSize=1GB`, plain/unencrypted OTA (`is_encrypted=0`).
   - Shipped on `26.09.23.03`, upgraded on 2026-11-16 to `V26.10.28.04`, confirmed
     still on `V26.10.28.04` on 2026-11-20.

### Review-gated tools added in `tools/`

- [beni_fetch_firmware.py](../tools/beni_fetch_firmware.py) — pure-stdlib single-shot firmware downloader & SHA-256/MD5/CRC verifier (review-gated 8/10 APPROVE).
- [beni_firmware_sync.py](../tools/beni_firmware_sync.py), [run_beni_firmware_sync.sh](../tools/run_beni_firmware_sync.sh), and [tools/systemd/](../tools/systemd/) — daily firmware watcher/archiver with cooldown/latch, mount/symlink guards, and systemd user timer (review-gated 8/10, all R2 items fixed).
- [beni_e2e_client.py](../tools/beni_e2e_client.py) — read-only `MD-TS` E2E Zenoh client (`selftest`, `info`, `get-version`, `get-crypto-info`, `get-partition-size`, `get-module-version`, `listen`; review-gated 9/10 APPROVE).

## Open questions (architecture draft §12, 14 items)

PCIe-vs-USB relay service text; dual RNDIS addressing (192.168.123.1 vs .100);
missing `signing_key.pub`; dongle "SIM7600G-M11" branding vs Qualcomm MDM9607
self-ID; DSP blob unidentified; ESC right-trio part IDs; IP2369/cms32c030
family; `md_pnl` role; zenoh locators/ports; X5 boot-chain signing; `ai2a`
naming; `getdmkey`/`mdctl.sh`/`hbre share`/`partition_nand.xml` unanalyzed;
`MBA1` string; A3 version-hash build steps.