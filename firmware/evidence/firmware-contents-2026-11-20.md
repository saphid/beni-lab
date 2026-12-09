# Beni V26.10.28.04 — firmware contents

**20 ZIP entries: 19 firmware targets, 10 distinct firmware payloads, and one release manifest.** The [per-member inventory](firmware-members-2026-11-20.csv) includes the exact filename, module ID, version, uncompressed and compressed lengths, ZIP compression method, CRC-32, and SHA-256 for every entry. IDs are strings: leading zeroes are significant. The [capture record](iphone-firmware-file-check-2026-11-20.md) documents how the archive was obtained.

## What is in the release?

Device labels below come verbatim from the `0000` release manifest, not guesses from the filenames. Version strings come from the filenames and match the app sidecar for the ten targets it lists. Sizes are uncompressed bytes **per entry**, not per group.

| Device label | Target IDs | Version | Bytes each | Evidence inside the payload |
|---|---|---|---:|---|
| ESC | `0200`, `0201`, `0202`, `023F` | `26.09.12.77` | 33,184 | Four identical images; contain `lz_zhu_p0`, `p1`, `p2` variant labels. The IDs do not establish physical positions. |
| X5 | `0300` | `26.10.27.45` | 623,885,196 | Largest member; see platform payloads below. |
| A3 | `0301` | `26.10.27.45` | 328,296,381 | Different from X5 despite the same version; see below. |
| CHARGER | `0500` | `26.10.26.01` | 43,556 | Contains `FreeRTOS-10.3.1` and `ARM_CM0` build strings. |
| CB | `0503` | `26.10.26.99` | 148,568 | Contains `lamp`, `led`, and SDK `V3.0.5` strings; these are not proof of a callable lighting interface. |
| IP2369 | `0504` | `26.08.19.01` | 26,844 | Separate payload from CHARGER and CB. Identification here comes from the manifest. |
| RC-UWB | `0701`, `0711`, `0721`, `0731` | `26.10.19.52` | 151,256 | Four identical images; contain `IMU_TASK`. This is a remote-module label, not evidence of access to the robot's body IMU. |
| RC-BTN | `0702`, `0712`, `0722`, `0732` | `26.10.19.52` | 15,864 | Four identical images marked `mBRC-MCU`; distinct from the RC-UWB payloads. |
| DONGLE | `0800` | `25.12.01.01` | 85,308,231 | Nested RAR labeled `SIM7600G-M11_OTA_CUS_MDJQR`, with 14 files including boot, recovery, system and userdata images. These belong to the dongle package, not the X5 or A3 archive members. |
| BAT | `0A00` | `00.00.00.19` | 37,800 | Opening words are consistent with a Cortex-M vector table; the exact MCU is not established. |
| Release manifest | `0000` | `26.10.28.04` | 3,555 | TOML config: package ID `upgrade_20261028_26102804`, created `2026-10-28T12:01:24Z`. |

## Platform payloads

The independent Mac analysis of X5's `gpt.conf` and `data.json` found 20 partition declarations. Seven image entries map to 14 redundant slots (one backup pair, six A/B pairs); six singleton partitions have no corresponding image in this release. All seven image lengths match both the configured byte spans and the checksum scope lengths. This is an update package, not a complete disk image or a retail recovery procedure.

**X5 (`0300`) is an ARM64 Linux update ZIP.** Its ten files consist of seven partition images (`miniboot`, `uboot`, `vbmeta`, `boot`, `system`, `hbre`, `mondo`), a manifest, a partition map, and an AArch64 ELF named `ota_process`. The boot image is a FIT (a container for boot components) with one LZ4-labeled Linux kernel and 21 device trees; one tree identifies `Mondo X5 LZ110 P2 board`. The `system`, `hbre`, and `mondo` images contain ext4 filesystems labeled `/`, `hbre`, and `mondo`: their superblocks have ext4 magic, the extents feature, and 4,096-byte blocks. The manifest build label is `LNX6.1.83_PL5.1_V1.1.1_20261028-1939`.

**A3 (`0301`) is a separate ARM64 Linux NAND update ZIP.** It has 26 files and eight directory entries. A device tree identifies `IM LZ110 A350 Board`; the package also declares `BOARD=lz110_a350`. Each of the `nand-256` and `nand-512` profiles includes `system`, `rootfs`, `md`, and `userdata`. These eight images have UBI erase-counter and volume headers and UBIFS filesystem structures, with 128 KiB and 256 KiB erase-block spacing for the respective profiles. The boot FIT contains one gzip-labeled Linux kernel, one base device tree, and three DDR overlays labeled 2G, 4G, and 8G. The package also supplies two preboot FITs, bootloader components, LPDDR5 and DSP firmware. Build label: `20261028113814_2e6237b5`.

The [nested ZIP inventory](firmware-nested-zip-members-2026-11-20.csv) gives the path, size, CRC-32, and independently computed SHA-256 for all 36 files in X5 and A3, plus the eight explicit directory entries. All 36 files were streamed to EOF and passed their ZIP CRC checks. The A3 package also carries its own `SHA256SUMS`: all 25 listed digests matched, covering every file except the checksum list itself.

The [dongle inventory](firmware-dongle-members-2026-11-20.csv) records the full paths, uncompressed sizes and locally computed SHA-256 values for all 14 files inside the `0800` RAR. They were streamed individually without writing them out or mounting images. No independent per-file vendor digests were compared for this nested archive.

### Inside the three X5 filesystems

We also walked the ext4 directory records from the root inode in each image, without following symlinks. These are **directory-entry counts** (not unique inodes); the root and `.`/`..` are excluded. Asset counts use filename extensions, not inferred functionality.

| X5 image | Regular file entries | Subdirectories | Symlinks | What the directory contents show |
|---|---:|---:|---:|---|
| `system.img` | 1,837 | 242 | 610 | Linux root tree, including `etc`, `usr`, `lib`, and `vendor`. |
| `hbre.img` | 277 | 8 | 171 | `bin`, `lib`, and `share`; 89 regular files end in `.so` and 70 in `.json`. |
| `mondo.img` | 1,234 | 207 | 201 | Separate `ai_models`, `bin`, `deps`, `etc`, and `lib` directories. The image includes 26 `.onnx`, six `.hbm`, and 299 `.wav` files. |

The package therefore contains model and audio assets; their presence does **not** establish which run on this robot, how many cameras exist, or whether there is a supported way to access a particular output. Alternative board descriptions, NAND profiles, and RAM configurations identify options **in the release**, not the fitted board revision, flash capacity, or RAM of the owner's robot.

### Recursive X5 and A3 census

The [volume census](firmware-volume-census-2026-11-20.json) covers all three X5 ext4 and all eight A3 UBIFS images. File paths, file types, lengths, SHA-256 of each regular-file entry, ELF headers, and shebang counts were inventoried offline. Full per-volume CSVs and `census.py` are private on the Mac under `~/Library/Application Support/beni-lab/firmware-capture-20261120/census/`. No symlinks were followed or image programs executed. The parser versions were `dissect.extfs 3.15` and `ubi-reader 0.8.16`. ELF counts include shared libraries, not just standalone applications. An entry count is not a runtime process count.

| Volume | Regular file entries | ELF entries | Shebang scripts |
|---|---:|---:|---:|
| X5 system | 1,837 | 1,008 | 132 |
| X5 hbre | 277 | 202 | 1 |
| X5 mondo | 1,234 | 313 | 74 |
| A3 system, each NAND profile | 1,770 | 857 | 111 |
| A3 rootfs, each | 520 | 149 | 14 |
| A3 md, each | 70 | 25 | 23 |
| A3 userdata, each | 0 | 0 | 0 |

The two A3 profiles have matching reachable paths in all four volumes. Comparing path, type, and regular-file SHA-256, `system` and `md` matched across profiles; `rootfs` differed at one path. This comparison excludes permissions, symlink targets, filesystem metadata and flash geometry. Empty release `userdata` trees say nothing about user data on a running robot. The dongle inventory is at container-member depth, and the small controller and boot/DSP payloads remain binary images, not recovered source programs.

## Verification and limits

- Rehashed the recovered 1,035,929,866-byte ZIP on the Mac: SHA-256 `96a0612a672b56460250e8794430263f81a1c28195d8b63fbb5de8595b4fd6aa`. Read all 20 entries to EOF with ZIP CRC checking; uncompressed total **1,038,551,347 bytes**. All entries use DEFLATE (ZIP method 8).
- Independently matched every one of the 19 firmware entries to its manifest ID, full SHA-256, and size. The app sidecar names ten module codes, one for each distinct firmware payload. The other nine IDs are additional targets for byte-identical ESC, RC-UWB and RC-BTN payloads, not nine missing releases.
- All 19 manifest entries are marked required, priority zero. The strategy records `max_concurrent = 2` and `global_timeout = 3600` (unit not stated); the manifest does not declare an inter-module dependency graph or installation order.
- Checksums establish consistency with the app's cached metadata and package manifest, not independent publisher-signature verification. The `.plain.unsign` filename suffix is not proof about what an installed device will accept. This inventory describes a downloaded release, not the installed versions, live sensors, supported controls or physical arrangement of one particular Beni. No code from the package was executed and nothing was sent to the robot.
