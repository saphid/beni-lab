# Mondo Beni Firmware Catalog — Full Archive, Static Analysis & Factory-Reset Reconstruction Report

**Date:** 2026-12-06  
**Scope:** Complete 62-build Mondo US catalog (`sisyphus`, `lz100`, `lz110`), full static unpacking & security-timeline audit of all 24 live CDN builds, and complete bare-metal + software factory-reset reconstruction analysis.  
**Method:** Pure static analysis only. Zero firmware binaries executed, zero physical robots contacted, zero git repository files modified, zero credentials/tokens/`oss_path`/presigned URLs logged or stored.  
**Archive Root:** `$HOME/.local/share/beni-lab/firmware-archive/`  
**Working & Inventory Root:** `$HOME/.local/share/beni-lab/analysis-all-fw/`

---

## 0. Executive Summary

1. **Catalog Acquisition (100% of Live CDN Builds Verified):**
   - Out of **62 unique catalog entries** (deduplicated by `sha256` across `package/list`):
     - **24 / 62 builds are live on Mondo's CDN and are now locally archived & 100% SHA-256 verified** (2 seeded + 22 downloaded to `firmware-archive/releases/`, mode `0600`, with `provenance.json` and `0000-release-manifest.toml`):
       - **6 / 6 `lz110` builds (100%):** `V26.10.28.04`, `V26.11.11.01`, `V26.11.19.01`, `V26.11.21.02`, `V26.11.30.02`, `V26.12.04.01`.
       - **2 / 2 `lz100` builds (100%):** `V26.09.12.07` (`board=0x2006` and `board=0x2007`).
       - **16 / 54 `sisyphus` builds (29.6%):** 8 early builds (`V25.12.04.01`–`V26.01.15.02`, missing only `V26.01.08.01`) + 8 late builds (`V26.06.06.02`–`V26.07.03.01`, including all 3 `V26.06.22.01` and all 3 `V26.07.03.01` variants).
     - **38 / 62 builds failed at CDN download with `HTTP 404`:** All 38 are mid-era `sisyphus` builds (`V26.01.08.01` + 37 consecutive builds `V26.03.17.24`–`V26.05.27.03`). For every one, `POST /app/v1/files/getDownloadUrl` succeeded and returned a presigned URL, and the backing object returned `HTTP 404` (pruned from cloud object storage while catalog DB records remain). Zero auth errors, zero lockouts, zero API failures.
   - **Disk usage on `/home`:** `15 GiB` in `firmware-archive/` (+ ~2 GiB in the two existing seed directories = ~17 GiB total verified ZIPs), `33 GiB` in `analysis-all-fw/` (15 permanently preserved full unpacked trees + 24 JSON inventories + extracted configs), leaving **135 GiB free** on `/home` (well above the 50 GiB safety floor).

2. **Are ANY Builds Unsigned (`vbmeta`) or Full Factory Images?**
   - **Unsigned `vbmeta.img`: NO — 0 / 23 unpacked X5 builds have an unsigned `vbmeta.img`.** Every single build from `V25.12.04.01` through `V26.12.04.01` signs `vbmeta.img` with AVB 1.0 **`SHA256_RSA2048`** (`algorithm_type = 1`, `rollback_index = 0`, `flags = 0`) and embeds that exact 520-byte RSA-2048 public key inside `uboot.img`.
   - **Two AVB RSA-2048 keys exist:**
     - **Key A (`f1b00f9e0c4d74798f64b401becb120ad1acf06ecc4e040ef3715fac34a79bac`):** Used by early `sisyphus` (`V25.12.04.01`–`V26.06.08.02`) **and** the two `batch="unsigned"` builds (`V26.06.22.01_23bf23a1bd92`, `V26.07.03.01_34270d4253d4`). This proves `batch="unsigned"` means **unfused/dev-key X5 hardware** (`_RC_unsigned`, Horizon/dev signing key), *not* an unsigned `vbmeta`.
     - **Key B (`5e2bf979f436f9caed5aa41e63f229a2bf9add066aa082c582f802ba70ece6da`):** Introduced in **`V26.06.22.01`** for `batch="lz100-PRE-20260601-001"` (`_RC_signed`), and used on every `lz100` and `lz110` build through `V26.12.04.01`.
   - **Full bare-metal factory image in any single OTA? NO.** No build in the catalog carries `mbr`/raw GPT binaries, `misc`, `ubootenv`, `private`, `internal`, `blackbox`, X5 blank-eMMC flashing scripts, Dongle `0:EFS2`, or the 4 missing MCU lower-flash bootloaders (`0200`, `0500`, `0702`, `0A00`). However, **A3 (`0301`)** (all 6 `lz110` builds) and **Dongle (`0800`)** (all 23 plaintext builds, byte-identical RAR5) *are* factory-capable blank-chip kits, and **`V26.10.28.04`** is the **unique and final `lz110` build** that supplies retail-signed X5 `miniboot.img`, `uboot.img`, and `hbre.img`.

3. **Critical New Discoveries Across the Full Archive:**
   - **Exact `lz110` hardening inflection point is `V26.10.28.04` → `V26.11.11.01`:** `V26.11.11.01` is where Mondo dropped `miniboot`/`uboot`/`hbre` (10→7 X5 files), switched `mondo.img` to read-only `shared_blocks` `dm-verity` (`lz100_mondo_system_verity_v1`), added `bootverify` to `vbmeta`, gated `S99ota_update_check.sh`, added RSA-SHA256 `verify_zip_signature` + `ota_migration.c` to `ota_process`, and added `require_scheme_a_signature = false` to `md_upgrade_config*.toml`.
   - **`V26.12.04.01` (newest staging build) status:** Updates X5, A3, **`0500` (PMU — first PMU update in `lz110`)**, `0503` (CB), and `0900` (TL). It **still keeps** `require_scheme_a_signature = false`, no `/etc/md_upgrade/signing_key.pub`, unimplemented RSA/AES stubs in `md_upgrade`, `rollback_index = 0`, `sec_antirollback_update = 0`, `nosec_antirollback_update = 0`, and `.plain.unsign` outer packaging. (`V26.11.30.02` is a `0900`-only hotfix over `V26.11.19.01` with byte-identical X5/A3/Dongle/7 MCUs.)
   - **`/usr/hobot/share/ota/public_key.pem` ALREADY EXISTS on every X5 device (inside `hbre.img`):** Prior audits checked only `system.img`; inspecting `hbre.img` across all 18 builds that ship it (`V25.12.04.01`–`V26.10.28.04`) reveals a **100% byte-identical 775 B RSA-4096 PKCS#1 public key** (`sha256: b7ff2a2758bf1a3d...`) at `/share/ota/public_key.pem`, mounted at `/usr/hobot/share/ota/public_key.pem`.
   - **Sole encrypted+signed prototype in the catalog — `V26.01.15.01` (`d0e75c629256`):** The only build using `.debug.*.secure.sign` + 256-byte `.signature` sidecars (256 B RSA-encrypted AES-GCM envelope + +28 B AES-GCM IV/tag per payload). Superseded the same day by `.plain.unsign` `V26.01.15.02`.
   - **Complete built-in software factory-reset stack discovered (`md_factory_reset` + `md_sys`):** Introduced in `V26.10.28.04` and present in all 6 `lz110` builds — triggered via Zenoh `/cmd/system/factory_reset_req`, crash-resumed via `/private/factory-reset/pending`, drains writers, pulses GPIO 467 (`EXT_RST`) to reset A350, wipes `/mnt/internal`, `/blackbox/{log,analytics}`, BT/TLS/SDK auth stores, atomically rebuilds `/private/param_center/param.db` via whitelist (preserving SN tree, UWB calibration, SD card, activation/mileage), and calls OP-TEE `xkm_factory_reset` / `xkm_lifecycle_factory_reset`.

---

## 1. Download, Verification & Storage Inventory

### 1.1 Acquisition Results by Product Line

| Product | Catalog Entries | Downloaded / Seeded (Verified) | CDN HTTP 404 | Auth / API Errors | Archive Status |
|---|---:|---:|---:|---:|---|
| **`lz110`** | 6 | **6** (2 seeded + 4 downloaded) | 0 | 0 | **100% complete** |
| **`lz100`** | 2 | **2** (downloaded) | 0 | 0 | **100% complete** |
| **`sisyphus`** | 54 | **16** (downloaded) | 38 | 0 | **100% of live CDN builds** |
| **Total** | **62** | **24** | **38** | **0** | **24 / 24 live builds verified** |

- All 22 newly downloaded ZIPs are stored at mode `0600` under `$HOME/.local/share/beni-lab/firmware-archive/releases/<ver>_<sha12>/` alongside `provenance.json` and `0000-release-manifest.toml`, with `$HOME/.local/share/beni-lab/firmware-archive/index.json` atomically updated under `SyncLock`.
- Seeded verified ZIPs preserved in place:
  - `V26.10.28.04` (`96a0612a672b`): `$HOME/.local/share/beni-lab/firmware-capture-20261120/verified/`
  - `V26.11.19.01` (`c5400fbf8441`): `$HOME/.local/share/beni-lab/firmware-live-20261206/`
- Structured per-build inventories for **all 24/24 verified builds** are saved under `$HOME/.local/share/beni-lab/analysis-all-fw/inventory/<ver>_<sha12>.json`, with extracted text configs/manifests/init scripts in `$HOME/.local/share/beni-lab/analysis-all-fw/configs/<ver>_<sha12>/` and aggregated summary in `$HOME/.local/share/beni-lab/analysis-all-fw/master_summary.json`.

### 1.2 Permanently Preserved Full Unpacked Trees & Disk Usage

- **Disk usage (`df -h /home`):** 794 GiB used / **135 GiB free** (86% used; well above the 50 GiB minimum).
  - `$HOME/.local/share/beni-lab/firmware-archive/`: **15 GiB**
  - `$HOME/.local/share/beni-lab/analysis-all-fw/`: **33 GiB**
- **15 full unpacked trees kept permanently** under `$HOME/.local/share/beni-lab/analysis-all-fw/unpacked/`:
  - **All 6 `lz110` builds:** `V26.10.28.04_96a0612a672b`, `V26.11.11.01_b24cc41d259f`, `V26.11.19.01_c5400fbf8441`, `V26.11.21.02_e352fbbf83cb`, `V26.11.30.02_5a4081c1c9eb`, `V26.12.04.01_59239394297c`
  - **Both `lz100` builds:** `V26.09.12.07_79ec02c4d528` (`0x2007`), `V26.09.12.07_c0e61c379829` (`0x2006`)
  - **7 unique/boundary `sisyphus` builds:** `V25.12.04.01_bd1cb16f7fcc` (earliest), `V26.01.15.01_d0e75c629256` (sole `.secure.sign` build), `V26.01.15.02_f2f357255adc` (last 1 MiB-`private` GPT), `V26.06.06.02_6f264785fd8a` (first 20 MiB-`private` GPT & `S66format_internal`), `V26.06.22.01_23bf23a1bd92` (`unsigned` batch), `V26.07.03.01_34270d4253d4` (`unsigned` batch), `V26.07.03.01_6fcb7051de4e` (latest `sisyphus` `PRE` signed).
  - Repetitive intermediate `sisyphus` unpacked rootfs copies were removed after saving their full JSON inventories and extracted configs.

---

## 2. Complete 62-Build Catalog & Security Transition Timeline

### 2.1 All 24 Downloaded & Statically Analyzed Builds

| # | Product | Version | `sha12` | Board / Batch | Status | X5 Files (`mb/ub/hb`) | GPT Layout | `vbmeta` Algo & PK | `bootverify` | `mondo` Verity | `S99ota` Gated | `ota_proc` RSA | `req_scheme_a` | `adp` / `0x0013` | `md_fr` | A3 | Dongle |
|---:|---|---|---|---|---:|---|---|---|:-:|:-:|:-:|:-:|---|---|---|---|---|
| 1 | `sisyphus` | `V25.12.04.01` | `bd1cb16f7fcc` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 2 | `sisyphus` | `V25.12.09.01` | `4468bd5d045a` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 3 | `sisyphus` | `V25.12.12.01` | `1972ce121974` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 4 | `sisyphus` | `V25.12.17.01` | `9c173cc5d2e0` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 5 | `sisyphus` | `V25.12.26.01` | `ced428c0a0db` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 6 | `sisyphus` | `V26.01.04.01` | `374ab3d3ea73` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 7 | `sisyphus` | **`V26.01.15.01`** | `d0e75c629256` | `null` / `null` | 2 | **Encrypted** | *(`.secure.sign`)* | *AES-GCM + 256B `.signature`* | — | — | — | — | — | — | — | No | Enc |
| 8 | `sisyphus` | `V26.01.15.02` | `f2f357255adc` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `5e4342` (1M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 9 | `sisyphus` | **`V26.06.06.02`** | `6f264785fd8a` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | **`e3169f` (20M priv)** | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 10 | `sisyphus` | `V26.06.08.02` | `f540e12a2275` | `null` / `null` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 11 | `sisyphus` | `V26.06.22.01` | `23bf23a1bd92` | `0x2005` / `unsigned` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 12 | `sisyphus` | **`V26.06.22.01`** | `1fadf23361f7` | `0x2006` / `lz100-PRE` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | **RSA2048 `5e2bf9` (Key B)** | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 13 | `sisyphus` | `V26.06.22.01` | `0a8b36ad2b63` | `0x2005` / `lz100-PRE` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 14 | `sisyphus` | `V26.07.03.01` | `34270d4253d4` | `0x2005` / `unsigned` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `f1b00f` (Key A) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 15 | `sisyphus` | `V26.07.03.01` | `385ba6a8c5d3` | `0x2006` / `lz100-PRE` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 16 | `sisyphus` | `V26.07.03.01` | `6fcb7051de4e` | `0x2005` / `lz100-PRE` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 17 | `lz100` | `V26.09.12.07` | `c0e61c379829` | `0x2006` / `lz100-PRE` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 18 | `lz100` | `V26.09.12.07` | `79ec02c4d528` | `0x2007` / `lz100-PRE` | 2 | 10 (`Y/Y/Y`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | No | No | No | No | *(absent)* | No / No | No | No | Yes |
| 19 | **`lz110`** | **`V26.10.28.04`** | `96a0612a672b` | `0x3001` / `lz100-PRE` | **3** | **10 (`Y/Y/Y`)** | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | No | No | No | No | *(absent)* | **`auth_only` / Yes** | **Yes** | **Yes** | Yes |
| 20 | **`lz110`** | **`V26.11.11.01`** | `b24cc41d259f` | `0x3001` / `lz100-PRE` | 2 | **7 (`N/N/N`)** | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | **Yes** | **Yes** | **Yes** | **Yes** | **`false`** | `auth_only` / Yes | Yes | Yes | Yes |
| 21 | **`lz110`** | **`V26.11.19.01`** | `c5400fbf8441` | `0x3001` / `lz100-PRE` | **3** | 7 (`N/N/N`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | Yes | Yes | Yes | Yes | `false` | `auth_only` / Yes | Yes | Yes | Yes |
| 22 | **`lz110`** | `V26.11.21.02` | `e352fbbf83cb` | `0x3001` / `lz100-PRE` | 2 | 7 (`N/N/N`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | Yes | Yes | Yes | Yes | `false` | `auth_only` / Yes | Yes | Yes | Yes |
| 23 | **`lz110`** | `V26.11.30.02` | `5a4081c1c9eb` | `0x3001` / `lz100-PRE` | 2 | 7 (`N/N/N`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | Yes | Yes | Yes | Yes | `false` | `auth_only` / Yes | Yes | Yes | Yes |
| 24 | **`lz110`** | **`V26.12.04.01`** | `59239394297c` | `0x3001` / `lz100-PRE` | 2 | 7 (`N/N/N`) | `e3169f` (20M priv) | RSA2048 `5e2bf9` (Key B) | Yes | Yes | Yes | Yes | `false` | `auth_only` / Yes | Yes | Yes | Yes |

*Notes: `status=3` = published retail OTA; `status=2` = unpublished/staging. `/etc/md_upgrade/signing_key.pub` is **absent in all 23 plaintext builds**. `md_upgrade` retains `"RSA decryption not yet implemented"`, `"AES-GCM decryption not yet implemented"`, and `"RSA signature verification not yet implemented"` in all 23 plaintext builds. `/share/ota/public_key.pem` (mounted at `/usr/hobot/share/ota/public_key.pem`) is **present and byte-identical (`b7ff2a2758bf1a3d...`, 775 B RSA-4096)** in all 18 builds that include `hbre.img` (`#1`–`#6`, `#8`–`#19`).*

### 2.2 The 38 Mid-Era `sisyphus` Builds Returning CDN HTTP 404

All 38 entries have `product="sisyphus"`, `status=2`, `board=null`, `batch=null`, `firmware_count=6`, `getDownloadUrl` succeeded, and CDN returned `HTTP 404`:
- **Jan 2026 (1):** `V26.01.08.01` (`pid=25`, `5125569f76c6`, 501.7 MB)
- **Mar 2026 (11):** `V26.03.17.24` (`pid=64`), `V26.03.18.05` (`65`), `V26.03.19.69` (`66`), `V26.03.20.76` (`67`), `V26.03.22.64` (`70`), `V26.03.24.32` (`71`), `V26.03.25.86` (`72`), `V26.03.26.97` (`74`), `V26.03.27.85` (`79`), `V26.03.30.82` (`80`), `V26.03.31.33` (`90`)
- **Apr 2026 (23):** `V26.04.01.71` (`99`), `V26.04.02.39` (`101`), `V26.04.03.72` (`102`), `V26.04.04.11` (`125`), `V26.04.07.01` (`107`), `V26.04.07.02` (`108`), `V26.04.07.85` (`109`), `V26.04.07.86` (`111`), `V26.04.07.87` (`112`), `V26.04.07.88` (`113`), `V26.04.09.03` (`117`), `V26.04.09.07` (`121`), `V26.04.09.09` (`123`), `V26.04.09.10` (`124`), `V26.04.10.01` (`127`), `V26.04.10.02` (`128`), `V26.04.13.02` (`135`), `V26.04.24.01` (`150`), `V26.04.27.01` (`154`), `V26.04.28.01` (`156`), `V26.04.29.01` (`157`), `V26.04.30.01` (`158`), `V26.04.30.02` (`159`)
- **May 2026 (3):** `V26.05.22.07` (`203`), `V26.05.26.03` (`207`), `V26.05.27.03` (`210`)

*(Full per-entry log with sanitized error codes in `$HOME/.local/share/beni-lab/analysis-all-fw/logs/download_results.json`.)*

### 2.3 Detailed `lz110` Component Matrix (All 6 Builds)

| Version | Status | Created (UTC) | X5 `sys_version` | X5 `0300` | A3 `0301` | Dongle `0800` | `0200` ESC | `0500` PMU | `0503` CB | `0504` IP2369 | `0701` RC-UWB | `0702` RC-BTN | `0900` TL | `0A00` BAT |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V26.10.28.04` | 3 | `2026-10-28T12:01Z` | `20261028-1939` | `1aa9c412` (**10 files**) | `7485aae9` | `7568b790` | `736865cf` | `3640dcc9` | `c7f4b974` | `db9be48a` | `f8f94355` | `80be108f` | *(absent)* | `7a3db6e4` |
| `V26.11.11.01` | 2 | `2026-11-11T09:02Z` | `20261111-1639` | `deedaa7f` (**7 files**) | `6fcfc4b9` | `7568b790` | `736865cf` | `3640dcc9` | `0cea87e3` | `db9be48a` | `f8f94355` | `80be108f` | *(absent)* | `7a3db6e4` |
| `V26.11.19.01` | 3 | `2026-11-18T17:22Z` | `20261118-0158` | `e88ca749` (7 files) | `9d863140` | `7568b790` | `736865cf` | `3640dcc9` | `0cea87e3` | `db9be48a` | `f8f94355` | `80be108f` | **`d23ebb50`** | `7a3db6e4` |
| `V26.11.21.02` | 2 | `2026-11-21T03:09Z` | `20261120-1546` | `b910c1ef` (7 files) | `da6e22ef` | `7568b790` | `736865cf` | `3640dcc9` | `4fba95ec` | `db9be48a` | `f8f94355` | `80be108f` | `366405e4` | `7a3db6e4` |
| `V26.11.30.02` | 2 | `2026-11-30T15:13Z` | `20261118-0158` | `e88ca749` *(same)* | `9d863140` *(same)* | `7568b790` | `736865cf` | `3640dcc9` | `0cea87e3` | `db9be48a` | `f8f94355` | `80be108f` | **`00bdec89`** | `7a3db6e4` |
| **`V26.12.04.01`** | 2 | `2026-12-03T17:27Z` | `20261202-0120` | **`9081da4d`** (7 files) | **`2c403b3a`** | `7568b790` | `736865cf` | **`463e7722`** | **`bdc5fb7e`** | `db9be48a` | `f8f94355` | `80be108f` | **`09d5e5ca`** | `7a3db6e4` |

### 2.4 Exact Security & Structural Transition Points

1. **`gpt.conf` Expansion (`V26.01.15.02` → `V26.06.06.02`):**
   - `private` grew from **1 MiB** (`3,027,038,208..3,028,086,783`) to **20 MiB** (`3,027,038,208..3,048,009,727`), shifting `internal` (still 16 GiB) and `blackbox` (still 50 MiB) by +19 MiB. Partitions 1–17 (`mbr` through `mondo_b`) never changed by a single byte across the entire 12-month history.
   - `S66format_internal` was added in this same window (`V26.06.06.02`).
2. **Encrypted Prototype (`V26.01.15.01`, `d0e75c629256`):**
   - Contains 16 members: 8 `.debug.*.secure.sign` payloads paired with 8 × 256-byte `.signature` files (`debug.all.secure.sign` = 256 B RSA-encrypted AES key envelope; `0800` payload is `85,308,259 B` = exact `+28 B` AES-GCM 12-byte IV + 16-byte tag over the plaintext `85,308,231 B` dongle RAR5). Python's `zipfile` rejects its EOCD/data-descriptor encoding, while `bsdtar` unpacks all 16 entries cleanly. Never deployed to production; `V26.01.15.02` reverted immediately to `.plain.unsign`.
3. **Production AVB Key Rotation (`V26.06.08.02` → `V26.06.22.01`):**
   - `batch="lz100-PRE-20260601-001"` introduced **Key B (`5e2bf979f436...`)** alongside signed `miniboot`/`uboot` (`_RC_signed`), while parallel `batch="unsigned"` builds (`_RC_unsigned`) kept **Key A (`f1b00f9e0c4d...`)** for unfused dev boards.
4. **Authorized Debug Lockdown & Factory Reset Service (`lz100 V26.09.12.07` → `lz110 V26.10.28.04`):**
   - `lz100 V26.09.12.07` (`_DB_signed`) has NO `authorized_debug_profile`, NO `md_debug_authd`, NO USB `0x0013`, NO `md_factory_reset`, and NO A3 (`0301`).
   - `lz110 V26.10.28.04` (`_RC_X5_lz100_secure_auth_signed`) introduces all five together: `/md/etc/authorized_debug_profile` (`auth_only_service`), `/md/bin/md_debug_authd`, USB `0x3a29:0x0013` ("Beni AfterSales Auth"), `/md/bin/md_factory_reset` + `md_sys` factory reset service, and the A3 (`0301`) blank-NAND kit.
5. **X5 Steady-State Hardening (`V26.10.28.04` → `V26.11.11.01`):**
   - Drops `miniboot.img`, `uboot.img`, `hbre.img` from `0300`.
   - Converts `mondo.img` to read-only `shared_blocks` ext2/ext4 (`ro_compat=0x407b`, no journal) with appended SHA-256 Merkle tree pinned in `system.img:/etc/lz100-mondo-verity.conf` + `/etc/lz100-mondo-avb`.
   - Adds `bootverify` cmdline descriptor to `vbmeta.img`.
   - Gates `S99ota_update_check.sh` on `lz100-mondo-check` + `/run/lz100-mondo-apps-ready` + `/blackbox/upgrade/mondo-avb-migration.pending`.
   - Expands `ota_process` (`274,616 B` → `370,512 B`) with `verify_zip_signature` (`/usr/hobot/share/ota/public_key.pem`) + `ota_migration.c` (`lz100_mondo_system_verity_v1`).
   - Adds `require_scheme_a_signature = false` to `md_upgrade_config*.toml`.
   - **Important:** Through `V26.12.04.01`, `require_scheme_a_signature` remains `false`, `ota_process` SHA-256 (`9c4c211a85da`) is unchanged across `V26.11.11.01`–`V26.12.04.01`, `/etc/md_upgrade/signing_key.pub` remains absent, and `md_upgrade` crypto/signature verification remains stubbed.

---

## 3. How to Obtain / Assemble a Full Factory-Reset Version

"Full factory reset" has **two fundamentally distinct operational goals** on Beni (`lz110`, board `0x3001`):
- **Part A — Complete Bare-Metal / Dead-SoC Factory Firmware Image Reconstruction** (re-imaging a wiped/replaced eMMC, SPI-NAND, LTE modem NAND, or blank MCU).
- **Part B — Software Factory Reset** (returning an operational Beni to a clean, un-paired factory software & userdata state safely).

### Part A — Complete Bare-Metal / Factory Firmware Reconstruction

#### A.1 Complete Target & Partition Donor Matrix (`lz110` Retail `0x3001`)

| Target / Partition | Size | Available in Catalog? | Exact Donor Build(s) | If Missing — How to Obtain / Reconstruct |
|---|---:|---|---|---|
| **X5 `mbr` + GPT** | LBA 0–33 + `mbr` (4 KiB) | **NO** | *(none)* | **Synthesize deterministically** from `gpt.conf` (`sha256: e3169fba9724...`, identical across all `lz110` builds) using `sgdisk`/Python GPT generator (512 B sectors) OR via U-Boot `gpt write` / `write_mbr_and_gpt_partitions` (`uboot.img` includes `do_gpt` & `gpt_restore`). |
| **X5 `miniboot` + `miniboot_bak1`** | 2 × 2,359,296 B | **YES** | **`V26.10.28.04`** (`miniboot.img`, `b3d40e06a61b`) | Retail-signed (`_lz100_secure_auth_signed`) SPL + ATF BL31 + OP-TEE BL32; write identical image to both `miniboot` and `miniboot_bak1`. *(Do NOT use `sisyphus` `unsigned` or `lz100` `miniboot.img` on retail `0x3001`!)* |
| **X5 `misc`** | 4,096 B | **NO** | *(none)* | **Synthesize or dump:** Standard 4 KiB Android/Horizon A/B `bootloader_message` / `boot_control` block (slot A priority=15, `tries_remaining=7`, `successful_boot=0`; zero-filled otherwise) OR dump `/dev/block/platform/by-name/misc` from a live Beni. |
| **X5 `uboot_a` + `uboot_b`** | 2 × 2,097,152 B | **YES** | **`V26.10.28.04`** (`uboot.img`, `7b8e50d7f534`) | Retail-signed U-Boot with AVB Key B (`5e2bf979f436...`) pinned at `0x116b10`; write to both `uboot_a` and `uboot_b`. |
| **X5 `ubootenv`** | 262,144 B | **NO** | *(none)* | **Auto-fallback or dump:** U-Boot falls back cleanly to its compiled-in default environment (including `ab_select_cmd`, `avb_boot`, `enter_safety_cmd`) if `ubootenv` is zeroed/invalid; or dump from a live unit / generate with `mkenvimage -s 0x40000`. |
| **X5 `vbmeta_a/b`, `boot_a/b`, `system_a/b`, `mondo_a/b`** | 16 KiB / 15 MiB / 250 MiB / 1 GiB (×2) | **YES** | **Any target `lz110` build** (e.g. `V26.11.19.01` published or `V26.12.04.01` staging — or `V26.10.28.04` for pre-verity) | Flash matched 4-image set (`vbmeta`, `boot`, `system`, `mondo`) from ONE release to slot A (and optionally slot B). Never mix `system.img` and `mondo.img` across `V26.11+` releases because `system.img:/etc/lz100-mondo-verity.conf` pins `mondo.img`'s exact SHA-256 root hash & salt. |
| **X5 `hbre_a` + `hbre_b`** | 2 × 157,286,400 B | **YES** | **`V26.10.28.04`** (`hbre.img`, `5f5107162892`) | Required on both slots (`V26.11+` OTAs omit `hbre.img` and copy it via `copy_unupgraded_ab_parts`). Contains `/usr/hobot/bin/ota_tool`, `libupdate.so`, BPU runtime, and `/share/ota/public_key.pem`. |
| **X5 `private`** | 20,971,520 B | **NO — IRREPLACEABLE** | *(none — unique per robot)* | **MUST BE DUMPED FROM THE TARGET ROBOT.** Holds `/private/lz100_sn_tree.json`, `/private/lz100_core_board_sn`, `/private/uwb/cali_result.json`, `/private/uwbaddr.txt`, `/private/uwbaddr2.ini`, `/private/param_center/param.db`, `/private/transport-security`, `/private/md_open/transport-security`, `/private/bt_authorized_devices.txt`, and `/private/.internal_formatted`. Furthermore, OP-TEE KeyManager stores device certificates, anchor, OTA decrypt key, and activation/rollback state in eMMC RPMB (`xkm_lifecycle_*`, `xkm_read_rpmb_rollback`). Without a live backup of `private`, a fresh ext4 `private` image lets Linux boot, **but loses serial identity, UWB calibration, and device binding**. |
| **X5 `internal`** | 17,179,869,184 B (~16 GiB) | **NO** | *(none)* | **Synthesize offline:** Format as exFAT (`mkfs.exfat -n INTERNAL`). **Critical `V26.11+` caveat:** `S66format_internal` only auto-formats a blank `internal` when `MONDO_AVB=0` (`V26.10.28.04`); on `V26.11+` (`MONDO_AVB=1`) it prints `"Mondo AVB profile refuses to auto-format shared internal storage"` and fails, so bare-metal assembly for `V26.11+` **must** pre-format `internal` as exFAT (and touch `/private/.internal_formatted`). |
| **X5 `blackbox`** | 52,428,800 B (50 MiB) | **NO** | *(none)* | **Synthesize or auto-format:** `mkfs.ext4 -O 64bit -L blackbox -F` offline; `S65mountall` also auto-formats `blackbox` on boot if `e2fsck` returns `>= 4` (except during active `lz100-mondo-avb` migration). |
| **A3 (`0301`) SPI-NAND** | 256 or 512 MiB | **YES — COMPLETE** | **Matched `lz110` build** (`V26.10.28.04`–`V26.12.04.01`) | Complete blank-chip kit (`spl_im_burn_signed_nand.img.pro.enc` + persistent KCE `spl_im_signed_nand.img.pro.enc` + `preboot_sign.itb` + `u-boot.bin` + `uboot_env.img` + `lpddr5_fw.bin` + `boot.itb` + `dsp` + all 8 UBIs + `flashall_spinand_over_x5.sh` + on-device `oem gen_spinand_header`). Verified 25/25 `SHA256SUMS` on all 6 `lz110` builds. |
| **Dongle (`0800`) MDM9607 NAND** | ~92 MiB unpacked | **YES (except EFS2)** | **Any build** (byte-identical RAR5 `7568b790de75` across all 23 plaintext builds) | Complete QFIL set (`ENPRG9x07.mbn`, `NPRG9x07.mbn`, `sbl1/rpm/tz/appsboot.mbn`, `partition.mbn` MIBIB v4, `boot`/`recovery`/`system`/`userdata`, `update.bin` with modem DSP). **Missing:** per-device `0:EFS2` / `0:EFS2_BAK` (IMEI & RF calibration) — must be backed up via QPST/EDL before wiping any live modem. |
| **UWB MCUs (`0503` CB, `0701..0731` RC-UWB, `0900` TL)** | ~145–151 KiB | **Image YES / Flasher NO** | Matched `lz110` build | Linked at `0x00000000` (complete MK8000 Cortex-M images, SDK V3.0.5); blank-chip programming requires external SWD/UART MK8000 flasher. |
| **Bootloader-offset MCUs (`0200` ESC, `0500` PMU, `0702` RC-BTN, `0A00` BAT)** | 15–45 KiB | **App YES / Bootloader NO** | Matched `lz110` build | Linked above separate MCU bootloaders (`0200`: `+0x3000`, `0500`: `+0x4000`, `0702`: `0x08003000`, `0A00`: `0x08002000`). Blank-MCU recovery requires dumping the lower-flash bootloaders (`8–16 KiB` each) from a live/donor MCU over SWD (if readout protection permits) + SWD programmer. |
| **IP2369 (`0504`)** | 26,844 B | **Opaque blob** | Any `lz110` build (byte-identical `db9be48a`) | Encrypted/opaque vendor blob; requires vendor programmer or live host DFU. |

#### A.2 Blank-SoC Hardware Recovery Paths (Evidenced Directly in Binaries)

1. **X5 (`0300`) Blank-eMMC / Dead-SoC Bootstrap:**
   - Strings in `V26.10.28.04` `miniboot.img` confirm Horizon X5 BootROM/BL2 supports **USB2 / USB3 DFU (`dfu-util`)** and **UART XMODEM** download (`"Enter USB2 Mode"`, `"Enter USB3 Mode"`, `"Enter UART Mode"`, `"Download bl3x fip(bl3x_all.bin) to ddr"`, `"USB DFU function timeout and need switch to xmodem download"`).
   - **Secure-boot constraint on fused retail X5:** `miniboot.img` verifies eFuse `root_pk_hash` / `secure bank29` (`"DFU: DOWNLOAD ... AUTH FAILED"`). Therefore, any RAM-downloaded BL2/BL3x/U-Boot on a fused retail `0x3001` SoC must be **retail-signed** — which `V26.10.28.04`'s `miniboot.img` and `uboot.img` are.
   - Once `uboot.img` is running (via DFU/UART or U-Boot safety/fastboot trigger `boot action: FASTBOOT USB3.0 / USB2.0 / DFU USB2.0`), U-Boot exposes:
     - **`gpt` (`write_mbr_and_gpt_partitions`, `gpt_restore`)** to write the GPT from `gpt.conf`
     - **`fastboot` (`fastboot 1`, `fastboot_mmc_flash_write`, `fastboot_mmc_erase`)** to flash `miniboot`, `miniboot_bak1`, `uboot_a/b`, `vbmeta_a/b`, `boot_a/b`, `system_a/b`, `hbre_a/b`, `mondo_a/b`, `misc`, `private`, `internal`, `blackbox`
     - **`dfu_emmc` (`dfu 0 mmc 0`)** for raw eMMC writes (`mmc0_disk.img raw 0x0 0x400000`).
   - Horizon's standard host utility for X5 BootROM USB DFU + fastboot flashing is **`hbupdate` / `dfu-util` + `fastboot`** (not bundled in the OTA).
2. **A3 (`0301`) Blank-NAND Recovery:**
   - Fully self-contained in `0301`: drive X5 GPIO 466 (`A3_BOOT_MODE`) into BootROM download mode (`USB 696d:7633`), RAM-load `spl_im_burn_signed_nand.img.pro.enc` → `u-boot.bin` (`USB 3902:7634`), run `oem gen_spinand_header`, and flash all 10 targets via `flashall_spinand_over_x5.sh` (automatically detects eFuse security type and 256 vs 512 MiB NAND geometry).
3. **Dongle (`0800`) Blank-NAND Recovery:**
   - Qualcomm EDL (`9008`) + QFIL/Firehose/Sahara using `ENPRG9x07.mbn` / `NPRG9x07.mbn` + `contents.xml` + `partition.mbn` + all images; restore backed-up `0:EFS2` / `0:EFS2_BAK` QCN/NV afterwards.

---

### Part B — Built-In Software Factory Reset (Clean Factory State on a Running Beni)

Static inspection of `system.img` and `mondo.img` across all 6 `lz110` builds (`V26.10.28.04`–`V26.12.04.01`) reveals a **complete, production-grade built-in software factory-reset pipeline** — plus auxiliary storage-formatting hooks:

#### B.1 Primary Built-In Factory Reset Flow (`/cmd/system/factory_reset_req` → `/md/bin/md_factory_reset` → `md_sys --factory-reset-data`)

1. **Trigger & Pre-Flight Admission (`md_sys`, `factory_reset_service.c`):**
   - Triggered over the local Zenoh bus on topic **`/cmd/system/factory_reset_req`** (response on **`/cmd/system/factory_reset_rsp`**; payload protobuf `SystemFactoryResetReq`).
   - Rejects immediately if camera status is unavailable or camera is actively recording (`"Factory reset rejected while camera is recording"`), or if USB gadget manager is not ready / storage is exported to a USB host via MSD (`"Factory reset refused: storage is exported to the USB host"`).
   - On acceptance: persists the crash-recovery marker **`/private/factory-reset/pending`**, replies accepted immediately to the App, and spawns **`/md/bin/md_factory_reset <sequence>`** (protected by `flock` on `/run/md_factory_reset.lock`).
   - **Power-loss / crash resume:** On every subsequent boot, `md_sys` checks `md_factory_reset_pending()` (`/private/factory-reset/pending`) and automatically resumes `/md/bin/md_factory_reset` before normal business services start.
2. **Writer Drain & A350 Peer Reset (`/md/bin/md_factory_reset`, 10,113 B shell script — identical size across all 6 `lz110` builds):**
   - Sends `SIGTERM` (1 s grace) then `SIGKILL` to all `/md/bin/*` processes and `unfsd`, **preserving only** `/md/bin/md_videotrans`, `/md/bin/md_netmanager`, and `/md/bin/hciattach_aic` so Wi-Fi/BLE can still deliver failure replies if needed.
   - Reads `/sys/class/socinfo/board_id`; for LZ110 (`12289 <= board_id <= 16383`, i.e. `0x3001`–`0x3FFF`), exports **GPIO 467 (`EXT_RST`)** and pulses it HIGH for `0.5 s` then LOW to hard-reset the A350 vision SoC so A3 cannot write back stale state over NFS/xchip while X5 cleans storage.
   - Ensures `/mnt/internal` is mounted and runs **`/md/bin/md_sys --factory-reset-data [sequence]`** (retrying up to `RESET_MAX_ATTEMPTS=5` with linear backoff `attempt * 2` s).
3. **Exact Data Wiped vs. Preserved (`md_sys --factory-reset-data`, `factory_reset.cpp` + `reset_parameters.cpp`):**
   - **Wiped / reset:**
     - **`/mnt/internal`** user media and data (internal 16 GiB exFAT storage).
     - **`/blackbox/log`** and **`/blackbox/analytics`** (runtime logs & analytics cache).
     - **`/private/bt_authorized_devices.txt`** (Bluetooth pairings).
     - **`/private/transport-security`** and **`/private/md_open/transport-security`** (App & SDK transport security sessions/keys).
     - **`/private/param_center/param.db`** — **two-phase atomic whitelist rebuild** (`param_center` → `/private/factory-reset/parameters/old`, rebuild clean DB → `param_center`, with automatic rollback on failure so activation/odometer/unlock whitelist records are never lost).
     - **OP-TEE KeyManager lifecycle reset hooks** in `md_sys`: `xkm_factory_reset`, `xkm_factory_reset_force`, `xkm_lifecycle_factory_reset`, `xkm_lifecycle_factory_reset_full`.
   - **Explicitly preserved (never destroyed):**
     - **External SD card storage** (`"Factory reset data cleanup completed; SD storage preserved; reboot required before business restart"`).
     - **Factory identity & hardware calibration in `/private`:** `/private/lz100_sn_tree.json`, `/private/lz100_core_board_sn`, `/private/uwb/cali_result.json`, `/private/uwbaddr.txt`, `/private/uwbaddr2.ini`, `/private/.internal_formatted`.
     - **Whitelisted parameter-center fields:** device activation state, mileage/odometer, and derived unlock records.
4. **Completion & Diagnostics:**
   - Saves up to 80 stage-timestamp lines to `/private/factory-reset/last_run.log` (never user data), removes `/private/factory-reset/pending`, `sync`s, and loops `/sbin/reboot`.
   - On exhausted retries, logs to `/private/factory-reset/failed`, sends `/md/bin/md_sys --factory-reset-reject <seq> <ret>` (`ret=3` → App code `200907` if internal storage is unwritable/damaged; `ret=1` → `200001` otherwise), rolls back `/private/factory-reset/parameters/old` → `/private/param_center`, clears `pending`, and reboots.

#### B.2 Auxiliary Storage-Formatting & Recovery Mechanisms

- **A3 SD Card & Coordinated Storage Format (Zenoh bus routes in `md_bus_routing.json`):**
  - `/cmd/storage/prepare_format_req` → `/cmd/storage/prepare_format_rsp` (X5 instructs A3 to close camera/file owners before internal format or USB MSD handoff).
  - `/cmd/storage/a3_format_req` → `/cmd/storage/a3_format_rsp` (X5 instructs A3 to format A3's SD card).
  - `/cmd/storage/format_complete_ind` (X5 releases A3 storage ownership gate).
- **Boot-Time Internal Storage Check (`S66format_internal`):**
  - Runs under `/run/internal-storage-ownership.lock` before `md_sys`/NFS/camera start.
  - Verifies exFAT writability using temporary probe files **`/mnt/internal/.internal-recovery.XXXXXX`** (1-byte `dd conv=fsync` + `rm`).
  - Uses format marker `/md/.internal_formatted` (pre-verity `V26.10.28.04`) or `/private/.internal_formatted` (verity `V26.11+`, `MONDO_AVB=1`).
  - **Refuses auto-format** if `MONDO_AVB=1`, if a USB host has the LUN exported, or if any existing filesystem signature or marker is present.
- **Boot-Time `blackbox` Recovery (`S65mountall`):**
  - `force_format_part_list="blackbox"` auto-formats `blackbox` (`mkfs.ext4 -O 64bit -L blackbox -F`) if `e2fsck` returns `>= 4`, except when `lz100-mondo-system` disables `blackbox` auto-format to preserve `/blackbox/upgrade/mondo-avb-migration.pending`. `private` is **never** in `force_format_part_list`.

#### B.3 Does Clean Stock OTA Re-Flash + Built-In Factory Reset Achieve a Full Software Factory Reset?

**YES — with two exact version-gating caveats verified from `ota_process` and `md_upgrade`:**

1. **Why combining both is completely clean:**
   - On `V26.11+` (`lz100_mondo_system_verity_v1`), `system` (`/`) and `mondo` (`/md`) are **read-only `dm-verity` filesystems** and `hbre` (`/usr/hobot`) is mounted `ro`. Therefore, **zero runtime user state can persist in `boot`, `system`, `mondo`, or `hbre`** — all mutable state lives strictly in `internal`, `blackbox`, `private`, and (optionally) external SD.
   - Running the built-in Zenoh **`/cmd/system/factory_reset_req`** cleanly wipes all user/pairing/media/log/param state while safely preserving `/private` hardware identity/calibration and OP-TEE device certs.
   - Flashing a **verified stock OTA** over Beni's local Wi-Fi AP (`192.168.7.1`, UCP/Zenoh + HTTP TUS 1.0.0) writes clean stock `vbmeta`/`boot`/`system`/`mondo`, A3, Dongle, and MCUs to the inactive A/B slot (with gated rollback confirmation in `S99ota_update_check.sh` on `V26.11+`).
2. **Two concrete caveats for stock-to-stock re-flashing:**
   - **Anti-downgrade & same-version skip:** `ota_process` rejects packages whose `data.json` `sys_version` is lexicographically lower than `/etc/version` (`"package version:%s is lower than system version:%s!"`), and `md_upgrade_config.LZ110.toml` sets `skip_if_firmware_version_matched = true` on `X5Core` (`0x0300`). Therefore:
     - **Moving forward** (e.g., from `V26.10.28.04` → `V26.11.19.01` or `V26.11.19.01` → `V26.12.04.01`) works cleanly out of the box with unmodified stock `.plain.unsign` packages.
     - **Re-flashing the exact same version** is skipped by `md_upgrade` unless the module version differs; **downgrading from `V26.11+` back to `V26.10.28.04`** is blocked by `ota_process` (and `V26.11+` `ota_process` additionally enforces the `lz100_mondo_system_verity_v1` profile).
   - **Never overwrite both A/B slots back-to-back** without confirming clean boot, Wi-Fi AP, and OTA health on the newly active slot, and **never enable `sec_antirollback_update` or `nosec_antirollback_update`** (both are `0` in every archived build).

---

## 4. Artifact Index

- **Master catalog summary JSON (all 62 builds / 24 analyzed):** `$HOME/.local/share/beni-lab/analysis-all-fw/master_summary.json`
- **Download ledger (62 entries, redacted):** `$HOME/.local/share/beni-lab/analysis-all-fw/logs/download_results.json`
- **Per-build static inventories (24 JSON files):** `$HOME/.local/share/beni-lab/analysis-all-fw/inventory/`
- **Extracted manifests, `gpt.conf`, `data.json`, `vbmeta.img`, `md_upgrade` configs & init scripts:** `$HOME/.local/share/beni-lab/analysis-all-fw/configs/`
- **Deep factory-reset & bootloader recovery dump:** `$HOME/.local/share/beni-lab/analysis-all-fw/factory_reset_findings.json`
- **Preserved full unpacked trees (15 builds):** `$HOME/.local/share/beni-lab/analysis-all-fw/unpacked/`
- **Permanent verified ZIP archive (22 downloaded + `index.json`):** `$HOME/.local/share/beni-lab/firmware-archive/`
- **Analysis & sync scripts (outside git):** `$HOME/.local/share/beni-lab/analysis-all-fw/scripts/`
