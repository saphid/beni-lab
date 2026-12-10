# Beni firmware & protocol research

Reverse-engineering notes and tooling for the **Mondo Robotics Beni** (`lz110`) companion
robot — its OTA firmware, its encrypted control protocol (MD-TS over Zenoh), its telemetry,
and its hardware. All of it was produced from a robot the author owns, with the author's own
account, by **static analysis and local Wi-Fi/BLE sessions** — no vendor servers were
attacked and no third party's device was touched.

> **Unofficial.** Not affiliated with or endorsed by Mondo Robotics. This is owner research
> and interoperability tooling. Check your own warranty, local law and the vendor's terms
> before using any of it against hardware.

## What is (and isn't) here

**Here:** the author's own tools, written analysis, and *metadata* about the firmware —
filenames, sizes, module IDs and **SHA-256 hashes**.

**Not here:** Mondo's actual firmware images. Those are Mondo's copyrighted software and are
**not redistributed in this repo**. The verified archive of firmware ZIPs lives separately
(see [Firmware archive](#firmware-archive)); the hash inventories below let anyone verify a
copy they obtain themselves.

## Tools (`tools/`)

Pure-Python where possible; several run under `python3 -I`. None print secrets.

| Tool | What it does |
| --- | --- |
| `beni_fetch_firmware.py` | Log in with your own Mondo account and download a firmware package, verifying SHA-256 / MD5 / CRC. |
| `beni_firmware_sync.py` + `run_beni_firmware_sync.sh` + `systemd/` | Daily watcher/archiver: diffs the catalog, archives new packages with verified digests. Credentials come from `BENI_EMAIL` + `$BENI_PASSWORD_CMD`. |
| `beni_fw_verify.py` | Offline OTA-ZIP verifier and bare-metal recovery-readiness auditor (zip-slip/bomb/symlink-safe; validates the `0000` manifest). |
| `beni_e2e_client.py` | Read-only **MD-TS** end-to-end encrypted Zenoh client (X25519 + HKDF-SHA256 + AES-256-GCM): version, serial, crypto info, module versions, telemetry listen. |
| `beni_ble_pair.py` | BLE MD-TS key-provisioning / activation client (GATT `0000fff0`). |
| `beni_telemetry.py` | Protobuf telemetry + HMS fault decoder, schemas extracted from the firmware descriptors. |
| `beni_virtual_robot.py` | Offline "Virtual Beni" digital twin that speaks the real MD-TS + Zenoh protocol, for testing clients with no hardware. |
| `check_firmware_inventory.py` | Validate a firmware package's structure against the published inventories in `evidence/` (no archive needed — see below). |
| `beni_replay.py`, `beni_sim_console.py` | Replay saved simulator snapshots / run one local OpenBeni sim snapshot. |
| `check_usb_descriptors.py`, `usb_descriptors.py`, `check_wifi_framing.py`, `download_mondo_ipa.py` | Host-side USB-descriptor and Wi-Fi-framing checks; owned-app IPA fetch. |

## Analysis & evidence (`docs/`, `evidence/`)

- **[`evidence/firmware-analysis-2026-12-05.md`](evidence/firmware-analysis-2026-12-05.md)** — the architecture writeup: two SoCs (X5 Linux + A3 coprocessor), the MCU cluster, the `md_bus` internal bus, OTA engines, and the modification surface.
- **[`evidence/firmware-catalog-report-2026-12-06.md`](evidence/firmware-catalog-report-2026-12-06.md)** — full 62-build catalog audit and security timeline, incl. the AVB-signing correction and the `V26.11.11.01` hardening inflection (writable → dm-verity `mondo`, signed `vbmeta` on 23/23 X5 builds).
- **`evidence/firmware-*-2026-11-20.csv` / `firmware-volume-census-2026-11-20.json`** — per-member inventories (filename, module ID, version, sizes, CRC-32, SHA-256) for `V26.10.28.04`.
- **`evidence/firmware-archive-index-2026-12-09.json`**, **`firmware-catalog-summary-2026-12-06.json`** — the archiver's catalog index and per-build summary (hashes, versions, board/batch IDs).
- **`docs/`** and the dated `evidence/*.md` — the Wi-Fi/USB/battery link investigation, the OTA delivery trail, and the independent-client feasibility notes.

### Verify a firmware package

```sh
python3 tools/check_firmware_inventory.py            # checks evidence/ inventories are internally consistent
python3 tools/check_firmware_inventory.py --evidence-dir <dir>   # check a copy
```
This is a structural cross-check against the published metadata, not a re-hash of firmware bytes.

## Firmware archive

The verified ZIP archive (24 builds incl. all six `lz110` builds up to `V26.12.04.01`; 38
mid-era `sisyphus` builds are already gone from the vendor CDN) is **not in this repo** for
size and copyright reasons. It is hosted separately:

<!-- FIRMWARE_ARCHIVE_LINK -->
**Google Drive (anyone with the link):**
<https://drive.google.com/drive/folders/1a8axEwQSr1b8TdPzMV4dVqLPYxow3NVJ>

One subfolder per build, each with the firmware `.zip`, its `provenance.json`, and the `0000`
release manifest. Every file's SHA-256 is in the inventories above, so any download can be
verified independently (`provenance.json` carries the archiver's recorded digest).

## Status

Tooling and analysis are complete through `V26.12.04.01`. The MD-TS client, telemetry decoder
and virtual robot are the pieces that keep working value; the phone-capture and USB-probe notes
are an evidence record of dead ends. Host names, accounts and home paths have been removed from
everything here.
