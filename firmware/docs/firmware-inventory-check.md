# Check the public firmware inventory

From the repository root, run `python3 tools/check_firmware_inventory.py`. It reads three CSVs and one JSON census from `evidence/` for the **2026-11-20 capture of V26.10.28.04**. It uses only the Python standard library. It needs no firmware archive, network connection, or robot. To check a copy, pass `--evidence-dir DIRECTORY` with the same four filenames. A pass exits `0`; a validation or read failure prints a diagnostic to stderr and exits `1`.

| Public metadata | What the checker compares |
|---|---|
| Outer ZIP | Exact 19 target IDs plus manifest `0000`, including leading zeroes; filenames and versions; DEFLATE method; 1,038,551,347 total uncompressed bytes. The listed SHA-256 values form ten target-payload groups plus a separate manifest. Repeated payloads must agree on lengths, CRC and SHA-256. |
| Nested ZIPs | Exact `(parent ID, entry name)` pairs and kinds: ten X5 files under `0300`, and 26 A3 files and eight directories under `0301`. Directories must have zero length, zero CRC and no SHA-256. |
| Dongle RAR | All 14 expected file paths under `0800`, with positive byte lengths and SHA-256 strings. Paths from other tables do not count toward coverage. |
| Volume census | Exact eleven volumes: three X5 filesystems and four volumes in each A3 NAND profile. Entry categories, ELF machine codes and their integer counts must match the published snapshot. The two empty userdata volumes must still be present. ELF and script counts are subsets of regular files, not additional files. |

CSV checks also reject wrong headers, malformed row widths, duplicate member identities and malformed hex digests. Repeated JSON keys are rejected before comparing counts. Row order and JSON object key order are not significant.

**A pass is a structural cross-check, not a rehash.** For example, replacing a singleton's SHA-256 with a different unused 64-character lowercase hex string can still pass. The checker does not read member bytes, recompute CRCs or hashes, walk filesystem images, verify publisher signatures, or identify the firmware installed on a robot. See the [firmware contents report](../evidence/firmware-contents-2026-11-20.md) for the original byte-level checks and their limits.
