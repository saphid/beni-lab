# iPhone firmware file check — November 20, 2026

The owner reports **Firmware downloaded** in Mondo on the iPhone. We did not independently inspect that screen or obtain the package. Leave Mondo installed and do not clear its cache or start an upgrade.

The MacBook Pro's Apple device tools found the paired physical iPhone over the local network and identified Mondo `1.0.105` (`com.mondorobotics.mondo.app`). CoreDevice reported `containerAccessible: false`; a nonrecursive request for the app's Documents directory through CoreDevice did not return a listing. The standard local Finder backup directory existed and was empty. USB inventory did not show an iPhone, and the USB/mobile-sync discovery interface returned no devices. A separate attempt to reach the shared-documents service over the developer tunnel did not establish a connection. This does **not** establish that Mondo disables Finder File Sharing or that no copy exists on the phone.

Next: use a trusted USB connection and inspect **Finder → iPhone → Files → Mondo**, if offered. Copy a candidate file without moving it and record its byte length and SHA-256; compare a vendor digest if available. A file absent from shared Documents may reside in private storage. A new full-device backup is a separate, broader operation, and cache directories are not normally included. No backup, upgrade, restore, or change to the phone's trust settings was performed.

## Wired follow-up — 04:03 UTC

CoreDevice confirmed `wired` and `paired`, and USB mobile sync saw the iPhone. The owner saw no Mondo entry in Finder. An installation-service lookup succeeded for `com.mondorobotics.mondo.app` version `1.0.105` but returned neither of the requested document-sharing flags. The iPhone's shared-documents service refused a Documents-only request for that same bundle with `InstallationLookupFailed`. In context this is not an app-installation failure: the independent lookup found the app. Finder File Sharing did not expose the package. Its private storage location and backup eligibility are still unknown. No backup was started and no firmware bytes were extracted.

## USB backup in progress — 05:33 UTC

The owner then authorized a local backup. The Mac started a separate filtered MobileBackup2 run, retaining backup metadata and selecting incoming payloads by Mondo name. After the on-device passcode prompt the count advanced from 217,500 to 247,500 entries. There was no completed `Manifest.db` at that check. Zero stream-name matches is not a negative result: the completed manifest must be queried by app domain, and the presence of any indexed payload must be verified separately. No firmware had been extracted at this checkpoint.

## Bounded follow-up — 05:38:54 UTC

The original process was still running (16 minutes 4 seconds elapsed). Its log advanced from 252,500 to 360,000 processed entries during this check, with zero Mondo stream-name matches. `Manifest.plist` was still zero bytes and no `Manifest.db` was present. Without a readable index we cannot tell whether there is a Mondo firmware record, whether its payload was retained, or whether the backup is encrypted. No firmware was verified, copied, hashed, or installed. The existing job was left running; no further phone input was indicated.

## Completed backup — checked 05:59 UTC

The original run logged protocol completion and an unencrypted manifest. The index contained 44 Mondo regular files; the stream-name filter retained none of their payloads. A read-only query of Mondo's manifest records located these two entries under `Documents/firmware/cache/prod/2058ebfd64c5d68d7f7e2f2f0d999af00589dfaf0d8efa8d6a5bac01425105d1/`:

| Indexed filename | Indexed bytes | Backup file ID (not a content checksum) |
| --- | ---: | --- |
| `V26.10.28.04_0x3001_lz100-PRE-20260601-001_1GB.96a061.zip` | 1,035,929,866 | `5aec579a74935ca59bf57d62b8171470a8ce8130` |
| `.V26.10.28.04_0x3001_lz100-PRE-20260601-001_1GB.96a061.zip.meta` | 822 | `95f1285c19090e10bc737ec3f015d5107b8fdc0c` |

Neither file exists at its expected payload path in the filtered backup. This is positive evidence for a cached firmware ZIP in the phone's backup index, not verification of ZIP contents. No package bytes were recovered, hashed, or installed. A future authorized filtered capture could match these exact file IDs rather than the Mondo name; no second run was started.

## ZIP recovered — 06:56 UTC

The authorized second USB capture received both indexed payloads after the iPhone passcode was entered. The recovered ZIP is **1,035,929,866 bytes** and has SHA-256 `96a0612a672b56460250e8794430263f81a1c28195d8b63fbb5de8595b4fd6aa`. Its byte length, SHA-256, and MD5 all match Mondo's adjacent 822-byte metadata file. All 20 ZIP entries passed their CRC checks. This establishes integrity against the app's cached metadata, not an independent vendor signature check.

The ZIP, sidecar, and `provenance.json` are stored privately outside Git on `alexs-macbook-pro-1` under `~/Library/Application Support/beni-lab/firmware-capture-20261120/verified/`. The transfer was stopped after preserving and verifying both files; no complete second backup was needed. Nothing was installed on Beni.

## iMazing app-data export — 22:34 UTC

Found `~/Desktop/Mondo.imazingapp` on the Mac (1,058,724,350 bytes). The archive's `iTunesMetadata.plist` identifies `com.mondorobotics.mondo.app`, version `1.0.105`. Its `Payload/` directory contains only directory entries and `Runner.app/Info.plist`, not the Runner executable or Flutter frameworks. None of its 113 entries was named as a Charles, HAR or PCAP capture.

Streamed the single firmware ZIP from `Container/Documents/firmware/` without extracting the app container. Its size and SHA-256 exactly matched the 06:56 UTC verified package above. Its 822-byte metadata sidecar is present as well. This confirms the cached release, not the installed robot version, current server offer, or contents of Charles on the phone.
