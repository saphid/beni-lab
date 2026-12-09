# Beni firmware delivery: what would identify the actual package?

No firmware bytes, release URL, release digest or update transaction were obtained. No update, version replay, certificate change or device write was attempted. The version `26.10.28.04` was visible beside **Firmware center** on the earlier paired-iPhone screenshot; it is not a package URL or a newly offered release. On the follow-up check, iPhone Mirroring reported **Connection Interrupted** after a reconnect attempt, and the lab Wi-Fi adapter was not associated with Beni. We could not read the current offer or cache state.

## Evidence for a phone relay

In the official Android 1.0.85 APK, `lib/arm64-v8a/libapp.so` contains all three of the following groups. These are static strings from the actual binary, not events observed in Charles or on iOS.

| Stage | Evidence | Limit |
|---|---|---|
| Vendor to phone | `FirmwareDownloader`, `Firmware downloaded`, `Auto-download latest device firmware on WiFi`, and a warning to free up **phone** storage | Strong evidence that a release can be cached before installation; not proof that this phone holds one. |
| Package identification | `firmware_component_candidate_package_id`, `firmware_component_candidate_package_version`, `firmware_component_candidate_package_sha256`, and `Local firmware checksum` | Distinguishes package version from app or installed-device version. These are field names, not populated values, public links, or evidence that clients can choose an older release. |
| Phone to device | `Firmware upload`, `UpgradeTaskUploadTransport.`, `Firmware upload rejected`, separate download/upload duration metrics | Strong evidence for a distinct upload step. Does not establish the destination port or transport, whether upload changes the container, or whether Beni *never* downloads directly. |

The physical Beni [previously advertised](wifi-advertised-topics-2026-11-19.txt) `device/status/ota/upgrade_progress` and `device/cmd/ota/upgrade_control_rsp`. Neither is evidence that the package bytes travel on these topics. The earlier Charles session exercised live view, **not OTA**, so its empty Beni host filter is not evidence about update traffic.

**Android local-file import check (November 20):** Decoded the binary Android manifest in the official `1.0.85` APK (SHA-256 `5e245c0353d25bac4cdf37182cc8a617d93c2d1a0832501b3dbce144d0e33412`). Its activity and activity-alias filters contain no Android share action or file/content/ZIP MIME handler. The main activity advertises launcher and USB-accessory actions; the two `VIEW` filters belong to push-notification activities, not document handlers. This rules out a declared Android Files “Open with Mondo” or share-sheet ZIP import in that build. It does not rule out a picker launched from inside the app or describe the uploader's wire protocol. The paired Play build `1.0.105` was not examined in this manifest check. The iPhone [capture record](iphone-firmware-file-check-2026-11-20.md) separately establishes that the stock ZIP was recovered, not that any update was sent.

The public [Mondo app download](https://www.mondorobotics.com/pages/app) and [support downloads](https://www.mondorobotics.com/pages/support/product-tutorials) offered the companion app, not a verified standalone retail firmware image. A filename check of the APK entries found upgrade-interface artwork but no clearly named firmware image. That search cannot exclude an opaque embedded object. No supported public historical-version selector was identified.

## Android cloud lookup: routes found, packets not captured (November 20)

The Mac's `adb devices -l` listed no attached Android device during this check. The official US website APK's HTTP HEAD reported `Content-Length: 296478027` and an ETag matching the cached `1.0.85` APK's MD5. That made the cached website copy useful for static inspection but did not supply the Pixel's Play `1.0.105` binary.

The following exact path literals each occur once in `lib/arm64-v8a/libapp.so`, and none of them occurs in `classes.dex` or `lib/arm64-v8a/libmondo_native.so`. The names in the next column occur in the Flutter library; they are not a recovered call graph.

| Literal in APK | Related model/method names | Interpretation |
|---|---|---|
| `/app/v1/files/package/latest` | `getLatestFirmware`, `GetLatestPackageReq`, `GetLatestPackageRsp`, `LatestPackageInfo` | Strong candidate for the vendor's latest-package lookup. |
| `/app/v1/files/package/list` | `listFirmwares`, `GetPackageListRsp` | A listing operation is represented; not proof that a normal check calls both list and latest, or that arbitrary releases are eligible. |
| `/app/v1/files/getDownloadUrl` | `GetDownloadUrlResp`, `DownloadUrlData`, `downloadUrl`, `ossPath` | Consistent with a separate object-to-download-URL step. This is a generic files route, not proof that the firmware path always calls it. |
| `/app/v1/files/app-update/check` | `AppUpdateCheckSource` | Separate candidate for updating the phone app itself. Do not equate it with Beni firmware discovery. |

The already-recovered iOS release sidecar contains an `ossPath` that is not an absolute URL, plus a SHA-256; it contains no `downloadUrl` field. That is consistent with separating release identity from a temporary download address, but it does **not** establish whether the address is temporary, where Android obtains it, or the request fields. No private storage path or signed URL is reproduced here.

The initial [Pixel Retry observation](pixel-firmware-network-2026-11-20.md) recorded TCP connection metadata during a **failed** release lookup. The later Mondo-only PCAP identified the hostname, but neither observation revealed an HTTP path, method, headers, body, call order, or response status. No vendor API was queried or replayed in the static inspection. The robot upload is a different transaction: these checks do not decide whole outer ZIP versus individual components.

### Same-build comparison: the Pixel's installed Play 1.0.105

Read the package manager's paths on the same USB-authorized Pixel used for Retry. Copied only `base.apk` (SHA-256 `cfe5530a160acd9fdfb044308fa355eb09f1cd573e654731016ba3817bb838d3`) and `split_config.arm64_v8a.apk` (`bd025f8c2107b8bc8216858ef7748831249167ed810b3b51558faa6d668d3151`) privately on the Mac. No app data, tokens or traffic were needed. Inside the ABI split, `lib/arm64-v8a/libapp.so` has SHA-256 `ac214b52ed10790c342fb8140490df187c87a969807a1ffabd0f44cc8e37fedb`.

- All four route literals in the table above occur once each as ASCII in this library. `getLatestFirmware`, `GetLatestPackageReq`, `GetLatestPackageRsp`, and the exact visible Firmware Center error also occur. This verifies the candidates on the build that made the captured connection; it is not a call graph.
- `global-api.mondorobotics.com` occurs as ASCII in the same library. An exact ASCII/UTF-16LE search there did **not** find `us-api.mondorobotics.com`. Yet the latter is the TLS hostname observed on Retry. The origin-selection mechanism is undetermined; joining a static route to either host does not prove a transmitted URL.
- The [community author's account](https://www.reddit.com/r/MondoRobotics/comments/1y0grw1/open_ineb_reverse_engineered_beni/) independently describes deriving stock firmware lookup from Android. A [separate owner's report](https://www.reddit.com/r/MondoRobotics/comments/1xvcmaq/beni_firmware_update_crashes/) concerns an already-visible version and progress resetting, not the Pixel's pre-download error. Neither identifies the cause here.
- Household DNS was **not** independently verified: the documented AdGuard Home host lacked the required host-facts file, and the documented archive is on a failing mount. The two addresses in the [11:19 UTC result](pixel-firmware-network-2026-11-20.md#mondo-only-packet-capture--november-20-1119-utc) are from the phone capture, not router history.

### Play 1.0.105: Firmware Center Retry callback traced offline

**Result:** the compiled Retry callback has two paths to the same stock request builder: `POST /app/v1/files/package/latest`. The paged `/package/list` builder is separate. These are code paths, not decrypted packets. The app can return without issuing a request.

| Link | Build-specific verification (hexadecimal instruction or pool offsets) |
|---|---|
| UI → callback | Inside `0xf40934`, the failed-state branch loads the observed English error and Retry label, constructs the button and installs its callback. The function-object slot loaded at `0xf40a30` is `0x7ad28`; it resolves to entry `0xf4325c`. The same English error also appears in a different accessory dialog; that dialog was not used to identify the firmware-page callback. |
| Callback → latest check | Direct calls from `f4325c → c0dfc8 → 14bb6f0 → a3dfd4 → 1403608 → 1403934 → 1403a6c → 6cdda8`. The penultimate function loads `getLatestFirmware`. A second path from `14bb6f0 → c0e09c → 12f313c → 12f33b0 → 13031c8 → 1303430 → 1303558 → 6cdda8` passes through automatic-cache logic and `queryLatestWithContext`. This establishes reachability, not two network calls per tap. |
| Method and route | In `0x6cdda8`, the instruction at `0x6cde08` loads pool slot `0x5840` (`POST`), and the pair at `0x6cde10` loads `0x3a208` (`/app/v1/files/package/latest`). Both are passed into the common request routine `0x1301bdc`. `listFirmwares` separately calls `0xb23910`, loading `0x7cac8` (`/app/v1/files/package/list`). |
| Why a tap need not send it | The traced paths contain checks for device readiness, missing installation identity, insufficient hardware information, unavailable product model or missing historical version. Those are possible exits on different branches, not a diagnosis of this Pixel. |
| Regional host | The region-selection handler (`0x15266a8`) calls the endpoint refresh routine (`0x1526a20`), which calls the active-region key builder (`0xac4d10`, `endpoint_active_region_`). The app also has a separate endpoint cache (`endpoint_cache_v2_`) and handles keeping the current endpoint in memory if persistence fails. This establishes region-aware endpoint state, **not** which cache value or fallback supplied the host during Retry. The previous TLS capture, independently, identifies the US hostname. |

**Method and limits:** analysis used the private ARM64 library with the SHA-256 above. A disposable analysis copy indexed the original snapshot symbols for DAE 0.1.17 without changing the instruction bytes; no modified binary was installed. The analyzer's Dart 3.11.6 profile matched the snapshot fingerprint but is marked unverified. Cross-checks used the original instructions, decoded object-pool offsets, the callback function object's entry, and direct ARM64 branch targets rather than nearby strings or decompiler-generated names. A fresh stock Retry at **11:33:13 UTC** still displayed the same error. No app-UID logcat lines appeared in the sampled post-tap window. No server response code or body was established, no request was replayed, and Upgrade was not pressed.

### Live US API and signed-in app comparison — 11:41 UTC, November 20

Between 11:41:17 and 11:41:18 UTC, a client without credentials sent one request to each of four exact app paths at `us-api.mondorobotics.com`. Every response was HTTP **401** with a JSON `message` of `Unauthorized` and no `data` field. No redirects were followed. The three POSTs used `{}`; no device ID, storage path, account headers or release selection was supplied.

| Request tested | Purpose indicated by the APK |
|---|---|
| `POST /app/v1/files/package/latest` | Firmware Center's latest-package query |
| `POST /app/v1/files/package/list` | Paged package listing |
| `GET /app/v1/files/getDownloadUrl` | Generic download-URL lookup; GET was tested, not verified as the app's verb |
| `POST /app/v1/files/app-update/check` | Companion-app update check, not a Beni firmware query |

These responses do not establish which requests would pass routing or input validation after authentication. At 11:41:48 UTC the signed-in Pixel was on Firmware Center, and a new tap on **Retry** returned **Version unavailable / Unable to load firmware information. Please try again.** No HTTP status was visible for the app request; do not attribute the anonymous 401 to it. No session token was exported or replayed. No firmware was downloaded or installed.

### Account authentication in Play 1.0.105

The [physical Pixel sign-in record](android-firmware-attempt-2026-11-20.md#signed-in-firmware-check--november-20-03200323-utc) distinguishes account login from robot connectivity: the US screen offered verification-code or password login. After human verification and email-code login, the app showed the owner's existing robot card while the robot was offline.

Offline inspection of the same ARM64 library identified code references to these authentication diagnostics (described here in English):

- A login-status check distinguishes an invalid primary credential, unsuccessful recovery, an application error, and a request exception. These are distinct outcomes rather than synonyms for HTTP 401.
- A read-request handler describes synchronizing a derived credential with the current session. On application code `10007`, a diagnostic describes refreshing that credential and retrying the read **once**. Another handles a refresh that produced no usable access token. This is evidence for that handler, not for a universal token protocol across every API.
- Separate read and write checks reject use of a stale page across a session change; a pending read can also discard its response. The app contains a sign-in-again message for expired sessions.

The checks above were identified from object-pool values referenced by ARM64 instructions, not from private app storage. A bounded direct-call search (four edges from the latest-package builder) did not establish that Firmware Center uses the derived-credential handler. It can miss deeper or indirect calls. There is no authenticated HTTP trace to identify the credential used for that route or to establish session expiry as the cause of Retry's failure. No credentials were read or refreshed, no account was signed out, and no API request was made in this check.

## The least disruptive way to acquire and verify bytes

### What the Android upgrade pipeline distinguishes (offline APK check, November 20)

In the same verified Android 1.0.85 APK, the names `FirmwareUpgradePipeline`, `FirmwareUpgradeExecutor`, and `UpgradeTaskPipeline` occur in the compiled Flutter `libapp.so`. The sole DEX file does not define classes with these names. We extracted printable literals and checked DEX class definitions; this is **not** a decompiled call graph or a captured transaction. The following reconstruction uses independent UI strings, failure codes and timing field names:

| Stage | Evidence in the compiled app | What it establishes |
|---|---|---|
| Select and validate package | `firmware.cloud_tab`, `firmware.local_tab`, candidate ID/version/SHA-256 fields, error text for missing release SHA-256 or size, `APP_OTA_PACKAGE_CONFLICT`, `APP_OTA_INTEGRITY_MISMATCH` | Selection and phone-side validation are distinct from installation. The local tab and same-name/different-source warning do not establish an arbitrary-file importer or that modified packages are accepted. |
| Prepare | Fold/stow confirmation UI, canceled upload-readiness check, `upgrade_preparing_duration_ms` | The app accounts for device readiness; one UI path asks the owner to stow Beni before upgrade. No universal battery threshold was established. |
| Upload | `Firmware upload rejected: status=`, `APP_OTA_UPLOAD_TIMEOUT`, `upgrade_uploading_duration_ms` | File upload is a separately timed operation that can fail before installation. Generic HTTP upload and multipart strings elsewhere in the binary are not tied to this operation by these observations. |
| Verify and install | `APP_OTA_BOARD_VERIFY_TIMEOUT`, `APP_OTA_BOARD_INSTALL_TIMEOUT`, `upgrade_verifying_duration_ms`, `upgrade_installing_duration_ms` | Board verification and installation are monitored separately. Upload success is not upgrade success. |
| Confirm outcome | `waitPostUpgradeReboot`, `APP_OTA_REBOOT_NOT_OBSERVED`, `APP_OTA_RECONNECT_TIMEOUT`, `APP_OTA_POST_BOOT_VERSION_MISMATCH`, `upgrade_version_check_duration_ms` | The app accounts for a reboot, reconnection, and a post-boot version comparison. A lost connection is not itself evidence of a successful upgrade. |

The labels describe handled conditions, not proof every board, accessory or release takes the same branches. No stock Android OTA upload trace or authenticated application-layer payload was available for comparison to the recovered iPhone ZIP. No update was initiated in this check.

**November 20 — vendor documentation:** The English [Beni User Manual v1.0](https://www.mondorobotics.com/cdn/shop/files/Beni_User_Manual_EN_V1.0_2026-10-29.pdf?v=9637599087748140056), sections 15.1–15.2 (printed pages 62–63), explicitly separates download and installation. From the Beni device card, open **More Functions → Firmware center** on an internet connection. If a release is offered, **Download now** saves the complete package to the phone; the manual calls for free space of at least 1.5 times the package size. Stop at **Firmware downloaded**. **Upgrade all** is a separate operation. The device need not be connected during the download, but the instructions start from a device card; they do not establish that a fresh, unpaired account has one. A disconnected card can show a last-known version. This confirms the intended workflow, not a firmware URL, exported file, or observed transfer. SHA-256 of the **manual**, not firmware: `9c1d13e3cff7359f386d79d1f36c8869594c87191307c65c3027725d9d80a57c`.

1. First check the paired app for an **already downloaded** or **download-only** offer. Identify the target (robot vs accessory), offered version, package size and, if shown, the package digest. Do not treat a combined download/install action as download-only. Do not initiate an installation just to collect a trace.
2. If Charles already shows the official download with a readable body, preserve only that response body as binary, plus UTC time, byte length, HTTP status and any range metadata. [Charles iOS](https://www.charlesproxy.com/documentation/ios/) supports sharing one transaction to desktop; its [response viewer](https://www.charlesproxy.com/documentation/using-charles/requests-responses/) supports saving the body. Keep it private; do not publish session exports, credentials, or signed URL parameters. If only a TLS tunnel is visible, it is **not** the firmware file.
3. Compute the file's SHA-256 and compare it with the vendor's digest for that target/version **if available**. Distinguish an error page, manifest, partial range, or transfer encoding from the complete package. A self-computed digest identifies the saved bytes but does not authenticate them. For an old release not offered by the app, request the specific package and checksum from [Mondo support](https://www.mondorobotics.com/pages/support).
4. To establish that the robot receives the same file, a separate observation is necessary: during a normally intended update, compare the complete application payload going **to the robot** with the downloaded package after removing only documented transport framing. A match in size or timing, a progress event, or an encrypted packet trace does not prove byte equality. The earlier USB packet-count attempt lacked macOS capture permission even for metadata. If the app does not expose a readable payload, a vendor-provided package/export is preferable to changing trust or bypassing validation. The vendor container itself may be the desired artifact; it need not be unpacked or decrypted to hash it.
