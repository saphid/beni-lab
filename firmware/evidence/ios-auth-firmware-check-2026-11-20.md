# Mondo iOS: account session and firmware version lookup

## What the iPhone recorded

Mondo's own diagnostics record `POST https://us-api.mondorobotics.com/app/v1/files/package/latest`. On November 20, 2026 at `22:56:04` (device-log time; timezone not established), the app logged HTTP `200` and application code `0` for that route. In the same second its `getLatestFirmware` handler logged code `0`, version `V26.10.28.04`, and file size `1035929866`. These are app records, not an independent packet capture.

At `23:13:18` the app again logged a successful response on the route, but that entry did not print a version. Nine of the 19 app-owned logs in the iMazing export mentioned the route. Some entries recorded HTTP `401`; the logs do not establish why. Repeated lines are not necessarily separate user actions.

The advertised byte count exactly matches the [previously recovered firmware ZIP](iphone-firmware-file-check-2026-11-20.md). The version is what the service offered this iPhone at the recorded check, not a measurement of the version installed on Beni or a live check of what is offered now.

## What is known about authentication

The app logs distinguish signed-out state and record successful HTTP responses for login and session renewal. They also record email verification-code and password-related operations. This supports an account session that the app can refresh; it does not identify which sign-in method this owner used. The firmware-check records do not identify a credential header, scheme, or token type. They cannot distinguish a bearer token from a cookie or another mechanism, or establish which session credential the firmware handler used.

### Which credential is most likely?

The independent [open_ineb client at revision 559ea62](https://github.com/k5njm/open_ineb/blob/559ea622a175b2d6a20affa394963ef4ff81fa81/tools/fetch_ota.py) provides a specific hypothesis. After login it assigns the account **access token** to the client session (line 119). Its shared request code formats that value as an `Authorization` header with the `Bearer` scheme (line 53). Its latest-package method uses that shared code (line 147). The client does not select the refresh token for that operation. This was a source review, not a run against Mondo.

This is evidence about an Android-derived community client, not an iOS capture: it defaults to the global service, whereas this iPhone logged the US service. To confirm the header scheme on iOS, the missing observation is the **outgoing** header name and scheme on the exact successful POST, with its value omitted. A header showing `Bearer` would confirm the transport scheme but would not by itself prove which login response field supplied it.

## What the supplied Charles session shows

`Mondo.chlz` (866,626 bytes; SHA-256 `e41a6fe2eaee92976aabddc6ff053e7fc40c7c3a7ddd5c5466f0ad38adbf3c78`) contains 80 transaction metadata records. Their start times span **2026-11-20 23:08:36–23:12:29 UTC**, converted from the export's explicit `+11:00` offset. All 80 methods are `CONNECT`, not application-level HTTP methods.

Records 42, 43, and 44 name `us-cdn.mondorobotics.com:443`. All three say SSL Proxying was not enabled for that host. Records 43 and 44 show response-body byte counters of 1,054,337 and 17,283,372 respectively; these are tunnel counters, not identified HTTP files or evidence of a complete firmware download. No transaction names the US API host, and neither its hostname nor the latest-package path appears in plaintext in the archive members. This session therefore establishes CDN traffic, but not whether the API was contacted outside Charles, why the app reported a failure, the firmware response, or the credential scheme. Only aggregate or Mondo-specific metadata is recorded here; the raw session was not copied into the repository.

## Exit-node observation during a refresh

On November 20, 2026, from 23:45:04 to 23:46:31 UTC (nearest second), a passive counter on `the lab host`'s `tailscale0` interface observed the iPhone Duo while the owner refreshed the page that displayed an available update. The counter matched TCP or UDP port 443 between that phone and IPs resolved on the exit node at capture start. For `us-api.mondorobotics.com`'s addresses it counted **240 outbound and 171 inbound packets**; for `us-cdn.mondorobotics.com`'s addresses it counted **43 outbound and 33 inbound packets**. Directions are from the phone's perspective. Capture stopped normally after the owner reported the refresh.

This confirms bidirectional network traffic via the exit node during the window, not a particular HTTP request or successful firmware lookup. IPs can be shared, and the counts span the window, not just the tap. No packet payloads were saved. The counter cannot establish the new release number, a firmware download, the credential used, or whether Charles caused the earlier failure.

## Artifact provenance and limits

### Release-history check (November 21, 2026 UTC)

Searched all 19 app-owned `Container/**/*.log` entries in the saved `Mondo.imazingapp` export for the literal routes `/app/v1/files/package/list` and `/app/v1/files/package/latest`. The former had zero matching lines; the latter had 67 lines across nine files, all mentioning `POST`. Lines are not distinct requests. This supports the latest-package lookup in these sessions; it neither proves the app never uses the list route nor covers a new interaction after the export.

The Beni User Manual §§15.1–15.2 describes Firmware Center showing the offered version and its release notes before download. These sections do not describe a list of previous releases. A live check of the Duo could not establish whether the current screen has another control: iPhone Mirroring ended because the phone was in use before Firmware Center could be inspected. No update or download was initiated.

### Examined artifacts

- App Store IPA on the Mac: `~/Desktop/Mondo-1.0.105.ipa`, 313,688,354 bytes, SHA-256 `79bf6692ff6b96ec4e60e1b12ff623b866c9826d97f2ba539f7db5fec8f8bf7b`.
- Bundle: `com.mondorobotics.mondo.app`, version `1.0.105`, build `1000105`. Both the Runner executable and the Flutter App binary report `cryptid=1` (encrypted code). Neither was decrypted.
- The IPA includes Google Sign-In, Sign in with Apple, AppAuth and Flutter secure storage. Inclusion alone does not show that any of them supplies the credential for this route.
- Runtime evidence: app-owned logs under `Container/` in `~/Desktop/Mondo.imazingapp`. Only the diagnostic facts above are reproduced; no account identifiers, session values or signed download URLs are included. No new vendor request was sent and no firmware was installed for this check.
