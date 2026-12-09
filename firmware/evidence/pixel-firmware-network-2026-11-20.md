# Pixel 3: what crossed the proxy during Firmware Center Retry?

**Result:** Mondo made direct TCP connections during the retry window. No Mondo connection was observed through the system proxy. The app still reported that firmware information could not be loaded. This is socket and tunnel metadata, not a decrypted HTTP trace or a packet capture file.

## Method

- Physical Pixel 3, Android 12, signed-in Play build `com.mondorobotics.mondo.app` 1.0.105. Android reported app UID `10021`. Beni's card had no available version. The phone's existing VPN was left running.
- First observed the app's TCP sockets without a proxy during entry to Firmware Center and Retry. Then temporarily configured a loopback HTTP CONNECT proxy on the Pixel. The proxy forwarded TLS unchanged and selected metadata by the socket owner's UID. Socket states were sampled independently using Android `ss`, filtered to Mondo's UID. No account tokens, headers, query strings, or response bodies were saved.
- The **positive control** was a shell-originated CONNECT to `www.mondorobotics.com:443`: the proxy identified shell UID `2000`, connected upstream, and returned `200 Connection Established`. No HTTP request was made inside this control tunnel. An earlier probe with a different proxy binary failed upstream DNS and was excluded; the successful control below used the Android system resolver.

## Observations (UTC, November 20)

| Observation | Direct evidence |
|---|---|
| No-proxy comparison | Mondo-owned sockets included established TCP connections to `52.9.114.128:443`, `54.183.191.112:443`, and `47.88.128.4:443` during the observation window. |
| 03:31:22–23, positive control | Shell CONNECT was logged; the upstream TCP connection succeeded. |
| 03:31:28, on-screen Retry with proxy configured | No Mondo UID CONNECT was logged. The independent socket sampler saw Mondo open direct connections to `54.193.179.63:443` and `52.52.179.73:443`. Connections to the first address progressed from `SYN-SENT` to `ESTAB`; only `SYN-SENT` was sampled for the second. The latter is **not** proof of a timeout. |
| End of window | Firmware Center still showed **Unable to load firmware information. Please try again.** No release or download action appeared. |

The times correlate these connections with the test; they do **not** identify which, if any, carried a firmware lookup rather than background traffic. An established TCP socket does not establish TLS success or an HTTP response. This test cannot distinguish a backend error from a missing device version, an absent offer, or another app condition. It does not establish certificate pinning.

The original unset proxy configuration was restored. The listener, process, and temporary relay binary were absent on readback; the existing VPN was still connected. No CA was installed, no update command was pressed, and no firmware bytes were obtained. The next discriminating comparison is the same Firmware Center check after the app has read a current version from a connected Beni.
## Powered-on comparison — November 20, 03:41 UTC

This time the owner authorization screen progressed to Android's temporary Wi-Fi confirmation. After **Connect**, Android recorded successful association with `Beni-000000` (`level2FailureCode=NONE`, RSSI −21 dBm). The Pixel received `192.168.7.10` with gateway `192.168.7.1`. Mondo nevertheless showed **Failed to connect** and its device card remained **Offline**. Android reported no active default network while on Beni's Wi-Fi and reported the SIM as absent. This does not establish that lack of internet caused the app-level failure. Reopening the app caused Android to rejoin Beni's network; Firmware Center still had no device version or release offer. Closing the app released its temporary Wi-Fi request, and the Pixel returned to its usual Wi-Fi with an active default network. No firmware was downloaded, uploaded, or installed.

## Mondo-only packet capture — November 20, 11:19 UTC

On the USB-authorized Pixel 3, PCAPdroid 2.0.3 was installed from its upstream release after SHA-256 verification. Capture was requested with app filter `com.mondorobotics.mondo.app`, local PCAP output and TLS decryption off. Mondo Play build 1.0.105 was on Firmware Center. One **Retry** was tapped at 11:19:42 UTC. Of 249 captured packets, 219 preceded that UTC second and 30 were in or after it; the earlier period includes foregrounding the app, not just idle traffic.

- Before Retry, DNS mapped `us-api.mondorobotics.com` to `54.193.179.63` and `52.52.179.73`. DNS also resolved `us-mondocut.mondorobotics.com` to a different pair of addresses; its lookup alone does not tie it to Retry.
- During the tap second, the phone opened fresh TCP connections toward port 443 on both API addresses. The TLS handshake outbound to `54.193.179.63` contained the hostname `us-api.mondorobotics.com`; encrypted traffic followed in both directions. The connection to `52.52.179.73` reset without application data. These are observations at the capture VPN, not a server-side trace.
- Firmware Center still displayed **Version unavailable** and **Unable to load firmware information. Please try again.** The capture confirms the API host contacted around Retry, not the HTTP path, method, request fields, response status, reason for failure, or firmware object URL. No download or Upgrade action was pressed.

Private Mac artifact: `~/Library/Application Support/beni-lab/mondo-capture-20261120.Syr5pO/mondo.pcap` (81,125 bytes; SHA-256 `0cf6aa72466aaede97c63cc31f53d050e641c32e0bcfbc6d49f1e7728b3571e1`). The phone's shared-storage copy was removed. Capture was stopped; Android Settings showed Tailscale **Connected / Always on** again, with its original lockdown setting (`0`). No CA was installed.
