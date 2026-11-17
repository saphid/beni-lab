# Zenoh-over-UCP wire spec (Mondo app ↔ Beni)

Static analysis of `libmondo_native.so` (arm64) + `libapp.so` (Dart AOT) from the
official `MondoApp.apk`. No traffic was sent to the robot. Addresses are file
VAs in `libmondo_native.so`. Confidence is tagged per item.

Zenoh runs **inside** the existing UCP transport. There is a thin "UCP-link"
framing layer (magic bytes A4/A5/A6/A7) between UCP and zenoh-pico. zenoh-pico
1.9.0 is embedded and driven through an *external link* whose read/write go
through UCP, not a socket of its own.

---

## 1. UCP-link frame format

Encoder `mdZenohOverUcpFrameEncode` (0xe5c24); header-size helper
`mdZenohOverUcpFrameHeaderSize` (0xe5c04); parser
`mdZenohOverUcpFrameParserAppend/Init/Reset` (0xe5dd8 / 0xe5d78 / 0xe5dbc).

Encoder signature (from register use): `encode(kind w0, seq w1, data x2, len x3,
out x4, cap x5, &written x6)`.

Four frame "kinds", selected by `w0`, each with a magic byte
(0xe5cd4/0xe5cec/0xe5d14/0xe5d1c) and header size (0xe5c04):

| kind (w0) | magic | header bytes | seq field | carries |
|-----------|-------|--------------|-----------|---------|
| 1 | **0xA4** | 5 | u32 **big-endian** | control: **link OPEN / SYN** (initiator → acceptor) |
| 2 | **0xA5** | 5 | u32 big-endian | control: **OPEN-ACK / established** |
| 3 | **0xA6** | 5 | u32 big-endian | control: **CLOSE / FIN** of a generation |
| 4 | **0xA7** | 3 | u16 big-endian | **DATA: one zenoh batch** |

Byte layout (confidence: **high** — read directly from the store sequence):

- A4/A5/A6 (5-byte header): `magic, seq[31:24], seq[23:16], seq[15:8], seq[7:0]`
  then optional payload (handshake frames use len 0). Stores at
  0xe5d20–0xe5d40.
- A7 (3-byte header): `0xA7, seq[15:8], seq[7:0]` then payload. Stores at
  0xe5cec–0xe5d40.
- Payload copied verbatim after the header (`memcpy`, 0xe5d58); total written =
  header_size + len (0xe5d64 `str x19,[x6]`).

**No checksum, no CRC** anywhere in encode/parse (confidence: high).

### A7 payload = a *streamed* zenoh batch (2-byte LE length prefix)

For kind 4 the encoder validates (0xe5c50–0xe5c84, then 0xe5c98 `cbz w10 → -1`)
that the caller's `data` **already begins with a 2-byte little-endian length
equal to `len-2`**, and that `len` is in the u16+2 range. It then copies the
whole thing (including that prefix) into the frame.

That is exactly zenoh-pico's *streamed* link framing (`Z_LINK_CAPABILITY_STREAMED`,
the 2-byte LE `_z_frame` length used on TCP/serial). So:

> **One zenoh-pico transport batch → one A7 frame → one UCP packet.**
> It is the **TCP-style 2-byte LE stream length**, not the UDP "one batch, no
> length" style. The length prefix is part of the A7 payload; the A7 header adds
> its own `A7 + u16 seq` on top.

Confidence: **high** (the `ldrh [x2]` vs `len-2` check is unambiguous).

The inbound parser (0xe5dd8) and its per-frame callback (0xe19a0) confirm the
mirror image: A7 → feed payload to the link reader (`...LinkAppend`); A4/A5/A6 →
drive handshake state.

### Worked example (constructed, not captured)

zenoh batch `AA BB CC DD EE` (5 bytes), link generation seq = 1:

```
streamed payload : 05 00 AA BB CC DD EE          (2B LE len=5, then batch)
A7 frame         : A7 00 01 05 00 AA BB CC DD EE  (A7 | seqBE=0x0001 | payload)  len 10
UCP datagram     : 51 0D 0000 0000 1600 44332211  A7 00 01 05 00 AA BB CC DD EE
                   ^b0 ^b1  una  sn   len  ts(u32)  \---------- A7 frame ----------/
```

UCP header per existing `ucp.py`: byte0=0x51 (magic5|v1), byte1=0x0D
(= (type3<<2)|BAK, see §2), len field = 12+10 = 22. una/sn/ts filled by the UCP
layer. (byte1 value: confidence **high** by analogy to observed video=0x05.)

---

## 2. Handing frames to UCP; inbound routing; type code

### Outbound: Zenoh = UCP type code 3, reliable (BAK)

- The zenoh external link's write callback is the "production port" writer at
  **0xe8494** (installed by `mdZenohOverUcpProductionPort`, 0xe8450, as the
  port's `write` fn pointer, stored at port+8). `mdZenohOverUcpLinkWrite`
  (0xe6098) calls it after `FrameEncode`.
- That writer builds a UCP tx descriptor and calls `ucp_send` (0x72674) with the
  16-bit type/flags word = **0x0103** by default → UCP **type field = 3**,
  **flags bit0 = BAK (reliable)** (0xe8508/0xe8520).
- The Java fast-path `nativeSendDds` (0x62420) hardcodes the same **0x0103**
  (0x6247c) → confirms **Zenoh/DDS rides as UCP type code 3, reliable**.
- Special case in 0xe8494 (0xe84d8–0xe8504): if the frame is an A7 whose first
  zenoh message byte `frame[5]` has bit5 clear and low-5-bits ∈ {7,8}, it instead
  uses **0x0800** → **type 0, unreliable**. This is a small subset (looks like
  zenoh keep-alive / specific transport messages). Most data goes type-3 reliable.
  Confidence: type-3-reliable **high**; the exact type-0 trigger **medium**.

On the wire, byte1 = `(type<<2) | BAK`. type3|BAK = **0x0D**; type3 no-BAK = 0x0C.
(Observed video = type1 → 0x05/0x07, which fits `(1<<2)|1` and the FRAG bit.)

### Inbound: UCP type code → callback

`ucp_rx_thread` (0x742c8) extracts the 2-bit type from the reassembled segment
(`ubfx w8, w26, #0xa, #2`, 0x7442c) and dispatches to slots registered by
`ucp_register_rx_cb`/`ucp_register_dds_cb`:

| UCP type (byte1 bits 2-3) | slot | callback | purpose |
|---|---|---|---|
| 0 | 0x33f4b0 | `native_rx_msg_callback` (0x60228) | control / "UCP:" keepalive (magic `55 43 50 3a`="UCP:" checked at 0x74440) |
| 1 | 0x33f4b8 | `native_rx_video_callback` (0x60d4c) | H.265 video (matches observed 0x05/0x07) |
| 2 | 0x33f4c0 | `native_rx_audio_callback` (0x613d8) | audio |
| 3 | 0x33f4c8 | `native_rx_dds_callback` (0x609ac) | **Zenoh / DDS** |

So **inbound Zenoh is UCP type code 3** (flags & 0x0C == 0x0C). Confidence: **high**.

When the Zenoh channel is active, `mdZenohOverUcpProductionPort` (0xe8548)
*overrides* the type-3 dds slot with its own handler **0xe86e0**, which forwards
the UCP payload into `mdZenohOverUcpFrameParserAppend` → A7 → `...LinkAppend`
(0xe66cc) → the session reader. (0xe85b4 `ucp_register_dds_callback`.)

### `mdZenohOverUcpInjectHbFrame` (0xe15ac) — does Zenoh ride in the heartbeat?

Partly, on the **inbound** side. `native_rx_msg_callback` (the **type-0/msg**
path) inspects payload byte0: if it is **0xA7** (0x60284) it calls
`mdZenohChannelInjectHbFrame` (0x764c0) → `mdZenohOverUcpInjectHbFrame` (0xe15ac)
→ a *second* frame parser (`...FrameParserAppend`, 0xe1608) dedicated to the HB
channel. So A7 zenoh frames that arrive piggybacked in the message/heartbeat
(type-0) stream are also extracted and fed to the zenoh session, in addition to
the primary type-3 path. `InjectHbFrame` does **not** itself build heartbeats; it
is the "an A7 arrived in the msg/HB channel, inject it into zenoh" hook.
Confidence: **high** for the 0xA7→inject wiring; **medium** on when the robot
actually uses this vs the dedicated type-3 channel.

(The client's own 0x10-flag heartbeats with the 11-byte ACK block are pure UCP
reliability, unrelated to zenoh.)

---

## 3. Port / socket

**Zenoh uses the SAME UDP socket as everything else (UDP :9007). There is no
second port.** Confidence: **high**.

- `mdZenohOverUcpProductionPort` (0xe8450) does not hold a port number; it fills
  a struct of 4 function pointers (write=0xe8494, connection-state=0xe8544,
  register=0xe8548, drop=0xe85e8). `mdZenohOverUcpPortIsValid` (0xe7308) only
  checks those 4 pointers are non-null.
- Those functions call `ucp_send` / `ucp_get_sock` / `ucp_register_dds_callback`
  — i.e. the existing singleton UCP socket (`g_sock_objs`). No `bind`/`socket`
  for zenoh, no locator string, no `9007`/`udp/…:port` in the native strings
  (only the unused zenoh default multicast scout `udp/224.0.0.224:7446` and
  `0.0.0.0`). `mdZenohOverUcpCreateWithPort` (0xe163c) "port" = this I/O
  abstraction, not a transport port.

---

## 4. Session setup

- `mdZenohOverUcpSessionInit` (0xe777c): just `pthread_mutex_init` +
  `z_internal_session_null`. No I/O.
- `mdZenohOverUcpSessionOpen` (0xe77d4): `z_config_default` (0xe9130 →
  `_z_config_default`) then **`zp_open_with_external_link`** (0xeb200) with the
  link descriptor; on success `z_session_take`. **No locator is inserted** — the
  external link replaces scouting/connect. Confidence: **high**.
- Open **mode** = arg `w3`. In `mdZenohOverUcpStart` (0xe1c0c) the mode is
  `cset w1, ne` of `config.role (ctx+0x90) == 1` (0xe2a34/0xe2a44), i.e. derived
  from a role field: role 1 → mode 0, else mode 1. These are the low whatami
  modes (client/peer); `zp_open_with_external_link` requires mode < 2 (0xeb224
  `cmp w3,#2; b.lo ok`). Which numeric = client vs peer: **medium** (not proven;
  most likely the app opens as **client**, role 1).
- **zenoh-pico version**: `mdZenohChannelGetZenohPicoVersion` (0x765f4) → string
  **"1.9.0"** (@0x32fa0); source hash
  `c67cd71a151a8c16588340a4540b89204441d731dfc537178e053e3ed3f60189`
  (`...GetZenohPicoSourceHash`, 0x76600). zenoh-pico 1.x ⇒ **protocol version
  byte 0x09** in the InitSyn. Confidence: version string **high**; the 0x09
  protocol byte **medium-high** (inferred from the 1.x line, not read off an
  encoder constant).

### Startup ordering (what the app sends first) — `mdZenohOverUcpStart`

*(Corrected — see "Handshake detail" below; the first pass mislabelled A4/A6.)*
The app is the **initiator, role 1** (config[0]=1 at 0x7672c/0x767dc); the robot
is expected to be the **acceptor, role 2**.

1. When UCP reports connected, the connection-state observer (0xe2c0c) sets
   "link attempt active" (+0x18c) and, for role 1, "open pending" (+0x190).
2. If an older generation is still recorded, the app first sends **A6 (CLOSE)**
   for it (0xe2354, retried 0xe23ac). On a fresh start there is none.
3. Initiator path (0xe2408): `gen = max(1, last+1)`, `...LinkCreate` (0xe2470),
   then **A4 (OPEN, kind 1)** with that gen (0xe29e8).
4. Wait up to `max(3*5000 ms, 1000)` = **15 s** for **A5** with the same gen
   (deadline +0x140, 0xe27bc–0xe27dc; checked 0xe22bc–0xe22fc).
5. On A5: `...SessionOpen` (0xe2a50 → zenoh InitSyn/InitAck/OpenSyn/OpenAck as
   **A7** data), `...SessionStartBatching` (0xe2bac), then the app sends its own
   **A5** (0xe2bd4) to mark established.
6. Steady state: `...SessionKeepAlive` (0xe292c) + `...SessionRead` (0xe252c).

So the very first zenoh application byte only appears after the A4/A5 link
handshake; the first zenoh bytes themselves are a standard zenoh-pico InitSyn
inside an A7 frame. Confidence: ordering **high**; "InitSyn is the first zenoh
message" **high** (standard zenoh-pico `_z_open` path).

---

## 5. Security — is any zenoh payload encrypted / signed?

**No. At the zenoh layer the app publishes plain bytes to plain key
expressions.** Confidence: **high**.

- `mdZenohOverUcpSessionDeclarePublisher` (0xe7bc0): key from
  `z_view_keyexpr_from_str` (plain string), encoding `z_encoding_from_str`
  (`application/protobuf`, string @0x2c6bd), `z_declare_publisher`. No crypto.
- `mdZenohOverUcpSessionPublisherPut` (0xe7d38): payload via
  `z_bytes_copy_from_buf` → `z_publisher_put`. Raw bytes, **no signing/HMAC/
  encryption** in the native path.
- `mdZenohChannelCreateWithSecurityVersion` (0x766c4): the "security version"
  only selects *which publisher topics are allowed* (via
  `...CreatePublisherDefinitionsForSecurityVersion`, 0x785f8, which
  strcmp-filters the catalog entry **`app/security/session`** @0x2c200,
  0x786b8/0x786d0). It does **not** turn on transport encryption.
- The `/cmd/security/...` topics (`local_tls_identity_req/rsp`,
  `device_attest_req/rsp`, `e2e_provision_req/rsp`, `device_activate_*`,
  `core_board_sn_*`) are **application-level** request/response topics in the
  same plain protobuf-over-zenoh catalog — an app-layer attestation/activation
  handshake, not a wrapper that encrypts other traffic. So a Python client can
  send plain protobuf puts; whether the robot *acts* on a command may depend on
  having completed `device_activate` / `local_tls_identity`, but that is an
  application gate, not zenoh-layer crypto. Confidence that it's app-layer:
  **high**; whether activation is *required* before motion commands: **unknown
  from static analysis** (see §6).

### Key-expression format

- **Publish** key = literal **`"app"` + catalog topic**. Built in
  `mdZenohChannelProjectPublisherDefinitions` (0x7832c): it mallocs `strlen+4`,
  writes the 3 bytes `'a','p','p'` (0xe784a8 `0x7061`→"ap" + 0x784a4 0x70→"p"),
  then memcpies the catalog topic (which starts with `/`). Result e.g.
  **`app/cmd/real_rl/control_request`**. Confidence: **high**.
- **Subscribe** key = **`device/**`** (string @0x33af6, used in
  `mdZenohOverUcpSubscribe` call at 0x76830), encoding `application/protobuf`.
  So the robot's replies/telemetry are published by the robot under `device/…`
  and the app subscribes with the `**` wildcard. Confidence: **high**.
- **No serial number is embedded** in the publish key expressions in the native
  layer — topics are used verbatim with the fixed `app/` prefix. (The many
  `device/lz100/...` strings in `libapp.so` are UI asset keys, not zenoh keys.)
  Confidence: **high** for native; a serial-scoped namespace is not used here.

---

## 6. Making the robot stand up / unlock / drive

- **Drive / locomotion command topic: `app/cmd/real_rl/control_request`**
  (catalog `/cmd/real_rl/control_request`, with ack `/cmd/real_rl/control_ack`).
  Confidence: **high** that this is the RL locomotion control channel.
- Dart (`libapp.so`) strings confirm the **velocity payload fields `vx`, `vy`,
  `wz`** (linear x/y, yaw rate) and a **`BodyAction`** message type — i.e. the
  drive command is a protobuf with vx/vy/wz, and body actions (stand/fold) are a
  separate `BodyAction`. Confidence: **high** that these tokens exist;
  **medium** on exact protobuf field numbers (not recovered — Dart AOT, and the
  `.proto` is not in the binary as plaintext).
- Stand/fold is UI-driven: Dart strings `control_stand_up`,
  `control_post_stand_up`, `camera_stand_up`, `fpv_stand_up`,
  `camera_long_press_stand`, `fold`, `fold_confirm`, `fold_cancel`,
  `body_action_not_allowed`, and asset keys `robot_folded`/`robot_standing`.
  These map to a **`BodyAction`** sent over the same `real_rl` / body-action
  command channel. The `body_action_not_allowed` string implies the robot
  gates body actions by state. Confidence: tokens **high**; exact topic/enum for
  stand-up vs fold **medium** (likely an enum inside `BodyAction` on
  `app/cmd/real_rl/control_request` or a sibling, not a distinct string topic).
- **Does drive require a Zenoh command first / an unlock?** Not determinable
  from static analysis. There is clearly an activation/attestation suite
  (`/cmd/security/device_activate*`, `device_attest*`, `local_tls_identity*`)
  and a `body_action_not_allowed` guard, so the robot probably refuses motion
  until some app-layer state (activation and/or a mode/stand sequence) is set.
  But nothing in the binary proves the exact precondition. **State this as
  unknown rather than guess.** Confidence: **low/unknown**.

---

## Implementation checklist for the Python client

1. Keep the existing UCP codec. Add UCP **type code 3** with **BAK (reliable)**;
   wire byte1 = `0x0D`. Route inbound type-3 UCP payloads into a zenoh feed.
2. Implement the UCP-link handshake: send **A4** (`A4` + u32 BE generation,
   gen starts at 1) and wait up to 15 s for **A5** with the same generation.
   **A6 is CLOSE**, not open.
   Confidence: high on frame format; **medium** on the exact generation value /
   retry timing to use.
3. Wrap each zenoh-pico batch as **A7**: `A7 | u16 BE generation | u16 LE
   batch_len | batch`. Feed inbound A7 payloads (strip `A7`+seq, keep the
   2-byte-LE-prefixed batch) to zenoh-pico as a **streamed** link.
4. Open zenoh-pico **1.9.0** as **client** over this as an external/custom link
   (no locator). Protocol version byte 0x09 (verify against a real capture).
5. Declare publisher **`app/cmd/real_rl/control_request`** (encoding
   `application/protobuf`), subscribe **`device/**`**. Payloads are plain
   protobuf; no signing/encryption.
6. Expect a possible activation/`body_action_not_allowed` gate before motion —
   confirm empirically.

### Things NOT determined by static analysis
- Exact protobuf schemas (field numbers) for control_request / BodyAction.
- Whether activation/attestation is a hard precondition for driving.
- What puts the robot into an active acceptor attempt, if UCP connect alone does not.
- The precise trigger set for the type-0-unreliable zenoh path (vs type-3).
- client-vs-peer numeric mode mapping (role 1 ⇒ mode 0, assumed client).

---

# Handshake detail (follow-up: A6 SYN gets no A5)

**Headline:** the opener magic is **0xA4, not 0xA6.** The receive-side decoder
(`...FrameParserAppend` dispatch callback 0xe19a0) treats **A6 (kind 3) as a
link CLOSE/teardown**, and silently drops a close for a link it has no record of.
That matches exactly what the hardware did: the robot ACKed the UCP reliability
but the Zenoh/link layer ignored the A6. Resend as **A4**.

This is grounded in both the encoder (0xe5c24) and the decoder (0xe5fa0 +
callback 0xe19a0), which agree on magic↔kind:

| magic | kind (w1) | decoder action in callback 0xe19a0 | meaning |
|-------|-----------|-------------------------------------|---------|
| 0xA4 | 1 | role==2 only; record generation into +0x15c/+0x160, reset link byte counter `[x19]=0`, broadcast (0xe1a7c–0xe1ab4) | **OPEN / SYN** |
| 0xA5 | 2 | if generation == current +0x158, set ready flag +0x1a4=1, broadcast (0xe19f0–0xe1a14) | **OPEN-ACK / established** |
| 0xA6 | 3 | if generation == current +0x158, finalize attempt with status 0x9d via 0xe4e78 (0xe1ab8–0xe1ad8) | **CLOSE / FIN** |
| 0xA7 | 4 | append payload to link reader via `...LinkAppend` (0xe1a28–0xe1a58) | data |

So my §1 table's "what each magic means" was wrong on A4/A6: **A4 = SYN,
A6 = FIN.** A5 = established-ack is unchanged.

## (a) Exact SYN bytes, payload, generation, cadence

- **No payload.** The control-frame helper (0xe548c) calls
  `mdZenohOverUcpFrameEncode` with **data=NULL, len=0** (0xe54b8 `x2=0`,
  0xe54bc `x3=0`). A4/A5/A6 are therefore **exactly 5 bytes**:
  `magic | seq[31:24] | seq[23:16] | seq[15:8] | seq[7:0]` — magic + u32 **big-
  endian** generation, nothing after. No version/ABI/role/session-id/nonce byte
  rides in the frame. (The zenoh-pico version/InitSyn only appears later inside
  A7 data frames.) Confidence: **high**.
- **Generation value** (`mdZenohOverUcpStart`, 0xe2410–0xe2428): `gen = (cur+1 <=
  1) ? 1 : cur+1`, where `cur` is the last generation at ctx+0x158. So it is a
  **monotonic counter that starts at 1 and increments by 1 per connection
  attempt**; always **non-zero**, **not random, not time-based**. A fresh client
  should use **gen = 1**. (So the coordinator's gen=1 was already correct — only
  the magic was wrong.) Confidence: **high**.
- **Cadence:** not a fixed 200 ms. The opener is sent once per attempt; the Start
  loop then blocks in `pthread_cond_timedwait` (0xe28f0) for a timeout of
  `max(3 * keepalive_ms, 1000)` (0xe27bc–0xe27d4), with `keepalive_ms` =
  config+8 = **5000** in the production build (set at 0x767bc/0x767cc, value 0x1388).
  So ~**15 s** per attempt before it resyncs, not sub-second. A tight 1 ms
  `nanosleep` (const @0x37760 = {0,1000000}) only guards the per-packet busy-retry
  when the UCP send buffer is momentarily full (0xe2394), not the handshake rate.
  Confidence: timeout formula **high**; interpretation of the two config fields
  (config+4 = u16 1457 / 0x5b1, config+8 = u32 5000) as tunables **medium** —
  5000 is the keepalive/timeout base; 1457 (ctx+0x94) is used by `...LinkCreate` (0xe2458) and as a size bound in `...PublishForAttempt` (0xe32d8), so it is most likely the max link payload (1460 − 3-byte A7 header).

## (b) Which writer / UCP flags the SYN rides

- The SYN goes out through the **production link writer** (ctx+0x108 fn table →
  0xe8494), reached via the helper's `ldp x0,x8,[x19,#0xd8]; blr x8` (0xe54e4).
  That writer calls **`ucp_send` with the 16-bit flag word 0x0103**
  (0xe8508/0xe8520) → **UCP type code 3, BAK (reliable)**, i.e. wire byte1 =
  **0x0D**. Confidence: **high**.
- It is **not** sent on the type-0 (0x0800) path: that path is gated on the
  payload being an A7 whose first zenoh byte has low-5-bits ∈ {7,8} (0xe84d8–
  0xe8504); a 5-byte A4 control frame fails that test and takes the 0x0103
  branch. Confidence: **high**.
- It does **not** ride inside the 16-byte heartbeat control word or the 11-byte
  ACK block, and it is not sent via `nativeSendData`. The HB-channel frame
  parser (`InjectHbFrame`, 0xe15ac) is **inbound-only** demux of A7 data that
  happens to arrive in the type-0 msg stream; the client never emits control
  frames there. So: **send the A4 as its own UCP type-3 reliable packet**, same
  as you were already doing for A6. Confidence: **high**.

## (c) What the acceptor validates before replying A5 (= what the robot checks)

From callback 0xe19a0 (the robot runs this as role 2). In order:

1. **Top gate (applies to every frame), 0xe19b8–0xe19c4:** process only if
   `ctx+0x18c != 0` **and** `ctx+0x188 == 0`. 0x18c = "a link attempt is
   currently active"; 0x188 = "attempt already fully finished". **If the robot
   has no active attempt (0x18c == 0) it drops the A4 outright.** This is the
   important caveat — see (d).
2. **On A4 (0xe1a7c):** require **local role == 2** (`ldr w8,[x0,#0x90];
   cmp w8,#2; b.ne ignore`). Then, if a generation is already recorded
   (0x158 != 0) and the incoming generation `seq <= 0x158`, **ignore** (stale/
   replay); otherwise **accept**: store `seq` into 0x15c and 0x160, zero the link
   read cursor `[x19]=0`, and `pthread_cond_broadcast` to wake its Start loop,
   which then builds its side and sends **A5** with the same generation.
3. **On A5/A6:** require the incoming generation to **equal** the currently
   tracked generation (0x158); otherwise ignore.

So the robot checks: link-attempt-active, local-role==2, and a **strictly
increasing (fresh) generation**. There is **no nonce, token, serial, or
signature** in the link frame for it to validate — just the generation ordering.
Confidence: **high**.

## (d) Preconditions before the Zenoh channel / link will come up

- **The robot must have an active link attempt (+0x18c set) for it to even look
  at your A4** (gate in (c.1)). In this library that flag is set by the **UCP
  connection-state callback** (observer 0xe2c0c, stored at 0xe2d14, registered via
  `ucp_register_connection_state_callback` at 0xe85c0), i.e. it becomes true
  when the UCP session reports *connected*. If the robot runs the same code as
  the acceptor (role 2), completing `ucp:sync`/`ucp:ack` should be enough. The
  robot's own binary is not available, so this is an inference by symmetry.
  Confidence that the gate exists: **high**; that UCP connect satisfies it on the
  robot: **medium**.
- On the app side the channel is started by `NativeZenohBridge.nativeStart` →
  `mdZenohChannelStart` → `mdZenohOverUcpStart`, which spawns two worker threads
  (0xe1c94 / 0xe1cd8). This is internal app plumbing and needs no extra robot
  command.
- **The "UCP:" probe is not replied to.** `native_rx_msg_callback` (0x60228)
  only matches payload byte0 ∈ {0xA7 → inject into zenoh HB parser, 0xAE → other}
  and otherwise logs and forwards the packet up to Java via JNI
  (`CallVoidMethod`, 0x60624). There is **no branch that echoes the robot's
  "UCP:" 0x09 0x02 … probe**. So you do **not** need to answer the 0.5 s
  "UCP:" probes to bring up Zenoh. Confidence: **high**.
- **0xFE heartbeat seed:** no `0xfe` constant appears in `native_rx_msg_callback`,
  `nativeSendHeartBeat` (0x62534) or `nativeSendData` (0x621c0). The Java/Dart
  layer supplies the heartbeat payload bytes, and native sends them with flag
  word **0x0800** (type 0, no BAK; 0x6263c). Any 0xFE seed is Dart-level heartbeat
  content, and the Zenoh link code never reads it. It is not a Zenoh precondition.
  Confidence: **high** for native; the Dart heartbeat content was not decoded.
- No separate Dart/Kotlin "unlock" call is required *at the link layer*; the
  only hard native precondition is that both ends are in an active, non-finished
  attempt with matching increasing generations.

## Corrected concrete byte sequences

Client → robot **link OPEN (SYN)**, generation 1, as a standalone UCP type-3
reliable packet:

```
A-frame (5B)  : A4 00 00 00 01              ; 0xA4 | u32 BE gen=1
UCP datagram  : 51 0D <una16> <sn16> 1100 <ts32>  A4 00 00 00 01
                ^b0 ^b1(type3|BAK)           len=12+5=17 (0x0011 LE)
```
(byte1 = 0x0D; use your reliable sn counter; una/ts as usual.)

Expect back, robot → client, same transport, **OPEN-ACK**:
```
A5 00 00 00 01              ; 0xA5 | u32 BE gen=1  (echoed generation)
```
Then both sides exchange **A7** data frames carrying the zenoh-pico
InitSyn/InitAck/OpenSyn/OpenAck (§1/§4). To tear down, send:
```
A6 00 00 00 01              ; 0xA6 | u32 BE gen=1  = CLOSE (what you were sending)
```

**Action for the coordinator:** change the opener from `A6 00 00 00 01` to
**`A4 00 00 00 01`** (same UCP type-3 reliable framing, gen starts at 1). If A4
still gets no A5, check in this order: (1) A4 was sent after the robot reports
UCP connected; (2) the generation is strictly greater than any generation the
robot has accepted in this UCP session. The earlier A6 frames did not change it:
A6 with a generation that does not match is ignored (0xe1ab8). So gen=1 is fine
on a fresh session. The robot's generation resets to 0 on every UCP
connection-state change (0xe2d8c). After a link that was accepted and then lost,
use gen+1 or reconnect UCP; (3) the frame went out as a type-3 reliable packet
(byte1 0x0D). After those, the remaining cause is a robot-side precondition that
the app binary cannot show.
