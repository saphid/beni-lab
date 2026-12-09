"""The motor-owned UCP endpoint: nebi's `UcpClient` + `UcpEndpointSession` + UDP socket live on MotionCore's motor
event loop, so ONE thread owns every byte on the wire.

Why: the robot applies channel-0 joystick words last-arrival-wins (all 63 payload bits are allocated; the channel-0
`sn`/`ts_us` are ignored). nebi's session emits the current `joystick_word` from three places — explicit sends, the
200 ms heartbeat and the ACK after every datagram that carries a reliable segment (the real robot sends video
reliably, so often). If any of those runs on another thread than MotionCore's sender, a moving word can follow a
confirmed neutral. Here the tick (fence -> compose -> `send_joystick_word`), the heartbeat, the ACKs, connect and
close all run on the same loop, one after the other.

The rest of nebi's `AsyncNebiClient` stays on the app loop behind this module's facade:
  * `ThreadedUcpClient` replaces `client.ucp` (`connect`/`close` marshalled with `run_coroutine_threadsafe`;
    `connected`/`degraded`/`rx_silence_ms` are atomic snapshot reads of plain attributes).
  * `SessionFacade` replaces `client.ucp.session` for nebi: `send_zenoh_frame`/`send_audio_frame` are marshalled with
    `call_soon_threadsafe` (dropped if the session generation changed meanwhile); `tx_window_full` and the metrics are
    snapshot reads; `send_joystick_word(word)` NEVER reaches the wire: sticks, roll, one-shot triggers (jump, stunt,
    bit 62), body height (MotionCore's alone) and the stand/fold latch (bit 59, MotionCore's alone:
    `MotionCore.stand`/`sit`) are stripped and only nebi's LEVEL bits (posture, gear, estop 58, action, roll mode)
    are queued into a FIFO that the tick consumes one entry at a time, holding each for LEVEL_MIN_TICKS (so an
    estop toggle is never coalesced away).
  * nebi's callbacks (video, audio, zenoh, link lost, degraded) are marshalled to the app loop; the video backlog is
    bounded (dropping to the next keyframe), so a slow app loop never grows the motor loop's work.
  * Every datagram the session sends is checked to come from the motor thread (`foreign_sends` counts and drops any
    that do not).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from nebi.transport.ucp import UCP_TX_WINDOW_MAX, UcpClient, run_callback
from nebi.transport.ucp_codec import UCP_JOYSTICK_PAYLOAD_LEN
from nebi.types import DEFAULT_BODY_HEIGHT

logger = logging.getLogger(__name__)

# --- joystick word fields (nebi.types layout) -----------------------------------------------------------------
HEIGHT_SHIFT = 45
HEIGHT_RAW_MAX = 31
HEIGHT_BITS = HEIGHT_RAW_MAX << HEIGHT_SHIFT
POSTURE_BITS = 0x3 << 54
GEAR_BITS = 0x3 << 56
LATCH_BITS = (1 << 58) | (1 << 60) | (1 << 61)  # estop, action, roll mode
FOLD_LATCH = 1 << 59  # stand/fold latch: 0 -> 1 = fold (chassis disable), 1 -> 0 = stand. MotionCore's alone.
# What nebi may contribute: never motion, never body height (MotionCore always supplies it), never bit 59.
LEVEL_MASK = POSTURE_BITS | GEAR_BITS | LATCH_BITS
POSTURE_FOLD = 2

LEVEL_MIN_TICKS = 3  # each queued nebi level word is held this many ticks before the next one
OBSERVATION_TRACE_S = 2.0  # a Zenoh sample's tunnel frame must have reached the app loop within this before it
INGRESS_LAG_WINDOW_S = 1.5  # how long a measured app-loop delivery lag keeps counting against observation ages
LEVEL_FIFO_MAX = 256
VIDEO_BACKLOG_MAX = 6  # access units queued for the app loop before dropping to the next keyframe
AUDIO_BACKLOG_MAX = 200


def compose_word(level_word: int, motion_word: int, *, take_posture: bool, take_gear: bool, physical: bool,
                 allow_fold: bool = False) -> int:
    """The wire word: motion (sticks, roll, triggers) and body height always from MotionCore; posture/gear from
    MotionCore when it holds them, else from nebi's level word; estop/action/roll-mode always from nebi; bit 59 is set
    by the caller (`NebiSink.compose`). On the physical robot bits 54-55 never carry FOLD (2)."""
    take = ~LEVEL_MASK & ((1 << 63) - 1)
    if take_posture:
        take |= POSTURE_BITS
    if take_gear:
        take |= GEAR_BITS
    word = (int(motion_word) & take) | (int(level_word) & LEVEL_MASK & ~take)
    if ((word >> 54) & 0x3) == POSTURE_FOLD and (physical or not allow_fold):
        word &= ~POSTURE_BITS  # HOLD
    return word & ((1 << 63) - 1)


def strip_to_level(word: int) -> int:
    return int(word) & LEVEL_MASK


def word_height(word: int) -> float:
    """The body height a wire word carries (bits 45..49, raw/31)."""
    return ((int(word) & HEIGHT_BITS) >> HEIGHT_SHIFT) / HEIGHT_RAW_MAX


def height_bits(height: float | None) -> int:
    """Bits 45..49 for `height` (DEFAULT_BODY_HEIGHT when None), rounded like nebi's `JoystickState.pack_wire`."""
    h = DEFAULT_BODY_HEIGHT if height is None else max(0.0, min(1.0, float(height)))
    return (round(h * HEIGHT_RAW_MAX) & HEIGHT_RAW_MAX) << HEIGHT_SHIFT


class LagWindow:
    """Sliding-window maximum of app-loop delivery lags for Zenoh tunnel frames, keyed by delivery time. A monotonic
    deque (time increasing, lag decreasing) pruned by AGE, never by count, so no burst of other traffic can evict
    the sample that bounds an observation."""

    KEEP_S = 10.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._q: deque[tuple[float, float]] = deque()

    def add(self, t: float, lag: float) -> None:
        with self._lock:
            while self._q and self._q[-1][1] <= lag:
                self._q.pop()
            self._q.append((t, lag))
            while self._q and t - self._q[0][0] > self.KEEP_S:
                self._q.popleft()

    def max_since(self, t0: float) -> float | None:
        """Largest lag of a frame delivered at or after `t0` (None: no frame delivered since then)."""
        with self._lock:
            return next((lag for t, lag in self._q if t >= t0), None)


class SessionFacade:
    """What nebi sees as `client.ucp.session` (see the module docstring)."""

    def __init__(self, owner: ThreadedUcpClient) -> None:
        self._o = owner

    # never on the wire: level bits only, consumed by the motor tick
    def send_joystick_word(self, word: int) -> None:
        self._o.post_level_word(int(word))

    def send_zenoh_frame(self, frame_bytes: bytes, reliable: bool = True) -> None:
        if not reliable and len(frame_bytes) == UCP_JOYSTICK_PAYLOAD_LEN:
            raise ValueError("refusing an 8-byte unreliable Zenoh frame on Channel 0 (would be read as a joystick word)")
        data = bytes(frame_bytes)
        self._o.call_on_motor(lambda s: s.send_zenoh_frame(data, reliable=reliable))

    def send_audio_frame(self, opus_frame: bytes) -> None:
        data = bytes(opus_frame)
        self._o.call_on_motor(lambda s: s.send_audio_frame(data))

    @property
    def tx_window_full(self) -> bool:
        return len(self._o.inner.session._tx_window) >= UCP_TX_WINDOW_MAX

    # metrics: snapshot reads of plain attributes owned by the motor thread
    @property
    def rtt_ms(self) -> float:
        return float(self._o.inner.session.rtt_ms)

    @property
    def video_fps(self) -> float:
        return float(self._o.inner.session.video_fps)

    @property
    def video_kbps(self) -> float:
        return float(self._o.inner.session.video_kbps)

    @property
    def video_frames_rx(self) -> int:
        return int(self._o.inner.session.video_frames_rx)

    @property
    def audio_frames_rx(self) -> int:
        return int(self._o.inner.session.audio_frames_rx)

    @property
    def liveview_enabled(self) -> bool:
        return bool(self._o.inner.session.liveview_enabled)

    @property
    def joystick_word(self) -> int:
        return int(self._o.inner.session.joystick_word)


class ThreadedUcpClient:
    """nebi's `UcpClient` living on `core`'s motor loop (see the module docstring). Same constructor keywords as
    `UcpClient` plus the owning MotionCore."""

    def __init__(
        self,
        core: Any,
        host: str,
        port: int = 9007,
        *,
        on_video_frame: Callable[..., Any] | None = None,
        on_audio_frame: Callable[..., Any] | None = None,
        on_zenoh_frame: Callable[..., Any] | None = None,
        bind_interface: str | None = None,
        local_ip: str | None = None,
        heartbeat_timeout: float = 3.5,
        degraded_silence_sec: float = 1.2,
        on_link_lost: Callable[[str], Any] | None = None,
        on_degraded_change: Callable[[bool], Any] | None = None,
    ) -> None:
        self.core = core
        self.host, self.port = host, port
        self._app_loop: asyncio.AbstractEventLoop | None = None
        self._app_tasks: set[asyncio.Task[Any]] = set()
        self._backlog_lock = threading.Lock()
        self._video_pending = 0
        self._audio_pending = 0
        self._video_dropping = False
        self.video_dropped = 0
        self.audio_dropped = 0
        self.foreign_sends = 0
        self.generation = 0  # bumped on the motor loop by every connect/close
        self._level_lock = threading.Lock()
        self._level_fifo: deque[int] = deque(maxlen=LEVEL_FIFO_MAX)
        self._last_posted: int | None = None
        self.level_word = 0  # nebi's level bits in force (never bit 59)
        self._level_age = 0
        self.wire_latch = 0  # bit 59 as last put on the wire by a delivered send (motor thread)
        self.wire_height: float | None = None  # body height of the last delivered send on this generation (None: none)
        self.latch_edge_ticks = 0  # frames left that keep bits 54-55 at HOLD after a latch edge
        self.last_sent_sn: int | None = None
        self.send_errors = 0  # socket errors while this endpoint sent (incl. datagrams dropped on EAGAIN)
        self.send_dropped = 0  # datagrams dropped on backpressure (EAGAIN): never queued, never sent later
        self.last_send_error = ""
        self._seed_pending = False  # the connect seed is persisted on the first DELIVERED send
        self._in_tick_send = False
        self._connecting = False  # inside `_connect_on_motor`'s nebi connect: MotionCore sends nothing (`wire_ready`)
        self._checked_tr: Any = None  # the transport `_never_queue` armed (sends on any other one are never confirmed)
        self.zenoh_lags = LagWindow()  # hop 1 (motor loop -> app loop) delay of every Zenoh tunnel frame
        self._user_link_lost = on_link_lost
        self.inner = UcpClient(
            host,
            port,
            on_video_frame=self._marshal_video(on_video_frame),
            on_audio_frame=self._marshal_audio(on_audio_frame),
            on_zenoh_frame=self._marshal(on_zenoh_frame, lags=self.zenoh_lags),
            bind_interface=bind_interface,
            local_ip=local_ip,
            heartbeat_timeout=heartbeat_timeout,
            degraded_silence_sec=degraded_silence_sec,
            on_link_lost=self._on_link_lost,
            on_degraded_change=self._marshal(on_degraded_change, data=False),
        )
        raw_send = self.inner._send_raw
        if self.inner.session._send_datagram != raw_send:
            raise RuntimeError("nebi seam changed: UcpEndpointSession no longer sends through UcpClient._send_raw")

        def _send_raw(data: bytes) -> None:
            # Every datagram of this client (SYNC/LEAV and everything the session sends, the handshake heartbeat
            # included) goes through here. A transport is armed (`_never_queue`) BEFORE its first datagram: asyncio's
            # own transport queues a datagram on EAGAIN and sends it later, so a handshake word could reach the robot
            # after newer words (e.g. under a plant lease, with other bits 54-57 and another height).
            tr = self.inner._transport
            if tr is not None and tr is not self._checked_tr and not tr.is_closing():
                self._arm(tr)
            raw_send(data)

        self.inner._send_raw = _send_raw  # type: ignore[method-assign]

        def _guarded(data: bytes) -> None:
            if threading.get_ident() != getattr(self.core, "motor_ident", None):
                self.foreign_sends += 1
                logger.error("UCP datagram from a non-motor thread dropped (%d so far)", self.foreign_sends)
                return
            _send_raw(data)

        self.inner.session._send_datagram = _guarded
        sess = self.inner.session
        raw_probe = sess.send_heartbeat_probe

        def _probe(liveview_enabled: bool | None = None) -> None:
            # Every channel-0 word nebi emits (heartbeat, ACK after a reliable segment, explicit send) goes through
            # here. An echo that is not the tick's own send first lets MotionCore check for a motor stall, so after a
            # stall the echo carries the neutral the stall guard just sent, never the last moving word.
            if self._in_tick_send:
                raw_probe(liveview_enabled)
                return
            before = getattr(self.core, "before_echo", None)
            if callable(before):
                before(self)
            # An echo (heartbeat, ACK, nebi's handshake heartbeat on reconnect) never changes the stand/fold
            # latch or the body height: it carries the latch last CONFIRMED on the wire to this robot and the
            # height last DELIVERED on this endpoint generation (DEFAULT_BODY_HEIGHT when none).
            sess.joystick_word = ((sess.joystick_word & ~(FOLD_LATCH | HEIGHT_BITS)) | (FOLD_LATCH if self.wire_latch else 0)
                                  | height_bits(self.wire_height))
            snap = self._send_snapshot()
            raw_probe(liveview_enabled)
            if self._delivered_since(snap):
                # A delivered echo put its height on the robot as surely as a tick: it establishes `wire_height`
                # (DEFAULT_BODY_HEIGHT when nothing was delivered on this generation yet), so the depth camera and
                # tilted frames use what the robot actually got. That includes nebi's handshake heartbeat (its
                # transport is armed before it goes out). It confirms nothing else: no latch, no neutral, and it
                # never feeds MotionCore's stall clock (only `note_send` after a tick's own send does).
                self.wire_height = word_height(sess.joystick_word)

        sess.send_heartbeat_probe = _probe
        self.session = SessionFacade(self)
        register = getattr(core, "register_endpoint", None)
        if callable(register):
            register(self)

    # ---- app-loop side ----------------------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return bool(self.inner._connected)

    @property
    def degraded(self) -> bool:
        return bool(self.inner.degraded)

    @property
    def rx_silence_ms(self) -> int:
        return int(self.inner.rx_silence_ms)

    def _motor(self) -> asyncio.AbstractEventLoop:
        loop = self.core.motor_loop()
        if loop is None:
            raise RuntimeError("MotionCore motor loop is not running")
        return loop

    async def connect(self, timeout: float = 2.0, retries: int = 3, *, reset_first: bool = False) -> None:
        self._app_loop = asyncio.get_running_loop()
        fut = asyncio.run_coroutine_threadsafe(self._connect_on_motor(timeout, retries, reset_first), self._motor())
        await asyncio.wrap_future(fut)

    async def close(self) -> None:
        loop = self.core.motor_loop()
        if loop is None:  # the motor loop is gone: its transport went with it
            return
        fut = asyncio.run_coroutine_threadsafe(self._close_on_motor(), loop)
        with contextlib.suppress(Exception):
            await asyncio.wrap_future(fut)

    def post_level_word(self, word: int) -> None:
        """nebi's MotionController wrote a joystick word: keep only its level bits (thread-safe, no wire; never 59)."""
        lvl = strip_to_level(word)
        with self._level_lock:
            if lvl != self._last_posted:
                self._last_posted = lvl
                self._level_fifo.append(lvl)

    def discard_levels(self) -> None:
        """STOP / revocation: drop every queued nebi level word not yet sent."""
        with self._level_lock:
            self._level_fifo.clear()
            self._last_posted = None
            self._level_age = 0

    def ingress_lag_s(self, window_s: float = INGRESS_LAG_WINDOW_S) -> float:
        """Largest app-loop delivery lag of a Zenoh tunnel frame delivered in the last `window_s` (diagnostics)."""
        return self.zenoh_lags.max_since(time.monotonic() - window_s) or 0.0

    def robot_key(self) -> tuple[str, int]:
        return (str(self.host), int(self.port))

    def call_on_motor(self, fn: Callable[[Any], None]) -> None:
        """Run `fn(real_session)` on the motor loop, dropped if this endpoint reconnected/closed meanwhile."""
        gen = self.generation
        loop = self.core.motor_loop()
        if loop is None:
            return

        def _run() -> None:
            if self.generation != gen or not self.inner._connected:
                return
            try:
                fn(self.inner.session)
            except Exception:
                logger.exception("marshalled UCP send failed")

        loop.call_soon_threadsafe(_run)

    # ---- motor-loop side ---------------------------------------------------------------------------------

    async def _connect_on_motor(self, timeout: float, retries: int, reset_first: bool) -> None:
        self.generation += 1
        # The stand/fold latch this robot last RECEIVED: what MotionCore confirmed this process, else the persisted
        # store (written only on confirmed sends). Every echo, including the handshake heartbeat, carries it.
        known = self.core.confirmed_latch(self) if callable(getattr(self.core, "confirmed_latch", None)) else None
        if known is None:
            from nebi.latch import load_latch

            known = 1 if load_latch(self.inner.session.latch_key) else 0
        self.wire_latch = int(known)
        self.wire_height = None  # nothing delivered on the new generation: its echoes carry DEFAULT_BODY_HEIGHT
        sess = self.inner.session
        sess.joystick_word = (sess.joystick_word & ~FOLD_LATCH) | (FOLD_LATCH if known else 0)
        self._connecting = True  # no MotionCore word until `connect` returns (`wire_ready`)
        try:
            await self.inner.connect(timeout=timeout, retries=retries, reset_first=reset_first)
        finally:
            self._connecting = False
            self.generation += 1
            with self._level_lock:
                self._level_fifo.clear()
                self._last_posted = None
                self.level_word = strip_to_level(self.inner.session.joystick_word)  # hold word, never bit 59
                self._level_age = 0
        self._seed_pending = True  # recorded/persisted with the first delivered send, even if unchanged
        tr = self.inner._transport
        if tr is not None and tr is not self._checked_tr:  # armed by its first datagram; a connect sends SYNC first
            self._arm(tr)
        hook = getattr(self.core, "endpoint_connected", None)
        if callable(hook):
            hook(self)

    def _arm(self, tr: Any) -> None:
        """Arm a new transport before its first datagram: count asyncio-reported send errors and `_never_queue`.
        Fails closed if anything is already buffered (it could reach the robot late)."""
        if tr.get_write_buffer_size() != 0:
            raise RuntimeError("motor endpoint: transport has queued datagrams before it was armed; refusing to send")
        proto = tr.get_protocol()
        if proto is not None:
            raw_err = proto.error_received

            def _err(exc: Exception) -> None:
                self.send_errors += 1  # asyncio reports a failed UDP send here and keeps its buffer empty
                self.last_send_error = repr(exc)[:120]
                raw_err(exc)

            proto.error_received = _err  # type: ignore[method-assign]
        self._never_queue(tr)

    def _never_queue(self, tr: Any) -> None:
        if getattr(tr, "_sock", None) is None or not hasattr(tr, "_address"):
            # Fail closed: without asyncio's socket internals we cannot guarantee "send now or drop" (no late fold words).
            raise RuntimeError("motor endpoint: asyncio datagram transport lacks _sock/_address; refusing to connect")
        """asyncio's datagram transport QUEUES a datagram the socket refuses with EAGAIN and sends it later, so a word
        reported "not delivered" could still reach the robot after newer ones (e.g. a fold latch after the sit was
        reported unconfirmed). On this endpoint every datagram is sent straight to the socket or dropped: EAGAIN and
        socket errors count as send errors, nothing is ever buffered (reliable segments are retransmitted by nebi's
        ARQ; joystick words are re-sent every tick)."""

        def _sendto(data: bytes, addr: Any = None) -> None:
            if tr.is_closing():
                return
            try:
                if tr.get_extra_info("peername"):
                    tr._sock.send(data)
                else:
                    tr._sock.sendto(data, addr if addr is not None else tr._address)
            except (BlockingIOError, InterruptedError) as exc:
                self.send_dropped += 1
                self.send_errors += 1
                self.last_send_error = repr(exc)[:120]
            except OSError as exc:
                self.send_errors += 1
                self.last_send_error = repr(exc)[:120]

        tr.sendto = _sendto
        self._checked_tr = tr  # from now on a send on `tr` is either delivered (checked) or dropped

    async def _close_on_motor(self) -> None:
        hook = getattr(self.core, "endpoint_closing", None)
        if callable(hook):
            hook(self)  # every lease bound to this endpoint is revoked; a neutral word goes out before the LEAV
        self.generation += 1
        await self.inner.close()
        self.generation += 1

    def take_level(self) -> int:
        """Motor tick: nebi's level bits for this frame (FIFO, one entry per LEVEL_MIN_TICKS ticks)."""
        with self._level_lock:
            self._level_age += 1
            if self._level_fifo and self._level_age >= LEVEL_MIN_TICKS:
                self.level_word = self._level_fifo.popleft()
                self._level_age = 0
            return self.level_word

    def wire_ready(self) -> bool:
        """A live connection whose transport `_never_queue` has armed (send now or drop, errors counted), outside
        `connect`. The transport is armed before its first datagram; between the handshake ACK and the end of
        `connect` MotionCore still sends nothing (the connection starts, with its stall clock and neutral latch, only
        when `connect` returns: `MotionCore.endpoint_connected`)."""
        tr = self.inner._transport
        return bool(self.inner._connected and not self._connecting and tr is not None and tr is self._checked_tr
                    and not tr.is_closing())

    def _send_snapshot(self) -> tuple[Any, int, int, int]:
        return self.inner._transport, self.foreign_sends, self.send_errors, self.generation

    def _delivered_since(self, snap: tuple[Any, int, int, int]) -> bool:
        """The datagram(s) sent since `snap` left on the same armed, live transport and endpoint generation, raised no
        socket error (asyncio swallows ENOBUFS & co into error_received and keeps its buffer empty) and nothing was
        buffered or dropped as foreign."""
        tr0, foreign, errors, gen = snap
        tr = self.inner._transport
        return bool(tr is not None and tr is tr0 and tr is self._checked_tr and not tr.is_closing()
                    and tr.get_write_buffer_size() == 0 and self.foreign_sends == foreign and self.send_errors == errors
                    and self.generation == gen and self.inner._connected)

    def send_word(self, word: int) -> bool:
        """Motor thread only: put `word` on the wire now. True only if the datagram left with an empty write buffer
        on a live connection."""
        if threading.get_ident() != getattr(self.core, "motor_ident", None):
            return False
        if not self.wire_ready():
            return False
        snap = self._send_snapshot()
        self._in_tick_send = True
        try:
            self.inner.session.send_joystick_word(int(word))
        finally:
            self._in_tick_send = False
        ok = self._delivered_since(snap)
        if ok:
            self.last_sent_sn = (int(self.inner.session.unrel_sn) - 1) & 0xFFFF  # channel-0 sn this word went out with
            self.wire_height = word_height(word)
            latch = 1 if int(word) & FOLD_LATCH else 0
            if latch != self.wire_latch or self._seed_pending:
                self.wire_latch = latch
                self._seed_pending = False
                note = getattr(self.core, "note_confirmed_latch", None)
                if callable(note):
                    note(self, latch)
        return ok

    def status(self) -> dict[str, Any]:
        return {"connected": self.connected, "generation": self.generation, "foreign_sends": self.foreign_sends,
                "send_errors": self.send_errors, "send_dropped": self.send_dropped, "last_send_error": self.last_send_error, "level_fifo": len(self._level_fifo),
                "wire_latch": self.wire_latch, "wire_height": self.wire_height, "ingress_lag_ms": round(self.ingress_lag_s() * 1000.0, 1),
                "video_dropped": self.video_dropped, "audio_dropped": self.audio_dropped}

    # ---- callback marshalling (motor thread -> app loop) ---------------------------------------------------

    def _post(self, cb: Callable[..., Any], args: tuple[Any, ...], done: Callable[[], None] | None = None, *, data: bool = True,
              lags: LagWindow | None = None) -> bool:
        loop = self._app_loop
        if loop is None or loop.is_closed():
            return False
        ingress, gen = time.monotonic(), self.generation  # stamped on the motor loop, when the datagram arrived

        def _run() -> None:
            try:
                if lags is not None:
                    now = time.monotonic()
                    lags.add(now, max(0.0, now - ingress))
                if data and self.generation != gen:
                    return  # data from a session that has since closed or reconnected
                run_callback(cb, args, self._app_tasks)
            finally:
                if done is not None:
                    done()

        try:
            loop.call_soon_threadsafe(_run)
        except RuntimeError:
            return False
        return True

    def _marshal(self, cb: Callable[..., Any] | None, *, data: bool = True, lags: LagWindow | None = None) -> Callable[..., None] | None:
        if cb is None:
            return None

        def _f(*args: Any) -> None:
            self._post(cb, args, data=data, lags=lags)

        return _f

    def _marshal_video(self, cb: Callable[..., Any] | None) -> Callable[..., None] | None:
        if cb is None:
            return None

        def _done() -> None:
            with self._backlog_lock:
                self._video_pending -= 1

        def _f(au: bytes, is_keyframe: bool, ts_us: int) -> None:
            with self._backlog_lock:
                if self._video_dropping and is_keyframe and self._video_pending < VIDEO_BACKLOG_MAX:
                    self._video_dropping = False
                if not self._video_dropping and self._video_pending >= VIDEO_BACKLOG_MAX:
                    self._video_dropping = True
                if self._video_dropping:
                    self.video_dropped += 1
                    return
                self._video_pending += 1
            if not self._post(cb, (au, is_keyframe, ts_us), _done):
                _done()

        return _f

    def _marshal_audio(self, cb: Callable[..., Any] | None) -> Callable[..., None] | None:
        if cb is None:
            return None

        def _done() -> None:
            with self._backlog_lock:
                self._audio_pending -= 1

        def _f(frame: bytes) -> None:
            with self._backlog_lock:
                if self._audio_pending >= AUDIO_BACKLOG_MAX:
                    self.audio_dropped += 1
                    return
                self._audio_pending += 1
            if not self._post(cb, (frame,), _done):
                _done()

        return _f

    def _on_link_lost(self, reason: str) -> None:
        hook = getattr(self.core, "endpoint_lost", None)
        if callable(hook):
            hook(self, reason)  # motor thread: revoke every lease now, not when the app loop gets to it
        if self._user_link_lost is not None:
            self._post(self._user_link_lost, (reason,), data=False)


def disable_nebi_latch_saves() -> None:
    """nebi persists the stand/fold latch it REQUESTS (`MotionController._set_stand_fold_bit`/`_reconcile_latch` call
    `nebi.domains.motion.save_latch`). MotionCore owns bit 59 and the store must hold only values CONFIRMED on the
    wire (`MotionCore.note_confirmed_latch`, via `nebi.latch.save_latch`), so nebi's own saves are no-ops in this
    process. Every client beni-droid builds is motor-owned (`DroidRobotLink.client_class`)."""
    import nebi.domains.motion as nebi_motion

    if getattr(nebi_motion.save_latch, "beni_disabled", False):
        return

    def _not_persisted(key: str | None, value: bool) -> None:
        del key, value

    _not_persisted.beni_disabled = True  # type: ignore[attr-defined]
    nebi_motion.save_latch = _not_persisted  # type: ignore[assignment]


def motor_client_class(core: Any) -> type:
    """An `AsyncNebiClient` subclass whose UCP endpoint lives on `core`'s motor loop (pass it to `connect_flow`)."""
    from nebi.client import AsyncNebiClient

    disable_nebi_latch_saves()

    class MotorNebiClient(AsyncNebiClient):
        motion_core = core

        def _build_transports(self) -> None:
            super()._build_transports()
            plain = self.ucp
            if not isinstance(plain, UcpClient):
                raise RuntimeError("nebi seam changed: _build_transports no longer builds a UcpClient")
            self.ucp = ThreadedUcpClient(  # type: ignore[assignment]
                core,
                self.host,
                self.ucp_port,
                on_video_frame=self._handle_video_frame,
                on_audio_frame=self._handle_audio_frame,
                on_zenoh_frame=self._handle_zenoh_ucp_frame,
                bind_interface=self.bind_interface or None,
                local_ip=self.local_ip or None,
                heartbeat_timeout=self.heartbeat_timeout,
                degraded_silence_sec=self.degraded_silence_sec,
                on_link_lost=self._on_ucp_link_lost,
                on_degraded_change=self._on_ucp_degraded_change,
            )
            self._trace_observations()

        # ---- observation ages traced through nebi's Zenoh decode ----------------------------------------------

        def _trace_observations(self) -> None:
            """nebi stamps telemetry (`topic_ts`, `robot_state_ts`) when the APP loop decodes a sample, after two
            app-loop handoffs (UCP frame -> tunnel, Zenoh subscriber thread -> dispatch). Stamp each sample when the
            Zenoh thread receives it and subtract the worst hop-1 delay of any tunnel frame delivered since shortly
            before then: a conservative ingress time per topic, kept in `observation_ingress` and published only when
            nebi actually applied the sample (its `telemetry.topic_ts[topic]` changed); a rejected or undecodable
            sample leaves both unchanged."""
            if not hasattr(self, "observation_ingress"):
                self.observation_ingress: dict[str, float] = {}
            bus = self.bus
            dispatch = bus._dispatch_decoded

            def _on_sample(sample: Any) -> None:  # Zenoh subscriber thread (mirrors nebi 0.2.0 `_on_zenoh_sample`)
                z = time.monotonic()
                key_str = str(sample.key_expr).lstrip("/")
                topic = "/" + (key_str[len(bus._sub_strip):] if key_str.startswith(bus._sub_strip) else key_str)
                raw_bytes = sample.payload.to_bytes()
                loop = bus._loop
                if loop is not None and not loop.is_closed():
                    loop.call_soon_threadsafe(_dispatch, z, key_str, topic, raw_bytes)

            def _dispatch(z: float, key_str: str, topic: str, raw_bytes: bytes) -> None:
                bound = self._ingress_bound(z)
                stamps = getattr(getattr(self, "telemetry", None), "topic_ts", None)
                before = stamps.get(topic) if isinstance(stamps, dict) else None
                dispatch(key_str, topic, raw_bytes)
                after = stamps.get(topic) if isinstance(stamps, dict) else None
                if after is not None and after is not before:  # nebi applied this sample: publish its ingress with it
                    self.observation_ingress[topic] = bound

            bus._on_zenoh_sample = _on_sample  # type: ignore[method-assign]

        def _ingress_bound(self, z: float) -> float:
            """Earliest time the data in a Zenoh sample received at `z` can have arrived on the motor loop. With the
            Zenoh session tunnelled over UCP, its bytes came in a tunnel frame delivered to the app loop within
            OBSERVATION_TRACE_S before `z`; if none was, the age cannot be bounded (-inf)."""
            if getattr(self, "direct_zenoh_endpoint", None):
                return z  # not tunnelled: the Zenoh thread received it straight from the network
            ep = self.ucp
            lag = ep.zenoh_lags.max_since(z - OBSERVATION_TRACE_S) if isinstance(ep, ThreadedUcpClient) else None
            return -math.inf if lag is None else z - lag

        def observation_age(self, topic: str) -> float:
            """Conservative age (s) of the newest decoded `topic` sample; inf when it cannot be bounded."""
            ing = getattr(self, "observation_ingress", {}).get(topic)
            return math.inf if ing is None or not math.isfinite(ing) else max(0.0, time.monotonic() - ing)

    return MotorNebiClient
