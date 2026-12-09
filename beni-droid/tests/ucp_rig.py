"""Loopback UCP rig: nebi's real `UcpServer` (the 'robot') on its own thread and event loop, recording every
channel-0 joystick word in ARRIVAL order, and a builder for a real nebi client stack whose UCP endpoint lives on
MotionCore's motor loop. No mocks on the wire: the client is nebi's `UcpClient` + `UcpEndpointSession`, the server is
nebi's `UcpServer`, the datagrams go through the OS loopback.
"""

from __future__ import annotations

import asyncio
import contextlib
import struct
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from nebi.transport.ucp_codec import UCP_CH_CONTROL, UCP_CH_VIDEO, UCP_JOYSTICK_PAYLOAD_LEN, Z_UCP_FRAME_TYPES, decode_ucp_datagram
from nebi.types import JOYSTICK_STICKS_MASK, JOYSTICK_STICKS_NEUTRAL, JOYSTICK_WIRE_MASK, JoystickState

ROLL_MASK = 0x3F << 39
ROLL_NEUTRAL = (JoystickState().pack_wire()) & ROLL_MASK
TRIGGER_BITS = (1 << 50) | (0x7 << 51) | (1 << 62)


def is_neutral_word(word: int) -> bool:
    """Sticks centred, roll centred, no one-shot trigger (jump / stunt / bit 62)."""
    w = int(word) & JOYSTICK_WIRE_MASK
    return (w & JOYSTICK_STICKS_MASK) == JOYSTICK_STICKS_NEUTRAL and (w & ROLL_MASK) == ROLL_NEUTRAL and not (w & TRIGGER_BITS)


@dataclass(frozen=True)
class Arrival:
    t: float  # monotonic time the robot's loop received it
    sn: int  # channel-0 unreliable sequence number
    word: int

    @property
    def state(self) -> JoystickState:
        return JoystickState.unpack_wire(self.word)


class Robot:
    """nebi `UcpServer` on a dedicated thread + loop. `flood_hz` > 0 sends reliable video segments to the client
    (the real robot sends video reliably), which makes the client emit an ACK datagram for every one of them."""

    def __init__(self) -> None:
        from nebi.sim.ucp import UcpServer

        self.loop = asyncio.new_event_loop()
        self.arrivals: list[Arrival] = []
        self.lock = threading.Lock()
        self.server = UcpServer(host="127.0.0.1", port=0, on_joystick_frame=lambda _w: None)
        orig = self.server.handle_udp_datagram

        def _recording(data: bytes, addr: tuple[str, int]) -> None:
            now = time.monotonic()
            if len(data) >= 12 and not data.startswith(b"ucp:"):
                try:
                    segs = decode_ucp_datagram(data)
                except Exception:
                    segs = []
                for s in segs:
                    if (s.channel == UCP_CH_CONTROL and not s.reliable and len(s.payload) == UCP_JOYSTICK_PAYLOAD_LEN
                            and s.payload[0] not in Z_UCP_FRAME_TYPES):
                        (w,) = struct.unpack("<Q", s.payload)
                        with self.lock:
                            self.arrivals.append(Arrival(now, s.sn, w & JOYSTICK_WIRE_MASK))
            orig(data, addr)

        self.server.handle_udp_datagram = _recording  # type: ignore[method-assign]
        self._flood_task: Any = None
        self.flood_sent = 0
        self.thread = threading.Thread(target=self.loop.run_forever, name="rig-robot", daemon=True)
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self.server.start(), self.loop).result(5)
        self.port = self.server.bound_port

    def flood(self, hz: float = 1000.0) -> None:
        async def _run() -> None:
            period = 1.0 / hz
            while True:
                sess = self.server.session
                if sess is not None and len(sess._tx_window) < 200:
                    sess.send_reliable(UCP_CH_VIDEO, b"\x00\x00\x01\x26" + b"v" * 200)
                    self.flood_sent += 1
                await asyncio.sleep(period)

        def _start() -> None:
            self._flood_task = self.loop.create_task(_run())

        self.loop.call_soon_threadsafe(_start)

    def stop_flood(self) -> None:
        t = self._flood_task
        if t is not None:
            self.loop.call_soon_threadsafe(t.cancel)

    def snapshot(self, since: float = 0.0) -> list[Arrival]:
        with self.lock:
            return [a for a in self.arrivals if a.t >= since]

    # FakeUcpSession-compatible helpers for the older transport tests
    def frames(self, since: float = 0.0) -> list[tuple[float, JoystickState, int]]:
        return [(a.t, a.state, 0) for a in self.snapshot(since)]

    def last(self) -> JoystickState:
        with self.lock:
            return self.arrivals[-1].state

    @property
    def words(self) -> list[Arrival]:
        return self.snapshot()

    def wait_for(self, pred: Any, timeout: float = 1.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            time.sleep(0.002)
        return pred()

    def close(self) -> None:
        self.stop_flood()
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(self.server.stop(), self.loop).result(2)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(2)


class _Bus:
    is_open = False

    def publish(self, *_a: Any, **_k: Any) -> int:
        return 0


class Link:
    def __init__(self, client: Any = None, *, physical: bool = True) -> None:
        self.client = client
        self.connected = True
        self.is_physical = physical
        self.connection_gen = 1


def sends_by_thread(client_ucp: Any) -> dict[int, int]:
    """Install a recorder on the client's raw datagram path: {thread ident: datagrams sent}."""
    counts: dict[int, int] = {}
    sess = client_ucp.inner.session if hasattr(client_ucp, "inner") else client_ucp.session
    orig = sess._send_datagram

    def _rec(data: bytes) -> None:
        ident = threading.get_ident()
        counts[ident] = counts.get(ident, 0) + 1
        orig(data)

    sess._send_datagram = _rec
    return counts


async def connect_client(core: Any, port: int, *, telemetry: Any = None) -> Any:
    """A nebi client stack bound to `core`: the UCP endpoint on the motor loop, nebi's MotionController on the app loop."""
    from nebi.domains.motion import MotionController

    from beni_droid import motor_link
    from beni_droid.motor_link import ThreadedUcpClient

    disable = getattr(motor_link, "disable_nebi_latch_saves", None)
    if callable(disable):  # as motor_client_class does in production: only MotionCore persists the latch
        disable()
    ucp = ThreadedUcpClient(core, host="127.0.0.1", port=port)
    await ucp.connect(timeout=2.0)
    motion = MotionController(_Bus(), get_ucp_session=lambda: ucp.session if ucp.connected else None)  # type: ignore[arg-type]
    motion._latch_reconciled = True
    return SimpleNamespace(motion=motion, ucp=ucp, telemetry=telemetry or SimpleNamespace(targets=[]))
