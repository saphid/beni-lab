"""A real nebi client stack for MotionCore tests: nebi's `MotionController` on the test's loop and nebi's real
`UcpClient` on MotionCore's motor loop (`motor_link.ThreadedUcpClient`), connected over loopback to nebi's real
`UcpServer` on its own thread (tests/ucp_rig.py). `WireRecorder` records every word MotionCore's tick put on the wire
(sender side, with the sending thread); `rig.robot` has the receiver-side arrivals."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

from nebi.domains.motion import MotionController
from nebi.types import JoystickState
from ucp_rig import Robot, _Bus

_ROBOTS: list[Robot] = []


class WireRecorder:
    """FakeUcpSession-compatible view of one motor-owned endpoint: `words` = (monotonic, word, thread ident) for every
    word the tick sent successfully; `down = True` makes the endpoint refuse to send (link down)."""

    def __init__(self, ep: Any, robot: Robot) -> None:
        self.ep = ep
        self.robot = robot
        self.words: list[tuple[float, int, int]] = []
        self.lock = threading.Lock()
        self.down = False
        orig = ep.send_word

        def _send(word: int) -> bool:
            if self.down:
                return False
            ok = orig(word)
            if ok:
                with self.lock:
                    self.words.append((time.monotonic(), int(word), threading.get_ident()))
            return ok

        ep.send_word = _send

    def frames(self, since: float = 0.0) -> list[tuple[float, JoystickState, int]]:
        with self.lock:
            return [(t, JoystickState.unpack_wire(w), th) for t, w, th in self.words if t >= since]

    def last(self) -> JoystickState:
        with self.lock:
            return JoystickState.unpack_wire(self.words[-1][1])


def attach(core: Any, *, telemetry: Any = None) -> tuple[Any, WireRecorder]:
    """A connected nebi client stack whose UCP endpoint lives on `core`'s motor loop."""
    from beni_droid import motor_link
    from beni_droid.motor_link import ThreadedUcpClient

    disable = getattr(motor_link, "disable_nebi_latch_saves", None)
    if callable(disable):  # as motor_client_class does in production: only MotionCore persists the latch
        disable()
    robot = Robot()
    _ROBOTS.append(robot)
    ucp = ThreadedUcpClient(core, "127.0.0.1", robot.port)
    loop = core.motor_loop()
    assert loop is not None, "MotionCore motor loop not running"
    asyncio.run_coroutine_threadsafe(ucp._connect_on_motor(2.0, 3, False), loop).result(5)
    motion = MotionController(_Bus(), get_ucp_session=lambda: ucp.session if ucp.connected else None)  # type: ignore[arg-type]
    motion._latch_reconciled = True
    client = SimpleNamespace(motion=motion, ucp=ucp, telemetry=telemetry or SimpleNamespace(targets=[]))
    return client, WireRecorder(ucp, robot)


def close_robots() -> None:
    while _ROBOTS:
        _ROBOTS.pop().close()
