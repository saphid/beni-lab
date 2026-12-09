"""`MotionCore.stance_heights()` "delivered" is the height decoded from the last word delivered on the CURRENT client
and endpoint generation (review finding R4). It used to come from `NebiSink.last_height`: the requested float (not the
5-bit wire value), reset on a client replacement but not when the same client's endpoint reconnected, and read
outside the core lock. Runs on the loopback rig: nebi's real `UcpClient` on MotionCore's motor loop against nebi's
real `UcpServer` (tests/ucp_rig.py, fake_ucp.attach).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from fake_ucp import attach
from ucp_rig import Link

from beni_droid.motion_core import DEFAULT_BODY_HEIGHT, MotionCore

REQUESTED = 0.5  # 15.5/31: never a 5-bit wire value
TALL = 0.9  # ~28/31: far from the default 16/31


def _on_motor(core: MotionCore, fn: Any) -> Any:
    async def _run() -> Any:
        r = fn()
        return await r if asyncio.iscoroutine(r) else r

    return asyncio.run_coroutine_threadsafe(_run(), core.motor_loop()).result(5)


async def _wait(pred: Any, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        await asyncio.sleep(0.003)
    return bool(pred())


def _owner() -> tuple[MotionCore, Any, Any]:
    link = Link(physical=True)
    core = MotionCore(link, stop_gen=lambda: 0)
    core.start()
    link.client, sess = attach(core)
    return core, link, sess


@pytest.mark.asyncio
async def test_delivered_height_is_the_decoded_wire_height() -> None:
    core, link, sess = _owner()
    try:
        lease = core.acquire("nav", bind_task=False)
        assert core.set_height(REQUESTED, lease=lease)
        assert await _wait(lambda: sess.words and abs(sess.last().height - REQUESTED) < 0.04)
        await asyncio.sleep(0.05)
        commanded, delivered = core.stance_heights()
        assert commanded == REQUESTED
        assert delivered is not None
        assert delivered == pytest.approx(sess.last().height, abs=1e-9)  # what the wire carried ...
        assert abs(delivered - REQUESTED) > 1e-3  # ... not the requested float
    finally:
        core.close()


@pytest.mark.asyncio
async def test_same_client_reconnect_delivers_only_the_default_until_its_first_delivered_send() -> None:
    # The stance rules end a temporary height with its lease and start every endpoint generation at
    # DEFAULT_BODY_HEIGHT, so the raise before the reconnect is TALL (far from 16/31): a stale delivered value from
    # the old generation would be visible. With every tick failing on the new generation, the only words delivered
    # there are nebi's echoes (the handshake heartbeat first), which carry the default: that is what was delivered.
    core, link, sess = _owner()
    try:
        ep = link.client.ucp
        client = link.client
        lease = core.acquire("nav", bind_task=False)
        assert core.set_height(TALL, lease=lease)
        assert await _wait(lambda: (core.stance_heights()[1] or 0.0) > TALL - 0.04)
        gen0 = ep.generation
        sess.down = True  # every tick send fails from here on: no tick is delivered on the new generation
        _on_motor(core, ep._close_on_motor)
        _on_motor(core, lambda: ep._connect_on_motor(2.0, 3, False))  # same client and facade, new generation
        assert link.client is client and ep.generation > gen0
        await asyncio.sleep(0.1)
        commanded, delivered = core.stance_heights()
        assert commanded == DEFAULT_BODY_HEIGHT
        assert delivered == pytest.approx(DEFAULT_BODY_HEIGHT, abs=1e-9)  # the handshake echo's height, not TALL
        n = len(sess.words)
        sess.down = False
        assert await _wait(lambda: len(sess.words) > n)  # a tick delivered on the new generation
        assert core.stance_heights()[1] == pytest.approx(sess.last().height, abs=1e-9)
        assert core.stance_heights()[1] == pytest.approx(DEFAULT_BODY_HEIGHT, abs=1e-9)  # not the old generation's TALL
    finally:
        core.close()
