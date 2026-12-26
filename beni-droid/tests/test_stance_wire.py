"""Body height on the wire: raw height bits of every channel-0 word, ticks AND nebi's echoes (heartbeat, ACK,
handshake) and the closing neutral. Real nebi `UcpClient` on MotionCore's motor loop against nebi's real `UcpServer`
(tests/ucp_rig.py); assertions are on the raw 5-bit height the robot received, located by sn.

The rule under test (`MotionCore._stance`): tilted -> the height last delivered on this endpoint generation (16/31
when none); else a TEMPORARY height while its lease validly holds (max(h, base) for a floor height); else the
OPERATOR height while its connection is current; else 16/31. nebi contributes no height.
"""

from __future__ import annotations

import asyncio
import errno
import random
import re
import struct
import time
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import _ROBOTS
from nebi.domains.motion import MotionController
from nebi.transport.ucp_codec import UCP_CH_CONTROL, decode_ucp_datagram
from nebi.types import JoystickState
from ucp_rig import Link, Robot, _Bus, is_neutral_word

from beni_droid.motion_core import PLANT, PLANT_ECHO_PENDING, MotionCore
from beni_droid.motor_link import HEIGHT_BITS, ThreadedUcpClient, disable_nebi_latch_saves

D = 16  # DEFAULT_BODY_HEIGHT on the wire


def raw(word: int) -> int:
    return (int(word) >> 45) & 0x1F


def h(r: int) -> float:
    return r / 31.0


class _FailingSock:
    """The endpoint's real UDP socket, except every send fails with ENOBUFS (never delivered)."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def send(self, *_a: Any) -> int:
        raise OSError(errno.ENOBUFS, "No buffer space available")

    sendto = send

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class _TickFailingSock(_FailingSock):
    """MotionCore's sends (ticks, stall/closing neutrals: `send_word`) fail with ENOBUFS; nebi's echoes go out."""

    def __init__(self, real: Any, ep: ThreadedUcpClient) -> None:
        super().__init__(real)
        self._ep = ep

    def send(self, *a: Any) -> int:
        if self._ep._in_tick_send:
            raise OSError(errno.ENOBUFS, "No buffer space available")
        return int(self._real.send(*a))

    def sendto(self, *a: Any) -> int:
        if self._ep._in_tick_send:
            raise OSError(errno.ENOBUFS, "No buffer space available")
        return int(self._real.sendto(*a))


class Rig:
    """MotionCore + a motor-owned nebi endpoint + the 'robot'. `sent` = (sn, word, via_send_word) of every channel-0
    word the endpoint put on its socket, in order (sender side, recorded on the motor thread). `via_send_word` is False
    for nebi's own echoes (handshake, heartbeat, ACK); True for MotionCore's ticks and the closing neutral."""

    def __init__(self, *, tilt: bool = False, pre_connect: Any = None) -> None:
        disable_nebi_latch_saves()
        self.st: dict[str, Any] = {"tilt": tilt, "stop": 0}
        self.link = Link(physical=True)
        self.core = MotionCore(self.link, stop_gen=lambda: self.st["stop"], tilt_locked=lambda: self.st["tilt"])
        self.core.start()
        self.robot = Robot()
        _ROBOTS.append(self.robot)
        self.ep = ThreadedUcpClient(self.core, "127.0.0.1", self.robot.port)
        self.sess = self.ep.inner.session
        self.sent: list[tuple[int, int, bool]] = []
        orig = self.sess._send_datagram

        def _rec(data: bytes) -> None:
            if not data.startswith(b"ucp:"):
                for s in decode_ucp_datagram(data):
                    if s.channel == UCP_CH_CONTROL and not s.reliable and len(s.payload) == 8:
                        self.sent.append((s.sn, struct.unpack("<Q", s.payload)[0], self.ep._in_tick_send))
            orig(data)

        self.sess._send_datagram = _rec
        if pre_connect is not None:
            pre_connect(self)
        self.on_motor(lambda: self.ep._connect_on_motor(2.0, 3, False))
        motion = MotionController(_Bus(), get_ucp_session=lambda: self.ep.session if self.ep.connected else None)  # type: ignore[arg-type]
        motion._latch_reconciled = True
        self.link.client = SimpleNamespace(motion=motion, ucp=self.ep, telemetry=SimpleNamespace(targets=[]), close=self.ep.close)
        self.own_bits()

    def own_bits(self) -> None:
        """Like robot_link on a physical connect: MotionCore's own gear/nav bits (STANDARD on 54-55, nav flag 1 on
        56-57) for the current connection; a physical plant lease is refused without them."""
        gen = self.link.connection_gen
        assert self.core.set_gear("standard", conn_gen=gen) is not None and self.core.set_nav_flag(1, conn_gen=gen) is not None

    def on_motor(self, fn: Any) -> Any:
        async def _run() -> Any:
            r = fn()
            return await r if asyncio.iscoroutine(r) else r

        return asyncio.run_coroutine_threadsafe(_run(), self.core.motor_loop()).result(5)

    def step(self, fn: Any = None) -> int | None:
        """`fn()` and one tick, atomically on the motor loop (no tick or echo in between). The tick's wire sn."""

        def _go() -> int | None:
            if fn is not None:
                fn()
            self.core.step()
            return self.ep.last_sent_sn

        return self.on_motor(_go)

    def arrivals(self, since: float = 0.0) -> list[Any]:
        return self.robot.snapshot(since)

    async def wait_raw(self, r: int, since: float = 0.0, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any(raw(a.word) == r for a in self.arrivals(since)):
                return
            await asyncio.sleep(0.003)
        raise AssertionError(f"raw {r} never arrived: {[raw(a.word) for a in self.arrivals(since)]}")

    async def wait_sn(self, sn: int, since: float = 0.0, timeout: float = 1.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            hit = [a for a in self.arrivals(since) if a.sn == sn]
            if hit:
                return hit[0]
            await asyncio.sleep(0.003)
        raise AssertionError(f"sn {sn} never arrived")

    async def close_and_wait(self) -> None:
        """Receive the old connection's closing neutral before the next handshake reuses sequence numbers."""
        self.on_motor(self.ep._close_on_motor)
        sn, word, via = self.sent[-1]
        assert via and is_neutral_word(word)
        assert (await self.wait_sn(sn)).word == word

    def after(self, sn: int, since: float = 0.0) -> list[Any]:
        """Arrivals from the one with `sn` on (arrival order, this connection)."""
        arr = self.arrivals(since)
        i = next(k for k, a in enumerate(arr) if a.sn == sn)
        return arr[i:]

    async def raised(self, r: int = 29, owner: str = "drive") -> Any:
        lease = self.core.acquire(owner, bind_task=False, preempt=True)
        assert self.core.set_height(h(r), lease=lease)
        await self.wait_raw(r)
        return lease


async def _settle(s: float = 0.25) -> None:
    await asyncio.sleep(s)  # > one nebi heartbeat (200 ms): echoes are in the window


# ---------------------------------------------------------------------------
# 1. a fresh tilted connection with a queued nebi level of 30: every word is 16, echoes included
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_1_fresh_tilted_connection_ignores_nebi_height() -> None:
    def stale_session(rig: Rig) -> None:  # a session word left at raw 30 (e.g. from a previous process / session)
        rig.sess.joystick_word = (rig.sess.joystick_word & ~HEIGHT_BITS) | (30 << 45)

    rig = Rig(tilt=True, pre_connect=stale_session)
    try:
        rig.ep.session.send_joystick_word(JoystickState(height=h(30)).pack_wire())  # nebi writes height 30 (a level word)
        rig.on_motor(rig.sess.send_heartbeat_probe)  # an explicit echo too
        await _settle(0.4)
        arr = rig.arrivals()
        assert len(arr) >= 10
        assert [raw(a.word) for a in arr] == [D] * len(arr)
        echoes = [w for _sn, w, tick in rig.sent if not tick]
        assert len(echoes) >= 3 and all(raw(w) == D for w in echoes)  # handshake + heartbeats + the explicit one
        assert rig.ep.wire_height == pytest.approx(h(D))
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 2./3. a normal disconnect (DroidRobotLink._disconnect_client_locked: confirm_stop, gen bump, close)
# ---------------------------------------------------------------------------


async def _disconnect(rig: Rig) -> None:
    from beni_droid.robot_link import DroidRobotLink

    link = rig.link
    link.motion_core = rig.core
    link._robot_mic_listening = False
    link.direct_ucp_plaintext = False
    link._unsub_pcm = None
    link.video_hub = SimpleNamespace(reset_decoder=lambda: None)
    await DroidRobotLink._disconnect_client_locked(link)  # type: ignore[arg-type]
    assert link.client is None


@pytest.mark.asyncio
async def test_2_tilted_disconnect_keeps_the_delivered_height_to_the_last_word() -> None:
    rig = Rig()
    try:
        await rig.raised(29)
        t0 = time.monotonic()
        rig.st["tilt"] = True
        await _settle()
        await _disconnect(rig)
        assert rig.link.last_disconnect_neutral is True
        await _settle(0.1)
        arr = rig.arrivals(t0)
        assert len(arr) >= 5
        assert [raw(a.word) for a in arr] == [29] * len(arr), [raw(a.word) for a in arr]
        assert raw(rig.sent[-1][1]) == 29 and is_neutral_word(rig.sent[-1][1])  # the closing neutral
    finally:
        rig.core.close()


@pytest.mark.asyncio
async def test_3_disconnect_not_tilted_stop_confirm_at_base_and_closing_word_equal() -> None:
    rig = Rig()
    try:
        await rig.raised(29)  # TEMPORARY: ends with its lease (the disconnect's confirm_stop)
        t0 = time.monotonic()
        await _disconnect(rig)
        assert rig.link.last_disconnect_neutral is True
        confirm_sn = rig.core.neutral_confirm_sn
        await _settle(0.1)
        confirm = [a for a in rig.arrivals(t0) if a.sn == confirm_sn]
        assert confirm and raw(confirm[0].word) == D and is_neutral_word(confirm[0].word)
        assert all(raw(a.word) == D for a in rig.after(confirm_sn, t0))
        closing_sn, closing, _via = rig.sent[-1]
        assert is_neutral_word(closing) and raw(closing) == raw(confirm[0].word)
        assert rig.arrivals(t0)[-1].sn == closing_sn
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 4./5. a temporary height ends with its lease; a new owner's own height
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["release", "stop", "preempt", "stall", "conn_gen", "task_done"])
async def test_4_temporary_height_next_word_at_base_on_every_lease_end(end: str) -> None:
    rig = Rig()
    try:
        lease = await rig.raised(29)
        core = rig.core

        def _end() -> None:
            if end == "release":
                core.release(lease)
            elif end == "stop":
                rig.st["stop"] += 1
                core.revoke_all("STOP")
            elif end == "preempt":
                manual = core.acquire("manual", bind_task=False)
                assert core.set_sticks(lease=manual, ly=0.4)
            elif end == "stall":
                core._stall_revoke(0.2)
            elif end == "conn_gen":
                rig.link.connection_gen += 1
            elif end == "task_done":
                lease.task = SimpleNamespace(done=lambda: True)  # the owner task finished, nobody released

        sn = rig.step(_end)
        assert sn is not None
        first = await rig.wait_sn(sn)
        assert raw(first.word) == D, raw(first.word)
        if end == "preempt":  # no barrier: the new owner's first word may already translate
            assert not is_neutral_word(first.word)
        await _settle()
        assert all(raw(a.word) == D for a in rig.after(sn))
        assert not lease.valid
    finally:
        rig.core.close()


@pytest.mark.asyncio
async def test_4_reconnect_closing_word_keeps_the_delivered_height_then_everything_at_base() -> None:
    rig = Rig()
    try:
        lease = await rig.raised(29)
        await rig.close_and_wait()
        _sn, closing, _via = rig.sent[-1]
        assert is_neutral_word(closing) and raw(closing) == 29  # the closing neutral: the height delivered on that generation
        n, t_re = len(rig.sent), time.monotonic()
        rig.on_motor(lambda: rig.ep._connect_on_motor(2.0, 3, False))
        await _settle()
        assert not rig.sent[n][2] and raw(rig.sent[n][1]) == D  # nebi's handshake heartbeat
        arr = rig.arrivals(t_re)
        assert len(arr) >= 5 and [raw(a.word) for a in arr] == [D] * len(arr)
        assert not lease.valid
    finally:
        rig.core.close()


@pytest.mark.asyncio
async def test_5_new_owner_height_on_preemption_never_passes_through_default() -> None:
    rig = Rig()
    try:
        await rig.raised(29)
        t29 = next(a.t for a in rig.arrivals() if raw(a.word) == 29)

        def _preempt() -> None:
            manual = rig.core.acquire("manual", bind_task=False)
            assert rig.core.set_height(h(22), lease=manual)

        sn = rig.step(_preempt)
        assert raw((await rig.wait_sn(sn)).word) == 22
        await _settle()
        seq = [raw(a.word) for a in rig.arrivals(t29)]
        assert D not in seq, seq
        i = seq.index(22)
        assert set(seq[:i]) == {29} and set(seq[i:]) == {22}, seq
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 6. an operator height survives STOP and release; never a new connection or endpoint generation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("new", ["conn_gen", "endpoint_gen"])
async def test_6_operator_height_survives_stop_and_release_not_a_new_connection(new: str) -> None:
    rig = Rig()
    try:
        core = rig.core
        assert core.set_operator_height(h(25))
        await rig.wait_raw(25)
        t25 = next(a.t for a in rig.arrivals() if raw(a.word) == 25)
        lease = core.acquire("drive", bind_task=False)
        assert core.set_sticks(lease=lease, ly=0.3)
        rig.step(lambda: core.release(lease))
        lease = core.acquire("drive", bind_task=False)

        def _stop() -> None:
            rig.st["stop"] += 1
            core.revoke_all("STOP")

        rig.step(_stop)
        assert not lease.valid
        await _settle()
        assert {raw(a.word) for a in rig.arrivals(t25)} == {25}
        assert core.stance_heights() == (pytest.approx(h(25)), pytest.approx(h(25)))
        if new == "conn_gen":
            sn = rig.step(lambda: setattr(rig.link, "connection_gen", rig.link.connection_gen + 1))
            assert raw((await rig.wait_sn(sn)).word) == D
            await _settle()
            assert all(raw(a.word) == D for a in rig.after(sn))
        else:
            await rig.close_and_wait()
            assert raw(rig.sent[-1][1]) == 25  # the closing neutral: the delivered height
            t_re = time.monotonic()
            rig.on_motor(lambda: rig.ep._connect_on_motor(2.0, 3, False))
            await _settle()
            arr = rig.arrivals(t_re)
            assert arr and [raw(a.word) for a in arr] == [D] * len(arr)
        assert core.base_height() == pytest.approx(h(D))
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 7./8. trackpad: an idle `h` never takes a manual lease; the reverse lift never lowers the operator height
# ---------------------------------------------------------------------------


def _hub(rig: Rig) -> tuple[Any, list[str]]:
    import types
    from unittest.mock import AsyncMock

    from beni_droid.actions import DroidExecutor
    from beni_droid.trackpad import TrackpadDriveHub

    acquired: list[str] = []
    orig = rig.core.try_acquire

    def _try_acquire(owner: str, **kw: Any) -> Any:
        acquired.append(owner)
        return orig(owner, **kw)

    rig.core.try_acquire = _try_acquire  # type: ignore[method-assign]
    ex = SimpleNamespace(busy=False, yaw_sign=1.0, _last_activity_ts=0.0, preempt_stop=AsyncMock(), motion_core=rig.core,
                         _manual_lease=None)
    ex.manual_drive = types.MethodType(DroidExecutor.manual_drive, ex)
    ex.manual_release = types.MethodType(DroidExecutor.manual_release, ex)
    rt = SimpleNamespace(executor=ex, link=rig.link, config=SimpleNamespace(obstacle_stop_cm=38), _last_clearance=None,
                         _manual_drive_active=False, _manual_drive_ts=0.0, _manual_drive_cmd=(0.0, 0.0, h(D)))
    return TrackpadDriveHub(rt), acquired


@pytest.mark.asyncio
async def test_7_idle_trackpad_h_changes_the_wire_without_a_manual_lease() -> None:
    rig = Rig()
    try:
        hub, acquired = _hub(rig)
        t0 = time.monotonic()
        await hub.handle_drive(object(), {"x": 0.0, "y": 0.0, "h": h(25)})
        await rig.wait_raw(25, t0)
        assert acquired == [] and rig.core.status()["lease"] is None and hub.runtime.executor._manual_lease is None
        assert hub.config.base_height == pytest.approx(h(25))  # display mirrors MotionCore
        await _settle()
        assert raw(rig.arrivals()[-1].word) == 25
    finally:
        rig.core.close()


@pytest.mark.asyncio
async def test_8_reverse_lift_below_the_operator_height_never_lowers_it() -> None:
    rig = Rig()
    try:
        hub, acquired = _hub(rig)
        hub.config.reverse_lift_height = h(24)
        ws = object()
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.0, "h": h(28)})  # the operator's height
        await rig.wait_raw(28)
        t28 = next(a.t for a in rig.arrivals() if raw(a.word) == 28)
        for _ in range(5):  # reversing without `h`: the carpet reverse lift (24) on the manual lease
            await hub.handle_drive(ws, {"x": 0.0, "y": -0.8})
            await asyncio.sleep(0.03)
        assert acquired == ["manual"]
        status = rig.core.status()["height"]
        assert status["temporary"] == {"owner": "manual (manual drive)", "height": pytest.approx(h(24), abs=1e-3), "floor": True}
        assert any(not is_neutral_word(a.word) for a in rig.arrivals(t28))  # it did drive
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.0})  # finger lifted
        await _settle()
        assert {raw(a.word) for a in rig.arrivals(t28)} == {28}
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 9. an undelivered height, then tilt, then a heartbeat: the echo carries the DELIVERED height
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_9_echo_after_an_undelivered_height_carries_the_delivered_one() -> None:
    rig = Rig()
    try:
        lease = await rig.raised(29)
        tr = rig.ep.inner._transport
        real = tr._sock

        def _scenario() -> tuple[int, int, tuple[int, int, bool]]:
            tr._sock = _FailingSock(real)
            assert rig.core.set_height(h(30), lease=lease)
            rig.core.step()  # the tick sends 30: socket error, not delivered
            stale = raw(rig.sess.joystick_word)
            tr._sock = real
            rig.st["tilt"] = True
            rig.sess.send_heartbeat_probe()  # nebi's heartbeat echo, before any further tick
            return stale, (int(rig.sess.unrel_sn) - 1) & 0xFFFF, rig.sent[-1]

        stale, echo_sn, echo = rig.on_motor(_scenario)
        assert stale == 30 and rig.ep.wire_height == pytest.approx(h(29))
        assert echo[0] == echo_sn and raw(echo[1]) == 29 and not echo[2]
        assert raw((await rig.wait_sn(echo_sn)).word) == 29
        await _settle()
        arr = rig.arrivals()
        assert 30 not in {raw(a.word) for a in arr}
        assert all(raw(a.word) == 29 for a in rig.after(echo_sn))
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 10. property: random interleavings; every word equals the reference model and is unchanged while tilted
# ---------------------------------------------------------------------------

EVENTS = ("acquire", "acquire_plant", "temp", "temp", "floor", "clear", "operator", "operator", "sticks", "release", "stop",
          "stall", "conn_gen", "reconnect", "tilt", "tilt", "untilt", "untilt", "echo", "undelivered_then_tilt")


class _Model:
    """Reference model of the product rules (independent of MotionCore's code)."""

    def __init__(self) -> None:
        self.tilt = False
        self.holder: Any = None
        self.plant = False
        self.temp: tuple[Any, int, bool] | None = None
        self.op: tuple[int, int] | None = None
        self.conn = 0
        self.delivered: int | None = None

    def value(self) -> int:
        if self.tilt:
            return D if self.delivered is None else self.delivered
        base = self.op[0] if self.op is not None and self.op[1] == self.conn else D
        if self.temp is not None and self.holder is not None and self.temp[0] is self.holder:
            return max(self.temp[1], base) if self.temp[2] else self.temp[1]
        return base

    def drop(self) -> None:
        self.holder, self.plant = None, False


_RECONNECT = -1  # expect_words marker: the event was a reconnect (see `_check_reconnect_words`)


def _check_reconnect_words(words: list[tuple[int, int, bool]], *, prev: int, closing_sn: int | None, ctx: Any) -> None:
    """A reconnect's words, located by kind and sn, whatever their number: first the closing neutral (MotionCore's
    send, the sn it was delivered with, the height delivered on the old generation), then nebi's handshake heartbeat
    (an echo) and every other word sent while the connect awaited (heartbeats, background ticks): all at 16/31, since
    nothing is delivered on the new generation and its operator height is gone."""
    assert words, ctx
    sn0, w0, via0 = words[0]
    assert via0 and sn0 == closing_sn and is_neutral_word(w0) and raw(w0) == prev, (ctx, words[0], prev, closing_sn)
    rest = words[1:]
    assert any(not via for _sn, _w, via in rest), (ctx, "no handshake heartbeat", words)
    assert [raw(w) for _sn, w, _via in rest] == [D] * len(rest), (ctx, words)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(10))
async def test_10_property_every_word_is_the_height_function(seed: int) -> None:
    rnd = random.Random(seed)
    rig = Rig()
    core, m = rig.core, _Model()
    # One entry per event: (index of its first word, index of its tick's word, words the event itself must emit,
    # the raw height every word from its tick on must carry, tilted, the raw height held since the tilt began).
    log: list[tuple[int, int, list[int], int, bool, int | None]] = []
    tilt_raw: int | None = None
    await _settle(0.1)
    try:
        for _ in range(45):
            ev = rnd.choice(EVENTS)
            r = rnd.choice((4, 10, 16, 20, 22, 25, 28, 29, 30))
            prev = m.value()

            async def apply(ev: str = ev, r: int = r, prev: int = prev) -> tuple[int, int, list[int]]:
                """On the motor loop: the event, then one tick; nothing interleaves (no await but a reconnect's)."""
                i0 = len(rig.sent)
                expect_words: list[int] = []
                if ev in ("acquire", "acquire_plant"):
                    lease, why = core.try_acquire("manual" if ev == "acquire" else PLANT, preempt=True, bind_task=False)
                    if lease is not None:
                        m.holder, m.plant = lease, ev == "acquire_plant"
                    else:
                        # The plant lease also waits for a neutral echo word (`plant_echo_problem`): not yet after a
                        # moving tick; `try_acquire` does not wait for it (`acquire_plant` would).
                        assert m.tilt or (ev == "acquire_plant" and (m.holder is not None or PLANT_ECHO_PENDING in why)), why
                elif ev in ("temp", "floor") and m.holder is not None:
                    assert core.set_height(h(r), lease=m.holder, floor_base=ev == "floor")
                    m.temp = (m.holder, r, ev == "floor")
                elif ev == "clear" and m.holder is not None:
                    if core.clear_height(m.holder):
                        m.temp = None
                elif ev == "operator":
                    ok = core.set_operator_height(h(r))
                    assert ok == (not m.tilt and not m.plant)
                    if ok:
                        m.op = (r, m.conn)
                elif ev == "sticks" and m.holder is not None:
                    assert core.set_sticks(lease=m.holder, ly=0.0 if m.plant else 0.3)
                elif ev == "release" and m.holder is not None:
                    core.release(m.holder)
                    m.drop()
                elif ev == "stop":
                    rig.st["stop"] += 1
                    core.revoke_all("STOP")
                    m.drop()
                elif ev == "stall":
                    core._stall_revoke(0.2)
                    m.drop()
                elif ev == "conn_gen":
                    rig.link.connection_gen += 1
                    m.drop()
                    m.conn += 1
                elif ev == "reconnect":
                    await rig.ep._close_on_motor()  # closing neutral: the height delivered on the old generation
                    closing_sn = rig.ep.last_sent_sn
                    await rig.ep._connect_on_motor(2.0, 3, False)  # handshake heartbeat: nothing delivered yet
                    m.drop()
                    m.conn += 1
                    m.delivered = None
                    # The closing neutral, then nebi's handshake heartbeat, then possibly heartbeats or background
                    # ticks while the connect awaited (their number is timing): checked by kind in the loop below.
                    expect_words = [_RECONNECT, prev, closing_sn]
                elif ev == "tilt":
                    rig.st["tilt"] = m.tilt = True
                    m.drop()
                elif ev == "untilt":
                    rig.st["tilt"] = m.tilt = False
                elif ev == "echo":
                    rig.sess.send_heartbeat_probe()
                    expect_words = [prev]
                elif ev == "undelivered_then_tilt" and not m.tilt and not m.plant:
                    tr = rig.ep.inner._transport
                    real = tr._sock
                    tr._sock = _FailingSock(real)
                    assert core.set_operator_height(h(r))
                    m.op = (r, m.conn)
                    expect_words = [m.value()]
                    core.step()  # the new height goes out but is NOT delivered
                    tr._sock = real
                    rig.st["tilt"] = m.tilt = True
                    m.drop()
                    rig.sess.send_heartbeat_probe()  # the echo carries the delivered height
                    expect_words.append(prev)
                i1 = len(rig.sent)
                core.step()
                return i0, i1, expect_words

            fut = asyncio.run_coroutine_threadsafe(apply(), core.motor_loop())
            i0, i1, expect_words = await asyncio.wrap_future(fut)
            want = m.value()
            if m.tilt and (tilt_raw is None or ev == "reconnect"):
                tilt_raw = want  # a reconnect while tilted restarts at 16: nothing delivered on the new generation
            if not m.tilt:
                tilt_raw = None
            m.delivered = want  # the tick after the event (loopback: delivered)
            log.append((i0, i1, expect_words, want, m.tilt, tilt_raw))
            await asyncio.sleep(rnd.choice((0.0, 0.005, 0.03, 0.06)))  # background ticks and heartbeats meanwhile
        await _settle()
        # Rig records each send before transmission. Snapshot arrivals first so a later tick cannot look unsent.
        received = Counter((a.sn, a.word) for a in rig.arrivals())
        sent = list(rig.sent)
        for k, (i0, i1, expect_words, want, tilted, traw) in enumerate(log):
            end = log[k + 1][0] if k + 1 < len(log) else len(sent)
            if expect_words[:1] == [_RECONNECT]:
                _check_reconnect_words(sent[i0:i1], prev=expect_words[1], closing_sn=expect_words[2], ctx=(seed, k))
            else:
                assert [raw(w) for _sn, w, _t in sent[i0:i1]] == expect_words, (seed, k, expect_words, sent[i0:i1])
            got = [raw(w) for _sn, w, _t in sent[i1:end]]
            assert got and set(got) == {want}, (seed, k, want, got)
            if tilted:
                assert want == traw, (seed, k, want, traw)  # unchanged while tilted
        assert not received - Counter((sn, w) for sn, w, _t in sent)  # the robot got nothing we did not check
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 11. tilt engaging INSIDE the height function: one tilt sample decides, never the base while tilted
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_delivered", [True, False])
async def test_11_tilt_engaging_mid_height_function_never_sends_the_base(raise_delivered: bool) -> None:
    """The interlock engages right after the height function's first tilt read (deterministic: the read itself flips
    it). With a second tilt read (e.g. inside the temporary holder's lease check) that frame went out at the base
    (16) while tilted. One sample: the frame is either the untilted candidate or the delivered height, never 16.

    The height function runs ONCE per frame (owner mode: after the send gate), and `step()`, `last_frame` and the
    send record report that same value. With a second evaluation in `_step_inner` and the raise not yet delivered
    (`raise_delivered=False`), `step()` reported 29 while the wire held 16."""
    rig = Rig()
    try:
        core = rig.core
        lease = await rig.raised(29) if raise_delivered else core.acquire("drive", bind_task=False, preempt=True)
        reads: list[bool] = []  # tilt reads inside the height function, during the armed tick
        calls: list[float | None] = []  # height-function evaluations during the armed tick
        armed = {"on": False}
        orig_tilt = core._tilt_locked

        def _tilt_source() -> bool:
            v = bool(rig.st["tilt"])
            if armed["on"]:
                reads.append(v)
                rig.st["tilt"] = True  # the interlock engages between this read and any later one
            return v

        def _stance(delivered: float | None) -> float:
            calls.append(delivered)
            armed["on"] = True
            try:
                return type(core)._stance(core, delivered)
            finally:
                armed["on"] = False

        def _go() -> tuple[Any, int | None]:
            if not raise_delivered:  # commanded in the same atomic step as the tick: never delivered before it
                assert core.set_height(h(29), lease=lease)
            core._tilt_locked = _tilt_source
            core._stance = _stance  # type: ignore[method-assign]
            try:
                frame = core.step()
            finally:
                del core._stance
            return frame, rig.ep.last_sent_sn, core.last_frame, dict(core.last_sent)

        frame, sn, last_frame, last_sent = rig.on_motor(_go)
        assert sn is not None and rig.st["tilt"] is True
        arrival = await rig.wait_sn(sn)
        assert raw(arrival.word) == 29  # the untilted candidate, sampled once before the interlock engaged (never 16)
        assert len(calls) == 1, calls  # the height function ran once for this frame
        assert reads == [False], reads  # tilt sampled exactly once by that frame's height function
        # The report is the frame that went out: step(), last_frame and the send record agree with the wire.
        assert round(frame.height * 31) == raw(arrival.word), (frame.height, raw(arrival.word))
        assert last_frame.height == frame.height
        assert last_sent["stance"] == frame.height and last_sent["sn"] == sn
        await _settle()
        assert all(raw(a.word) == 29 for a in rig.after(sn))  # tilted: the delivered height, never the base
        core._tilt_locked = orig_tilt
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 12. every tick fails, nebi's echoes are delivered: the depth camera uses what the robot actually got
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_12_delivered_echoes_set_the_wire_height_before_the_first_delivered_tick() -> None:
    from beni_droid.stance_height import stance_height

    rig = Rig()
    try:
        await _settle(0.1)
        await rig.close_and_wait()
        orig_ack = rig.ep.inner._on_udp_datagram

        def _on_datagram(data: bytes, addr: Any) -> None:
            orig_ack(data, addr)
            tr = rig.ep.inner._transport
            if tr is not None and not isinstance(tr._sock, _TickFailingSock):
                tr._sock = _TickFailingSock(tr._sock, rig.ep)  # from the handshake ACK on: ticks fail, echoes pass

        rig.ep.inner._on_udp_datagram = _on_datagram  # type: ignore[method-assign]
        n, t_re = len(rig.sent), time.monotonic()
        rig.on_motor(lambda: rig.ep._connect_on_motor(2.0, 3, False))
        assert rig.core.set_operator_height(h(29))
        await _settle(0.5)  # >= 2 nebi heartbeats
        arr = rig.arrivals(t_re)
        ticks = [w for _sn, w, via in rig.sent[n:] if via]
        echoes = [(sn, w) for sn, w, via in rig.sent[n:] if not via]
        assert 29 in {raw(w) for w in ticks}  # MotionCore did command 29: never delivered
        assert len(echoes) >= 3 and {raw(w) for _sn, w in echoes} == {D}
        assert arr and [raw(a.word) for a in arr] == [D] * len(arr)  # the robot only ever got 16
        assert {a.sn for a in arr} <= {sn for sn, _w in echoes}
        assert rig.ep.wire_height == pytest.approx(h(D))
        assert rig.core.stance_heights() == (pytest.approx(h(29)), pytest.approx(h(D)))
        assert stance_height(rig.core) == (pytest.approx(h(D)), "delivered")  # the depth camera height source
        # An echo establishes the height only: it never confirms a neutral nor feeds the stall clock.
        assert rig.core._stall_neutral is True
        assert rig.core._last_send is None  # the stall gate expired on the failing ticks; no echo restarted its clock
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 13. an operator height needs a live connection (a retained client object is not one)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_13_operator_height_refused_while_the_link_is_disconnected() -> None:
    rig = Rig()
    try:
        await _settle(0.1)
        rig.link.connected = False  # the client object is retained, the link is down
        assert rig.link.client is not None
        assert not rig.core.set_operator_height(h(27))
        rig.link.connected = True  # back, without a connection-key change
        sn = rig.step()
        assert sn is not None and raw((await rig.wait_sn(sn)).word) == D
        await _settle()
        assert 27 not in {raw(a.word) for a in rig.after(sn)}
        assert rig.core.base_height() == pytest.approx(h(D))
    finally:
        rig.core.close()


class _NoConnectedAttr:
    def __init__(self, link: Any) -> None:
        self._link = link

    @property
    def connected(self) -> bool:
        raise RuntimeError("unreadable")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._link, name)


@pytest.mark.asyncio
async def test_13_operator_height_refused_when_connected_is_unreadable() -> None:
    rig = Rig()
    try:
        real = rig.core.link
        rig.core.link = _NoConnectedAttr(real)
        try:
            assert not rig.core.set_operator_height(h(27))
        finally:
            rig.core.link = real
        assert rig.core.base_height() == pytest.approx(h(D))
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 14. a refused idle trackpad `h` says so (no retry queue)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_14_idle_trackpad_h_refused_under_a_plant_lease_replies_blocked() -> None:
    rig = Rig()
    try:
        hub, acquired = _hub(rig)
        ws = object()
        assert (await hub.handle_drive(ws, {"x": 0.0, "y": 0.0, "h": h(27)}))["t"] == "ack"
        await rig.wait_raw(27)
        plant, why = rig.core.try_acquire(PLANT, preempt=True, bind_task=False)
        assert plant is not None, why
        reply = await hub.handle_drive(ws, {"x": 0.0, "y": 0.0, "h": h(23)})
        assert reply["t"] == "blocked" and reply["reason"] == "height_refused", reply
        assert reply["shaped"]["height"] == pytest.approx(h(27), abs=1e-3)  # the unchanged height, not the request
        assert reply["height"] == pytest.approx(h(27), abs=1e-3)
        assert hub.config.base_height == pytest.approx(h(27)) and rig.core.base_height() == pytest.approx(h(27))
        rig.core.release(plant)
        await _settle()
        assert 23 not in {raw(a.word) for a in rig.arrivals()}  # never applied later: no retry queue
        assert acquired == [PLANT]  # the test's own plant lease; the idle packet took no manual lease
    finally:
        rig.core.close()


@pytest.mark.asyncio
async def test_14_refused_idle_h_while_tilted_reports_the_height_in_force() -> None:
    """Tilt holds the delivered 16/31 while the operator height is 29/31: a refused idle `h` replies with the height
    the robot holds (the delivered stance), not the operator height (which it reports separately)."""
    rig = Rig()
    try:
        hub, acquired = _hub(rig)
        await rig.wait_raw(D)

        def _tilt_with_a_new_operator_height() -> None:  # atomically: 29 is never sent before the interlock engages
            assert rig.core.set_operator_height(h(29))
            rig.st["tilt"] = True

        rig.on_motor(_tilt_with_a_new_operator_height)
        await _settle()
        assert rig.core.base_height() == pytest.approx(h(29))
        assert rig.core.stance_heights() == (pytest.approx(h(D)), pytest.approx(h(D)))
        reply = await hub.handle_drive(object(), {"x": 0.0, "y": 0.0, "h": h(23)})
        assert reply["t"] == "blocked" and reply["reason"] == "height_refused", reply
        assert reply["height"] == pytest.approx(h(D), abs=1e-3)  # was 29/31: the operator base, not the height in force
        assert reply["operator_height"] == pytest.approx(h(29), abs=1e-3)
        assert {raw(a.word) for a in rig.arrivals()} == {D}
        assert acquired == []  # the idle packet took no manual lease
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 15./16. nebi's handshake heartbeat goes out on the ARMED transport (send now or drop, never queued)
# ---------------------------------------------------------------------------


def _is_word(data: bytes) -> bool:
    """A channel-0 joystick word (tick, heartbeat, ACK or the handshake heartbeat)."""
    if bytes(data[:4]) == b"ucp:":
        return False
    try:
        segs = decode_ucp_datagram(bytes(data))
    except Exception:
        return False
    return any(s.channel == UCP_CH_CONTROL and not s.reliable and len(s.payload) == 8 for s in segs)


def _word_sn(data: bytes) -> int:
    return next(s.sn for s in decode_ucp_datagram(bytes(data)) if s.channel == UCP_CH_CONTROL and len(s.payload) == 8)


class _HandshakeSock:
    """The endpoint's real UDP socket with backpressure on nebi's handshake heartbeat (the connection's first word).
    `mode="eagain"`: that datagram meets EAGAIN, and so does every retry of it while `hold` is set (asyncio's own
    transport queues it and flushes it once `hold` clears). `mode="enobufs_after"`: it goes out, and every send after
    it fails with ENOBUFS."""

    def __init__(self, real: Any, mode: str) -> None:
        self._real = real
        self.mode = mode
        self.hold = True
        self.first: bytes | None = None
        self.refused = 0

    def _gate(self, data: Any) -> None:
        b = bytes(data)
        if self.first is None:
            if _is_word(b):
                self.first = b
                if self.mode == "eagain":
                    self.refused += 1
                    raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
            return
        if self.mode == "eagain" and self.hold and b == self.first:
            self.refused += 1
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        if self.mode == "enobufs_after":
            self.refused += 1
            raise OSError(errno.ENOBUFS, "No buffer space available")

    def send(self, data: Any, *a: Any) -> int:
        self._gate(data)
        return int(self._real.send(data, *a))

    def sendto(self, data: Any, *a: Any) -> int:
        self._gate(data)
        return int(self._real.sendto(data, *a))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def _handshake_backpressure(mode: str, box: dict[str, Any]) -> Any:
    def _install(rig: Rig) -> None:
        inner = rig.ep.inner
        orig = inner._send_raw

        def _send_raw(data: bytes) -> None:  # the connect's first datagram (SYNC) sees the new transport
            tr = inner._transport
            if tr is not None and not isinstance(tr._sock, _HandshakeSock):
                box["sock"] = tr._sock = _HandshakeSock(tr._sock, mode)
            orig(data)

        inner._send_raw = _send_raw  # type: ignore[method-assign]

    return _install


@pytest.mark.asyncio
async def test_15_handshake_heartbeat_backpressure_never_reaches_the_robot_late_under_a_plant_lease() -> None:
    """EAGAIN on the handshake heartbeat. asyncio's own transport queued it and sent it after newer words: a physical
    plant lease was granted with it still queued, and the robot then got (sn, height, bits 54-57) = (1, 29, 5) ->
    (0, 16, 4) -> (2, 29, 5): the late handshake word changed the height and the pinned bits under the lease. The
    transport is armed before the handshake heartbeat: it is dropped (a send error), nothing is ever queued."""
    box: dict[str, Any] = {}
    rig = Rig(pre_connect=_handshake_backpressure("eagain", box))
    try:
        sock = box["sock"]
        assert sock.first is not None and sock.refused >= 1  # the handshake heartbeat met EAGAIN
        hs_sn = _word_sn(sock.first)
        assert rig.on_motor(rig.ep.inner._transport.get_write_buffer_size) == 0  # dropped, not queued
        assert rig.ep.send_dropped >= 1
        assert rig.core.set_operator_height(h(29))
        await rig.wait_raw(29)
        plant = await rig.core.acquire_plant(bind_task=False)
        t_grant = time.monotonic()
        assert rig.on_motor(rig.ep.inner._transport.get_write_buffer_size) == 0
        await _settle(0.1)
        sock.hold = False  # the socket takes it again: a queued handshake word would go out now, under the lease
        await _settle(0.3)
        t_release = time.monotonic()
        rig.core.release(plant)
        pin, why = rig.core._plant_pin()
        assert pin is not None, why
        arr = rig.arrivals()
        sns = [a.sn for a in arr]
        assert hs_sn not in sns  # the handshake word never arrived
        assert sns == sorted(sns) and len(set(sns)) == len(sns), sns  # no word arrived after a newer one
        under = [a for a in arr if t_grant <= a.t <= t_release]
        assert len(under) >= 10
        got = [(a.sn, raw(a.word), (a.word >> 54) & 0xF) for a in under]
        want = pin["bits54_55"] | (pin["bits56_57"] << 2)
        assert all(r == 29 and bits == want for _sn, r, bits in got), got  # height and pinned bits 54-57 held
    finally:
        rig.core.close()


@pytest.mark.asyncio
async def test_16_a_delivered_handshake_heartbeat_sets_the_wire_height() -> None:
    """Only the handshake heartbeat gets through, every later send fails with ENOBUFS: the robot holds 16/31, so the
    depth camera must use 16/31, not the undelivered 29/31 command. The delivered handshake echo sets `wire_height`
    and nothing else (no latch confirmation, no confirmed neutral, no stall-clock progress)."""
    from beni_droid.stance_height import stance_height

    box: dict[str, Any] = {}
    rig = Rig(pre_connect=_handshake_backpressure("enobufs_after", box))
    try:
        sock = box["sock"]
        assert sock.first is not None
        hs_sn = _word_sn(sock.first)
        assert rig.ep.wire_height == pytest.approx(h(D))  # was None: the delivered handshake was not recorded
        assert rig.core.set_operator_height(h(29))
        await _settle(0.3)
        assert sock.refused >= 5  # ticks (29) and heartbeats all failed
        ticks = [w for _sn, w, via in rig.sent if via]
        assert 29 in {raw(w) for w in ticks}  # MotionCore commanded 29: never delivered
        arr = rig.arrivals()
        assert [(a.sn, raw(a.word)) for a in arr] == [(hs_sn, D)]  # the robot got the handshake word only
        assert rig.ep.wire_height == pytest.approx(h(D))
        assert rig.core.stance_heights() == (pytest.approx(h(29)), pytest.approx(h(D)))
        assert stance_height(rig.core) == (pytest.approx(h(D)), "delivered")  # the depth camera height source
        assert rig.ep._seed_pending is True  # no latch confirmed by the echo
        assert rig.core._stall_neutral is True  # no neutral confirmed
        assert rig.core._last_send is None  # the stall gate expired on the failing ticks; the echo did not feed it
    finally:
        rig.core.close()


# ---------------------------------------------------------------------------
# 17. final review: a paused trackpad client never restores a stale operator height after a reconnect
# ---------------------------------------------------------------------------

_PILOT = Path(__file__).resolve().parents[1] / "scripts" / "mac_trackpad_pilot.py"
_TRACKPAD_HTML = Path(__file__).resolve().parents[1] / "src" / "beni_droid" / "static" / "trackpad.html"


def _pilot() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("_mac_trackpad_pilot_r5", _PILOT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.GlassTrackpadProcessor(radius=0.20, absolute_center=False)


def _two(x0: float, x1: float) -> list[dict[str, Any]]:
    return [{"id": 1, "state": 4, "x": x0, "y": 0.5, "size": 1.0}, {"id": 2, "state": 4, "x": x1, "y": 0.5, "size": 1.0}]


def test_17_pilot_sends_h_only_for_a_deliberate_pinch() -> None:
    proc = _pilot()
    assert "h" not in proc.process(_two(0.45, 0.55), now=1.0)  # two fingers down, no pinch yet
    pinch = proc.process(_two(0.25, 0.75), now=1.05)
    assert pinch["h"] > 16.0 / 31.0
    assert "h" not in proc.process([], now=1.1)  # lift
    rest = proc.process([{"id": 3, "state": 4, "x": 0.5, "y": 0.5, "size": 1.0}], now=2.0)
    drive = proc.process([{"id": 3, "state": 4, "x": 0.5, "y": 0.7, "size": 1.0}], now=2.05)
    assert "h" not in rest and "h" not in drive and drive["y"] > 0.5
    proc.armed = False
    assert "h" not in proc.process([{"id": 3, "state": 4, "x": 0.5, "y": 0.5, "size": 1.0}], now=3.0)


def test_17_browser_drive_and_release_packets_carry_no_cached_height() -> None:
    html = _TRACKPAD_HTML.read_text()
    loop = html[html.index("const active = Math.hypot(outX, outY)"):html.index("setInterval(", html.index("const active = Math.hypot(outX, outY)"))]
    assert "h:" not in loop  # active drive and release packets
    pinch = html[html.index("function handleWheel(e)"):html.index("if (prefs.mode !== \"glide\") return;", html.index("function handleWheel(e)"))]
    assert "h: Number(input.height.toFixed(3))" in pinch  # the pinch sends its height explicitly
    # The ONLY `h` senders in the client are the two deliberate height gestures: the pinch and the height slider.
    senders = [ln.strip() for ln in html.splitlines() if "sendJson(" in ln and re.search(r"\bh:", ln)]
    assert senders == [
        'sendJson({ t: "d", x: input.x, y: input.y, ry: input.ry, h: Number(input.height.toFixed(3)), mode: prefs.mode, ts: performance.now() });',
        'sendJson({ t: "d", x: input.x, y: input.y, ry: input.ry, h: v, mode: prefs.mode, ts: performance.now() });',
    ], senders
    slider = html[html.index('$("slHeight").addEventListener("input"'):html.index('$("slPitch").addEventListener("input"')]
    assert "h: v" in slider


@pytest.mark.asyncio
async def test_17_paused_pilot_never_restores_a_stale_height_after_reconnect() -> None:
    rig = Rig()
    try:
        hub, _acquired = _hub(rig)
        proc = _pilot()
        await hub.handle_drive(object(), proc.process(_two(0.45, 0.55), now=1.0))
        pkt = proc.process(_two(0.25, 0.75), now=1.05)
        await hub.handle_drive(object(), pkt)
        await _settle()
        pinched = {raw(a.word) for a in rig.arrivals()} - {D}
        assert pinched, "the pinch never reached the robot"
        await hub.handle_drive(object(), proc.process([], now=1.1))  # lift: the pilot pauses
        await rig.close_and_wait()
        t_re = time.monotonic()
        rig.on_motor(lambda: rig.ep._connect_on_motor(2.0, 3, False))
        rig.link.connection_gen += 1
        await _settle()
        # Rest one finger after the reconnect: an ordinary packet, not a height gesture.
        await hub.handle_drive(object(), proc.process([{"id": 3, "state": 4, "x": 0.5, "y": 0.5, "size": 1.0}], now=5.0))
        await hub.handle_drive(object(), proc.process([], now=5.1))
        await _settle()
        arr = rig.arrivals(t_re)
        assert arr and {raw(a.word) for a in arr} == {D}, [raw(a.word) for a in arr]
    finally:
        rig.core.close()
