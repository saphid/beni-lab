"""Regression tests for review round 1 of the stance branch (R1-R6 on dd177f6), kept on the rewritten height function.

R1  tilted: only the height already DELIVERED on this endpoint generation goes out (default when none), never a
    queued one, never another client's; evaluated at dispatch for neutral frames too.
R2  a same-endpoint reconnect: nebi's handshake heartbeat carries the default height (loopback rig, first word): the
    echo carries the endpoint's `wire_height`, reset on connect (no handshake seed any more).
R3  a stall expiring at the final send boundary: the gated neutral carries the post-revocation height (rig).
R4  (changed) no restore barrier: after a preemption the new owner's first frame already carries the base height, and
    may carry its translation.
R5  trackpad: a deadman timeout, STOP or a height-less packet is not an operator height request.
R6  an unreadable connection generation is unknown, never "unchanged": no cached operator height goes out while it
    is unreadable (once readable again and identical, it is the same connection: compared lazily).
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest
from test_motion_review_r3 import _on_motor, _owner, _wait
from test_stance_lease_end import OPERATOR, RAISED, _core, _last, _Motion, _run, _Sink, _until
from ucp_rig import is_neutral_word

from beni_droid.motion_core import DEFAULT_BODY_HEIGHT, MotionCore

RAW_DEFAULT = 16  # DEFAULT_BODY_HEIGHT on the wire (bits 45..49)
RAW_RAISED = round(RAISED * 31)


def _raw_height(word: int) -> int:
    return (int(word) >> 45) & 0x1F


def _is(h: float | None, value: float) -> bool:
    return h is not None and abs(h - value) < 1e-6


# ---------------------------------------------------------------------------
# R1: tilt holds the last DELIVERED height, never a requested one
# ---------------------------------------------------------------------------


def test_r1_tilt_sends_the_delivered_height_never_a_queued_one() -> None:
    core, sink, st = _core()
    try:
        lease = core.acquire("drive", bind_task=False)
        assert core.set_height(DEFAULT_BODY_HEIGHT, lease=lease)
        assert _is(core.step().height, DEFAULT_BODY_HEIGHT)  # 16/31 delivered
        with core._lock:  # no tick in between (the motor loop also ticks on its own)
            assert core.set_height(RAISED, lease=lease)  # queued: no tick has sent it
            st["tilt"] = True  # picked up before the next tick
        for _ in range(3):
            f = core.step()
            assert f.is_neutral and _is(f.height, DEFAULT_BODY_HEIGHT), f
        assert not any(_is(fr.height, RAISED) for fr in sink.frames)
        st["tilt"] = False
        assert _is(core.step().height, DEFAULT_BODY_HEIGHT)  # the raise's lease ended with the tilt
    finally:
        core.close()


def test_r1_tilt_at_the_dispatch_boundary_never_sends_a_queued_height() -> None:
    core, sink, st = _core()
    try:
        lease = core.acquire("drive", bind_task=False)
        assert core.set_height(DEFAULT_BODY_HEIGHT, lease=lease)
        core.step()
        with core._lock:
            assert core.set_height(RAISED, lease=lease)
            core._pre_dispatch = lambda _c: st.__setitem__("tilt", True)  # tilted between the compute and the send
        f = core.step()
        assert f.is_neutral and _is(f.height, DEFAULT_BODY_HEIGHT), f
        assert not any(_is(fr.height, RAISED) for fr in sink.frames)
    finally:
        core.close()


@pytest.mark.parametrize("conn_bump", [True, False])
def test_r1_a_replacement_client_while_tilted_never_gets_the_previous_clients_height(conn_bump: bool) -> None:
    core, sink, st = _core()
    try:
        lease = core.acquire("drive", bind_task=False)
        assert core.set_height(RAISED, lease=lease, persist=True)  # operator height, delivered on the old client
        assert _is(core.step().height, RAISED)
        with core._lock:
            core.release(lease)
            st["tilt"] = True
            core.link.client = SimpleNamespace()  # the replacement connection
            if conn_bump:
                st["conn"] += 1
            n = len(sink.frames)
        for _ in range(3):
            f = core.step()
            assert _is(f.height, DEFAULT_BODY_HEIGHT), f
        st["tilt"] = False
        assert _is(core.step().height, DEFAULT_BODY_HEIGHT)
        assert not any(_is(fr.height, RAISED) for fr in sink.frames[n:])
    finally:
        core.close()


# ---------------------------------------------------------------------------
# R2: the handshake heartbeat of a same-endpoint reconnect carries the default height (loopback rig)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_same_endpoint_reconnect_first_handshake_word_has_the_default_height() -> None:
    core, link, sess = _owner()
    try:
        ep = link.client.ucp
        lease = core.acquire("drive", bind_task=False)
        assert core.set_height(RAISED, lease=lease, persist=True)  # an operator height on this session
        assert await _wait(lambda: any(_raw_height(a.word) == RAW_RAISED for a in sess.robot.snapshot()))
        core.release(lease)
        await asyncio.sleep(0.05)
        latch = int(ep.wire_latch)
        _on_motor(core, ep._close_on_motor)
        closing_sn = ep.last_sent_sn
        assert await _wait(lambda: any(a.sn == closing_sn and is_neutral_word(a.word) for a in sess.robot.snapshot()))
        t_re = time.monotonic()
        _on_motor(core, lambda: ep._connect_on_motor(2.0, 3, False))
        assert await _wait(lambda: bool(sess.robot.snapshot(since=t_re)))
        first = sess.robot.snapshot(since=t_re)[0]  # the handshake heartbeat, before MotionCore's first tick
        assert first.sn == 0
        assert _raw_height(first.word) == RAW_DEFAULT, f"handshake word carried raw height {_raw_height(first.word)}"
        assert (first.word >> 59) & 1 == latch  # the confirmed stand/fold latch is preserved
        assert await _wait(lambda: len(sess.robot.snapshot(since=t_re)) >= 5)
        assert all(_raw_height(a.word) == RAW_DEFAULT for a in sess.robot.snapshot(since=t_re))
    finally:
        core.close()


# ---------------------------------------------------------------------------
# R3: a stall that expires at the final send boundary never sends the revoked raise (loopback rig)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_stall_expiring_at_the_send_boundary_sends_the_restored_height() -> None:
    core, link, sess = _owner()
    try:
        lease = core.acquire("drive", bind_task=False)
        assert core.set_height(RAISED, lease=lease)  # TEMPORARY: ends with the lease
        assert await _wait(lambda: any(_raw_height(a.word) == RAW_RAISED for a in sess.robot.snapshot()))
        marks: list[float] = []

        def _expire(c: MotionCore) -> None:
            if not marks:  # after `_step`'s own stall check, before the sink's send gate: expires AT the boundary
                c._last_send = time.monotonic() - 0.2
                marks.append(time.monotonic())

        core._pre_dispatch = _expire
        assert await _wait(lambda: bool(marks) and len(sess.robot.snapshot(since=marks[0])) >= 3)
        core._pre_dispatch = None
        assert not lease.valid and "stall" in lease.why_invalid, lease.why_invalid
        first = sess.robot.snapshot(since=marks[0])[0]  # the gated neutral of the very tick that expired
        assert is_neutral_word(first.word)
        assert _raw_height(first.word) == RAW_DEFAULT, f"first post-stall word carried raw height {_raw_height(first.word)}"
        assert all(_raw_height(a.word) == RAW_DEFAULT for a in sess.robot.snapshot(since=marks[0]))
    finally:
        core.close()


# ---------------------------------------------------------------------------
# R4 (changed): no barrier; the new owner's first frame is at the base height and may translate
# ---------------------------------------------------------------------------


def test_r4_preemption_first_frame_is_at_base_and_may_translate() -> None:
    core, sink, _ = _core()
    try:
        drive = core.acquire("drive", bind_task=False)
        assert core.set_height(RAISED, lease=drive)  # temporary raise, delivered
        assert _is(core.step().height, RAISED)
        with core._lock:  # atomic w.r.t. the motor loop's own ticks: nothing goes out in between
            manual = core.acquire("manual", bind_task=False)  # preempts: the raise ends with its lease ...
            assert core.set_sticks(lease=manual, ly=0.4)  # ... and sticks are queued before the next tick
            n = len(sink.frames)
        core.step()
        first = sink.frames[n]
        assert _is(first.height, DEFAULT_BODY_HEIGHT) and first.ly > 0.0, first
        assert manual.valid
    finally:
        core.close()


# ---------------------------------------------------------------------------
# R5: trackpad releases without a height; only an explicit `h` is an operator height
# ---------------------------------------------------------------------------


def _hub(ex: Any, link: Any) -> Any:
    from beni_droid.trackpad import TrackpadDriveHub

    rt = SimpleNamespace(executor=ex, link=link, config=SimpleNamespace(obstacle_stop_cm=38), _last_clearance=None,
                         _manual_drive_active=False, _manual_drive_ts=0.0, _manual_drive_cmd=(0.0, 0.0, DEFAULT_BODY_HEIGHT))
    return TrackpadDriveHub(rt)


async def _brain_operator_height(ex: Any, m: _Motion, h: float, owner: str = "nav") -> None:
    core = ex.motion_core
    lease = core.acquire(owner, bind_task=False, preempt=True)
    assert core.set_height(h, lease=lease, persist=True)  # what the brain `height` / an explicit WS height does
    core.release(lease)
    assert await _until(lambda: _last(m) == h), m.heights


def test_r5_height_less_trackpad_packets_keep_the_brains_operator_height(tmp_path: Any) -> None:
    async def go(ex: Any, link: Any, m: _Motion) -> None:
        hub = _hub(ex, link)
        await _brain_operator_height(ex, m, OPERATOR)
        n = len(m.heights)
        ws = object()
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.6})  # an ordinary drive packet, no `h`
        await asyncio.sleep(0.1)
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.0})  # finger lifted, no `h`
        await asyncio.sleep(0.2)
        assert ex.motion_core.base_height() == pytest.approx(OPERATOR)
        assert all(h == OPERATOR for h in m.heights[n:]), m.heights[n:]
        assert _last(m) == OPERATOR

    _run(tmp_path, go)


@pytest.mark.parametrize("reason", ["deadman_timeout", "stop", "shutdown"])
def test_r5_deadman_stop_or_disconnect_never_persists_a_height(tmp_path: Any, reason: str) -> None:
    async def go(ex: Any, link: Any, m: _Motion) -> None:
        hub = _hub(ex, link)
        ws = object()
        chosen = 0.7
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.6, "h": chosen})  # an explicit height while moving: the operator's
        assert await _until(lambda: _last(m) == chosen), m.heights
        if reason == "deadman_timeout":
            hub._ensure_watchdog()  # the real watchdog: no packets for deadman_ms
            assert await _until(lambda: hub._active_driver is None, 2.0)
        else:
            hub._neutralize(reason)
        await asyncio.sleep(0.2)
        assert ex.motion_core.base_height() == pytest.approx(chosen)
        assert _last(m) == chosen, m.heights
        if hub._watchdog_task is not None:
            hub._watchdog_task.cancel()

        # ... and a WS operator height set later is not overwritten by the trackpad's own base (manual: the linger)
        await _brain_operator_height(ex, m, OPERATOR, owner="manual")
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.6})
        hub._neutralize(reason)
        await asyncio.sleep(0.2)
        assert ex.motion_core.base_height() == pytest.approx(OPERATOR)
        assert _last(m) == OPERATOR, m.heights

    _run(tmp_path, go)


# ---------------------------------------------------------------------------
# R6: an unreadable connection generation is unknown, never "unchanged"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("replaced", [True, False])
def test_r6_unreadable_connection_generation_never_gets_the_cached_operator_height(replaced: bool) -> None:
    st: dict[str, Any] = {"boom": False}

    def conn_gen() -> int:
        if st["boom"]:
            raise RuntimeError("connection generation unreadable")
        return 0

    sink = _Sink()
    link = SimpleNamespace(connected=True, client=SimpleNamespace(), connection_gen=0, is_physical=True)
    core = MotionCore(link, sink=sink, tilt_locked=lambda: False, stop_gen=lambda: 0, conn_gen=conn_gen,
                      is_physical=lambda: True, targets=list)
    try:
        lease = core.acquire("drive", bind_task=False)
        assert core.set_height(RAISED, lease=lease, persist=True)
        assert _is(core.step().height, RAISED)
        core.release(lease)  # the operator height outlives its lease
        assert _is(core.step().height, RAISED)
        with core._lock:
            if replaced:
                link.client = SimpleNamespace()
            st["boom"] = True
            n = len(sink.frames)
        for _ in range(3):
            assert _is(core.step().height, DEFAULT_BODY_HEIGHT)
        assert not core.set_operator_height(0.7)  # no operator height can be recorded on an unknown connection
        assert not any(_is(fr.height, RAISED) for fr in sink.frames[n:])
        st["boom"] = False
        # Compared lazily: a replaced client is a new connection (default); the same one again is the same connection.
        want = DEFAULT_BODY_HEIGHT if replaced else RAISED
        assert _is(core.step().height, want)
        assert core.base_height() == pytest.approx(want)
    finally:
        core.close()
