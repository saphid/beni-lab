"""Regression tests for review round 5 (Astra 4/10 and Fable BLOCK on 2307772). Each one fails on 2307772.

Stand/fold: MotionCore owns bit 59 outright (`MotionCore.stand`/`sit`, tick-side sequences); nebi never contributes it,
and the persisted latch is written only on confirmed sends. Where a scenario needs "a stand/sit request", the
helpers below run the SAME operation on both designs (2307772: nebi's sequence inside `posture_window`; now:
MotionCore's sequence), so the red run fails on behaviour, not on a missing name.
Loopback rig throughout (nebi's real UcpClient on the motor loop vs nebi's real UcpServer).
"""

from __future__ import annotations

import asyncio
import inspect
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import attach
from nebi.types import RobotPostureState
from test_motion_review_r3 import _FailingSock, _on_motor, _owner, _wait
from ucp_rig import Link, is_neutral_word

from beni_droid.motion_core import MotionCore

FOLDED = int(RobotPostureState.FOLDED)
BALANCING = int(RobotPostureState.BALANCING)


def _latch(word: int) -> int:
    return (int(word) >> 59) & 1


def _latches(sess: Any, since: float = 0.0) -> list[int]:
    return [_latch(a.word) for a in sess.robot.snapshot(since=since)]


def _persist(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, value: bool | None) -> None:
    """Make loopback persist the latch under one robot key (as the physical robot's host would)."""
    from nebi.latch import save_latch

    monkeypatch.setenv("PYNEBI_LATCH_FORCE_KEY", "rig-robot")
    monkeypatch.setenv("PYNEBI_LATCH_FILE", str(tmp_path / "latch.json"))
    if value is not None:
        save_latch("rig-robot", value)


async def _confirmed_sit(core: MotionCore, motion: Any, lease: Any) -> None:
    if hasattr(core, "sit"):
        assert (await core.sit(lease)).ok
    else:  # 2307772: nebi's sit inside a posture window
        async with core.posture_window(lease):
            await motion.sit(force=True)


async def _voided_stand(core: MotionCore, motion: Any, lease: Any) -> None:
    """A stand request STOPped before its 1 -> 0 edge reached the wire."""
    if hasattr(core, "stand"):
        def _stop_at_first_down(c: MotionCore) -> None:
            po = c._posture
            if po is not None and po.steps and po.steps[0][0] == 0:
                c._pre_dispatch = None
                c.revoke_all("STOP")

        core._pre_dispatch = _stop_at_first_down
        res = await core.stand(lease)
        assert not res.ok and res.outcome == "interrupted", res
    else:  # 2307772: nebi's stand inside a posture window, STOP while it still sends its 1-frames
        async with core.posture_window(lease):
            task = asyncio.ensure_future(motion.stand(force=True))
            await asyncio.sleep(0.04)
            assert await core.confirm_stop("STOP")
        await task


def _reconnect(core: MotionCore, ep: Any) -> float:
    _on_motor(core, ep._close_on_motor)
    t = time.monotonic()
    _on_motor(core, lambda: ep._connect_on_motor(2.0, 3, False))  # the handshake heartbeat goes out here
    return t


# ---------------------------------------------------------------------------
# Astra R1: nebi's latch reconcile after a confirmed STOP never changes the wire latch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r1_nebi_latch_reconcile_after_a_confirmed_stop_never_reaches_the_wire() -> None:
    kw: dict[str, Any] = {}
    if "robot_posture" in inspect.signature(MotionCore.__init__).parameters:  # 2307772's reconcile-grant source
        kw["robot_posture"] = lambda: (FOLDED, 0.0)
    core, link, sess = _owner(**kw)
    motion = link.client.motion
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    assert await _wait(lambda: any(not is_neutral_word(a.word) for a in sess.robot.snapshot()))
    assert await core.confirm_stop("STOP")
    t_conf = time.monotonic()
    # nebi's once-per-session reconcile on a fresh FOLDED report raises its latch and writes a frame
    motion._get_telemetry = lambda: SimpleNamespace(robot_state=FOLDED, robot_state_ts=time.monotonic())
    motion._latch_reconciled = False
    motion.send_joystick_once()
    await asyncio.sleep(0.3)
    after = _latches(sess, t_conf)
    assert after and not any(after), "the stand/fold latch changed on the wire after a confirmed STOP"
    core.close()


# ---------------------------------------------------------------------------
# Astra R2: start folded; an unsent nebi request changes nebi's store; a rebuilt endpoint never sends 0
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_unsent_request_never_reaches_a_reconnect(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from nebi.domains.motion import PostureCmd

    _persist(monkeypatch, tmp_path, True)  # the robot is folded and was last sent 1
    core, link, sess = _owner()
    motion = link.client.motion
    motion.latch_key = "rig-robot"
    assert await _wait(lambda: bool(_latches(sess)))
    assert all(_latches(sess)), _latches(sess)[:8]
    await motion._set_stand_fold_bit(False, PostureCmd.HOLD, frames=2)  # nebi requests 0; nothing grants it
    await asyncio.sleep(0.1)
    old = link.client
    t_re = time.monotonic()
    link.client, sess2 = attach(core)  # a rebuilt endpoint for the same robot (Wi-Fi handoff, reconnect flow)
    await asyncio.sleep(0.3)
    after = _latches(sess2, t_re)
    assert after and all(after), after[:12]  # never a 1 -> 0 (stand) edge nobody confirmed
    del old
    core.close()


# ---------------------------------------------------------------------------
# Fable repro A: store=1, connect, a voided stand, close + reconnect: the receiver never sees 0
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fable_a_voided_stand_then_reconnect_never_stands(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _persist(monkeypatch, tmp_path, True)
    core, link, sess = _owner()
    ep, motion = link.client.ucp, link.client.motion
    motion.latch_key = "rig-robot"
    lease = core.acquire("posture", bind_task=False)
    await _voided_stand(core, motion, lease)
    await asyncio.sleep(0.15)
    t_re = _reconnect(core, ep)
    await asyncio.sleep(0.3)
    assert not any(v == 0 for v in _latches(sess)), "the receiver saw a stand (0) nobody confirmed"
    assert _latches(sess, t_re)
    core.close()


# ---------------------------------------------------------------------------
# Fable repro B: confirmed sit, voided stand, a NEW MotionCore: no 0
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fable_b_confirmed_sit_voided_stand_new_core_never_stands(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _persist(monkeypatch, tmp_path, None)
    core, link, sess = _owner()
    motion = link.client.motion
    motion.latch_key = "rig-robot"
    lease = core.acquire("posture", bind_task=False)
    await _confirmed_sit(core, motion, lease)
    assert await _wait(lambda: link.client.ucp.wire_latch == 1)
    core.release(lease)
    await motion.stand(force=True)  # a stand request with no lease: voided
    await asyncio.sleep(0.1)
    core.close()  # the process restarts: a new MotionCore and endpoint for the same robot
    core2, link2, sess2 = _owner()
    t0 = time.monotonic()
    await asyncio.sleep(0.3)
    after = _latches(sess2, t0 - 1.0)
    assert after and all(after), after[:12]
    core2.close()


# ---------------------------------------------------------------------------
# STOP during stand / sit: the result is not ok, and the latch never changes after the confirmed STOP
# ---------------------------------------------------------------------------


def _executor(tmp_path: Any, *, state: int = FOLDED) -> tuple[Any, Any, Any]:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=True, client=None, get_latest_jpeg=lambda: None,
                           connection_gen=1, allow_blind_plaintext_motion=True)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    ex.motion_core.start()
    link.client, sess = attach(ex.motion_core, telemetry=SimpleNamespace(
        targets=[], pitch_deg=0.0, roll_deg=0.0, tracking_active=False, robot_state=state, robot_state_ts=time.monotonic()))
    return ex, link, sess


async def _stop_after_first(sess: Any, task: Any, core: MotionCore, value: int) -> float:
    assert await _wait(lambda: value in _latches(sess)), "the sequence never started on the wire"
    assert await core.confirm_stop("STOP")
    return time.monotonic()


@pytest.mark.asyncio
async def test_stop_during_stand_is_not_ok_and_keeps_the_latch(tmp_path: Any) -> None:
    ex, link, sess = _executor(tmp_path)
    core = ex.motion_core
    task = asyncio.ensure_future(ex._ensure_standing(force=True))  # latch 0: raise 1 (5 frames), then 0
    t_conf = await _stop_after_first(sess, task, core, 1)
    ok = await task
    await asyncio.sleep(0.2)
    after = _latches(sess, t_conf + 0.025)
    assert ok is False  # STOP interrupted it: not "standing"
    assert after and all(v == 1 for v in after), after[:20]  # no 1 -> 0 edge after the confirmed STOP
    core.close()


@pytest.mark.asyncio
async def test_stop_during_sit_is_not_ok(tmp_path: Any) -> None:
    ex, link, sess = _executor(tmp_path, state=BALANCING)
    core = ex.motion_core
    lease = core.acquire("posture", bind_task=False)
    task = asyncio.ensure_future(ex.sit(link.client, lease=lease))
    t_conf = await _stop_after_first(sess, task, core, 1)
    res = await task
    await asyncio.sleep(0.2)
    assert res.get("ok") is False, res
    after = _latches(sess, t_conf + 0.025)
    assert after and len(set(after)) == 1, after[:20]  # whatever was confirmed stays: no edge after STOP
    core.close()


@pytest.mark.asyncio
async def test_operator_sit_reports_not_ok_after_stop(tmp_path: Any) -> None:
    from beni_droid.trackpad import TrackpadDriveHub

    ex, link, sess = _executor(tmp_path, state=BALANCING)
    core = ex.motion_core
    runtime = SimpleNamespace(link=link, executor=ex, npc=None, config=SimpleNamespace(obstacle_stop_cm=38),
                              _manual_drive_active=False, _manual_drive_cmd=(0.0, 0.0, 0.5))
    hub = TrackpadDriveHub(runtime)
    task = asyncio.ensure_future(hub.handle_quick_action("sit"))
    await _stop_after_first(sess, task, core, 1)
    res = await task
    assert res.get("ok") is False, res
    assert core._holder is None
    core.close()


# ---------------------------------------------------------------------------
# Astra R3: failed sends do not advance the stall clock; a delivered neutral comes before motion resumes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_failing_sends_revoke_and_the_first_recovered_word_is_neutral() -> None:
    core, link, sess = _owner()
    ep = link.client.ucp
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    assert await _wait(lambda: any(not is_neutral_word(a.word) for a in sess.robot.snapshot()))
    tr = ep.inner._transport
    real = tr._sock
    errors0 = ep.send_errors
    _on_motor(core, lambda: setattr(tr, "_sock", _FailingSock(real)))
    t_fault = time.monotonic()
    await asyncio.sleep(0.15)  # ~8 ticks of ENOBUFS
    assert ep.send_errors - errors0 >= 5
    assert not lease.valid and "stall" in lease.why_invalid, lease.why_invalid
    lease2 = core.acquire("nav", bind_task=False)  # a new producer while the wire is still failing
    core.set_sticks(lease=lease2, ly=0.5)
    await asyncio.sleep(0.05)
    t_fix = time.monotonic()
    _on_motor(core, lambda: setattr(tr, "_sock", real))
    assert await _wait(lambda: len(sess.robot.snapshot(since=t_fix)) >= 3)
    first = sess.robot.snapshot(since=t_fault)[0]
    assert is_neutral_word(first.word), "the first word after the failing sends was not neutral"
    core.close()


# ---------------------------------------------------------------------------
# Astra R4: the ingress stamp is published only with a sample nebi applied
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r4_rejected_sample_leaves_the_ingress_stamp_unchanged(tmp_path: Any) -> None:
    import threading

    from nebi.transport.zenoh_bus import CATALOG

    from beni_droid.motor_link import motor_client_class

    core = MotionCore(SimpleNamespace(connected=False, client=None, connection_gen=0, is_physical=True))
    client = motor_client_class(core)(host="127.0.0.1", ucp_port=9)
    bus = client.bus
    bus._loop = asyncio.get_running_loop()
    msg = CATALOG.get_proto_class("/status/robot/status")()
    msg.data.robot_state = BALANCING
    good = msg.SerializeToString()

    async def _deliver(raw: bytes) -> None:
        client.ucp.zenoh_lags.add(time.monotonic(), 0.0)  # its tunnel frame reached the app loop promptly
        sample = SimpleNamespace(key_expr="device/status/robot/status", payload=SimpleNamespace(to_bytes=lambda: raw))
        th = threading.Thread(target=bus._on_zenoh_sample, args=(sample,))
        th.start()
        th.join()
        await asyncio.sleep(0.02)

    try:
        await _deliver(good)
        topic = "/status/robot/status"
        stamp, ts = client.observation_ingress[topic], client.telemetry.topic_ts[topic]
        await asyncio.sleep(0.3)
        await _deliver(b"\xff\xfe not a protobuf")  # rejected by nebi's decode
        assert client.telemetry.topic_ts[topic] == ts
        assert client.observation_ingress[topic] == stamp, "a rejected sample refreshed the observation age"
        assert client.observation_age(topic) >= 0.3
    finally:
        core.close()


# ---------------------------------------------------------------------------
# The new API: sequences on the wire, posture HOLD while folding, refusals
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stand_and_sit_sequences_on_the_wire() -> None:
    from beni_droid.motion_core import LATCH_FRAMES, STAND_RAISE_FRAMES

    core, link, sess = _owner(physical=True)
    assert core.set_gear("standard", conn_gen=link.connection_gen) == 1  # bits 54-55 = 1 (STANDARD) by default
    lease = core.acquire("posture", bind_task=False)
    t0 = time.monotonic()
    res = await core.sit(lease)
    assert res.ok and res.latch == 1, res
    await asyncio.sleep(0.1)
    folding = [a.word for a in sess.robot.snapshot(since=t0) if _latch(a.word)]
    assert len(folding) >= LATCH_FRAMES
    assert all(((w >> 54) & 0x3) == 0 for w in folding)  # posture HOLD with the fold latch, never STAND/FOLD
    res = await core.stand(lease)  # from latch 1: straight 1 -> 0
    assert res.ok and res.latch == 0, res
    core._confirmed_latches.clear()
    t1 = time.monotonic()
    res = await core.stand(lease)  # from latch 0: 1 x STAND_RAISE_FRAMES, then 0
    assert res.ok, res
    seq = [_latch(a.word) for a in sess.robot.snapshot(since=t1)]
    up = seq.index(1)
    down = seq.index(0, up)
    assert down - up >= STAND_RAISE_FRAMES and not any(seq[down:])
    core.release(lease)
    res = await core.stand(lease)
    assert not res.ok and res.outcome == "refused"
    core.close()


@pytest.mark.asyncio
async def test_nebi_never_contributes_bit_59() -> None:
    core, link, sess = _owner(physical=False)
    motion = link.client.motion
    t0 = time.monotonic()
    await motion.sit(force=True)
    await motion.stand(force=True)
    await asyncio.sleep(0.2)
    assert not any(_latches(sess, t0))
    assert link.client.ucp.wire_latch == 0
    core.close()


def test_link_without_endpoint_refuses_posture() -> None:
    core = MotionCore(Link(physical=True), stop_gen=lambda: 0)
    try:
        lease = core.acquire("posture", bind_task=False)
        res = asyncio.run(core.sit(lease))
        assert not res.ok and res.outcome == "refused", res
    finally:
        core.close()


def test_approach_crawls_at_nebis_distance_floor() -> None:
    """nebi's distance_m never reads below 0.6 m: a reading at that floor may be much closer, so crawl (<= 0.08 m/s);
    the box-height stop still applies."""
    from beni_droid.approach import APPROACH_STOP_M, CRAWL_MPS, approach_command, approach_range_m

    near = SimpleNamespace(distance_m=0.6, cx=0.5, height=0.5)
    v, _, rng = approach_command(near)
    assert v <= CRAWL_MPS and rng is not None and rng <= 0.5, (v, rng)
    assert approach_command(SimpleNamespace(distance_m=0.6, cx=0.5, height=0.96))[0] == 0.0  # box fills the frame: stop
    assert approach_range_m(SimpleNamespace(distance_m=0.6, cx=0.5, height=0.96)) == APPROACH_STOP_M
    assert approach_command(SimpleNamespace(distance_m=1.2, cx=0.5, height=0.5))[0] > CRAWL_MPS  # far: unchanged


def test_service_start_sets_the_motor_gil_switch_interval() -> None:
    import sys

    from beni_droid.app import DroidRuntime
    from beni_droid.motion_core import MOTOR_SWITCH_INTERVAL_S, prefer_motor_latency

    assert "prefer_motor_latency()" in inspect.getsource(DroidRuntime.startup)
    before = sys.getswitchinterval()
    try:
        prefer_motor_latency()
        assert abs(sys.getswitchinterval() - MOTOR_SWITCH_INTERVAL_S) < 1e-6
    finally:
        sys.setswitchinterval(before)
