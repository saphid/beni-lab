"""Regression tests for review round 3 (Astra on 6e7070b). Each one fails on 6e7070b. All run on the loopback rig:
nebi's real `UcpClient` on MotionCore's motor loop against nebi's real `UcpServer` (tests/ucp_rig.py, fake_ucp.attach).
"""

from __future__ import annotations

import asyncio
import errno
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import attach
from nebi.transport.ucp_codec import UCP_CH_CONTROL, UCP_CH_ZENOH, decode_ucp_datagram
from nebi.types import JoystickState
from ucp_rig import Link, is_neutral_word

from beni_droid.motion_core import MotionCore


def _on_motor(core: MotionCore, fn: Any) -> Any:
    async def _run() -> Any:
        r = fn()
        return await r if asyncio.iscoroutine(r) else r

    return asyncio.run_coroutine_threadsafe(_run(), core.motor_loop()).result(5)


def _record_ch0(ep: Any) -> list[tuple[float, int, int]]:
    """(monotonic, sn, word) of every channel-0 joystick datagram the endpoint sends (ticks AND ACK/heartbeat echoes)."""
    out: list[tuple[float, int, int]] = []
    sess = ep.inner.session
    orig = sess._send_datagram

    def _rec(data: bytes) -> None:
        if not data.startswith(b"ucp:"):
            for s in decode_ucp_datagram(data):
                if s.channel == UCP_CH_CONTROL and not s.reliable and len(s.payload) == 8:
                    out.append((time.monotonic(), s.sn, struct.unpack("<Q", s.payload)[0]))
        orig(data)

    sess._send_datagram = _rec
    return out


def _owner(physical: bool = True, **kw: Any) -> tuple[MotionCore, Any, Any]:
    link = Link(physical=physical)
    core = MotionCore(link, stop_gen=lambda: 0, **kw)
    core.start()
    link.client, sess = attach(core)
    return core, link, sess


async def _wait(pred: Any, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        await asyncio.sleep(0.003)
    return bool(pred())


# ---------------------------------------------------------------------------
# 1. a socket send error is never a confirmed neutral
# ---------------------------------------------------------------------------


class _FailingSock:
    """The endpoint's real UDP socket, except every send fails with ENOBUFS (asyncio reports it to error_received
    and leaves its write buffer empty)."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def send(self, *_a: Any) -> int:
        raise OSError(errno.ENOBUFS, "No buffer space available")

    sendto = send

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@pytest.mark.asyncio
async def test_1_enobufs_is_not_a_confirmed_stop() -> None:
    core, link, sess = _owner()
    ep = link.client.ucp
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    assert await _wait(lambda: any(not is_neutral_word(a.word) for a in sess.robot.snapshot()))
    tr = ep.inner._transport
    real = tr._sock
    _on_motor(core, lambda: setattr(tr, "_sock", _FailingSock(real)))
    t_fault = time.monotonic()
    assert await core.confirm_stop("STOP", timeout=0.15) is False  # 0 datagrams left: nothing is confirmed
    assert not core.neutral_confirmed()
    assert not any(is_neutral_word(a.word) for a in sess.robot.snapshot(since=t_fault + 0.005))
    _on_motor(core, lambda: setattr(tr, "_sock", real))
    assert await _wait(core.neutral_confirmed)  # the next tick that really leaves the socket confirms
    assert await _wait(lambda: any(is_neutral_word(a.word) for a in sess.robot.snapshot(since=t_fault)))
    core.close()


# ---------------------------------------------------------------------------
# 2. closing/reconnecting the endpoint revokes leases bound to it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_2_endpoint_close_and_reconnect_never_resumes_the_old_lease() -> None:
    core, link, sess = _owner()
    ep = link.client.ucp
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    assert await _wait(lambda: any(not is_neutral_word(a.word) for a in sess.robot.snapshot()))
    _on_motor(core, ep._close_on_motor)
    _on_motor(core, lambda: ep._connect_on_motor(2.0, 3, False))  # same facade, new session, no new command
    t_re = time.monotonic()
    await asyncio.sleep(0.2)
    after = sess.robot.snapshot(since=t_re)
    assert after and all(is_neutral_word(a.word) for a in after), [round(a.state.ly, 2) for a in after][:10]
    assert not lease.valid and "endpoint" in lease.why_invalid
    core.close()


# ---------------------------------------------------------------------------
# 3. a motor stall is checked before EVERY dispatch (early ticks and ACK echoes too)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_3_after_a_motor_stall_nothing_moving_goes_out() -> None:
    core, link, sess = _owner()
    ep = link.client.ucp
    sent = _record_ch0(ep)
    sess.robot.flood(2000.0)  # reliable segments queue up during the stall: their ACKs echo the session word
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    assert await _wait(lambda: any(not is_neutral_word(w) for _, _, w in sent))
    marks: dict[str, float] = {}

    def _block() -> None:
        marks["start"] = time.monotonic()
        time.sleep(0.15)
        marks["end"] = time.monotonic()

    core.motor_loop().call_soon_threadsafe(_block)
    await asyncio.sleep(0.03)
    core.set_sticks(lease=lease, ly=0.5)  # queues an early tick behind the stall (command still inside the deadman)
    await asyncio.sleep(0.25)
    late = [(t - marks["end"], w) for t, _, w in sent if t > marks["end"] and not is_neutral_word(w)]
    assert not late, [(round(dt * 1000, 1), JoystickState.unpack_wire(w).ly) for dt, w in late[:5]]
    assert not lease.valid and "stall" in lease.why_invalid
    assert core.stats.summary()["stalls"] >= 1
    sess.robot.stop_flood()
    core.close()


# ---------------------------------------------------------------------------
# 4. stand/fold edges are fenced by STOP; folding never carries posture STAND
# ---------------------------------------------------------------------------


def _latch(word: int) -> int:
    return (int(word) >> 59) & 1


def _posture_bits(word: int) -> int:
    return (int(word) >> 54) & 0x3


@pytest.mark.asyncio
async def test_4a_stop_during_stand_discards_the_rest_of_the_sequence() -> None:
    core, link, sess = _owner()
    lease = core.acquire("posture", bind_task=False)
    task = asyncio.ensure_future(core.stand(lease))  # latch 0: 1 (5 frames) then 1 -> 0 = stand up
    assert await _wait(lambda: any(_latch(a.word) for a in sess.robot.snapshot()))
    assert await core.confirm_stop("STOP")  # STOP lands mid-sequence
    t_conf = time.monotonic()
    res = await task
    assert not res.ok and res.outcome == "interrupted" and res.latch == 1, res
    await asyncio.sleep(0.3)
    after = [_latch(a.word) for a in sess.robot.snapshot(since=t_conf + 0.025)]
    assert after and all(v == 1 for v in after), after[:20]  # last transmitted latch kept: no 1 -> 0 edge after STOP
    core.close()


@pytest.mark.asyncio
async def test_4b_nebi_stand_request_never_reaches_the_wire() -> None:
    core, link, sess = _owner()
    motion = link.client.motion
    motion.joystick.stand_up_fold = False
    t0 = time.monotonic()
    await motion.stand(force=True)  # nebi called directly: nebi never contributes bit 59
    await asyncio.sleep(0.2)
    assert not any(_latch(a.word) for a in sess.robot.snapshot(since=t0))
    core.close()


@pytest.mark.asyncio
async def test_4c_sit_with_physical_gear_defaults_sends_posture_hold_with_the_fold_latch() -> None:
    core, link, sess = _owner(physical=True)
    assert core.set_gear("standard", conn_gen=link.connection_gen) == 1  # bits 54-55 = 1 (STANDARD) by default
    lease = core.acquire("posture", bind_task=False)
    t0 = time.monotonic()
    assert (await core.sit(lease)).ok
    await asyncio.sleep(0.15)
    folding = [a.word for a in sess.robot.snapshot(since=t0) if _latch(a.word)]
    assert folding, "the fold latch never reached the wire"
    assert all(_posture_bits(w) == 0 for w in folding), sorted({_posture_bits(w) for w in folding})
    core.close()


@pytest.mark.asyncio
async def test_4d_stand_under_a_valid_lease_still_stands() -> None:
    core, link, sess = _owner()
    lease = core.acquire("posture", bind_task=False)
    t0 = time.monotonic()
    assert (await core.stand(lease)).ok
    await asyncio.sleep(0.15)
    latches = [_latch(a.word) for a in sess.robot.snapshot(since=t0)]
    up = latches.index(1)
    assert 0 in latches[up:]  # the 1 -> 0 stand edge went out
    core.close()


# ---------------------------------------------------------------------------
# 5. observation age counts the time data waited for a blocked app loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_5_data_queued_behind_a_blocked_app_loop_is_not_fresh(tmp_path: Any) -> None:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    tel = SimpleNamespace(pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.0, obstacle_cm=0, pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0,
                          session_odom_m=0.0, robot_state=3, robot_state_ts=time.monotonic(), targets=[], tracking_active=False,
                          charging=False, topic_ts={})
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=None, get_latest_jpeg=lambda: None,
                           connection_gen=1)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    core = ex.motion_core
    core.start()
    seen: list[float] = []
    from beni_droid.motor_link import ThreadedUcpClient
    from ucp_rig import Robot

    robot = Robot()
    ep = ThreadedUcpClient(core, "127.0.0.1", robot.port, on_zenoh_frame=lambda _raw: seen.append(time.monotonic()))
    await ep.connect(timeout=2.0)
    link.client = SimpleNamespace(telemetry=tel, motion=SimpleNamespace(), ucp=ep)
    try:
        assert ex._motion_telemetry_problem() == ""

        def _send() -> None:
            robot.server.session.send_reliable(UCP_CH_ZENOH, b"\xa6" + b"t" * 40)  # a telemetry-carrying tunnel frame

        robot.loop.call_soon_threadsafe(_send)
        time.sleep(0.76)  # noqa: ASYNC251 -- the app loop is blocked; the frame waits in its queue
        await asyncio.sleep(0.02)
        assert seen  # delivered now, 760 ms after it arrived on the motor loop
        now = time.monotonic()
        tel.robot_state_ts = now  # what nebi's decoder stamps when it finally processes it
        tel.topic_ts["/data/tracking/target_data"] = now
        assert ex._motion_telemetry_problem() != ""  # odometry admission sees the real observation age
        assert ex._motion_targets_age() >= 0.7  # and so does the come-here target age
    finally:
        await ep.close()
        core.close()
        robot.close()


# ---------------------------------------------------------------------------
# 6. simulator strafe: the fence checks the side it actually travels to; the cap is on the vector
# ---------------------------------------------------------------------------


class _Sink:
    def write(self, frame: Any, **_kw: Any) -> dict[str, Any]:
        return {"t": frame.t, "delivered": True, "seq": frame.seq}


def _sim_core(fence: Any) -> MotionCore:
    link = SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=False, active_flow="simulator")
    return MotionCore(link, sink=_Sink(), is_physical=lambda: False, pose=lambda: (0.0, 0.0, 0.0, True, "lounge"),
                      geofence=fence, geofence_enabled=lambda: True)


@pytest.mark.parametrize("wall_side", [+1.0, -1.0])
def test_6_sim_strafe_fence_checks_the_side_it_travels_to(wall_side: float) -> None:
    # +lx strafes toward +y at yaw 0 (nebi's simulator); the wall is on `wall_side`
    core = _sim_core(lambda x, y, room: (y * wall_side < 0.2, f"wall at {wall_side:+.0f} y"))
    manual = core.acquire("manual", bind_task=False)
    core.set_sticks(lease=manual, lx=0.4 * wall_side)  # toward the wall
    f = core.step()
    assert f.lx == 0.0 and any("geofence" in c for c in f.clamps)
    core.set_sticks(lease=manual, lx=-0.4 * wall_side)  # away from it
    assert core.step().lx * -wall_side > 0.0
    core.close()


def test_6_sim_translation_vector_is_capped() -> None:
    core = _sim_core(lambda x, y, room: (True, ""))
    manual = core.acquire("manual", bind_task=False)
    core.set_sticks(lease=manual, ly=0.3, lx=0.3)
    f = core.step()
    plant = core.current_plant()
    speed = (plant.predict_v(f.ly) ** 2 + plant.predict_v(f.lx) ** 2) ** 0.5
    assert speed <= core.speed_cap_mps + 1e-6, speed
    assert f.ly > 0.0 and f.lx > 0.0 and f.ly == pytest.approx(f.lx)  # direction kept
    core.close()


# ---------------------------------------------------------------------------
# 7. the wire gate cannot pass when nothing moved
# ---------------------------------------------------------------------------


def test_7_wire_gate_fails_when_every_drive_is_forced_neutral() -> None:
    from test_motor_wire import WireGateError, check_wire_gate, run_wire_trials

    from beni_droid import motion_core as mc

    orig = mc.NebiSink.compose

    def _neutral(ep: Any, frame: Any, **kw: Any) -> int:
        from dataclasses import replace

        return orig(ep, replace(frame, ly=0.0, lx=0.0, rx=0.0, ry=0.0, roll=0.0), **kw)

    mc.NebiSink.compose = staticmethod(_neutral)  # type: ignore[method-assign]
    try:
        report = run_wire_trials(phases=40, block_app_loop=False)
    finally:
        mc.NebiSink.compose = staticmethod(orig)  # type: ignore[method-assign]
    with pytest.raises(WireGateError, match="moving"):
        check_wire_gate(report)
    assert threading.active_count() >= 1
