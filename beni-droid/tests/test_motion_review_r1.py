"""Regression tests for review round 1 (Astra on cbb1a45). Each one failed on cbb1a45.

The transport tests use a real nebi client stack (tests/fake_ucp.py): nebi's `MotionController` plus nebi's real
`UcpClient` on MotionCore's motor loop, talking to nebi's `UcpServer` over loopback; every word the tick put on the
wire is recorded with the thread that sent it.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import WireRecorder, attach
from nebi.types import RobotPostureState

from beni_droid import motion_core as mc
from beni_droid.motion_core import MotionCore


def _person(cx: float | None, d: float, tid: int = 7) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, cy=0.5, distance_m=d, target_id=tid, width=0.3, height=0.5)


class Link:
    def __init__(self, client: Any) -> None:
        self.client = client
        self.connected = True
        self.is_physical = True
        self.connection_gen = 1


def _owner_core(**kw: Any) -> tuple[MotionCore, Link, WireRecorder, dict[str, Any]]:
    state: dict[str, Any] = {"targets": [], "stop": 0}
    link = Link(None)
    core = MotionCore(link, targets=lambda: state["targets"], stop_gen=lambda: state["stop"], **kw)
    core.start()
    link.client, sess = attach(core)
    return core, link, sess, state


# ---------------------------------------------------------------------------
# R1 / R2: one transport owner, confirmed neutral, fenced dispatch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r1_stop_neutral_reaches_the_wire_while_the_event_loop_is_blocked() -> None:
    core, link, sess, _ = _owner_core()
    await link.client.motion.start_joystick_stream()  # nebi's own 50 Hz stream, as AsyncNebiClient starts it
    lease = core.acquire("nav", bind_task=False)
    for _ in range(15):
        core.set_target(0.3, 0.0, lease=lease)
        await asyncio.sleep(0.02)
    assert abs(sess.last().ly) > 0.05
    t0 = time.monotonic()
    core.revoke_all("STOP")
    time.sleep(1.0)  # noqa: ASYNC251 -- the asyncio loop is blocked right after the STOP
    after = sess.frames(since=t0)
    neutral_at = next((t for t, st, _ in after if abs(st.ly) < 1e-3 and abs(st.lx) < 1e-3 and abs(st.rx) < 1e-3), None)
    assert neutral_at is not None and neutral_at - t0 < 0.1, "STOP neutral did not reach the wire within 100 ms"
    late = [st for t, st, _ in after if t > neutral_at]
    assert len(late) >= 30 and all(abs(st.ly) < 1e-3 for st in late)  # re-sent every tick, never motion again
    assert core.neutral_confirmed()
    await link.client.motion.stop_joystick_stream()
    core.close()


@pytest.mark.asyncio
async def test_r1_stop_waits_for_transport_confirmation_and_retries() -> None:
    core, _, sess, _ = _owner_core()
    lease = core.acquire("nav", bind_task=False)
    core.set_target(0.3, 0.0, lease=lease)
    assert core.wait_ticks(5, timeout=1.0)
    sess.down = True
    assert core.stop_now("STOP", timeout=0.15) is False  # nothing confirmed while the transport fails
    assert not core.neutral_confirmed()
    sess.down = False
    assert core.wait_ticks(3, timeout=1.0)
    assert core.neutral_confirmed() and abs(sess.last().ly) < 1e-3
    core.close()


@pytest.mark.asyncio
async def test_r2_only_the_motion_thread_sends_and_nebi_never_contributes_motion() -> None:
    core, link, sess, _ = _owner_core()
    motion = link.client.motion
    await motion.start_joystick_stream()  # nebi's own 50 Hz stream keeps running: it only feeds level bits now
    lease = core.acquire("nav", bind_task=False)
    core.set_target(0.2, 0.0, lease=lease)
    await asyncio.sleep(0.1)
    motion.joystick.ly = -0.9  # someone writes nebi's joystick directly (nebi's own sticks)
    motion.joystick.jump_trigger = True
    t0 = time.monotonic()
    for _ in range(25):
        core.set_target(0.2, 0.0, lease=lease)
        await asyncio.sleep(0.02)
    frames = sess.frames(since=t0)
    senders = {th for _, _, th in frames}
    assert senders == {core.motor_ident} and threading.get_ident() not in senders  # the event loop never sends
    assert all(st.ly >= 0.0 and not st.jump_trigger for _, st, _ in frames)  # nebi's sticks/triggers never reach the wire
    assert link.client.ucp.foreign_sends == 0
    arrivals = sess.robot.snapshot(since=t0)
    assert arrivals and all(a.state.ly >= 0.0 and not a.state.jump_trigger for a in arrivals)  # nor do ACK/heartbeat echoes
    await motion.stop_joystick_stream()
    core.close()


@pytest.mark.asyncio
async def test_r2_client_replaced_before_send_never_gets_the_old_command() -> None:
    class SwappingLink(Link):
        """The connection is replaced at the moment the next frame reads `link.client`."""

        def __init__(self) -> None:
            super().__init__(None)
            self.armed = False
            self.next: Any = None

        @property
        def client(self) -> Any:  # type: ignore[override]
            if self.armed:
                self.armed = False
                self._c = self.next
                self.connection_gen += 1
            return self._c

        @client.setter
        def client(self, c: Any) -> None:
            self._c = c

    link = SwappingLink()
    core = MotionCore(link)
    core.start()
    old_client, old_sess = attach(core)
    new_client, new_sess = attach(core)
    link.client = old_client
    link.next = new_client
    lease = core.acquire("nav", bind_task=False)
    for _ in range(10):
        core.set_target(0.3, 0.0, lease=lease)
        core.step()
    assert abs(old_sess.last().ly) > 0.05
    link.armed = True
    for _ in range(5):
        core.set_target(0.3, 0.0, lease=lease)
        core.step()
    assert new_sess.words, "the new connection got no frame"
    assert all(abs(st.ly) < 1e-3 for _, st, _ in new_sess.frames())  # never the old lease's motion
    assert not lease.valid
    core.close()


def test_r2_dispatch_fence_between_compute_and_send() -> None:
    core, link, sess, _ = _owner_core()
    lease = core.acquire("nav", bind_task=False)
    for _ in range(10):
        core.set_target(0.3, 0.0, lease=lease)
        core.step()
    new_client, new_sess = attach(core)

    def swap(_core: MotionCore) -> None:
        link.client = new_client  # the loop replaces the connection after the frame was computed
        link.connection_gen += 1
        _core._pre_dispatch = None

    seen: list[Any] = []
    core.on_frame = lambda fr, _rec: seen.append(fr)
    core._pre_dispatch = swap
    core.set_target(0.3, 0.0, lease=lease)
    f = core.step()  # this step, or the motor loop's own tick just before it, hits the fence
    assert f.is_neutral and any("fence" in c for fr in seen for c in fr.clamps)
    assert abs(sess.last().ly) < 1e-3  # the old connection got the fenced neutral
    assert not new_sess.words or all(abs(st.ly) < 1e-3 for _, st, _ in new_sess.frames())
    assert not lease.valid


# ---------------------------------------------------------------------------
# R3: the veto applies to the outgoing translation
# ---------------------------------------------------------------------------


def test_r3_reversal_through_a_person_never_emits_forward() -> None:
    t = 1000.0
    core, link, sess, st = _owner_core(clock=lambda: t)
    link.is_physical, link.active_flow = False, "simulator"  # short plant latency: the slew really crosses zero
    lease = core.acquire("nav", bind_task=False)
    for _ in range(40):  # cruise forward at 0.4 m/s on a clear path
        t += 0.02
        assert core.set_target(0.4, 0.0, lease=lease)
        core.step()
    # The recorder appends after the socket send. Change the scene between ticks so an in-flight cruise
    # frame cannot land in the reversal trace.
    with core._lock:
        assert core.last_frame.ly > 0.0
        n0 = len(sess.words)
        st["targets"] = [_person(0.5, 2.0)]
    for _ in range(30):
        t += 0.02
        assert core.set_target(-0.4, 0.0, lease=lease)
        core.step()
    reversal = sess.frames()[n0:]
    assert all(fr.ly <= 0.0 for _, fr, _ in reversal), "a forward stick went out with a person ahead"
    assert any(fr.ly < 0.0 for _, fr, _ in reversal), "the robot never backed away"


def test_r3_tiny_raw_translation_is_vetoed_too() -> None:
    core, _, sess, st = _owner_core()
    st["targets"] = [_person(0.5, 2.0)]
    lease = core.acquire("drive", bind_task=False)
    core.set_sticks(lease=lease, ly=0.04)
    f = core.step()
    assert f.ly == 0.0 and abs(sess.last().ly) < 1e-3


# ---------------------------------------------------------------------------
# R4: arbitration instead of global revocation; linger enforced centrally
# ---------------------------------------------------------------------------


def _executor(tmp_path: Path, **tel_over: Any) -> Any:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    tel = SimpleNamespace(pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.0, obstacle_cm=0, pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0,
                          session_odom_m=0.0, robot_state=int(RobotPostureState.BALANCING), robot_state_ts=time.monotonic(),
                          targets=[], tracking_active=False, charging=False)
    tel.__dict__.update(tel_over)
    writes: list[dict[str, float]] = []
    motion = SimpleNamespace(set_axes=lambda **kw: writes.append(kw) or 1, neutral=lambda: writes.append({"neutral": 1.0}) or 1)
    client = SimpleNamespace(telemetry=tel, motion=motion)
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None,
                           connection_gen=1)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    ex._test_writes = writes
    return ex


@pytest.mark.asyncio
async def test_r4_autonomous_launch_never_revokes_manual_or_plant(tmp_path: Path) -> None:
    ex = _executor(tmp_path)
    manual = ex.manual_lease()
    ran: list[str] = []

    async def _fn() -> str:
        ran.append("x")
        return "ok"

    res = await ex.run_exclusive_motion("drive:test", _fn)
    assert res.get("refused") and manual.valid and not ran
    ex.manual_release()
    res = await ex.run_exclusive_motion("drive:test", _fn)  # 2 s linger after manual drive
    assert "manual drive within" in str(res.get("refused")) and not ran
    ex.motion_core._linger_until = 0.0

    plant_started = asyncio.Event()

    # Like robot_link on a physical connect: MotionCore's own gear/nav bits (a physical plant lease needs them).
    assert ex.motion_core.set_gear("standard", conn_gen=1) is not None and ex.motion_core.set_nav_flag(1, conn_gen=1) is not None

    async def _plant() -> None:
        ex.motion_core.acquire("plant", label="plant:sysid")
        plant_started.set()
        await asyncio.sleep(5.0)

    task = asyncio.create_task(ex.run_exclusive_motion("plant:sysid", _plant))
    await asyncio.wait_for(plant_started.wait(), 2.0)
    plant = ex.motion_core._holder
    res = await ex.run_exclusive_motion("drive:test", _fn)
    assert res.get("refused") and plant.valid and not task.done() and not ran
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def test_r4_any_owner_waits_out_the_manual_linger() -> None:
    core = MotionCore(SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=True))
    m = core.acquire("manual", bind_task=False, linger_s=2.0)
    core.release(m)
    with pytest.raises(mc.LeaseDenied, match="manual drive within"):
        core.acquire("nav", bind_task=False)  # plain acquisition, no respect_linger flag


@pytest.mark.asyncio
async def test_r4_revoked_operation_cannot_reacquire_mid_move(tmp_path: Path) -> None:
    ex = _executor(tmp_path)
    assert ex.drive_target(0.2, 0.0)
    await ex.preempt_stop(estop=False, beep=False)  # STOP while this operation is mid-move
    assert ex.drive_target(0.2, 0.0) is False  # it must not grab a fresh lease and keep driving
    assert ex.drive_sticks(ly=0.3) is False
    assert ex.motion_core._holder is None


# ---------------------------------------------------------------------------
# R5: firmware follow is disabled
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r5_follow_is_refused_and_never_starts_firmware_follow(tmp_path: Path) -> None:
    ex = _executor(tmp_path, targets=[_person(0.5, 2.0)])
    calls: list[str] = []

    async def _rec(*_a: Any, **_k: Any) -> None:
        calls.append("tracking")

    ex.link.client.tracking = SimpleNamespace(set_follow_mode=_rec, lock_target=_rec, switch_target_type=_rec)
    events: list[dict[str, Any]] = []

    async def _ev(e: dict[str, Any]) -> None:
        events.append(e)

    ex._on_event = _ev
    await ex._start_follow({"mode": "trail"})
    assert not calls and not ex._tracking_active
    assert any(e.get("reason") == "follow_disabled" for e in events)


# ---------------------------------------------------------------------------
# R6: stunt pulses are built and sent by the motion thread only
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r6_pulse_frames_carry_no_motion_and_follow_a_confirmed_neutral() -> None:
    core, _, sess, _ = _owner_core()
    lease = core.acquire("stunt", bind_task=False)
    for _ in range(10):  # moving right before the stunt
        core.set_sticks(lease=lease, ly=0.3, turn=0.4)
        await asyncio.sleep(0.02)
    t0 = time.monotonic()
    assert await core.stunt(lease, "jump")
    frames = sess.frames(since=t0)
    fired = [st for _, st, _ in frames if st.jump_trigger]
    assert len(fired) == 10
    assert all(st.ly == 0.0 and st.lx == 0.0 and st.rx == 0.0 for st in fired)
    first_fire = next(i for i, (_, st, _) in enumerate(frames) if st.jump_trigger)
    assert first_fire >= 1 and frames[first_fire - 1][1].ly == 0.0 and not frames[first_fire - 1][1].jump_trigger
    core.close()


@pytest.mark.asyncio
async def test_r6_stop_cancels_the_rest_of_a_pulse() -> None:
    core, link, sess, _ = _owner_core()
    lease = core.acquire("stunt", bind_task=False)
    task = asyncio.create_task(core.stunt(lease, "flip", direction=2))
    while not any(st.stunt for _, st, _ in sess.frames()):
        await asyncio.sleep(0.005)
    core.revoke_all("STOP")
    t_stop = time.monotonic()
    assert await task is False
    await asyncio.sleep(0.15)
    assert not any(st.stunt for t, st, _ in sess.frames() if t > t_stop + 0.025)
    assert not any(a.state.stunt for a in sess.robot.snapshot(since=t_stop + 0.025))  # nor any echo of it
    core.close()


@pytest.mark.asyncio
async def test_r6_long_jump_needs_a_clear_travel_cone_and_geofence() -> None:
    core, _, sess, st = _owner_core()
    lease = core.acquire("stunt", bind_task=False)
    st["targets"] = [_person(0.5, 2.5)]
    assert await core.stunt(lease, "jump", long_jump=True) is False and "people" in core.last_refusal
    assert not any(fr.jump_trigger for _, fr, _ in sess.frames())
    st["targets"] = []
    core._geofence_enabled = lambda: True  # fence on, no pose: a forward long jump fails closed
    assert await core.stunt(lease, "jump", long_jump=True) is False and "geofence" in core.last_refusal
    core.close()


# ---------------------------------------------------------------------------
# R7 / R8: distance moves need live telemetry and never infer travel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ts", [None, 0.0, float("nan"), -5.0, "old"])
async def test_r7_distance_move_refuses_without_a_fresh_finite_timestamp(tmp_path: Path, ts: Any) -> None:
    ex = _executor(tmp_path)
    tel = ex.link.client.telemetry
    if ts == "old":
        tel.robot_state_ts = time.monotonic() - 5.0
    elif ts is None:
        del tel.robot_state_ts
    else:
        tel.robot_state_ts = ts
    events: list[dict[str, Any]] = []

    async def _ev(e: dict[str, Any]) -> None:
        events.append(e)

    ex._on_event = _ev
    await ex._drive_move({"direction": "forward", "distance_m": 1.0, "speed": 0.5})
    assert ex.motion_core.flush()
    assert not any(abs(w.get("ly", 0.0)) > 1e-3 for w in ex._test_writes)
    assert any(e.get("reason") == "telemetry_stale" for e in events)


@pytest.mark.asyncio
async def test_r8_vetoed_move_is_blocked_and_never_dead_reckoned(tmp_path: Path) -> None:
    from beni_droid.config import DroidConfig
    from beni_droid.world_model import RoomWorldModel

    ex = _executor(tmp_path, targets=[_person(0.5, 2.0)])
    wm = RoomWorldModel(DroidConfig(data_dir=tmp_path), scans_root=tmp_path / "no_scans")
    outcomes: list[str] = []
    wm.record_traversability_outcome = lambda *_a, **k: outcomes.append(k.get("outcome"))  # type: ignore[method-assign]
    ex.world_model = wm
    pose0 = (wm.pose_x_m, wm.pose_y_m)
    events: list[dict[str, Any]] = []

    async def _ev(e: dict[str, Any]) -> None:
        events.append(e)

    ex._on_event = _ev

    async def _fresh() -> None:
        while True:
            ex.link.client.telemetry.robot_state_ts = time.monotonic()
            await asyncio.sleep(0.05)

    keep = asyncio.create_task(_fresh())
    try:
        await ex._drive_move({"direction": "forward", "duration_s": 1.0, "speed": 0.6})
    finally:
        keep.cancel()
    assert (wm.pose_x_m, wm.pose_y_m) == pose0
    assert "cleared" not in outcomes
    assert any(e.get("type") == "action_blocked" and "people" in str(e.get("detail")) for e in events)


# ---------------------------------------------------------------------------
# R9: gear/nav bits need the current lease
# ---------------------------------------------------------------------------


def test_r9_gear_changes_need_the_lease_and_restores_never_clobber_a_new_owner() -> None:
    from nebi.types import PostureCmd

    core, _, _, _ = _owner_core()
    assert core.set_gear("soft") is None and core.set_nav_flag("off") is None  # no lease, no change
    nav = core.acquire("nav", bind_task=False)
    tok = core.set_gear("soft", lease=nav)
    assert tok == 0 and tok.owner == "nav"
    manual = core.acquire("manual", bind_task=False)  # takes over
    assert core.set_gear("standard", lease=nav) is None  # the revoked navigator's finally
    assert core.restore_bits(tok) is False  # someone else holds motion now
    assert core.gear_bits == {"posture": PostureCmd.HOLD}
    core.release(manual)
    core._linger_until = 0.0
    other = core.acquire("drive", bind_task=False)
    assert core.set_gear("standard", lease=other) == 1
    core.release(other)
    assert core.restore_bits(tok) is False  # bits changed since nav's own change
    assert core.set_gear("standard", conn_gen=99) is None  # startup defaults only on the same connection


@pytest.mark.asyncio
async def test_r9_plant_probe_fields_ride_single_frames_and_never_change_the_base() -> None:
    from nebi.types import RobotPostureState, SpeedGear

    core, link, sess, _ = _owner_core(is_physical=lambda: False)  # the gear probe is simulator-only
    link.client.telemetry.robot_state = int(RobotPostureState.BALANCING)  # gear-probe fields need a BALANCING robot
    joy = link.client.motion.joystick
    base = (joy.posture, joy.speed_gear)
    lease = core.acquire("plant", bind_task=False)
    pre = (await core.submit_sticks(lease=lease)) and sess.last()
    rec = await core.submit_sticks(lease=lease, gear_field=("bits56_57", 0))
    assert rec["delivered"]
    assert (joy.posture, joy.speed_gear) == base  # nebi's joystick (the base) untouched
    assert sess.last().speed_gear == SpeedGear.SOFT  # the probe value went out on the frame
    core.release(lease)
    assert core.wait_ticks(3, timeout=1.0)
    assert sess.last().speed_gear == pre.speed_gear and sess.last().posture == pre.posture
    core.close()


# ---------------------------------------------------------------------------
# R10: trackpad finger lift ends manual drive
# ---------------------------------------------------------------------------


def test_r10_trackpad_release_ends_the_manual_lease_and_linger_then_lets_autonomy_back(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from beni_droid.trackpad import register_trackpad_routes

    ex = _executor(tmp_path)
    ex.link.status = lambda: {"connected": True, "physical": True, "flow": "softap"}
    ex.link.telemetry_summary = lambda: {"connected": True, "posture": "BALANCING", "battery_soc": 80, "rtt_ms": 2.4}
    runtime = SimpleNamespace(link=ex.link, executor=ex, config=SimpleNamespace(obstacle_stop_cm=38), npc=None,
                              _last_clearance=SimpleNamespace(blocked_front=False, to_dict=dict),
                              _manual_drive_active=False, _manual_drive_ts=0.0)
    app = FastAPI()
    register_trackpad_routes(app, runtime)
    with TestClient(app) as tc, tc.websocket_connect("/ws/trackpad?role=browser") as ws:
        ws.receive_json()
        ws.send_json({"t": "d", "x": 0.0, "y": 0.8, "mode": "tether"})
        ws.receive_json()
        assert ex.motion_core._holder is not None and ex.motion_core._holder.owner == "manual"
        ws.send_json({"t": "d", "x": 0.0, "y": 0.0, "mode": "tether"})  # finger lifted (centred frame)
        ws.receive_json()
        assert ex.motion_core._holder is None
        assert ex._manual_lease is None
        assert "manual drive within" in ex.motion_core.arbitration_refusal("nav")
        ex.motion_core._linger_until = time.monotonic() - 0.01
        assert ex.motion_core.arbitration_refusal("nav") == ""
        ws.send_json({"t": "d", "x": 0.0, "y": 0.8, "mode": "tether"})  # and the operator can take it again
        ws.receive_json()
        assert ex.motion_core._holder.owner == "manual"


# ---------------------------------------------------------------------------
# Sam's product decisions
# ---------------------------------------------------------------------------


def test_situational_speed_cap() -> None:
    core, _, _, st = _owner_core()
    assert core.situational_cap([]) == pytest.approx(0.6)
    assert core.situational_cap([_person(0.95, 1.9)]) == pytest.approx(0.3)  # within 2 m, even off to the side
    assert core.situational_cap([_person(0.95, 0.0)]) == pytest.approx(0.3)  # unknown distance counts as near
    assert core.situational_cap([_person(0.95, 2.5)]) == pytest.approx(0.6)
    lease = core.acquire("manual", bind_task=False)
    st["targets"] = [_person(0.95, 1.5)]
    core.set_sticks(lease=lease, ly=1.0)
    f = core.step()
    assert core.plant.surfaces["hard"].forward.forward(f.ly) == pytest.approx(0.3)


def test_manual_drive_is_exempt_from_the_people_rule_only() -> None:
    core, _, _, st = _owner_core()
    st["targets"] = [_person(0.5, 1.0)]
    manual = core.acquire("manual", bind_task=False)
    core.set_sticks(lease=manual, ly=0.4)
    assert core.step().ly > 0.0  # the operator may drive toward a person (speed capped)
    core._geofence_enabled = lambda: True  # but not out of the fence (no pose: fails closed)
    core.set_sticks(lease=manual, ly=0.4)
    assert core.step().ly == 0.0
    core._geofence_enabled = lambda: False
    core.release(manual)
    core._linger_until = 0.0
    auto = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=auto, ly=0.4)
    assert core.step().ly == 0.0  # autonomy keeps the strict rule


def test_come_here_is_exempt_only_for_its_target() -> None:
    core, _, _, st = _owner_core()
    caller, other = _person(0.5, 1.0, tid=1), _person(0.5, 1.2, tid=2)
    lease = core.acquire("come_here", bind_task=False)
    lease.approach_target = 1
    st["targets"] = [caller]
    core.set_sticks(lease=lease, ly=0.3)
    assert core.step().ly > 0.0
    st["targets"] = [caller, other]
    core.set_sticks(lease=lease, ly=0.3)
    assert core.step().ly == 0.0  # anyone else still vetoes


def test_approach_speed_tiers_and_stop() -> None:
    from beni_droid.approach import approach_command, approach_speed_mps

    assert approach_speed_mps(3.0) == pytest.approx(0.30)
    assert approach_speed_mps(1.4) == pytest.approx(0.15)
    assert approach_speed_mps(0.45) == pytest.approx(0.08)
    assert approach_speed_mps(0.1) == 0.0
    assert approach_speed_mps(None) == pytest.approx(0.08)  # no valid range: crawl
    v, omega, rng = approach_command(SimpleNamespace(cx=0.5, distance_m=0.0, height=0.97), obstacle_cm=0)
    assert v == 0.0 and rng == pytest.approx(0.1)  # box fills the frame: stop
    v, omega, _ = approach_command(SimpleNamespace(cx=0.9, distance_m=2.0, height=0.4))
    assert v == 0.0 and omega < 0.0  # off-centre to the right: turn right first, no translation
