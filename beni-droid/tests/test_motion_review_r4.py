"""Regression tests for review round 4 (Astra on eb4eda1). Each one fails on eb4eda1. Loopback rig throughout."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import attach
from nebi.types import JoystickState, RobotPostureState
from test_motion_review_r3 import _on_motor, _owner, _record_ch0, _wait
from ucp_rig import is_neutral_word



def _latch(word: int) -> int:
    return (int(word) >> 59) & 1


# ---------------------------------------------------------------------------
# 1. a stand requested before a STOP never changes the latch after it (round 5: MotionCore owns bit 59)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_1_stand_stopped_at_dispatch_never_reaches_the_wire() -> None:
    core, link, sess = _owner()
    stopped: dict[str, float] = {}

    def _stop_at_first_posture_frame(c: Any) -> None:  # STOP between the tick's compute and its send
        if c._posture is not None:
            c._pre_dispatch = None
            c.revoke_all("STOP")
            stopped["t"] = time.monotonic()

    lease = core.acquire("posture", bind_task=False)
    core._pre_dispatch = _stop_at_first_posture_frame
    res = await core.stand(lease)
    assert not res.ok and res.outcome == "interrupted", res
    await asyncio.sleep(0.25)
    assert "t" in stopped
    assert not any(_latch(a.word) for a in sess.robot.snapshot()), "latch rose after a STOP at dispatch"
    core.close()


# ---------------------------------------------------------------------------
# 2. reconnect keeps the last CONFIRMED wire latch (not nebi's persisted request)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_2_reconnect_never_replays_a_suppressed_stand_edge(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from nebi.latch import load_latch, save_latch

    monkeypatch.setenv("PYNEBI_LATCH_FORCE_KEY", "rig-robot")
    monkeypatch.setenv("PYNEBI_LATCH_FILE", str(tmp_path / "latch.json"))
    core, link, sess = _owner()
    ep = link.client.ucp
    lease = core.acquire("posture", bind_task=False)
    assert (await core.sit(lease)).ok  # wire latch 1 (folded), persisted on the confirmed send
    assert ep.wire_latch == 1 and load_latch("rig-robot") is True
    core.release(lease)
    save_latch("rig-robot", False)  # something else wrote the store (an old nebi, another tool): never sent
    _on_motor(core, ep._close_on_motor)
    t_re = time.monotonic()
    _on_motor(core, lambda: ep._connect_on_motor(2.0, 3, False))  # the handshake heartbeat goes out here
    await asyncio.sleep(0.3)
    after = [_latch(a.word) for a in sess.robot.snapshot(since=t_re)]
    assert after and all(v == 1 for v in after), after[:12]  # never a 1 -> 0 (stand) edge without a lease
    core.close()


# ---------------------------------------------------------------------------
# 3. a stall INSIDE a tick (before the send) is caught at the send boundary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_3_stall_inside_a_tick_never_sends_the_moving_frame() -> None:
    marks: dict[str, float] = {}
    st: dict[str, Any] = {"stall": False}

    def _targets() -> list[Any]:
        if st["stall"]:
            st["stall"] = False
            marks["start"] = time.monotonic()
            time.sleep(0.15)  # e.g. a slow perception callback inside the tick, after the stall guard ran
            marks["end"] = time.monotonic()
        return []

    core, link, sess = _owner(targets=_targets)
    sent = _record_ch0(link.client.ucp)
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    assert await _wait(lambda: any(not is_neutral_word(w) for _, _, w in sent))
    st["stall"] = True
    core.set_sticks(lease=lease, ly=0.5)
    await asyncio.sleep(0.3)
    after = [(t, w) for t, _, w in sent if t >= marks["end"]]
    assert after and is_neutral_word(after[0][1]), JoystickState.unpack_wire(after[0][1]).ly
    assert all(is_neutral_word(w) for _, w in after)
    assert not lease.valid and "stall" in lease.why_invalid
    core.close()


# ---------------------------------------------------------------------------
# 4. observation age is carried through nebi's Zenoh decode (second app-loop handoff)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_4_status_held_in_the_second_handoff_is_not_fresh(tmp_path: Any) -> None:
    from nebi.transport.zenoh_bus import CATALOG

    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig
    from beni_droid.motor_link import motor_client_class

    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=None, get_latest_jpeg=lambda: None,
                           connection_gen=1)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    client = motor_client_class(ex.motion_core)(host="127.0.0.1", ucp_port=9)
    link.client = client
    bus = client.bus
    bus._loop = asyncio.get_running_loop()  # what bus.open() does
    msg = CATALOG.get_proto_class("/status/robot/status")()
    msg.data.robot_state = int(RobotPostureState.BALANCING)
    raw = msg.SerializeToString()
    sample = SimpleNamespace(key_expr="device/status/robot/status", payload=SimpleNamespace(to_bytes=lambda: raw))
    lags = getattr(client.ucp, "zenoh_lags", None)
    if lags is not None:
        lags.add(time.monotonic(), 0.0)  # the tunnel frame carrying it reached the app loop promptly (hop 1 = 0)
    # The sample reaches nebi's Zenoh subscriber thread now; its app-loop dispatch waits 0.76 s behind a busy loop.
    th = threading.Thread(target=bus._on_zenoh_sample, args=(sample,))
    th.start()
    th.join()
    time.sleep(0.76)  # noqa: ASYNC251 -- the app loop is busy; the decode waits in its queue
    await asyncio.sleep(0.02)
    tel = client.telemetry
    assert tel.robot_state == int(RobotPostureState.BALANCING) and time.monotonic() - tel.robot_state_ts < 0.1  # nebi: "fresh"
    assert ex._motion_telemetry_problem() != ""  # odometry admission: 0.76 s old
    assert 0.7 <= ex._motion_robot_posture()[1] < 5.0  # stand/posture admission sees the same (bounded) age
    assert "0.7" in ex._motion_telemetry_problem() or "0.8" in ex._motion_telemetry_problem()
    ex.motion_core.close()


def test_4_no_bounded_age_means_no_admission(tmp_path: Any) -> None:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig
    from beni_droid.motor_link import motor_client_class

    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=None, get_latest_jpeg=lambda: None,
                           connection_gen=1)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    client = motor_client_class(ex.motion_core)(host="127.0.0.1", ucp_port=9)
    link.client = client
    client.telemetry.robot_state_ts = time.monotonic()  # stamped by something other than a traced Zenoh sample
    assert "age" in ex._motion_telemetry_problem()
    ex.motion_core.close()


# ---------------------------------------------------------------------------
# 6. operator sit: one scoped manual lease, real outcome
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_6_operator_sit_reports_refusal_and_releases_its_lease(tmp_path: Any) -> None:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig
    from beni_droid.trackpad import TrackpadDriveHub

    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=None, get_latest_jpeg=lambda: None,
                           connection_gen=1)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    core = ex.motion_core
    core.start()
    link.client, sess = attach(core, telemetry=SimpleNamespace(targets=[], pitch_deg=0.0, roll_deg=0.0, tracking_active=False,
                                                                robot_state=int(RobotPostureState.BALANCING), robot_state_ts=0.0))
    link.direct_ucp_plaintext = True  # skip the camera-mode RPCs the rig cannot answer
    runtime = SimpleNamespace(link=link, executor=ex, npc=None, config=SimpleNamespace(obstacle_stop_cm=38),
                              _manual_drive_active=False, _manual_drive_cmd=(0.0, 0.0, 0.5))
    hub = TrackpadDriveHub(runtime)
    manual = core.acquire("manual", bind_task=False, linger_s=2.0)  # the operator was just driving: 2 s linger
    core.release(manual)
    res = await hub.handle_quick_action("sit")
    assert res.get("ok") is True, res  # an operator sit is manual input: the manual linger never refuses it
    assert await _wait(lambda: any(_latch(a.word) for a in sess.robot.snapshot()))  # and it really folded
    link.client.telemetry.pitch_deg = 70.0  # tilted / picked up: refused, and the handler says so
    res = await hub.handle_quick_action("sit")
    assert res.get("ok") is False, res
    assert core._holder is None  # the operator's sit lease was released
    core.close()



@pytest.mark.asyncio
async def test_4_traced_ages_are_live_on_the_simulator(tmp_path: Any) -> None:
    """End to end on nebi's simulator (UCP + Zenoh tunnel + decode): status and odometry observations get a
    finite, small traced age, so distance moves are still admitted when nothing is stalled."""
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig
    from beni_droid.robot_link import DroidRobotLink

    link = DroidRobotLink(simulator_only=True)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False, skip_startup_warmup=True))
    try:
        await link.connect_simulator()
        assert await _wait(lambda: ex._observation_age("/status/robot/status") is not None
                           and ex._observation_age("/status/robot/status") < 0.5, timeout=3.0)
        assert ex._motion_telemetry_problem() == ""
    finally:
        await link.shutdown()
        ex.motion_core.close()
