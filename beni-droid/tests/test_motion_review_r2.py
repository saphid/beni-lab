"""Regression tests for review round 2 (Astra on fdb7f4e), non-transport findings R4-R9. Each one fails on fdb7f4e.
(The transport finding is proven by tests/test_motor_wire.py.)"""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import attach
from nebi.types import RobotPostureState

from beni_droid.motion_core import MotionCore


def _person(cx: float, d: float, tid: int = 7, **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, cy=0.5, distance_m=d, target_id=tid, width=0.3, height=0.5, **kw)


class RecordingSink:
    def __init__(self) -> None:
        self.frames: list[Any] = []

    def write(self, frame: Any, **_kw: Any) -> dict[str, Any]:
        self.frames.append(frame)
        return {"t": frame.t, "delivered": True, "seq": frame.seq}


def _core(**kw: Any) -> tuple[MotionCore, dict[str, Any]]:
    st: dict[str, Any] = {"targets": [], "age": 0.0, "stale": "", "physical": True, "geo_on": False}
    defaults: dict[str, Any] = dict(
        link=SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=True),
        sink=RecordingSink(),
        targets=lambda: st["targets"],
        targets_age=lambda: st["age"],
        telemetry_problem=lambda: st["stale"],
        is_physical=lambda: st["physical"],
        geofence_enabled=lambda: st["geo_on"],
    )
    defaults.update(kw)
    for name in ("targets_age", "telemetry_problem"):  # keep the helper usable on fdb7f4e so its RED run is behavioural
        if name not in inspect.signature(MotionCore.__init__).parameters:
            defaults.pop(name)
    return MotionCore(**defaults), st


def _executor(tmp_path: Path, **tel_over: Any) -> Any:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    tel = SimpleNamespace(pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.0, obstacle_cm=0, pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0,
                          session_odom_m=0.0, robot_state=int(RobotPostureState.BALANCING), robot_state_ts=time.monotonic(),
                          targets=[], tracking_active=False, charging=False, topic_ts={})
    tel.__dict__.update(tel_over)
    writes: list[dict[str, float]] = []
    motion = SimpleNamespace(set_axes=lambda **kw: writes.append(kw) or 1, neutral=lambda: writes.append({"neutral": 1.0}) or 1)
    client = SimpleNamespace(telemetry=tel, motion=motion)
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None,
                           connection_gen=1)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    ex._test_writes = writes
    return ex


# ---------------------------------------------------------------------------
# R4: jog = one atomic manual acquire, no global STOP, fenced against the STOP seen at entry
# ---------------------------------------------------------------------------


def _jog_app(tmp_path: Path) -> tuple[Any, Any, list[Any]]:
    from fastapi.testclient import TestClient

    from beni_droid.app import create_app
    from beni_droid.config import DroidConfig

    cfg = DroidConfig(data_dir=tmp_path, start_simulator=False, auto_hunt=False, engine="reflex", skip_startup_warmup=True)
    app = create_app(cfg)
    rt = app.state.runtime
    from nebi.types import RobotTelemetrySnapshot

    tel = RobotTelemetrySnapshot()
    tel.robot_state, tel.robot_state_ts = int(RobotPostureState.BALANCING), time.monotonic()
    rt.link.client = SimpleNamespace(connected=True, telemetry=tel, motion=SimpleNamespace(), host="127.0.0.1", md_ts_active=True,
                                     tracking=SimpleNamespace(), intercom=SimpleNamespace(active=False, status=dict),
                                     eyes=SimpleNamespace(eyes_status=dict))
    type(rt.link).connected = property(lambda self: self.client is not None)  # type: ignore[method-assign]
    ran: list[Any] = []

    async def _move(args: dict[str, Any]) -> None:
        from beni_droid.motion_core import ambient_lease

        ran.append(ambient_lease())

    rt.executor._drive_move = _move
    return TestClient(app), rt, ran


def test_r4_jog_preempts_by_priority_without_a_global_stop(tmp_path: Path) -> None:
    from beni_droid.robot_link import DroidRobotLink

    orig = DroidRobotLink.connected
    try:
        tc, rt, ran = _jog_app(tmp_path)
        with tc:
            core = rt.executor.motion_core
            nav = core.acquire("nav", bind_task=False)
            gen0 = rt.executor._stop_gen
            r = tc.post("/api/drive/jog", json={"ly": 0.3, "duration_s": 0.2}).json()
            rt.link.client, client = None, rt.link.client
            assert r.get("ok") is not False, r
            assert rt.executor._stop_gen == gen0  # no STOP was issued on the operator's behalf
            del client
            assert len(ran) == 1 and ran[0] is not None and ran[0].owner == "manual"
            assert nav.revoked.startswith("preempted by manual")  # priority arbitration, not a global revoke
    finally:
        DroidRobotLink.connected = orig  # type: ignore[method-assign]


def test_r4_a_stop_after_request_entry_refuses_the_jog(tmp_path: Path) -> None:
    from beni_droid.robot_link import DroidRobotLink

    orig = DroidRobotLink.connected
    try:
        tc, rt, ran = _jog_app(tmp_path)
        real_tilt = rt.executor._check_live_tilt

        def _stop_lands_now(client: Any) -> bool:  # a user STOP is processed right after the jog request entered
            rt.executor._stop_gen += 1
            return real_tilt(client)

        rt.executor._check_live_tilt = _stop_lands_now
        with tc:
            r = tc.post("/api/drive/jog", json={"ly": 0.3, "duration_s": 0.2}).json()
            rt.link.client = None
            assert r.get("ok") is False and "STOP" in str(r.get("detail")), r
            assert not ran and rt.executor.motion_core._holder is None
    finally:
        DroidRobotLink.connected = orig  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# R5: come-here exemption bound to one fresh target id, no fallback, not carried into escape
# ---------------------------------------------------------------------------


def test_r5_come_here_exemption_needs_a_fresh_observation_every_tick() -> None:
    core, st = _core()
    lease = core.acquire("come_here", bind_task=False)
    lease.approach_target = 1
    st["targets"] = [_person(0.5, 1.0, tid=1)]
    core.set_sticks(lease=lease, ly=0.3, source="come_here")
    assert core.step().ly > 0.0
    st["age"] = 0.8  # the detection stream stalled: the same box is now 0.8 s old
    core.set_sticks(lease=lease, ly=0.3, turn=0.4, source="come_here")
    f = core.step()
    assert f.is_neutral and any("stale" in c for c in f.clamps)  # neutral, not just "no exemption"
    st["age"] = 0.1
    st["targets"] = []  # target missing
    core.set_sticks(lease=lease, ly=0.3, source="come_here")
    assert core.step().is_neutral
    core.close()


def test_r5_identity_change_neutralizes_and_escape_gets_no_exemption() -> None:
    core, st = _core()
    lease = core.acquire("come_here", bind_task=False)
    lease.approach_target, lease.approach_identity = 1, "sam"
    st["targets"] = [_person(0.5, 1.0, tid=1, known_identity="kit")]  # same firmware id, someone else
    core.set_sticks(lease=lease, ly=0.3, source="come_here")
    f = core.step()
    assert f.is_neutral and any("identity" in c for c in f.clamps)
    st["targets"] = [_person(0.5, 1.0, tid=1, known_identity="sam")]
    core.set_sticks(lease=lease, ly=0.3, source="escape")  # an obstacle escape under the same lease
    assert core.step().ly == 0.0  # strict people rule: the exemption is for come-here commands only
    core.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("match_kw", [{"found": False, "reason": "no voice match"},
                                      {"found": True, "ambiguous": True, "target_id": 7, "reason": "two similar people"}])
async def test_r5_come_here_never_falls_back_to_the_largest_detection(tmp_path: Path, match_kw: dict[str, Any]) -> None:
    from beni_droid.speaker_locator import SpeakerMatch

    ex = _executor(tmp_path, targets=[_person(0.5, 2.0, tid=7), _person(0.2, 3.0, tid=9)])
    ex.link.client.telemetry.topic_ts = {"/data/tracking/target_data": time.monotonic()}

    async def _locate(*_a: Any, **_k: Any) -> SpeakerMatch:
        return SpeakerMatch(**match_kw)

    ex.speaker_locator = SimpleNamespace(locate_speaker=_locate)
    events: list[dict[str, Any]] = []

    async def _ev(e: dict[str, Any]) -> None:
        events.append(e)

    ex._on_event = _ev
    drove: list[Any] = []
    ex.drive_target = lambda *a, **k: drove.append(a) or True  # type: ignore[method-assign]
    await ex._come_here()
    assert not drove
    assert any(e.get("reason") == "caller_not_identified" for e in events)


# ---------------------------------------------------------------------------
# R6: long jump re-checks people and geofence before every trigger frame
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r6_long_jump_aborts_when_a_person_steps_in_front_mid_pulse() -> None:
    st: dict[str, Any] = {"targets": []}
    link = SimpleNamespace(connected=True, client=None, connection_gen=1, is_physical=True)
    core = MotionCore(link, targets=lambda: st["targets"])
    core.start()
    link.client, sess = attach(core)
    lease = core.acquire("stunt", bind_task=False)
    task = asyncio.create_task(core.stunt(lease, "jump", long_jump=True))
    while not any(s.jump_trigger for _, s, _ in sess.frames()):
        await asyncio.sleep(0.002)
    st["targets"] = [_person(0.5, 2.0)]  # someone steps into the travel cone after the first trigger frame
    t_in = time.monotonic()
    assert await task is False
    fired = [s for _, s, _ in sess.frames() if s.jump_trigger]
    assert 1 <= len(fired) < 10
    assert not any(s.jump_trigger for t, s, _ in sess.frames() if t > t_in + 0.025)  # at most the in-flight tick
    assert "people" in core.last_refusal
    core.close()


# ---------------------------------------------------------------------------
# R7: simulator strafe (lx is lateral translation there)
# ---------------------------------------------------------------------------


def test_r7_sim_strafe_is_vetoed_for_autonomy_and_capped_for_manual() -> None:
    core, st = _core()
    st["physical"] = False
    nav = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=nav, lx=0.8)
    f = core.step()
    assert f.lx == 0.0 and any("strafe" in c for c in f.clamps)
    core.release(nav)
    manual = core.acquire("manual", bind_task=False)
    core.set_sticks(lease=manual, lx=1.0)
    f = core.step()
    plant = core.current_plant()
    assert 0.0 < f.lx < 1.0 and plant.forward.forward(f.lx) <= core.speed_cap_mps + 1e-6  # the cap applies to lx too
    st["geo_on"] = True  # fence on, no pose: lateral translation fails closed like ly
    core.set_sticks(lease=manual, lx=1.0)
    assert core.step().lx == 0.0
    st["physical"] = True  # the physical robot steers on lx: untouched
    st["geo_on"] = False
    core.set_sticks(lease=manual, lx=0.7)
    assert core.step().lx == pytest.approx(0.7)
    core.close()


# ---------------------------------------------------------------------------
# R8: gear restore is a compare-and-swap on a token; superseded waiters fail
# ---------------------------------------------------------------------------


def test_r8_gear_token_restores_exactly_what_it_replaced() -> None:
    core, _ = _core()
    nav = core.acquire("nav", bind_task=False)
    base = core.set_gear("standard", lease=nav)
    tok = core.set_gear("soft", lease=nav)
    assert tok is not None and tok.owner == "nav" and tok.conn_gen == 0 and tok.epoch == base.epoch + 1
    assert tok.previous == {"posture": core.gear_bits["posture"].__class__(1)}
    assert core.restore_bits(tok) and int(core.gear_bits["posture"]) == 1  # back to STANDARD, not a guess
    assert core.restore_bits(tok) is False  # consumed: a second restore is superseded
    core.close()


@pytest.mark.asyncio
async def test_r8_a_restore_needs_the_current_plant_lease() -> None:
    """A restore-only frame is a gear-probe frame: never on a released (or any non-current) plant lease. It used to be
    queued for the next neutral frame whenever nobody held motion."""
    core, st = _core()
    st["physical"] = False  # the gear probe (and its restore) is simulator-only
    plant = core.acquire("plant", bind_task=False)
    core.release(plant)
    task = asyncio.create_task(core.restore_gear((0, 2), lease=plant))
    await asyncio.sleep(0.01)
    core.step()
    rec = await task
    assert rec["delivered"] is False and "plant lease" in rec["error"], rec
    assert all(f.restore_gear is None for f in core.sink.frames)
    core.close()


# ---------------------------------------------------------------------------
# R9: distance moves: telemetry freshness is MotionCore admission, before any preflight
# ---------------------------------------------------------------------------


def test_r9_fresh_telemetry_is_a_lease_condition() -> None:
    core, st = _core()
    lease = core.acquire("move", bind_task=False)
    assert core.require_fresh_telemetry(lease) == ""
    assert core.set_target(0.2, 0.0, lease=lease)
    st["stale"] = "telemetry 0.90s old"
    assert core.set_target(0.2, 0.0, lease=lease) is False
    f = core.step()
    assert f.is_neutral and not lease.valid and "telemetry stale" in lease.why_invalid
    core.close()


@pytest.mark.asyncio
async def test_r9_no_preflight_moves_before_the_freshness_check(tmp_path: Path) -> None:
    ex = _executor(tmp_path, robot_state_ts=time.monotonic() - 5.0)  # stale odometry
    events: list[dict[str, Any]] = []

    async def _ev(e: dict[str, Any]) -> None:
        events.append(e)

    ex._on_event = _ev
    # backward distance move: the carpet-lip preflight raises the body BEFORE driving (fdb7f4e did it before checking)
    await ex._drive_move({"direction": "backward", "distance_m": 0.5, "speed": 0.5})
    assert ex.motion_core.flush()
    assert not any(abs(w.get("height", 16 / 31) - 16 / 31) > 0.02 for w in ex._test_writes), ex._test_writes
    assert not any(abs(w.get("ly", 0.0)) > 1e-3 for w in ex._test_writes)
    assert any(e.get("reason") == "telemetry_stale" for e in events)
    assert math.isfinite(time.monotonic())
