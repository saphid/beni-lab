"""Follow-me second review (head 9b0c220), R1-R4: one reproduction per finding, each failing on that head, plus negative
controls. Helpers come from `test_follow_review` (the first review's file)."""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any

import pytest
from nebi.proto.md.protocol.data.tracking_target_data_pb2 import TrackingTargetData
from nebi.telemetry import apply_topic_message
from nebi.types import RobotTelemetrySnapshot
from test_follow_review import (
    SAM_MATCH,
    TARGETS_TOPIC,
    _authorize,
    _core,
    _executor,
    _fresh_targets,
    _locator,
    _person,
    _sim_sees,
    _until,
)

from beni_droid.brain import DroidAction, DroidBrain, DroidPlan
from beni_droid.config import DroidConfig
from beni_droid.follow_runner import ENDED, HOLDING, LOST_GRACE, TRACKING, FollowMachine, Observation
from beni_droid.motion_core import FOLLOW_SOURCE, MotionCore, people_translation_veto

# ---------------------------------------------------------------------------
# R1: a loss seen by ONE tick is latched: neutral until the runner re-arms it on post-loss visual identity
# ---------------------------------------------------------------------------


def _follow_core() -> tuple[MotionCore, dict[str, Any], Any]:
    core, st = _core()
    st["targets"] = [_person(cx=0.5, d=3.0)]
    lease = core.acquire("follow", bind_task=False)
    lease.follow_target, lease.follow_identity = 101, "sam"
    return core, st, lease


def _drive(core: MotionCore, lease: Any, n: int = 40) -> Any:
    f = None
    for _ in range(n):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    return f


def test_r1_the_reviewers_interleaving_one_tick_loss_then_the_same_id_back_stays_neutral() -> None:
    core, st, lease = _follow_core()
    assert _drive(core, lease).ly > 0.0  # control: following
    st["targets"] = []  # target 101 removed ...
    f = core.step()
    assert f.ly == 0.0 and any("target 101 not in view" in c for c in f.clamps), f.clamps
    st["targets"] = [_person(cx=0.5, d=3.0)]  # ... and restored before the runner polled
    for _ in range(10):  # no new command, no identity evidence: every tick stays neutral (the reviewed head: ly 0.396)
        f = core.step()
        assert f.ly == 0.0 and f.rx == 0.0 and any("target lost" in c for c in f.clamps), f.clamps
    assert _drive(core, lease, 5).ly == 0.0  # new follow commands do not re-arm it either
    core.close()


def test_r1_only_identity_observed_after_the_latest_loss_tick_re_arms() -> None:
    core, st, lease = _follow_core()
    _drive(core, lease)
    before = time.monotonic()
    st["targets"] = []
    core.step()
    st["targets"] = [_person(cx=0.5, d=3.0)]
    for undated in (None, math.nan, "x", before):  # undated, or observed before the loss
        assert core.rearm_follow(lease, evidence_at=undated)
        assert _drive(core, lease, 3).ly == 0.0
    assert core.rearm_follow(lease, evidence_at=time.monotonic()) == ""
    assert _drive(core, lease).ly > 0.0  # re-armed: follows again
    st["targets"] = []  # a later loss latches again
    core.step()
    st["targets"] = [_person(cx=0.5, d=3.0)]
    assert _drive(core, lease, 5).ly == 0.0
    core.close()


def _obs(target: Any, *, evidence_age_s: float = 0.1, core_lost: bool = False, evidence: Any = "sam") -> Observation:
    from beni_droid.follow_identity import VisualIdentityEvidence

    ev = VisualIdentityEvidence(101, "sam", "adult", "test", time.monotonic() - evidence_age_s) if evidence else None
    return Observation(target=target, targets_age_s=0.05, evidence=ev, evidence_age_s=evidence_age_s, core_lost=core_lost)


def test_r1_the_machine_treats_a_latched_loss_as_a_loss_even_with_the_target_in_view() -> None:
    clock = [0.0]
    m = FollowMachine(101, "sam", clock=lambda: clock[0])
    assert m.step(_obs(_person(d=4.0))).state == TRACKING
    clock[0] = 1.0
    s = m.step(_obs(_person(d=4.0), core_lost=True))  # MotionCore saw it vanish between two loops
    assert s.state == LOST_GRACE and s.v_mps == 0.0 and s.omega_dps == 0.0
    clock[0] = 1.05
    s = m.step(_obs(_person(d=4.0), core_lost=True, evidence_age_s=0.3))  # fresh enough, but from before the loss
    assert s.ended and "predates the loss" in m.end_reason, m.end_reason
    m = FollowMachine(101, "sam", clock=lambda: clock[0])
    clock[0] = 2.0
    m.step(_obs(_person(d=4.0)))
    clock[0] = 3.0
    m.step(_obs(_person(d=4.0), core_lost=True))
    clock[0] = 3.2
    s = m.step(_obs(_person(d=4.0), core_lost=True, evidence_age_s=0.05))  # observed after the loss
    assert s.state == TRACKING and s.rearm and s.v_mps == 0.0


def _holder_lease(ex: Any) -> Any:
    return ex.motion_core._holder


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh_identity", [False, True])
async def test_r1_runner_a_loss_between_two_loops_needs_post_loss_identity(tmp_path: Path, fresh_identity: bool) -> None:
    ex, writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    _authorize(ex, turn=41)
    async with _fresh_targets(ex.link.client):
        task = asyncio.create_task(ex._start_follow({}))
        assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes))
        lease = _holder_lease(ex)
        with ex.motion_core._lock:  # the tick that saw target 101 gone (it is back before the runner looks)
            ex.motion_core._latch_follow_loss(lease, "target 101 not in view")
        mark = len(writes)
        if fresh_identity:
            assert await _until(lambda: ex.follow_status().get("state") == LOST_GRACE)
            assert not any(w.get("ly", 0.0) > 1e-6 for w in writes[mark:])
            _sim_sees(ex)  # a fresh, post-loss identity observation
            assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes[mark:])), ex.follow_status()
            assert ex.follow_status()["state"] in (TRACKING, HOLDING)
        else:
            assert await _until(lambda: ex.follow_status().get("state") == ENDED)
            assert ex.follow_status()["reason"].startswith("reacquired without visual identity"), ex.follow_status()
            assert not any(w.get("ly", 0.0) > 1e-6 for w in writes[mark:])
        await ex.preempt_stop(estop=False, beep=False)
        await asyncio.wait_for(task, 3.0)
    assert lease.follow_lost == "" and lease.follow_target is None  # the latch never outlives the follow


# ---------------------------------------------------------------------------
# R2: an identity observation is dated by ITSELF, not by the latest target list
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_a_cached_identity_ages_even_while_detections_stay_fresh(tmp_path: Path) -> None:
    from beni_droid.follow_identity import EVIDENCE_MAX_AGE_S, evidence_problem, visual_identity_evidence

    ex, _writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    assert ex.set_sim_visual_identity(101, "sam", "adult") is True
    async with _fresh_targets(ex.link.client):
        ev, age, why = visual_identity_evidence(ex, 101)
        assert not why and not evidence_problem(ev, age, target_id=101, identity="sam")
        await asyncio.sleep(EVIDENCE_MAX_AGE_S + 0.2)
        ev, age, why = visual_identity_evidence(ex, 101)
        assert ex._motion_targets_age() < 0.2  # the target list is fresh ...
        assert age > EVIDENCE_MAX_AGE_S  # ... the identity observation is not (the reviewed head: the list's age)
        assert "stale" in evidence_problem(ev, age, target_id=101, identity="sam")


def test_r2_an_injection_while_the_target_is_out_of_view_is_undated(tmp_path: Path) -> None:
    from beni_droid.follow_identity import visual_identity_evidence

    ex, _writes, _rec = _executor(tmp_path, [])
    assert ex.set_sim_visual_identity(101, "sam", "adult") is False
    ex.link.client.telemetry.targets = [_person(d=3.0)]
    ev, _age, why = visual_identity_evidence(ex, 101)
    assert ev is None and "undated" in why


@pytest.mark.asyncio
@pytest.mark.parametrize("reinject", [False, True])
async def test_r2_reacquisition_needs_an_identity_observation_newer_than_the_loss(tmp_path: Path, reinject: bool) -> None:
    """The reviewer's run: one pre-loss injection, target lost, the same id back with no second injection."""
    ex, writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    _authorize(ex, turn=42)
    tel = ex.link.client.telemetry
    async with _fresh_targets(ex.link.client):
        task = asyncio.create_task(ex._start_follow({}))
        assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes))
        tel.targets = []
        assert await _until(lambda: ex.follow_status().get("state") == LOST_GRACE)
        mark = len(writes)
        tel.targets = [_person(d=3.0)]
        if reinject:
            _sim_sees(ex)  # a fresh observation after the loss: resumes
            assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes[mark:])), ex.follow_status()
        else:
            assert await _until(lambda: ex.follow_status().get("state") == ENDED)
            assert ex.follow_status()["reason"].startswith("reacquired without visual identity"), ex.follow_status()
            assert not any(w.get("ly", 0.0) > 1e-6 for w in writes[mark:])  # the reviewed head: tracking at 0.30 m/s
        await ex.preempt_stop(estop=False, beep=False)
        await asyncio.wait_for(task, 3.0)


# ---------------------------------------------------------------------------
# R3: an OMITTED protobuf center_pos_x (decoded by nebi as 0.0) is an UNKNOWN bearing
# ---------------------------------------------------------------------------


def _decode_wire(*boxes: dict[str, Any]) -> list[Any]:
    """Real protobuf bytes through nebi's real decoder; a key left out of a box is OMITTED on the wire."""
    msg = TrackingTargetData()
    for b in boxes:
        item = msg.data.targets.add()
        for k, v in b.items():
            setattr(item, k, v)
    parsed = TrackingTargetData.FromString(msg.SerializeToString())
    snap = RobotTelemetrySnapshot()
    apply_topic_message(snap, TARGETS_TOPIC, parsed.data)
    return list(snap.targets)


SAM_BOX = {"id": 101, "center_pos_x": 0.5, "center_pos_y": 0.5, "width": 0.2, "height": 0.5}  # 2.7 m, dead ahead
BYSTANDER_NO_CX = {"id": 7, "center_pos_y": 0.5, "width": 0.2, "height": 0.6}  # 2.25 m, center_pos_x omitted


def test_r3_the_wire_really_omits_the_field_and_nebi_decodes_it_as_zero() -> None:
    msg = TrackingTargetData()
    item = msg.data.targets.add()
    for k, v in BYSTANDER_NO_CX.items():
        setattr(item, k, v)
    assert not TrackingTargetData.FromString(msg.SerializeToString()).data.targets[0].HasField("center_pos_x")
    (t,) = _decode_wire(BYSTANDER_NO_CX)
    assert t.cx == 0.0 and t.distance_m == pytest.approx(2.25)


def test_r3_follow_a_bystander_with_an_omitted_bearing_vetoes_the_follow_translation() -> None:
    core, st = _core()
    lease = core.acquire("follow", bind_task=False)
    lease.follow_target, lease.follow_identity = 101, "sam"
    st["targets"] = _decode_wire(SAM_BOX)
    f = None
    for _ in range(40):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert f.ly > 0.0  # control: the followed adult alone
    st["targets"] = _decode_wire(SAM_BOX, BYSTANDER_NO_CX)
    for _ in range(5):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert f.ly == 0.0 and any("travel cone" in c for c in f.clamps), f.clamps  # the reviewed head: ly 0.3
    core.close()


def test_r3_follow_the_followed_target_with_an_omitted_bearing_is_neutral() -> None:
    core, st = _core()
    lease = core.acquire("follow", bind_task=False)
    lease.follow_target, lease.follow_identity = 101, "sam"
    st["targets"] = _decode_wire({k: v for k, v in SAM_BOX.items() if k != "center_pos_x"})
    for _ in range(10):
        core.set_target(0.3, 20.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
        assert f.ly == 0.0 and f.rx == 0.0 and any("bearing unknown" in c for c in f.clamps), f.clamps
    from beni_droid.follow import FollowPolicy

    cmd = FollowPolicy().command(st["targets"][0])
    assert cmd.v_mps == 0.0 and cmd.omega_dps == 0.0  # the policy holds and does not turn toward -45 deg
    core.close()


def test_r3_general_people_rule_a_bystander_with_an_omitted_bearing_is_in_the_cone() -> None:
    """LIVE on origin/main: every autonomous producer and come-here's bystanders go through this rule."""
    targets = _decode_wire(BYSTANDER_NO_CX)
    assert "unknown bearing" in people_translation_veto(targets, 1.0)  # the reviewed head (and main): "" = drive on
    assert people_translation_veto(targets, -1.0)  # and no reverse with a person of unknown bearing
    core, st = _core()
    nav = core.acquire("nav", bind_task=False)
    st["targets"] = targets
    f = None
    for _ in range(5):
        core.set_sticks(lease=nav, ly=0.3, turn=0.0, source="nav")
        f = core.step()
    assert f.ly == 0.0, f.clamps
    core.close()


def test_r3_general_people_rule_an_omitted_box_height_is_an_unknown_distance() -> None:
    """Same decode exposure for range: nebi turns an omitted `height` into 0.0 and then a fabricated 16.88 m."""
    targets = _decode_wire({"id": 7, "center_pos_x": 0.1, "center_pos_y": 0.5, "width": 0.2})  # far left, no height
    assert targets[0].distance_m == pytest.approx(16.88)
    assert "within 1.40 m" in people_translation_veto(targets, 1.0)


@pytest.mark.parametrize("box,ok", [
    ({"id": 7, "center_pos_x": 0.05, "center_pos_y": 0.5, "width": 0.2, "height": 0.6}, True),  # known: far left, 2.25 m
    ({"id": 7, "center_pos_x": 0.5, "center_pos_y": 0.5, "width": 0.2, "height": 0.2}, True),  # known: ahead, 6.75 m
    ({"id": 7, "center_pos_x": 0.5, "center_pos_y": 0.5, "width": 0.2, "height": 0.6}, False),  # ahead, 2.25 m
])
def test_r3_negative_controls_known_bearings_and_ranges_are_unchanged(box: dict[str, Any], ok: bool) -> None:
    assert (people_translation_veto(_decode_wire(box), 1.0) == "") == ok


# ---------------------------------------------------------------------------
# R4: follow cancellation before stunts and before the wake/speaker checks; negated stunts never planned
# ---------------------------------------------------------------------------

UNVERIFIED = {"tier": "other", "speaker_id": "", "speaker_role": ""}
SAM = {"tier": "owner_high", "speaker_id": "sam", "speaker_role": "owner"}
STUNTS = {"jump", "flip", "dance", "turn_around"}


def _brain(tmp_path: Path, engine: str = "reflex") -> DroidBrain:
    return DroidBrain(DroidConfig(data_dir=tmp_path, wake_word_enabled=True, engine=engine, skip_startup_warmup=True))


def _cmds(plan: DroidPlan) -> list[str]:
    return [a.cmd for a in plan.actions] if not plan.ignored else []


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", [
    "Beni stop following me, no jump", "stop following me", "Stop following me.", "don't follow me", "cancel follow",
    "Beni, stop following me and do a backflip", "stop following me. Jump!",
])
@pytest.mark.parametrize("vid", [UNVERIFIED, SAM, None])
async def test_r4_follow_cancellation_is_unconditional_and_never_a_stunt(tmp_path: Path, utterance: str, vid: Any) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=vid)
        assert not plan.ignored, (utterance, plan.ignore_reason)
        assert _cmds(plan) == ["stop_follow"], (utterance, _cmds(plan))
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", [
    "Beni, no jump", "Beni don't jump", "Hey Beni, do not jump", "Beni, never do a backflip", "Beni no jumping please",
    "Beni, don't flip", "Beni, stop dancing", "Beni jump, no wait, no jump",
])
async def test_r4_a_negated_stunt_is_never_planned_by_the_reflex_tier(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert not STUNTS & set(_cmds(plan)), (utterance, _cmds(plan))
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance,negated,llm_cmds,kept", [
    ("Beni, don't jump", {"jump"}, ["jump"], []),
    ("Beni, sit down, no jump", {"jump"}, ["sit", "jump"], []),  # review 4 voice gate: accepted cost, the sit too
    ("Beni, do not do a backflip", {"flip"}, ["flip"], []),
])
async def test_r4_a_negated_stunt_is_stripped_from_an_llm_plan_and_never_replayed(
        tmp_path: Path, utterance: str, negated: set[str], llm_cmds: list[str], kept: list[str]) -> None:
    brain = _brain(tmp_path, engine="hybrid")

    async def _llm(raw: str, effective: str, ctx: dict[str, Any], stt_ms: float) -> DroidPlan:  # whatever the LLM said
        return DroidPlan(transcript=raw, actions=[DroidAction(c, {}) for c in llm_cmds], route="llm")

    brain._plan_groq = _llm  # type: ignore[method-assign]
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == kept, (utterance, _cmds(plan))
        assert not negated & {a.cmd for a in brain._last_actions}  # "do that again" never replays what was dropped
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance,cmd", [
    ("stop", "stop"), ("Beni, jump", "jump"), ("Hey Beni, do a backflip", "flip"), ("Beni, follow me", "follow_me"),
    ("Beni, jump twice", "jump"),
])
async def test_r4_negative_controls(tmp_path: Path, utterance: str, cmd: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert cmd in _cmds(plan), (utterance, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_r4_a_stop_follow_plan_takes_the_stop_path(tmp_path: Path) -> None:
    ex, writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    _authorize(ex, turn=43)
    async with _fresh_targets(ex.link.client):
        await ex.execute_plan(DroidPlan(transcript="follow me", actions=[DroidAction("follow_me", {"mode": "trail"})]), turn_id=43)
        assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes))
        gen = ex._stop_gen
        res = await ex.execute_plan(DroidPlan(transcript="stop following me", actions=[DroidAction("stop_follow", {})]))
        assert ex._stop_gen == gen + 1  # STOP's generation bump: every lease revoked at once (the reviewed head: queued)
        assert res.get("follow_neutral_confirmed") is True
        assert ex.follow_status()["state"] == ENDED and ex._active_task is None
