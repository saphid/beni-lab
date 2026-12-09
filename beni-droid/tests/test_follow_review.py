"""Follow-me review findings R1-R8: one reproduction per finding, each failing on the reviewed head (a2d99ab).

The helpers only use APIs that exist on both sides (the authorization and visual-identity hooks are applied when the
code has them), so every test here fails on the old code by ASSERTION, not by import.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.telemetry import TOPIC_DECODERS
from nebi.types import RobotPostureState, RobotTelemetrySnapshot

from beni_droid.brain import DroidAction, DroidPlan, _match_reflex
from beni_droid.follow import FollowPolicy
from beni_droid.follow_runner import ENDED, HOLDING, LOST_GRACE, TRACKING, FollowMachine, Observation
from beni_droid.motion_core import FOLLOW_SOURCE, MotionCore
from beni_droid.speaker_locator import SpeakerMatch

TARGETS_TOPIC = "/data/tracking/target_data"
SAM_VID = {"identity": "sam", "tier": "owner_high", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner",
            "family_group": "owner"}


def _person(cx: float | None = 0.5, d: float | None = 3.0, tid: int = 101, h: float = 0.45, **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, cy=0.5, distance_m=d, target_id=tid, width=0.2, height=h, **kw)


def _evidence(tid: int = 101, person: str = "sam", age_group: str = "adult") -> Any:
    try:
        from beni_droid.follow_identity import VisualIdentityEvidence
    except ImportError:  # the reviewed head: no evidence channel
        return None
    return VisualIdentityEvidence(tid, person, age_group, "test")


def _authorize(ex: Any, *, turn: int, transcript: str = "follow me", vid: dict[str, Any] | None = None) -> None:
    """Mint this turn's follow authorization when the code has one (and make `turn` this task's plan turn)."""
    try:
        from beni_droid.follow_auth import mint_follow_authorization, set_plan_turn
    except ImportError:
        return
    auth, _ = mint_follow_authorization(transcript=transcript, voice_identity=vid or SAM_VID, turn_id=turn, source="robot_mic")
    ex.grant_follow_authorization(auth)
    set_plan_turn(turn)


def _sim_sees(ex: Any, tid: int = 101, person: str = "sam", age_group: str = "adult") -> None:
    # One identity observation, dated now (R2 of the second review: an undated injection is no evidence).
    ex._sim_visual_identity = {**(getattr(ex, "_sim_visual_identity", None) or {}),
                               tid: {"person_id": person, "age_group": age_group, "observed_at": time.monotonic()}}


# ---------------------------------------------------------------------------
# a sim-like link, executor and runtime (no network, no robot)
# ---------------------------------------------------------------------------


def _client(targets: list[Any]) -> tuple[Any, list[dict[str, float]]]:
    tel = SimpleNamespace(pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.0, obstacle_cm=0, pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0,
                          session_odom_m=0.0, robot_state=int(RobotPostureState.BALANCING), robot_state_ts=time.monotonic(),
                          targets=list(targets), tracking_active=False, charging=False, topic_ts={TARGETS_TOPIC: time.monotonic()})
    writes: list[dict[str, float]] = []
    motion = SimpleNamespace(set_axes=lambda **kw: writes.append(kw) or 1, neutral=lambda: writes.append({"neutral": 1.0}) or 1)
    return SimpleNamespace(connected=True, telemetry=tel, motion=motion), writes


def _instrument(ex: Any) -> dict[str, list[Any]]:
    rec: dict[str, list[Any]] = {"events": [], "stood": [], "turns": []}

    async def _ev(e: dict[str, Any]) -> None:
        rec["events"].append(e)

    async def _beep(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(synth_ms=0.0, duration_s=0.0, style="")

    async def _standing(*_a: Any, **_k: Any) -> bool:
        rec["stood"].append(1)
        return True

    async def _turn(deg: float, *_a: Any, **_k: Any) -> None:
        rec["turns"].append(deg)

    ex._on_event = _ev
    ex.emit_beep = _beep
    ex._ensure_standing = _standing
    ex._drive_turn = _turn
    return rec


def _executor(tmp_path: Path, targets: list[Any], *, physical: bool = False, follow_physical: bool = False,
              guard: bool = False) -> tuple[Any, list[dict[str, float]], dict[str, list[Any]]]:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    client, writes = _client(targets)
    link = SimpleNamespace(connected=True, is_physical=physical, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None,
                           connection_gen=1, simulator=None if physical else SimpleNamespace())
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=guard, follow_physical_enabled=follow_physical))
    return ex, writes, _instrument(ex)


def _locator(ex: Any, **match_kw: Any) -> list[int]:
    calls: list[int] = []

    async def _locate(*_a: Any, **_k: Any) -> SpeakerMatch:
        calls.append(1)
        return SpeakerMatch(**match_kw)

    ex.speaker_locator = SimpleNamespace(locate_speaker=_locate)
    return calls


SAM_MATCH = {"found": True, "target_id": 101, "person_id": "sam", "bearing_x": 0.0}


@contextlib.asynccontextmanager
async def _fresh_targets(client: Any):
    async def _pump() -> None:
        while True:
            client.telemetry.topic_ts[TARGETS_TOPIC] = time.monotonic()
            await asyncio.sleep(0.02)

    task = asyncio.create_task(_pump())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _until(pred: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        await asyncio.sleep(0.02)
    return False


def _moved(writes: list[dict[str, float]]) -> bool:
    return any(abs(w.get("ly", 0.0)) > 1e-6 or abs(w.get("rx", 0.0)) > 1e-6 or abs(w.get("lx", 0.0)) > 1e-6 for w in writes)


def _blocked(rec: dict[str, list[Any]]) -> list[str]:
    return [e.get("reason") for e in rec["events"] if e.get("type") == "action_blocked" and e.get("cmd") == "follow_me"]


def _runtime(tmp_path: Path, targets: list[Any]) -> tuple[Any, list[dict[str, float]], dict[str, list[Any]]]:
    from beni_droid.app import DroidRuntime
    from beni_droid.config import DroidConfig

    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0, start_simulator=False,
                      auto_hunt=False, skip_startup_warmup=True, idle_life_enabled=False, visual_obstacle_guard=False)
    rt = DroidRuntime(cfg)
    client, writes = _client(targets)
    rt.link.client = client  # type: ignore[assignment]
    rt.link.active_flow = "simulator"
    rt.link.simulator = SimpleNamespace()
    rt.link.telemetry_summary = dict  # type: ignore[method-assign]  # the fake client has no full telemetry
    return rt, writes, _instrument(rt.executor)


async def _close_runtime(rt: Any) -> None:
    with contextlib.suppress(Exception):
        await rt.executor.preempt_stop(estop=False, beep=False)
    await rt.shutdown()


# ---------------------------------------------------------------------------
# R1: a quest resume / cached identity / direct action never starts or restarts follow motion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r1_a_resumed_follow_goal_never_issues_motion(tmp_path: Path) -> None:
    """The quest BOOKKEEPING resumes (test_npc_brain.py:74), but its follow_me plan runs under a new turn id that no
    spoken request authorized: refused before any posture change, nothing moves, no cached identity is synthesized."""
    rt, writes, rec = _runtime(tmp_path, [_person()])
    ex = rt.executor
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)  # the only missing piece is a fresh authorization
    try:
        async with _fresh_targets(rt.link.client):
            rt.npc.on_voice_turn("follow me", [{"cmd": "follow_me", "args": {"mode": "trail"}}], voice_identity=SAM_VID, turn_id=10)
            rt.npc.on_voice_turn("jump", [{"cmd": "jump", "args": {}}], voice_identity=SAM_VID, turn_id=11)
            ex.set_last_voice_identity(None)
            await rt._on_executor_event({"type": "turn_outcome", "turn_id": 11, "status": "succeeded", "detail": "ok"})
            await _until(lambda: bool(_blocked(rec)) or ex.follow_status().get("state") in (TRACKING, HOLDING), 2.0)
            await asyncio.sleep(0.4)
            goal = rt.npc.goals.active_goal
            assert goal is not None and goal.kind == "follow_me"  # bookkeeping resumed
            assert goal.params.get("turn_id") not in (None, 10, 11)
            assert not _moved(writes), "a resumed follow goal moved the robot"
            assert not rec["stood"], "a resumed follow goal changed posture"
            assert ex.follow_status().get("state") in (None, ENDED)
            assert "follow_not_authorized" in _blocked(rec)
            assert ex._last_voice_identity is None  # no cached identity synthesized for follow
    finally:
        await _close_runtime(rt)


@pytest.mark.asyncio
async def test_r1_cached_identity_and_direct_actions_never_start_a_follow(tmp_path: Path) -> None:
    ex, writes, rec = _executor(tmp_path, [_person()])
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    ex.set_last_voice_identity(SAM_VID)  # Sam spoke earlier: a cached identity, no new utterance
    async with _fresh_targets(ex.link.client):
        await ex.execute_plan(DroidPlan(transcript="[Deck] follow_me", actions=[DroidAction("follow_me", {"mode": "trail"})]))
        await _until(lambda: bool(_blocked(rec)) or ex.follow_status().get("state") in (TRACKING, HOLDING), 2.0)
        await asyncio.sleep(0.3)
        assert not _moved(writes) and not rec["stood"]
        assert ex.follow_status().get("state") in (None, ENDED)
    await ex.preempt_stop(estop=False, beep=False)


@pytest.mark.asyncio
async def test_r1_an_authorization_serves_one_follow_of_its_own_turn_only(tmp_path: Path) -> None:
    from beni_droid.follow_auth import set_plan_turn

    ex, writes, rec = _executor(tmp_path, [_person()])
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    _authorize(ex, turn=21)
    set_plan_turn(22)  # another turn's plan cannot use (or spend) it
    await ex._start_follow({})
    assert _blocked(rec) == ["follow_not_authorized"] and ex._follow_auth is not None
    async with _fresh_targets(ex.link.client):
        set_plan_turn(21)
        task = asyncio.create_task(ex._start_follow({}))
        assert await _until(lambda: ex.follow_status().get("state") in (TRACKING, HOLDING))
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        rec["events"].clear()
        await ex._start_follow({})  # the same turn again: already spent
        assert _blocked(rec) == ["follow_not_authorized"]
    await ex.preempt_stop(estop=False, beep=False)


# ---------------------------------------------------------------------------
# R2: binding needs INDEPENDENT visual evidence (never the voice match / solo bonus / profile copy)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_off_camera_adult_voice_never_binds_the_only_visible_person(tmp_path: Path) -> None:
    """Sam speaks off camera; the only visible person is a child. The real speaker locator's solo-candidate bonus binds
    Sam's voice to that child and `person_identity` copies Sam's profile age ("adult") into the candidate. Without
    independent visual evidence the follow refuses: nothing moves, no posture change."""
    rt, writes, rec = _runtime(tmp_path, [_person(cx=0.55, d=4.5, h=0.30)])
    ex = rt.executor
    try:
        async with _fresh_targets(rt.link.client):
            await rt.process_text_command("follow me", source="robot_mic", voice_identity=SAM_VID)
            await _until(lambda: bool(_blocked(rec)) or ex.follow_status().get("state") in (TRACKING, HOLDING), 3.0)
            await asyncio.sleep(0.3)
            spoken = [e for e in rec["events"] if e.get("type") == "speaker_identified"]
            assert spoken and spoken[-1]["speaker"]["target_id"] == 101  # the voice WAS attributed to the child
            assert not _moved(writes), "followed a person bound only by the voice match"
            assert ex.follow_status().get("state") in (None, ENDED)
            assert "no_visual_identity" in _blocked(rec)
            assert not rec["stood"]
    finally:
        await _close_runtime(rt)


@pytest.mark.asyncio
async def test_r2_profile_age_in_the_candidate_never_counts(tmp_path: Path) -> None:
    ex, writes, rec = _executor(tmp_path, [_person()])
    _authorize(ex, turn=5)
    _sim_sees(ex, age_group="child")  # what the image says
    _locator(ex, **SAM_MATCH, candidates=[{"target_id": 101, "age_group": "adult", "match_source": "voice+video"}])
    await ex._start_follow({})
    assert not _moved(writes) and ex.motion_core._holder is None
    assert "no_visual_identity" in _blocked(rec)


@pytest.mark.asyncio
async def test_r2_the_simulator_identity_never_applies_on_the_physical_robot(tmp_path: Path) -> None:
    from beni_droid.follow_identity import visual_identity_evidence

    ex, writes, rec = _executor(tmp_path, [_person()], physical=True, follow_physical=True)
    _authorize(ex, turn=5)
    _sim_sees(ex)
    ev, _, why = visual_identity_evidence(ex, 101)
    assert ev is None and "no voice-independent visual identity" in why
    _locator(ex, **SAM_MATCH)
    await ex._start_follow({})
    assert "no_visual_identity" in _blocked(rec) and not _moved(writes) and not rec["stood"]


def test_r2_the_sim_visual_identity_hook_is_refused_off_the_simulator(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from beni_droid.app import create_app
    from beni_droid.config import DroidConfig

    cfg = DroidConfig(data_dir=tmp_path, start_simulator=False, auto_hunt=False, engine="reflex", skip_startup_warmup=True)
    with TestClient(create_app(cfg)) as client:
        for body in ({"sim_visual_identity": {"target_id": 101, "person_id": "sam", "age_group": "adult"}},
                     {"sim_speaker": "sam"}, {"sim_transcript": "follow me"}):
            r = client.post("/api/action", json={"cmd": "follow_me", "args": {}, **body})
            assert r.status_code == 403, (body, r.status_code)


# ---------------------------------------------------------------------------
# R3: unknown bearing -> whole frame neutral; source="follow" without a binding -> rejected
# ---------------------------------------------------------------------------


def _core() -> tuple[MotionCore, dict[str, Any]]:
    st: dict[str, Any] = {"targets": [], "age": 0.05}
    link = SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=True)

    class Sink:
        def write(self, frame: Any, **_kw: Any) -> dict[str, Any]:
            return {"t": frame.t, "delivered": True, "seq": frame.seq}

    core = MotionCore(link=link, sink=Sink(), targets=lambda: st["targets"], targets_age=lambda: st["age"],
                      telemetry_problem=lambda: "", is_physical=lambda: True, geofence_enabled=lambda: False)
    return core, st


def test_r3_unknown_bearing_of_the_followed_person_makes_the_whole_frame_neutral() -> None:
    core, st = _core()
    lease = core.acquire("follow", bind_task=False)
    lease.follow_target, lease.follow_identity = 101, "sam"
    st["targets"] = [_person(cx=None, d=4.0)]  # the bound adult at 4 m, bearing lost
    for _ in range(5):
        core.set_sticks(lease=lease, ly=0.3, turn=0.3, source=FOLLOW_SOURCE)
        f = core.step()
        assert f.is_neutral, f
    assert any("bearing unknown" in c for c in f.clamps), f.clamps
    core.close()


def test_r3_a_follow_command_without_a_binding_is_rejected_not_ordinary_drive() -> None:
    core, st = _core()
    lease = core.acquire("follow", bind_task=False)  # no follow_target
    st["targets"] = []  # nobody in view: ordinary drive would move
    for _ in range(5):
        core.set_sticks(lease=lease, ly=0.3, turn=0.3, source=FOLLOW_SOURCE)
        f = core.step()
        assert f.is_neutral, f
    assert any("no bound follow target" in c for c in f.clamps), f.clamps
    core.set_sticks(lease=lease, ly=0.3, source="drive")  # negative control: the same scene as ordinary drive moves
    assert core.step().ly > 0.0
    core.close()


# ---------------------------------------------------------------------------
# R4: grace deadline before reacquisition; a returning id needs fresh independent identity
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.t = 10.0

    def __call__(self) -> float:
        return self.t


def _obs(target: Any, age: float = 0.1, evidence: Any = None, evidence_age_s: float | None = None) -> Observation:
    o = Observation(target=target, targets_age_s=age)
    o.evidence = evidence  # plain attributes: the reviewed head's Observation simply ignores them
    o.evidence_age_s = age if evidence_age_s is None else evidence_age_s
    return o


def test_r4_the_grace_deadline_is_checked_before_a_reacquisition() -> None:
    clk = Clock()
    m = FollowMachine(101, "sam", clock=clk)
    assert m.step(_obs(_person(), evidence=_evidence())).state == TRACKING
    clk.t = 10.05
    assert m.step(_obs(None)).state == LOST_GRACE
    clk.t = 13.05  # no step in between (a stalled loop): back 3 s after the loss, with good evidence
    s = m.step(_obs(_person(d=4.0), evidence=_evidence()))
    assert s.ended and m.end_reason == "lost", (s, m.end_reason)
    assert s.v_mps == 0.0


@pytest.mark.parametrize("evidence,evidence_age", [(None, None), ("old", 1.5), ("child", None), ("rose", None)])
def test_r4_a_returning_tracker_id_without_fresh_independent_identity_ends_the_follow(evidence: Any, evidence_age: Any) -> None:
    clk = Clock()
    m = FollowMachine(101, "sam", clock=clk)
    assert m.step(_obs(_person(), evidence=_evidence())).state == TRACKING
    clk.t = 10.5
    assert m.step(_obs(None)).state == LOST_GRACE
    clk.t = 11.5  # within the 2 s grace; nebi reports no known_identity on the returning id
    ev = {None: None, "old": _evidence(), "child": _evidence(age_group="child"), "rose": _evidence(person="rose")}[evidence]
    s = m.step(_obs(_person(d=4.0), evidence=ev, evidence_age_s=evidence_age))  # "old": observed before the loss
    assert s.ended and s.v_mps == 0.0 and s.omega_dps == 0.0, (s, m.end_reason)


def test_r4_negative_control_fresh_identity_after_the_loss_resumes() -> None:
    clk = Clock()
    m = FollowMachine(101, "sam", clock=clk)
    m.step(_obs(_person(), evidence=_evidence()))
    clk.t = 10.5
    m.step(_obs(None))
    clk.t = 11.5
    assert m.step(_obs(_person(d=4.0), evidence=_evidence())).state in (TRACKING, HOLDING)


# ---------------------------------------------------------------------------
# R5: invalid box geometry through the real nebi decoder is unknown range / close
# ---------------------------------------------------------------------------


def _decode(*boxes: tuple[int, float, float]) -> list[Any]:
    """Run nebi's installed `/data/tracking/target_data` decoder on (id, cx, height) boxes."""
    snap = RobotTelemetrySnapshot()
    items = [SimpleNamespace(id=tid, reserved_state_flags=0, target_state=0, center_pos_x=cx, center_pos_y=0.5, width=0.2, height=h)
             for tid, cx, h in boxes]
    TOPIC_DECODERS[TARGETS_TOPIC](snap, SimpleNamespace(targets=items))
    return list(snap.targets)


def _follow_core(targets: list[Any]) -> tuple[MotionCore, Any]:
    core, st = _core()
    st["targets"] = targets
    lease = core.acquire("follow", bind_task=False)
    lease.follow_target, lease.follow_identity = 101, "sam"
    return core, lease


@pytest.mark.parametrize("h", [0.0, 0.05, float("nan"), 1.5])
def test_r5_an_invalid_followed_box_never_ranges_far_through_the_real_decoder(h: float) -> None:
    targets = _decode((101, 0.5, h))
    if h == 0.0:
        assert targets[0].distance_m == pytest.approx(16.88)  # nebi's fabricated range
    cmd = FollowPolicy().command(targets[0])
    assert cmd.v_mps == 0.0 and cmd.range_m is None, cmd  # unknown range holds (the reviewed head: 0.30 m/s)
    core, lease = _follow_core(targets)
    for _ in range(5):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert f.ly == 0.0 and any("within 1.40 m" in c for c in f.clamps), f.clamps
    core.close()


def test_r5_an_unrangeable_bystander_is_close_through_the_real_decoder() -> None:
    targets = _decode((101, 0.5, 0.5), (7, 0.97, 0.0))  # Sam 2.7 m ahead; a bystander far right with a zero box
    assert targets[1].distance_m == pytest.approx(16.88)
    core, lease = _follow_core(targets)
    for _ in range(5):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert f.ly == 0.0 and any("within 1.40 m" in c for c in f.clamps), f.clamps
    core.close()
    core, lease = _follow_core(_decode((101, 0.5, 0.5), (7, 0.97, 0.4)))  # negative control: a valid box out there
    for _ in range(40):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert f.ly > 0.0, f.clamps
    core.close()


# ---------------------------------------------------------------------------
# R6: only explicit first-person requests (reflex and LLM plans)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phrase,cmd", [
    ("stop follow me", "stop_follow"), ("stop following me", "stop_follow"), ("don't follow me", "stop_follow"),
    ("cancel follow me", "stop_follow"),
    ("who should I follow", None), ("follow the child", None), ("follow Kit", None), ("follow me?", None),
    ("follow", None), ("heel", None),
    ("follow me", "follow_me"), ("follow me please", "follow_me"), ("come with me", "follow_me"), ("Hey Beni, follow me.", "follow_me"),
])
def test_r6_reflex_plans_follow_me_only_for_explicit_first_person_requests(phrase: str, cmd: str | None) -> None:
    plan = _match_reflex(phrase)
    got = plan.actions[0].cmd if plan is not None and plan.actions else None
    assert got == cmd, (phrase, got)


def test_r6_the_explicit_request_check() -> None:
    from beni_droid.follow_auth import explicit_follow_request, mint_follow_authorization

    for ok in ("follow me", "Follow me please", "please follow me", "come with me", "Beni, follow me", "okay beni follow me now"):
        assert explicit_follow_request(ok) == "", ok
    for bad in ("stop follow me", "don't follow me", "do not follow me", "who should I follow", "follow the child", "follow Kit",
                "follow me?", "can you follow me", "follow", "never follow me", "[NPC Resume] follow_me", "[Deck] follow_me", ""):
        assert explicit_follow_request(bad), bad
    for vid, ok in ((SAM_VID, True), ({"speaker_id": "rose", "tier": "family"}, True), ({"speaker_id": "kit", "tier": "family"}, False),
                    ({"speaker_id": "sam", "tier": "owner_maybe"}, False), ({"speaker_id": "", "tier": "other"}, False),
                    ({"speaker_id": "rose", "tier": "owner_high"}, False), (None, False)):
        auth, why = mint_follow_authorization(transcript="follow me", voice_identity=vid, turn_id=3, source="robot_mic")
        assert (auth is not None) == ok, (vid, why)
    assert mint_follow_authorization(transcript="follow me", voice_identity=SAM_VID, turn_id=3, source="text")[0] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance,moves", [("follow the child", False), ("who should I follow", False), ("stop follow me", False),
                                             ("follow me", True)])
async def test_r6_an_llm_follow_me_runs_only_if_the_utterance_itself_was_explicit(tmp_path: Path, utterance: str, moves: bool) -> None:
    rt, writes, rec = _runtime(tmp_path, [_person()])
    ex = rt.executor
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)

    async def _llm_plan(text: str, **_kw: Any) -> DroidPlan:  # whatever the LLM decided
        return DroidPlan(transcript=text, mood="happy", beep_style="happy", actions=[DroidAction("follow_me", {"mode": "trail"})], route="llm")

    rt.brain.plan = _llm_plan  # type: ignore[method-assign]
    try:
        async with _fresh_targets(rt.link.client):
            await rt.process_text_command(utterance, source="robot_mic", voice_identity=SAM_VID)
            started = await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes), 2.0 if moves else 1.0)
            assert started == moves, (utterance, _blocked(rec))
            if not moves:
                # Review 4: "stop follow me" never reaches the executor (the voice gate refuses the whole turn at the
                # chokepoint); the others are refused by the follow authorization.
                gated = utterance == "stop follow me"
                assert (_blocked(rec) == [] if gated else "follow_not_authorized" in _blocked(rec)) and not rec["stood"]
    finally:
        await _close_runtime(rt)


# ---------------------------------------------------------------------------
# R7: a valid blocked/stalled verdict is honoured whatever the target box size
# ---------------------------------------------------------------------------


class _Reflex:
    def __init__(self, blocked: bool, stalled_s: float = 0.0) -> None:
        self.cl = SimpleNamespace(valid=True, blocked_front=blocked, reason="front blocked" if blocked else "")
        self.stalled_s = stalled_s

    def reset(self, *_a: Any) -> None:
        return None

    def update(self, *_a: Any, **_k: Any) -> tuple[Any, Any]:
        return None, self.cl


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked,stalled_s", [(True, 0.0), (False, 1.0)])
async def test_r7_a_big_target_box_never_suppresses_a_blocked_or_stalled_verdict(tmp_path: Path, blocked: bool, stalled_s: float) -> None:
    ex, writes, rec = _executor(tmp_path, [_person(d=2.7, h=0.50)], guard=True)
    ex._force_visual_guard = True
    ex.visual_reflex = _Reflex(blocked, stalled_s)
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    _authorize(ex, turn=9)
    async with _fresh_targets(ex.link.client):
        task = asyncio.create_task(ex._start_follow({}))
        await _until(lambda: ex.follow_status().get("state") in (TRACKING, HOLDING))
        await asyncio.sleep(0.6)
        st = ex.follow_status()
        assert st.get("state") == HOLDING and str(st.get("reason", "")).startswith("obstacle"), st
        assert not any(w.get("ly", 0.0) > 1e-6 for w in writes)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# ---------------------------------------------------------------------------
# R8: enablement, mode and authorization before any posture change
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["physical_disabled", "orbit", "not_authorized"])
async def test_r8_a_disabled_or_refused_follow_sends_no_posture_or_motion(tmp_path: Path, case: str) -> None:
    ex, writes, rec = _executor(tmp_path, [_person()], physical=case == "physical_disabled")
    calls = _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    if case != "not_authorized":
        _authorize(ex, turn=4)
    else:
        with contextlib.suppress(ImportError):
            from beni_droid.follow_auth import set_plan_turn

            set_plan_turn(4)
    await ex._execute_one(DroidAction("follow_me", {"mode": "orbit" if case == "orbit" else "trail"}))
    assert not rec["stood"], "posture changed before the follow gates"
    assert not calls and not rec["turns"] and not _moved(writes)
    assert ex.motion_core._holder is None
    assert _blocked(rec)
