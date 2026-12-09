"""Follow-me policy (follow.py), state machine (follow_runner.FollowMachine) and the executor driver (run_follow):
hysteresis, unknown range holds, loss / id swap end it, never rebinds, only identified adults, voice wiring."""

from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import RobotPostureState

from beni_droid.brain import DroidAction, DroidPlan
from beni_droid.follow import FOLLOW_MAX_MPS, FollowPolicy, clamp_standoff
from beni_droid.follow_runner import (
    ENDED,
    HOLDING,
    LOST_GRACE,
    TRACKING,
    FollowMachine,
    Observation,
    follow_mode,
    follow_refusal,
)
from beni_droid.follow_auth import mint_follow_authorization, set_plan_turn
from beni_droid.follow_identity import VisualIdentityEvidence
from beni_droid.motion_core import FOLLOW_SOURCE, ambient_lease, set_ambient_lease
from beni_droid.speaker_locator import SpeakerMatch

TARGETS_TOPIC = "/data/tracking/target_data"


def _person(cx: float | None = 0.5, d: float | None = 2.6, tid: int = 101, **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, cy=0.5, distance_m=d, target_id=tid, width=0.2, height=0.45, **kw)


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


def test_hysteresis_standoff_and_resume() -> None:
    p = FollowPolicy()
    assert p.command(_person(d=2.2)).v_mps == 0.0  # starts holding: needs >= 2.3 m to start
    c = p.command(_person(d=2.3))
    assert c.v_mps == pytest.approx(0.15) and c.hold == ""
    assert p.command(_person(d=2.1)).v_mps == pytest.approx(0.05)  # advancing continues down to the standoff
    c = p.command(_person(d=2.0))
    assert c.v_mps == 0.0 and c.hold == "standoff"
    assert p.command(_person(d=2.25)).v_mps == 0.0  # inside the hysteresis band: still holding
    assert p.command(_person(d=2.35)).v_mps > 0.0
    assert p.command(_person(d=9.0)).v_mps == pytest.approx(FOLLOW_MAX_MPS)


@pytest.mark.parametrize("d", [None, 0.0, float("nan"), "x"])
def test_unknown_range_holds(d: Any) -> None:
    p = FollowPolicy()
    assert p.command(_person(d=3.0)).v_mps > 0.0
    c = p.command(SimpleNamespace(label="person", cx=0.5, distance_m=d, height=None))
    assert c.v_mps == 0.0 and c.hold == "range unknown" and c.range_m is None
    assert not p.advancing  # the next known range must clear the resume threshold again


def test_translate_only_when_centred_and_turn_is_capped() -> None:
    p = FollowPolicy()
    c = p.command(_person(cx=0.95, d=3.0))
    assert c.v_mps == 0.0 and c.omega_dps == pytest.approx(-40.0) and c.hold == "centring"
    c = p.command(_person(cx=0.6, d=3.0))
    assert c.v_mps > 0.0 and -40.0 <= c.omega_dps < 0.0
    c = p.command(_person(cx=None, d=3.0))
    assert c.v_mps == 0.0 and c.omega_dps == 0.0 and c.hold == "bearing unknown"


def test_smaller_range_evidence_wins() -> None:
    p = FollowPolicy()
    assert p.command(_person(d=3.0), obstacle_cm=120).v_mps == 0.0  # the ultrasonic says 1.2 m straight ahead
    assert p.command(SimpleNamespace(label="person", cx=0.5, distance_m=3.0, height=0.97)).v_mps == 0.0  # box fills frame


def test_standoff_clamp() -> None:
    assert clamp_standoff(1.2) == 2.0 and clamp_standoff(2.5) == 2.5 and clamp_standoff(9) == 3.0
    assert clamp_standoff(None) == 2.0 and clamp_standoff("far") == 2.0 and clamp_standoff(float("inf")) == 2.0
    p = FollowPolicy(1.0)
    assert p.standoff_m == 2.0 and p.resume_m == pytest.approx(2.3)


def test_modes_map_to_trail_and_orbit_lead_parallel_are_refused() -> None:
    for m in (None, "", "trail", "behind", "TRAIL", "whatever"):
        assert follow_mode(m) == ("trail", "")
    for m in ("orbit", "circle", "lead", "front", "parallel", "side", "spotlight"):
        mode, why = follow_mode(m)
        assert mode == "" and why


def test_only_identified_adults_may_be_followed() -> None:
    for adult in ("sam", "Rose", "pat", "dad", "mum", "nanna"):
        assert follow_refusal(adult) == "", adult
    for child in ("kit", "milo", "mylo"):
        assert "not an adult" in follow_refusal(child)
    for nobody in (None, "", "guest", "stranger", "person_7", "unknown", "bob"):
        assert "not identified" in follow_refusal(nobody)
    assert "child" in follow_refusal("sam", visual_age_group="child")


# ---------------------------------------------------------------------------
# state machine (injected clock)
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _machine(**kw: Any) -> tuple[FollowMachine, Clock]:
    clk = Clock()
    return FollowMachine(101, "sam", clock=clk, **kw), clk


def _obs(target: Any = None, age: float = 0.1, **kw: Any) -> Observation:
    # R2/R4: binding and reacquisition need independent visual identity; these machine tests see Sam, an adult.
    if target is not None and "evidence" not in kw:
        kw["evidence"] = VisualIdentityEvidence(getattr(target, "target_id", None), "sam", "adult", "test")
        kw.setdefault("evidence_age_s", age)
    return Observation(target=target, targets_age_s=age, **kw)


def test_binding_without_the_target_in_view_ends() -> None:
    m, _ = _machine()
    s = m.step(_obs(None))
    assert s.ended and m.end_reason == "not in view"


def test_loss_grace_is_neutral_and_ends_the_follow() -> None:
    m, clk = _machine()
    assert m.step(_obs(_person(d=3.0))).state == TRACKING
    clk.t += 0.05
    s = m.step(_obs(None))
    assert s.state == LOST_GRACE and s.v_mps == 0.0 and s.omega_dps == 0.0
    clk.t += 1.0
    s = m.step(_obs(_person(d=3.0), age=0.7))  # back, but stale: still lost
    assert s.state == LOST_GRACE and s.v_mps == 0.0 and s.omega_dps == 0.0
    clk.t += 1.0
    s = m.step(_obs(None))
    assert s.ended and m.end_reason == "lost"


def test_the_same_id_back_within_the_grace_resumes_from_holding() -> None:
    m, clk = _machine()
    m.step(_obs(_person(d=3.0)))
    clk.t += 0.5
    assert m.step(_obs(None)).state == LOST_GRACE
    clk.t += 1.0
    s = m.step(_obs(_person(d=2.2)))  # back inside the resume range: holds (no stop-go)
    assert s.state == HOLDING and s.v_mps == 0.0
    clk.t += 0.1
    assert m.step(_obs(_person(d=2.6))).state == TRACKING


def test_identity_swap_on_the_bound_id_ends_it() -> None:
    m, clk = _machine()
    m.step(_obs(_person(d=3.0, known_identity="sam")))
    clk.t += 0.05
    s = m.step(_obs(_person(d=3.0, known_identity="kit")))
    assert s.ended and m.end_reason == "identity changed"


@pytest.mark.parametrize("kw,reason", [({"stop": True}, "stop"), ({"lease_ok": False}, "revoked"), ({"tilted": True}, "tilt")])
def test_stop_revocation_and_tilt_end_it(kw: dict[str, Any], reason: str) -> None:
    m, clk = _machine()
    m.step(_obs(_person(d=3.0)))
    clk.t += 0.05
    s = m.step(_obs(_person(d=3.0), **kw))
    assert s.ended and m.end_reason == reason
    assert m.step(_obs(_person(d=3.0))).ended  # ENDED is final


def test_time_limit() -> None:
    m, clk = _machine(max_duration_s=300.0)
    m.step(_obs(_person(d=3.0)))
    clk.t += 300.0
    assert m.step(_obs(_person(d=3.0))).ended and m.end_reason == "time limit"


def test_blocked_holds_then_ends_after_five_seconds() -> None:
    m, clk = _machine()
    m.step(_obs(_person(d=3.0)))
    s = m.step(_obs(_person(d=3.0), guard_hold="front blocked"))
    assert s.state == HOLDING and s.v_mps == 0.0 and s.omega_dps == 0.0  # an obstacle: hold, never escape
    clk.t += 3.0
    s = m.step(_obs(_person(d=3.0), vetoed="people: person ahead"))
    assert s.state == HOLDING and s.v_mps > 0.0  # MotionCore vetoes: keep asking, it re-checks every tick
    clk.t += 2.1
    s = m.step(_obs(_person(d=3.0), vetoed="people: person ahead"))
    assert s.ended and m.end_reason.startswith("blocked")


def test_standoff_holding_is_not_blocked() -> None:
    m, clk = _machine()
    m.step(_obs(_person(d=2.1)))
    for _ in range(100):
        clk.t += 0.1
        s = m.step(_obs(_person(d=2.1), vetoed="people: person within 1.40 m"))  # a veto while not translating
        assert s.state == HOLDING and not s.ended


# ---------------------------------------------------------------------------
# executor driver
# ---------------------------------------------------------------------------


def _executor(tmp_path: Path, targets: list[Any], *, physical: bool = False, follow_physical: bool = False) -> Any:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    tel = SimpleNamespace(pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.0, obstacle_cm=0, pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0,
                          session_odom_m=0.0, robot_state=int(RobotPostureState.BALANCING), robot_state_ts=time.monotonic(),
                          targets=list(targets), tracking_active=False, charging=False, topic_ts={TARGETS_TOPIC: time.monotonic()})
    writes: list[dict[str, float]] = []
    motion = SimpleNamespace(set_axes=lambda **kw: writes.append(kw) or 1, neutral=lambda: writes.append({"neutral": 1.0}) or 1)
    client = SimpleNamespace(telemetry=tel, motion=motion)
    link = SimpleNamespace(connected=True, is_physical=physical, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None,
                           connection_gen=1, simulator=None if physical else SimpleNamespace())
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False, follow_physical_enabled=follow_physical))
    ex._test_writes = writes
    ex.events = []

    async def _ev(e: dict[str, Any]) -> None:
        ex.events.append(e)

    async def _beep(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(synth_ms=0.0, duration_s=0.0, style="")

    async def _standing(*_a: Any, **_k: Any) -> bool:
        return True

    async def _turn(*_a: Any, **_k: Any) -> None:
        return None

    ex._on_event = _ev
    ex.emit_beep = _beep
    ex._drive_turn = _turn
    ex._ensure_standing = _standing
    # R1/R2: a follow needs this turn's authorization (Sam said "follow me") and, in the simulator, an injected visual
    # identity for target 101 (ignored off the simulator).
    _authorize(ex)
    ex.set_sim_visual_identity(101, "sam", "adult")
    return ex


FOLLOW_TURN = 7


def _authorize(ex: Any, *, speaker: str = "sam", tier: str = "owner_high", transcript: str = "follow me",
               turn: int = FOLLOW_TURN) -> Any:
    """Mint the spoken turn's follow authorization and make `turn` this task's plan turn."""
    auth, why = mint_follow_authorization(transcript=transcript, voice_identity={"speaker_id": speaker, "tier": tier},
                                          turn_id=turn, source="robot_mic")
    ex.grant_follow_authorization(auth)
    set_plan_turn(turn)
    return auth


def _locator(ex: Any, **match_kw: Any) -> list[int]:
    calls: list[int] = []

    async def _locate(*_a: Any, **_k: Any) -> SpeakerMatch:
        calls.append(1)
        return SpeakerMatch(**match_kw)

    ex.speaker_locator = SimpleNamespace(locate_speaker=_locate)
    return calls


@contextlib.asynccontextmanager
async def _fresh_targets(ex: Any):  # the robot keeps reporting its detections
    async def _pump() -> None:
        while True:
            ex.link.client.telemetry.topic_ts[TARGETS_TOPIC] = time.monotonic()
            await asyncio.sleep(0.02)

    task = asyncio.create_task(_pump())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _until(pred: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached")


def _blocked(ex: Any) -> list[str]:
    return [e.get("reason") for e in ex.events if e.get("type") == "action_blocked" and e.get("cmd") == "follow_me"]


def _sam(tid: int = 101, **kw: Any) -> dict[str, Any]:
    return {"found": True, "target_id": tid, "person_id": "sam", "bearing_x": 0.0, **kw}


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker,tier,match_kw,visual,reason", [
    # who SPOKE (voiceprint) decides the authorization (R1): children, strangers, guests, doubtful tiers never mint one
    ("kit", "family", _sam(), ("sam", "adult"), "follow_not_authorized"),
    ("milo", "family", _sam(), ("sam", "adult"), "follow_not_authorized"),
    ("", "other", _sam(), ("sam", "adult"), "follow_not_authorized"),  # a stranger
    ("guest", "family", _sam(), ("sam", "adult"), "follow_not_authorized"),
    ("sam", "owner_maybe", _sam(), ("sam", "adult"), "follow_not_authorized"),  # voice match in doubt
    # the caller must be bound in view (never the largest detection)
    ("sam", "owner_high", {"found": False, "reason": "no voice match"}, ("sam", "adult"), "caller_not_identified"),
    ("sam", "owner_high", {"found": True, "ambiguous": True, "target_id": 101, "person_id": "sam", "reason": "two similar"},
     ("sam", "adult"), "caller_not_identified"),
    # who is SEEN decides the binding (R2): independent visual identity, never the voice match or a profile copy
    ("sam", "owner_high", _sam(candidates=[{"target_id": 101, "age_group": "adult"}]), ("sam", "child"), "no_visual_identity"),
    ("sam", "owner_high", _sam(), ("rose", "adult"), "no_visual_identity"),
    ("sam", "owner_high", _sam(), None, "no_visual_identity"),
])
async def test_children_strangers_and_unidentified_callers_are_refused(tmp_path: Path, speaker: str, tier: str, match_kw: dict[str, Any],
                                                                       visual: tuple[str, str] | None, reason: str) -> None:
    ex = _executor(tmp_path, [_person(d=3.0), _person(cx=0.2, d=3.5, tid=7)])
    _authorize(ex, speaker=speaker, tier=tier)
    ex._sim_visual_identity.clear()
    if visual is not None:
        ex.set_sim_visual_identity(101, *visual)
    stood: list[int] = []

    async def _standing(*_a: Any, **_k: Any) -> bool:
        stood.append(1)
        return True

    ex._ensure_standing = _standing
    _locator(ex, **match_kw)
    await ex._start_follow({"mode": "trail"})
    assert reason in _blocked(ex)
    assert ex.motion_core._holder is None and ex.follow_status()["state"] == ENDED
    assert not any(abs(w.get("ly", 0.0)) > 1e-6 for w in ex._test_writes)
    assert not stood  # refused before any posture change (R8)


@pytest.mark.asyncio
async def test_multi_person_bind_without_a_locator_is_refused(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0), _person(cx=0.3, d=3.0, tid=7)])
    ex.speaker_locator = None
    await ex._start_follow({})
    assert "caller_not_identified" in _blocked(ex) and ex.motion_core._holder is None


@pytest.mark.asyncio
async def test_orbit_is_refused_before_binding(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    calls = _locator(ex, **_sam())
    await ex._start_follow({"mode": "orbit"})
    assert "follow_mode_refused" in _blocked(ex) and not calls


@pytest.mark.asyncio
async def test_physical_robot_needs_the_explicit_enable(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)], physical=True)
    calls = _locator(ex, **_sam())
    await ex._start_follow({})
    assert "follow_disabled" in _blocked(ex) and not calls
    # Enabled: past the enable gate, but the physical backend has no voice-independent visual identity (R2), and the
    # simulator's injected identity never applies off the simulator: refused, nothing moves.
    ex2 = _executor(tmp_path / "b", [_person(d=3.0)], physical=True, follow_physical=True)
    calls2 = _locator(ex2, **_sam())
    async with _fresh_targets(ex2):
        await ex2._start_follow({})
    assert calls2 and "no_visual_identity" in _blocked(ex2) and ex2.motion_core._holder is None
    assert not any(abs(w.get("ly", 0.0)) > 1e-6 for w in ex2._test_writes)


async def _start(ex: Any, args: dict[str, Any] | None = None, *, ambient: Any = None) -> asyncio.Task[Any]:
    async def _run() -> Any:
        if ambient is not None:
            set_ambient_lease(ambient)
        return await ex._start_follow(dict(args or {"mode": "trail", "distance_m": 1.2}))

    task = asyncio.create_task(_run())
    await _until(lambda: ex.follow_status().get("state") in (TRACKING, HOLDING))
    return task


@pytest.mark.asyncio
async def test_follow_advances_through_motion_core_and_clears_the_target_in_finally(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **_sam())
    core = ex.motion_core
    standing = core.acquire("posture", bind_task=False, preempt=True)  # as _ensure_standing leaves it: the task's ambient lease
    async with _fresh_targets(ex):
        task = await _start(ex, ambient=standing)
        assert standing.follow_target == 101 and standing.follow_identity == "sam"  # the follow shares the ambient lease
        assert ex.follow_status()["standoff_m"] == 2.0  # the LLM's 1.2 m was clamped
        await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in ex._test_writes))
        assert core.last_frame.source == FOLLOW_SOURCE
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert standing.follow_target is None and standing.follow_identity is None
    assert ex.follow_status()["state"] == ENDED
    # a nested move under the same lease after the follow: strict people rule (the person is in the cone)
    core.set_target(0.3, 0.0, lease=standing, source="drive")
    assert core.step().ly == 0.0


@pytest.mark.asyncio
async def test_nested_non_follow_commands_never_get_the_exemption_during_a_follow(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **_sam())
    async with _fresh_targets(ex):
        task = await _start(ex)
        lease = ex.motion_core._holder
        assert lease is not None and lease.follow_target == 101
        ex.motion_core.set_target(0.3, 0.0, lease=lease, source="escape")
        assert ex.motion_core.step().ly == 0.0
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_loss_ends_and_never_rebinds_to_another_id(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **_sam())
    async with _fresh_targets(ex):
        task = await _start(ex)
        lease = ex.motion_core._holder
        await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in ex._test_writes))
        bound: set[Any] = set()
        ex.link.client.telemetry.targets = [_person(d=3.0, tid=202)]  # someone else stands where Sam was
        n0 = len(ex._test_writes)
        while not task.done():
            bound.add(lease.follow_target)
            await asyncio.sleep(0.01)
        res = task.result()
    assert ex.follow_status()["reason"] == "lost" and "target_lost" in _blocked(ex)
    assert res["ended"] == "lost"
    assert bound <= {101, None} and lease.follow_target is None  # bound to 101 until the end, never to 202
    after = ex._test_writes[n0 + 1:]  # one tick may already have read the old targets
    assert after and not any(abs(w.get("ly", 0.0)) > 1e-6 for w in after)


@pytest.mark.asyncio
async def test_identity_swap_ends_the_follow(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0, known_identity="sam")])
    _locator(ex, **_sam())
    async with _fresh_targets(ex):
        task = await _start(ex)
        ex.link.client.telemetry.targets = [_person(d=3.0, known_identity="kit")]
        res = await asyncio.wait_for(task, timeout=2.0)
    assert res["ended"] == "identity changed" and "identity_changed" in _blocked(ex)


@pytest.mark.asyncio
async def test_stop_revokes_and_the_follow_ends(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **_sam())
    async with _fresh_targets(ex):
        task = await _start(ex)
        lease = ex.motion_core._holder
        await ex.preempt_stop(estop=False, beep=False)
        res = await asyncio.wait_for(task, timeout=2.0)
    assert res["ended"] in ("stop", "revoked") and not lease.valid
    assert lease.follow_target is None
    assert ex.motion_core.step().is_neutral


@pytest.mark.asyncio
async def test_manual_preempts_and_follow_never_reacquires(tmp_path: Path) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **_sam())
    async with _fresh_targets(ex):
        task = await _start(ex)
        manual = ex.manual_lease()
        assert manual is not None
        res = await asyncio.wait_for(task, timeout=2.0)
        await asyncio.sleep(0.2)
        assert res["ended"] == "revoked"
        assert ex.motion_core._holder is manual  # the follow never took motion back


@pytest.mark.asyncio
@pytest.mark.parametrize("next_plan", [[DroidAction("stop_follow", {})], [DroidAction("turn", {"direction": "left", "degrees": 10})],
                                       [DroidAction("come_here", {})], [DroidAction("stop", {})]])
async def test_any_new_action_plan_cancels_the_follow(tmp_path: Path, next_plan: list[DroidAction]) -> None:
    ex = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **_sam())
    async with _fresh_targets(ex):
        await ex.execute_plan(DroidPlan(transcript="follow me", actions=[DroidAction("follow_me", {"mode": "trail"})]), turn_id=FOLLOW_TURN)
        await _until(lambda: ex.follow_status().get("state") in (TRACKING, HOLDING))
        follow_task = ex._active_task
        await ex.execute_plan(DroidPlan(transcript="next", actions=next_plan))
        await _until(follow_task.done)
        await _until(lambda: ex.follow_status().get("state") == ENDED)
        if next_plan[0].cmd == "stop_follow":
            await _until(lambda: ex.follow_status().get("neutral_confirmed") is not None)
            assert ex.follow_status()["neutral_confirmed"] is True
            assert any(e.get("type") == "follow_stopped" for e in ex.events)
    assert ambient_lease() is None or ambient_lease().follow_target is None
