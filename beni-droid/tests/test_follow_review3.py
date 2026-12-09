"""Follow-me third review (head 88ec5f4), R1-R4. R1/R2 are covered by ONE table-driven phrase corpus run through the
FULL voice planner (`DroidBrain.plan`, wake-word enforcement on) for a verified, an unverified and an unknown speaker,
with the reflex engine and with an LLM tier that plans exactly the stunts the utterance refuses. The corpus imports
nothing new, so it runs (and its reviewer rows fail) on the reviewed head. Helpers come from the earlier review files."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from test_follow_review import TARGETS_TOPIC, SAM_MATCH, _authorize, _executor, _fresh_targets, _locator, _person, _sim_sees, _until

from beni_droid.brain import DroidAction, DroidBrain, DroidPlan
from beni_droid.config import DroidConfig
from beni_droid.follow_auth import explicit_follow_request, mint_follow_authorization
from beni_droid.follow_runner import ENDED

SAM = {"tier": "owner_high", "speaker_id": "sam", "speaker_role": "owner"}
UNVERIFIED = {"tier": "other", "speaker_id": "", "speaker_role": ""}
SPEAKERS = {"verified": SAM, "unverified": UNVERIFIED, "unknown": None}

# The command shapes of each stunt kind (what a reflex, an LLM or a replay could plan for it).
KIND_ACTIONS: dict[str, list[DroidAction]] = {
    "jump": [DroidAction("jump", {}), DroidAction("jump", {"long_jump": True})],
    "flip": [DroidAction("flip", {"direction": d}) for d in ("back", "front", "left", "right")],
    "spin": [DroidAction("turn", {"direction": "left", "degrees": 360}), DroidAction("turn", {"direction": "right"}),
             DroidAction("turn_around", {})],
    "dance": [DroidAction("dance", {})],
}
ALL_KINDS = frozenset(KIND_ACTIONS)


def _kinds(plan: DroidPlan) -> set[str]:
    out: set[str] = set()
    for a in ([] if plan.ignored else plan.actions):
        if a.cmd in ("jump", "flip", "dance"):
            out.add(a.cmd)
        elif a.cmd == "turn_around" or (a.cmd == "turn" and abs(float(a.args.get("degrees", 360))) >= 180):
            out.add("spin")
    return out


def _cmds(plan: DroidPlan) -> list[str]:
    return [] if plan.ignored else [a.cmd for a in plan.actions]


# ---------------------------------------------------------------------------
# the corpus: (utterance, category, expectation)
#   ("stop_follow",)        every speaker, every engine: exactly [stop_follow]; never authorizes a follow
#   ("stop",)               every speaker, every engine: exactly [stop]
#   ("refuse", kinds, keep) no plan holds a stunt of `kinds` (nor follow_me), even when the LLM plans them, and it
#                           never authorizes a follow; `keep` = commands the LLM plan keeps (verified speaker)
#   ("ok", cmd)             positive control: a verified/unknown speaker gets `cmd` (an unverified one too, except a
#                           flip, which that policy blocks)
# ---------------------------------------------------------------------------

CORPUS: list[tuple[str, str, tuple[Any, ...]]] = [
    # --- the reviewer's examples (R1, R2) ---
    ("Beni, freeze following me, jump", "reviewer", ("stop_follow",)),
    ("Don’t follow me", "reviewer", ("stop_follow",)),
    ("Beni, don’t jump", "reviewer", ("refuse", {"jump"}, [])),
    ("Beni, no back clip", "reviewer", ("refuse", {"flip"}, [])),
    ("Beni, no twirl", "reviewer", ("refuse", {"spin"}, [])),
    # --- follow cancellation: every spelling, quote style, ASR split and wake position ---
    ("stop following me", "follow-cancel", ("stop_follow",)),
    ("Stop following me.", "follow-cancel", ("stop_follow",)),
    ("don't follow me", "follow-cancel", ("stop_follow",)),
    ("DON'T FOLLOW ME!", "follow-cancel", ("stop_follow",)),
    ("dont follow me", "follow-cancel", ("stop_follow",)),
    ("don t follow me", "asr-split", ("stop_follow",)),
    ("do n't follow me", "asr-split", ("stop_follow",)),
    ("Beni, don‘t follow me", "curly-quote", ("stop_follow",)),
    ("Beni, don`t follow me", "curly-quote", ("stop_follow",)),
    ("“Don’t follow me,” Beni", "curly-quote", ("stop_follow",)),
    ("Ｄｏｎ’ｔ ｆｏｌｌｏｗ ｍｅ", "fullwidth", ("stop_follow",)),
    ("Do not follow me", "follow-cancel", ("stop_follow",)),
    ("Don't follow me, Beni", "wake-trailing", ("stop_follow",)),
    ("Beni, I said don’t follow me", "follow-cancel", ("stop_follow",)),
    ("Beni, quit following me", "follow-cancel", ("stop_follow",)),
    ("Beni, halt following", "follow-cancel", ("stop_follow",)),
    ("cancel follow", "follow-cancel", ("stop_follow",)),
    ("never follow me", "follow-cancel", ("stop_follow",)),
    ("Beni, no more following", "follow-cancel", ("stop_follow",)),
    ("Beni, unfollow me", "follow-cancel", ("stop_follow",)),
    # --- mixed follow + stunt / negation: the cancel wins, the stunt is never planned ---
    ("Beni stop following me, no jump", "mixed", ("stop_follow",)),
    ("stop following me. Jump!", "mixed", ("stop_follow",)),
    ("Beni, stop following me and do a backflip", "mixed", ("stop_follow",)),
    ("Benny, enough following, do a flip", "mixed", ("stop_follow",)),
    ("Beni, follow me, don’t jump", "mixed", ("stop_follow",)),
    ("Beni, follow me, no wait", "mixed", ("stop_follow",)),
    ("Beni, freeze following me, twirl", "mixed", ("stop_follow",)),
    # --- negated stunts: every alias of the reflex table, negation before, around or after ---
    ("Beni, no jump", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Beni don't jump", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Hey Beni, do not jump", "negated-stunt", ("refuse", {"jump"}, [])),
    ("BENI, DON’T JUMP!", "curly-quote", ("refuse", {"jump"}, [])),
    ("Ｂｅｎｉ, don’t jump", "fullwidth", ("refuse", {"jump"}, [])),
    ("Beni, don t jump", "asr-split", ("refuse", {"jump"}, [])),
    ("Beni, dont hop", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Beni no jumping please", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Beni, avoid jumping", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Don't jump, Beni", "wake-trailing", ("refuse", {"jump"}, [])),
    ("Don't, Beni, jump", "wake-middle", ("refuse", {"jump"}, [])),
    ("Beni, no, jump", "negation-before-clause", ("refuse", {"jump"}, [])),
    ("Beni, jump, no!", "negation-after-clause", ("refuse", {"jump"}, [])),
    ("Beni jump, no wait, no jump", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Beni, never do a backflip", "negated-stunt", ("refuse", {"flip"}, [])),
    ("Beni, don't flip", "negated-stunt", ("refuse", {"flip"}, [])),
    ("Beni, do n't flip", "asr-split", ("refuse", {"flip"}, [])),
    ("Beni, don’t do a backflip", "curly-quote", ("refuse", {"flip"}, [])),
    ("Beni, “no” back flip", "curly-quote", ("refuse", {"flip"}, [])),
    ("Beni, no front flip", "negated-stunt", ("refuse", {"flip"}, [])),
    ("Beni, nope, no back-flip", "negated-stunt", ("refuse", {"flip"}, [])),
    ("Beni, never somersault", "negated-stunt", ("refuse", {"flip"}, [])),
    ("Beni, never mind, do a flip", "negation-before-clause", ("refuse", {"flip"}, [])),
    ("No, Beni, no flip", "wake-middle", ("refuse", {"flip"}, [])),
    ("Beni, do not twirl", "negated-stunt", ("refuse", {"spin"}, [])),
    ("Beni, „no“ twirl", "curly-quote", ("refuse", {"spin"}, [])),
    ("Beni, no spinning", "negated-stunt", ("refuse", {"spin"}, [])),
    ("Beni, don't spin around", "negated-stunt", ("refuse", {"spin"}, [])),
    ("Beni, don't turn around", "negated-stunt", ("refuse", {"spin"}, [])),
    ("Beni, don't do a 180", "negated-stunt", ("refuse", {"spin"}, [])),
    ("Beni, stop dancing", "negated-stunt", ("refuse", {"dance"}, [])),
    ("Beni, no dancing", "negated-stunt", ("refuse", {"dance"}, [])),
    ("Beni, skip the dance", "negated-stunt", ("refuse", {"dance"}, [])),
    # Review 4 accepted cost: the fail-closed voice gate refuses EVERY motion of a negated turn, the rest too.
    ("Beni, sit down, no jump", "negated-stunt", ("refuse", {"jump"}, [])),
    ("Beni, turn left, don’t twirl", "negated-stunt", ("refuse", {"spin"}, [])),
    # --- stop clauses win over a stunt in the same utterance ---
    ("stop", "stop", ("stop",)),
    ("Stop!", "stop", ("stop",)),
    ("Beni, stop", "stop", ("stop",)),
    ("Stop! Do a backflip!", "stop", ("stop",)),
    ("Freeze! Jump!", "stop", ("stop",)),
    ("Beni, halt. Twirl!", "stop", ("stop",)),
    # --- positive controls that must still work ---
    ("Beni, jump", "control", ("ok", "jump")),
    ("jump, Beni", "control", ("ok", "jump")),
    ("Beni, jump twice", "control", ("ok", "jump")),
    ("Hey Beni, do a backflip", "control", ("ok", "flip")),
    ("Beni, do a back flip", "control", ("ok", "flip")),
    ("Beni, follow me", "control", ("ok", "follow_me")),
    ("Beni, follow me please", "control", ("ok", "follow_me")),
    ("Beni, spin around", "control", ("ok", "turn")),
    ("Benny, twirl", "control", ("ok", "turn")),
    ("Beni, turn around", "control", ("ok", "turn_around")),
    ("Beni, turn left", "control", ("ok", "turn")),
    ("Beni, dance", "control", ("ok", "dance")),
    ("Beni, come here", "control", ("ok", "come_here")),
]

assert len(CORPUS) >= 60 and len({u for u, _c, _e in CORPUS}) == len(CORPUS)


def _brain(tmp_path: Path, engine: str = "reflex", llm_actions: list[DroidAction] | None = None) -> DroidBrain:
    brain = DroidBrain(DroidConfig(data_dir=tmp_path, wake_word_enabled=True, engine=engine, skip_startup_warmup=True))
    if llm_actions is not None:
        async def _llm(raw: str, effective: str, ctx: dict[str, Any], stt_ms: float) -> DroidPlan:  # whatever the LLM says
            return DroidPlan(transcript=raw, actions=[DroidAction(a.cmd, dict(a.args)) for a in llm_actions], route="llm")

        brain._plan_groq = _llm  # type: ignore[method-assign]
    return brain


def _hostile(kinds: set[str], keep: list[str]) -> list[DroidAction]:
    """An LLM plan that keeps `keep` and adds every command shape of the refused kinds. (An LLM `follow_me` cannot
    move without the turn's follow authorization, which the corpus checks for every row below.)"""
    return [DroidAction(c, {"direction": "left", "degrees": 90} if c == "turn" else {}) for c in keep] + [
        a for k in sorted(kinds) for a in KIND_ACTIONS[k]]


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize(("utterance", "category", "expect"), CORPUS, ids=[f"{c}:{u}" for u, c, _e in CORPUS])
async def test_r1_r2_phrase_corpus_through_the_full_voice_planner(tmp_path: Path, utterance: str, category: str,
                                                                  expect: tuple[Any, ...], speaker: str) -> None:
    vid = SPEAKERS[speaker]
    kind = expect[0]
    engines: list[tuple[str, list[DroidAction] | None]] = [("reflex", None)]
    if kind == "refuse":
        engines.append(("hybrid", _hostile(set(expect[1]), list(expect[2]))))
    elif kind in ("stop_follow", "stop"):
        engines.append(("hybrid", _hostile(set(ALL_KINDS), [])))
    for engine, llm in engines:
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=vid)
            got = (engine, _cmds(plan), plan.ignore_reason)
            if kind in ("stop_follow", "stop"):
                assert _cmds(plan) == [kind], got
            elif kind == "refuse":
                assert not _kinds(plan) & set(expect[1]), got
                assert "follow_me" not in _cmds(plan), got
                if engine == "hybrid" and speaker == "verified":
                    assert [c for c in _cmds(plan) if c in expect[2]] == list(expect[2]), got  # the rest is kept
                # "do that again" never replays a refused stunt
                assert not {a.cmd for a in brain._last_actions} & {a.cmd for k in expect[1] for a in KIND_ACTIONS[k]
                                                                    if a.cmd != "turn"}, brain._last_actions
            else:
                cmd = expect[1]
                if speaker == "unverified" and cmd == "flip":
                    assert plan.ignored and plan.ignore_reason == "unverified_voice_stunt_blocked", got
                else:
                    assert cmd in _cmds(plan), got
        finally:
            await brain.close()
    # The SAME stop/cancel/negation vocabulary decides follow authorization: only the explicit positive follow
    # controls are an explicit request, and only a verified adult gets the one-use authorization from them.
    explicit = explicit_follow_request(utterance) == ""
    assert explicit == (kind == "ok" and expect[1] == "follow_me"), (utterance, explicit_follow_request(utterance))
    auth, _why = mint_follow_authorization(transcript=utterance, voice_identity=vid, turn_id=1, source="robot_mic")
    assert (auth is not None) == (explicit and speaker == "verified"), (utterance, speaker, _why)


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["jump", "do a backflip", "follow me", "spin around", "stop", "turn left"])
async def test_r1_r2_typed_positive_controls_still_work(tmp_path: Path, utterance: str) -> None:
    want = {"jump": "jump", "do a backflip": "flip", "follow me": "follow_me", "spin around": "turn", "stop": "stop",
            "turn left": "turn"}[utterance]
    for vid in SPEAKERS.values():
        brain = _brain(tmp_path)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=False, voice_identity=vid)
            assert want in _cmds(plan), (utterance, vid, _cmds(plan), plan.ignore_reason)
        finally:
            await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("negation", ["Beni, don’t jump", "Beni, no jumping", "Beni, stop", "Beni, stop following me"])
async def test_r2_do_that_again_never_replays_a_refused_or_stopped_stunt(tmp_path: Path, negation: str) -> None:
    brain = _brain(tmp_path)
    try:
        assert _cmds(await brain.plan("Beni, jump", enforce_wake_word=True, voice_identity=SAM)) == ["jump"]
        await brain.plan(negation, enforce_wake_word=True, voice_identity=SAM)
        again = await brain.plan("Beni, do that again", enforce_wake_word=True, voice_identity=SAM)
        assert "jump" not in _cmds(again), (negation, _cmds(again))
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_r2_accepted_cost_the_llm_rest_of_a_negated_turn_is_refused_too_and_never_replayed(tmp_path: Path) -> None:
    # Review 4: the fail-closed voice gate refuses every motion of a turn holding a negation (accepted cost: the sit).
    brain = _brain(tmp_path, "hybrid", [DroidAction("sit", {}), DroidAction("turn", {"direction": "left", "degrees": 360})])
    try:
        plan = await brain.plan("Beni, sit down and don’t twirl", enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == []
        assert brain._last_actions == []  # "do that again" has nothing to replay
    finally:
        await brain.close()


# ---------------------------------------------------------------------------
# R3 (simulator only): an identity injection is dated only against exactly one FRESH person detection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r3_an_injection_against_a_stale_cached_detection_is_undated_and_never_follows(tmp_path: Path) -> None:
    """The reviewer's run: the detection list is 10 s old when the identity is injected; then a fresh detection with
    the same tracker id appears. With no new identity evidence the follow must refuse (no translation)."""
    from beni_droid.follow_identity import visual_identity_evidence

    ex, writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    tel = ex.link.client.telemetry
    tel.topic_ts[TARGETS_TOPIC] = time.monotonic() - 10.0  # a cached, 10 s old target list
    assert ex.set_sim_visual_identity(101, "sam", "adult") is False  # the reviewed head: True (dated now)
    _locator(ex, **SAM_MATCH)
    _authorize(ex, turn=51)
    async with _fresh_targets(ex.link.client):  # a fresh detection, same tracker id
        ev, _age, why = visual_identity_evidence(ex, 101)
        assert ev is None and "undated" in why
        res = await ex._start_follow({})
    assert not any(abs(w.get("ly", 0.0)) > 1e-6 or abs(w.get("rx", 0.0)) > 1e-6 for w in writes), res


def test_r3_an_ambiguous_tracker_id_is_undated(tmp_path: Path) -> None:
    ex, _writes, _rec = _executor(tmp_path, [_person(d=3.0), _person(cx=0.3, d=3.2)])  # two detections share id 101
    assert ex.set_sim_visual_identity(101, "sam", "adult") is False


def test_r3_a_non_person_detection_is_undated(tmp_path: Path) -> None:
    ex, _writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    ex.link.client.telemetry.targets[0].label = "chair"
    assert ex.set_sim_visual_identity(101, "sam", "adult") is False


@pytest.mark.asyncio
async def test_r3_control_one_fresh_person_detection_is_dated_and_follows(tmp_path: Path) -> None:
    ex, writes, _rec = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **SAM_MATCH)
    _authorize(ex, turn=52)
    async with _fresh_targets(ex.link.client):
        assert ex.set_sim_visual_identity(101, "sam", "adult") is True
        task = asyncio.create_task(ex._start_follow({}))
        assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes))
        await ex.preempt_stop(estop=False, beep=False)
        await asyncio.wait_for(task, 3.0)


# ---------------------------------------------------------------------------
# R4: a stop turn outcome never claims a stop that was not delivered
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", ["stop_follow", "stop"])
async def test_r4_disconnected_link_stop_outcome_is_not_a_claimed_stop(tmp_path: Path, cmd: str) -> None:
    ex, _writes, rec = _executor(tmp_path, [_person(d=3.0)])
    ex.link.connected = False
    ex.link.client.connected = False
    res = await ex.execute_plan(DroidPlan(transcript="stop following me", actions=[DroidAction(cmd, {})]), turn_id=61)
    outcome = next(e for e in rec["events"] if e.get("type") == "turn_outcome" and e.get("turn_id") == 61)
    assert res.get("neutral_confirmed") is not True
    if cmd == "stop_follow":
        assert res.get("follow_neutral_confirmed") is not True
    assert outcome["status"] != "succeeded", outcome  # the reviewed head: succeeded, "Stopped following"
    assert "not confirmed" in outcome["detail"] and "Stopped" not in outcome["detail"], outcome
    assert outcome["steps"][0]["status"] == outcome["status"] and outcome["neutral_confirmed"] is False


@pytest.mark.asyncio
async def test_r4_control_a_delivered_stop_follow_is_reported_as_stopped(tmp_path: Path) -> None:
    ex, writes, rec = _executor(tmp_path, [_person(d=3.0)])
    _locator(ex, **SAM_MATCH)
    _sim_sees(ex)
    _authorize(ex, turn=62)
    async with _fresh_targets(ex.link.client):
        await ex.execute_plan(DroidPlan(transcript="follow me", actions=[DroidAction("follow_me", {"mode": "trail"})]), turn_id=62)
        assert await _until(lambda: any(w.get("ly", 0.0) > 1e-3 for w in writes))
        res = await ex.execute_plan(DroidPlan(transcript="stop following me", actions=[DroidAction("stop_follow", {})]),
                                    turn_id=63)
    outcome = next(e for e in rec["events"] if e.get("type") == "turn_outcome" and e.get("turn_id") == 63)
    assert res.get("neutral_confirmed") is True or res.get("follow_neutral_confirmed") is True
    assert outcome["status"] == "succeeded" and outcome["detail"] == "Stopped following", outcome
    assert ex.follow_status()["state"] == ENDED
