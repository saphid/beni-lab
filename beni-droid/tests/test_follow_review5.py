"""Follow-me fifth review (head 9efea78), R1-R3.

R1: a voice-gated beep must not restart a paused search (NPC goal transitions).
R2: "whoa" is a stop word for the gate, and an ADDRESSED pure-stop clause wins over the rest of the turn.
R3: a stop-HEADED imperative ("Beni, stop and stay", "Please stop the robot") is a stop that PREEMPTS running motion."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from test_follow_review3 import SAM, SPEAKERS, _brain, _cmds
from test_follow_review4 import HOSTILE, _Rt

from beni_droid.utterance import has_stop_intent

# ------------------------------------------------------------------------------------- R1: no goal resume


def _paused_search(rt: Any) -> Any:
    goals = rt.npc.goals
    search = goals.push_goal("find_person", priority=1, owner_person_id="sam", target_person_id="rose",
                             params={"turn_id": 900}, resumable=True, ttl_s=600.0, detail="find rose")
    goals.push_goal("short:beep", priority=2, owner_person_id="sam", params={"turn_id": 901}, resumable=False,
                    ttl_s=30.0, detail="interrupt")
    goals.complete_active(status="CANCELLED", resume=False)
    assert search.status == "PAUSED" and goals.active_goal is None
    return search


async def _beep_turn_resumes(tmp_path: Path, utterance: str) -> tuple[str, list[str]]:
    h = _Rt(tmp_path)
    resumed: list[str] = []

    async def _resume(goal: Any) -> None:
        resumed.append(goal.kind)

    h.rt._resume_npc_goal = _resume  # type: ignore[method-assign]
    try:
        search = _paused_search(h.rt)
        res = await h.say(utterance)
        tid = res["turn"]["id"]
        await h.rt._on_executor_event({"type": "turn_outcome", "turn_id": tid, "status": "succeeded", "detail": "", "steps": []})
        await asyncio.sleep(0)
        return search.status, resumed
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, beep, no movement", "Beni, beep, don't move", "Beni, beep but not jump"])
async def test_r1_a_gated_beep_never_resumes_a_paused_search(tmp_path: Path, utterance: str) -> None:
    status, resumed = await _beep_turn_resumes(tmp_path, utterance)
    assert status == "PAUSED" and resumed == [], (utterance, status, resumed)


@pytest.mark.asyncio
async def test_r1_control_an_ungated_beep_still_resumes_the_search(tmp_path: Path) -> None:
    # The NPC design: a short interrupt's clean completion resumes the paused quest. Proves the test above can fail.
    status, resumed = await _beep_turn_resumes(tmp_path, "Beni, beep")
    assert status == "RUNNING" and resumed == ["find_person"], (status, resumed)


# ------------------------------------------------------------------------------------- R2: whoa


def test_r2_whoa_is_in_the_shared_vocabulary() -> None:
    assert has_stop_intent("Beni, whoa, turn left") and has_stop_intent("WHOA") and has_stop_intent("woah there")


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["Beni, whoa", "Beni, whoa, turn left", "Beni, wait, jump", "Beni, hold on, spin around",
                                       "Whoa, Beni, do a flip", "Beni, stay, come here"])
async def test_r2_an_addressed_pure_stop_clause_wins(tmp_path: Path, utterance: str, speaker: str) -> None:
    for engine, llm in (("reflex", None), ("hybrid", list(HOSTILE))):
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
            assert _cmds(plan) == ["stop"], (engine, utterance, _cmds(plan), plan.ignore_reason)
        finally:
            await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["whoa", "Whoa.", "wait", "woah woah"])
async def test_r2_control_unaddressed_whoa_and_wait_stay_wake_gated(tmp_path: Path, utterance: str, speaker: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
        assert plan.ignored and not plan.actions, (utterance, _cmds(plan))
    finally:
        await brain.close()


# ------------------------------------------------------------------------------------- R3: stop-headed imperatives

STOP_HEADED = ["Beni, stop and stay", "Please stop the robot", "Beni, please stop the robot", "stop the robot",
               "Beni, just stop and stay there", "OK so stop, Beni", "Stop moving around, Beni", "halt the dance",
               "Beni, freeze right there and stay", "Beni, stop being silly and jump"]


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", STOP_HEADED)
async def test_r3_a_stop_headed_imperative_plans_stop(tmp_path: Path, utterance: str, speaker: str) -> None:
    for engine, llm in (("reflex", None), ("hybrid", list(HOSTILE))):
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
            assert _cmds(plan) == ["stop"], (engine, utterance, _cmds(plan), plan.ignore_reason)
        finally:
            await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", [*STOP_HEADED, "Beni, whoa, turn left", "stop stop stop", "Beni, stop and wait"])
async def test_r3_the_stop_preempts_motion_already_underway(tmp_path: Path, utterance: str) -> None:
    """Through the real runtime AND the real executor: a long-running motion task is cancelled by the spoken stop."""
    h = _Rt(tmp_path)
    ex = h.rt.executor
    del ex.execute_plan  # the real executor path (the harness stubbed it on the instance)
    calls: list[dict[str, Any]] = []
    real_preempt = ex.preempt_stop

    async def _spy(**kw: Any) -> dict[str, Any]:
        calls.append(dict(kw))
        return await real_preempt(**kw)

    ex.preempt_stop = _spy  # type: ignore[method-assign]
    running = asyncio.create_task(asyncio.sleep(30))
    ex._active_task = running
    ex._active_label = "dance"
    try:
        await h.say(utterance)
        await asyncio.sleep(0)
        assert calls and calls[0].get("estop") is False, (utterance, calls)
        assert running.cancelled() or running.done(), utterance
        assert ex._active_task is None and ex._active_label == "idle", (utterance, ex._active_label)
    finally:
        running.cancel()
        await h.close()


# ------------------------------------------------------------------------- tie-breaker (Fable) on bad817f


PATROL_STOPS = ["Beni, stop patrolling", "Beni, stop the patrol", "stop patrol", "Beni, stop exploring",
                "Beni, stop the mapping", "halt the patrol"]


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", PATROL_STOPS)
async def test_tb1_a_patrol_stop_stays_stop_patrol_through_the_full_planner(tmp_path: Path, utterance: str,
                                                                            speaker: str) -> None:
    for engine, llm in (("reflex", None), ("hybrid", list(HOSTILE))):
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
            assert _cmds(plan) == ["stop_patrol"], (engine, utterance, _cmds(plan), plan.ignore_reason)
        finally:
            await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", PATROL_STOPS)
async def test_tb1_a_spoken_patrol_stop_switches_auto_patrol_off_and_preempts(tmp_path: Path, utterance: str) -> None:
    """Real runtime + real executor: the patrol stop cancels the running leg AND leaves auto-patrol off (a plain stop
    would let the next leg dispatch after the speech hold), and it clears the NPC goals like any stop."""
    h = _Rt(tmp_path)
    ex = h.rt.executor
    del ex.execute_plan
    h.rt.patrol.auto_patrol_enabled = True
    h.rt.npc.goals.push_goal("find_person", priority=1, owner_person_id="sam", target_person_id="rose",
                             params={"turn_id": 900}, resumable=True, ttl_s=600.0, detail="find rose")
    running = asyncio.create_task(asyncio.sleep(30))
    ex._active_task = running
    ex._active_label = "patrol leg"
    try:
        await h.say(utterance)
        await asyncio.sleep(0.05)
        assert h.rt.patrol.auto_patrol_enabled is False, utterance
        assert running.cancelled() or running.done(), utterance
        assert h.rt.npc.goals.active_goal is None and not h.rt.npc.goals.paused_goals, utterance
    finally:
        running.cancel()
        await h.close()


ADDRESSED_MID_STOP = ["Beni, I said stop", "Beni, you need to stop", "Beni, can you stop", "I said stop, Beni",
                      "Hey Troy, I said stop", "Beni, everybody stop", "Beni please, I want you to freeze"]


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ADDRESSED_MID_STOP)
async def test_tb2_an_addressed_stop_word_anywhere_plans_stop(tmp_path: Path, utterance: str, speaker: str) -> None:
    for engine, llm in (("reflex", None), ("hybrid", list(HOSTILE))):
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
            assert _cmds(plan) == ["stop"], (engine, utterance, _cmds(plan), plan.ignore_reason)
        finally:
            await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ADDRESSED_MID_STOP)
async def test_tb2_an_addressed_mid_clause_stop_preempts_running_motion(tmp_path: Path, utterance: str) -> None:
    h = _Rt(tmp_path)
    ex = h.rt.executor
    del ex.execute_plan
    running = asyncio.create_task(asyncio.sleep(30))
    ex._active_task = running
    ex._active_label = "dance"
    try:
        await h.say(utterance)
        await asyncio.sleep(0)
        assert running.cancelled() or running.done(), utterance
        assert ex._active_task is None and ex._active_label == "idle", (utterance, ex._active_label)
    finally:
        running.cancel()
        await h.close()


# ------------------------------------------------------------------------- council (Sol) on e7035ee: no regression vs main

NARRATIVE = ["Beni, Milo backflipped anyway", "Beni, the kids were jumping", "Beni, Kit flipped out",
             "Beni, she was twirling", "Beni, we danced all night", "Beni, it bounced off the wall", "Beni, he leapt up",
             "Beni, Rose kept hopping", "Beni, everyone was flipping pancakes",
             "Beni, flips are fun", "Beni, jumping is fun", "Beni, spinning is fun", "Beni, dancing is fun",
             "Beni, you flipped", "Beni, the pancake flipped", "Beni, Milo did somersaults", "Beni, Milo is jumping",
             "Beni, are you jumping?", "Beni, the ball bounced", "Beni, my head is spinning", "Beni, we were dancing",
             "Beni, Pat twirled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", NARRATIVE)
async def test_c1_narrative_speech_never_plans_a_stunt(tmp_path: Path, utterance: str) -> None:
    """main plans no stunt for these (its reflex used imperative wording only); the stunt table must not widen that."""
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert not {"flip", "jump", "dance", "turn", "turn_around"} & set(_cmds(plan)), (utterance, _cmds(plan))
        assert not any(a.args.get("force") for a in plan.actions), utterance
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "cmd"), [("Beni, do a backflip", "flip"), ("Beni, back flip", "flip"),
                                                ("Beni, flip forward", "flip"), ("Beni, jump", "jump"),
                                                ("Beni, jump twice", "jump"), ("Beni, spin around", "turn"),
                                                ("Beni, dance", "dance"), ("Beni, twirl", "turn")])
async def test_c1_control_imperative_stunts_still_plan(tmp_path: Path, utterance: str, cmd: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert cmd in _cmds(plan), (utterance, _cmds(plan))
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["Beni, abort! Stop!", "Beni, abort following", "Beni, abort", "Abort, Beni, stop"])
async def test_c2_an_addressed_abort_is_an_estop_over_any_other_stop(tmp_path: Path, utterance: str, speaker: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
        assert _cmds(plan) == ["estop"], (utterance, _cmds(plan))
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c2_control_bare_abort_stays_wake_gated(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan("abort", enforce_wake_word=True, voice_identity=SAM)
        assert "estop" not in _cmds(plan), _cmds(plan)
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, stop patrolling and I'll follow you", "Beni, stop following me and stop patrolling",
                                       "Beni, halt the patrol, don't follow anyone",
                                       "Beni, stop patrolling and don't follow me", "Beni, don't follow me, stop patrolling"])
async def test_c3_a_patrol_pause_wins_over_follow_cancel_and_switches_patrol_off(tmp_path: Path, utterance: str) -> None:
    h = _Rt(tmp_path)
    ex = h.rt.executor
    del ex.execute_plan
    h.rt.patrol.auto_patrol_enabled = True
    running = asyncio.create_task(asyncio.sleep(30))
    ex._active_task = running
    ex._active_label = "follow"
    try:
        res = await h.say(utterance)
        await asyncio.sleep(0.05)
        assert [a.get("cmd") for a in res["turn"]["actions"]] == ["stop_patrol"], res["turn"]["actions"]
        assert h.rt.patrol.auto_patrol_enabled is False, utterance
        assert running.cancelled() or running.done(), utterance
    finally:
        running.cancel()
        await h.close()


# ------------------------------------------------------------------- council round 2 (Sol) on 0a62821: abort, hyphens


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["abort and stop", "Abort! Stop!", "Beni, abort! Stop!", "abort, stop it",
                                       "Beni, e-stop", "e-stop", "Beni, abort following"])
async def test_c2r2_abort_with_a_stop_word_or_addressed_is_an_estop_as_on_main(tmp_path: Path, utterance: str,
                                                                               speaker: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
        assert _cmds(plan) == ["estop"], (utterance, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["They said abort. Beni, beep.", "Penny, abort", "the mission was aborted, Beni, beep",
                                       "abort"])
async def test_c2r2_no_false_estop_where_main_had_none(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert "estop" not in _cmds(plan), (utterance, _cmds(plan))
    finally:
        await brain.close()


def test_c2r2_a_hyphen_inside_a_word_is_kept_and_its_parts_still_count_for_stops() -> None:
    from beni_droid.utterance import normalize_utterance as n

    assert n("Beni, the turn-around time") == "beni, the turn-around time"
    assert n("Beni -- jump - now") == "beni jump now"
    assert has_stop_intent("Beni, don't-jump") and has_stop_intent("e-stop") and has_stop_intent("stop-stop")
    assert not has_stop_intent("Beni, the turn-around time")


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, the turn-around time", "Beni, that was a long-jump"])
async def test_c2r2_hyphenated_words_plan_what_main_planned(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert "turn_around" not in _cmds(plan), (utterance, _cmds(plan))
        assert not any(a.args.get("long_jump") for a in plan.actions), (utterance, [a.args for a in plan.actions])
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, he is turning around", "Beni, Kit turns around", "Beni, turning around",
                                       "Beni, I am turning around", "Beni, the world turns around"])
async def test_c2r2_narrative_turning_around_plans_no_turn(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert not {"turn_around", "turn"} & set(_cmds(plan)), (utterance, _cmds(plan))
    finally:
        await brain.close()


def test_c2r2_every_stunt_plans_only_from_its_own_narrow_pattern() -> None:
    """A broad (refusal) `pattern` must never plan: every stunt carries main's imperative `plan_re`."""
    from beni_droid.brain import _STUNTS

    assert all(st.plan_re is not None for st in _STUNTS), [st.name for st in _STUNTS if st.plan_re is None]


# ------------------------------------------------------------------- council round 3 (Sol) on 8bd6307


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["Beni, knock-it-off, jump", "Beni, do-n't jump", "Beni, did-n't I say no-jumping",
                                       "Beni, never-ever flip", "Beni, hold-on, spin around", "Beni, cut-it-out and dance"])
async def test_c3_hyphenated_stop_phrases_still_refuse_motion(tmp_path: Path, utterance: str, speaker: str) -> None:
    h = _Rt(tmp_path)
    h.hostile()
    try:
        await h.say(utterance, SPEAKERS[speaker])
        assert h.moved() == [] and h.orients == [] and h.s2_calls == [], (utterance, h.moved())
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "cmd"), [("Abort! Beni, stop's not working!", "estop"),
                                                ("They said abort. Beni, wait.", "stop"),
                                                ("Beni, abort, wait", "estop"),
                                                ("Beni, abort following", "estop")])
async def test_c3_abort_never_hides_or_weakens_a_stop(tmp_path: Path, utterance: str, cmd: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == [cmd], (utterance, _cmds(plan))
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["They said abort. Beni, wait.", "Abort! Beni, stop's not working!"])
async def test_c3_the_abort_turn_preempts_running_motion(tmp_path: Path, utterance: str) -> None:
    h = _Rt(tmp_path)
    ex = h.rt.executor
    del ex.execute_plan
    running = asyncio.create_task(asyncio.sleep(30))
    ex._active_task = running
    ex._active_label = "dance"
    try:
        await h.say(utterance)
        await asyncio.sleep(0)
        assert running.cancelled() or running.done(), utterance
    finally:
        running.cancel()
        await h.close()


# ------------------------------------------------------------------- council round 3 (Kimi) on 8bd6307


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, the turn--around time", "Beni, turn--around", "Beni, turn--left",
                                       "Beni, long--jump"])
async def test_k3_a_hyphen_run_inside_a_word_is_kept_as_on_main(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert not {"turn_around", "turn"} & set(_cmds(plan)), (utterance, _cmds(plan))
        assert not any(a.args.get("long_jump") for a in plan.actions), (utterance, [a.args for a in plan.actions])
    finally:
        await brain.close()


def test_k3_normalization_of_hyphen_runs() -> None:
    from beni_droid.utterance import normalize_utterance as n

    assert n("turn--around") == "turn-around" and n("turn---left") == "turn-left" and n("go -- now") == "go now"


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["Beni, hold-on-jump", "Beni, hold-up-jump", "Beni, knock-it-off-jump",
                                       "Beni, cut-it-out-jump", "Beni, never-mind-flip", "Beni, do-not-spin"])
async def test_k3_hyphen_joined_stop_phrases_gate_motion(tmp_path: Path, utterance: str, speaker: str) -> None:
    h = _Rt(tmp_path)
    h.hostile()
    try:
        await h.say(utterance, SPEAKERS[speaker])
        assert h.moved() == [] and h.orients == [] and h.s2_calls == [], (utterance, h.moved())
    finally:
        await h.close()


def test_k3_follow_authorization_refuses_hyphen_joined_negation() -> None:
    from beni_droid.follow_auth import explicit_follow_request as follow_request_problem

    assert follow_request_problem("Beni, follow me, hold-on") and follow_request_problem("Beni, do-n't follow me")


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["abort following", "abort following me"])
async def test_k3_unaddressed_abort_following_still_cancels_the_follow(tmp_path: Path, utterance: str,
                                                                        speaker: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
        assert _cmds(plan) == ["stop_follow"], (utterance, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


# ------------------------------------------------------------------- council round 4 (Sol) on ce1440e


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "direction"), [("Beni, do a front flip like that back-flip", "front"),
                                                      ("Beni, show me the front-clip video", None),
                                                      ("Beni, front flip", "front"), ("Beni, backflip", "back")])
async def test_c4_directional_flips_match_main(tmp_path: Path, utterance: str, direction: str | None) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        flips = [a.args.get("direction") for a in plan.actions if a.cmd == "flip"]
        assert flips == ([direction] if direction else []), (utterance, [(a.cmd, a.args) for a in plan.actions])
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("follow_up", "cmd"), [("Abort following", "estop"), ("Abort! Beni, wait", "estop"),
                                                ("abort following me", "estop")])
async def test_c4_abort_in_the_listening_window_is_mains_estop(tmp_path: Path, follow_up: str, cmd: str) -> None:
    brain = _brain(tmp_path)
    try:
        first = await brain.plan("Beni, beep", enforce_wake_word=True, voice_identity=SAM)
        assert not first.ignored, first
        plan = await brain.plan(follow_up, enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == [cmd], (follow_up, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c4_control_abort_following_outside_any_window_still_cancels_the_follow(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan("abort following", enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == ["stop_follow"], (_cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c4_long_double_hyphen_jump_plans_mains_ordinary_jump(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan("Beni, long--jump", enforce_wake_word=True, voice_identity=SAM)
        assert [(a.cmd, bool(a.args.get("long_jump"))) for a in plan.actions] == [("jump", False)], plan.actions
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Abort! Beni, wait!", "Abort. Beni, hold on.", "Wait. Beni, abort.",
                                       "Abort, abort. Beni, wait!", "Abort! Beni, whoa!", "Abort following",
                                       "Abort the follow", "They said abort. Beni, wait."])
async def test_c4_push_to_talk_abort_is_mains_estop(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=False, voice_identity=SAM)
        assert _cmds(plan) == ["estop"], (utterance, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Abort! Beni, wait!", "Abort. Beni, hold on.", "Abort the follow"])
async def test_c4_abort_inside_the_conversation_window_is_mains_estop(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    try:
        await brain.plan("Beni, beep", enforce_wake_word=True, voice_identity=SAM)
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == ["estop"], (utterance, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


# ------------------------------------------------------------------- council round 5 (Sol) on 368594c
# A bare "abort" is decided by main's own pipeline first (every main admission rule); the stop path only supplies a
# stop-type fallback for turns main would not admit.

KIT = {"tier": "family", "speaker_id": "kit", "speaker_role": "child"}


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Abort the follow", "Abort! Beni, wait!"])
async def test_c5_ddsd_admitted_abort_is_mains_estop(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path)
    brain.config.wake_word_free_ddsd = True
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM,
                                ddsd_score={"decision": "act", "probability": 0.95})
        assert _cmds(plan) == ["estop"], (utterance, _cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c5_phonetic_wake_abort_is_mains_estop(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan("Hey Troy, abort and don't follow me", enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == ["estop"], (_cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c5_abort_following_from_another_speaker_in_a_window_still_cancels(tmp_path: Path) -> None:
    """The owner opened a conversation; a different household speaker says "Abort following". Main's speaker lock
    rejects the turn, so it is not an E-STOP there, but the recognized follow cancellation must never be dropped."""
    brain = _brain(tmp_path)
    try:
        await brain.plan("Beni, dance", enforce_wake_word=True, voice_identity=SAM)
        plan = await brain.plan("Abort following", enforce_wake_word=True, voice_identity=KIT)
        assert _cmds(plan) in (["stop_follow"], ["estop"]), (_cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c5_listening_window_from_a_bare_wake_call(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    try:
        await brain.plan("Beni", enforce_wake_word=True, voice_identity=SAM)
        plan = await brain.plan("Abort following", enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == ["estop"], (_cmds(plan), plan.ignore_reason)
    finally:
        await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["act", "ignore", "perk"])
@pytest.mark.parametrize(("utterance", "fallback"), [("Abort! Beni, wait!", "stop"), ("Abort. Beni, hold on.", "stop"),
                                                     ("They said abort. Beni, wait.", "stop"),
                                                     ("Abort the follow", "stop_follow"),
                                                     ("Abort following", "stop_follow"),
                                                     ("Abort following me", "stop_follow")])
async def test_c5_ddsd_decides_abort_like_main_and_never_less_than_a_stop(tmp_path: Path, utterance: str, fallback: str,
                                                                          decision: str) -> None:
    brain = _brain(tmp_path)
    brain.config.wake_word_free_ddsd = True
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM,
                                ddsd_score={"decision": decision, "probability": 0.95 if decision == "act" else 0.2})
        if decision == "act":
            assert _cmds(plan) == ["estop"], (utterance, decision, _cmds(plan))
        else:
            assert _cmds(plan) in ([fallback], ["estop"]), (utterance, decision, _cmds(plan))
    finally:
        await brain.close()


# ------------------------------------------------------------------- council round 6 (Kimi + Opus) on 397af17


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["reflex", "hybrid"])
@pytest.mark.parametrize("utterance", ["Beni, abort. Wait. Dance.", "Beni, abort. Don't follow me.",
                                       "Beni abort, hold on. Follow me later"])
async def test_c6_an_admitted_multi_clause_abort_estops_without_an_llm_call(tmp_path: Path, utterance: str,
                                                                            engine: str) -> None:
    calls: list[str] = []
    brain = _brain(tmp_path, engine, list(HOSTILE) if engine == "hybrid" else None)
    for name in ("_plan_groq", "_plan_openai"):
        orig = getattr(brain, name, None)
        if orig is not None:
            async def _spy(*a: Any, _o: Any = orig, **k: Any) -> Any:
                calls.append("llm")
                return await _o(*a, **k)
            setattr(brain, name, _spy)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SAM)
        assert _cmds(plan) == ["estop"], (utterance, _cmds(plan))
        assert calls == [], (utterance, calls)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_c6_a_discarded_ddsd_perk_probe_opens_no_listening_window(tmp_path: Path) -> None:
    brain = _brain(tmp_path)
    brain.config.wake_word_free_ddsd = True
    try:
        first = await brain.plan("Abort following", enforce_wake_word=True, voice_identity=SAM,
                                 ddsd_score={"decision": "perk", "probability": 0.5})
        assert _cmds(first) == ["stop_follow"], _cmds(first)
        assert brain.listening_window_remaining_s == 0.0
        after = await brain.plan("Dance", enforce_wake_word=True, voice_identity=SAM)
        assert "dance" not in _cmds(after), _cmds(after)
    finally:
        await brain.close()


# ------------------------------------------------------------------- council round 7 (Opus) on c77670d
OTHER = {"tier": "other", "speaker_id": "", "speaker_role": ""}
ROSE = {"tier": "family", "speaker_id": "rose", "speaker_role": "family_adult"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("wake", "abort", "follow_up", "first_vid", "second_vid"), [
    ("Hey Beni.", "Abort!", "Do a backflip", "sam", "sam"),
    ("Hey Beni.", "Abort!", "Jump!", "sam", "sam"),
    ("Hey Beni.", "Abort!", "Dance", "sam", "sam"),
    ("Hey Beni.", "Abort!", "Dance", "sam", "rose"),
    ("Beni", "Abort", "Come here", "other", "other"),
    ("Beni", "Abort", "Follow me", "other", "other"),
    ("Beni", "Abort following", "Dance", "sam", "sam"),
    ("Beni", "Abort following", "Come here", "other", "other"),
])
async def test_c7_an_admitted_abort_closes_the_listening_window_as_on_main(
        tmp_path: Path, wake: str, abort: str, follow_up: str, first_vid: str, second_vid: str) -> None:
    vids = {"sam": SAM, "rose": ROSE, "other": OTHER}
    brain = _brain(tmp_path)
    try:
        await brain.plan(wake, enforce_wake_word=True, voice_identity=vids[first_vid])
        stop = await brain.plan(abort, enforce_wake_word=True, voice_identity=vids[first_vid])
        assert _cmds(stop) == ["estop"], (abort, _cmds(stop))
        assert brain.listening_window_remaining_s == 0.0
        after = await brain.plan(follow_up, enforce_wake_word=True, voice_identity=vids[second_vid])
        assert not {"flip", "jump", "dance", "come_here", "follow_me"} & set(_cmds(after)), (follow_up, _cmds(after))
    finally:
        await brain.close()
