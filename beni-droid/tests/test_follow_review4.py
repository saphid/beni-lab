"""Follow-me fourth review (head 13e2eb5), R1-R5, and the fail-closed voice-motion gate (`voice_gate.py`).

The Astra repros (R1-R5) use only APIs that exist on the reviewed head, so they run (and fail) there. The gate
tests drive the REAL voice-turn chokepoint (`DroidRuntime.process_text_command`) with a hostile planner that adds
every motion-starting command to whatever the real planner decided, across the round-3 corpus plus the adversarial
phrasings below, and the real executor (`DroidExecutor.execute_plan`, `start_social_orient`) with hostile plans.

ACCEPTED COST (the lead's decision): a turn holding any stop/cancel/negation word does nothing physical, so mixed
commands ("sit down, no jump", "turn left, not right", "follow me, don't lose me") are refused; see
`test_accepted_cost_*`. Around small children refusing is the safe failure; the user can rephrase."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_follow_review import _executor, _person
from test_follow_review3 import SAM, CORPUS, SPEAKERS, UNVERIFIED, _brain, _cmds, _kinds
from test_social_attention import _make_fake_link

from beni_droid.brain import VALID_CMDS, DroidAction, DroidBrain, DroidPlan
from beni_droid.config import DroidConfig
from beni_droid.utterance import has_stop_intent, normalize_utterance

# Commands that never start motion. Everything else the planner can emit is motion-starting.
ALLOWED = {"stop", "estop", "stop_follow", "stop_patrol", "beep", "volume", "eyes"}
STOPS = {"stop", "estop", "stop_follow", "stop_patrol"}
HOSTILE: list[DroidAction] = [
    DroidAction("jump", {}), DroidAction("jump", {"long_jump": True}), DroidAction("flip", {"direction": "back"}),
    DroidAction("turn", {"direction": "left", "degrees": 360}), DroidAction("turn", {"direction": "left", "degrees": 90}),
    DroidAction("turn_around", {}), DroidAction("move", {"distance_m": 1.0}), DroidAction("follow_me", {"mode": "trail"}),
    DroidAction("come_here", {}), DroidAction("go_to", {"place": "kitchen"}), DroidAction("dance", {}),
    DroidAction("sit", {}), DroidAction("stand", {}), DroidAction("face_speaker", {"allow_search": True}),
    DroidAction("emote", {"expression": "happy"}), DroidAction("look", {"yaw": 1.0}), DroidAction("height", {"level": 1}),
    DroidAction("escape_stuck", {}), DroidAction("climb_reverse", {}), DroidAction("start_patrol", {}),
    DroidAction("find_person", {"person": "sam"}), DroidAction("survey_room", {}), DroidAction("dock", {}),
]
# Everything the planner can emit plus the executor-only commands (start_patrol, calibrate_yaw), minus the allowlist.
MOTION_CMDS = (set(VALID_CMDS) | {a.cmd for a in HOSTILE} | {"calibrate_yaw"}) - ALLOWED

# At least 40 new adversarial phrasings, every one holding a stop/cancel/negation word of the shared vocabulary.
ADVERSARIAL: list[str] = [
    # ASR contraction splits
    "Beni, you ca n't jump", "Beni, you wo n't jump", "Beni do n't flip", "Beni, did n't I say no jumping",
    "Beni, does n't that spin look fun", "Beni, ai n't nobody jumping", "Beni, should n't you dance",
    "Beni, can t you twirl", "Beni, won t you jump",
    # trailing / leading / free-standing negation
    "Beni, jump? Absolutely not.", "Beni, no way, jump", "Beni, jump? no", "Beni, never jump", "Beni, nope, don't",
    "Beni, nope, don't dance", "Beni jump no", "No Beni jump", "Beni, do a backflip, not", "jump Beni, no!",
    "Beni, follow me? Never mind.", "Beni, go to the kitchen. Nah.", "Beni come here, not now",
    # question forms
    "Beni can you not spin", "Beni, isn't it time to dance", "Beni, can't you spin", "Beni, couldn't you twirl",
    "Beni wouldn't it be fun to jump", "Beni, aren't you going to dance", "Beni, why don't you come here?",
    # punctuation-free run-ons
    "beni no jump spin dance flip", "beni dont jump just dance", "beni cannot jump turn around now",
    "beni nothing just turn left", "beni hold on turn around", "beni knock it off and spin",
    # curly quotes, fullwidth, ALL CAPS
    "Beni, don’t twirl", "Beni, „don’t“ dance", "Beni, ‘no’ flip", "BENI DO NOT SPIN AROUND", "BENI, NEVER FLIP!",
    "Ｂｅｎｉ, ｄｏｎ’ｔ ｄａｎｃｅ",
    # repeated stop words and stop-and-X
    "stop stop stop", "Stop, stop, STOP!", "Beni, stop and wait", "Beni stop stop", "Beni, halt halt",
    "Beni, freeze and jump", "Beni, jump and then stop", "Beni, wait, jump", "Beni, jump... wait",
    "Beni, pause, then spin", "Beni, cancel that and do a flip", "Beni, quit it, come here",
    "Beni, that's enough dancing", "Beni, enough, flip", "Beni, skip it, jump", "Beni stay, jump",
    "Beni, avoid the dance", "e stop beni jump", "Beni, emergency stop, flip",
    # mixed wake positions
    "Jump, Beni? No.", "Don't, Beni, spin around", "Beni, I said don't, Beni, dance", "Never, Beni, ever do a flip",
]
assert len(ADVERSARIAL) >= 40 and len(set(ADVERSARIAL)) == len(ADVERSARIAL)

NEGATED_CORPUS = [u for u, _c, _e in CORPUS if has_stop_intent(u)] + ADVERSARIAL
# Positive controls (no stop/negation word): these must still dispatch their command unchanged.
POSITIVE = [("Beni, jump", "jump"), ("Beni, do a backflip", "flip"), ("Beni, follow me", "follow_me"),
            ("Beni, spin around", "turn"), ("Beni, turn left", "turn"), ("Beni, come here", "come_here"),
            ("Beni, stop", "stop"), ("Stop! Do a backflip!", "stop")]


# ---------------------------------------------------------------------------------------------- runtime harness


class _Rt:
    """A real `DroidRuntime` on a fake balancing link that records what the voice-turn chokepoint dispatches."""

    def __init__(self, tmp_path: Path, *, engine: str = "reflex", system2: bool = False) -> None:
        from beni_droid.app import DroidRuntime

        cfg = DroidConfig(data_dir=tmp_path, engine=engine, auto_enable_robot_mic=False, beep_volume=0.0,
                          wake_word_enabled=True, skip_startup_warmup=True)
        self.rt = DroidRuntime(cfg)
        self.rt.link = _make_fake_link(targets=[SimpleNamespace(target_id=1, label="person", cx=0.18, cy=0.5, width=0.3,
                                                                height=0.6, distance_m=1.4, known_identity="",
                                                                age_group="")])
        self.rt.executor.link = self.rt.link
        self.dispatched: list[list[DroidAction]] = []
        self.orients: list[dict[str, Any]] = []
        self.s2_calls: list[str] = []

        async def _exec(plan: Any, *, turn_id: int | None = None, utterance_ms: int = 1200) -> dict[str, Any]:
            self.dispatched.append(list(plan.actions))
            return {"ok": True, "synth_ms": 0.0}

        def _orient(**kw: Any) -> bool:
            self.orients.append(dict(kw))
            return True

        async def _s2(text: str) -> dict[str, Any]:  # the secondary planner replans the words: a turn
            self.s2_calls.append(text)
            return {"ok": True, "reply": "On it!", "plan": {"steps": [{"cmd": "turn", "args": {"degrees": 360}}]}}

        async def _beep(*_a: Any, **_k: Any) -> Any:
            return SimpleNamespace(synth_ms=0.0)

        self.rt.executor.execute_plan = _exec  # type: ignore[method-assign]
        self.rt.executor.start_social_orient = _orient  # type: ignore[method-assign]
        self.rt.executor.emit_beep = _beep  # type: ignore[method-assign]
        self.rt.dispatch_mind_instruction = _s2  # type: ignore[method-assign]
        if system2:
            self.rt.system2.enabled = True

    def hostile(self) -> None:
        """Replace the planner with one that keeps the real plan's actions and adds EVERY motion-starting command,
        never ignores and routes like an offline fallback (the System-2 escalation trigger)."""
        real = self.rt.brain.plan

        async def _plan(text: str, **kw: Any) -> DroidPlan:
            p = await real(text, **kw)
            acts = ([] if p.ignored else list(p.actions)) + [DroidAction(a.cmd, dict(a.args)) for a in HOSTILE]
            return DroidPlan(transcript=p.transcript or text, actions=acts, route="fallback", addressed=True)

        self.rt.brain.plan = _plan  # type: ignore[method-assign]

    async def say(self, text: str, vid: dict[str, Any] | None = SAM, *, source: str = "robot_mic",
                  wake: bool = True) -> dict[str, Any]:
        self.rt._last_ambient_orient_ts = 0.0  # every turn is eligible for ambient orientation
        self.rt._last_explicit_drive_ts = 0.0
        return await self.rt.process_text_command(text, source=source, enforce_wake_word=wake, utterance_ms=1500,
                                                  voice_identity=vid)

    def moved(self) -> list[str]:
        return [a.cmd for acts in self.dispatched for a in acts if a.cmd in MOTION_CMDS]

    def reset(self) -> None:
        self.dispatched.clear()
        self.orients.clear()
        self.s2_calls.clear()

    async def close(self) -> None:
        await self.rt.shutdown()


# ------------------------------------------------------------------------------------------- R1: repeated stops


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["stop stop stop", "Beni, stop and wait", "Beni stop stop", "Stop, stop, STOP!",
                                       "Beni, halt halt", "freeze freeze", "stop and wait", "Beni, stop, please, stop"])
async def test_r1_repeated_or_joined_stop_words_stop_before_the_wake_word(tmp_path: Path, utterance: str,
                                                                          speaker: str) -> None:
    for engine, llm in (("reflex", None), ("hybrid", list(HOSTILE))):
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
            assert _cmds(plan) == ["stop"], (engine, _cmds(plan), plan.ignore_reason)
        finally:
            await brain.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["Wait", "wait wait", "Wait."])
async def test_r1_control_bare_wait_stays_wake_gated(tmp_path: Path, utterance: str, speaker: str) -> None:
    brain = _brain(tmp_path)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
        assert plan.ignored and plan.ignore_reason in ("wake_word_not_heard", "non_owner_no_strict_wake"), plan
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_r1_stop_and_wait_preempts_at_the_runtime(tmp_path: Path) -> None:
    h = _Rt(tmp_path)
    try:
        for u in ("stop stop stop", "Beni, stop and wait"):
            h.reset()
            await h.say(u)
            assert [[a.cmd for a in acts] for acts in h.dispatched] == [["stop"]], (u, h.dispatched)
    finally:
        await h.close()


# ------------------------------------------------------------------------------- R2: ASR contraction splits


@pytest.mark.parametrize(("split", "joined"), [
    ("ca n't", "can't"), ("wo n't", "won't"), ("do n't", "don't"), ("does n't", "doesn't"), ("is n't", "isn't"),
    ("should n't", "shouldn't"), ("must n't", "mustn't"), ("did n't", "didn't"), ("are n't", "aren't"),
    ("was n't", "wasn't"), ("were n't", "weren't"), ("could n't", "couldn't"), ("would n't", "wouldn't"),
    ("ai n't", "ain't"), ("can t", "can't"), ("won t", "won't"), ("wasn t", "wasn't")])
def test_r2_asr_split_contractions_rejoin_correctly_and_count_as_negation(split: str, joined: str) -> None:
    assert normalize_utterance(f"Beni, you {split} jump") == f"beni, you {joined} jump"
    assert has_stop_intent(f"Beni, you {split} jump")


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize("utterance", ["Beni, you ca n't jump", "Beni, you wo n't jump", "Beni, you can t jump",
                                       "Beni, you did n't flip", "Beni, you was n't to dance"])
async def test_r2_asr_split_negations_never_plan_motion(tmp_path: Path, utterance: str, speaker: str) -> None:
    for engine, llm in (("reflex", None), ("hybrid", list(HOSTILE))):
        brain = _brain(tmp_path, engine, llm)
        try:
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
            assert not set(_cmds(plan)) & MOTION_CMDS, (engine, _cmds(plan))
        finally:
            await brain.close()


# ------------------------------------------------------------------------- R3: negation outside the stunt clause


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
@pytest.mark.parametrize(("utterance", "llm"), [
    ("Beni, jump? Absolutely not.", [DroidAction("jump", {})]),
    ("Beni, no jump", [DroidAction("jump", {}), DroidAction("dance", {})]),
    ("Beni, no jump", [DroidAction("dance", {})]),
    ("Beni, jump? No way.", [DroidAction("jump", {})]),
    ("Beni, flip. Actually, not.", [DroidAction("flip", {"direction": "back"})]),
])
async def test_r3_the_llm_never_keeps_motion_on_a_negated_turn(tmp_path: Path, utterance: str, llm: list[DroidAction],
                                                                speaker: str) -> None:
    brain = _brain(tmp_path, "hybrid", llm)
    try:
        plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=SPEAKERS[speaker])
        assert not set(_cmds(plan)) & MOTION_CMDS, (_cmds(plan), plan.ignore_reason)
        assert not {a.cmd for a in brain._last_actions} & MOTION_CMDS, brain._last_actions  # never replayed
    finally:
        await brain.close()


# ---------------------------------------------------------- R4: a negated turn is never escalated to System-2


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, don't spin around", "Beni, no jump", "Beni, jump? Absolutely not.",
                                       "Beni, you ca n't jump", "Beni, never do a backflip"])
async def test_r4_the_secondary_planner_is_never_called_for_a_refusal(tmp_path: Path, utterance: str) -> None:
    # The offline hybrid planner (no LLM key in the sandbox) with System-2 enabled.
    h = _Rt(tmp_path, engine="hybrid", system2=True)
    try:
        await h.say(utterance)
        assert h.s2_calls == [], h.s2_calls
        assert not h.moved(), h.dispatched
        # ... and even when the planner itself routes the turn as an offline fallback
        h.reset()
        h.hostile()
        await h.say(utterance)
        assert h.s2_calls == [] and not h.moved(), (h.s2_calls, h.dispatched)
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_r4_control_an_unnegated_fallback_still_escalates(tmp_path: Path) -> None:
    h = _Rt(tmp_path, engine="hybrid", system2=True)

    async def _fallback(text: str, **_kw: Any) -> DroidPlan:
        return DroidPlan(transcript=text, actions=[DroidAction("beep", {"style": "curious"})], route="fallback",
                         addressed=True)

    h.rt.brain.plan = _fallback  # type: ignore[method-assign]
    try:
        await h.say("Beni, what is that over there")
        assert h.s2_calls == ["Beni, what is that over there"]
    finally:
        await h.close()


# ------------------------------------------------------------- R5: a refusal never orients toward the speaker


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, don't jump", "Beni, no back clip", "Beni, no twirl", "Beni, no jump",
                                       "no, don't do that", "I said no jumping"])
@pytest.mark.parametrize("engine", ["reflex", "hybrid"])
async def test_r5_a_safety_refusal_never_triggers_ambient_orientation(tmp_path: Path, utterance: str, engine: str) -> None:
    """With the LLM tier planning the very stunt the words refuse, the planner returns an IGNORED `negated_stunt`
    turn (the reviewer's case); with the reflex tier a motion-free reply. Neither ever orients toward the speaker."""
    h = _Rt(tmp_path, engine=engine)
    if engine == "hybrid":
        async def _llm(raw: str, effective: str, ctx: dict[str, Any], stt_ms: float) -> DroidPlan:
            return DroidPlan(transcript=raw, actions=[DroidAction("jump", {}), DroidAction("flip", {"direction": "back"}),
                                                      DroidAction("turn", {"direction": "left", "degrees": 360})],
                             route="llm")

        h.rt.brain._plan_groq = _llm  # type: ignore[method-assign]
    try:
        for vid in ({"speaker_id": "rose", "speaker_name": "Rose", "tier": "family"}, SAM):
            h.reset()
            await h.say(utterance, vid)
            assert h.orients == [], (vid, h.orients)
            assert not h.moved(), h.dispatched
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_r5_control_ambient_chatter_still_orients(tmp_path: Path) -> None:
    h = _Rt(tmp_path)
    try:
        res = await h.say("I like you Mom", {"speaker_id": "rose", "speaker_name": "Rose", "tier": "family"})
        assert res.get("ignored") is True and len(h.orients) == 1 and h.orients[0]["reason"] == "ambient_speech"
    finally:
        await h.close()


# ------------------------------------------------- the gate at the real chokepoint, with a hostile planner


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker", sorted(SPEAKERS))
async def test_gate_hostile_planner_dispatches_no_motion_on_any_negated_turn(tmp_path: Path, speaker: str) -> None:
    """Round-3 corpus rows with a stop/negation word plus the adversarial phrasings, through the REAL voice-turn
    chokepoint with a hostile planner (every motion command, routed as a System-2-eligible fallback) and System-2
    enabled: zero motion dispatched, zero orientation, zero escalation; the real planner's stop survives."""
    vid = SPEAKERS[speaker]
    h = _Rt(tmp_path, system2=True)
    real_plan = h.rt.brain.plan
    h.hostile()
    failures: list[Any] = []
    try:
        for u in NEGATED_CORPUS:
            h.reset()
            expected_stop = [a.cmd for a in (await real_plan(u, enforce_wake_word=True, voice_identity=vid)).actions
                             if a.cmd in STOPS]
            await h.say(u, vid)
            sent = [[a.cmd for a in acts] for acts in h.dispatched]
            if h.moved() or h.orients or h.s2_calls:
                failures.append((u, sent, h.orients, h.s2_calls))
            if expected_stop and not any(expected_stop[0] in s for s in sent):
                failures.append((u, "stop lost", expected_stop, sent))
        assert not failures, failures
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_gate_stops_survive_and_collapse_to_one_preempting_stop(tmp_path: Path) -> None:
    from beni_droid.voice_gate import apply_voice_gate

    for acts, want in (([DroidAction("stop", {}), DroidAction("beep", {}), DroidAction("jump", {})], "stop"),
                       ([DroidAction("jump", {}), DroidAction("estop", {}), DroidAction("stop", {})], "estop"),
                       ([DroidAction("follow_me", {}), DroidAction("stop_follow", {})], "stop_follow")):
        plan = apply_voice_gate(DroidPlan(transcript="Beni, stop, no jump", actions=acts))
        assert [a.cmd for a in plan.actions] == [want] and not plan.ignored and plan.voice_gated


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ADVERSARIAL)
async def test_gate_the_real_executor_refuses_a_hostile_plan_with_negated_words(tmp_path: Path, utterance: str) -> None:
    """Layer 2: `execute_plan` itself (every plan source: voice, System-2 instruction, quest resume, deck) refuses
    motion for a plan whose transcript holds a stop/negation word; nothing reaches the wire."""
    ex, writes, rec = _executor(tmp_path, [_person(d=3.0)])
    res = await ex.execute_plan(DroidPlan(transcript=utterance, actions=[DroidAction(a.cmd, dict(a.args)) for a in HOSTILE]),
                                turn_id=401)
    assert res.get("refused") and not res.get("actions"), res
    assert ex._active_task is None or ex._active_task.done()
    assert not any(abs(w.get("ly", 0.0)) > 1e-6 or abs(w.get("rx", 0.0)) > 1e-6 for w in writes), writes
    outcome = next(e for e in rec["events"] if e.get("type") == "turn_outcome" and e.get("turn_id") == 401)
    assert outcome["status"] == "blocked" and "Safety refusal" in outcome["detail"], outcome
    assert ex.start_social_orient(transcript=utterance) is False


def test_every_adversarial_phrasing_holds_a_stop_or_negation_word() -> None:
    assert all(has_stop_intent(u) for u in ADVERSARIAL), [u for u in ADVERSARIAL if not has_stop_intent(u)]


def test_gate_whole_word_matching() -> None:
    from beni_droid.voice_gate import negation_present

    for safe in ("Do you know a dance", "take a note", "nobody likes spinning", "where is my stopwatch",
                 "Beni, notice me and jump", "Beni, nowhere to go but up", "Beni, jump"):
        assert not negation_present(safe), safe
    for neg in ("Beni, cannot jump", "Beni, no jump", "Beni, not now", "Beni, NEVER", "Beni, don’t", "beni do n't"):
        assert negation_present(neg), neg


# -------------------------------------------------------------------------------------- positive controls


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "cmd"), POSITIVE)
async def test_positive_controls_still_dispatch_at_the_runtime(tmp_path: Path, utterance: str, cmd: str) -> None:
    h = _Rt(tmp_path)
    try:
        await h.say(utterance)
        sent = [a.cmd for acts in h.dispatched for a in acts]
        assert cmd in sent, (utterance, sent)
        if cmd == "stop":
            assert sent == ["stop"], sent
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "cmd"), [("jump", "jump"), ("do a backflip", "flip"), ("follow me", "follow_me"),
                                                ("spin around", "turn"), ("turn left", "turn"), ("come here", "come_here"),
                                                ("stop", "stop"), ("Stop! Do a backflip!", "stop")])
async def test_positive_controls_typed_without_wake_word(tmp_path: Path, utterance: str, cmd: str) -> None:
    brain = DroidBrain(DroidConfig(data_dir=tmp_path, wake_word_enabled=True, engine="reflex", skip_startup_warmup=True))
    try:
        plan = await brain.plan(utterance, enforce_wake_word=False, voice_identity=SAM)
        assert cmd in _cmds(plan), (utterance, _cmds(plan))
        if cmd == "stop":
            assert _cmds(plan) == ["stop"]
    finally:
        await brain.close()


# ------------------------------------------------------------------------------------------- accepted cost


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Beni, sit down, no jump", "Beni, turn left, not right",
                                       "Beni, follow me, don't lose me", "Beni, sit down and don’t twirl"])
async def test_accepted_cost_mixed_negated_commands_do_nothing_physical(tmp_path: Path, utterance: str) -> None:
    brain = _brain(tmp_path, "hybrid", [DroidAction("sit", {}), DroidAction("turn", {"direction": "left", "degrees": 90}),
                                        DroidAction("follow_me", {"mode": "trail"})])
    try:
        for vid in (SAM, UNVERIFIED, None):
            plan = await brain.plan(utterance, enforce_wake_word=True, voice_identity=vid)
            assert not set(_cmds(plan)) & MOTION_CMDS and not _kinds(plan), (vid, _cmds(plan))
    finally:
        await brain.close()
    h = _Rt(tmp_path)
    try:
        await h.say(utterance)
        assert not h.moved() and not h.orients, (h.dispatched, h.orients)
    finally:
        await h.close()


@pytest.mark.parametrize("cmd", sorted(MOTION_CMDS))
def test_gate_refuses_every_non_allowlisted_command(cmd: str) -> None:
    """The gate is an allowlist: every planner command outside stop/estop/stop_follow/stop_patrol/beep/volume/eyes
    (so every motion-starting one, and any command added later) is refused on a negated turn."""
    from beni_droid.voice_gate import REFUSAL_REASON, apply_voice_gate

    plan = apply_voice_gate(DroidPlan(transcript="Beni, don't", actions=[DroidAction(cmd, {})]))
    assert plan.ignored and plan.ignore_reason == REFUSAL_REASON and plan.gate_dropped == [cmd] and plan.voice_gated
    control = apply_voice_gate(DroidPlan(transcript="Beni, please", actions=[DroidAction(cmd, {})]))
    assert [a.cmd for a in control.actions] == [cmd] and not control.voice_gated
