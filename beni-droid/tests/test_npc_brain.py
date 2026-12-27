"""Unit tests for Beni's Video-Game NPC Blackboard, Interruptible Goal Stack & SQLite Memory."""

from __future__ import annotations

from pathlib import Path

import pytest

from beni_droid.npc_brain import (
    P1_QUEST,
    P2_INTERRUPT,
    NpcDirector,
)


def test_npc_sqlite_persistence_and_decaying_beliefs(tmp_path: Path) -> None:
    d1 = NpcDirector(tmp_path)
    # Seeded family sheets exist immediately
    people = {p["person_id"]: p for p in d1.memory.list_people()}
    assert {"sam", "rose", "pat", "kit", "milo"}.issubset(people.keys())
    assert people["milo"]["preferred_speed"] == "soft"

    # Locate Rose at t=1000
    d1.blackboard.update_robot_state(x_m=0.0, y_m=0.0, yaw_deg=0.0)
    d1.on_speaker_located(
        {
            "found": True,
            "voice_speaker_id": "rose",
            "voice_speaker_name": "Rose",
            "bearing_x": -0.5,
            "approx_dist_m": 2.0,
            "target_id": 20,
            "matched_by": "voice_identity_exact",
        },
        now=1000.0,
    )
    b_now = d1.blackboard.where_is("rose", now=1000.0)
    b_later = d1.blackboard.where_is("rose", now=1180.0)  # +1 half-life (180s)
    assert b_now is not None and b_later is not None
    assert b_now["confidence"] > 0.85
    assert 0.40 <= b_later["confidence"] <= 0.50

    d1.memory.set_fact("rug_lip", "Use climb_reverse when crossing thick rug lip near cupboard")
    d1.close()

    # Re-open from SQLite on restart -> Rose's persisted location & facts survive!
    d2 = NpcDirector(tmp_path)
    persisted = d2.blackboard.where_is("rose", now=1060.0)
    assert persisted is not None and persisted["source"] == "persisted_memory"
    assert persisted["confidence"] > 0.55
    facts = {f["key"]: f["value"] for f in d2.memory.list_facts()}
    assert "rug_lip" in facts
    assert len(d2.memory.recent_episodes(5, person_id="rose")) >= 1
    d2.close()


def test_person_writes_skip_unused_readback(tmp_path: Path) -> None:
    npc = NpcDirector(tmp_path)
    try:
        statements: list[str] = []
        npc.memory._conn.set_trace_callback(statements.append)
        npc.on_voice_turn("", [], voice_identity={"speaker_id": "visitor", "tier": "family"}, now=1000.0)
        npc.blackboard.update_person_belief("pat", display_name="Pat", role="family_adult", x_m=2.0, now=1001.0)
        assert sum("FROM npc_people" in sql for sql in statements) == 2

        assert npc.memory.get_person("visitor")["interactions_count"] == 1
        assert npc.memory.get_person("pat")["last_x_m"] == 2.0
        row = npc.memory.upsert_person("visitor", interaction_inc=1)
        assert row == npc.memory.get_person("visitor")
        assert row["interactions_count"] == 2
    finally:
        npc.close()


def test_belief_updates_only_read_missing_profile_fields(tmp_path: Path) -> None:
    npc = NpcDirector(tmp_path)
    try:
        update = npc.blackboard.update_person_belief
        update("pat", display_name="Saved", role="guest", now=1000.0)
        statements: list[str] = []
        npc.memory._conn.set_trace_callback(statements.append)

        # Inside the write throttle, a complete video update needs no database access.
        live = update("pat", display_name="Live", role="family_adult", now=1001.0)
        assert live and (live.display_name, live.role) == ("Live", "family_adult")
        assert statements == []

        by_name = update("pat", display_name="New", now=1002.0)
        assert by_name and (by_name.display_name, by_name.role) == ("New", "guest")
        by_role = update("pat", role="family_adult", now=1003.0)
        assert by_role and (by_role.display_name, by_role.role) == ("Saved", "family_adult")
    finally:
        npc.close()


def test_snapshot_reads_roster_once_and_keeps_live_beliefs(tmp_path: Path) -> None:
    npc = NpcDirector(tmp_path)
    try:
        npc.blackboard.update_person_belief("pat", x_m=1.0, now=1000.0)
        npc.blackboard.update_person_belief("pat", x_m=2.0, now=1001.0)
        statements: list[str] = []
        npc.memory._conn.set_trace_callback(statements.append)
        snap = npc.snapshot(now=1002.0)

        people = {p["person_id"]: p for p in snap["people"]}
        beliefs = {b["person_id"]: b for b in snap["household_beliefs"]}
        assert people["pat"]["last_x_m"] == 1.0
        assert beliefs["pat"]["x_m"] == 2.0
        assert beliefs["rose"]["source"] == "persisted_memory"
        assert sum("FROM npc_people" in sql for sql in statements) == 1
    finally:
        npc.close()


def test_npc_interruptible_goal_stack_pause_resume_and_stop(tmp_path: Path) -> None:
    npc = NpcDirector(tmp_path)
    rose_vid = {"identity": "rose", "tier": "family", "speaker_id": "rose", "speaker_name": "Rose", "speaker_role": "family_adult"}
    kit_vid = {"identity": "kit", "tier": "family", "speaker_id": "kit", "speaker_name": "Kit", "speaker_role": "family_child"}

    # 1. Rose starts a persistent P1 quest ("follow_me")
    g_follow = npc.on_voice_turn("Hey Beni, follow me", [{"cmd": "follow_me", "args": {}}], voice_identity=rose_vid, now=100.0)
    assert g_follow is not None and g_follow.priority == P1_QUEST and g_follow.status == "RUNNING"

    # 2. Kit interrupts with a quick P2 command ("jump") -> follow_me PAUSES instead of disappearing!
    g_jump = npc.on_voice_turn("Hey Beni, jump", [{"cmd": "jump", "args": {}}], voice_identity=kit_vid, now=105.0)
    assert g_jump is not None and g_jump.priority == P2_INTERRUPT and g_jump.status == "RUNNING"
    assert npc.goals.active_goal is not None and npc.goals.active_goal.kind == "short:jump"
    assert len(npc.goals.paused_goals) == 1 and npc.goals.paused_goals[0].kind == "follow_me"

    # 3. Short jump finishes -> paused follow_me quest AUTOMATICALLY RESUMES!
    resumed = npc.on_turn_finished("succeeded", "Jump done", now=108.0)
    assert resumed is not None and resumed.kind == "follow_me" and resumed.status == "RUNNING"
    assert npc.goals.active_goal is not None and npc.goals.active_goal.kind == "follow_me"

    # 4. Compact prompt context stays lean and exposes active goal + beliefs
    ctx = npc.compact_prompt_context(now=109.0)
    assert ctx["active_goal"] == "follow_me"

    # 5. Explicit stop cancels ALL active & paused quests cleanly!
    npc.on_voice_turn("Stop right now", [{"cmd": "stop", "args": {}}], voice_identity=kit_vid, now=115.0)
    assert npc.goals.active_goal is None
    assert npc.goals.paused_goals == []
    npc.close()


@pytest.mark.asyncio
async def test_text_commands_only_read_prompt_memory_for_cloud_planning(tmp_path: Path) -> None:
    from unittest.mock import patch

    from beni_droid.app import DroidRuntime
    from beni_droid.brain import DroidPlan
    from beni_droid.config import DroidConfig

    runtime = DroidRuntime(DroidConfig(data_dir=tmp_path, auto_hunt=False))
    try:
        runtime.npc.memory.set_fact("test", "remembered")
        statements: list[str] = []
        runtime.npc.memory._conn.set_trace_callback(statements.append)
        result = await runtime.process_text_command("paper", enforce_wake_word=True)
        assert result["plan"]["ignore_reason"] == "wake_word_not_heard"
        assert not any("npc_facts" in sql or "npc_episodes" in sql for sql in statements)

        runtime.config.allow_cloud_llm_fallback = True
        text = "remember this spot as kitchen"
        with patch.object(runtime.brain, "_plan_groq", return_value=DroidPlan(text, ignored=True)) as planner:
            await runtime.process_text_command(text)
        context = planner.await_args.args[2]
        assert context["npc"]["facts"] == {"test": "remembered"}
        assert context["world"]["room"] == runtime.world_model.room_type
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_npc_runtime_where_is_and_kid_flip_safety(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace
    from beni_droid.app import DroidRuntime
    from beni_droid.config import DroidConfig

    cfg = DroidConfig(
        data_dir=tmp_path,
        engine="reflex",
        speaker_output="robot",
        wake_word_enabled=True,
        auto_hunt=False,
        start_simulator=False,
        idle_life_enabled=False,
        auto_eye_brightness=False,
        skip_startup_warmup=True,
    )
    runtime = DroidRuntime(cfg)
    runtime._loop = asyncio.get_running_loop()
    try:
        evts: list[dict] = []
        orig_broadcast = runtime._broadcast_json

        async def _cap(msg: dict) -> None:
            evts.append(msg)
            await orig_broadcast(msg)

        runtime._broadcast_json = _cap  # type: ignore[method-assign]
        sam_vid = {"identity": "sam", "tier": "owner_high", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner", "family_group": "owner"}

        # Seed Pat belief -> "Hey Beni, where is Pat?" hits <1ms where_is reflex & emits belief!
        runtime.npc.blackboard.update_person_belief(
            "pat",
            display_name="Pat",
            room="living room",
            x_m=-1.2,
            y_m=0.5,
            approx_dist_m=1.5,
            belief_state="VISIBLE",
        )
        await runtime.process_text_command("Hey Beni, where is Pat?", source="test", voice_identity=sam_vid)
        if runtime.executor._active_task:
            await runtime.executor._active_task
        belief_evts = [e for e in evts if e.get("type") == "person_located_belief" and e.get("person_id") == "pat"]
        assert belief_evts and belief_evts[-1]["belief"] is not None

        # Physical Beni hardware regression: firmware overestimates sitting/small child distance (1.77m)
        # even when bbox height is 0.76 of the frame -> bbox_h >= 0.72 guard MUST still block flip!
        fake_tel = SimpleNamespace(
            pitch_deg=0.0,
            roll_deg=0.0,
            charging=False,
            is_locked=False,
            battery_soc=91,
            obstacle_cm=0,
            targets=[SimpleNamespace(track_id=0, label="person", x=0.5, y=0.5, width=0.55, height=0.76, distance_m=1.77)],
        )
        orig_link = runtime.executor.link
        runtime.executor.link = SimpleNamespace(  # type: ignore[assignment]
            connected=True,
            is_physical=True,
            direct_ucp_plaintext=False,
            client=SimpleNamespace(telemetry=fake_tel),
        )
        evts.clear()
        ok_flip = await runtime.executor._check_flip_safety(force=False)
        runtime.executor.link = orig_link
        assert ok_flip is False
        assert any(e.get("type") == "action_blocked" and e.get("reason") == "child_too_close" for e in evts)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_live_room_vad_endpointing_and_followup_speaker_isolation(tmp_path: Path) -> None:
    """Regression for real living-room session: noisy fan floor must endpoint fast & toddler chatter must not hijack."""
    import numpy as np

    from beni_droid.brain import DroidBrain
    from beni_droid.config import DroidConfig
    from beni_droid.vad import StreamingVad

    # 1. Speech-relative VAD on realistic 0.018 room/fan floor must endpoint in <2.2s (NOT stuck to 7.0s!)
    sr = 16_000
    rng = np.random.default_rng(42)
    fan = rng.normal(0.0, 0.018, size=int(sr * 3.5)).astype(np.float32)
    # 0.9s clear speech burst (400 Hz + 900 Hz) at t=0.4s..1.3s
    t_sp = np.arange(int(sr * 0.9), dtype=np.float32) / sr
    speech = 0.11 * (0.6 * np.sin(2 * np.pi * 420 * t_sp) + 0.4 * np.sin(2 * np.pi * 920 * t_sp))
    sig = fan.copy()
    sig[int(sr * 0.4) : int(sr * 1.3)] += speech
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2").tobytes()

    vad = StreamingVad(
        sample_rate=sr,
        threshold_rms=0.026,
        min_speech_ms=260,
        end_silence_ms=440,
        max_utterance_ms=5000,
        pre_roll_ms=420,
    )
    end_t = None
    for i in range(0, len(pcm), 640):
        ev = vad.feed(pcm[i : i + 640], input_rate=sr)
        if ev.utterance_wav:
            end_t = (i + 640) / 2 / sr
            break
    assert end_t is not None and end_t <= 2.1, f"VAD stayed stuck open too long: end_t={end_t}"

    # 2. Sam wakes Beni -> Milo's "Ready, set, go!" inside follow-up window MUST BE IGNORED!
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, active_conversation_window_s=5.0)
    brain = DroidBrain(cfg)
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}
    mic_vid = {"identity": "milo", "tier": "family", "speaker_id": "milo", "speaker_name": "Milo"}

    p1 = await brain.plan("Hey Benny, do a backflip", enforce_wake_word=True, voice_identity=sam_vid)
    assert not p1.ignored and p1.actions[0].cmd == "flip"

    p_kid = await brain.plan("Ready, set, go!", enforce_wake_word=True, voice_identity=mic_vid)
    assert p_kid.ignored is True and p_kid.actions == []

    # Same speaker casual chatter without wake word ("Yeah.") MUST ALSO BE IGNORED!
    p_casual = await brain.plan("Yeah.", enforce_wake_word=True, voice_identity=sam_vid)
    assert p_casual.ignored is True and p_casual.actions == []

    # Same speaker direct reflex follow-up ("sit down") inside 5s window STILL works!
    p_follow = await brain.plan("sit down", enforce_wake_word=True, voice_identity=sam_vid)
    assert not p_follow.ignored and p_follow.actions[0].cmd == "sit"
    await brain.close()


@pytest.mark.asyncio
async def test_council_round1_fixes_leds_vad_reflex_and_npc_lifecycle(tmp_path: Path) -> None:
    """Behavioral regressions for all Council Round 1 blockers across LEDs, VAD, Brain, Actions & NPC."""
    from types import SimpleNamespace
    import numpy as np

    from beni_droid.brain import DroidBrain
    from beni_droid.config import DroidConfig
    from beni_droid.eye_lighting import EyeLightingController
    from beni_droid.npc_brain import NpcDirector, P1_QUEST
    from beni_droid.vad import StreamingVad

    # 1. EyeLightingController: steady blue hold (hold_sec=None), no tick() overwrite during continuous expr, restore_idle()
    led_calls: list[tuple] = []
    cur_eye_state = {"mode": "firmware", "color": "", "until_release": False}

    class _FakeEyes:
        def eyes_status(self):
            return dict(cur_eye_state)

        async def set_color(self, r, g, b, w=0, *, hold_sec=30.0, brightness=1.0):
            led_calls.append(("set_color", r, g, b, w, hold_sec, round(brightness, 2)))
            cur_eye_state.update({"mode": "color", "color": f"#{r:02x}{g:02x}{b:02x}", "until_release": hold_sec is None})

        async def play_expression(self, name, loops=1, brightness=1.0):
            led_calls.append(("play_expression", name, loops, round(brightness, 2)))
            cur_eye_state.update({"mode": "expression", "expression": name, "until_release": loops == 0})

    fake_link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=SimpleNamespace(eyes=_FakeEyes()))
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, active_conversation_window_s=5.0, auto_eye_brightness=False)
    eye = EyeLightingController(fake_link, cfg)
    assert await eye.apply_idle_hold(force=True) is True
    assert led_calls[-1] == ("set_color", 0, 64, 255, 0, None, 0.5)
    # Redundant non-forced idle hold when already holding blue must be a no-op (prevents stop/start flicker!)
    assert await eye.apply_idle_hold(force=False) is False
    # Timed color pulse MUST pass hold_sec=None on wire so LedController never expires into white!
    await eye.set_color(0, 125, 255, 0, hold_sec=0.5)
    assert led_calls[-1][5] is None
    # Continuous expression must not be overwritten by tick() and restore_idle() restores solid blue
    await eye.play_expression("cool", loops=0)
    eye._last_sample_ts = 0.0
    await eye.tick()
    assert cur_eye_state["mode"] == "expression"
    await eye.restore_idle()
    assert cur_eye_state["mode"] == "color" and cur_eye_state["color"] == "#0040ff"
    eye.close()

    # 2. StreamingVad: noise floor MUST NOT run away under 0.032 room murmur, and suppress_for keeps active speech!
    sr = 16_000
    rng = np.random.default_rng(7)
    vad = StreamingVad(sample_rate=sr, threshold_rms=0.026, min_speech_ms=120, end_silence_ms=300)
    murmur = np.clip(rng.normal(0.0, 0.024, size=sr * 3) * 32767.0, -32768, 32767).astype("<i2").tobytes()
    for i in range(0, len(murmur), 640):
        vad.feed(murmur[i : i + 640], input_rate=sr)
    assert vad._noise_floor <= 0.026 * 0.75, f"VAD noise floor ran away: {vad._noise_floor}"
    # Active speech in progress must NOT be wiped by suppress_for()!
    t_sp = np.arange(int(sr * 0.24), dtype=np.float32) / sr
    sp_pcm = np.clip(0.12 * np.sin(2 * np.pi * 500 * t_sp) * 32767.0, -32768, 32767).astype("<i2").tobytes()
    for i in range(0, len(sp_pcm), 640):
        vad.feed(sp_pcm[i : i + 640], input_rate=sr)
    assert vad.active is True
    vad.suppress_for(0.25)
    assert vad.active is True and len(vad._active_buf) > 0

    # 3. Brain: negation safety ("don't flip"), strict follow-up speaker lock, no stunts without wake word, wake-period reflex
    brain = DroidBrain(cfg)
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}
    short_vid = {"identity": "unknown", "tier": "unverified_short", "speaker_id": "", "speaker_name": ""}
    p_noflip = await brain.plan("Hey Beni, don't flip", enforce_wake_word=True, voice_identity=sam_vid)
    assert all(a.cmd != "flip" for a in p_noflip.actions)
    p_wake_dot = await brain.plan("Hey Beni. Turn around.", enforce_wake_word=True, voice_identity=sam_vid)
    assert not p_wake_dot.ignored and p_wake_dot.route == "reflex" and p_wake_dot.actions[0].cmd == "turn_around"
    # Short unverified shout inside 5s window MUST NOT bypass Sam's speaker lock!
    p_short = await brain.plan("sit down", enforce_wake_word=True, voice_identity=short_vid)
    assert p_short.ignored is True
    # Even same speaker inside 5s window cannot run a stunt ("jump"/"flip") without wake word!
    p_stunt_nowake = await brain.plan("jump", enforce_wake_word=True, voice_identity=sam_vid)
    assert p_stunt_nowake.ignored is True and p_stunt_nowake.ignore_reason == "followup_stunt_requires_wake"
    # Toddler saying "Hop like a bunny!" MUST NOT wake Beni!
    mic_vid = {"identity": "milo", "tier": "family", "speaker_id": "milo", "speaker_name": "Milo"}
    p_bunny = await brain.plan("Hop like a bunny!", enforce_wake_word=True, voice_identity=mic_vid)
    assert p_bunny.ignored is True
    await brain.close()

    # 4. NPC: `sit` cancels follow_me (doesn't auto-resume!) & stale pre-restart goals expire cleanly on boot
    npc1 = NpcDirector(tmp_path)
    npc1.on_voice_turn("Hey Beni, follow me", [{"cmd": "follow_me", "args": {"mode": "orbit"}}], voice_identity=sam_vid, turn_id=101)
    assert npc1.goals.active_goal is not None and npc1.goals.active_goal.kind == "follow_me"
    npc1.on_voice_turn("Hey Beni, sit down", [{"cmd": "sit", "args": {}}], voice_identity=sam_vid, turn_id=102)
    assert npc1.goals.active_goal is None and npc1.goals.paused_goals == []
    # Persist an active quest, close, and re-open -> must NOT stay queued for surprise auto-movement on reboot!
    npc1.goals.push_goal("follow_me", priority=P1_QUEST, owner_person_id="sam", resumable=True)
    npc1.close()
    npc2 = NpcDirector(tmp_path)
    assert npc2.goals.active_goal is None and npc2.goals.paused_goals == []
    npc2.close()
