"""Tests for command-gated phonetic wake recovery ('Hey Droid'/'Hey Troy'/'Then he') & UtteranceHealthMonitor."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from beni_droid.brain import DroidBrain
from beni_droid.config import DroidConfig
from beni_droid.utterance_monitor import UtteranceHealthMonitor


@pytest.mark.asyncio
async def test_strict_droid_wake_and_phonetic_recovery_on_recorded_session_utterances(tmp_path: Path) -> None:
    """Replays exact 03:43-03:45 recorded transcripts: accepts all real commands, ignores all background chatter."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True)
    brain = DroidBrain(cfg)
    other_vid = {"identity": "other", "tier": "other", "speaker_id": "", "speaker_name": "Stranger"}
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}
    kit_vid = {"identity": "kit", "tier": "family", "speaker_id": "kit", "speaker_name": "Kit"}

    try:
        # 1. Exact "Hey Droid, jump." even when noisy mic scores tier="other" MUST be accepted!
        p1 = await brain.plan("Hey Droid, jump.", enforce_wake_word=True, voice_identity=other_vid)
        assert p1.ignored is False
        assert p1.actions and p1.actions[0].cmd == "jump"

        # 2. Recorded Parakeet phonetic near-misses for verified household voices MUST be recovered!
        p2 = await brain.plan("Hey, Troy, jump.", enforce_wake_word=True, voice_identity=sam_vid)
        assert p2.ignored is False
        assert p2.actions and p2.actions[0].cmd == "jump"

        p4 = await brain.plan("He drawed the strikes forward.", enforce_wake_word=True, voice_identity=sam_vid)
        assert p4.ignored is False
        assert p4.actions and p4.actions[0].cmd == "move" and p4.actions[0].args.get("direction") == "forward"

        # 2b. Unverified 'other' voices MUST NOT bypass strict wake via phonetic aliases or common English phrases!
        brain._last_engaged_ts = 0.0
        brain._last_strict_wake_ts = 0.0
        p3 = await brain.plan("Then he come over here.", enforce_wake_word=True, voice_identity=other_vid)
        assert p3.ignored is True
        p5 = await brain.plan("Has any do a backflip?", enforce_wake_word=True, voice_identity=sam_vid)
        assert p5.ignored is True
        p6 = await brain.plan("Hey baby, go to the T V.", enforce_wake_word=True, voice_identity=other_vid)
        assert p6.ignored is True

        # 3. Recorded kids' background chatter MUST STILL be 100% ignored (zero false triggers!)
        brain._last_engaged_ts = 0.0
        brain._last_strict_wake_ts = 0.0
        chatter = [
            ("Check it out.", kit_vid),
            ("That bad road.", kit_vid),
            ("Raw child, you open up.", kit_vid),
            ("You're drawing.", kit_vid),
            ("Get all this stuff to kiss.", kit_vid),
            ("Oh really? Oh shit.", other_vid),
            ("Dude, you do that. Dude, did you play it?", kit_vid),
            ("Help me!", kit_vid),
            ("Not the corner wood.", other_vid),
            ("Hey Floyd, great fool.", other_vid),  # no valid robot command verb -> must NOT false-trigger!
        ]
        for text, vid in chatter:
            p = await brain.plan(text, enforce_wake_word=True, voice_identity=vid)
            assert p.ignored is True, f"Background chatter falsely accepted: {text!r} -> {p.actions}"
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_utterance_monitor_validates_outcomes_flags_misses_and_self_heals(tmp_path: Path) -> None:
    mon = UtteranceHealthMonitor(tmp_path)

    # 1. Suspected missed command -> flagged & persisted
    inc1 = mon.validate_utterance(
        turn_id=101,
        transcript="Hey Droid, jump.",
        status="ignored",
        ignore_reason="non_owner_no_strict_wake",
        speaker="Stranger",
        tier="other",
        stt_ms=190.0,
    )
    assert inc1 is not None and inc1["kind"] == "missed_command_suspected"

    # 2. Blocked command outcome -> flagged & triggers 2-incident escalation alert
    mon.validate_utterance(
        turn_id=102,
        transcript="Benny, turn around.",
        status="accepted",
        actions=[{"cmd": "turn_around", "args": {}}],
        speaker="Sam",
        tier="owner_maybe",
        stt_ms=160.0,
        telemetry={"posture": "BALANCING", "yaw_deg": 0.0, "velocity_mps": 0.02},
    )
    inc2 = mon.validate_outcome(
        turn_id=102,
        transcript="Benny, turn around.",
        status="blocked",
        detail="Uncommanded motion (v=0.16 m/s)",
        steps=[{"cmd": "turn_around", "status": "blocked", "ms": 4}],
        is_physical=True,
        picked_up=True,
    )
    assert inc2 is not None and inc2["kind"] == "command_blocked"
    alert = mon.needs_escalation_alert()
    assert alert is not None and alert["count_in_window"] == 2

    # 3. Silent no-op physical motion detection (returns succeeded in 5ms with zero state change!)
    mon.validate_utterance(
        turn_id=103,
        transcript="Beni, sit down.",
        status="accepted",
        actions=[{"cmd": "sit", "args": {}}],
        telemetry={"posture": "BALANCING", "yaw_deg": 0.0, "velocity_mps": 0.0},
    )
    inc3 = mon.validate_outcome(
        turn_id=103,
        transcript="Beni, sit down.",
        status="succeeded",
        steps=[{"cmd": "sit", "status": "succeeded", "ms": 5}],
        telemetry={"posture": "BALANCING", "yaw_deg": 0.0, "velocity_mps": 0.0},
        is_physical=True,
    )
    assert inc3 is not None and inc3["kind"] == "silent_noop_motion"

    # 4. Passive observer invariant: tick_self_heal MUST NEVER bypass SafetyInterlock or block _telemetry_loop on mic RPCs!
    fake_ex = SimpleNamespace(
        is_picked_up_or_tilted=True,
        _tilt_interlock=True,
        _tilt_interlock_detail="Test lock",
    )
    mic_restarted: list[bool] = []

    class _FakeLink:
        is_physical = True
        direct_ucp_plaintext = False

        async def set_robot_mic_listening(self, on: bool) -> None:
            mic_restarted.append(on)

    tel_ok = {
        "connected": True,
        "pitch_deg": -10.5,
        "roll_deg": 0.4,
        "velocity_mps": 0.11,
        "intercom": {"rx_frames": 500, "rx_age_s": 6.0},
    }
    assert await mon.tick_self_heal(executor=fake_ex, link=_FakeLink(), telemetry=tel_ok, now=100.0) == []
    assert await mon.tick_self_heal(executor=fake_ex, link=_FakeLink(), telemetry=tel_ok, now=104.5) == []
    assert mic_restarted == []
    assert fake_ex._tilt_interlock is True
    assert (tmp_path / "self_heal_incidents.jsonl").is_file()
    assert (tmp_path / "monitor_triage_latest.json").is_file()


@pytest.mark.asyncio
async def test_0400_session_command_fixes_and_zero_white_flash_physical_eyes(tmp_path: Path) -> None:
    """Verifies fragment guard, look-this-way, flip ASR variants, and gapless W=0 eye expressions on physical LedController."""
    from nebi.domains.led import LedController

    from beni_droid.eye_lighting import EyeLightingController

    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, auto_eye_brightness=False)
    brain = DroidBrain(cfg)
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}
    rose_vid = {"identity": "rose", "tier": "family", "speaker_id": "rose", "speaker_name": "Rose"}
    try:
        # 1. Cut-off fragment "Hey Benny, do" -> pure attentive chirp, NEVER a hallucinated flip!
        p_frag = await brain.plan("Hey Benny, do", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_frag.ignored is False
        assert p_frag.actions and all(a.cmd == "beep" for a in p_frag.actions)

        # 2. "Benny, look this way." -> identify_speaker (actually turns to face speaker!)
        p_look = await brain.plan("Benny, look this way.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_look.ignored is False
        assert p_look.actions and p_look.actions[0].cmd == "identify_speaker"

        # 3. Flip ASR near-misses ("slip to the right", "front clip", "back tip") -> deterministic <1ms reflex flip!
        p_slip = await brain.plan("Hey Benny, do you all slip to the right?", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_slip.actions and p_slip.actions[0].cmd == "flip" and p_slip.actions[0].args["direction"] == "right"

        p_fclip = await brain.plan("Hey Benny, do a front clip?", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_fclip.actions and p_fclip.actions[0].cmd == "flip" and p_fclip.actions[0].args["direction"] == "front"
    finally:
        await brain.close()

    # 4. Physical eye expressions MUST stay in uninterrupted mode="color" with W=0 (zero _stop_locked white flash!)
    published: list[dict] = []

    class _Bus:
        def publish(self, topic: str, **kw) -> int:
            if topic == "/cmd/led/ctrl_oneway":
                published.append(kw)
            return 1

    led = LedController(_Bus())  # type: ignore[arg-type]
    fake_link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=SimpleNamespace(eyes=led))
    eye = EyeLightingController(fake_link, cfg)
    try:
        await eye.apply_idle_hold(force=True)
        task_before = led._led_task
        assert await eye.play_expression("dizzy", loops=1) is True
        assert led._led_task is task_before, "play_expression restarted LedController task (causes white flash!)"
        assert led.eyes_status()["mode"] == "color"
        assert led.eyes_status()["rgbw"][3] == 0, "White channel W must stay 0!"
    finally:
        eye.close()
        await led.stop()


@pytest.mark.asyncio
async def test_rose_voice_id_margin_adaptation_and_wake_listening(tmp_path: Path) -> None:
    """Regression suite for every recorded failure mode where Beni failed to listen to Rose."""
    import json
    import numpy as np
    from beni_droid.brain import DroidPlan
    from beni_droid.person_identity import PersonIdentityBinder, demographic_compatibility
    from beni_droid.vad import pcm16_to_wav
    from beni_droid.voice_identity import OwnerVoiceVerifier

    # 1. Build a synthetic 5-speaker household gallery with orthogonal 16-dim centroids
    g_root = tmp_path / "gallery_root"
    gal = g_root / "gallery"
    basis = np.eye(16, dtype=np.float32)
    speakers = {
        "sam": ("Sam Example", "owner", True, basis[0]),
        "rose": ("Rose Example", "partner / mum", False, basis[1]),
        "pat": ("Pat Example", "grandma", False, basis[2]),
        "kit": ("Kit Example", "child", False, basis[3]),
        "milo": ("Milo Example", "younger child", False, basis[4]),
    }
    doc = {"speakers": {}}
    for sid, (disp, role, is_own, vec) in speakers.items():
        sdir = gal / sid
        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / "wespeaker_centroid.npy", vec)
        doc["speakers"][sid] = {"id": sid, "display_name": disp, "role": role, "is_owner": is_own}
    (g_root / "profiles.json").write_text(json.dumps(doc), encoding="utf-8")

    # 1.2s active speech WAV
    t = np.linspace(0, 1.2, int(16000 * 1.2), endpoint=False, dtype=np.float32)
    wav_1200ms = pcm16_to_wav((np.sin(2 * np.pi * 240.0 * t) * 0.35 * 32767.0).astype("<i2").tobytes(), 16000)

    def _vec_with_scores(scores: dict[str, float]) -> np.ndarray:
        v = np.zeros(16, dtype=np.float32)
        for sid, sc in scores.items():
            v += sc * speakers[sid][3]
        rem = max(0.0, 1.0 - float(np.dot(v, v)))
        v[15] = np.sqrt(rem)
        return v / float(np.linalg.norm(v))

    # 1a. Rose indoor robot-mic score (0.307 vs runner-up 0.184, margin=+0.123) MUST match Rose (family)!
    emb_box = {"vec": _vec_with_scores({"rose": 0.307, "kit": 0.184, "sam": 0.183})}
    verifier = OwnerVoiceVerifier(
        household_gallery_dir=g_root,
        family_embedder=lambda _x, _sr: emb_box["vec"],
    )
    res_rose_indoor = verifier.verify_sync(wav_1200ms)
    assert res_rose_indoor.tier == "family"
    assert res_rose_indoor.speaker_id == "rose"
    assert res_rose_indoor.reason == "adult_margin_match"

    # 1b. TV/stranger clips (pat=0.242/kit=0.219; milo=0.310/kit=0.204) MUST stay Stranger (other)!
    emb_box["vec"] = _vec_with_scores({"pat": 0.242, "kit": 0.219, "milo": 0.177})
    res_tv1 = verifier.verify_sync(wav_1200ms)
    assert res_tv1.tier == "other"

    emb_box["vec"] = _vec_with_scores({"milo": 0.310, "kit": 0.204, "pat": 0.069})
    res_tv2 = verifier.verify_sync(wav_1200ms)
    assert res_tv2.tier == "other"

    # 1c. Default verifier keeps centroids FROZEN (prevents runaway robot-mic drift), while explicit opt-in
    # adaptation persists robot_mic_centroid.npy ONLY when strongly aligned with enrolled base centroid!
    emb_box["vec"] = _vec_with_scores({"rose": 0.60, "pat": 0.12, "kit": 0.08})
    res_rose_strong = verifier.verify_sync(wav_1200ms)
    assert res_rose_strong.tier == "family" and res_rose_strong.speaker_id == "rose"
    assert not (gal / "rose" / "robot_mic_centroid.npy").is_file()

    opt_in_verifier = OwnerVoiceVerifier(
        household_gallery_dir=g_root,
        adapt_robot_mic_centroids=True,
        family_embedder=lambda _x, _sr: emb_box["vec"],
    )
    res_opt_in = opt_in_verifier.verify_sync(wav_1200ms)
    assert res_opt_in.tier == "family" and res_opt_in.speaker_id == "rose"
    assert (gal / "rose" / "robot_mic_centroid.npy").is_file()
    assert np.allclose(np.load(gal / "rose" / "wespeaker_centroid.npy"), basis[1])

    # 2. Repeated wake ("Benny. Benny.") + follow-up ("Look this way.") even if scored as other!
    cfg = DroidConfig(data_dir=tmp_path, engine="hybrid", wake_word_enabled=True, active_conversation_window_s=5.0)
    brain = DroidBrain(cfg)
    other_vid = {"identity": "other", "tier": "other", "speaker_id": "", "speaker_name": "Stranger", "speaker_role": "stranger"}
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner"}
    rose_vid = {"identity": "rose", "tier": "family", "speaker_id": "rose", "speaker_name": "Rose", "speaker_role": "family_adult"}
    kit_vid = {"identity": "kit", "tier": "family", "speaker_id": "kit", "speaker_name": "Kit", "speaker_role": "family_child"}

    # Stub LLM to simulate Groq returning llm_not_a_command on garbled greeting / third-person chatter
    async def _fake_groq(raw: str, effective: str, ctx: dict, stt_ms: float) -> DroidPlan:
        return DroidPlan(transcript=raw, ignored=True, ignore_reason="llm_not_a_command", route="groq:stub", stt_ms=stt_ms)

    brain._plan_groq = _fake_groq  # type: ignore[method-assign]
    try:
        p_rep = await brain.plan("Benny. Benny.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_rep.ignored is False
        assert p_rep.subtitle == "Bweep? Listening!"

        p_look_followup = await brain.plan("Look this way.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_look_followup.ignored is False
        assert p_look_followup.actions and p_look_followup.actions[0].cmd == "identify_speaker"

        # 3. Garbled repeated wake ("Hi Benny. Hi Attorney.") strips cleanly in <1 ms to wake-listening chirp,
        # while third-person chatter mentioning Benny stays ignored!
        p_greet = await brain.plan("Hi Benny. Hi Attorney.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_greet.ignored is False
        assert p_greet.mood == "listening"
        assert p_greet.beep_style == "listening"
        assert p_greet.actions and p_greet.actions[0].cmd == "beep"

        p_third = await brain.plan(
            "The best way to do it would be to change the software running on Benny.",
            enforce_wake_word=True,
            voice_identity=sam_vid,
        )
        assert p_third.ignored is True and p_third.ignore_reason == "llm_not_a_command"

        # 4. Rose's spinning emergency stop ("Hey Billy stopped.") stops Beni immediately!
        p_billy_stop = await brain.plan("Hey Billy stopped.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_billy_stop.ignored is False
        assert p_billy_stop.actions and p_billy_stop.actions[0].cmd == "stop"

        # 5. Adult co-owner handoff: Sam wakes Beni -> Rose can follow up with safe reflex; Kit stays locked out!
        p_sam = await brain.plan("Hey Benny, turn around.", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_sam.ignored is False
        p_kit_block = await brain.plan("Look this way.", enforce_wake_word=True, voice_identity=kit_vid)
        assert p_kit_block.ignored is True
        p_rose_ok = await brain.plan("Look this way.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_rose_ok.ignored is False
        assert p_rose_ok.actions and p_rose_ok.actions[0].cmd == "identify_speaker"
    finally:
        await brain.close()

    # 6. Demographic contradiction guard: "woman in dark clothing" NEVER binds to Milo (male child)
    # and corrupted persisted appearance is purged on boot!
    store = tmp_path / "person_profiles.json"
    store.write_text(
        json.dumps(
            {
                "profiles": {
                    "milo": {
                        "person_id": "milo",
                        "display_name": "Milo",
                        "role": "family_child",
                        "age_group": "child",
                        "gender_hint": "male",
                        "appearance_today": "woman in dark clothing",
                        "appearance_ts": 100.0,
                        "torso_hist": [0.1] * 24,
                        "torso_hist_ts": 100.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    binder = PersonIdentityBinder(tmp_path)
    assert binder._profiles["milo"]["appearance_today"] == ""
    assert binder._profiles["milo"]["torso_hist"] is None
    assert demographic_compatibility(binder._profiles["milo"], "woman in dark clothing", age_group_hint="child") <= -0.50


@pytest.mark.asyncio
async def test_repeated_garbled_wake_long_gap_listening_and_yes_no_signals(tmp_path: Path) -> None:
    """Verify repeated/garbled wakes, long 10s+ wake-to-command gaps, and Cyan/Green/Red audio+eye feedback."""
    from types import SimpleNamespace
    from nebi.domains.led import LedController
    from beni_droid.actions import DroidExecutor
    from beni_droid.brain import DroidPlan
    from beni_droid.droid_voice import StarWarsDroidSynth
    from beni_droid.eye_lighting import EyeLightingController

    cfg = DroidConfig(
        data_dir=tmp_path,
        engine="hybrid",
        wake_word_enabled=True,
        wake_listen_window_s=14.0,
        active_conversation_window_s=10.0,
        auto_eye_brightness=False,
        speaker_output="browser",
    )
    brain = DroidBrain(cfg)
    rose_vid = {"identity": "rose", "tier": "family", "speaker_id": "rose", "speaker_name": "Rose", "speaker_role": "family_adult"}
    other_vid = {"identity": "other", "tier": "other", "speaker_id": "", "speaker_name": "Stranger", "speaker_role": "stranger"}

    async def _fake_groq(raw: str, effective: str, ctx: dict, stt_ms: float) -> DroidPlan:
        return DroidPlan(transcript=raw, ignored=True, ignore_reason="llm_not_a_command", route="groq:stub", stt_ms=stt_ms)

    brain._plan_groq = _fake_groq  # type: ignore[method-assign]
    try:
        # 1. Garbled repeated wake + command ("Hey Benny, hey attorney, turn around.") -> instant <1ms reflex!
        p_garb_cmd = await brain.plan("Hey Benny, hey attorney, turn around.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_garb_cmd.ignored is False and p_garb_cmd.route == "reflex"
        assert p_garb_cmd.actions and p_garb_cmd.actions[0].cmd == "turn_around"

        # 2. Protected command verb after "hey" ("Hey Benny, hey look at me.") -> NOT stripped!
        p_hey_look = await brain.plan("Hey Benny, hey look at me.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_hey_look.ignored is False and p_hey_look.actions[0].cmd == "identify_speaker"

        # 3. Repeated trailing "hey" ("Hey Benny, hey Benny, hey.") -> pure listening state!
        p_listen = await brain.plan("Hey Benny, hey Benny, hey.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_listen.ignored is False and p_listen.mood == "listening" and p_listen.beep_style == "listening"
        assert brain.listening_window_remaining_s > 12.0

        # 4. Big 10-second gap between "Hey Benny" and "Go to the kitchen" -> STILL executes!
        brain._armed_listen_until -= 10.0
        brain._last_engaged_ts -= 10.0
        assert brain.listening_window_remaining_s > 2.0
        p_kitchen = await brain.plan("Go to the kitchen.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_kitchen.ignored is False and p_kitchen.route == "reflex"
        assert p_kitchen.actions and p_kitchen.actions[0].cmd == "go_to" and p_kitchen.actions[0].args["target"] == "kitchen"
        assert brain.listening_window_remaining_s == 0.0  # consumed!

        # 5. Pure wake -> 9s pause -> stray 1-word "Yeah." ignored WITHOUT disarming -> "Do a backflip" executes!
        p_w2 = await brain.plan("Hey Benny.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_w2.mood == "listening"
        brain._armed_listen_until -= 9.0
        p_chatter = await brain.plan("Yeah.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_chatter.ignored is True and p_chatter.addressed is False
        assert brain.listening_window_remaining_s > 3.0  # still armed!
        p_flip = await brain.plan("Do a backflip.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_flip.ignored is False and p_flip.actions and p_flip.actions[0].cmd == "flip"

        # 6. Direct leading-wake nonsense that LLM rejects sets addressed=True so Beni emits NO chirp!
        p_no = await brain.plan("Hey Benny, please file my Australian tax return tomorrow.", enforce_wake_word=True, voice_identity=rose_vid)
        assert p_no.ignored is True and p_no.addressed is True

        # 7. Unverified other voice after 10s gap still works for safe command ("Look this way.")
        p_w_other = await brain.plan("Benny. Benny.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_w_other.mood == "listening"
        brain._last_strict_wake_ts -= 10.0
        p_other_look = await brain.plan("Look this way.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_other_look.ignored is False and p_other_look.actions[0].cmd == "identify_speaker"
    finally:
        await brain.close()

    # 8. Audio synth + physical zero-white-flash Cyan (Listening) / Green (YES) / Red-Orange (NO) eyes!
    synth = StarWarsDroidSynth()
    u_listen = synth.synthesize("listening", volume=0.5)
    u_yes = synth.synthesize("affirmative", volume=0.5)
    u_no = synth.synthesize("negative", volume=0.5)
    assert len(u_listen.pcm48) > 8000 and len(u_yes.pcm48) > 8000 and len(u_no.pcm48) > 10000

    class _Bus:
        def publish(self, topic: str, **kw) -> int:
            return 1

    led = LedController(_Bus())  # type: ignore[arg-type]
    fake_link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=SimpleNamespace(eyes=led))
    eye = EyeLightingController(fake_link, cfg)
    ex = DroidExecutor(fake_link, cfg, eye_lighting=eye)
    try:
        await eye.apply_idle_hold(force=True)
        task0 = led._led_task

        await ex.emit_beep("listening", subtitle="Bweep? Listening!", expression="listening")
        assert led._led_task is task0
        assert led.eyes_status()["rgbw"] == [0, 240, 210, 0]  # Aqua-Cyan, W=0!

        await ex.emit_beep("affirmative", subtitle="Heading to kitchen!", expression="happy")
        assert led._led_task is task0
        assert led.eyes_status()["rgbw"] == [0, 255, 95, 0]   # Emerald Green, W=0!

        await ex.emit_beep("negative", subtitle="Nope!", expression="no")
        assert led._led_task is task0
        assert led.eyes_status()["rgbw"] == [255, 40, 10, 0]  # Red-Orange, W=0!
    finally:
        eye.close()
        await led.stop()



