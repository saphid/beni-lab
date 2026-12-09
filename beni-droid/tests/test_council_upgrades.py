"""Unit tests covering visual clearance fail-safe, voiceprint verification, droid styles, and universal child stop."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beni_droid.brain import DroidBrain
from beni_droid.config import DroidConfig
from beni_droid.droid_voice import DROID_STYLES, StarWarsDroidSynth
from beni_droid.vad import pcm16_to_wav
from beni_droid.visual_reflex import analyze_clearance
from beni_droid.voice_identity import OwnerVoiceVerifier


def test_visual_clearance_fails_safe_on_missing_or_corrupt_jpeg() -> None:
    missing = analyze_clearance(None)
    assert missing.valid is False and missing.blocked_front is True
    corrupt = analyze_clearance(b"not-a-jpeg")
    assert corrupt.valid is False and corrupt.blocked_front is True


def test_droid_synth_renders_all_expressive_styles() -> None:
    synth = StarWarsDroidSynth()
    for style in ("smug", "indignant", "suspicious", "sheepish", "grumble", "purr", "owner_greet", "listening", "negative"):
        assert style in DROID_STYLES
        utt = synth.synthesize(style, volume=0.7)
        assert len(utt.pcm48) > 1000 and utt.duration_s > 0.1


@pytest.mark.asyncio
async def test_voiceprint_verifier_and_universal_child_stop(tmp_path: Path) -> None:
    c_path = tmp_path / "sam_centroid.npy"
    sam_vec = np.zeros(256, dtype=np.float32)
    sam_vec[0] = 1.0
    np.save(c_path, sam_vec)

    def _sim_embed(target_sim: float):
        v = np.zeros(256, dtype=np.float32)
        v[0] = target_sim
        v[1] = float(np.sqrt(max(0.0, 1.0 - target_sim * target_sim)))
        return lambda _arr, _sr: v

    t = np.linspace(0, 0.6, int(16000 * 0.6), endpoint=False, dtype=np.float32)
    pcm = (np.sin(2 * math.pi * 240.0 * t) * 0.35 * 32767.0).astype("<i2").tobytes()
    wav = pcm16_to_wav(pcm, 16000)

    v_child = OwnerVoiceVerifier(centroid_path=c_path, data_dir=tmp_path, embedder=_sim_embed(0.676))
    r_child = v_child.verify_sync(wav)
    assert r_child.tier == "other" and r_child.identity == "other"

    v_sam = OwnerVoiceVerifier(centroid_path=c_path, data_dir=tmp_path, embedder=_sim_embed(0.806))
    r_sam = v_sam.verify_sync(wav)
    assert r_sam.tier == "owner_high" and r_sam.identity == "sam"

    # Universal safety stop must work in <1ms reflex even when a child's voice says "Hey Penny stop right now"
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, skip_startup_warmup=True)
    brain = DroidBrain(cfg)
    try:
        tv_plan = await brain.plan("Hey Penny, pass the salt", enforce_wake_word=True, voice_identity=r_child.to_dict())
        assert tv_plan.ignored is True

        stop_plan = await brain.plan("Hey Penny stop right now", enforce_wake_word=True, voice_identity=r_child.to_dict())
        assert stop_plan.ignored is False
        assert stop_plan.route == "reflex"
        assert [a.cmd for a in stop_plan.actions] == ["stop"]

        casual = await brain.plan("don't stop playing with the water", enforce_wake_word=True, voice_identity=r_child.to_dict())
        assert casual.ignored is True
    finally:
        await brain.close()


def test_family_voice_gallery_recognizes_enrolled_member(tmp_path: Path) -> None:
    g_root = tmp_path / "household"
    g_dir = g_root / "gallery"
    basis = {
        "sam": (0, "Sam Example", "owner", True),
        "rose": (1, "Rose Example", "partner / mum", False),
    }
    speakers_doc: dict[str, Any] = {}
    vecs: dict[str, np.ndarray] = {}
    for sid, (idx, disp, role, is_own) in basis.items():
        v = np.zeros(256, dtype=np.float32)
        v[idx] = 1.0
        vecs[sid] = v
        sdir = g_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / "wespeaker_centroid.npy", v)
        speakers_doc[sid] = {"id": sid, "display_name": disp, "role": role, "is_owner": is_own}
    (g_root / "profiles.json").write_text(__import__("json").dumps({"speakers": speakers_doc}), encoding="utf-8")

    c_path = tmp_path / "sam_ve.npy"
    np.save(c_path, vecs["sam"])
    t = np.linspace(0, 0.6, int(16000 * 0.6), endpoint=False, dtype=np.float32)
    wav = pcm16_to_wav((np.sin(2 * math.pi * 240.0 * t) * 0.35 * 32767.0).astype("<i2").tobytes(), 16000)

    v_rose = OwnerVoiceVerifier(
        centroid_path=c_path,
        data_dir=tmp_path,
        household_gallery_dir=g_root,
        embedder=lambda _x, _sr: vecs["rose"],
        family_embedder=lambda _x, _sr: vecs["rose"],
    )
    r_rose = v_rose.verify_sync(wav)
    assert r_rose.tier == "family" and r_rose.speaker_id == "rose" and r_rose.speaker_name == "Rose"


@pytest.mark.asyncio
async def test_round2_council_regressions_hybrid_fallback_wake_trackpad_and_cloud_guard(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from beni_droid.actions import DroidExecutor
    from beni_droid.speaker_locator import SpeakerLocator
    from beni_droid.trackpad import TrackpadDriveHub
    from beni_droid.utterance_monitor import UtteranceHealthMonitor
    from beni_droid.world_model import RoomWorldModel

    # 1. Default engine="hybrid" with no cloud keys falls back cleanly (no AttributeError on edge_router_url!)
    cfg = DroidConfig(data_dir=tmp_path, engine="hybrid", wake_word_enabled=True, skip_startup_warmup=True)
    brain = DroidBrain(cfg)
    try:
        fb = await brain.plan("Hey Beni, tell me a bedtime story", enforce_wake_word=True)
        assert fb.ignored is False and fb.route == "fallback"

        # 2. Punctuated strict "Droid" & phonetic wake ("Hey Troy. Jump.") hit <1ms reflex!
        p_droid = await brain.plan("Hey Droid. Jump.", enforce_wake_word=True, voice_identity={"tier": "other"})
        assert p_droid.ignored is False and [a.cmd for a in p_droid.actions] == ["jump"]

        p_phon = await brain.plan("Hey Troy. Jump.", enforce_wake_word=True, voice_identity={"tier": "owner_high", "speaker_id": "sam"})
        assert p_phon.ignored is False and [a.cmd for a in p_phon.actions] == ["jump"]
    finally:
        await brain.close()

    # 3. SpeakerLocator never calls cloud OpenAI/Gemini when allow_cloud_vlm_fallback=False!
    cfg_cloud = DroidConfig(
        data_dir=tmp_path,
        openai_api_key="sk-fake",
        gemini_api_key="gm-fake",
        allow_cloud_vlm_fallback=False,
        skip_startup_warmup=True,
    )
    wm = RoomWorldModel(cfg_cloud, scans_root=tmp_path / "no_scans")
    loc = SpeakerLocator(cfg_cloud, wm)
    loc._ask_openai = AsyncMock(side_effect=AssertionError("OpenAI must not be called!"))  # type: ignore[method-assign]
    loc._ask_gemini = AsyncMock(side_effect=AssertionError("Gemini must not be called!"))  # type: ignore[method-assign]
    await loc.identify_in_view(during_jpeg=None, current_jpeg=b"\xff\xd8\xff\xd9", transcript="hi", onboard_targets=[])
    loc._ask_openai.assert_not_awaited()
    loc._ask_gemini.assert_not_awaited()
    await loc.close()

    # 4. Physical Trackpad jump never crashes with TypeError AND drive respects tilt interlock!
    fake_motion = SimpleNamespace(
        neutral=lambda: None,
        set_axes=lambda **kw: None,
        jump=AsyncMock(),
        joystick=SimpleNamespace(jump=False),
    )
    fake_tel = SimpleNamespace(robot_state=3, pitch_deg=32.0, roll_deg=0.0, battery_soc=90, obstacle_cm=0, hms_alerts=[], charging=False, is_locked=False, targets=[])
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(motion=fake_motion, telemetry=fake_tel),
        get_latest_jpeg=lambda: None,
        telemetry_summary=lambda: {"connected": True, "posture": "BALANCING", "battery_soc": 90},
    )
    ex = DroidExecutor(fake_link, cfg)
    rt = SimpleNamespace(
        link=fake_link,
        executor=ex,
        config=cfg,
        _last_clearance=SimpleNamespace(blocked_front=False, to_dict=dict),
        _manual_drive_active=False,
        _manual_drive_ts=0.0,
        _manual_drive_cmd=(0.0, 0.0, 0.5),
    )
    hub = TrackpadDriveHub(rt)
    try:
        # While tilted (32 deg), handle_drive & quick jump MUST be blocked by tilt_interlock!
        blocked_drv = await hub.handle_drive(object(), {"x": 0.0, "y": 0.8, "mode": "tether"})  # type: ignore[arg-type]
        assert blocked_drv["t"] == "blocked" and blocked_drv["reason"] == "tilt_interlock"
        blocked_jmp = await hub.handle_quick_action("jump")
        assert blocked_jmp["ok"] is False and blocked_jmp["reason"] == "tilt_interlock"

        # UtteranceHealthMonitor is passive-only (must NOT bypass SafetyInterlock!), while SafetyInterlock
        # itself releases cleanly after sustained calm grounded level telemetry!
        mon = UtteranceHealthMonitor(tmp_path)
        assert ex.is_picked_up_or_tilted is True
        heals = await mon.tick_self_heal(executor=ex, link=fake_link, telemetry={"connected": True, "pitch_deg": 1.0, "roll_deg": 0.5, "velocity_mps": 0.0}, auto_enable_mic=False, now=100.0)
        assert heals == []
        assert ex.is_picked_up_or_tilted is True
        # SafetyInterlock clears via its own calm-grounded hysteresis (settle from 32° -> 1°, then hold calm >=2.5s)
        ex.safety.update(1.0, 0.5, velocity_mps=0.0, commanding_motion=False, now=200.0)
        ex.safety.update(1.0, 0.5, velocity_mps=0.0, commanding_motion=False, now=200.5)
        assert ex.is_picked_up_or_tilted is True
        ex.safety.update(1.0, 0.5, velocity_mps=0.0, commanding_motion=False, now=203.2)
        assert ex.is_picked_up_or_tilted is False
    finally:
        await hub.shutdown()

