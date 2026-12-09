"""Unit tests for Phase 2: Wake-Word-Free Multimodal Addressee Detection (DDSD for Milo & Family)."""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from beni_droid.addressee_detector import (
    AddresseeDetector,
    HeadGazeEstimator,
    extract_speech_prosody,
)
from beni_droid.brain import DroidBrain
from beni_droid.config import DroidConfig


def _synth_wav_bytes(*, freq_hz: float = 290.0, duration_s: float = 0.9, speech_amp: float = 0.35, noise_amp: float = 0.006) -> bytes:
    """Create a 16 kHz mono PCM WAV with a leading/trailing quiet room floor and crisp speech burst."""
    sr = 16000
    n = int(sr * duration_s)
    rng = np.random.default_rng(42)
    sig = rng.normal(0.0, noise_amp, size=n).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Speech occupies middle 60% so 15th-percentile noise floor vs 90th-percentile speech gives clean SNR
    a, b = int(n * 0.22), int(n * 0.78)
    sig[a:b] += speech_amp * np.sin(2.0 * math.pi * freq_hz * t[a:b])
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_extract_speech_prosody_detects_close_mic_and_child_pitch() -> None:
    wav = _synth_wav_bytes(freq_hz=300.0, duration_s=1.0, speech_amp=0.35, noise_amp=0.005)
    pros = extract_speech_prosody(wav)
    assert pros["available"] is True
    assert pros["snr_db"] >= 15.0
    assert pros["close_mic"] is True
    assert pros["speech_burst"] is True
    assert 250.0 <= pros["pitch_hz"] <= 350.0


def test_head_gaze_estimator_handles_blank_frame_safely() -> None:
    est = HeadGazeEstimator()
    import cv2

    ok, enc = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    assert ok
    gaze = est.summarize_frame_gaze(enc.tobytes())
    assert gaze["face_detected"] is False
    assert gaze["looking_at_beni"] is False


def test_ddsd_allows_milo_pet_commands_without_wake_word() -> None:
    det = AddresseeDetector()
    milo_vid = {"tier": "family", "speaker_id": "milo", "speaker_name": "Milo", "speaker_role": "family_child"}
    gaze_looking = {"face_detected": True, "facing_beni": True, "looking_at_beni": True, "head_yaw_deg": 6.0}
    close_pros = {"available": True, "snr_db": 16.5, "peak_rms": 0.22, "duration_s": 0.9, "pitch_hz": 295.0, "speech_burst": True, "close_mic": True}

    # 1. Milo looking at Beni saying "Come here!" (NO wake word!) -> ACT
    s1 = det.evaluate("Come here!", voice_identity=milo_vid, gaze=gaze_looking, prosody=close_pros, person_dist_m=1.4)
    assert s1.decision == "act"
    assert s1.probability >= 0.85

    # 2. Milo right behind Beni (off-camera) with close mic saying "Sit down" -> ACT
    gaze_none = {"face_detected": False, "facing_beni": False, "looking_at_beni": False, "head_yaw_deg": 0.0}
    s2 = det.evaluate("Sit down", voice_identity=milo_vid, gaze=gaze_none, prosody=close_pros)
    assert s2.decision == "act"
    assert s2.probability >= 0.72

    # 3. Milo looking at Beni saying "Do a backflip" -> high-confidence ACT (>= 0.78)
    s3 = det.evaluate("Do a backflip", voice_identity=milo_vid, gaze=gaze_looking, prosody=close_pros, person_dist_m=1.5)
    assert s3.decision == "act"
    assert s3.probability >= 0.78


def test_ddsd_blocks_background_chatter_human_vocatives_and_tv() -> None:
    det = AddresseeDetector()
    sam_vid = {"tier": "owner_high", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner"}
    milo_vid = {"tier": "family", "speaker_id": "milo", "speaker_name": "Milo", "speaker_role": "family_child"}
    tv_vid = {"tier": "other", "speaker_id": "other", "speaker_name": "Stranger", "speaker_role": "stranger"}
    gaze_looking = {"face_detected": True, "facing_beni": True, "looking_at_beni": True, "head_yaw_deg": 5.0}
    gaze_away = {"face_detected": True, "facing_beni": False, "looking_at_beni": False, "head_yaw_deg": 58.0}
    gaze_none = {"face_detected": False, "facing_beni": False, "looking_at_beni": False}
    close_pros = {"available": True, "snr_db": 15.0, "peak_rms": 0.20, "duration_s": 1.1, "pitch_hz": 140.0, "speech_burst": True, "close_mic": True}
    distant_pros = {"available": True, "snr_db": 4.2, "peak_rms": 0.03, "duration_s": 1.2, "pitch_hz": 150.0, "speech_burst": True, "close_mic": False}

    # 1. Parent addressing Milo ("Hey Milo, stop!") -> IGNORE even if looking in Beni's direction!
    s_voc = det.evaluate("Hey Milo, stop!", voice_identity=sam_vid, gaze=gaze_looking, prosody=close_pros)
    assert s_voc.decision == "ignore"
    assert s_voc.human_vocative_blocked is True

    # 2. Talking ABOUT Beni in third person ("I think Benny is stuck on the rug") -> IGNORE!
    s_3p = det.evaluate("I think Benny is stuck on the rug", voice_identity=sam_vid, gaze=gaze_looking, prosody=close_pros)
    assert s_3p.decision == "ignore"

    # 3. Adult peer chatter ("Put it on his head") -> IGNORE!
    s_peer = det.evaluate("Put it on his head", voice_identity=sam_vid, gaze=gaze_away, prosody=close_pros)
    assert s_peer.decision == "ignore"

    # 4. TV / Stranger saying "Come here" OR EVEN "Beni, come here" from across room off-camera -> IGNORE!
    s_tv = det.evaluate("Come here", voice_identity=tv_vid, gaze=gaze_none, prosody=distant_pros)
    assert s_tv.decision == "ignore"
    s_tv_wake = det.evaluate("Beni, come here", voice_identity=tv_vid, gaze=gaze_none, prosody=distant_pros)
    assert s_tv_wake.decision == "ignore"

    # 5. Milo looking AWAY and speaking softly from across the room -> IGNORE!
    s_away = det.evaluate("wait", voice_identity=milo_vid, gaze=gaze_away, prosody=distant_pros)
    assert s_away.decision == "ignore"


@pytest.mark.asyncio
async def test_brain_executes_milo_wake_free_command_and_perks_on_borderline(tmp_path: Path) -> None:
    cfg = DroidConfig(
        data_dir=tmp_path,
        engine="reflex",
        wake_word_enabled=True,
        wake_word_free_ddsd=True,
        skip_startup_warmup=True,
    )
    brain = DroidBrain(cfg)
    det = AddresseeDetector()
    milo_vid = {"tier": "family", "speaker_id": "milo", "speaker_name": "Milo", "speaker_role": "family_child"}
    gaze_looking = {"face_detected": True, "facing_beni": True, "looking_at_beni": True, "head_yaw_deg": 4.0}
    close_pros = {"available": True, "snr_db": 16.0, "peak_rms": 0.25, "duration_s": 0.85, "pitch_hz": 290.0, "speech_burst": True, "close_mic": True}

    # 1. Milo says "Hey buddy, come here!" with NO "Beni" wake word -> executes `come_here`!
    sc1 = det.evaluate("Hey buddy, come here!", voice_identity=milo_vid, gaze=gaze_looking, prosody=close_pros, person_dist_m=1.4)
    p1 = await brain.plan(
        "Hey buddy, come here!",
        enforce_wake_word=True,
        voice_identity=milo_vid,
        ddsd_score=sc1.to_dict(),
    )
    assert not p1.ignored
    assert any(a.cmd == "come_here" for a in p1.actions)

    # 2. Fresh brain: Milo says "Do a backflip" while looking at Beni -> executes `flip` (without force)!
    brain2 = DroidBrain(cfg)
    sc2 = det.evaluate("Do a backflip", voice_identity=milo_vid, gaze=gaze_looking, prosody=close_pros, person_dist_m=1.4)
    p2 = await brain2.plan(
        "Do a backflip",
        enforce_wake_word=True,
        voice_identity=milo_vid,
        ddsd_score=sc2.to_dict(),
    )
    assert not p2.ignored
    assert any(a.cmd == "flip" and not a.args.get("force") for a in p2.actions)

    # 3. Borderline ear-perk: family member says short "Wait" while facing Beni -> arms listening WITHOUT acting!
    brain3 = DroidBrain(cfg)
    sam_vid = {"tier": "owner_high", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner"}
    gaze_face = {"face_detected": True, "facing_beni": True, "looking_at_beni": False, "head_yaw_deg": 26.0}
    sc3 = det.evaluate("Wait", voice_identity=sam_vid, gaze=gaze_face, prosody=None)
    assert sc3.decision == "perk"
    p3 = await brain3.plan(
        "Wait",
        enforce_wake_word=True,
        voice_identity=sam_vid,
        ddsd_score=sc3.to_dict(),
    )
    assert p3.ignored is True
    assert p3.ignore_reason == "ddsd_ear_perk"
    # Armed listening window is now open for the follow-up command!
    p4 = await brain3.plan("sit down", enforce_wake_word=True, voice_identity=sam_vid)
    assert not p4.ignored
    assert any(a.cmd == "sit" for a in p4.actions)

    # 4. Unverified / TV voice saying "Hey Beni, do a backflip" OR repeating a prior flip ("Hey Beni, again")
    # MUST BOTH be blocked from flips!
    brain4 = DroidBrain(cfg)
    other_vid = {"tier": "other", "speaker_id": "other", "speaker_name": "Stranger", "speaker_role": "stranger"}
    p_other_flip = await brain4.plan("Hey Beni, do a backflip", enforce_wake_word=True, voice_identity=other_vid)
    assert p_other_flip.ignored is True
    assert p_other_flip.ignore_reason == "unverified_voice_stunt_blocked"

    p_sam_flip = await brain4.plan("Hey Beni, do a backflip", enforce_wake_word=True, voice_identity=sam_vid)
    assert not p_sam_flip.ignored
    p_other_repeat = await brain4.plan("Hey Beni, again", enforce_wake_word=True, voice_identity=other_vid)
    assert p_other_repeat.ignored is True
    assert p_other_repeat.ignore_reason == "unverified_voice_stunt_blocked"


@pytest.mark.asyncio
async def test_runtime_ddsd_ear_perk_no_crash_and_patrol_endpoint(tmp_path: Path) -> None:
    """Council regression: DDSD ear-perk uses _record_mind_event (no AttributeError) & POST /api/patrol works."""
    from fastapi.testclient import TestClient
    from beni_droid.app import DroidRuntime, create_app

    cfg = DroidConfig(
        data_dir=tmp_path,
        engine="reflex",
        wake_word_enabled=True,
        wake_word_free_ddsd=True,
        start_simulator=False,
        auto_hunt=False,
        skip_startup_warmup=True,
    )
    from types import SimpleNamespace

    rt = DroidRuntime(cfg)
    # Force an ear-perk score directly on process_text_command to confirm _record_mind_event does not crash!
    rt.addressee_detector.gaze_estimator.summarize_frame_gaze = lambda _jpg: {
        "face_detected": True,
        "facing_beni": True,
        "looking_at_beni": False,
        "head_yaw_deg": 24.0,
    }
    rt.link = SimpleNamespace(
        connected=True,
        is_physical=False,
        direct_ucp_plaintext=False,
        client=None,
        get_latest_jpeg=lambda: b"\xff\xd8\xff\xd9",
        telemetry_summary=lambda: {"connected": True, "targets": []},
        status=lambda: {"connected": True, "physical": False},
    )  # type: ignore[assignment]
    sam_vid = {"tier": "owner_high", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner"}
    res_perk = await rt.process_text_command("Wait", source="robot_mic", enforce_wake_word=True, voice_identity=sam_vid)
    assert res_perk["ignored"] is True
    assert res_perk["plan"]["ignore_reason"] == "ddsd_ear_perk"

    # Real-world TV/cartoon anti-false-accept regression:
    # Random dialogue or bare "Hi." with zero lexical robot intent or low voice_sim MUST be ignored even with a face!
    det = AddresseeDetector()
    tv_face = {"face_detected": True, "facing_beni": True, "looking_at_beni": True, "head_yaw_deg": 8.0}
    tv_pros = {"available": True, "snr_db": 26.0, "peak_rms": 0.30, "duration_s": 1.0, "speech_burst": True, "close_mic": True}
    low_child = {"speaker_id": "kit", "speaker_role": "family_child", "tier": "family", "voice_sim": 0.39}
    for tv_line in ("Story.", "Girl, but you can", "Yeah.", "Don't worry.", "Hi."):
        sc_tv = det.evaluate(tv_line, voice_identity=low_child, gaze=tv_face, prosody=tv_pros, recent_engagement_age_s=10.0)
        assert sc_tv.decision == "ignore", f"TV line {tv_line!r} should be ignored, got {sc_tv.decision} (p={sc_tv.probability})"

    app = create_app(cfg)
    with TestClient(app) as client:
        r_pat = client.post("/api/patrol", json={"enabled": True})
        assert r_pat.status_code == 200
        assert r_pat.json()["auto_patrol_enabled"] is True

        r_ddsd = client.post("/api/ddsd/config", json={"enabled": True})
        assert r_ddsd.status_code == 200
        assert r_ddsd.json()["wake_word_free_ddsd"] is True

        # Council R2 regression: POST /api/eyes applies BOTH auto=False and brightness simultaneously!
        r_eyes = client.post("/api/eyes", json={"brightness": 0.22, "auto": False})
        assert r_eyes.status_code == 200
        eye_st = r_eyes.json()["eye_lighting"]
        assert eye_st["auto_enabled"] is False
        assert abs(float(eye_st["manual_brightness"]) - 0.22) < 0.02
