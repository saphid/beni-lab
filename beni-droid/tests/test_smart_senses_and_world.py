"""Comprehensive tests for eye lighting, audio DSP cleanup, upgraded STT/wake-word,
visual cupboard avoidance, carpet-lip reverse climb, visual yaw calibration,
room world model, and active speaker identification."""

from __future__ import annotations

import io
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from nebi.types import RobotPostureState
from PIL import Image

from beni_droid.actions import DroidExecutor
from beni_droid.app import create_app
from beni_droid.brain import DroidBrain, _match_reflex, _strip_wake_prefix
from beni_droid.config import DroidConfig
from beni_droid.eye_lighting import EyeLightingController, luma_to_eye_brightness, measure_room_luma
from beni_droid.speaker_locator import SpeakerLocator
from beni_droid.vad import StreamingVad, clean_speech_wav, pcm16_to_wav, wav_to_pcm16
from beni_droid.visual_reflex import analyze_clearance, decode_gray, estimate_motion
from beni_droid.world_model import RoomWorldModel


def _make_jpeg(arr_u8: np.ndarray) -> bytes:
    img = Image.fromarray(arr_u8.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _make_solid_jpeg(val: int, w: int = 160, h: int = 120) -> bytes:
    return _make_jpeg(np.full((h, w, 3), val, dtype=np.uint8))


def _make_textured_scene(shift_x: int = 0, w: int = 160, h: int = 120) -> bytes:
    """Rich synthetic living-room scene with vertical columns/edges for optical flow tests."""
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    base = 110.0 + 45.0 * np.sin((xx - shift_x) * 0.19) + 30.0 * np.cos((xx - shift_x) * 0.07 + yy * 0.11)
    # Add distinct vertical stripes (doorframe / shelf edges)
    for col in (25, 60, 95, 130):
        c = (col + shift_x) % w
        base[:, max(0, c - 2) : min(w, c + 3)] = 235.0
    rgb = np.stack([np.clip(base, 0, 255)] * 3, axis=-1)
    return _make_jpeg(rgb)


def _tone_pcm16(freq_hz: float, duration_s: float, amp: float = 0.25, rate: int = 16_000) -> bytes:
    t = np.arange(int(rate * duration_s), dtype=np.float32) / rate
    x = amp * np.sin(2.0 * math.pi * freq_hz * t)
    return np.clip(x * 32767.0, -32768, 32767).astype("<i2").tobytes()


# ------------------------------------------------------------------ 1. Eye Lighting


def test_eye_luma_and_auto_brightness_curve() -> None:
    dark_luma = measure_room_luma(_make_solid_jpeg(15))
    bright_luma = measure_room_luma(_make_solid_jpeg(215))
    assert dark_luma is not None and dark_luma < 25.0
    assert bright_luma is not None and bright_luma > 200.0
    assert luma_to_eye_brightness(dark_luma) <= 0.12
    assert luma_to_eye_brightness(bright_luma) >= 0.90
    assert luma_to_eye_brightness(120.0) > luma_to_eye_brightness(50.0)


@pytest.mark.asyncio
async def test_eye_lighting_controller_passes_brightness_and_holds_dim(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeEyes:
        async def play_expression(self, name: str, loops: int = 1, brightness: float = 1.0) -> dict[str, Any]:
            calls.append(("expr", {"name": name, "loops": loops, "brightness": brightness}))
            return {"ok": True}

        async def set_color(
            self, r: int, g: int, b: int, w: int = 0, *, hold_sec: float | None = 30.0, brightness: float = 1.0
        ) -> dict[str, Any]:
            calls.append(("color", {"r": r, "g": g, "b": b, "w": w, "hold_sec": hold_sec, "brightness": brightness}))
            return {"ok": True}

    link = SimpleNamespace(
        connected=True,
        direct_ucp_plaintext=False,
        client=SimpleNamespace(eyes=FakeEyes()),
        get_latest_jpeg=lambda: _make_solid_jpeg(22),
    )
    cfg = DroidConfig(data_dir=tmp_path, auto_eye_brightness=True, eye_brightness=0.5)
    ctrl = EyeLightingController(link, cfg)

    await ctrl.tick()
    assert ctrl.status()["room_light"] == "dark"
    assert ctrl.effective_brightness <= 0.15
    assert any(kind == "color" and c["hold_sec"] is None and c["brightness"] <= 0.15 for kind, c in calls)

    await ctrl.play_expression("happy", loops=1)
    assert any(kind == "expr" and c["name"] == "happy" and c["brightness"] <= 0.15 for kind, c in calls)

    st = await ctrl.set_manual_brightness(0.0)
    assert st["auto_enabled"] is False
    assert st["effective_brightness"] == 0.0
    assert calls[-1][0] == "color" and calls[-1][1]["r"] == 0
    ctrl.close()


# ------------------------------------------------------------------ 2. Audio Cleanup DSP & Speech-Band VAD


def test_clean_speech_wav_removes_fan_hiss_and_boosts_quiet_voice() -> None:
    rate = 16_000
    t = np.arange(int(rate * 1.2), dtype=np.float32) / rate
    # Quiet speech-band signal (650 Hz + 1100 Hz) buried in loud 5800 Hz fan hiss + 45 Hz motor rumble
    voice = 0.020 * np.sin(2 * math.pi * 650 * t) + 0.015 * np.sin(2 * math.pi * 1100 * t)
    hiss = 0.045 * np.sin(2 * math.pi * 5800 * t)
    rumble = 0.040 * np.sin(2 * math.pi * 45 * t)
    mixed = np.clip((voice + hiss + rumble) * 32767.0, -32768, 32767).astype("<i2").tobytes()
    raw_wav = pcm16_to_wav(mixed, rate)

    cleaned_wav, stats = clean_speech_wav(raw_wav)
    clean_pcm, _ = wav_to_pcm16(cleaned_wav)
    y = np.frombuffer(clean_pcm, dtype="<i2").astype(np.float32) / 32768.0
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / rate)

    voice_e = float(np.sum(spec[(freqs >= 500) & (freqs <= 1300)] ** 2))
    hiss_e = float(np.sum(spec[freqs >= 4800] ** 2))
    rumble_e = float(np.sum(spec[freqs <= 70] ** 2))

    # Speech band dominates overwhelmingly after cleanup (>20x over hiss & rumble)
    assert voice_e > hiss_e * 20.0
    assert voice_e > rumble_e * 20.0
    assert stats["clean_rms"] >= 0.07


def test_streaming_vad_rejects_high_freq_fan_hiss_but_triggers_speech() -> None:
    vad = StreamingVad(threshold_rms=0.02, min_speech_ms=120, end_silence_ms=160)
    # 6000 Hz fan hiss should NOT trigger speech onset
    hiss_chunk = _tone_pcm16(6000.0, 0.02, amp=0.12)
    for _ in range(15):
        evt = vad.feed(hiss_chunk)
        assert not evt.is_speech

    # 750 Hz voice-band energy SHOULD trigger speech onset and emit WAV after silence
    voice_chunk = _tone_pcm16(750.0, 0.02, amp=0.12)
    silence_chunk = bytes(len(voice_chunk))
    got_wav = None
    for _ in range(12):
        vad.feed(voice_chunk)
    for _ in range(15):
        evt = vad.feed(silence_chunk)
        if evt.utterance_wav:
            got_wav = evt.utterance_wav
            break
    assert got_wav is not None


# ------------------------------------------------------------------ 3. Brain Wake-Word, Reflexes & STT


def test_wake_word_matches_anywhere_and_phonetic_aliases() -> None:
    ww = DroidConfig().wake_words
    cmd1, hit1 = _strip_wake_prefix("Come over here, Beni!", ww)
    assert hit1 and cmd1 == "come over here"

    cmd2, hit2 = _strip_wake_prefix("Benji, follow me please", ww)
    assert hit2 and "follow me" in cmd2

    cmd3, hit3 = _strip_wake_prefix("Turn down the volume, Benny", ww)
    assert hit3 and "turn down the volume" in cmd3

    # Mid-sentence mention of Benny must NOT trigger wake!
    cmd4, hit4 = _strip_wake_prefix("No, I don't think Benny can go on", ww)
    assert not hit4


def test_new_reflex_commands() -> None:
    assert _match_reflex("dim your eyes").actions[0].cmd == "eyes"  # type: ignore[union-attr]
    p_pct = _match_reflex("set eyes to 25 percent")
    assert p_pct is not None and p_pct.actions[0].args["brightness"] == 0.25
    assert _match_reflex("auto eye brightness").actions[0].args["auto"] is True  # type: ignore[union-attr]
    assert _match_reflex("mute").actions[0].args["level"] == 0.0  # type: ignore[union-attr]
    assert _match_reflex("reverse up the carpet").actions[0].cmd == "climb_reverse"  # type: ignore[union-attr]
    assert _match_reflex("get unstuck").actions[0].cmd == "escape_stuck"  # type: ignore[union-attr]
    assert _match_reflex("scan the room").actions[0].cmd == "scan_room"  # type: ignore[union-attr]
    assert _match_reflex("survey the room").actions[0].cmd == "survey_room"  # type: ignore[union-attr]
    assert _match_reflex("who is talking").actions[0].cmd == "identify_speaker"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_brain_active_conversation_window(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, active_conversation_window_s=10.0)
    brain = DroidBrain(cfg)
    # Without wake word -> ignored
    p0 = await brain.plan("jump", enforce_wake_word=True)
    assert p0.ignored and p0.ignore_reason == "wake_word_not_heard"

    # With wake word -> succeeds & opens conversation window
    p1 = await brain.plan("Hey Beni, jump", enforce_wake_word=True)
    assert not p1.ignored and p1.actions[0].cmd == "jump"

    # Immediate follow-up without repeating "Beni" -> works cleanly inside window!
    p2 = await brain.plan("dim your eyes", enforce_wake_word=True)
    assert not p2.ignored and p2.actions[0].cmd == "eyes"


# ------------------------------------------------------------------ 4. Visual Reflex, Cupboard Escape & Carpet Climb


def test_visual_reflex_detects_cupboard_barrier_and_open_side() -> None:
    # Flat wooden cupboard filling center + left, open textured room on the RIGHT
    img = np.full((120, 160, 3), 135, dtype=np.uint8)
    rng = np.random.default_rng(7)
    # Rich textured open floor/furniture on right third
    right_tex = rng.integers(30, 235, size=(120, 52, 3), dtype=np.uint8)
    img[:, 108:, :] = right_tex
    cl = analyze_clearance(_make_jpeg(img))
    assert cl.blocked_front is True
    assert cl.front_risk >= 0.68
    assert cl.recommended_escape_dir == "right"


def test_visual_reflex_optical_flow_yaw_and_stall() -> None:
    f0 = decode_gray(_make_textured_scene(shift_x=0))
    f_right_shift = decode_gray(_make_textured_scene(shift_x=10))
    assert f0 is not None and f_right_shift is not None

    mot_turn = estimate_motion(f0, f_right_shift)
    assert mot_turn.confidence > 0.7
    assert mot_turn.yaw_delta_deg > 3.5  # Scene shifted right -> robot turned left (+CCW)
    assert mot_turn.stalled_frame is False

    mot_stall = estimate_motion(f0, f0.copy())
    assert mot_stall.stalled_frame is True

    # Bobbing-immune stall check: vertical camera bobbing while trotting in place STILL stalls!
    from beni_droid.visual_reflex import VisualReflexTracker

    tracker = VisualReflexTracker()
    base_img = np.zeros((120, 160, 3), dtype=np.uint8)
    xs = np.arange(160, dtype=np.float32)
    ys = np.arange(120, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    pat = np.clip(110 + 50 * np.sin(xx * 0.17) + 35 * np.sin(yy * 0.25), 0, 255).astype(np.uint8)
    base_img[:, :, :] = pat[:, :, None]
    bob_img = np.roll(base_img, shift=5, axis=0)  # Vertical trot bob, ZERO horizontal/forward progress!
    tracker.reset(_make_jpeg(base_img))
    tracker._anchor_ts -= 0.5  # simulate 0.5s elapsed while bobbing in place
    tracker._prev_ts -= 0.2
    tracker.update(_make_jpeg(bob_img), commanding_motion=True)
    assert tracker.stalled_s >= 0.15


@pytest.mark.asyncio
async def test_executor_escapes_cupboard_and_climbs_carpet_lip(tmp_path: Path) -> None:
    axes_log: list[dict[str, Any]] = []
    gear_log: list[Any] = []

    class FakeMotion:
        def __init__(self) -> None:
            self.joystick = SimpleNamespace(posture=1, nav_flag=1)

        def neutral(self) -> None:
            axes_log.append({"neutral": True})

        def set_axes(self, **kw: Any) -> None:
            axes_log.append(kw)

        async def set_speed_gear(self, g: Any) -> None:
            gear_log.append(g)

        async def stand(self, force: bool = False) -> None:
            pass

    motion_obj = FakeMotion()
    class FakeEyes:
        async def play_expression(self, name: str, loops: int = 1, brightness: float = 1.0) -> dict[str, Any]:
            return {"ok": True}

    tel = SimpleNamespace(
        robot_state=int(RobotPostureState.BALANCING),
        charging=False,
        is_locked=False,
        obstacle_cm=0,
        pos_x_m=0.0,
        pos_y_m=0.0,
        yaw_deg=0.0,
        targets=[],
        tracking_active=False,
    )
    frame_holder = {"jpg": _make_solid_jpeg(130)}  # Flat close cupboard wall!
    link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        client=SimpleNamespace(motion=motion_obj, eyes=FakeEyes(), telemetry=tel),
        get_latest_jpeg=lambda: frame_holder["jpg"],
    )
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", beep_volume=0.0)
    world = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    ex = DroidExecutor(link, cfg, world_model=world)

    # 1. Forward drive facing a flat cupboard with stale/frozen rear camera fails CLOSED (pivots away, never reverses blind!)
    await ex._drive_move({"direction": "forward", "duration_s": 1.2})
    assert not any(a.get("ly", 0) < -0.5 for a in axes_log)  # Refused blind reverse on stale rear peek!
    assert any(abs(a.get("lx", 0)) >= 0.45 or abs(a.get("rx", 0)) >= 0.45 for a in axes_log)  # Pivoted away!
    assert any(h["kind"] == "cupboard" for h in world.hazards)

    # 1b. When rear peek returns a fresh clear textured frame, Beni safely reverses AND pivots away!
    axes_log.clear()
    peek_calls = {"n": 0}
    orig_get_jpg = link.get_latest_jpeg

    def _dynamic_rear_jpg() -> bytes:
        peek_calls["n"] += 1
        # After initial front cupboard detection, head-peek sees fresh clear room behind Beni
        if peek_calls["n"] >= 3:
            return _make_textured_scene(shift_x=peek_calls["n"] % 7)
        return frame_holder["jpg"]

    link.get_latest_jpeg = _dynamic_rear_jpg
    await ex._drive_move({"direction": "forward", "duration_s": 1.2})
    assert any(a.get("ly", 0) < -0.5 for a in axes_log)  # Backed up with verified clear rear view!
    assert any(abs(a.get("lx", 0)) >= 0.45 or abs(a.get("rx", 0)) >= 0.45 for a in axes_log)  # Turned away!
    link.get_latest_jpeg = orig_get_jpg

    # 2. Reverse drive with stalled identical frames triggers Carpet Climb Assist (apply_speed_gear + height=0.86 + wiggle)!
    axes_log.clear()
    gear_log.clear()
    frame_holder["jpg"] = _make_textured_scene(shift_x=0)  # Never shifts -> stalled on carpet lip!
    # A rug lip: MotionCore picks the rug plant, whose forward model keeps the strong reverse stick under the
    # 0.40 m/s speed cap (on hard floor the same raw stick would be capped to ~0.69).
    world.floor_surface = "thick cream rug"
    await ex._drive_move({"direction": "backward", "duration_s": 1.4})
    assert ex.motion_core.flush()
    assert motion_obj.joystick.nav_flag == 1  # Official nav_flag untouched!
    # Height is persistent posture state in MotionCore (written when it changes), so track the held height.
    held, climbed = None, False
    for a in axes_log:
        held = a.get("height", held)
        climbed = climbed or (held is not None and held >= 0.85 and a.get("ly", 0) <= -0.80)
    assert climbed
    assert any(h["kind"] == "carpet_lip" for h in world.hazards)


@pytest.mark.asyncio
async def test_calibrate_yaw_works_via_visual_odometry_when_zenoh_yaw_zero(tmp_path: Path) -> None:
    shift_state = {"px": 0}

    class FakeMotion:
        def neutral(self) -> None:
            pass

        def set_axes(self, **kw: Any) -> None:
            if kw.get("lx", 0) > 0 or kw.get("rx", 0) > 0:
                shift_state["px"] -= 2  # Turning right (pure lx > 0 on physical LZ110) shifts scene LEFT -> negative visual yaw!

    class FakeEyes:
        async def play_expression(self, name: str, loops: int = 1, brightness: float = 1.0) -> dict[str, Any]:
            return {"ok": True}

    tel = SimpleNamespace(
        robot_state=int(RobotPostureState.BALANCING),
        charging=False,
        is_locked=False,
        posture_name="BALANCING",
        yaw_deg=0.0,
        obstacle_cm=0,
    )
    link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        client=SimpleNamespace(motion=FakeMotion(), eyes=FakeEyes(), telemetry=tel),
        get_latest_jpeg=lambda: _make_textured_scene(shift_x=shift_state["px"]),
    )
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", beep_volume=0.0)
    ex = DroidExecutor(link, cfg)
    res = await ex.calibrate_yaw()
    assert res["ok"] is True
    assert res["source"] == "visual_odometry"
    assert res["measured_delta_deg"] < -2.0
    assert res["yaw_sign"] == 1.0


# ------------------------------------------------------------------ 5. World Model & Active Speaker ID


@pytest.mark.asyncio
async def test_world_model_ingests_scene_and_speaker_locator_locks_speaker(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", beep_volume=0.0)

    def fake_scene_analyzer(_jpg: bytes, _reason: str) -> dict[str, Any]:
        return {
            "room_type": "living room",
            "floor_surface": "thick cream rug",
            "scene_summary": "Wooden cupboards on the left, two people near the sofa ahead.",
            "front_hazard": {"blocked": False, "what": "", "escape_side": "right"},
            "objects": [
                {"name": "wooden cupboards", "category": "cupboard", "bearing_x": -0.6, "approx_dist_m": 1.4, "hazard": True},
                {"name": "grey sofa", "category": "furniture", "bearing_x": 0.2, "approx_dist_m": 2.4, "hazard": False},
            ],
            "people": [
                {"label": "person_1", "appearance": "man in blue hoodie", "posture": "standing", "bearing_x": -0.35, "approx_dist_m": 2.1, "bbox": [0.32, 0.45, 0.2, 0.5], "facing_beni": False, "looking_at_beni": False},
                {"label": "person_2", "appearance": "person waving in dark shirt", "posture": "sitting", "bearing_x": 0.45, "approx_dist_m": 1.8, "bbox": [0.72, 0.48, 0.22, 0.5], "facing_beni": True, "looking_at_beni": True, "gesture": "beckoning"},
            ],
        }

    world = RoomWorldModel(cfg, analyzer=fake_scene_analyzer)
    res = await world.analyze_scene(_make_textured_scene(), reason="test")
    assert res["ok"] is True
    assert "wooden cupboards" in world.objects
    assert world.find_object("the sofa") is not None
    assert world.find_object("cupboards") is not None
    assert len(world.people) == 2
    assert "living room" in world.summary_for_llm()["room"]

    # Active speaker locator should pick person_2 (target_id=42) over bystander person_1 (target_id=7)
    def fake_speaker_analyzer(_f1: bytes | None, _f2: bytes, _tr: str) -> dict[str, Any]:
        return {
            "people": [
                {"person_id": "person_1", "appearance": "bystander looking away", "bbox": [0.25, 0.48, 0.2, 0.5], "bearing_x": -0.5, "approx_dist_m": 2.3, "facing_beni": False, "looking_at_beni": False, "speaker_likelihood": 0.15, "reason": "looking away"},
                {"person_id": "person_2", "appearance": "person beckoning", "bbox": [0.74, 0.48, 0.22, 0.52], "bearing_x": 0.48, "approx_dist_m": 1.7, "facing_beni": True, "looking_at_beni": True, "mouth_speaking": True, "gesture": "beckoning", "speaker_likelihood": 0.92, "reason": "looking directly and beckoning"},
            ],
            "likely_speaker_id": "person_2",
            "ambiguous": False,
        }

    locator = SpeakerLocator(cfg, world, analyzer=fake_speaker_analyzer)
    onboard_targets = [
        SimpleNamespace(target_id=7, label="person", cx=0.26, cy=0.5, width=0.2, height=0.5, distance_m=2.3),
        SimpleNamespace(target_id=42, label="person", cx=0.73, cy=0.5, width=0.22, height=0.5, distance_m=1.7),
    ]
    match = await locator.identify_in_view(
        during_jpeg=_make_textured_scene(0),
        current_jpeg=_make_textured_scene(0),
        onboard_targets=onboard_targets,
        transcript="Beni follow me",
    )
    assert match.found is True
    assert match.person_id == "person_2"
    assert match.target_id == 42
    assert match.confidence > 0.7
    assert world.active_speaker is not None and world.active_speaker["target_id"] == 42


# ------------------------------------------------------------------ 6. API Smoke Check


def test_new_api_endpoints(tmp_path: Path) -> None:
    cfg = DroidConfig(
        data_dir=tmp_path,
        start_simulator=False,
        auto_hunt=False,
        engine="reflex",
        speaker_output="browser",
        skip_startup_warmup=True,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        r_eye = client.post("/api/eyes", json={"brightness": 0.25})
        assert r_eye.status_code == 200
        assert r_eye.json()["eye_lighting"]["effective_brightness"] == 0.25
        assert r_eye.json()["eye_lighting"]["auto_enabled"] is False

        r_auto = client.post("/api/eyes", json={"auto": True})
        assert r_auto.status_code == 200
        assert r_auto.json()["eye_lighting"]["auto_enabled"] is True

        r_world = client.get("/api/world")
        assert r_world.status_code == 200
        assert "world" in r_world.json()

        r_live = client.get("/live")
        assert r_live.status_code == 200
        assert "Eye Brightness" in r_live.text
        assert "Room World Model" in r_live.text
