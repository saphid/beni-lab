"""Comprehensive tests for Beni Droid (synth, VAD, hybrid brain, simulator executor, FastAPI)."""

from __future__ import annotations

import asyncio
import json
import time
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from beni_droid.actions import DroidExecutor
from beni_droid.app import create_app
from beni_droid.brain import DroidAction, DroidBrain, DroidPlan, _match_reflex
from beni_droid.config import DroidConfig
from beni_droid.droid_voice import DROID_STYLES, ROBOT_SAMPLE_RATE, StarWarsDroidSynth
from beni_droid.robot_link import DroidRobotLink
from beni_droid.vad import StreamingVad, resample_pcm16


def _sine_pcm16(freq_hz: float, dur_s: float, rate: int = 16_000, amp: float = 0.25) -> bytes:
    n = int(dur_s * rate)
    t = np.arange(n) / rate
    x = np.sin(2.0 * math.pi * freq_hz * t) * amp
    return (x * 32767.0).astype("<i2").tobytes()


def test_star_wars_droid_synth_all_styles_fast() -> None:
    synth = StarWarsDroidSynth()
    for style in DROID_STYLES:
        utt = synth.synthesize(style, persona="astromech", seed=42)
        assert utt.style == style
        assert len(utt.pcm48) > 1920
        assert utt.wav_bytes[:4] == b"RIFF"
        assert utt.duration_s > 0.04
        assert utt.synth_ms < 50.0  # typically 1-3 ms
        sa = utt.to_speech_audio()
        assert sa.sample_rate == ROBOT_SAMPLE_RATE

    # Distinct personas produce distinct waveforms
    a = synth.synthesize("excited", persona="astromech", seed=7)
    b = synth.synthesize("excited", persona="bd1", seed=7)
    c = synth.synthesize("excited", persona="chopper", seed=7)
    assert a.pcm48 != b.pcm48
    assert b.pcm48 != c.pcm48


def test_vad_resample_endpoint_and_echo_guard() -> None:
    # 48kHz -> 16kHz exact 3x decimation
    pcm48 = _sine_pcm16(440.0, 0.06, rate=48_000, amp=0.3)
    pcm16 = resample_pcm16(pcm48, 48_000, 16_000)
    assert len(pcm16) == len(pcm48) // 3

    vad = StreamingVad(
        sample_rate=16_000,
        threshold_rms=0.02,
        min_speech_ms=160,
        end_silence_ms=200,
        pre_roll_ms=120,
        echo_guard_tail_ms=200,
    )

    silence_20ms = b"\x00\x00" * 320
    speech_20ms = _sine_pcm16(350.0, 0.02, rate=16_000, amp=0.2)

    # Ambient frames first
    for _ in range(5):
        ev = vad.feed(silence_20ms)
        assert not ev.is_speech
        assert ev.utterance_wav is None

    # 300ms speech
    started = False
    for _ in range(15):
        ev = vad.feed(speech_20ms)
        if ev.speech_started:
            started = True
    assert started
    assert vad.active

    # 240ms trailing silence triggers finalized WAV
    wav = None
    for _ in range(14):
        ev = vad.feed(silence_20ms)
        if ev.utterance_wav is not None:
            wav = ev.utterance_wav
            break
    assert wav is not None
    assert wav[:4] == b"RIFF"

    # Echo guard suppresses loud audio while Beni is beeping
    vad.suppress_for(0.5)
    ev = vad.feed(speech_20ms)
    assert ev.muted_by_echo_guard
    assert not ev.is_speech


@pytest.mark.parametrize(
    ("phrase", "expected_cmd", "expected_arg"),
    [
        ("stop", "stop", {}),
        ("emergency stop", "estop", {}),
        ("jump!", "jump", {}),
        ("do a backflip", "flip", {"direction": "back"}),
        ("front flip", "flip", {"direction": "front"}),
        ("left flip", "flip", {"direction": "left"}),
        ("right flip", "flip", {"direction": "right"}),
        ("follow me", "follow_me", {"mode": "trail"}),
        ("come over here", "come_here", {}),
        ("go forwards", "move", {"direction": "forward"}),
        ("go backwards", "move", {"direction": "backward"}),
        ("turn around", "turn_around", {}),
        ("stand up", "stand", {}),
        ("sit down", "sit", {}),
        ("dance", "dance", {}),
    ],
)
def test_reflex_parser_sub_millisecond(phrase: str, expected_cmd: str, expected_arg: dict) -> None:
    plan = _match_reflex(phrase)
    assert plan is not None
    assert plan.route == "reflex"
    assert plan.brain_ms < 5.0
    assert len(plan.actions) == 1
    assert plan.actions[0].cmd == expected_cmd
    for k, v in expected_arg.items():
        assert plan.actions[0].args.get(k) == v


def test_complex_multi_step_routes_past_reflex() -> None:
    # Multi-step commands should NOT be swallowed by simple reflex
    assert _match_reflex("come over here and then do a backflip then follow me") is None
    assert _match_reflex("go forward 2 meters slowly") is None
    assert _match_reflex("remember this spot as kitchen") is None


@pytest.mark.asyncio
async def test_brain_hybrid_and_wake_word(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, wake_word_enabled=True, engine="reflex", skip_startup_warmup=True)
    brain = DroidBrain(cfg)
    try:
        # Without wake word -> ignored
        p_ign = await brain.plan("go forwards", enforce_wake_word=True)
        assert p_ign.ignored

        # Safety stop ALWAYS bypasses wake word!
        p_stop = await brain.plan("stop", enforce_wake_word=True)
        assert not p_stop.ignored
        assert p_stop.actions[0].cmd == "stop"

        # With wake word -> executes reflex
        p_flip = await brain.plan("Hey Beni, do a left flip!", enforce_wake_word=True)
        assert not p_flip.ignored
        assert p_flip.actions[0].cmd == "flip"
        assert p_flip.actions[0].args["direction"] == "left"

        # Repeat memory ("again!")
        p_again = await brain.plan("Beni, do that again", enforce_wake_word=True)
        assert p_again.route == "reflex-memory"
        assert p_again.actions[0].cmd == "flip"
        assert p_again.actions[0].args["direction"] == "left"
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_executor_full_stunts_and_preemption_on_simulator(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="both", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    link = DroidRobotLink()
    beeps: list[str] = []

    async def on_beep(utt, sub):
        beeps.append(utt.style)

    executor = DroidExecutor(link, cfg, on_beep=on_beep)
    try:
        st = await link.connect_simulator()
        assert st["connected"]
        assert link.client is not None

        # Wait briefly for simulator telemetry
        await asyncio.sleep(0.25)

        # 1. Jump
        res = await executor.execute_plan(
            DroidPlan(transcript="jump", beep_style="excited", actions=[DroidAction("jump")])
        )
        assert res["ok"]
        await asyncio.sleep(0.3)
        assert "excited" in beeps

        # 2. All 4 flip directions, each one executed on the simulator (a new plan cancels a running one, so wait for
        # each to finish; the roll flips used to kill nebi's simulator loop via a renderer bug: tests/test_sim_render.py)
        from beni_droid.actions import STUNT_MAP

        async def _idle(timeout: float = 6.0) -> None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and executor.busy:
                await asyncio.sleep(0.05)

        await _idle()
        for direction in ("front", "back", "left", "right"):
            await executor.execute_plan(
                DroidPlan(transcript=f"{direction} flip", beep_style="excited", actions=[DroidAction("flip", {"direction": direction})])
            )
            await _idle()
            assert link.simulator.stunt_dir == int(STUNT_MAP[direction]), f"{direction} flip never reached the simulator"

        # 3. Walk forward -> preempt immediately with STOP!
        # Deterministic start: the flips above leave pitch transients and a flip grace window in the
        # simulator; wait until the robot is settled so the 4 s move can't be cut short by the interlock.
        settle_deadline = time.monotonic() + 5.0
        while time.monotonic() < settle_deadline and (
            executor.busy or executor.in_flip_grace or executor._check_live_tilt(link.client)
        ):
            await asyncio.sleep(0.05)
        await executor.execute_plan(
            DroidPlan(
                transcript="go forward",
                beep_style="affirmative",
                actions=[DroidAction("move", {"direction": "forward", "duration_s": 4.0})],
            )
        )
        busy_deadline = time.monotonic() + 1.0
        while not executor.busy and time.monotonic() < busy_deadline:
            await asyncio.sleep(0.02)
        assert executor.busy, f"move ended early: label={executor.active_label!r} interlock={executor._tilt_interlock_detail!r}"
        stop_res = await executor.preempt_stop(estop=False, beep=True)
        assert stop_res["ok"]
        assert not executor.busy
        assert "alert" in beeps

        # 4. Save named place + Follow Me + Stop Follow + Robot Onboard Mic Intercom
        saved = executor.save_current_place("couch")
        assert saved["ok"]
        assert "couch" in executor.places

        await executor.execute_plan(
            DroidPlan(transcript="follow me", beep_style="happy", actions=[DroidAction("follow_me", {"mode": "trail"})])
        )
        await asyncio.sleep(0.3)

        mic_on = await link.set_robot_mic_listening(True)
        assert mic_on["ok"]
        assert mic_on["listening"]
        mic_off = await link.set_robot_mic_listening(False)
        assert mic_off["ok"]
        assert not mic_off["listening"]
    finally:
        await executor.preempt_stop(estop=False, beep=False)
        await link.shutdown()


def test_fastapi_endpoints_and_websocket(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, start_simulator=False, auto_hunt=False, engine="reflex", skip_startup_warmup=True)
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "BENI DROID" in r.text

        st = client.get("/api/state").json()
        assert st["settings"]["engine"] == "reflex"
        assert st["settings"]["auto_hunt"] is False
        assert "physical" in st["connection"]
        assert "home" in st["places"]

        # Text command through REST
        cmd = client.post("/api/command", json={"text": "do a backflip"}).json()
        assert cmd["ok"]
        assert cmd["turn"]["actions"][0]["cmd"] == "flip"
        assert cmd["turn"]["actions"][0]["args"]["direction"] == "back"

        # Soundboard beep
        bp = client.post("/api/beep", json={"style": "fanfare", "subtitle": "Woohoo!"}).json()
        assert bp["ok"]
        assert bp["synth_ms"] < 50.0

        # Save & delete place
        sp = client.post("/api/places", json={"name": "kitchen"}).json()
        assert sp["ok"]
        dl = client.delete("/api/places/kitchen").json()
        assert dl["ok"]

        # WebSocket hello + instant text command
        with client.websocket_connect("/ws/droid") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            ws.send_json({"type": "text_command", "text": "jump"})
            got_turn = False
            for _ in range(6):
                frame = ws.receive_text()
                msg = json.loads(frame)
                if msg.get("type") == "droid_turn":
                    assert msg["turn"]["actions"][0]["cmd"] == "jump"
                    assert len(frame.encode()) < len(json.dumps(msg).encode())
                    got_turn = True
                    break
            assert got_turn
