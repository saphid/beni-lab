"""Regression tests for social speaker attention (turn & face people when they talk + patrol social hold)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import RobotPostureState

from beni_droid.actions import DroidExecutor
from beni_droid.app import DroidRuntime
from beni_droid.brain import DroidBrain
from beni_droid.config import DroidConfig
from beni_droid.patrol import AutoPatrolController
from beni_droid.world_model import RoomWorldModel


class _FakeMotion:
    def __init__(self) -> None:
        self.axes_calls: list[dict[str, float]] = []
        self.neutrals: int = 0
        self.turn_arounds: int = 0

    def set_axes(self, **kwargs: float) -> None:
        self.axes_calls.append(dict(kwargs))

    def neutral(self) -> None:
        self.neutrals += 1

    async def turn_around(self) -> None:
        self.turn_arounds += 1

    async def start_manual_camera_mode(self) -> None:
        return None


def _make_fake_link(*, posture: int = int(RobotPostureState.BALANCING), targets: list[Any] | None = None) -> Any:
    motion = _FakeMotion()
    tel = SimpleNamespace(
        robot_state=posture,
        charging=False,
        is_locked=False,
        pitch_deg=0.0,
        roll_deg=0.0,
        yaw_deg=0.0,
        pos_x_m=0.0,
        pos_y_m=0.0,
        battery_soc=92,
        obstacle_cm=0,
        tracking_active=False,
        targets=list(targets or []),
    )
    client = SimpleNamespace(motion=motion, telemetry=tel, tracking=SimpleNamespace())
    return SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        client=client,
        get_latest_jpeg=lambda: None,
        telemetry_summary=lambda: {
            "connected": True,
            "posture": "BALANCING" if posture == int(RobotPostureState.BALANCING) else "FOLDED",
            "battery_soc": 92,
            "targets": [],
        },
        status=lambda: {"connected": True, "is_physical": True},
        shutdown=lambda: asyncio.sleep(0),
    )


@pytest.mark.asyncio
async def test_orient_toward_visible_offcenter_speaker(tmp_path: Path) -> None:
    """When a visible person talks from the right side of the frame (cx=0.86), Beni turns right to face them."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0)
    person_right = SimpleNamespace(
        target_id=7,
        label="person",
        cx=0.86,
        cy=0.45,
        width=0.26,
        height=0.60,
        distance_m=1.55,
        known_identity="rose",
        age_group="adult",
    )
    link = _make_fake_link(targets=[person_right])
    executor = DroidExecutor(link, cfg)
    turned: list[float] = []

    async def _fake_drive_turn(deg: float) -> None:
        turned.append(deg)

    executor._drive_turn = _fake_drive_turn  # type: ignore[method-assign]

    res = await executor.orient_toward_speaker(
        voice_identity={"speaker_id": "rose", "speaker_name": "Rose", "tier": "family", "speaker_role": "family_adult"},
        transcript="Oh that's so cute",
        allow_search=True,
        reason="ambient_speech",
    )
    assert res["oriented"] is True
    assert res["source"] == "onboard_target"
    assert len(turned) == 1
    assert turned[0] < -20.0  # cx=0.86 => bearing_x=+0.72 => negative degrees (turn RIGHT)


@pytest.mark.asyncio
async def test_orient_uses_head_peek_search_when_speaker_out_of_fov(tmp_path: Path) -> None:
    """When nobody is in front view, Beni peeks left/right/behind with his head and turns toward the spotted speaker."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0)
    link = _make_fake_link(targets=[])
    executor = DroidExecutor(link, cfg)
    peeks: list[str] = []
    turned: list[float] = []

    async def _fake_peek(side: str, *, hold_s: float = 0.55, strength: float = 0.90) -> dict[str, Any]:
        peeks.append(side)
        found = side == "right"
        return {
            "side": side,
            "clear": True,
            "blocked": False,
            "risk": 0.1,
            "reason": "ok",
            "jpeg": None,
            "fresh_frame": True,
            "person_targets": [{"id": 2, "cx": 0.52, "cy": 0.45, "distance_m": 1.8}] if found else [],
            "person_found": found,
        }

    async def _fake_drive_turn(deg: float) -> None:
        turned.append(deg)

    executor._head_peek = _fake_peek  # type: ignore[method-assign]
    executor._drive_turn = _fake_drive_turn  # type: ignore[method-assign]

    res = await executor.orient_toward_speaker(
        voice_identity={"speaker_id": "rose", "speaker_name": "Rose", "tier": "family"},
        transcript="Hey Benny!",
        allow_search=True,
        reason="addressed",
    )
    assert res["oriented"] is True
    assert res["source"] == "head_search_right"
    assert peeks == ["left", "right"]
    assert turned == [-65.0]


@pytest.mark.asyncio
async def test_orient_respects_folded_posture(tmp_path: Path) -> None:
    """Beni must never stand up or spin wheels during passive orient when folded."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0)
    link = _make_fake_link(posture=int(RobotPostureState.FOLDED), targets=[])
    executor = DroidExecutor(link, cfg)
    res = await executor.orient_toward_speaker(transcript="Mom", allow_search=True, reason="ambient_speech")
    assert res["oriented"] is False
    assert res["reason"] == "not_standing"


@pytest.mark.asyncio
async def test_ambient_and_addressed_voice_pause_patrol_and_orient(tmp_path: Path) -> None:
    """Ambient speech pauses patrol & triggers social orient; addressed speech prepends face_speaker."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0, wake_word_enabled=True, skip_startup_warmup=True)
    rt = DroidRuntime(cfg)
    try:
        rt.link = _make_fake_link(
            targets=[SimpleNamespace(target_id=1, label="person", cx=0.18, cy=0.5, width=0.3, height=0.6, distance_m=1.4, known_identity="", age_group="")]
        )
        rt.executor.link = rt.link
        orient_calls: list[dict[str, Any]] = []
        exec_plans: list[list[str]] = []

        def _fake_start_orient(**kwargs: Any) -> bool:
            orient_calls.append(dict(kwargs))
            return True

        async def _fake_exec_plan(plan: Any, *, turn_id: int | None = None, utterance_ms: int = 1200) -> dict[str, Any]:
            exec_plans.append([a.cmd for a in plan.actions])
            return {"ok": True, "synth_ms": 0.0}

        rt.executor.start_social_orient = _fake_start_orient  # type: ignore[method-assign]
        rt.executor.execute_plan = _fake_exec_plan  # type: ignore[method-assign]

        # 1. Ambient family utterance (no wake word): ignored by command brain, BUT pauses patrol & orients!
        res_amb = await rt.process_text_command(
            "I like you Mom",
            source="robot_mic",
            enforce_wake_word=True,
            utterance_ms=900,
            voice_identity={"speaker_id": "rose", "speaker_name": "Rose", "tier": "family"},
        )
        assert res_amb["ignored"] is True
        assert rt._last_speech_ts > 0.0
        assert len(orient_calls) == 1
        assert orient_calls[0]["reason"] == "ambient_speech"
        # Calm physical ambient orient: turn toward visible speakers only (no blind floor-spinning on background chat)
        assert orient_calls[0]["allow_search"] is False

        # 2. Addressed voice command ("Beanie, jump": a roster extra_wake_words mishearing): wake alias matches AND prepends face_speaker!
        res_cmd = await rt.process_text_command(
            "Beanie, jump",
            source="robot_mic",
            enforce_wake_word=True,
            utterance_ms=900,
            voice_identity={"speaker_id": "sam", "speaker_name": "Sam", "tier": "owner_high"},
        )
        assert res_cmd.get("ignored") is not True
        assert exec_plans[-1] == ["face_speaker", "jump"]
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_patrol_holds_during_social_conversation(tmp_path: Path) -> None:
    """Autonomous patrol pauses while family is talking nearby and resumes once quiet."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0)
    wm = RoomWorldModel(cfg)
    surveyor = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True, patrol_idle_min_s=5.0, patrol_interval_s=5.0)
    link = _make_fake_link()
    executor = DroidExecutor(link, cfg)

    tel_close = {"posture": "BALANCING", "battery_soc": 90, "targets": [{"label": "person", "distance_m": 1.35}]}
    r_talk = await surveyor.maybe_patrol_step(
        executor=executor, link=link, tel=tel_close, is_busy=False, idle_s=30.0, recent_speech_s=8.0, now=100.0
    )
    assert r_talk["acted"] is False and r_talk["reason"] == "social_conversation_hold"

    r_close = await surveyor.maybe_patrol_step(
        executor=executor, link=link, tel=tel_close, is_busy=False, idle_s=30.0, recent_speech_s=30.0, now=100.0
    )
    assert r_close["acted"] is False and r_close["reason"] == "person_close_social_hold"


@pytest.mark.asyncio
async def test_roster_extra_wake_word_works_for_non_owner(tmp_path: Path) -> None:
    """Strict wake word recognizes a roster extra_wake_words entry ("beanie") alongside "Beni"/"Benny"."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True)
    brain = DroidBrain(cfg)
    plan = await brain.plan(
        "Hey Beanie, jump",
        enforce_wake_word=True,
        voice_identity={"speaker_id": "other", "tier": "other"},
    )
    assert not plan.ignored
    assert [a.cmd for a in plan.actions] == ["jump"]


@pytest.mark.asyncio
async def test_physical_eyes_never_flash_red_and_voice_suppression_is_long_horizon(tmp_path: Path) -> None:
    """Physical _play_eyes must suppress red heart/angry expressions, fast-hold streams gaplessly, and voice_session_control uses 24h horizon."""
    import time
    from nebi.domains.led import LedController
    from beni_droid.eye_lighting import EyeLightingController

    published: list[tuple[str, dict[str, Any]]] = []

    class _FakeBus:
        def publish(self, topic: str, **kwargs: Any) -> int:
            published.append((topic, dict(kwargs)))
            return 1

    bus = _FakeBus()
    led = LedController(bus)  # type: ignore[arg-type]
    link = _make_fake_link()
    link.client.eyes = led
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0, auto_eye_brightness=False)
    eye = EyeLightingController(link, cfg)
    ex = DroidExecutor(link, cfg, eye_lighting=eye)
    try:
        assert await eye.apply_idle_hold(force=True) is True
        task_before = led._led_task
        # Emoting "heart" (crimson red) or "angry" (red-orange) on physical Beni MUST stay pure blue with zero task restart!
        await ex._play_eyes("heart", loops=2)
        await ex._play_eyes("angry", loops=2)
        assert led._led_task is task_before
        st = led.eyes_status()
        assert st["mode"] == "color"
        assert st["rgbw"][0] == 0 and st["rgbw"][3] == 0  # Zero RED, zero WHITE!
        # Fast 15 Hz hold emits multiple frames in 0.18s
        before_cnt = len(published)
        await asyncio.sleep(0.18)
        assert len(published) >= before_cnt + 2
    finally:
        eye.close()
        await led.stop()

    # Verify _publish_voice_wakeup(False) uses ~24h horizon (not 30s!)
    rt = DroidRuntime(DroidConfig(data_dir=tmp_path / "rt", engine="reflex", auto_enable_robot_mic=False))
    try:
        voice_pubs: list[dict[str, Any]] = []

        class _VBus:
            def publish(self, topic: str, **kwargs: Any) -> int:
                if topic == "/cmd/audio/voice_session_control":
                    voice_pubs.append(dict(kwargs))
                return 1

        fake_audio = SimpleNamespace(_bus=_VBus(), _next_session_id=lambda: 1, set_voice_wakeup=lambda _e: asyncio.sleep(0))
        t_before = time.time_ns()
        await rt._publish_voice_wakeup(SimpleNamespace(audio=fake_audio), False)
        assert len(voice_pubs) == 1
        assert voice_pubs[0]["state"] == 0
        assert (voice_pubs[0]["deadline_ns"] - t_before) >= 80_000_000_000_000  # >= 80,000s (~24h)
    finally:
        await rt.shutdown()

