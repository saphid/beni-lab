"""Tests for hardware-safe calibration, pre-stunt guardrails, plaintext UCP mode, and vision go_to hook."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from nebi.types import DetectedTarget, RobotPostureState, StuntDirection

from beni_droid.actions import DroidExecutor, _wrap_angle_deg
from beni_droid.brain import DroidAction
from beni_droid.config import DroidConfig
from beni_droid.robot_link import DroidRobotLink


@dataclass
class FakeTelemetry:
    robot_state: int = int(RobotPostureState.BALANCING)
    posture_name: str = "BALANCING"
    battery_soc: int = 85
    charging: bool = False
    is_locked: bool = False
    obstacle_cm: int = 180
    pos_x_m: float = 0.0
    pos_y_m: float = 0.0
    yaw_deg: float = 0.0
    tracking_active: bool = False
    targets: list[Any] = field(default_factory=list)


class FakeMotion:
    def __init__(self, telemetry: FakeTelemetry, *, rx_yaw_gain_deg_per_call: float = 0.0) -> None:
        self.telemetry = telemetry
        self.rx_yaw_gain_deg_per_call = rx_yaw_gain_deg_per_call
        self.stand = AsyncMock(return_value=1)
        self.sit = AsyncMock(return_value=1)
        self.flip = AsyncMock(return_value=1)
        self.jump = AsyncMock(return_value=1)
        self.emergency_stop = AsyncMock(return_value=1)
        self.return_to_dock = AsyncMock(return_value=1)
        self.start_manual_camera_mode = AsyncMock(return_value=1)
        self.axes_calls: list[dict[str, float]] = []
        self.neutral_calls: int = 0

    def neutral(self) -> int:
        self.neutral_calls += 1
        return 1

    def set_axes(self, **kwargs: float) -> None:
        self.axes_calls.append(dict(kwargs))
        if "rx" in kwargs and self.rx_yaw_gain_deg_per_call != 0.0:
            self.telemetry.yaw_deg = _wrap_angle_deg(
                self.telemetry.yaw_deg + float(kwargs["rx"]) * self.rx_yaw_gain_deg_per_call
            )


class FakeClient:
    def __init__(
        self,
        telemetry: FakeTelemetry | None = None,
        *,
        rx_yaw_gain_deg_per_call: float = 0.0,
    ) -> None:
        self.connected = True
        self.telemetry = telemetry or FakeTelemetry()
        self.motion = FakeMotion(self.telemetry, rx_yaw_gain_deg_per_call=rx_yaw_gain_deg_per_call)
        self.eyes = MagicMock()
        self.eyes.play_expression = AsyncMock(return_value=None)
        self.speaker = MagicMock()
        self.speaker.play = AsyncMock(return_value=None)
        self.tracking = MagicMock()
        self.tracking.switch_target_type = AsyncMock(return_value=None)
        self.tracking.lock_target = AsyncMock(return_value=None)
        self.tracking.unlock_target = AsyncMock(return_value=None)
        self.tracking.set_follow_mode = AsyncMock(return_value=None)


class FakeLink:
    def __init__(self, client: FakeClient, *, direct_ucp_plaintext: bool = False) -> None:
        self.client: Any = client
        self.simulator: Any = None
        self.direct_ucp_plaintext = direct_ucp_plaintext

    @property
    def connected(self) -> bool:
        return bool(self.client is not None and self.client.connected)


# ------------------------------------------------------------------ 1. Pre-flip safety gate


@pytest.mark.asyncio
async def test_flip_blocked_on_close_obstacle(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="both", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    tel = FakeTelemetry(battery_soc=85, obstacle_cm=42, charging=False, is_locked=False)
    client = FakeClient(tel)
    link = FakeLink(client)
    beeps: list[tuple[str, str]] = []
    events: list[dict[str, Any]] = []

    async def on_beep(utt, sub):
        beeps.append((utt.style, sub))

    async def on_event(ev):
        events.append(ev)

    executor = DroidExecutor(link, cfg, on_beep=on_beep, on_event=on_event)  # type: ignore[arg-type]
    await executor._execute_one(DroidAction("flip", {"direction": "back"}))

    client.motion.flip.assert_not_awaited()
    assert any(style in ("negative", "scared", "alert") and sub for style, sub in beeps)
    blocked = [e for e in events if e.get("type") == "action_blocked" and e.get("cmd") == "flip"]
    assert len(blocked) == 1
    assert blocked[0]["reason"] == "obstacle_too_close"
    assert "42" in blocked[0]["detail"]


@pytest.mark.asyncio
async def test_flip_blocked_on_low_battery(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="both", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    tel = FakeTelemetry(battery_soc=15, obstacle_cm=200, charging=False, is_locked=False)
    client = FakeClient(tel)
    link = FakeLink(client)
    beeps: list[tuple[str, str]] = []
    events: list[dict[str, Any]] = []

    async def on_beep(utt, sub):
        beeps.append((utt.style, sub))

    async def on_event(ev):
        events.append(ev)

    executor = DroidExecutor(link, cfg, on_beep=on_beep, on_event=on_event)  # type: ignore[arg-type]
    await executor._execute_one(DroidAction("flip", {"direction": "front"}))

    client.motion.flip.assert_not_awaited()
    assert any(style in ("negative", "scared", "alert") and sub for style, sub in beeps)
    blocked = [e for e in events if e.get("type") == "action_blocked" and e.get("cmd") == "flip"]
    assert len(blocked) == 1
    assert blocked[0]["reason"] == "low_battery"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("charging", "is_locked", "expected_reason"),
    [
        (True, False, "charging"),
        (False, True, "locked"),
        (True, True, "charging"),
    ],
)
async def test_flip_blocked_on_charging_or_locked_even_with_force(
    tmp_path: Path, charging: bool, is_locked: bool, expected_reason: str
) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="both", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    tel = FakeTelemetry(battery_soc=95, obstacle_cm=220, charging=charging, is_locked=is_locked)
    client = FakeClient(tel)
    link = FakeLink(client)
    events: list[dict[str, Any]] = []
    beeps: list[tuple[str, str]] = []

    async def on_beep(utt, sub):
        beeps.append((utt.style, sub))

    async def on_event(ev):
        events.append(ev)

    executor = DroidExecutor(link, cfg, on_beep=on_beep, on_event=on_event)  # type: ignore[arg-type]
    assert await executor._check_flip_safety(force=True) is False
    await executor._execute_one(DroidAction("flip", {"direction": "back", "force": True}))

    client.motion.flip.assert_not_awaited()
    assert any(style in ("negative", "scared", "alert") and sub for style, sub in beeps)
    blocked = [e for e in events if e.get("type") == "action_blocked" and e.get("cmd") == "flip"]
    assert len(blocked) >= 1
    assert blocked[0]["reason"] == expected_reason


@pytest.mark.asyncio
async def test_flip_allowed_when_clear_and_charged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="both", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    tel = FakeTelemetry(battery_soc=75, obstacle_cm=120, charging=False, is_locked=False)
    client = FakeClient(tel)
    link = FakeLink(client)
    events: list[dict[str, Any]] = []

    async def on_event(ev):
        events.append(ev)

    async def fast_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    executor = DroidExecutor(link, cfg, on_event=on_event)  # type: ignore[arg-type]
    await executor._execute_one(DroidAction("flip", {"direction": "left"}))

    client.motion.flip.assert_awaited_once_with(StuntDirection.LEFT_FLIP)
    assert not any(e.get("type") == "action_blocked" for e in events)


# ------------------------------------------------------------------ 2. Direct-UCP plaintext mode


@pytest.mark.asyncio
async def test_direct_ucp_plaintext_skips_zenoh_and_gates_blind_motion(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="both", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    tel = FakeTelemetry(robot_state=-1, posture_name="UNKNOWN")
    client = FakeClient(tel)
    link = FakeLink(client, direct_ucp_plaintext=True)
    beeps: list[tuple[str, str, bytes]] = []
    events: list[dict[str, Any]] = []

    async def on_beep(utt, sub):
        beeps.append((utt.style, sub, utt.wav_bytes))

    async def on_event(ev):
        events.append(ev)

    executor = DroidExecutor(link, cfg, on_beep=on_beep, on_event=on_event)  # type: ignore[arg-type]
    assert executor.allow_blind_plaintext_motion is False

    # emit_beep: browser gets synthesized WAV immediately, zero Zenoh eyes/speaker calls
    utt = await executor.emit_beep("happy", subtitle="Browser beep works!", wait_robot=True)
    assert utt.wav_bytes[:4] == b"RIFF"
    assert len(beeps) == 1 and beeps[0][2][:4] == b"RIFF"
    client.eyes.play_expression.assert_not_awaited()
    client.speaker.play.assert_not_awaited()

    # _ensure_standing blocked by default in plaintext mode
    ok = await executor._ensure_standing()
    assert ok is False
    client.motion.stand.assert_not_awaited()
    assert any(b[0] == "curious" for b in beeps)
    assert any(e.get("type") == "action_blocked" and e.get("cmd") == "stand" for e in events)

    # Enabling allow_blind_plaintext_motion calls stand(force=True)
    executor.allow_blind_plaintext_motion = True
    ok_allowed = await executor._ensure_standing()
    assert ok_allowed is True
    client.motion.stand.assert_awaited_once_with(force=True)

    # follow_me is still cleanly blocked in plaintext mode with zero tracking calls
    events.clear()
    await executor._execute_one(DroidAction("follow_me", {"mode": "trail"}))
    client.tracking.switch_target_type.assert_not_awaited()
    client.tracking.set_follow_mode.assert_not_awaited()
    blocked_follow = [e for e in events if e.get("type") == "action_blocked" and e.get("cmd") == "follow_me"]
    assert len(blocked_follow) == 1

    # calibrate_yaw also refuses cleanly in plaintext mode
    cal = await executor.calibrate_yaw()
    assert cal["ok"] is False
    assert cal["reason"] == "plaintext_no_telemetry"


# ------------------------------------------------------------------ 3. Yaw auto-calibration


@pytest.mark.asyncio
async def test_calibrate_yaw_on_mock_simulator_persists_and_reloads(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    link = DroidRobotLink()
    events: list[dict[str, Any]] = []

    async def on_event(ev):
        events.append(ev)

    executor = DroidExecutor(link, cfg, on_event=on_event)
    try:
        st = await link.connect_simulator()
        assert st["connected"]
        await asyncio.sleep(0.25)

        assert executor.calibration_status()["calibrated"] is False
        assert executor.yaw_sign == 1.0

        res = await executor.calibrate_yaw()
        assert res["ok"] is True
        assert res["calibrated"] is True
        # In MockNebiRobot, rx > 0 produces negative yaw_rad (right turn) => yaw_sign = +1.0
        assert res["measured_delta_deg"] < -2.0
        assert res["yaw_sign"] == 1.0
        assert res["calibrated_at"] is not None

        cal_file = tmp_path / "calibration.json"
        assert cal_file.is_file()
        persisted = json.loads(cal_file.read_text(encoding="utf-8"))
        assert persisted["calibrated"] is True
        assert persisted["yaw_sign"] == 1.0
        assert persisted["measured_delta_deg"] == res["measured_delta_deg"]
        assert persisted["calibrated_at"] == res["calibrated_at"]

        # Verify physical turn directions on simulator: +degrees => LEFT (+yaw), -degrees => RIGHT (-yaw)
        yaw_before_left = executor._current_yaw_deg()
        await executor._drive_turn(35.0)
        yaw_after_left = executor._current_yaw_deg()
        assert _wrap_angle_deg(yaw_after_left - yaw_before_left) > 10.0

        yaw_before_right = executor._current_yaw_deg()
        await executor._drive_turn(-35.0)
        yaw_after_right = executor._current_yaw_deg()
        assert _wrap_angle_deg(yaw_after_right - yaw_before_right) < -10.0

        # Fresh DroidExecutor loads persisted calibration automatically in __init__
        reloaded = DroidExecutor(link, cfg)
        status = reloaded.calibration_status()
        assert status["calibrated"] is True
        assert status["yaw_sign"] == 1.0
        assert status["measured_delta_deg"] == res["measured_delta_deg"]
        assert status["calibrated_at"] == res["calibrated_at"]
    finally:
        await executor.preempt_stop(estop=False, beep=False)
        await link.shutdown()


@pytest.mark.asyncio
async def test_calibrate_yaw_inverted_hardware_and_consistent_steering(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    # Simulate hardware where rx > 0 turns LEFT (+yaw_deg)
    tel = FakeTelemetry(yaw_deg=175.0)
    client = FakeClient(tel, rx_yaw_gain_deg_per_call=4.0)
    link = FakeLink(client)

    executor = DroidExecutor(link, cfg)  # type: ignore[arg-type]
    res = await executor.calibrate_yaw()
    assert res["ok"] is True
    assert res["measured_delta_deg"] > 1.0
    assert res["yaw_sign"] == -1.0
    assert executor.yaw_sign == -1.0

    # Reloaded instance preserves inverted yaw_sign = -1.0
    reloaded = DroidExecutor(link, cfg)  # type: ignore[arg-type]
    assert reloaded.yaw_sign == -1.0
    assert reloaded.calibration_status()["calibrated"] is True

    # _drive_turn(+45) must send rx > 0 on inverted hardware so yaw_deg increases (turns LEFT)
    client.motion.axes_calls.clear()
    await reloaded._drive_turn(45.0)
    rx_vals = [c["rx"] for c in client.motion.axes_calls if "rx" in c]
    assert rx_vals and all(v > 0 for v in rx_vals)

    # _come_here with person on right (cx=0.8) must send rx < 0 on inverted hardware
    client.motion.axes_calls.clear()
    tel.targets = [
        DetectedTarget(target_id=1, label="person", confidence=0.9, cx=0.8, cy=0.5, width=0.2, height=0.3, distance_m=2.0)
    ]

    orig_set_axes = client.motion.set_axes

    def stop_after_one(**kwargs: float) -> None:
        orig_set_axes(**kwargs)
        tel.targets = []  # exit loop after first servo command

    client.motion.set_axes = stop_after_one  # type: ignore[method-assign]
    tel.topic_ts = {"/data/tracking/target_data": time.monotonic()}  # a fresh detection (come-here needs one)
    await reloaded._come_here()
    rx_come = [c["rx"] for c in client.motion.axes_calls if "rx" in c]
    assert rx_come and rx_come[0] < 0

    # _navigate_to_xy with goal to the left (+y, desired_yaw=+90, current yaw=0) sends rx > 0 on inverted hardware
    client.motion.axes_calls.clear()
    tel.pos_x_m = 0.0
    tel.pos_y_m = 0.0
    tel.yaw_deg = 0.0

    def arrive_after_one(**kwargs: float) -> None:
        orig_set_axes(**kwargs)
        tel.pos_x_m = 0.0
        tel.pos_y_m = 2.0  # arrive immediately after capturing first steering command

    client.motion.set_axes = arrive_after_one  # type: ignore[method-assign]
    await reloaded._navigate_to_xy(0.0, 2.0, label="test_goal")
    rx_nav = [c["rx"] for c in client.motion.axes_calls if "rx" in c]
    assert rx_nav and rx_nav[0] > 0


# ------------------------------------------------------------------ 4. Vision-guided go_to hook


@pytest.mark.asyncio
async def test_go_to_routes_saved_places_and_preserves_explore_fallback(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", idle_life_enabled=False, engine="reflex", skip_startup_warmup=True)
    client = FakeClient(FakeTelemetry())
    link = FakeLink(client)

    executor = DroidExecutor(link, cfg)  # type: ignore[arg-type]
    executor._explore_safely = AsyncMock()  # type: ignore[method-assign]
    executor._navigate_to_xy = AsyncMock()  # type: ignore[method-assign]

    # "explore" (and synonyms) run _explore_safely
    for word in ("explore", "wander", "over_there", "around"):
        executor._explore_safely.reset_mock()
        await executor._go_to(word)
        executor._explore_safely.assert_awaited_once()

    # Saved place routes to _navigate_to_xy
    executor.places["kitchen"] = {"x": 1.5, "y": -0.5, "yaw_deg": 0.0}
    await executor._go_to("the kitchen")
    executor._navigate_to_xy.assert_awaited_once_with(1.5, -0.5, label="kitchen")

    # Unknown place cleanly falls back to _explore_safely
    executor._explore_safely.reset_mock()
    await executor._go_to("blue mug")
    executor._explore_safely.assert_awaited_once()
