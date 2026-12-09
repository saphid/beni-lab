"""Tests for official Mondo-Robotics/Beni-SDK protocol alignment (`sdk_protocol.py`)."""

from __future__ import annotations

import time

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from nebi.types import RobotPostureState, SpeedGear, StuntDirection

from beni_droid.actions import DroidExecutor
from beni_droid.brain import DroidAction, DroidBrain
from beni_droid.config import DroidConfig
from beni_droid.sdk_protocol import (
    HMS_FAULT_CODES,
    JOY_JUMP_MODE_BIT,
    JOY_MAX_SPEED_SHIFT,
    JOY_NAV_FLAG_SHIFT,
    SDK_FLIP_HOLD_FRAMES,
    SDK_JUMP_HOLD_FRAMES,
    build_follow_mode_params,
    build_manual_mode_params,
    decode_hms_fault,
    query_manual_params,
    set_tracking_human_height,
    set_tracking_uwb_follow,
    nav_flag_bits,
    speed_gear_bits,
    summarize_hms_alerts,
    update_manual_param,
    validate_manual_param,
)


class _DummyBus:
    is_open = True

    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.params: dict[int, float] = {1: 2.0, 2: 120.0, 3: 2.0, 16: 0.5, 17: 0.25, 18: 0.0}

    def publish(self, topic: str, **kwargs):
        self.published.append((topic, kwargs))
        return len(self.published)

    async def request(self, req_topic: str, rsp_topic: str, *, timeout: float = 2.0, **kwargs):
        if req_topic == "/cmd/parameter/query_req":
            pid = int(kwargs["param_id"])
            if pid in self.params:
                return SimpleNamespace(data=SimpleNamespace(ret_code=0, param_value=self.params[pid]))
            return SimpleNamespace(data=SimpleNamespace(ret_code=1, param_value=0.0))
        if req_topic == "/cmd/parameter/update_req":
            pid = int(kwargs["param_id"])
            self.params[pid] = float(kwargs["param_value"])
            return SimpleNamespace(data=SimpleNamespace(ret_code=0))
        raise AssertionError(f"Unexpected request {req_topic}")


@pytest.mark.asyncio
async def test_official_joystick_bits_and_9_10_frame_stunt_pulses() -> None:
    """Verify bits 54..55 (max_speed), bits 56..57 (nav_flag), bit 62 (jump_mode), and 9/10-frame holds."""
    # 1. The pure encoders: speed gear -> bits 54..55 (`max_speed`, nebi `posture`), nav_flag -> bits 56..57.
    from nebi.types import PostureCmd

    assert speed_gear_bits("sport", is_physical=True) == ({"posture": PostureCmd.FOLD}, 2)
    assert speed_gear_bits("soft", is_physical=False)[0] == {"speed_gear": SpeedGear.SOFT}
    assert nav_flag_bits("auto_jump", is_physical=False) == ({}, 2)

    # MotionCore (the only transport owner) puts them on the wire, under a lease; SPORT would be FOLD on bits 54-55,
    # so the physical robot is held at STANDARD.
    from fake_ucp import attach

    from beni_droid.motion_core import MotionCore

    link = SimpleNamespace(connected=True, is_physical=True, client=None, connection_gen=0)
    core = MotionCore(link)
    core.start()
    client, sess = attach(core)
    motion = client.motion
    link.client = client
    assert core.set_gear("sport") is None  # no lease: refused (R9)
    lease = core.acquire("stunt", bind_task=False)
    assert core.set_gear("sport", lease=lease) == 1
    core.set_nav_flag("obstacle_avoidance", lease=lease)
    core.step()
    word1 = sess.words[-1][1]
    assert ((word1 >> JOY_MAX_SPEED_SHIFT) & 0x3) == 1  # sport refused -> standard
    assert ((word1 >> JOY_NAV_FLAG_SHIFT) & 0x3) == 1   # obstacle_avoidance

    core.set_nav_flag("auto_jump", lease=lease)
    core.set_gear("soft", lease=lease)
    core.step()
    word2 = sess.words[-1][1]
    assert ((word2 >> JOY_MAX_SPEED_SHIFT) & 0x3) == 0  # soft
    assert ((word2 >> JOY_NAV_FLAG_SHIFT) & 0x3) == 2   # auto_jump

    def pulse(since: float) -> list[int]:
        return [w for t, w, _ in sess.words if t >= since]

    # 2. Ordinary jump: a neutral frame first, then 10 frames with bit 50 = 1, bit 62 = 0, then no trigger
    t0 = time.monotonic()
    assert await core.stunt(lease, "jump", long_jump=False)
    ws = pulse(t0)
    fired = [w for w in ws if (w >> 50) & 1]
    assert len(fired) == SDK_JUMP_HOLD_FRAMES == 10
    assert not (ws[0] >> 50) & 1  # neutral first
    assert all(((w >> JOY_JUMP_MODE_BIT) & 1) == 0 for w in fired)
    assert motion._pulse_override is None  # nebi's own pulse replay is never used

    # 3. Standing long jump: 10 frames, bit 50 = 1 AND bit 62 (`jump_mode`) = 1!
    t0 = time.monotonic()
    assert await core.stunt(lease, "jump", long_jump=True)
    fired = [w for w in pulse(t0) if (w >> 50) & 1]
    assert len(fired) == 10 and all(((w >> JOY_JUMP_MODE_BIT) & 1) == 1 for w in fired)

    # 4. 4-way flip: 9 frames, bits 51..53 = BACK_FLIP(2), bit 50 = 0, bit 62 = 0!
    t0 = time.monotonic()
    assert await core.stunt(lease, "flip", direction=StuntDirection.BACK_FLIP)
    fired = [w for w in pulse(t0) if ((w >> 51) & 0x7) == 2]
    assert len(fired) == SDK_FLIP_HOLD_FRAMES == 9
    assert all(((w >> 50) & 1) == 0 and ((w >> JOY_JUMP_MODE_BIT) & 1) == 0 for w in fired)
    core.close()


def test_official_mode_params_and_49_hms_fault_codes() -> None:
    """Verify exact official 9-byte mode_params examples & 49-code HMS fault table."""
    # Official Manual chassis-follows-gimbal example: 01 00 00 00 02 00 00 00 00
    assert build_manual_mode_params(drive_mode=1, control_orientation=2) == bytes.fromhex("010000000200000000")
    # Portrait (1) auto-upgraded to landscape (2) when drive_mode=1
    assert build_manual_mode_params(drive_mode=1, control_orientation=1)[4] == 2
    # Official Follow parallel 2.0m example: 01 00 00 00 40 00 00 00 00
    assert build_follow_mode_params(parallel=True, distance_m=2.0, angle_deg=0) == bytes.fromhex("010000004000000000")

    assert len(HMS_FAULT_CODES) == 49
    assert decode_hms_fault(0xF0010005)["blocks_stunts"] is True
    assert decode_hms_fault("0xF0030403")["description"].startswith("Flip failed")
    s = summarize_hms_alerts([{"code": 0xF0010005}, {"code": 0xF0080004}, {"code": 0xF0030403}])
    assert s["count"] == 3
    assert s["stunts_blocked"] is True
    assert s["low_battery_25"] is True
    assert s["collision_active"] is True
    assert s["flip_failed_active"] is True


@pytest.mark.asyncio
async def test_manual_and_tracking_param_apis_and_executor_guards(tmp_path: Path) -> None:
    """Verify /cmd/parameter/* validation + readback, tracking param_id=1/2, <25% & HMS blocks, and physical turn_around."""
    bus = _DummyBus()
    tracking_calls: list[tuple[int, float]] = []

    class _Tracking:
        async def update_tracking_param(self, *, param_id: int, value: float, timeout: float = 2.0):
            tracking_calls.append((param_id, value))
            return {"ret_code": 0}

    fake_client = SimpleNamespace(_bus=bus, tracking=_Tracking())

    # Validation checks
    assert validate_manual_param(1, math.nan)[0] is False
    assert validate_manual_param(1, 9.5)[0] is False
    assert validate_manual_param(3, 2.5)[0] is False
    assert validate_manual_param(1, 2.5)[0] is True

    # Update + post-write readback confirmation
    upd = await update_manual_param(fake_client, "max_speed_mps", 2.5, confirm_readback=True)
    assert upd["ok"] is True and upd["confirmed_value"] == 2.5
    q = await query_manual_params(fake_client, [1, 2])
    assert q["ok"] is True and q["params"]["max_speed_mps"]["value"] == 2.5

    # Official tracking param_id=1 (human height) & param_id=2 (UWB follow)
    rh = await set_tracking_human_height(fake_client, 1.05)
    ru = await set_tracking_uwb_follow(fake_client, True)
    assert rh["ok"] is True and ru["ok"] is True
    assert tracking_calls == [(1, 1.05), (2, 1.0)]

    # Executor: <25% battery & HMS fault block jumps/flips on physical Beni, and turn_around calls _drive_turn(180)!
    evts: list[dict] = []
    beeps: list[str] = []

    async def _on_event(e: dict) -> None:
        evts.append(e)

    async def _on_beep(utt, sub: str) -> None:
        beeps.append(utt.style)

    tel = SimpleNamespace(
        robot_state=int(RobotPostureState.BALANCING),
        pitch_deg=0.0,
        roll_deg=0.0,
        velocity_mps=0.0,
        charging=False,
        is_locked=False,
        battery_soc=22,  # below official 25% stunt cutoff!
        obstacle_cm=150,
        targets=[],
        hms_alerts=[],
    )
    motion_mock = SimpleNamespace(
        neutral=lambda: None,
        jump=AsyncMock(),
        flip=AsyncMock(),
        turn_around=AsyncMock(),
        set_axes=lambda **kw: None,
        set_speed_gear=AsyncMock(),
    )
    link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(telemetry=tel, motion=motion_mock, tracking=_Tracking()),
        get_latest_jpeg=lambda: None,
    )
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", beep_volume=0.0, speaker_output="browser")
    ex = DroidExecutor(link, cfg, on_beep=_on_beep, on_event=_on_event)  # type: ignore[arg-type]
    ex._drive_turn = AsyncMock()  # type: ignore[method-assign]

    # 1. Jump blocked at 22% battery (<25% official cutoff) with negative beep!
    await ex._execute_one(DroidAction("jump", {}))
    assert motion_mock.jump.await_count == 0
    assert any(e.get("reason") == "low_battery" for e in evts)
    assert "negative" in beeps

    # 2. Flip blocked by HMS fault (0xF0030203 motor stalled) even with 85% battery!
    tel.battery_soc = 85
    tel.hms_alerts = [{"code": 0xF0030203}]
    evts.clear()
    await ex._execute_one(DroidAction("flip", {"direction": "back"}))
    assert motion_mock.flip.await_count == 0
    assert any(e.get("reason") == "hms_fault_blocked" for e in evts)

    # 3. Physical turn_around uses _drive_turn(180.0), NOT bit-62 client.motion.turn_around()!
    tel.hms_alerts = []
    await ex._execute_one(DroidAction("turn_around", {}))
    ex._drive_turn.assert_awaited_once_with(180.0)
    assert motion_mock.turn_around.await_count == 0


@pytest.mark.asyncio
async def test_brain_reflexes_for_long_jump_and_nav_modes(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True)
    brain = DroidBrain(cfg)
    sam = {"identity": "sam", "tier": "owner_high", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner"}
    try:
        p_lj = await brain.plan("Hey Benny, do a standing long jump", enforce_wake_word=True, voice_identity=sam)
        assert not p_lj.ignored and p_lj.actions[0].cmd == "jump" and p_lj.actions[0].args.get("long_jump") is True

        p_oa_on = await brain.plan("Hey Benny, turn on obstacle avoidance", enforce_wake_word=True, voice_identity=sam)
        assert not p_oa_on.ignored and p_oa_on.actions[0].cmd == "nav_mode" and p_oa_on.actions[0].args["mode"] == "obstacle_avoidance"

        p_oa_off = await brain.plan("Hey Benny, disable obstacle avoidance", enforce_wake_word=True, voice_identity=sam)
        assert not p_oa_off.ignored and p_oa_off.actions[0].cmd == "nav_mode" and p_oa_off.actions[0].args["mode"] == "off"

        p_aj = await brain.plan("Hey Benny, enable auto jump mode", enforce_wake_word=True, voice_identity=sam)
        assert not p_aj.ignored and p_aj.actions[0].cmd == "nav_mode" and p_aj.actions[0].args["mode"] == "auto_jump"
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_apply_indoor_steering_profile() -> None:
    """Indoor steering profile applies calm max speed, turn rate, and fast 0.14 joystick filter over Zenoh."""
    from beni_droid.sdk_protocol import INDOOR_MANUAL_PARAMS, apply_indoor_steering_profile

    updates: dict[int, float] = {}

    class _Bus:
        is_open = True

        async def request(self, req_topic: str, rsp_topic: str, *, timeout: float = 1.0, **kwargs: object) -> object:
            assert req_topic == "/cmd/parameter/update_req"
            updates[int(kwargs["param_id"])] = float(kwargs["param_value"])
            return SimpleNamespace(data=SimpleNamespace(ret_code=0))

    fake_client = SimpleNamespace(_bus=_Bus())
    res = await apply_indoor_steering_profile(fake_client)
    assert res["ok"] is True
    assert updates == INDOOR_MANUAL_PARAMS
    assert updates[1] == 1.10
    assert updates[17] == 0.14
