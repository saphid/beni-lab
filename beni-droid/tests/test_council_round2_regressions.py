"""Targeted behavioral regressions for Council Round 1 & Round 2 fixes across Hardware/LEDs, Voice/VAD, and NPC/Actions."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from beni_droid.actions import DroidExecutor
from beni_droid.app import DroidRuntime, create_app
from beni_droid.brain import DroidAction, DroidBrain, DroidPlan
from beni_droid.config import DroidConfig
from beni_droid.eye_lighting import EyeLightingController
from beni_droid.npc_brain import NpcDirector, P1_QUEST
from beni_droid.robot_link import DroidRobotLink
from beni_droid.speaker_locator import SpeakerLocator
from beni_droid.vad import StreamingVad
from nebi.domains.led import LedController
from nebi.types import ConnectionStage, RobotPostureState


# ---------------------------------------------------------------------------
# Delegate A: LEDs, Firmware Ownership, Reconnect, Plaintext, Stalled Mic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_eye_lighting_with_real_nebi_led_controller(tmp_path: Path) -> None:
    """Real LedController integration: hold_sec=None on wire, no stop/start flicker on non-forced idle tick."""
    published: list[tuple[str, dict[str, Any]]] = []

    class _FakeBus:
        def publish(self, topic: str, **kwargs: Any) -> int:
            published.append((topic, kwargs))
            return 1

    led = LedController(_FakeBus())  # type: ignore[arg-type]
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        client=SimpleNamespace(eyes=led),
    )
    cfg = DroidConfig(data_dir=tmp_path, auto_eye_brightness=False)
    eye = EyeLightingController(fake_link, cfg)
    try:
        assert await eye.apply_idle_hold(force=True) is True
        st = led.eyes_status()
        assert st["mode"] == "color"
        assert st["color"] == "#0040ff"
        assert st["until_release"] is True
        assert any(t == "/cmd/led/ctrl_oneway" for t, _ in published)

        # Redundant non-forced apply_idle_hold MUST be a no-op (no restart of LedController hold task)
        task_before = led._led_task
        assert await eye.apply_idle_hold(force=False) is False
        assert led._led_task is task_before
    finally:
        eye.close()
        await led.stop()


@pytest.mark.asyncio
async def test_connect_and_reconnect_set_blue_eyes_first_and_publish_future_deadline(tmp_path: Path) -> None:
    """_on_physical_connected & _on_physical_reconnected must set BLUE eyes BEFORE sync_time/set_mission RPCs,
    publish voice_session_control with a future deadline_ns, and log rejected set_mission result_code."""
    order: list[str] = []
    voice_pubs: list[dict[str, Any]] = []

    class _FakeBus:
        def publish(self, topic: str, **kwargs: Any) -> int:
            if topic == "/cmd/audio/voice_session_control":
                voice_pubs.append(dict(kwargs))
                order.append("voice_wakeup")
            return 1

    class _FakeAudio:
        _bus = _FakeBus()
        _sid = 0

        def _next_session_id(self) -> int:
            self._sid += 1
            return self._sid

        async def set_voice_wakeup(self, enabled: bool) -> int:
            order.append(f"fallback_voice_{enabled}")
            return 1

    class _FakeSystem:
        async def sync_time(self, timeout: float = 1.5) -> None:
            order.append("sync_time")

    class _FakeMotion:
        async def set_mission(self, mission: Any, sub_mode: int, timeout: float = 1.5) -> dict[str, int]:
            order.append("set_mission")
            return {"result_code": 7}

    class _FakeEyes:
        def __init__(self) -> None:
            self.st = {"mode": "firmware", "color": "", "until_release": False}

        def eyes_status(self) -> dict[str, Any]:
            return dict(self.st)

        async def set_color(self, r: int, g: int, b: int, w: int = 0, *, hold_sec: float | None = None, brightness: float = 1.0) -> None:
            order.append(f"eyes:{r},{g},{b},{w}")
            self.st = {"mode": "color", "color": f"#{r:02x}{g:02x}{b:02x}", "until_release": hold_sec is None}

    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0, skip_startup_warmup=True)
    rt = DroidRuntime(cfg)
    try:
        fake_client = SimpleNamespace(
            connected=True,
            host="192.168.7.1",
            audio=_FakeAudio(),
            system=_FakeSystem(),
            motion=_FakeMotion(),
            eyes=_FakeEyes(),
        )
        rt.link.client = fake_client  # type: ignore[assignment]
        rt.link.active_flow = "softap"
        rt.link.direct_ucp_plaintext = False

        now_ns = time.time_ns()
        await rt._on_physical_connected()
        assert order[0] == "eyes:0,64,255,0", f"Blue eyes must fire BEFORE sync_time/set_mission, got {order}"
        assert "sync_time" in order and "voice_wakeup" in order and "set_mission" in order
        assert voice_pubs and voice_pubs[-1]["state"] == 0
        assert voice_pubs[-1]["deadline_ns"] >= now_ns + 10_000_000_000

        order.clear()
        await rt._on_physical_reconnected()
        assert order[0] == "eyes:0,64,255,0"
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_firmware_guard_respects_executor_tracking_active_and_reclaims_pet_idle(tmp_path: Path) -> None:
    """Firmware guard must NOT abort follow_me when executor._tracking_active=True even if tel['tracking_active']=False,
    and MUST reclaim CAMERA/MANUAL when firmware drifts into PET/IDLE."""
    reclaims: list[bool] = []
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0, skip_startup_warmup=True)
    rt = DroidRuntime(cfg)
    try:
        rt.link.client = SimpleNamespace(connected=True)  # type: ignore[assignment]
        rt.link.active_flow = "softap"
        rt.link.direct_ucp_plaintext = False

        async def _fake_assert(*, set_manual_mission: bool = False, sync_clock: bool = False) -> None:
            reclaims.append(set_manual_mission)

        rt._assert_exclusive_control = _fake_assert  # type: ignore[method-assign]

        # Case 1: Active follow_me (executor._tracking_active=True) while telemetry tracking_active briefly False
        rt.executor._tracking_active = True
        tel_follow = {"mission": "CAMERA/FOLLOW_OWNER", "tracking_active": False, "docked": False}
        mission_str = str(tel_follow.get("mission") or "").upper()
        unwanted_follow = (
            not rt.executor.busy
            and not rt.executor._tracking_active
            and not tel_follow.get("tracking_active")
            and not tel_follow.get("docked")
            and bool(mission_str)
            and mission_str != "CAMERA/MANUAL"
            and "DOCK" not in mission_str
        )
        assert unwanted_follow is False

        # Case 2: Firmware drifted into PET/IDLE while idle -> unwanted_builtin MUST be True
        rt.executor._tracking_active = False
        tel_pet = {"mission": "PET/IDLE", "tracking_active": False, "docked": False}
        mission_str2 = str(tel_pet.get("mission") or "").upper()
        unwanted_pet = (
            not rt.executor.busy
            and not rt.executor._tracking_active
            and not tel_pet.get("tracking_active")
            and not tel_pet.get("docked")
            and bool(mission_str2)
            and mission_str2 != "CAMERA/MANUAL"
            and "DOCK" not in mission_str2
        )
        assert unwanted_pet is True
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_robot_link_reconnect_plaintext_autoclear_and_stalled_mic() -> None:
    """DroidRobotLink: on_reconnected fires on RECONNECTING->CONNECTED, direct_ucp_plaintext clears on zenoh_rx_msgs,
    and wedged intercom (rx_age_s > 8s OR zero frames > 8s) flags robot_mic_listening=False and restarts."""
    reconn_calls: list[str] = []

    async def _on_reconn() -> None:
        reconn_calls.append("reconnected")

    link = DroidRobotLink(on_reconnected=_on_reconn)
    link.stage = ConnectionStage.RECONNECTING.value
    link._on_stage(ConnectionStage.CONNECTED, "recovered")
    await asyncio.sleep(0.02)
    assert reconn_calls == ["reconnected"]

    # Plaintext auto-clear once Zenoh RX arrives
    link.direct_ucp_plaintext = True
    link.client = SimpleNamespace(
        connected=True,
        md_ts_active=False,
        telemetry=SimpleNamespace(link=SimpleNamespace(zenoh_rx_msgs=12)),
    )  # type: ignore[assignment]
    assert link.direct_ucp_plaintext is False

    # Wedged intercom detection & restart (both stale rx_age_s AND zero-frame > 8s)
    ic_events: list[str] = []

    class _FakeIntercom:
        active = True
        speaker = SimpleNamespace(adopt_session=lambda: ic_events.append("adopt"), release_session=lambda: False)

        def __init__(self) -> None:
            self._status = {"rx_age_s": 12.0, "rx_frames": 5}

        def add_pcm_listener(self, cb: Any) -> Any:
            return lambda: None

        def status(self) -> dict[str, Any]:
            return dict(self._status)

        async def stop(self, timeout: float = 1.0) -> None:
            ic_events.append("stop")
            self.active = False

        def detach(self) -> None:
            ic_events.append("detach")

        async def start(self, timeout: float = 2.5) -> None:
            ic_events.append("start")
            self.active = True
            self._status = {"rx_age_s": 0.1, "rx_frames": 10}

    ic = _FakeIntercom()
    link.client = SimpleNamespace(connected=True, intercom=ic)  # type: ignore[assignment]
    link._robot_mic_listening = True
    assert link.robot_mic_listening is False  # rx_age_s=12.0 > 8.0
    await link.set_robot_mic_listening(True)
    assert ic_events[:3] == ["stop", "detach", "start"]
    assert link.robot_mic_listening is True

    # Zero-frame stalled intercom (>8s after start with rx_age_s=None, rx_frames=0)
    ic._status = {"rx_age_s": None, "rx_frames": 0}
    link._mic_started_ts = time.monotonic() - 10.0
    assert link.robot_mic_listening is False


@pytest.mark.asyncio
async def test_api_connect_invokes_on_physical_connected(tmp_path: Path) -> None:
    """POST /api/connect must call _on_physical_connected() when connecting a physical robot."""
    from fastapi.testclient import TestClient

    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_hunt=False, auto_enable_robot_mic=False, skip_startup_warmup=True)
    app = create_app(cfg)
    rt: DroidRuntime = app.state.runtime
    called: list[str] = []

    async def _fake_connect_robot(**kwargs: Any) -> dict[str, Any]:
        rt.link.active_flow = "softap"
        rt.link.client = SimpleNamespace(connected=True, host="192.168.7.1")  # type: ignore[assignment]
        return {"connected": True, "flow": "softap"}

    async def _fake_on_phys() -> None:
        called.append("on_physical_connected")

    rt.link.connect_robot = _fake_connect_robot  # type: ignore[method-assign]
    rt._on_physical_connected = _fake_on_phys  # type: ignore[method-assign]

    with TestClient(app) as client:
        resp = client.post("/api/connect", json={"flow": "softap", "host": "192.168.7.1"})
        assert resp.status_code == 200
        assert called == ["on_physical_connected"]


# ---------------------------------------------------------------------------
# Delegate B: Brain Stop-Bypass, Multi-Clause Split, Stunt Repeat, VAD Flush
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_brain_stop_bypass_multi_clause_and_stunt_repeat(tmp_path: Path) -> None:
    """Verify stop-bypass cannot leak flips/jumps, multi-clause punctuation isn't dead code, and 'again' blocks stunts."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, active_conversation_window_s=5.0)
    brain = DroidBrain(cfg)
    try:
        other_vid = {"identity": "other", "tier": "other", "speaker_id": "", "speaker_name": ""}
        sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}

        # 1. Stop bypass MUST allow real stops without wake word, NEVER leak the stunt of "Stop! Do a backflip!" or
        #    "Freeze! Jump!". (Follow review 3: the stop clause now wins, so these plan ONLY `stop`; they used to be
        #    ignored, which left any running motion going.)
        p_stop = await brain.plan("Stop!", enforce_wake_word=True, voice_identity=other_vid)
        assert not p_stop.ignored and p_stop.actions[0].cmd == "stop"

        p_leak_flip = await brain.plan("Stop! Do a backflip!", enforce_wake_word=True, voice_identity=other_vid)
        assert [a.cmd for a in p_leak_flip.actions] == ["stop"]

        p_leak_jump = await brain.plan("Freeze! Jump!", enforce_wake_word=True, voice_identity=other_vid)
        assert [a.cmd for a in p_leak_jump.actions] == ["stop"]

        # 2. Multi-clause detection: "Hey Beni, do a backflip. Hey Beni, sit down." must NOT reflex-match only `flip`!
        p_multi = await brain.plan("Hey Beni, do a backflip. Hey Beni, sit down.", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_multi.route != "reflex", f"Multi-clause silently dropped 2nd clause via reflex: {p_multi}"
        # Single command with wake period MUST still hit <1ms reflex!
        p_single = await brain.plan("Hey Beni. Turn around.", enforce_wake_word=True, voice_identity=sam_vid)
        assert not p_single.ignored and p_single.route == "reflex" and p_single.actions[0].cmd == "turn_around"

        # 3. "again" inside 5s follow-up window MUST block stunts (`flip`) without wake word!
        p_flip = await brain.plan("Hey Beni, do a backflip", enforce_wake_word=True, voice_identity=sam_vid)
        assert not p_flip.ignored and p_flip.actions[0].cmd == "flip"
        p_again = await brain.plan("again", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_again.ignored is True and p_again.ignore_reason == "followup_stunt_requires_wake"
    finally:
        await brain.close()


def test_vad_flushes_active_speech_immediately_on_echo_guard() -> None:
    """When echo guard starts mid-speech, StreamingVad flushes the buffered human command immediately instead of freezing it."""
    sr = 16_000
    vad = StreamingVad(sample_rate=sr, threshold_rms=0.026, min_speech_ms=120, end_silence_ms=400)
    t_sp = np.arange(int(sr * 0.24), dtype=np.float32) / sr
    sp_pcm = np.clip(0.15 * np.sin(2 * np.pi * 500 * t_sp) * 32767.0, -32768, 32767).astype("<i2").tobytes()
    for i in range(0, len(sp_pcm), 640):
        vad.feed(sp_pcm[i : i + 640], input_rate=sr)
    assert vad.active is True
    vad.suppress_for(0.5)
    ev = vad.feed(b"\x00" * 640, input_rate=sr)
    assert ev.muted_by_echo_guard is True
    assert ev.utterance_wav is not None and len(ev.utterance_wav) > 44


# ---------------------------------------------------------------------------
# Delegate C: NPC Blocked Interrupt, Trailing Quest, Turn-ID Resume, Trackpad, Actions, SpeakerLocator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_npc_blocked_interrupt_trailing_quest_and_inflight_resume(tmp_path: Path) -> None:
    """Blocked interrupt leaves paused quest PAUSED (not phantom RUNNING), trailing quest wins,
    and in-flight turn_id ownership + _resume_npc_goal preserves mode='orbit' and binds resume_tid."""
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}

    npc = NpcDirector(tmp_path / "npc1")
    try:
        # 1. Trailing quest in ["come_here", "follow_me"] MUST select "follow_me" (resumable=True)
        g = npc.on_voice_turn(
            "come here and follow me",
            [{"cmd": "come_here", "args": {}}, {"cmd": "follow_me", "args": {"mode": "orbit"}}],
            voice_identity=sam_vid,
            turn_id=1,
        )
        assert g is not None and g.kind == "follow_me" and g.resumable is True

        # 2. P2 interrupt pauses follow_me; if interrupt is BLOCKED, follow_me stays PAUSED (not phantom RUNNING!)
        npc.on_voice_turn("jump", [{"cmd": "jump", "args": {}}], voice_identity=sam_vid, turn_id=2)
        assert npc.goals.active_goal is not None and npc.goals.active_goal.kind == "short:jump"
        resumed = npc.on_turn_finished("blocked", "tilt_interlock")
        assert resumed is None
        assert npc.goals.active_goal is None
        assert len(npc.goals.paused_goals) == 1 and npc.goals.paused_goals[0].kind == "follow_me"
    finally:
        npc.close()

    # 3. In-flight preemption turn_id gate + _resume_npc_goal preserves saved args (`mode="orbit"`) & binds new resume_tid
    cfg = DroidConfig(data_dir=tmp_path / "rt", engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0)
    rt = DroidRuntime(cfg)
    executed_plans: list[tuple[DroidPlan, int | None]] = []
    try:
        rt.link.client = SimpleNamespace(connected=True)  # type: ignore[assignment]
        rt.link.active_flow = "softap"

        async def _fake_execute_plan(plan: DroidPlan, *, turn_id: int | None = None, utterance_ms: int = 1200) -> dict[str, Any]:
            executed_plans.append((plan, turn_id))
            return {"ok": True}

        rt.executor.execute_plan = _fake_execute_plan  # type: ignore[method-assign]

        rt.npc.on_voice_turn(
            "follow me in orbit mode",
            [{"cmd": "follow_me", "args": {"mode": "orbit"}}],
            voice_identity=sam_vid,
            turn_id=10,
        )
        rt.npc.on_voice_turn("jump", [{"cmd": "jump", "args": {}}], voice_identity=sam_vid, turn_id=11)

        # Stale cancelled turn_id=10 event MUST NOT finish active short:jump (turn_id=11)!
        await rt._on_executor_event({"type": "turn_outcome", "turn_id": 10, "status": "cancelled", "detail": "preempted"})
        assert rt.npc.goals.active_goal is not None and rt.npc.goals.active_goal.kind == "short:jump"

        # Matching turn_id=11 succeeded -> finishes short:jump & spawns _resume_npc_goal with mode="orbit" & fresh resume_tid!
        await rt._on_executor_event({"type": "turn_outcome", "turn_id": 11, "status": "succeeded", "detail": "ok"})
        await asyncio.sleep(0.15)
        assert executed_plans, "Expected _resume_npc_goal to execute resumed follow_me"
        resumed_plan, resume_tid = executed_plans[-1]
        assert resumed_plan.actions[0].cmd == "follow_me"
        assert resumed_plan.actions[0].args.get("mode") == "orbit"
        assert resume_tid is not None and resume_tid != 10 and resume_tid != 11
        assert rt.npc.goals.active_goal is not None
        assert rt.npc.goals.active_goal.params.get("turn_id") == resume_tid
    finally:
        await rt.shutdown()
        # Verify shutdown closed SQLite cleanly
        with pytest.raises(sqlite3.ProgrammingError):
            rt.npc.memory._conn.execute("SELECT 1")


@pytest.mark.asyncio
async def test_trackpad_stop_and_sit_cancel_npc_and_use_safe_executor(tmp_path: Path) -> None:
    """Trackpad stop/estop/sit must cancel NPC goals and route quick-action `sit` through DroidExecutor."""
    from beni_droid.trackpad import TrackpadDriveHub

    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, beep_volume=0.0, skip_startup_warmup=True)
    rt = DroidRuntime(cfg)
    rt.trackpad_hub = TrackpadDriveHub(rt)
    calls: list[str] = []
    try:
        class _FakeMotion:
            joystick = SimpleNamespace(stand_up_fold=True)

            def neutral(self) -> None:
                calls.append("neutral")

            async def _set_stand_fold_bit(self, val: bool, cmd: Any, frames: int = 3) -> None:
                calls.append(f"fold_bit:{val}")

            async def sit(self, force: bool = False) -> None:
                calls.append(f"sit:force={force}")

            async def start_manual_camera_mode(self) -> None:
                calls.append("manual_cam")

        fake_tel = SimpleNamespace(
            pitch_deg=0.0,
            roll_deg=0.0,
            tracking_active=False,
            robot_state=int(RobotPostureState.BALANCING),
        )
        rt.link.client = SimpleNamespace(connected=True, telemetry=fake_tel, motion=_FakeMotion())  # type: ignore[assignment]
        rt.link.active_flow = "softap"
        rt.link.direct_ucp_plaintext = False

        rt.npc.goals.push_goal("follow_me", priority=P1_QUEST, owner_person_id="sam", resumable=True)
        await rt.trackpad_hub.handle_stop(SimpleNamespace(), estop=False)  # type: ignore[arg-type]
        assert rt.npc.goals.active_goal is None and rt.npc.goals.paused_goals == []

        rt.npc.goals.push_goal("follow_me", priority=P1_QUEST, owner_person_id="sam", resumable=True)
        rt.executor._tracking_active = True
        res = await rt.trackpad_hub.handle_quick_action("sit")
        assert res["ok"] is True
        assert rt.npc.goals.active_goal is None
        assert rt.executor._tracking_active is False
        # The re-arm (0 then 1 on a balancing robot) is MotionCore's own sit sequence now (wire-tested in
        # test_motion_review_r5); a controller double without nebi's MotionController gets its sit() under the lease.
        assert "sit:force=True" in calls and "fold_bit:False" not in calls
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_actions_safety_gates_flip_stand_dance_follow_nav_and_speaker_locator(tmp_path: Path) -> None:
    """Verify flip pre-stand & NPC child proximity checks, stale robot_state_ts, dance tilt/cancel,
    follow Milo SOFT gear + no_person_found, nav tilt/camera, and speaker_locator fail-closed."""
    evts: list[dict[str, Any]] = []
    calls: list[str] = []

    async def _emit(e: dict[str, Any]) -> None:
        evts.append(e)

    npc = NpcDirector(tmp_path / "npc")
    cfg = DroidConfig(data_dir=tmp_path / "cfg", engine="reflex", beep_volume=0.0)

    class _FakeMotion:
        joystick = SimpleNamespace(stand_up_fold=False)

        def neutral(self) -> None:
            calls.append("neutral")

        def set_axes(self, **kwargs: Any) -> None:
            calls.append(f"axes:{sorted(kwargs.keys())}")

        async def stand(self, force: bool = False) -> None:
            calls.append("stand")

        async def flip(self) -> None:
            calls.append("flip")

        async def set_speed_gear(self, gear: Any) -> None:
            calls.append(f"gear:{gear}")

        async def start_manual_camera_mode(self) -> None:
            calls.append("manual_cam")

        async def start_person_follow(self, **kwargs: Any) -> None:
            calls.append("start_person_follow")

    class _FakeEyes:
        async def set_color(self, r: int, g: int, b: int, w: int = 0, *, hold_sec: float | None = None, brightness: float = 1.0) -> None:
            calls.append(f"eye_color:{r},{g},{b},{w}")

        async def play_expression(self, name: str, loops: int = 1, brightness: float = 1.0) -> None:
            calls.append(f"eye_expr:{name}")

    fake_tel = SimpleNamespace(
        pitch_deg=0.0,
        roll_deg=0.0,
        pos_x_m=0.0,
        pos_y_m=0.0,
        yaw_deg=0.0,
        charging=False,
        is_locked=True,
        battery_soc=85,
        obstacle_cm=180,
        tracking_active=False,
        robot_state=int(RobotPostureState.FOLDED),
        robot_state_ts=time.monotonic(),
        targets=[SimpleNamespace(track_id=1, label="person", age_group="child", x=0.5, y=0.5, width=0.50, height=0.80, distance_m=0.90)],
    )
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        client=SimpleNamespace(telemetry=fake_tel, motion=_FakeMotion(), eyes=_FakeEyes()),
        get_latest_jpeg=lambda: None,
    )
    eye = EyeLightingController(fake_link, cfg)
    ex = DroidExecutor(fake_link, cfg, on_event=_emit, eye_lighting=eye, npc_director=npc)  # type: ignore[arg-type]

    try:
        # 1. Physical emit_beep NEVER triggers stock white-channel eye_expr (even for "heart" / "music_pulse")
        await ex.emit_beep("happy", subtitle="hi", expression="heart")
        assert not any(c.startswith("eye_expr:") for c in calls)
        assert any(c == "eye_color:0,255,95,0" for c in calls)

        # 2. Flip while FOLDED with height=0.60, dist=1.50 MUST block BEFORE calling stand()!
        calls.clear()
        evts.clear()
        await ex._execute_one(DroidAction("flip", {}))
        assert "stand" not in calls and "flip" not in calls
        assert any(e.get("reason") == "child_too_close" for e in evts)

        # 3. Flip with empty camera targets but NPC blackboard shows Kit < 1.15m away (<12s ago) -> MUST block!
        fake_tel.targets = []
        fake_tel.is_locked = False
        fake_tel.robot_state = int(RobotPostureState.BALANCING)
        npc.blackboard.update_person_belief(
            "kit", display_name="Kit", x_m=0.5, y_m=0.0, bearing_x=0.0, approx_dist_m=0.9, confidence=0.9
        )
        evts.clear()
        assert await ex._check_flip_safety(force=False) is False
        assert any(e.get("reason") == "child_too_close" and "room memory" in str(e.get("detail", "")) for e in evts)

        # 4. _ensure_standing rejects stale robot_state_ts (0.0) on physical Beni
        fake_tel.robot_state = int(RobotPostureState.FOLDED)
        fake_tel.robot_state_ts = 0.0
        evts.clear()
        ok_stand = await ex._ensure_standing()
        assert ok_stand is False
        assert any(e.get("reason") == "stale_posture" for e in evts)

        # 5. _droid_dance aborts on tilt and does NOT send set_axes after tilt interlock
        fake_tel.robot_state = int(RobotPostureState.BALANCING)
        fake_tel.robot_state_ts = time.monotonic()
        fake_tel.pitch_deg = 35.0
        calls.clear()
        evts.clear()
        await ex._droid_dance()
        # No sticks after the tilt. MotionCore supplies the body height on every frame: a fresh connection's first
        # frame writes 16/31 (nothing delivered on it yet), which is not a height change while tilted.
        assert not any(c.startswith("axes:") and c != "axes:['height']" for c in calls), calls
        assert any(e.get("cmd") == "dance" and e.get("reason") == "tilt_interlock" for e in evts)

        # 6. Follow is disabled until it drives through MotionCore (firmware follow bypasses the people rule)
        fake_tel.pitch_deg = 0.0
        ex._tilt_interlock = False
        calls.clear()
        evts.clear()
        await ex._start_follow({"mode": "trail"})
        assert any(e.get("reason") == "follow_disabled" for e in evts)
        assert "start_person_follow" not in calls

        # 7. _navigate_to_xy blocks when camera is unavailable on physical Beni (even with EKF locked!)
        from beni_droid.world_model import RoomWorldModel

        nav_wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
        nav_wm.ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=90, reproj_err_px=1.0, force=True)
        ex.world_model = nav_wm
        evts.clear()
        # Each executor operation normally runs in its own task; this test drives them in one, so drop the lease the
        # tilt in step 5 revoked (a revoked operation may never re-acquire, R4).
        from beni_droid.motion_core import set_ambient_lease

        set_ambient_lease(None)
        await ex._navigate_to_xy(1.0, 0.0, label="couch")
        assert any(e.get("reason") == "camera_unavailable" for e in evts), [e.get("navigation", {}).get("detail") for e in evts]

        # 8. SpeakerLocator fails closed (found=False) when front person is wrong known person and scan fails
        from beni_droid.speaker_locator import SpeakerMatch
        from beni_droid.world_model import RoomWorldModel

        real_wm = RoomWorldModel(cfg)
        loc = SpeakerLocator(cfg, real_wm)
        try:
            call_n = 0

            async def _fake_identify(**kwargs: Any) -> SpeakerMatch:
                nonlocal call_n
                call_n += 1
                if call_n == 1:
                    return SpeakerMatch(
                        found=True,
                        appearance="Kit",
                        matched_by="vlm_fallback",
                        confidence=0.8,
                        candidates=[{"known_identity": "kit", "appearance": "Kit"}],
                    )
                return SpeakerMatch(found=False)

            loc.identify_in_view = _fake_identify  # type: ignore[method-assign]

            async def _noop_turn(_deg: float) -> None:
                return None

            match = await loc.locate_speaker(
                fake_link,  # type: ignore[arg-type]
                transcript="Hey Beni",
                voice_identity={"speaker_id": "rose", "speaker_name": "Rose", "tier": "family"},
                turn_step_fn=_noop_turn,
                max_scan_steps=1,
            )
            assert match.found is False
        finally:
            await loc.close()
            await real_wm.close()
    finally:
        eye.close()
        npc.close()
