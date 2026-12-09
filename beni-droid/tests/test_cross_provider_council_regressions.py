"""Behavior regression tests for every Cross-Provider Council Round 1 P0/P1 fix."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from beni_droid.actions import DroidExecutor
from beni_droid.app import DroidRuntime, create_app
from beni_droid.brain import DroidAction, DroidBrain, DroidPlan, SttResult
from beni_droid.config import DroidConfig
from beni_droid.household import canonical_person_id
from beni_droid.npc_brain import NpcDirector
from beni_droid.room_tags import infer_room_from_scan_tag
from beni_droid.vad import StreamingVad, pcm16_to_wav
from beni_droid.voice_identity import OwnerVoiceVerifier
from beni_droid.world_model import RoomWorldModel


@pytest.mark.asyncio
async def test_voice_go_to_cancellation_resets_nav_state_active(tmp_path: Path) -> None:
    """P1-1: Cancelling a voice `go_to` (bypassing start_map_navigation) MUST reset nav_state['active'] = False."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    wm.apply_6dof_pnp_localization(
        {"localized": True, "room": "living room", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0, "inliers": 90, "reproj_err_px": 1.2, "confidence": 0.9},
        force_pose=True,
    )
    fake_motion = SimpleNamespace(neutral=lambda: None, set_axes=lambda **kw: None)
    fake_tel = SimpleNamespace(
        robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0,
        obstacle_cm=0.0, velocity_mps=0.0, battery_soc=90, tracking_active=False,
    )
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(motion=fake_motion, telemetry=fake_tel),
        get_latest_jpeg=lambda: None,
    )
    ex = DroidExecutor(fake_link, cfg, world_model=wm)
    ex.config.visual_obstacle_guard = False

    task = asyncio.create_task(
        ex._navigate_to_xy(2.0, 0.0, label="Kitchen", auto_stand=False)
    )
    await asyncio.sleep(0.08)
    assert ex.navigation_status()["active"] is True

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    st = ex.navigation_status()
    assert st["active"] is False
    assert st["status"] == "cancelled"
    assert ex.navigator.is_pivoting is False


@pytest.mark.asyncio
async def test_stop_cancels_quick_verify_person_and_exclusive_motion(tmp_path: Path) -> None:
    """P1-2: quick_verify_person runs under `_active_task` / `_exec_lock` so STOP cancels it immediately."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    npc = NpcDirector(tmp_path)
    npc.blackboard.update_person_belief("sam", room="living room", x_m=0.0, y_m=2.0, world_bearing_deg=90.0)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")

    started = asyncio.Event()
    cancelled_seen = False

    fake_motion = SimpleNamespace(neutral=lambda: None, set_axes=lambda **kw: None)
    fake_tel = SimpleNamespace(robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, obstacle_cm=0.0, targets=[], tracking_active=False)
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(motion=fake_motion, telemetry=fake_tel),
        get_latest_jpeg=lambda: None,
    )
    ex = DroidExecutor(fake_link, cfg, world_model=wm, npc_director=npc)

    async def _slow_turn(_deg: float) -> None:
        nonlocal cancelled_seen
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled_seen = True
            raise

    ex._drive_turn = _slow_turn  # type: ignore[method-assign]
    verify_task = asyncio.create_task(ex.quick_verify_person("sam"))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert ex.busy is True

    await ex.preempt_stop(estop=False, beep=False)
    res = await asyncio.wait_for(verify_task, timeout=1.0)
    assert cancelled_seen is True
    assert res.get("cancelled") is True
    assert ex.busy is False
    npc.close()


@pytest.mark.asyncio
async def test_unlocalized_physical_pose_blocks_nav_and_save_place_and_pickup_invalidates_ekf(tmp_path: Path) -> None:
    """P1-3 + EKF pickup/disconnect invalidation: never drive or save places from unlocalized (0,0,0) on physical Beni."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    fake_motion = SimpleNamespace(neutral=lambda: None, set_axes=lambda **kw: None)
    fake_tel = SimpleNamespace(robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0, obstacle_cm=0.0, velocity_mps=0.0, tracking_active=False)
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(motion=fake_motion, telemetry=fake_tel),
        get_latest_jpeg=lambda: None,
    )
    ex = DroidExecutor(fake_link, cfg, world_model=wm)

    # Uninitialized EKF on physical Beni -> save_current_place refuses & navigate_to_xy blocks cleanly
    save_res = ex.save_current_place("desk")
    assert save_res["ok"] is False
    assert "desk" not in ex.places

    await ex._navigate_to_xy(1.5, 0.5, label="Kitchen", auto_stand=False)
    assert ex.navigation_status()["status"] == "blocked"
    assert ex.navigation_status()["active"] is False

    # Initialize EKF -> pickup MUST invalidate EKF so stale pose cannot be trusted!
    wm.apply_6dof_pnp_localization(
        {"localized": True, "room": "living room", "x_m": 1.0, "y_m": 2.0, "yaw_deg": 45.0, "inliers": 80, "reproj_err_px": 1.1, "confidence": 0.9},
        force_pose=True,
    )
    assert wm.ekf.initialized is True
    wm.ekf.inflate_for_pickup()
    assert wm.ekf.initialized is False
    assert ex.save_current_place("desk")["ok"] is False


def test_operator_disconnect_mic_off_stop_invalidation_and_token_gate(tmp_path: Path) -> None:
    """Operator controls: Disconnect pauses auto-hunt & invalidates EKF; Mic Off stays muted; STOP supersedes in-flight STT; BENI_API_TOKEN gates /api/*."""
    # 1. Operator intent & survey cloud policy
    cfg = DroidConfig(
        data_dir=tmp_path / "d1",
        start_simulator=False,
        auto_hunt=True,
        auto_enable_robot_mic=True,
        allow_cloud_vlm_fallback=False,
        allow_cloud_llm_fallback=False,
        engine="hybrid",
        openai_api_key="sk-fake",
        skip_startup_warmup=True,
    )
    app = create_app(cfg)
    rt: DroidRuntime = app.state.runtime
    with TestClient(app) as client:
        # audio_cleanup_enabled is exposed in settings summary
        st = client.get("/api/state").json()
        assert "audio_cleanup_enabled" in st["settings"]
        assert st["settings"]["allow_cloud_llm_fallback"] is False

        # Disconnect sets _user_disconnected and invalidates EKF
        rt.world_model.ekf.update_pnp(x_m=1.0, y_m=2.0, yaw_deg=0.0, inliers=80, reproj_err_px=1.0, force=True)
        assert rt.world_model.ekf.initialized is True
        r_disc = client.post("/api/disconnect")
        assert r_disc.status_code == 200
        assert rt._user_disconnected is True
        assert rt.world_model.ekf.initialized is False

        # Mic Off sets _user_mic_muted so watchdog will not re-enable it
        r_mic = client.post("/api/mic/robot", json={"enabled": False})
        assert r_mic.status_code == 200
        assert rt._user_mic_muted is True

        # STOP bumps utterance_seq so in-flight STT/planning turns are superseded
        seq_before = rt._utterance_seq
        r_stop = client.post("/api/stop")
        assert r_stop.status_code == 200
        assert rt._last_executed_utterance_seq > seq_before
        assert rt._manual_drive_active is False

        # /api/survey/run cannot override server allow_cloud_vlm_fallback=False
        seen_allow_cloud: list[bool] = []

        async def _fake_analyze(_jpg: bytes, *, reason: str = "", allow_cloud_fallback: bool = False) -> dict:
            seen_allow_cloud.append(allow_cloud_fallback)
            return {"ok": True}

        rt.link.get_latest_jpeg = lambda: b"\xff\xd8\xff\xd9"  # type: ignore[method-assign]
        rt.link.client = SimpleNamespace(connected=True)  # type: ignore[assignment]
        rt.world_model.analyze_scene = _fake_analyze  # type: ignore[method-assign]
        r_surv = client.post("/api/survey/run", json={"allow_cloud_fallback": True})
        assert r_surv.status_code == 200
        assert seen_allow_cloud == [False]

    # 2. Optional BENI_API_TOKEN access boundary
    cfg_tok = DroidConfig(
        data_dir=tmp_path / "d2",
        start_simulator=False,
        auto_hunt=False,
        api_token="secret-beni-123",
        skip_startup_warmup=True,
    )
    app_tok = create_app(cfg_tok)
    with TestClient(app_tok) as client:
        assert client.get("/api/state").status_code == 401
        assert client.get("/api/state", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/api/state", headers={"Authorization": "Bearer secret-beni-123"}).status_code == 200
        assert client.get("/api/state?token=secret-beni-123").status_code == 200


@pytest.mark.asyncio
async def test_voice_hardening_centroid_frozen_npc_ghost_filter_and_throttling(tmp_path: Path) -> None:
    """P1-2/P1-3/P1-4/P1-5: Frozen WeSpeaker centroids, strict 'other' wake, mid-clause ignore, NPC ghost rejection & DB throttling, VAD int ms."""
    # 1. Centroid adaptation is OFF by default so noisy robot mic cannot drift/poison speaker gallery
    v = OwnerVoiceVerifier(centroid_path=tmp_path / "missing.npy", data_dir=tmp_path)
    assert v.adapt_robot_mic_centroids is False

    # 2. Strict wake & mid-clause rejection + cloud LLM blocked when allow_cloud_llm_fallback=False
    cfg = DroidConfig(
        data_dir=tmp_path,
        engine="hybrid",
        wake_word_enabled=True,
        openai_api_key="sk-fake",
        groq_api_key="gsk-fake",
        allow_cloud_llm_fallback=False,
        skip_startup_warmup=True,
    )
    brain = DroidBrain(cfg)
    other_vid = {"tier": "other", "identity": "other", "speaker_id": ""}
    sam_vid = {"tier": "owner_high", "identity": "sam", "speaker_id": "sam", "speaker_role": "owner"}
    try:
        # tier="other" rejects phonetic aliases
        assert (await brain.plan("Hey baby, come here", enforce_wake_word=True, voice_identity=other_vid)).ignored is True
        assert (await brain.plan("Then he jumped", enforce_wake_word=True, voice_identity=other_vid)).ignored is True
        # Mid-sentence mention of Benny is ignored even for Sam
        assert (await brain.plan("No, I don't think Benny can go on", enforce_wake_word=True, voice_identity=sam_vid)).ignored is True
        # Leading/trailing vocative still works, and hybrid with allow_cloud_llm_fallback=False never calls cloud
        fb = await brain.plan("Hey Beni, recite a haiku", enforce_wake_word=True, voice_identity=sam_vid)
        assert fb.route == "fallback"
    finally:
        await brain.close()

    # 3. Canonical household IDs & NPC Blackboard ghost filtering + SQLite write throttling
    assert canonical_person_id("empty string") is None
    assert canonical_person_id("pa t") == "pat"
    assert canonical_person_id("Sam") == "sam"

    npc = NpcDirector(tmp_path)
    try:
        assert npc.blackboard.update_person_belief("empty string", now=1000.0) is None
        b_pat = npc.blackboard.update_person_belief("pa t", room="living room", now=1000.0)
        assert b_pat is not None and b_pat.person_id == "pat"

        # Repeated identical updates within 10s must throttle SQLite upsert_person writes!
        upserts: list[str] = []
        orig_upsert = npc.memory.upsert_person

        def _counting_upsert(pid: str, **kw):
            upserts.append(pid)
            return orig_upsert(pid, **kw)

        npc.memory.upsert_person = _counting_upsert  # type: ignore[method-assign]
        for k in range(20):
            npc.blackboard.update_person_belief("pat", room="living room", x_m=1.0, y_m=1.0, now=1000.5 + k * 0.15)
        assert len(upserts) == 0  # throttled while unchanged within 10s!
        npc.blackboard.update_person_belief("pat", room="living room", x_m=1.0, y_m=1.0, now=1011.0)
        assert len(upserts) == 1  # persisted after 10s!
    finally:
        npc.close()

    # 4. VAD echo-guard flush returns int utterance_ms
    vad = StreamingVad(sample_rate=16000, min_speech_ms=100)
    t = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
    loud = (np.sin(2 * math.pi * 600.0 * t) * 0.35 * 32767.0).astype("<i2").tobytes()
    for i in range(0, len(loud), 640):
        vad.feed(loud[i : i + 640], input_rate=16000)
    vad.suppress_for(1.0)
    evt = vad.feed(loud[:640], input_rate=16000)
    assert isinstance(evt.utterance_ms, int)

    # 5. Pure room_tags module imports with zero OpenCV/Torch dependencies
    assert infer_room_from_scan_tag("mv_walk_straight_into_kitchen_2_end", 3.9, 6.3) == "kitchen"


@pytest.mark.asyncio
async def test_stt_transport_errors_recorded_in_monitor(tmp_path: Path) -> None:
    """P1-5: process_audio_utterance records STT transport errors into UtteranceHealthMonitor."""
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", skip_startup_warmup=True)
    rt = DroidRuntime(cfg)
    try:
        rt.brain.transcribe_detailed = AsyncMock(  # type: ignore[method-assign]
            return_value=SttResult(text="", ms=25.0, provider="local_lan", rejected_reason="local_stt_unreachable")
        )
        t = np.linspace(0, 0.2, 3200, endpoint=False, dtype=np.float32)
        wav = pcm16_to_wav((np.sin(2 * math.pi * 440.0 * t) * 0.2 * 32767.0).astype("<i2").tobytes(), 16000)
        res = await rt.process_audio_utterance(wav, source="robot_mic", utterance_ms=200)
        assert res["ignored"] is True
        snap = rt.monitor.snapshot()
        assert snap["stt_errors_consec"] >= 1
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_round2_outer_cancel_stop_during_beep_mic_lock_vloc_gen_and_trackpad_estop(tmp_path: Path) -> None:
    """Covers every Cross-Provider Council Round 2 P1 race:
    1. Outer caller cancellation of `run_exclusive_motion` re-raises (never hangs shutdown).
    2. STOP during `execute_plan` ack beep prevents `_active_task` from launching.
    3. `set_robot_mic_listening(False)` waits for in-flight `start()` and stops intercom cleanly.
    4. Pre-pickup VLoc reply is rejected by `PoseEKF.generation` fence.
    5. Trackpad WS `estop` preempts an in-flight `act:turn_around` on the SAME WebSocket.
    6. `?token=` on `/live` sets `beni_token` cookie authenticating `/api/state` + `/ws/droid` + `/ws/trackpad`.
    """
    from beni_droid.robot_link import DroidRobotLink

    cfg = DroidConfig(data_dir=tmp_path / "r2", engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    fake_motion = SimpleNamespace(
        neutral=lambda: None,
        set_axes=lambda **kw: None,
        emergency_stop=AsyncMock(),
        start_manual_camera_mode=AsyncMock(),
    )
    fake_tel = SimpleNamespace(
        robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0,
        obstacle_cm=0.0, velocity_mps=0.0, battery_soc=90, tracking_active=False, targets=[],
    )
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(motion=fake_motion, telemetry=fake_tel),
        get_latest_jpeg=lambda: None,
    )
    ex = DroidExecutor(fake_link, cfg)

    # 1. Outer caller cancellation re-raises CancelledError & cancels inner motion
    inner_started = asyncio.Event()
    inner_cancelled = False

    async def _long_motion() -> dict:
        nonlocal inner_cancelled
        inner_started.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            inner_cancelled = True
            raise
        return {"ok": True}

    outer = asyncio.create_task(ex.run_exclusive_motion("test:outer", _long_motion))
    await asyncio.wait_for(inner_started.wait(), timeout=1.0)
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(outer, timeout=1.0)
    assert inner_cancelled is True

    # 2. STOP during ack beep fences execute_plan so _active_task is NEVER created
    beep_entered = asyncio.Event()
    release_beep = asyncio.Event()

    async def _slow_beep(style: str, **kw):
        beep_entered.set()
        await release_beep.wait()
        return SimpleNamespace(synth_ms=1.0)

    ex.emit_beep = _slow_beep  # type: ignore[method-assign]
    plan = DroidPlan(
        transcript="jump",
        mood="excited",
        beep_style="excited",
        expression="happy",
        subtitle="Jump!",
        actions=[DroidAction("jump", {})],
        route="reflex",
    )
    exec_task = asyncio.create_task(ex.execute_plan(plan))
    await asyncio.wait_for(beep_entered.wait(), timeout=1.0)
    await ex.preempt_stop(estop=False, beep=False)
    release_beep.set()
    res_exec = await asyncio.wait_for(exec_task, timeout=1.0)
    assert res_exec.get("cancelled") is True
    assert ex._active_task is None

    # 3. Mic Off while START is in flight serializes under _mic_lock and stops hardware intercom
    link = DroidRobotLink()
    start_entered = asyncio.Event()
    release_start = asyncio.Event()
    ic_state = {"active": False, "stop_calls": 0}

    class _FakeIntercom:
        speaker = SimpleNamespace(adopt_session=lambda: None, release_session=lambda: False)

        @property
        def active(self) -> bool:
            return ic_state["active"]

        def add_pcm_listener(self, _cb):
            return lambda: None

        def status(self) -> dict:
            return {"active": ic_state["active"]}

        async def start(self, timeout: float = 2.5) -> None:
            start_entered.set()
            await release_start.wait()
            ic_state["active"] = True

        async def stop(self, timeout: float = 2.0) -> None:
            ic_state["stop_calls"] += 1
            ic_state["active"] = False

    link.client = SimpleNamespace(connected=True, intercom=_FakeIntercom())  # type: ignore[assignment]
    t_on = asyncio.create_task(link.set_robot_mic_listening(True))
    await asyncio.wait_for(start_entered.wait(), timeout=1.0)
    t_off = asyncio.create_task(link.set_robot_mic_listening(False))
    await asyncio.sleep(0.02)
    release_start.set()
    await asyncio.gather(t_on, t_off)
    assert ic_state["active"] is False
    assert ic_state["stop_calls"] == 1
    assert link.robot_mic_listening is False

    # 4. Pre-pickup VLoc reply rejected by PoseEKF.generation fence
    cfg_vloc = DroidConfig(
        data_dir=tmp_path / "vloc",
        engine="reflex",
        prefer_local_vloc=True,
        local_vloc_urls=("http://127.0.0.1:9999",),
        skip_startup_warmup=True,
    )
    rt_v = DroidRuntime(cfg_vloc)
    try:
        vloc_entered = asyncio.Event()
        release_vloc = asyncio.Event()

        class _FakeVlocHttp:
            is_closed = False

            async def post(self, _url: str, **_kw):
                vloc_entered.set()
                await release_vloc.wait()
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "localized": True, "room": "living room",
                        "x_m": 1.0, "y_m": 2.0, "z_m": 0.24, "yaw_deg": 10.0,
                        "inliers": 90, "reproj_err_px": 1.1, "confidence": 0.9,
                    },
                )

            async def aclose(self) -> None:
                pass

        rt_v._vloc_http = _FakeVlocHttp()  # type: ignore[assignment]
        vloc_task = asyncio.create_task(rt_v.run_6dof_vloc(jpeg_bytes=b"\xff\xd8\xff\xd9", reason="periodic", force_pose=True))
        await asyncio.wait_for(vloc_entered.wait(), timeout=1.0)
        rt_v.world_model.ekf.inflate_for_pickup()
        release_vloc.set()
        v_res = await asyncio.wait_for(vloc_task, timeout=1.0)
        assert v_res["localized"] is False
        assert v_res["ekf"]["reason"] == "stale_pose_generation"
        assert rt_v.world_model.ekf.initialized is False
    finally:
        await rt_v.shutdown()

    # 5. Trackpad WS E-STOP preempts in-flight `act:turn_around` on the SAME WebSocket + cookie token auth works end-to-end
    import threading

    cfg_tok = DroidConfig(
        data_dir=tmp_path / "tok",
        start_simulator=False,
        auto_hunt=False,
        api_token="tok-r2-xyz",
        skip_startup_warmup=True,
    )
    app_tok = create_app(cfg_tok)
    rt_tok: DroidRuntime = app_tok.state.runtime
    turn_started = threading.Event()
    turn_cancelled = False

    async def _slow_trackpad_turn(_deg: float) -> None:
        nonlocal turn_cancelled
        turn_started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            turn_cancelled = True
            raise

    rt_tok.link.client = SimpleNamespace(
        motion=fake_motion,
        telemetry=fake_tel,
        connected=True,
        host="192.168.7.1",
        md_ts_active=False,
        intercom=SimpleNamespace(status=lambda: {"active": False}),
        video=SimpleNamespace(fps=0.0),
    )  # type: ignore[assignment]
    rt_tok.link.active_flow = "lan_sta"
    rt_tok.link.telemetry_summary = lambda: {"connected": True, "posture": "BALANCING", "battery_soc": 90}  # type: ignore[method-assign]
    rt_tok.executor._drive_turn = _slow_trackpad_turn  # type: ignore[method-assign]
    with TestClient(app_tok) as client:
        # Opening /live?token=... sets beni_token cookie -> /api/state & WebSockets succeed!
        r_page = client.get("/live?token=tok-r2-xyz")
        assert r_page.status_code == 200
        assert client.cookies.get("beni_token") == "tok-r2-xyz"
        assert client.get("/api/state").status_code == 200
        with client.websocket_connect("/ws/droid") as ws_d:
            hello = ws_d.receive_json()
            assert hello["type"] == "hello"
        with client.websocket_connect("/ws/trackpad?role=browser") as ws_tp:
            _ = ws_tp.receive_json()  # initial state
            ws_tp.send_json({"t": "act", "action": "turn_around"})
            assert turn_started.wait(timeout=1.5)
            ws_tp.send_json({"t": "estop"})
            # Must receive stopped immediately (NOT blocked for 5s behind turn_around!)
            got_stopped = False
            for _ in range(10):
                msg = ws_tp.receive_json()
                if msg.get("t") == "stopped":
                    got_stopped = True
                    break
            assert got_stopped is True
    assert turn_cancelled is True


@pytest.mark.asyncio
async def test_round3_concurrent_act_estop_queued_plan_stop_and_watchdog_mic_off(tmp_path: Path) -> None:
    """Covers every Cross-Provider Council Round 3 P1 race:
    1. Second `run_exclusive_motion` stalled in `preempt_stop` + E-STOP -> second motion NEVER starts.
    2. Second `execute_plan` queued behind `_exec_lock` while STOP fires -> queued plan NEVER starts.
    3. Scheduled mic watchdog re-checks `should_enable` inside `_mic_lock` -> Mic Off stays OFF.
    """
    from beni_droid.robot_link import DroidRobotLink

    cfg = DroidConfig(data_dir=tmp_path / "r3", engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    cam_entered = asyncio.Event()
    release_cam = asyncio.Event()

    async def _slow_cam_mode() -> None:
        cam_entered.set()
        await release_cam.wait()

    fake_motion = SimpleNamespace(
        neutral=lambda: None,
        set_axes=lambda **kw: None,
        emergency_stop=AsyncMock(),
        start_manual_camera_mode=_slow_cam_mode,
    )
    fake_tel = SimpleNamespace(
        robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0,
        obstacle_cm=0.0, velocity_mps=0.0, battery_soc=90, tracking_active=False, targets=[],
    )
    fake_link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        simulator=None,
        client=SimpleNamespace(motion=fake_motion, telemetry=fake_tel),
        get_latest_jpeg=lambda: None,
    )
    ex = DroidExecutor(fake_link, cfg)

    # 1. Second run_exclusive_motion stalled inside preempt_stop -> E-STOP fires -> second motion NEVER starts!
    started1 = asyncio.Event()
    calls: list[str] = []

    async def _m1() -> dict:
        calls.append("start1")
        started1.set()
        await asyncio.sleep(5.0)
        return {"ok": True}

    async def _m2() -> dict:
        calls.append("start2")
        return {"ok": True}

    t1 = asyncio.create_task(ex.run_exclusive_motion("act1", _m1))
    await asyncio.wait_for(started1.wait(), timeout=1.0)
    t2 = asyncio.create_task(ex.run_exclusive_motion("act2", _m2))
    await asyncio.wait_for(cam_entered.wait(), timeout=1.0)
    # E-STOP fires while act2 is waiting inside preempt_stop's start_manual_camera_mode!
    estop_task = asyncio.create_task(ex.preempt_stop(estop=True, beep=False))
    await asyncio.sleep(0.02)
    release_cam.set()
    r1, r2, _ = await asyncio.gather(t1, t2, estop_task)
    assert r1.get("cancelled") is True
    assert r2.get("cancelled") is True
    assert calls == ["start1"]  # start2 NEVER ran!

    # 2. Queued second execute_plan waiting on _exec_lock while STOP fires -> NEVER starts!
    fake_motion.start_manual_camera_mode = AsyncMock()
    beep_entered = asyncio.Event()
    release_beep = asyncio.Event()

    async def _slow_beep(style: str, **kw):
        beep_entered.set()
        await release_beep.wait()
        return SimpleNamespace(synth_ms=1.0)

    ex.emit_beep = _slow_beep  # type: ignore[method-assign]
    p1 = DroidPlan(transcript="jump", mood="excited", beep_style="excited", expression="happy", subtitle="J1", actions=[DroidAction("jump", {})], route="reflex")
    p2 = DroidPlan(transcript="jump", mood="excited", beep_style="excited", expression="happy", subtitle="J2", actions=[DroidAction("jump", {})], route="reflex")
    e1 = asyncio.create_task(ex.execute_plan(p1))
    await asyncio.wait_for(beep_entered.wait(), timeout=1.0)
    e2 = asyncio.create_task(ex.execute_plan(p2))  # queued waiting on _exec_lock!
    await asyncio.sleep(0.02)
    await ex.preempt_stop(estop=False, beep=False)
    release_beep.set()
    res1, res2 = await asyncio.gather(e1, e2)
    assert res1.get("cancelled") is True
    assert res2.get("cancelled") is True
    assert ex._active_task is None

    # 3. Scheduled mic watchdog aborted inside _mic_lock when operator muted mic!
    link = DroidRobotLink()
    muted = {"v": False}
    ic_starts = {"n": 0}

    class _FakeIc:
        active = False
        speaker = SimpleNamespace(adopt_session=lambda: None, release_session=lambda: False)

        def add_pcm_listener(self, _cb):
            return lambda: None

        def status(self) -> dict:
            return {"active": self.active}

        async def start(self, timeout: float = 2.5) -> None:
            ic_starts["n"] += 1
            self.active = True

        async def stop(self, timeout: float = 2.0) -> None:
            self.active = False

    link.client = SimpleNamespace(connected=True, intercom=_FakeIc())  # type: ignore[assignment]
    muted["v"] = True
    wd_res = await link.set_robot_mic_listening(True, should_enable=lambda: not muted["v"])
    assert wd_res["ok"] is False
    assert ic_starts["n"] == 0
    assert link.robot_mic_listening is False

    # 4. Round 4 CAS fix: overtaken internal preempt_stop MUST NOT clear winning C's _active_task!
    a_started = asyncio.Event()
    c_started = asyncio.Event()
    c_cancelled = False

    async def _mA() -> dict:
        a_started.set()
        await asyncio.sleep(5.0)
        return {"ok": True}

    async def _mB() -> dict:
        return {"ok": True}

    async def _mC() -> dict:
        nonlocal c_cancelled
        c_started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            c_cancelled = True
            raise
        return {"ok": True}

    tA = asyncio.create_task(ex.run_exclusive_motion("tapA", _mA))
    await asyncio.wait_for(a_started.wait(), timeout=1.0)
    tB = asyncio.create_task(ex.run_exclusive_motion("tapB", _mB))
    await asyncio.sleep(0)  # B cancels A and suspends inside preempt_stop drain
    tC = asyncio.create_task(ex.run_exclusive_motion("tapC", _mC))
    await asyncio.wait_for(c_started.wait(), timeout=1.0)
    await asyncio.sleep(0.02)  # let B's overtaken preempt_stop finish waking up!
    assert ex._active_task is not None and not ex._active_task.done()
    assert ex.busy is True
    await ex.preempt_stop(estop=False, beep=False)
    rA, rB, rC = await asyncio.gather(tA, tB, tC)
    assert c_cancelled is True
    assert rA.get("cancelled") is True
    assert rB.get("cancelled") is True
    assert rC.get("cancelled") is True



