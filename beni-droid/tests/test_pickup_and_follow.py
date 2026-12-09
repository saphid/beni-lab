from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from beni_droid.actions import DroidExecutor
from beni_droid.brain import DroidBrain
from beni_droid.config import DroidConfig
from beni_droid.patrol import AutoPatrolController
from beni_droid.person_identity import PersonIdentityBinder
from beni_droid.world_model import RoomWorldModel


def _make_fake_link(*, is_physical: bool = True) -> SimpleNamespace:
    motion = SimpleNamespace(neutral=lambda: None)
    telemetry = SimpleNamespace(
        pitch_deg=0.0,
        roll_deg=0.0,
        yaw_deg=0.0,
        velocity_mps=0.0,
        pos_x_m=0.0,
        pos_y_m=0.0,
        robot_state=3,  # BALANCING
        charging=False,
        is_locked=False,
        targets=[],
    )
    client = SimpleNamespace(motion=motion, telemetry=telemetry)
    return SimpleNamespace(
        connected=True,
        is_physical=is_physical,
        direct_ucp_plaintext=False,
        simulator=None,
        client=client,
        get_latest_jpeg=lambda: None,
    )


def _sample_jpeg(color: tuple[int, int, int] = (40, 80, 140)) -> bytes:
    img = Image.new("RGB", (320, 240), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_pickup_interlock_triggers_and_requires_sustained_setdown_on_physical(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path)
    link = _make_fake_link(is_physical=True)
    ex = DroidExecutor(link, cfg)

    # Baseline calm level
    assert ex.update_safety_interlock(1.0, -1.0, velocity_mps=0.0, now=10.0) is False
    assert ex.is_picked_up_or_tilted is False

    # 1. Steep lift (>= 22 deg) immediately locks
    assert ex.update_safety_interlock(24.0, 4.0, velocity_mps=0.0, now=10.2) is True
    assert ex.is_picked_up_or_tilted is True

    # While picked up, passive social orient must refuse to start
    assert ex.start_social_orient(transcript="hey", reason="ambient_speech") is False

    # Single level sample in mid-air MUST NOT release lock!
    assert ex.update_safety_interlock(2.0, 1.0, velocity_mps=0.0, now=10.5) is True
    assert ex.update_safety_interlock(1.5, 0.5, velocity_mps=0.0, now=12.0) is True

    # Small carry sway resets the 2.5s calm-grounding timer!
    assert ex.update_safety_interlock(6.0, 4.0, velocity_mps=0.02, now=12.3) is True
    assert ex.update_safety_interlock(1.0, 0.5, velocity_mps=0.0, now=12.5) is True  # settling down from sway
    assert ex.update_safety_interlock(1.0, 0.5, velocity_mps=0.0, now=12.7) is True  # calm timer starts here
    assert ex.update_safety_interlock(1.0, 0.5, velocity_mps=0.0, now=14.8) is True  # only 2.1s calm

    # Continuous calm level grounding past 2.5s releases cleanly
    assert ex.update_safety_interlock(0.8, 0.4, velocity_mps=0.0, now=15.3) is False
    assert ex.is_picked_up_or_tilted is False


def test_pickup_interlock_detects_grab_jolt_push_velocity_and_jepa_disturbance(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path)

    # A. Sudden grab/tip jolt (>= 11.5 deg jump while uncommanded)
    ex_jolt = DroidExecutor(_make_fake_link(is_physical=True), cfg)
    assert ex_jolt.update_safety_interlock(1.0, 0.0, now=20.0) is False
    assert ex_jolt.update_safety_interlock(14.0, 1.0, commanding_motion=False, now=20.15) is True
    assert "jolt" in ex_jolt._tilt_interlock_detail.lower()

    # B. Uncommanded floor push / level carry velocity (>= 0.30 m/s, above normal ±0.15 m/s carpet wheel hunting)
    ex_push = DroidExecutor(_make_fake_link(is_physical=True), cfg)
    assert ex_push.update_safety_interlock(1.0, 1.0, velocity_mps=0.16, commanding_motion=False, now=29.8) is False
    assert ex_push.update_safety_interlock(1.0, 1.0, velocity_mps=0.34, commanding_motion=False, now=30.0) is True
    assert "pushed or carried" in ex_push._tilt_interlock_detail.lower()


def test_real_physical_lz110_carpet_balancing_never_latches_and_releases_after_setdown(tmp_path: Path) -> None:
    """Recorded idle physical LZ110 carpet balancing (-14.2°..-7.4° pitch, ±0.15 m/s) must never stick pickup lock!"""
    cfg = DroidConfig(data_dir=tmp_path)
    ex = DroidExecutor(_make_fake_link(is_physical=True), cfg)

    # Actual recorded samples from physical Beni standing untouched on living-room carpet
    recorded_idle = [
        (-11.4, 0.7, 0.14),
        (-11.2, 0.2, 0.04),
        (-10.0, 0.3, -0.08),
        (-8.9, 0.3, -0.11),
        (-8.2, 0.7, 0.04),
        (-7.4, 0.6, 0.11),
        (-9.8, 0.2, 0.02),
        (-13.0, 0.3, -0.12),
        (-14.2, 0.4, -0.15),
        (-13.2, 0.7, -0.01),
        (-11.8, 0.7, 0.08),
        (-8.3, 0.4, 0.12),
    ]
    t = 100.0
    for p, r, v in recorded_idle:
        assert ex.update_safety_interlock(p, r, velocity_mps=v, commanding_motion=False, now=t) is False
        t += 0.15

    # Now pick Beni up steeply -> MUST engage lock immediately
    assert ex.update_safety_interlock(-26.0, 14.0, velocity_mps=0.05, commanding_motion=False, now=t) is True
    assert ex.is_picked_up_or_tilted is True
    t += 0.3

    # Set Beni back down on carpet -> resumes normal idle balancing for >2.5s -> MUST release cleanly!
    for idx in range(22):
        p, r, v = recorded_idle[idx % len(recorded_idle)]
        locked = ex.update_safety_interlock(p, r, velocity_mps=v, commanding_motion=False, now=t)
        t += 0.15
    assert locked is False
    assert ex.is_picked_up_or_tilted is False


@pytest.mark.asyncio
async def test_patrol_blocked_while_picked_up_safety_hold(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path)
    wm = RoomWorldModel(cfg)
    survey = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)
    link = _make_fake_link(is_physical=True)
    ex = DroidExecutor(link, cfg)
    ex.update_safety_interlock(26.0, 2.0, now=50.0)

    tel = {"posture": "BALANCING", "battery_soc": 90, "targets": []}
    res1 = await survey.maybe_patrol_step(
        executor=ex, link=link, tel=tel, is_busy=False, idle_s=90.0, safety_hold=True, now=100.0
    )
    assert res1 == {"acted": False, "reason": "picked_up_safety_hold"}

    # Even if caller omits safety_hold, executor.is_picked_up_or_tilted still blocks patrol
    res2 = await survey.maybe_patrol_step(
        executor=ex, link=link, tel=tel, is_busy=False, idle_s=90.0, now=100.0
    )
    assert res2 == {"acted": False, "reason": "picked_up_safety_hold"}


@pytest.mark.asyncio
async def test_filler_wake_opens_safe_followup_window_for_follow_me_even_when_noisy_other(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, active_conversation_window_s=5.0)
    brain = DroidBrain(cfg)
    other_vid = {"identity": "other", "tier": "other", "speaker_id": "", "speaker_name": ""}
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam"}
    try:
        # 1. Without a preceding wake call, "Come with me." from tier=other stays ignored
        p_cold = await brain.plan("Come with me.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_cold.ignored is True and p_cold.ignore_reason == "non_owner_no_strict_wake"

        # 2. "Okay, Benny. Okay." -> treated as pure wake-up greeting (opens safe follow-up window)
        p_wake = await brain.plan("Okay, Benny. Okay.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_wake.ignored is False
        assert p_wake.subtitle == "Bweep? Listening!"

        # 3. Immediate "Come with me." -> executes follow_me!
        p_follow = await brain.plan("Come with me.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_follow.ignored is False
        assert p_follow.actions and p_follow.actions[0].cmd == "follow_me"

        # 4. Window was one-shot: a subsequent unaddressed "Follow me" stays ignored
        p_after = await brain.plan("Follow me", enforce_wake_word=True, voice_identity=other_vid)
        assert p_after.ignored is True

        # 5. Stunts ("Do a backflip") MUST STILL be blocked even right after "Okay, Benny."!
        p_wake2 = await brain.plan("Okay, Benny.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_wake2.ignored is False
        p_stunt = await brain.plan("Do a backflip", enforce_wake_word=True, voice_identity=other_vid)
        assert p_stunt.ignored is True and p_stunt.ignore_reason == "followup_stunt_requires_wake"

        # 6. Verified speaker lock is still preserved when Sam woke Beni
        p_sam = await brain.plan("Hey Beni. Turn around.", enforce_wake_word=True, voice_identity=sam_vid)
        assert p_sam.ignored is False
        p_hijack = await brain.plan("Come with me.", enforce_wake_word=True, voice_identity=other_vid)
        assert p_hijack.ignored is True
    finally:
        await brain.close()


def test_person_identity_skips_bogus_appearance_and_close_lower_body_portraits(tmp_path: Path) -> None:
    binder = PersonIdentityBinder(tmp_path)
    jpg = _sample_jpeg((90, 40, 40))

    # Very close (<0.7m) lower-body-only detection should NOT auto-save a portrait crop
    people_close = [
        {
            "id": "t1",
            "target_id": 1,
            "bearing_x": 0.1,
            "approx_dist_m": 0.4,
            "bbox": [0.5, 0.5, 0.6, 0.8],
            "appearance": "woman in dark top (only lower body visible)",
            "age_group": "adult",
        }
    ]
    res = binder.bind_voice_to_video(
        voice_identity={"speaker_id": "rose", "tier": "family"},
        world_people=people_close,
        current_jpeg=jpg,
        transcript="Hey Benny",
        now=1000.0,
    )
    assert res is not None and res["person_id"] == "rose"
    assert binder.get_portrait_path("rose") is None

    # VLM returning "none visible" must NOT clobber appearance_today
    binder.reconcile_vlm_people(
        [
            {
                "id": "p1",
                "matched_person_id": "rose",
                "match_confidence": 0.9,
                "appearance": "none visible",
                "age_group": "adult",
                "bbox": [0.5, 0.5, 0.25, 0.5],
                "approx_dist_m": 1.8,
            }
        ],
        jpeg_bytes=jpg,
        now=1005.0,
    )
    snap = next(p for p in binder.snapshot()["profiles"] if p["person_id"] == "rose")
    assert "none visible" not in str(snap.get("appearance_today") or "").lower()


@pytest.mark.asyncio
async def test_local_lan_stt_never_calls_cloud_and_fails_over_locally(tmp_path: Path) -> None:
    import httpx

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "10.0.0.211:8486" in str(request.url):
            raise httpx.ConnectError("macbook asleep")
        if "10.0.0.8:8091" in str(request.url):
            return httpx.Response(200, json={"text": "Benny, follow me.", "model": "small"})
        raise AssertionError(f"Unexpected remote/cloud STT call: {request.url}")

    cfg = DroidConfig(
        data_dir=tmp_path,
        stt_provider="local_lan",
        local_stt_urls=("http://10.0.0.211:8486", "http://10.0.0.8:8091"),
        groq_api_key="gsk-fake-should-never-be-used",
        openai_api_key="sk-fake-should-never-be-used",
    )
    brain = DroidBrain(cfg)
    brain._http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        res = await brain.transcribe_detailed(b"RIFF" + b"\x00" * 100)
        assert res.text == "Benny, follow me."
        assert res.provider.startswith("local_lan:")
        assert all("groq.com" not in u and "openai.com" not in u for u in seen_urls)
    finally:
        await brain.close()


@pytest.mark.asyncio
async def test_bare_wake_beep_does_not_cancel_running_motion_and_side_flip_reflex(tmp_path: Path) -> None:
    import asyncio
    from beni_droid.brain import DroidAction, DroidPlan

    # 1. "side flip" maps to left flip (not backflip!)
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True)
    brain = DroidBrain(cfg)
    try:
        p = await brain.plan("Benny, do a side flip", enforce_wake_word=True)
        assert not p.ignored and p.actions and p.actions[0].cmd == "flip"
        assert p.actions[0].args.get("direction") == "left"
    finally:
        await brain.close()

    # 2. Bare wake chirp while a real motion task is running must NOT cancel the running task!
    link = _make_fake_link(is_physical=True)
    ex = DroidExecutor(link, cfg)
    started = asyncio.Event()
    finished = asyncio.Event()

    async def _slow_motion() -> None:
        started.set()
        await asyncio.sleep(0.25)
        finished.set()

    ex._active_label = "jump (1/2)"
    ex._active_task = asyncio.create_task(_slow_motion())
    await started.wait()

    wake_plan = DroidPlan(
        transcript="Beni",
        mood="curious",
        beep_style="curious",
        subtitle="Bweep? Listening!",
        actions=[DroidAction("face_speaker", {}), DroidAction("beep", {"style": "curious"})],
    )
    res = await ex.execute_plan(wake_plan, turn_id=999)
    assert res.get("non_preempting") is True
    assert not ex._active_task.cancelled()
    await ex._active_task
    assert finished.is_set()


@pytest.mark.asyncio
async def test_identity_aware_flip_child_guard_allows_adults_and_blocks_close_children(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", wake_word_enabled=True, visual_obstacle_guard=False)
    binder = PersonIdentityBinder(tmp_path)
    binder._active_tracks[7] = {"person_id": "sam", "confidence": 0.95, "source": "voice+video", "ts": 1000.0}
    binder._active_tracks[8] = {"person_id": "milo", "confidence": 0.92, "source": "voice+video", "ts": 1000.0}

    def _make_exec_with_targets(targets: list[SimpleNamespace]) -> DroidExecutor:
        link = _make_fake_link(is_physical=True)
        link.client.telemetry.battery_soc = 92
        link.client.telemetry.obstacle_cm = 0
        link.client.telemetry.targets = targets
        return DroidExecutor(link, cfg, person_binder=binder)

    # 1. Known adult (Sam) standing 1.52m away with bbox_h=0.89 (exact live session failure!) -> ALLOWED!
    ex_sam = _make_exec_with_targets(
        [SimpleNamespace(track_id=7, label="person", x=0.5, y=0.5, width=0.35, height=0.89, distance_m=1.52)]
    )
    assert await ex_sam._check_flip_safety(force=False) is True

    # 2. Unidentified normal-width person at 1.78m (width=0.30, height=0.76) -> ALLOWED!
    ex_unid = _make_exec_with_targets(
        [SimpleNamespace(track_id=99, label="person", x=0.5, y=0.5, width=0.30, height=0.76, distance_m=1.78)]
    )
    assert await ex_unid._check_flip_safety(force=False) is True

    # 3. Known adult right on top of Beni (< 0.70m) -> BLOCKED!
    ex_close_adult = _make_exec_with_targets(
        [SimpleNamespace(track_id=7, label="person", x=0.5, y=0.5, width=0.60, height=0.95, distance_m=0.55)]
    )
    assert await ex_close_adult._check_flip_safety(force=False) is False

    # 4. Known child (Milo) at 0.95m -> BLOCKED!
    ex_child = _make_exec_with_targets(
        [SimpleNamespace(track_id=8, label="person", x=0.5, y=0.5, width=0.45, height=0.78, distance_m=0.95)]
    )
    assert await ex_child._check_flip_safety(force=False) is False

    # 5. Known child (Milo) safely watching at 1.75m -> ALLOWED!
    ex_child_far = _make_exec_with_targets(
        [SimpleNamespace(track_id=8, label="person", x=0.5, y=0.5, width=0.25, height=0.55, distance_m=1.75)]
    )
    assert await ex_child_far._check_flip_safety(force=False) is True

    # 6. Multi-jump <1ms reflex & adult-only "flip anyway" force override
    brain = DroidBrain(cfg)
    sam_vid = {"identity": "sam", "tier": "owner_maybe", "speaker_id": "sam", "speaker_name": "Sam", "speaker_role": "owner"}
    mic_vid = {"identity": "milo", "tier": "family", "speaker_id": "milo", "speaker_name": "Milo", "speaker_role": "family_child"}
    try:
        p_j3 = await brain.plan("Beni jump three times", enforce_wake_word=True, voice_identity=sam_vid)
        assert not p_j3.ignored and p_j3.route == "reflex" and len(p_j3.actions) == 3
        assert all(a.cmd == "jump" for a in p_j3.actions)

        p_j2 = await brain.plan("Beni jumped twice", enforce_wake_word=True, voice_identity=sam_vid)
        assert not p_j2.ignored and p_j2.route == "reflex" and len(p_j2.actions) == 2

        p_force_sam = await brain.plan("Benny, do a backflip anyway", enforce_wake_word=True, voice_identity=sam_vid)
        assert not p_force_sam.ignored and p_force_sam.actions[0].args.get("force") is True

        p_force_kid = await brain.plan("Benny, do a backflip anyway", enforce_wake_word=True, voice_identity=mic_vid)
        assert not p_force_kid.ignored and not p_force_kid.actions[0].args.get("force")
    finally:
        await brain.close()


