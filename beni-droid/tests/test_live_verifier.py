"""Tests for the interrupt-resilient, kid-safe LivePhysicalVerifier state machine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from beni_droid.live_verifier import LivePhysicalVerifier, classify_small_person_interruption


def _base_state(
    *,
    connected: bool = True,
    physical: bool = True,
    battery_soc: int = 85,
    charging: bool = False,
    posture: str = "BALANCING",
    picked_up: bool = False,
    safety_hold_detail: str = "",
    targets: list[dict[str, Any]] | None = None,
    conv_s: float = 0.0,
    listen_s: float = 0.0,
    active_action: str = "idle",
    eye_frames: int = 100,
    eye_mode: str = "color",
    eye_rgbw: list[int] | None = None,
    bg_s2: int = 1,
    unstick_s2: int = 0,
    nav_status: str = "idle",
    nav_elapsed: float = 0.0,
    aruco_last_fix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "connection": {
            "connected": connected,
            "physical": physical,
            "robot_mic_listening": True,
        },
        "telemetry": {
            "connected": connected,
            "physical": physical,
            "direct_ucp_plaintext": False,
            "mode": "softap",
            "host": "192.168.7.1",
            "battery_soc": battery_soc,
            "charging": charging,
            "posture": posture,
            "pitch_deg": 0.4,
            "gimbal_pitch_deg": -9.2,
            "mission": "CAMERA/MANUAL",
            "targets": targets or [],
            "eyes": {
                "mode": eye_mode,
                "color": "#0040ff",
                "rgbw": eye_rgbw if eye_rgbw is not None else [0, 64, 255, 0],
                "frames_sent": eye_frames,
            },
        },
        "eye_lighting": {"fast_hold_active": True, "fast_hold_hz": 25.0},
        "system2": {"min_interval_s": 40.0, "background_calls": bg_s2, "unstick_calls": unstick_s2},
        "picked_up": picked_up,
        "safety_hold_detail": safety_hold_detail,
        "conversation_window_s": conv_s,
        "listening_window_s": listen_s,
        "active_action": active_action,
        "navigation": {"status": nav_status, "elapsed_s": nav_elapsed, "label": "Patrol P1", "events": []},
        "localization": {"aruco": {"last_fix": aruco_last_fix, "mapped_tags": {"1": {"z_m": 0.48}}}},
        "monitor": {"total_utterances": 12, "accepted_commands": 1},
    }


def test_small_person_interruptions_pause_motion_preserve_progress_and_auto_resume(tmp_path: Path) -> None:
    """Even if small people pick Beni up, stand close, talk to him, or power-cycle him,
    verification preserves passive gates, yields immediately on motion, and completes once calm!"""
    v = LivePhysicalVerifier(
        tmp_path,
        git_commit="abc1234",
        eye_required_samples=4,
        soak_required_s=4.0,
        calm_resume_hold_s=2.0,
    )
    t = 1000.0
    # 1. Offline initially
    act = v.process_tick(_base_state(connected=False, physical=False), now=t)
    assert v.overall_status == "waiting_for_beni"
    assert not act["request_gentle_turn"]

    # 2. Beni turns on while a small person is standing 0.85m in front!
    kid_close = [{"label": "person", "distance_m": 0.85}]
    t += 1.0
    act = v.process_tick(_base_state(targets=kid_close, eye_frames=100), now=t)
    assert v.gates["attach_and_control"].status == "passed"
    assert act["need_sdk_params"] is True
    assert act["need_depth_scan"] is True
    assert act["request_gentle_turn"] is False

    # Feed live SDK params + live depth while kid is STILL right there -> Gates 2 & 4 pass safely with ZERO motion!
    sdk_ok = {
        "ok": True,
        "params": {
            "max_speed_mps": {"value": 1.1},
            "max_turn_deg_s": {"value": 125.0},
            "filter_param": {"value": 0.14},
            "min_turn_setting": {"value": 1.0},
        },
    }
    depth_ok = {
        "ok": True,
        "depth": {"valid": True, "source": "depth_anything_v2", "min_front_m": 1.35, "obstacle_points": 14, "best_gap_deg": 9.0, "latency_ms": 34.0},
    }
    act = v.process_tick(
        _base_state(targets=kid_close, eye_frames=100),
        sdk_params_resp=sdk_ok,
        depth_scan_resp=depth_ok,
        now=t,
    )
    assert v.gates["sdk_params_readback"].status == "passed"
    assert v.gates["live_depth_and_pitch"].status == "passed"
    # Gate 6 MUST be paused_for_small_person (NOT requesting motion while kid is 0.85m away!)
    assert v.gates["safe_motion_check"].status == "paused_for_small_person"
    assert "person_close" in v.gates["safe_motion_check"].detail
    assert act["request_gentle_turn"] is False

    # 3. Kid picks Beni up for 3 seconds while passive 25 Hz eye pump & soak keep accumulating!
    frames = 100
    for _step in range(1, 5):
        t += 1.0
        frames += 25
        act = v.process_tick(
            _base_state(picked_up=True, safety_hold_detail="Picked up (pitch=28°)", eye_frames=frames),
            now=t,
        )
        assert act["request_gentle_turn"] is False
        assert v.gates["safe_motion_check"].status == "paused_for_small_person"

    assert v.gates["eye_stream_25hz"].status == "passed"
    assert v.gates["soak_ddsd_aruco_s2"].status == "passed"
    assert v.overall_status == "paused_for_small_person"
    assert len(v.small_person_interruptions) >= 2

    # 4. Kid talks to Beni (active listening window) -> STILL yields!
    t += 1.0
    act = v.process_tick(_base_state(listen_s=8.0, eye_frames=frames + 25), now=t)
    assert v.gates["safe_motion_check"].status == "paused_for_small_person"
    assert "voice_interaction" in v.gates["safe_motion_check"].detail
    assert act["request_gentle_turn"] is False

    # 5. Restart persistence check: reload from disk mid-pass!
    v.save()
    v2 = LivePhysicalVerifier(
        tmp_path,
        git_commit="abc1234",
        eye_required_samples=4,
        soak_required_s=4.0,
        calm_resume_hold_s=2.0,
    )
    assert v2.gates["attach_and_control"].status == "passed"
    assert v2.gates["sdk_params_readback"].status == "passed"
    assert v2.gates["eye_stream_25hz"].status == "passed"
    assert v2.gates["live_depth_and_pitch"].status == "passed"
    assert v2.gates["soak_ddsd_aruco_s2"].status == "passed"

    # 6. Kids step back -> calm & clear for 2s -> Gate 6 dispatches gentle 20 deg turn!
    t += 1.0
    act = v2.process_tick(_base_state(eye_frames=frames + 50), now=t)
    assert act["request_gentle_turn"] is False  # 0s < 2s calm hold
    t += 2.5
    act = v2.process_tick(_base_state(eye_frames=frames + 110), now=t)
    assert act["request_gentle_turn"] is True

    # 7. Kid interrupts MID-TURN by picking Beni up! -> Gate 6 aborts cleanly & waits again!
    t += 1.0
    act = v2.process_tick(_base_state(picked_up=True, active_action="turn", eye_frames=frames + 135), now=t)
    assert v2.gates["safe_motion_check"].status == "paused_for_small_person"

    # 8. Kid puts Beni back down -> calm for 2.5s -> retries gentle turn -> finishes -> ALL 6 GATES PASSED!
    t += 1.0
    v2.process_tick(_base_state(eye_frames=frames + 160), now=t)
    t += 2.5
    act = v2.process_tick(_base_state(eye_frames=frames + 220), now=t)
    assert act["request_gentle_turn"] is True
    t += 3.5
    act = v2.process_tick(_base_state(active_action="idle", eye_frames=frames + 305), now=t)
    assert v2.gates["safe_motion_check"].status == "passed"
    assert v2.overall_status == "passed"
    assert act["should_notify"] is True
    v2.mark_notified()
    assert v2.report_json_path.is_file()
    assert v2.report_md_path.is_file()


def test_verifier_honestly_fails_bad_firmware_params_white_eyes_and_bad_aruco(tmp_path: Path) -> None:
    """Verifier must NEVER rubber-stamp broken hardware params, white LEDs, or mid-air ArUco."""
    v = LivePhysicalVerifier(tmp_path, git_commit="deadbeef", eye_required_samples=3, soak_required_s=2.0)
    t = 2000.0
    bad_sdk = {
        "ok": True,
        "params": {
            "max_speed_mps": {"value": 3.0},    # still outdoor default!
            "max_turn_deg_s": {"value": 170.0},
            "filter_param": {"value": 0.025},   # still laggy 800ms!
        },
    }
    depth_ok = {
        "ok": True,
        "depth": {"valid": True, "source": "depth_anything_v2", "min_front_m": 1.2, "obstacle_points": 12, "latency_ms": 30.0},
    }
    frames = 10
    for _ in range(4):
        t += 1.0
        frames += 5  # slow 5 Hz + white LED W=255 + bad ArUco z=0.59m!
        v.process_tick(
            _base_state(
                eye_frames=frames,
                eye_rgbw=[0, 64, 255, 200],
                aruco_last_fix={"localized": True, "z_m": 0.59, "tag_ids": [1]},
                nav_status="arrived",
                nav_elapsed=2.0,
            ),
            sdk_params_resp=bad_sdk,
            depth_scan_resp=depth_ok,
            now=t,
        )
    assert v.gates["sdk_params_readback"].status == "failed"
    assert v.gates["eye_stream_25hz"].status == "failed"
    assert v.gates["soak_ddsd_aruco_s2"].status == "failed"


def test_commit_change_auto_arms_fresh_verification(tmp_path: Path) -> None:
    v1 = LivePhysicalVerifier(tmp_path, git_commit="old1111")
    v1.overall_status = "passed"
    v1.gates["attach_and_control"].status = "passed"
    v1.save()

    # Same commit keeps passed state
    v_same = LivePhysicalVerifier(tmp_path, git_commit="old1111")
    assert v_same.overall_status == "passed"

    # New commit automatically arms a fresh physical verification pass!
    v_new = LivePhysicalVerifier(tmp_path, git_commit="new2222")
    assert v_new.overall_status == "waiting_for_beni"
    assert v_new.gates["attach_and_control"].status == "pending"


def test_classify_small_person_interruption_cases() -> None:
    assert classify_small_person_interruption(_base_state()) is None
    assert "picked_up" in str(classify_small_person_interruption(_base_state(picked_up=True)))
    assert "person_close" in str(classify_small_person_interruption(_base_state(targets=[{"label": "person", "distance_m": 1.1}])))
    assert "voice_interaction" in str(classify_small_person_interruption(_base_state(conv_s=4.0)))
    assert "charging" in str(classify_small_person_interruption(_base_state(charging=True)))


def test_eye_gate_ignores_preinit_and_probe_followup_but_catches_midstream_drops(tmp_path: Path) -> None:
    """Startup pre-init frame + same-tick probe follow-up must not double-count as mid-stream drops."""
    v = LivePhysicalVerifier(tmp_path, git_commit="eye1111", eye_required_samples=3, soak_required_s=2.0)
    t = 3000.0
    preinit = _base_state(eye_frames=0, eye_mode="firmware")
    preinit["eye_lighting"] = {"fast_hold_active": False, "fast_hold_hz": 0.0}
    v.process_tick(preinit, now=t)
    # Same-tick probe follow-up with stale state
    v.process_tick(
        preinit,
        sdk_params_resp={
            "ok": True,
            "params": {
                "max_speed_mps": {"value": 1.1},
                "max_turn_deg_s": {"value": 125.0},
                "filter_param": {"value": 0.14},
                "min_turn_setting": {"value": 1.0},
            },
        },
        now=t + 0.05,
    )
    assert v.gates["eye_stream_25hz"].evidence["firmware_drops"] == 0

    frames = 25
    for _ in range(4):
        t += 1.0
        frames += 24
        v.process_tick(_base_state(eye_frames=frames, eye_mode="color"), now=t)
    assert v.gates["eye_stream_25hz"].status == "passed"
    assert v.gates["eye_stream_25hz"].evidence["firmware_drops"] == 0

    # Mid-stream firmware drops after pump started MUST still fail the gate!
    v2 = LivePhysicalVerifier(tmp_path / "drop", git_commit="eye2222", eye_required_samples=3, soak_required_s=2.0)
    t = 4000.0
    v2.process_tick(_base_state(eye_frames=100, eye_mode="color"), now=t)
    v2.process_tick(_base_state(eye_frames=124, eye_mode="firmware"), now=t + 1.0)
    v2.process_tick(_base_state(eye_frames=148, eye_mode="firmware"), now=t + 2.0)
    v2.process_tick(_base_state(eye_frames=172, eye_mode="color"), now=t + 3.0)
    assert v2.gates["eye_stream_25hz"].status == "failed"
    assert v2.gates["eye_stream_25hz"].evidence["firmware_drops"] == 2
    assert "low_battery" in str(classify_small_person_interruption(_base_state(battery_soc=18)))
