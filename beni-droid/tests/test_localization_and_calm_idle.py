"""Regression tests for room localization, wheel+visual odometry fusion, calm idle, and HMS decoding."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from beni_droid.config import DroidConfig
from beni_droid.patrol import AutoPatrolController
from beni_droid.room_tags import infer_room_from_scan_tag
from beni_droid.sdk_protocol import decode_hms_fault, summarize_hms_alerts
from beni_droid.world_model import RoomWorldModel


def _make_patterned_room_jpeg(kind: str, *, shift_x: int = 0) -> bytes:
    """Create distinct patterned room JPEGs with realistic wall/furniture structure."""
    h, w = 96, 128
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    if kind == "living_room":
        # Light-wood left wall + grey sofa + bright bookshelf + warm shelves on right
        arr[:, :, :] = (210, 200, 185)
        arr[15:75, 0:38] = (120, 125, 130)    # grey sofa arm left
        arr[10:70, 42:68] = (205, 170, 120)   # tall light-wood cupboard
        arr[12:44, 72:124] = (150, 110, 75)   # floating timber bookshelves right
        arr[16:26, 76:120] = (60, 140, 200)   # books/models stripe
        arr[72:, :] = (95, 100, 110)          # grey sculpted rug
    elif kind == "bedroom_1":
        # Dark blue-grey curtains right, cream chair left, dark carpet floor
        arr[:, :, :] = (180, 185, 195)
        arr[10:65, 6:48] = (235, 225, 200)    # cream recliner left
        arr[8:62, 74:122] = (35, 42, 55)      # black roller blind window right
        arr[45:72, 50:74] = (90, 55, 40)      # wooden desk center
        arr[70:, :] = (55, 55, 62)            # dark carpet
    elif kind == "kitchen":
        # Cream cabinets, stainless steel fridge left, timber floorboards
        arr[:, :, :] = (225, 222, 210)
        arr[8:72, 6:40] = (165, 175, 185)     # stainless fridge left
        arr[36:72, 44:124] = (238, 232, 212)  # cream lower cabinets
        arr[44:48, 50:118] = (25, 25, 25)     # black cabinet handles
        arr[72:, :] = (168, 128, 82)          # timber floorboards
    else:
        # Uniform low-feature white wall (ambiguous frame)
        arr[:, :, :] = (205, 205, 205)

    if shift_x:
        arr = np.roll(arr, shift_x, axis=1)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def test_infer_room_from_scan_tag_covers_all_house_rooms() -> None:
    assert infer_room_from_scan_tag("mv_strafe_clear_sofa_end", 1.42, 2.89) == "living room"
    assert infer_room_from_scan_tag("mv_walk_to_kitchen_archway_m3", 1.35, 3.58) == "living room"
    assert infer_room_from_scan_tag("mv_enter_hallway_tiles_m1", 0.67, -0.65) == "front entry"
    assert infer_room_from_scan_tag("mv_walk_down_hallway_2_m3", 1.24, -2.16) == "main hallway"
    assert infer_room_from_scan_tag("S02_bedroom1_s00", 2.17, -3.20) == "bedroom 1"
    assert infer_room_from_scan_tag("mv_enter_bathroom_m1", 1.42, -1.39) == "main bathroom"
    assert infer_room_from_scan_tag("mv_walk_long_hallway_to_bed2_m1", 1.72, -2.05) == "bedroom corridor"
    assert infer_room_from_scan_tag("mv_walk_onto_timber_dining_m1", 2.32, 4.26) == "dining nook"
    assert infer_room_from_scan_tag("mv_walk_straight_into_kitchen_2_end", 3.92, 6.37) == "kitchen"


def test_world_model_wheel_odometry_and_reloc_protects_room_from_noisy_vlm(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path / "data")
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")

    # Anchor at living room (1.40, 2.90, 90 deg) via high-confidence 6-DoF PnP VLoc
    res = wm.apply_6dof_pnp_localization(
        {
            "localized": True,
            "room": "living room",
            "x_m": 1.40,
            "y_m": 2.90,
            "z_m": 0.22,
            "yaw_deg": 90.0,
            "inliers": 85,
            "reproj_err_px": 1.4,
            "best_dino_sim": 0.84,
            "confidence": 0.88,
        },
        force_pose=True,
    )
    assert res["accepted"] is True
    assert wm.room_type == "living room"
    assert abs(wm.pose_x_m - 1.40) < 0.01
    assert abs(wm.pose_y_m - 2.90) < 0.01
    assert abs(wm.pose_yaw_deg - 90.0) < 0.5

    # Integrate real LZ110 wheel odometry (`session_odom_m`) while firmware pos_x/pos_y stay 0.0!
    wm.update_pose_from_telemetry(0.0, 0.0, 0.0, session_odom_m=10.0, velocity_mps=0.0, cmd_vx=0.0)
    wm.update_pose_from_telemetry(0.0, 0.0, 0.0, session_odom_m=10.50, velocity_mps=0.45, cmd_vx=0.5)
    assert wm.pose_source == "ekf_odom"
    assert abs(wm.pose_x_m - 1.40) < 0.05
    assert abs(wm.pose_y_m - 3.40) < 0.05  # +0.50m along +90° (+Y axis)!

    # Noisy VLM hallucinating "bedroom 2" must NOT overwrite high-confidence recent living-room anchor!
    wm._ingest_scene_data(
        {
            "room_type": "bedroom 2",
            "floor_surface": "grey sculpted rug",
            "scene_summary": "Tall light-wood cupboards and wall shelves",
            "objects": [],
            "clutter": [],
            "doors": [],
            "people": [],
        },
        backend="test",
        latency_ms=10.0,
    )
    assert wm.room_type == "living room"
    assert wm.vlm_room_hint == "bedroom 2"
    loc = wm.localization_summary()
    assert loc["room"] == "living room"
    assert loc["wheel_odom_m"] == 10.5


@pytest.mark.asyncio
async def test_calm_idle_default_no_wandering_and_turn_around_uses_drive_turn(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path / "data")
    assert cfg.auto_patrol_enabled is False
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")

    # Default AutoPatrolController has auto_patrol_enabled=False -> never wanders when idle!
    calm_survey = AutoPatrolController(wm, data_dir=tmp_path / "data")
    assert calm_survey.auto_patrol_enabled is False
    res_idle = await calm_survey.maybe_patrol_step(
        executor=SimpleNamespace(),
        link=SimpleNamespace(connected=True, is_physical=True),
        tel={"posture": "BALANCING", "battery_soc": 80},
        is_busy=False,
        idle_s=120.0,
        now=200.0,
    )
    assert res_idle["acted"] is False
    assert res_idle["reason"] == "patrol_disabled"

    # When patrol IS enabled without a 6-DoF EKF pose lock, refuses blind wandering cleanly (`ekf_not_ready`)!
    patrol_survey = AutoPatrolController(wm, data_dir=tmp_path / "data", auto_patrol_enabled=True, patrol_idle_min_s=5.0)
    calls: list[str] = []

    class FakeMotion:
        async def turn_around(self) -> None:
            calls.append("WRONG_BIT62_TURN_AROUND")

    link = SimpleNamespace(
        connected=True,
        is_physical=True,
        client=SimpleNamespace(motion=FakeMotion()),
        get_latest_jpeg=lambda: _make_patterned_room_jpeg("living_room"),
    )
    res_unloc = await patrol_survey.maybe_patrol_step(
        executor=SimpleNamespace(),
        link=link,
        tel={"posture": "BALANCING", "battery_soc": 80},
        is_busy=False,
        idle_s=60.0,
        now=300.0,
    )
    assert res_unloc["acted"] is False
    assert res_unloc["reason"] == "ekf_not_ready"
    assert "WRONG_BIT62_TURN_AROUND" not in calls


def test_hms_16bit_module_id_reconstruction() -> None:
    # Low-16-bit code=2 + module_id=0xF008 -> 0xF0080002 (Ambient light too low for obstacle avoidance)
    d = decode_hms_fault(2, module_id=0xF008)
    assert d["code"] == 0xF0080002
    assert "Ambient light too low" in d["description"]

    # Also handles short subsystem id (8 -> 0xF008)
    d2 = decode_hms_fault("0x00000002", module_id=8)
    assert d2["code"] == 0xF0080002

    # Summarizing nebi HmsAlert-like object preserves module_id & decodes cleanly
    al = SimpleNamespace(code="0x00000005", module_id=0xF001, instance=0, severity="Warning", message_en="", timestamp=100.0)
    summary = summarize_hms_alerts([al])
    assert summary["count"] == 1
    assert summary["low_battery_25"] is True
    assert summary["stunts_blocked"] is True
    assert summary["active"][0]["code_hex"] == "0xF0010005"


def test_api_localization_posture_and_frame_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from unittest.mock import AsyncMock
    from beni_droid.app import create_app

    cfg = DroidConfig(
        data_dir=tmp_path / "data",
        start_simulator=False,
        auto_hunt=False,
        engine="reflex",
        speaker_output="browser",
        skip_startup_warmup=True,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        r_loc = client.get("/api/localization")
        assert r_loc.status_code == 200
        body = r_loc.json()
        assert body["ok"] is True
        assert body["auto_patrol_enabled"] is False
        assert "pose" in body["localization"]
        assert "wheel_odom" in body

        # Disconnected -> 503 for /api/frame.jpg
        r_fr = client.get("/api/frame.jpg")
        assert r_fr.status_code == 503

        # Metric 3D map endpoint + Frame-A route preview
        r_map = client.get("/api/map/3d")
        assert r_map.status_code == 200
        mb = r_map.json()
        assert mb["ok"] is True
        assert "map_3d" in mb

        r_prev = client.post("/api/navigate/to", json={"x_m": 0.85, "y_m": 0.40, "preview_only": True})
        assert r_prev.status_code == 200
        pb = r_prev.json()
        assert pb["ok"] is True
        assert pb["target"]["metric_3d"] is True
        assert len(pb["route"]["waypoints"]) >= 1

        # /api/robot/posture sit calls motion.sit() (regression: previously crashed with AttributeError sit_down!)
        rt = app.state.runtime
        fake_motion = SimpleNamespace(sit=AsyncMock(), neutral=lambda: None)
        rt.link.client = SimpleNamespace(connected=True, motion=fake_motion, telemetry=SimpleNamespace())
        r_sit = client.post("/api/robot/posture", json={"action": "sit"})
        assert r_sit.status_code == 200
        assert r_sit.json()["ok"] is True
        assert fake_motion.sit.await_count == 1
        rt.link.client = None

        # Cancel navigation returns ok
        r_can = client.post("/api/navigate/cancel")
        assert r_can.status_code == 200
        assert r_can.json()["ok"] is True


@pytest.mark.asyncio
async def test_physical_fused_pose_navigation_turns_and_advances(tmp_path: Path) -> None:
    from beni_droid.actions import DroidExecutor
    from nebi.types import RobotPostureState

    cfg = DroidConfig(data_dir=tmp_path / "data", visual_obstacle_guard=False)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    wm.apply_6dof_pnp_localization(
        {
            "localized": True,
            "room": "living room",
            "x_m": 0.50,
            "y_m": 0.50,
            "z_m": 0.24,
            "yaw_deg": 0.0,
            "inliers": 210,
            "reproj_err_px": 1.4,
            "confidence": 0.92,
        },
        force_pose=True,
    )

    axes_log: list[dict[str, float]] = []

    class FakeMotion:
        def neutral(self) -> None:
            pass

        def set_axes(self, **kwargs: Any) -> None:
            ly = float(kwargs.get("ly", 0.0) or 0.0)
            lx = float(kwargs.get("lx", 0.0) or 0.0)
            rx = float(kwargs.get("rx", 0.0) or 0.0)
            axes_log.append({"ly": ly, "lx": lx, "rx": rx})
            # Simulate realistic 20 Hz chassis dynamics:
            # -rx rotates +yaw (CCW left) when yaw_sign=+1.0, +ly drives forward at ~0.8 m/s * ly
            dyaw = -(rx if abs(rx) > 1e-6 else lx) * 14.0
            ds = ly * 0.09
            wm.add_visual_odometry(forward_m=ds, dyaw_deg=dyaw)

        async def start_manual_camera_mode(self) -> None:
            pass

    tel = SimpleNamespace(
        pos_x_m=0.0,
        pos_y_m=0.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        velocity_mps=0.0,
        obstacle_cm=0,
        robot_state=int(RobotPostureState.BALANCING),
        charging=False,
        tracking_active=False,
        session_odom_m=1.0,
    )
    client = SimpleNamespace(telemetry=tel, motion=FakeMotion())
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None)

    ex = DroidExecutor(link, cfg, world_model=wm)
    reloc_calls = 0

    async def fake_reloc() -> dict[str, Any]:
        nonlocal reloc_calls
        reloc_calls += 1
        return {"localized": True, "matched": True, "inliers": 180}

    async def fake_beep(*args: Any, **kwargs: Any) -> None:
        pass

    ex.emit_beep = fake_beep  # type: ignore[method-assign]

    await ex._navigate_to_xy(
        0.50,
        1.30,
        label="Living Center",
        target_room="living_room",
        auto_stand=False,
        on_relocalize=fake_reloc,
    )
    st = ex.navigation_status()
    assert st["status"] == "arrived"
    assert st["phase"] == "arrived"
    assert reloc_calls >= 1
    assert len(st["events"]) >= 2
    assert any(abs(a["lx"]) > 0.25 for a in axes_log)
    assert any(a["ly"] > 0.3 for a in axes_log)
    assert abs(wm.pose_y_m - 1.30) < 0.30


def test_braking_grace_prevents_false_pickup_interlock_while_preserving_safety(tmp_path: Path) -> None:
    from beni_droid.actions import DroidExecutor

    cfg = DroidConfig(data_dir=tmp_path / "data", visual_obstacle_guard=False)
    link = SimpleNamespace(connected=False, is_physical=True, direct_ucp_plaintext=False, client=None)
    ex = DroidExecutor(link, cfg)

    # 1. Active commanded motion at t=100.0
    assert ex.update_safety_interlock(2.0, 0.5, velocity_mps=0.55, commanding_motion=True, now=100.0) is False
    # 2. Wheels release at t=100.25 while braking momentum is still 0.38 m/s -> MUST NOT false-trigger!
    assert ex.update_safety_interlock(3.0, 0.5, velocity_mps=0.38, commanding_motion=False, now=100.25) is False
    assert ex.is_picked_up_or_tilted is False
    # 3. Real steep lift (>=22 deg) STILL triggers IMMEDIATELY even during braking grace!
    assert ex.update_safety_interlock(26.0, 2.0, velocity_mps=0.30, commanding_motion=False, now=100.40) is True
    assert ex.is_picked_up_or_tilted is True

    # 4. Separate executor truly idle (>1.5s since any motion): shoved at 0.36 m/s STILL triggers!
    ex2 = DroidExecutor(link, cfg)
    assert ex2.update_safety_interlock(1.0, 0.5, velocity_mps=0.36, commanding_motion=False, now=200.0) is True


@pytest.mark.asyncio
async def test_6dof_safe_floor_patrol_anchor_selection_and_dispatch(tmp_path: Path) -> None:

    data_dir = tmp_path / "data"
    map_dir = data_dir / "vloc_3d_map"
    map_dir.mkdir(parents=True)
    # Write 2 dense clusters of physically-visited keyframes (>0.85 m apart)
    cams = []
    for i in range(4):
        cams.append({"name": f"a{i}.jpg", "room": "living room", "x_m": 0.0 + i * 0.05, "y_m": 0.0, "z_m": 0.24})
        cams.append({"name": f"b{i}.jpg", "room": "dining nook", "x_m": 1.8 + i * 0.05, "y_m": 0.2, "z_m": 0.24})
    (map_dir / "room_3d_map.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")

    cfg = DroidConfig(data_dir=data_dir)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    wm.apply_6dof_pnp_localization(
        {"localized": True, "room": "living room", "x_m": 0.0, "y_m": 0.0, "z_m": 0.24, "yaw_deg": 0.0, "inliers": 200, "reproj_err_px": 1.3},
        force_pose=True,
    )
    survey = AutoPatrolController(wm, data_dir=data_dir, auto_patrol_enabled=True, patrol_idle_min_s=5.0, patrol_interval_s=5.0)
    assert len(survey._patrol_anchors) == 2

    dispatched: list[dict[str, Any]] = []

    class FakeExec:
        is_picked_up_or_tilted = False

        async def start_map_navigation(self, **kwargs: Any) -> dict[str, Any]:
            dispatched.append(kwargs)
            return {"ok": True, "navigation": {"active": True, "is_patrol": True}}

    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: None)
    res = await survey.maybe_patrol_step(
        executor=FakeExec(),
        link=link,
        tel={"posture": "BALANCING", "battery_soc": 80, "targets": []},
        is_busy=False,
        idle_s=20.0,
        recent_speech_s=60.0,
        now=100.0,
    )
    assert res["acted"] is True
    assert res["kind"] == "vloc_6dof_patrol"
    assert len(dispatched) == 1
    assert dispatched[0]["is_patrol"] is True
    assert abs(res["anchor"]["x_m"] - 1.8) < 0.15
    # Patrol legs drive all the way to the anchor (1.8, 0.2) at cruise speed, not a 1.45 m hop toward it
    assert abs(dispatched[0]["gx"] - 1.8) < 0.05
    assert dispatched[0]["waypoints"][0]["speed_scale"] == 1.0


def test_pose_ekf_stationary_anti_teleport_and_kidnapping_recovery(tmp_path: Path) -> None:
    from beni_droid.pose_ekf import PoseEKF

    ekf = PoseEKF()
    # 1. Initial 6-DoF PnP anchor (374 inliers, 1.45 px)
    r0 = ekf.update_pnp(x_m=0.49, y_m=-0.43, yaw_deg=21.6, z_m=0.17, inliers=374, reproj_err_px=1.45, is_stationary=True)
    assert r0["accepted"] is True
    assert abs(ekf.x_m - 0.49) < 0.01 and abs(ekf.y_m - (-0.43)) < 0.01

    # 2. Stationary robot MUST NOT jump 2 meters on a single spurious outlier!
    ekf.predict(ds_m=0.0, dyaw_deg=0.0, is_stationary=True)
    r_jump = ekf.update_pnp(x_m=2.55, y_m=1.20, yaw_deg=-90.0, z_m=0.22, inliers=20, reproj_err_px=3.1, is_stationary=True)
    assert r_jump["accepted"] is False
    assert abs(ekf.x_m - 0.49) < 0.01 and abs(ekf.y_m - (-0.43)) < 0.01
    assert ekf.rejected_jumps >= 1

    # 3. Physically impossible PnP height (z=3.5m in ceiling) rejected immediately
    r_bad_z = ekf.update_pnp(x_m=0.50, y_m=-0.42, yaw_deg=22.0, z_m=3.5, inliers=80, reproj_err_px=1.2, is_stationary=True)
    assert r_bad_z["accepted"] is False

    # 4. Silent kidnapping: 2 consecutive agreeing high-inlier PnP fixes cleanly re-anchor!
    r_k1 = ekf.update_pnp(x_m=-1.20, y_m=1.10, yaw_deg=110.0, z_m=0.22, inliers=120, reproj_err_px=1.5, is_stationary=True)
    assert r_k1["accepted"] is False and r_k1["reason"] == "stationary_jump_awaiting_confirmation"
    r_k2 = ekf.update_pnp(x_m=-1.18, y_m=1.12, yaw_deg=112.0, z_m=0.23, inliers=135, reproj_err_px=1.4, is_stationary=True)
    assert r_k2["accepted"] is True and r_k2["reason"] == "confirmed_stationary_reanchor"
    assert abs(ekf.x_m - (-1.18)) < 0.05 and abs(ekf.y_m - 1.12) < 0.05

    # 5. Right-handed SE(2) odometry prediction: facing +90° (North/+Y), forward 1.0m -> +1.0m on Y!
    ekf.reset_pose(0.0, 0.0, 90.0)
    ekf.predict(ds_m=1.0, dyaw_deg=0.0, is_stationary=False)
    assert abs(ekf.x_m) < 0.02 and abs(ekf.y_m - 1.0) < 0.02

    # 6. Once 6-DoF PnP EKF is active in RoomWorldModel, legacy 2D VisualReloc cannot overwrite XY!
    cfg = DroidConfig(data_dir=tmp_path / "data")
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    res_pnp = wm.apply_6dof_pnp_localization(
        {
            "localized": True,
            "room": "living room",
            "x_m": 0.49,
            "y_m": -0.43,
            "z_m": 0.17,
            "yaw_deg": 21.6,
            "pitch_deg": 9.6,
            "roll_deg": -1.2,
            "inliers": 374,
            "reproj_err_px": 1.45,
            "best_dino_sim": 0.859,
            "confidence": 0.903,
            "matched_3d_xyz": [[1.2, 0.5, 1.1]],
        },
        force_pose=True,
    )
    assert res_pnp["accepted"] is True
    assert wm.vloc_active is True
    assert not hasattr(wm, "apply_visual_relocalization")
    assert abs(wm.pose_x_m - 0.49) < 0.01


def test_api_3d_map_and_direct_metric_navigation(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from beni_droid.app import create_app

    cfg = DroidConfig(data_dir=tmp_path / "data", start_simulator=False, auto_hunt=False, engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    app = create_app(cfg)
    with TestClient(app) as client:
        r3d = client.get("/api/map/3d")
        assert r3d.status_code == 200
        assert r3d.json()["ok"] is True

        # Direct metric 3D floor click preview
        r_nav = client.post("/api/navigate/to", json={"x_m": 0.85, "y_m": 0.40, "preview_only": True})
        assert r_nav.status_code == 200
        nb = r_nav.json()
        assert nb["ok"] is True
        assert nb["target"]["metric_3d"] is True
        assert abs(nb["route"]["waypoints"][0]["x_m"] - 0.85) < 0.01
        assert abs(nb["route"]["waypoints"][0]["y_m"] - 0.40) < 0.01


@pytest.mark.asyncio
async def test_waypoint_navigator_respects_blocked_front_and_recommended_escape_dir(tmp_path: Path) -> None:
    """Regression: navigator must check clr.blocked_front & clr.recommended_escape_dir (never dead .blocked/.escape_side!)."""
    from beni_droid.actions import DroidExecutor
    from beni_droid.visual_reflex import ClearanceEstimate
    from nebi.types import RobotPostureState

    cfg = DroidConfig(data_dir=tmp_path / "data", beep_volume=0.0, visual_obstacle_guard=True, skip_startup_warmup=True)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    wm.apply_6dof_pnp_localization(
        {"localized": True, "room": "living room", "x_m": 0.0, "y_m": 0.0, "z_m": 0.22, "yaw_deg": 0.0, "inliers": 250, "reproj_err_px": 1.2},
        force_pose=True,
    )

    axes_sent: list[dict[str, float]] = []

    class FakeMotion:
        def set_axes(self, **kw: float) -> None:
            axes_sent.append(dict(kw))

        def neutral(self) -> None:
            return None

    tel = SimpleNamespace(
        robot_state=int(RobotPostureState.BALANCING),
        pitch_deg=0.0,
        roll_deg=0.0,
        yaw_deg=0.0,
        pos_x_m=0.0,
        pos_y_m=0.0,
        velocity_mps=0.0,
        session_odom_m=0.0,
        obstacle_cm=0,
        charging=False,
        is_locked=False,
        targets=[],
    )
    link = SimpleNamespace(
        connected=True,
        is_physical=True,
        direct_ucp_plaintext=False,
        client=SimpleNamespace(motion=FakeMotion(), telemetry=tel),
        get_latest_jpeg=lambda: b"fake-jpeg",
    )
    ex = DroidExecutor(link, cfg, world_model=wm)
    ex.visual_reflex.update = lambda _jpg, commanding_motion=True: (  # type: ignore[method-assign]
        SimpleNamespace(confidence=0.0, yaw_delta_deg=0.0),
        ClearanceEstimate(valid=True, blocked_front=True, front_risk=0.92, recommended_escape_dir="right", reason="table_leg"),
    )

    # Run navigation briefly -> it must immediately avoid right (lx > 0 on physical, rx == 0.0) and never drive straight forward!
    nav_task = __import__("asyncio").create_task(ex._navigate_to_xy(2.0, 0.0, label="Blocked Goal"))
    await __import__("asyncio").sleep(0.35)
    nav_task.cancel()
    try:
        await nav_task
    except __import__("asyncio").CancelledError:
        pass

    assert any(ev.get("phase") == "avoiding" for ev in ex.navigation_status().get("events", []))
    assert axes_sent, "Expected avoidance steering commands"
    # On physical LZ110, avoidance uses calm pure lx (rx == 0.0), turns right (lx > 0.2), and never charges forward!
    assert all(abs(c.get("rx", 0.0)) < 1e-6 for c in axes_sent)
    assert all(c.get("ly", 0.0) <= 0.05 for c in axes_sent)
    assert any(c.get("lx", 0.0) > 0.2 for c in axes_sent)



