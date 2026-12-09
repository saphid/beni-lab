"""Unit tests for Frame-A Semantic + Metric House Floor Plan Mapper & Next-Boot Mission."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from beni_droid.app import DroidRuntime, create_app
from beni_droid.brain import _match_reflex
from beni_droid.config import DroidConfig
from beni_droid.floorplan_mapper import (
    FRAME_NAME,
    HouseMappingMission,
    SemanticFloorplanStore,
    extract_manhattan_architecture,
    extract_walls_from_point_cloud,
    is_path_blocked_by_closed_door_or_wall,
)


def _synthetic_room_point_cloud() -> np.ndarray:
    """Build a 4m x 3m Frame-A rectangular room with 4 vertical walls + floor & low table noise."""
    rng = np.random.default_rng(7)
    pts: list[np.ndarray] = []
    # 4 vertical walls (z in 0.45..1.90, plenty of vertical span):
    # North: y=+1.5, x in [-2.0, +2.0]
    # South: y=-1.5, x in [-2.0, +2.0]
    # East:  x=+2.0, y in [-1.5, +1.5]
    # West:  x=-2.0, y in [-1.5, +1.5]
    for y_const in (-1.5, 1.5):
        xs = np.linspace(-2.0, 2.0, 42)
        zs = np.linspace(0.5, 1.85, 8)
        xx, zz = np.meshgrid(xs, zs)
        yy = np.full_like(xx, y_const) + rng.normal(0.0, 0.015, size=xx.shape)
        pts.append(np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1))
    for x_const in (-2.0, 2.0):
        ys = np.linspace(-1.5, 1.5, 32)
        zs = np.linspace(0.5, 1.85, 8)
        yy, zz = np.meshgrid(ys, zs)
        xx = np.full_like(yy, x_const) + rng.normal(0.0, 0.015, size=yy.shape)
        pts.append(np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1))
    # Floor points (z ~ 0.02) and low play table (z ~ 0.48..0.55, narrow z_span < 0.15m) -> must be ignored!
    floor_xy = rng.uniform([-1.8, -1.3], [1.8, 1.3], size=(400, 2))
    floor_z = rng.uniform(0.0, 0.06, size=(400, 1))
    pts.append(np.hstack([floor_xy, floor_z]))
    table_xy = rng.uniform([-0.4, -0.3], [0.4, 0.3], size=(150, 2))
    table_z = rng.uniform(0.46, 0.56, size=(150, 1))
    pts.append(np.hstack([table_xy, table_z]))
    return np.vstack(pts).astype(np.float32)


def test_extract_walls_recovers_four_room_walls_and_ignores_floor_and_low_table() -> None:
    xyz = _synthetic_room_point_cloud()
    walls = extract_walls_from_point_cloud(xyz)
    assert len(walls) == 4
    lengths = sorted(w["length_m"] for w in walls)
    # Two ~3.0m side walls and two ~4.0m north/south walls
    assert lengths[0] == pytest.approx(3.0, abs=0.35)
    assert lengths[1] == pytest.approx(3.0, abs=0.35)
    assert lengths[2] == pytest.approx(4.0, abs=0.35)
    assert lengths[3] == pytest.approx(4.0, abs=0.35)
    # No wall extracted near the center low table (|x|<0.6, |y|<0.6)
    for w in walls:
        mx = 0.5 * (w["x1_m"] + w["x2_m"])
        my = 0.5 * (w["y1_m"] + w["y2_m"])
        assert max(abs(mx), abs(my)) > 1.2


def test_store_strict_ekf_gate_projection_wall_snapping_and_dedup(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    xyz = _synthetic_room_point_cloud()
    map_3d = {"xyz_f32_b64": base64.b64encode(xyz.tobytes()).decode("ascii")}
    assert store.seed_walls_from_3d_map(map_3d) == 4

    sample_scan = {
        "room": "living room",
        "floor_under_robot": "grey sculpted rug",
        "floor_zones": [
            {"material": "timber floorboards", "bearing_x": 0.0, "approx_dist_m": 1.6, "radius_m": 0.9},
        ],
        "doors": [
            {"label": "hallway door", "state": "open", "bearing_x": 0.0, "approx_dist_m": 1.95, "width_m": 0.85, "connects": "main hallway"},
            {"label": "open shelving recess", "state": "open", "bearing_x": -0.5, "approx_dist_m": 1.5, "width_m": 0.8},
        ],
        "furniture": [
            {"name": "grey sofa", "category": "sofa", "bearing_x": 0.0, "approx_dist_m": 1.2, "w_m": 2.0, "d_m": 0.9, "height_class": "medium"},
            {"name": "standing person", "category": "fixture", "bearing_x": 0.2, "approx_dist_m": 1.0, "w_m": 0.5, "d_m": 0.5},
        ],
    }

    # 1. Unlocalized / high-uncertainty EKF MUST be rejected!
    rej1 = store.ingest_architectural_scan(
        sample_scan, pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0, sigma_xy_m=0.10, sigma_yaw_deg=4.0, ekf_initialized=False
    )
    assert rej1["accepted"] is False
    rej2 = store.ingest_architectural_scan(
        sample_scan, pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0, sigma_xy_m=0.55, sigma_yaw_deg=4.0, ekf_initialized=True
    )
    assert rej2["accepted"] is False
    rej3 = store.ingest_architectural_scan(
        sample_scan, pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0, sigma_xy_m=0.10, sigma_yaw_deg=22.0, ekf_initialized=True
    )
    assert rej3["accepted"] is False

    # 2. Locked 6-DoF EKF pose at (0, 0) facing East (+X, yaw=0°) projects accurately & snaps door to East wall (x=+2.0)
    ok1 = store.ingest_architectural_scan(
        sample_scan, pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0, sigma_xy_m=0.08, sigma_yaw_deg=3.5, ekf_initialized=True, inliers=180, reproj_err_px=1.2
    )
    assert ok1["accepted"] is True
    assert ok1["added_doors"] == 1  # shelving recess filtered out!
    assert ok1["added_furniture"] == 1  # person filtered out!
    assert ok1["added_floor_zones"] == 2  # grey_rug under robot + timber ahead!

    snap = store.snapshot()
    assert snap["frame"] == FRAME_NAME
    door = snap["doors"][0]
    assert door["label"] == "hallway door"
    assert door["state"] == "open"
    assert door["x_m"] == pytest.approx(2.0, abs=0.12)  # snapped onto East wall!
    assert door["y_m"] == pytest.approx(0.0, abs=0.12)
    assert abs(abs(door["wall_yaw_deg"]) - 90.0) <= 5.0  # aligned with vertical East wall!

    # 3. Second observation from a slightly shifted pose deduplicates cleanly (observations == 2)
    ok2 = store.ingest_architectural_scan(
        sample_scan, pose_x_m=0.05, pose_y_m=0.02, pose_yaw_deg=1.0, sigma_xy_m=0.09, sigma_yaw_deg=3.0, ekf_initialized=True
    )
    assert ok2["accepted"] is True
    assert ok2["added_doors"] == 0
    assert ok2["added_furniture"] == 0
    snap2 = store.snapshot()
    assert len(snap2["doors"]) == 1 and snap2["doors"][0]["observations"] == 2
    assert len(snap2["furniture"]) == 1 and snap2["furniture"][0]["observations"] == 2

    # 4. Persistence survives reload from disk
    reloaded = SemanticFloorplanStore(tmp_path).snapshot()
    assert len(reloaded["walls"]) == 4
    assert len(reloaded["doors"]) == 1
    assert len(reloaded["floor_zones"]) == 2
    assert len(reloaded["furniture"]) == 1


def test_manhattan_rotated_room_window_redirection_and_envelope_clamp(tmp_path: Path) -> None:
    """Verify arbitrary-angle Manhattan recovery (37°), window separation, and inside-wall clamping."""
    xyz = _synthetic_room_point_cloud()
    th = math.radians(37.0)
    ca, sa = math.cos(th), math.sin(th)
    rot_xyz = xyz.copy()
    rot_xyz[:, 0] = xyz[:, 0] * ca - xyz[:, 1] * sa
    rot_xyz[:, 1] = xyz[:, 0] * sa + xyz[:, 1] * ca

    arch = extract_manhattan_architecture(rot_xyz)
    assert len(arch["walls"]) == 4
    # Dominant Manhattan axis matches 37° (mod 90°) within 2°
    axis_err = min(abs(arch["house_axis_deg"] - 37.0), abs(arch["house_axis_deg"] - 127.0))
    assert axis_err <= 2.5

    store = SemanticFloorplanStore(tmp_path)
    map_3d = {"xyz_f32_b64": base64.b64encode(xyz.tobytes()).decode("ascii")}
    assert store.seed_walls_from_3d_map(map_3d) == 4

    # Raised sliding glass mislabeled as door must go to `windows`, and out-of-bounds furniture must clamp inside walls!
    res = store.ingest_architectural_scan(
        {
            "room": "living room",
            "floor_under_robot": "grey_rug",
            "doors": [
                {"label": "sliding glass door", "state": "open", "bearing_x": 0.0, "approx_dist_m": 2.1, "width_m": 1.6, "connects": "outside"},
                {"label": "unknown doorway", "state": "closed", "bearing_x": 0.1, "approx_dist_m": 1.8},
            ],
            "furniture": [
                {"name": "wooden bookcase", "category": "shelf", "bearing_x": 0.0, "approx_dist_m": 3.7, "w_m": 1.0, "d_m": 0.5, "height_class": "tall"},
                {"name": "play structure", "category": "table", "bearing_x": 0.0, "approx_dist_m": 1.2, "w_m": 1.0, "d_m": 0.8},
            ],
        },
        pose_x_m=0.0,
        pose_y_m=0.0,
        pose_yaw_deg=0.0,
        sigma_xy_m=0.08,
        sigma_yaw_deg=3.0,
        ekf_initialized=True,
    )
    assert res["accepted"] is True
    assert res["added_doors"] == 0
    assert res["added_windows"] == 1
    assert res["added_furniture"] == 1  # play structure filtered!
    snap = store.snapshot()
    assert len(snap["windows"]) == 1
    # Bookcase projected at x=3.82m must be clamped strictly inside East wall (x=2.0m)!
    assert snap["furniture"][0]["x_m"] < 1.95


class _FakeEKF:
    def __init__(self, initialized: bool = True, sigma_xy: float = 0.08, sigma_yaw: float = 3.0) -> None:
        self.initialized = initialized
        self.sigma_xy = sigma_xy
        self.sigma_yaw = sigma_yaw

    def snapshot(self) -> dict[str, Any]:
        return {
            "initialized": self.initialized,
            "sigma_xy_m": self.sigma_xy,
            "sigma_yaw_deg": self.sigma_yaw,
            "last_pnp_inliers": 165,
            "last_pnp_err_px": 1.1,
        }


class _FakeExecutor:
    def __init__(self, world_model: Any, *, cancel_turns: bool = False) -> None:
        self.world_model = world_model
        self.cancel_turns = cancel_turns
        self.is_picked_up_or_tilted = False
        self.nav_calls: list[dict[str, Any]] = []
        self.turn_calls: list[float] = []
        self.beeps: list[str] = []

    async def start_map_navigation(self, *, gx: float, gy: float, label: str, **kwargs: Any) -> dict[str, Any]:
        self.nav_calls.append({"gx": gx, "gy": gy, "label": label})
        # Simulate robot arriving at target
        self.world_model.pose_x_m = gx
        self.world_model.pose_y_m = gy
        return {"ok": True, "navigation": {"active": False, "status": "arrived"}}

    async def _drive_turn(self, degrees: float) -> dict[str, Any]:
        self.turn_calls.append(degrees)
        self.world_model.pose_yaw_deg = ((self.world_model.pose_yaw_deg + degrees + 180.0) % 360.0) - 180.0
        return {"ok": True}

    async def run_exclusive_motion(self, label: str, coro_fn: Any) -> Any:
        if self.cancel_turns:
            return {"ok": False, "cancelled": True, "label": label}
        return await coro_fn()

    async def emit_beep(self, style: str, **kwargs: Any) -> None:
        self.beeps.append(style)


@pytest.mark.asyncio
async def test_house_mapping_mission_guards_full_sweep_and_auto_disarm(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    store.arm_mission(armed=True)
    # Persists across reload!
    store = SemanticFloorplanStore(tmp_path)
    assert store.snapshot()["mission"]["armed"] is True

    wm = SimpleNamespace(
        pose_x_m=0.0,
        pose_y_m=0.0,
        pose_z_m=0.24,
        pose_yaw_deg=0.0,
        room_type="living room",
        ekf=_FakeEKF(initialized=True),
    )
    patrol = SimpleNamespace(
        snapshot=lambda: {
            "patrol_anchors": [
                {"id": "P1", "x_m": 0.0, "y_m": 0.0, "room": "living room"},
                {"id": "P2", "x_m": 1.2, "y_m": 0.0, "room": "dining nook"},
            ]
        }
    )
    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: b"\xff\xd8\xff\xe0fakejpeg")
    executor = _FakeExecutor(wm)

    async def _fake_vlm(_jpg: bytes) -> dict[str, Any]:
        return {
            "room": "living room" if wm.pose_x_m < 0.6 else "dining nook",
            "floor_under_robot": "grey_rug" if wm.pose_x_m < 0.6 else "timber",
            "floor_zones": [],
            "doors": [{"label": "hallway door", "state": "closed", "bearing_x": -0.9, "approx_dist_m": 2.2, "width_m": 0.85, "connects": "hallway"}],
            "furniture": [{"name": "dining table", "category": "table", "bearing_x": 0.0, "approx_dist_m": 1.4, "w_m": 1.4, "d_m": 0.8, "height_class": "medium"}],
        }

    mission = HouseMappingMission(
        store,
        wm,
        patrol,
        SimpleNamespace(local_vlm_urls=()),
        headings_per_stop=2,
        step_interval_s=0.5,
        idle_min_s=1.0,
        vlm_analyzer=_fake_vlm,
    )

    # Guard checks: low battery, safety hold, recent speech, nearby person
    r_bat = await mission.maybe_step(
        executor=executor, link=link, tel={"posture": "BALANCING", "battery_soc": 18, "targets": []}, is_busy=False, idle_s=20.0, now=10.0
    )
    assert r_bat["acted"] is False and r_bat["reason"] == "low_battery"

    r_tilt = await mission.maybe_step(
        executor=executor, link=link, tel={"posture": "BALANCING", "battery_soc": 80, "targets": []}, is_busy=False, idle_s=20.0, safety_hold=True, now=11.0
    )
    assert r_tilt["acted"] is False and r_tilt["reason"] == "picked_up_safety_hold"

    r_person = await mission.maybe_step(
        executor=executor, link=link, tel={"posture": "BALANCING", "battery_soc": 80, "targets": [{"label": "person", "distance_m": 1.1}]}, is_busy=False, idle_s=20.0, now=12.0
    )
    assert r_person["acted"] is False and r_person["reason"] == "person_close_social_hold"

    # Run sweep to completion (P1 2 headings + casual 0.85m stride + 2 mid-stride headings + final stride + P2 2 headings + complete)
    t_now = 20.0
    completed = False
    for _ in range(16):
        t_now += 3.0
        res = await mission.maybe_step(
            executor=executor,
            link=link,
            tel={"posture": "BALANCING", "battery_soc": 80, "targets": []},
            is_busy=False,
            idle_s=20.0,
            recent_speech_s=999.0,
            on_relocalize=lambda: _async_val({"localized": True, "inliers": 170, "reproj_err_px": 1.0}),
            now=t_now,
        )
        if res.get("kind") == "floorplan_completed":
            completed = True
            break

    assert completed is True
    final_snap = store.snapshot()
    assert final_snap["mission"]["armed"] is False
    assert final_snap["mission"]["status"] == "completed"
    assert final_snap["mission"]["scans_completed"] >= 4
    assert final_snap["mission"]["keyframes_saved"] >= 4
    assert len(final_snap["floor_zones"]) >= 2
    assert len(final_snap["doors"]) >= 1
    assert len(final_snap["furniture"]) >= 1
    assert len(list((tmp_path / "floorplan_capture").glob("*.jpg"))) >= 4
    assert executor.beeps == ["happy"]


@pytest.mark.asyncio
async def test_house_mapping_mission_preempted_by_stop_and_ekf_glance(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    store.arm_mission(armed=True)
    wm = SimpleNamespace(
        pose_x_m=0.0,
        pose_y_m=0.0,
        pose_z_m=0.24,
        pose_yaw_deg=0.0,
        room_type="living room",
        ekf=_FakeEKF(initialized=False),
    )
    patrol = SimpleNamespace(snapshot=lambda: {"patrol_anchors": [{"id": "P1", "x_m": 0.0, "y_m": 0.0, "room": "living room"}]})
    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: b"\xff\xd8\xff\xe0fakejpeg")
    executor = _FakeExecutor(wm)
    mission = HouseMappingMission(store, wm, patrol, SimpleNamespace(local_vlm_urls=()), step_interval_s=0.5, idle_min_s=1.0)

    # First tick with uninitialized EKF waits; after 12s triggers +65° recovery glance
    r1 = await mission.maybe_step(executor=executor, link=link, tel={"posture": "BALANCING", "battery_soc": 80, "targets": []}, is_busy=False, idle_s=20.0, now=10.0)
    assert r1["acted"] is False and r1["reason"] == "waiting_for_ekf_lock"
    r2 = await mission.maybe_step(executor=executor, link=link, tel={"posture": "BALANCING", "battery_soc": 80, "targets": []}, is_busy=False, idle_s=20.0, now=25.0)
    assert r2["acted"] is True and r2["kind"] == "floorplan_vloc_glance"
    assert executor.turn_calls == [65.0]

    # Once EKF locks, STOP preemption cancels heading 1 turn cleanly without advancing heading_idx!
    wm.ekf.initialized = True
    store.update_mission(current_anchor_id="P1", current_heading_idx=1)
    executor.cancel_turns = True
    r3 = await mission.maybe_step(executor=executor, link=link, tel={"posture": "BALANCING", "battery_soc": 80, "targets": []}, is_busy=False, idle_s=20.0, now=30.0)
    assert r3["acted"] is False and r3["reason"] == "preempted_by_stop"
    assert store.snapshot()["mission"]["current_heading_idx"] == 1


async def _async_val(val: dict[str, Any]) -> dict[str, Any]:
    return val


def test_floorplan_semantic_and_mission_http_routes_and_auth(tmp_path: Path) -> None:
    cfg = DroidConfig(
        data_dir=tmp_path,
        api_token="secret-fp-token",
        auto_hunt=False,
        start_simulator=False,
        skip_startup_warmup=True,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/api/floorplan/semantic").status_code == 401
        assert client.post("/api/floorplan/mission", json={"armed": True}).status_code == 401

        hdr = {"Authorization": "Bearer secret-fp-token"}
        r_arm = client.post("/api/floorplan/mission", json={"armed": True, "note": "Next boot map"}, headers=hdr)
        assert r_arm.status_code == 200
        body = r_arm.json()
        assert body["ok"] is True
        assert body["floorplan"]["mission"]["armed"] is True
        assert body["floorplan"]["mission"]["status"] == "armed"

        r_get = client.get("/api/floorplan/semantic", headers=hdr)
        assert r_get.status_code == 200
        assert r_get.json()["floorplan"]["mission"]["armed"] is True


def test_default_boot_patrol_and_voice_stop_start_patrol_reflex(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BENI_AUTO_PATROL", raising=False)
    cfg = DroidConfig.from_env(data_dir=tmp_path)
    assert cfg.auto_patrol_enabled is True

    for phrase in ("stop patrol", "pause patrol", "stop patrolling", "don't patrol"):
        plan = _match_reflex(phrase)
        assert plan is not None and plan.actions[0].cmd == "stop_patrol"
    for phrase in ("start patrol", "resume patrol", "keep patrolling", "continue patrol"):
        plan = _match_reflex(phrase)
        assert plan is not None and plan.actions[0].cmd == "start_patrol"


@pytest.mark.asyncio
async def test_voice_stop_and_start_patrol_preserves_exact_checkpoint(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, auto_patrol_enabled=True, auto_hunt=False, start_simulator=False, skip_startup_warmup=True)
    rt = DroidRuntime(cfg)
    rt.floorplan_store.arm_mission(armed=True)
    rt.floorplan_store.update_mission(visited_anchors=["P1"], current_anchor_id="P2", current_heading_idx=2)

    await rt._handle_patrol_control("stop")
    assert rt.patrol.auto_patrol_enabled is False
    snap_paused = rt.floorplan_store.snapshot()["mission"]
    assert snap_paused["armed"] is False
    assert snap_paused["visited_anchors"] == ["P1"]
    assert snap_paused["current_anchor_id"] == "P2"
    assert snap_paused["current_heading_idx"] == 2

    await rt._handle_patrol_control("start")
    assert rt.patrol.auto_patrol_enabled is True
    snap_resumed = rt.floorplan_store.snapshot()["mission"]
    assert snap_resumed["armed"] is True
    assert snap_resumed["visited_anchors"] == ["P1"]
    assert snap_resumed["current_anchor_id"] == "P2"
    assert snap_resumed["current_heading_idx"] == 2
    await rt.mapping_mission.close()
    await rt.brain.close()
    await rt.world_model.close()
    await rt.speaker_locator.close()
    rt.npc.close()


def test_closed_door_and_solid_wall_path_avoidance() -> None:
    fp = {
        "walls": [{"id": "wall_01", "x1_m": 1.0, "y1_m": -2.0, "x2_m": 1.0, "y2_m": 2.0}],
        "doors": [
            {"id": "d_closed", "label": "bedroom door", "state": "closed", "x_m": 0.0, "y_m": 1.5},
            {"id": "d_open", "label": "dining archway", "state": "open", "x_m": 1.0, "y_m": 0.0},
        ],
    }
    # Heading into closed door is blocked
    blk1, why1 = is_path_blocked_by_closed_door_or_wall(0.0, 0.0, 0.0, 1.4, fp)
    assert blk1 is True and "closed_door" in why1
    # Heading straight through solid wall away from open archway is blocked
    blk2, why2 = is_path_blocked_by_closed_door_or_wall(0.0, 1.5, 2.0, 1.5, fp)
    assert blk2 is True and "solid_wall" in why2
    # Heading through the open archway on that same wall IS allowed!
    blk3, _ = is_path_blocked_by_closed_door_or_wall(0.0, 0.0, 2.0, 0.0, fp)
    assert blk3 is False


@pytest.mark.asyncio
async def test_casual_stride_and_closed_door_detour_in_mission(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    store.arm_mission(armed=True)
    # Place a closed door directly between origin (0,0) and P_blocked (0, 1.4), while P_clear (1.8, 0) is wide open!
    with store._lock:
        store._data["doors"] = [{"id": "door_01", "label": "closed bedroom door", "state": "closed", "x_m": 0.0, "y_m": 1.0}]
        store._save_locked()

    wm = SimpleNamespace(pose_x_m=0.0, pose_y_m=0.0, pose_z_m=0.24, pose_yaw_deg=0.0, room_type="living room", ekf=_FakeEKF(initialized=True), front_hazard={})
    patrol = SimpleNamespace(
        snapshot=lambda: {
            "patrol_anchors": [
                {"id": "P_blocked", "x_m": 0.0, "y_m": 1.4, "room": "bedroom 1"},
                {"id": "P_clear", "x_m": 1.8, "y_m": 0.0, "room": "dining nook"},
            ]
        }
    )
    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: b"\xff\xd8\xff\xe0fakejpeg")

    class _StrideExecutor(_FakeExecutor):
        def __init__(self, world_model: Any) -> None:
            super().__init__(world_model)
            self.speed_scales: list[float] = []

        async def start_map_navigation(self, *, gx: float, gy: float, label: str, waypoints: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
            if waypoints:
                self.speed_scales.append(float(waypoints[0].get("speed_scale", 1.0)))
            return await super().start_map_navigation(gx=gx, gy=gy, label=label, waypoints=waypoints, **kwargs)

    ex = _StrideExecutor(wm)
    mission = HouseMappingMission(
        store, wm, patrol, SimpleNamespace(local_vlm_urls=()), headings_per_stop=2, step_interval_s=0.5, idle_min_s=1.0, casual_speed_scale=0.58, max_stride_m=0.85
    )

    # First step must SKIP P_blocked (closed door) and take a casual <=0.85m stride toward P_clear!
    r1 = await mission.maybe_step(executor=ex, link=link, tel={"posture": "BALANCING", "battery_soc": 85, "targets": []}, is_busy=False, idle_s=10.0, now=10.0)
    assert r1["acted"] is True and r1["kind"] == "floorplan_navigate"
    assert r1["anchor"]["id"] == "P_clear"
    assert r1["stride_m"] <= 0.85
    assert ex.speed_scales == [pytest.approx(0.58)]
    # Next step after a couple-of-steps stride must spin & scan in place BEFORE stepping again!
    r2 = await mission.maybe_step(executor=ex, link=link, tel={"posture": "BALANCING", "battery_soc": 85, "targets": []}, is_busy=False, idle_s=10.0, now=15.0)
    assert r2["acted"] is True and r2["kind"] == "floorplan_scan"


def test_negative_label_filtering_and_semantic_consolidation(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    with store._lock:
        store._data["walls"] = [
            {"id": "w_ext", "kind": "exterior", "x1_m": -2.0, "y1_m": -2.0, "x2_m": 2.0, "y2_m": -2.0, "yaw_deg": 0.0, "length_m": 4.0},
            {"id": "w_int", "kind": "interior", "x1_m": -1.5, "y1_m": 1.0, "x2_m": 1.5, "y2_m": 1.0, "yaw_deg": 0.0, "length_m": 3.0},
        ]
        store._data["house_axis_deg"] = 0.0
        store._data["envelope_uv"] = [-2.0, 2.0, -2.0, 2.0]
        store._data["mission"]["scans_completed"] = 30
        store._data["windows"] = [
            {"id": "win_1", "label": "no window visible", "x_m": 0.0, "y_m": -2.0, "wall_yaw_deg": 0.0, "width_m": 1.8, "observations": 17},
            {"id": "win_2", "label": "interior window", "x_m": 0.0, "y_m": 1.0, "wall_yaw_deg": 0.0, "width_m": 1.5, "observations": 12},
            {"id": "win_3", "label": "large panoramic window", "x_m": -0.3, "y_m": -2.0, "wall_yaw_deg": 0.0, "width_m": 1.6, "observations": 15},
            {"id": "win_4", "label": "large window", "x_m": 0.7, "y_m": -2.0, "wall_yaw_deg": 0.0, "width_m": 1.4, "observations": 10},
        ]
        store._data["doors"] = [
            {"id": "door_1", "label": "entrance archway", "state": "closed", "x_m": 0.1, "y_m": -2.0, "wall_yaw_deg": 0.0, "width_m": 0.9, "observations": 10},
            {"id": "door_2", "label": "doorway leading to another room (implied)", "state": "closed", "x_m": 0.5, "y_m": 1.0, "wall_yaw_deg": 0.0, "width_m": 0.9, "observations": 4},
            {"id": "door_3", "label": "storage hatch/opening", "state": "closed", "x_m": -0.8, "y_m": 1.0, "wall_yaw_deg": 0.0, "width_m": 0.8, "observations": 3},
            {"id": "door_4", "label": "hallway door", "state": "open", "x_m": -0.6, "y_m": 1.0, "wall_yaw_deg": 0.0, "width_m": 0.9, "observations": 8},
        ]
        store._data["floor_zones"] = [
            {"id": "f1", "material": "grey_rug", "room": "living room", "x_m": -0.4, "y_m": -0.2, "radius_m": 1.1, "observations": 20},
            {"id": "f2", "material": "grey_rug", "room": "living room", "x_m": 0.4, "y_m": 0.1, "radius_m": 1.2, "observations": 18},
            {"id": "f3", "material": "dark_carpet", "room": "living room", "x_m": 0.0, "y_m": 0.5, "radius_m": 1.2, "observations": 12},
        ]
        store._data["furniture"] = [
            {"id": "fn1", "name": "grey sofa", "category": "sofa", "x_m": 0.0, "y_m": 0.6, "w_m": 1.4, "d_m": 0.6, "yaw_deg": 0.0, "observations": 10},
            {"id": "fn2", "name": "grey sofa", "category": "sofa", "x_m": 0.9, "y_m": 0.5, "w_m": 1.4, "d_m": 0.6, "yaw_deg": 90.0, "observations": 8},
            {"id": "fn3", "name": "noise chair", "category": "chair", "x_m": -1.2, "y_m": -0.5, "w_m": 0.5, "d_m": 0.5, "yaw_deg": 0.0, "observations": 1},
        ]
        store._save_locked()

    summary = store.consolidate_semantics(prune_noise=True)
    snap = store.snapshot()
    # 1 merged front exterior window ("no window visible" & "interior window" stripped!)
    assert len(snap["windows"]) == 1
    assert snap["windows"][0]["observations"] == 25
    # Only the real interior hallway door survives (window-overlapping door, implied, hatch all removed!)
    assert len(snap["doors"]) == 1
    assert snap["doors"][0]["label"] == "hallway door"
    # 2 overlapping grey_rug zones collapse into 1 + 1 dark_carpet = 2 total
    assert len(snap["floor_zones"]) == 2
    # 2 overlapping sofas collapse into 1, and 1-shot noise chair pruned!
    assert len(snap["furniture"]) == 1
    assert snap["furniture"][0]["name"] == "grey sofa" and snap["furniture"][0]["observations"] == 18
    assert summary["after"]["furniture"] == 1
