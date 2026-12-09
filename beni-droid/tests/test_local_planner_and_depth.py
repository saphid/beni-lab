"""Unit tests for Phase 1: 2.5D Metric Depth Traversability, Frame-A Clutter Memory, MPPI Local Planner & Adaptive Rug Gait."""

from __future__ import annotations

import math

import numpy as np

from beni_droid.local_planner import (
    CLIMB_STANCE_HEIGHT,
    DEFAULT_STANCE_HEIGHT,
    NUM_DEPTH_SECTORS,
    RUG_STANCE_HEIGHT,
    AdaptiveGaitController,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
    compute_traversability_from_metric_depth,
)
from beni_droid.sdk_protocol import NAV_FLAG_AUTO_JUMP, NAV_FLAG_OBSTACLE_AVOIDANCE


def _make_flat_floor_depth(h: int = 120, w: int = 160, *, cam_h: float = 0.24, wall_dist_m: float = 3.2) -> tuple[np.ndarray, float, float, float, float]:
    """Synthesize exact metric pinhole depth for an open flat room floor (`z=0`) with far walls."""
    fx = w * 0.50
    fy = fx
    cx = w * 0.50
    cy = h * 0.50
    vv = np.arange(h, dtype=np.float32)[:, None]
    y_cam = (vv - cy) / fy  # > 0 below horizon
    depth = np.full((h, w), wall_dist_m, dtype=np.float32)
    below = y_cam > 0.04
    floor_d = np.where(below, cam_h / np.maximum(0.04, y_cam), wall_dist_m)
    depth = np.minimum(depth, floor_d).astype(np.float32)
    return depth, fx, fy, cx, cy


def test_metric_depth_open_floor_is_clear() -> None:
    depth, fx, fy, cx, cy = _make_flat_floor_depth()
    res = compute_traversability_from_metric_depth(depth, fx=fx, fy=fy, cx=cx, cy=cy)
    assert res["ok"] is True
    assert len(res["sector_clearance_m"]) == NUM_DEPTH_SECTORS
    assert res["min_front_m"] >= 2.5
    assert res["climbable_front"] is False


def test_metric_depth_detects_tall_obstacle_and_finds_open_left_gap() -> None:
    depth, fx, fy, cx, cy = _make_flat_floor_depth()
    # Place a tall obstacle (toy garage / sofa corner) at 0.65 m across center + right (u >= 40%)
    # Rows 35%..85% span z_h from ~0.04 m to ~0.36 m at d=0.65 m!
    depth[42:102, 62:155] = 0.65
    res = compute_traversability_from_metric_depth(depth, fx=fx, fy=fy, cx=cx, cy=cy)
    assert res["ok"] is True
    assert res["min_front_m"] <= 0.72
    assert res["climbable_front"] is False
    # Left side (positive angle deg in robot Frame A) is wide open!
    assert res["best_gap_deg"] > 12.0
    assert res["best_gap_clearance_m"] >= 2.0
    assert len(res["obstacle_points_local"]) >= 4


def test_metric_depth_distinguishes_climbable_4cm_rug_lip() -> None:
    depth, fx, fy, cx, cy = _make_flat_floor_depth(h=180, w=240, wall_dist_m=3.0)
    # Place a 4 cm tall rug lip at d = 0.58 m across center:
    # z_h = 0.24 - ((v - cy) / fy) * d -> for z_h in [0.03, 0.055] at d=0.58, (v-cy)/fy in [0.319, 0.362]
    v_top = int(round(cy + 0.319 * fy))
    v_bot = int(round(cy + 0.362 * fy))
    depth[v_top : v_bot + 1, 70:170] = 0.58
    res = compute_traversability_from_metric_depth(depth, fx=fx, fy=fy, cx=cx, cy=cy)
    assert res["ok"] is True
    assert res["min_front_m"] >= 1.5  # No tall blocking wall!
    assert res["climbable_front"] is True
    assert res["climbable_lip_dist_m"] <= 0.70


def test_local_obstacle_memory_stamps_decays_and_ray_clears() -> None:
    mem = LocalObstacleMemory(cell_size_m=0.10, ttl_s=180.0)
    t0 = 1000.0
    # Stamp a depth obstacle at (fwd=0.8m, left=0.0m) while facing +X (yaw=0)
    snap_obs = DepthTraversabilitySnapshot(
        ts=t0,
        valid=True,
        obstacle_points_local=[(0.80, 0.0)],
        free_rays_local=[],
    )
    mem.stamp_depth_frame(0.0, 0.0, 0.0, snap_obs, now=t0)
    pts, wts = mem.active_points(now=t0 + 5.0)
    assert len(pts) == 1
    assert abs(float(pts[0, 0]) - 0.80) <= 0.11

    # Free depth ray confirms that toy moved away -> clears depth cell cleanly
    snap_free = DepthTraversabilitySnapshot(
        ts=t0 + 10.0,
        valid=True,
        obstacle_points_local=[],
        free_rays_local=[(0.0, 2.2)],
    )
    for dt_i in range(4):
        mem.stamp_depth_frame(0.0, 0.0, 0.0, snap_free, now=t0 + 10.0 + dt_i)
    pts_after, _ = mem.active_points(now=t0 + 15.0)
    assert len(pts_after) == 0

    # Physical stall bump is protected from immediate ray-clearing for 30 s, then expires after TTL
    ox, oy = mem.stamp_stall_point(1.0, 0.5, 90.0, dist_m=0.35, now=t0 + 20.0)
    assert abs(ox - 1.0) <= 0.05 and abs(oy - 0.85) <= 0.05
    pts_stall, _ = mem.active_points(now=t0 + 25.0)
    assert len(pts_stall) == 1
    pts_expired, _ = mem.active_points(now=t0 + 250.0)
    assert len(pts_expired) == 0


def test_mppi_planner_routes_around_center_obstacle_and_memory_and_geofence() -> None:
    planner = MPPIGridPlanner()

    # 1. Obstacle dead-ahead in center sectors [8..13] at 0.45 m, left sectors wide open (3.0 m)
    sec_clr = [3.0] * NUM_DEPTH_SECTORS
    for i in range(6, 13):  # right & center blocked
        sec_clr[i] = 0.45
    depth_snap = DepthTraversabilitySnapshot(
        ts=10.0,
        valid=True,
        sector_clearance_m=tuple(sec_clr),
        min_front_m=0.45,
        best_gap_deg=28.0,
        best_gap_clearance_m=3.0,
    )
    dec = planner.plan(
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw_deg=0.0,
        goal_x=2.0,
        goal_y=0.0,
        depth_snap=depth_snap,
        now=10.0,
    )
    # Should curve LEFT (+turn in Frame-A CCW) around the center/right obstacle!
    assert dec.cmd_turn > 0.15
    assert dec.cmd_ly > 0.20

    # 2. Clutter memory prevents repeat bump even when depth snapshot is temporarily absent
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.45, now=20.0)
    mem.stamp_world_point(0.45, -0.15, weight=1.3, source="stall_bump", now=20.0)
    dec_mem = planner.plan(
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw_deg=0.0,
        goal_x=1.8,
        goal_y=0.0,
        obstacle_memory=mem,
        now=22.0,
    )
    assert dec_mem.cmd_turn > 0.15  # curves left around memorized stall point!

    # 3. Hard geofence prevents ANY point of the selected trajectory from crossing x < 0.0!
    def _geo(x: float, y: float, room: str) -> tuple[bool, str]:
        return (x >= 0.0, "ok" if x >= 0.0 else "forbidden_west")

    dec_geo_u = planner.plan(
        cur_x=0.15,
        cur_y=0.0,
        cur_yaw_deg=180.0,  # facing west with 15cm margin -> curves safely along boundary without crossing!
        goal_x=-1.5,
        goal_y=0.0,
        geofence_fn=_geo,
        now=30.0,
    )
    assert all(px >= 0.0 for px, _ in dec_geo_u.path_preview_xy)

    dec_geo_edge = planner.plan(
        cur_x=0.01,
        cur_y=0.0,
        cur_yaw_deg=180.0,  # nose right on forbidden west boundary -> must pivot or reverse!
        goal_x=-1.5,
        goal_y=0.0,
        geofence_fn=_geo,
        now=31.0,
    )
    assert dec_geo_edge.cmd_ly <= 0.05
    assert all(px >= 0.0 for px, _ in dec_geo_edge.path_preview_xy)

    # 4. P0 Council regression: when EVERY rollout is denied (e.g. boxed in / geofence fails everywhere),
    # MPPI MUST fail closed with neutral (0.0, 0.0) instead of dispatching a hard-blocked rollout!
    dec_all_denied = planner.plan(
        cur_x=-0.50,
        cur_y=0.0,
        cur_yaw_deg=0.0,
        goal_x=2.0,
        goal_y=0.0,
        geofence_fn=lambda x, y, r: (False, "denied"),
        now=32.0,
    )
    assert dec_all_denied.blocked is True
    assert dec_all_denied.cmd_ly == 0.0
    assert dec_all_denied.cmd_turn == 0.0

    # 5. Council R2 regression: room-only geofence (no metric bound) rejects disallowed target_room!
    dec_room_denied = planner.plan(
        cur_x=0.5,
        cur_y=0.5,
        cur_yaw_deg=0.0,
        goal_x=1.5,
        goal_y=0.5,
        geofence_fn=lambda x, y, room: (room in ("living room", "kitchen"), f"room:{room}"),
        target_room="bedroom",
        now=33.0,
    )
    assert dec_room_denied.blocked is True
    assert dec_room_denied.cmd_ly == 0.0
    assert dec_room_denied.cmd_turn == 0.0


def test_adaptive_gait_4_tier_rug_escalation_and_child_safety() -> None:
    gait = AdaptiveGaitController()
    t = 100.0
    gait.reset(x_m=0.0, y_m=0.0, yaw_deg=0.0, now=t)

    # Tier 0: Normal smooth rolling
    d0 = gait.update(
        cmd_ly=0.55, cmd_turn=0.0, vel_mps=0.25, vis_flow=5.5, vis_stalled_s=0.0,
        x_m=0.10, y_m=0.0, yaw_deg=0.0, dt=0.1, now=t + 0.1,
    )
    assert d0.tier == 0
    assert abs(d0.height - DEFAULT_STANCE_HEIGHT) < 0.02
    assert d0.speed_gear == "standard"

    # Tier 1: High-friction rug slip -> raises stance to 0.82 + SPORT + curved arcs!
    d1 = d0
    for step in range(1, 10):
        d1 = gait.update(
            cmd_ly=0.60, cmd_turn=0.0, vel_mps=0.01, vis_flow=0.4, vis_stalled_s=0.60,
            x_m=0.10, y_m=0.0, yaw_deg=0.0, dt=0.1, now=t + 0.1 + step * 0.1,
        )
    assert d1.tier == 1
    assert abs(d1.height - RUG_STANCE_HEIGHT) < 0.02
    assert d1.speed_gear == "sport"
    assert d1.prefer_curved_arc is True

    # Tier 2: Climbable rug lip FAILS CLOSED by default and when battery/person evidence is missing!
    lip_snap = DepthTraversabilitySnapshot(
        ts=t + 1.5, valid=True, min_front_m=1.6, climbable_front=True, climbable_lip_dist_m=0.45, climbable_landing_clear_m=1.6
    )
    d2_default_off = gait.update(
        cmd_ly=0.60, cmd_turn=0.0, vel_mps=0.05, vis_flow=1.0, vis_stalled_s=0.4,
        x_m=0.11, y_m=0.0, yaw_deg=0.0, dt=0.1, depth_snap=lip_snap, battery_soc=None, person_close_m=None, now=t + 1.45,
    )
    assert d2_default_off.tier == 2
    assert d2_default_off.nav_flag == NAV_FLAG_OBSTACLE_AVOIDANCE

    # Only when explicitly allowed AND known battery >= 30% AND known person >= 1.5m -> AUTO_JUMP!
    d2_safe = gait.update(
        cmd_ly=0.60, cmd_turn=0.0, vel_mps=0.05, vis_flow=1.0, vis_stalled_s=0.4,
        x_m=0.11, y_m=0.0, yaw_deg=0.0, dt=0.1, depth_snap=lip_snap, battery_soc=65, person_close_m=2.5,
        allow_auto_jump=True, now=t + 1.5,
    )
    assert d2_safe.tier == 2
    assert abs(d2_safe.height - CLIMB_STANCE_HEIGHT) < 0.02
    assert d2_safe.nav_flag == NAV_FLAG_AUTO_JUMP

    # Child nearby (0.9 m) -> NEVER enables AUTO_JUMP even when opted in!
    d2_child = gait.update(
        cmd_ly=0.60, cmd_turn=0.0, vel_mps=0.05, vis_flow=1.0, vis_stalled_s=0.4,
        x_m=0.11, y_m=0.0, yaw_deg=0.0, dt=0.1, depth_snap=lip_snap, battery_soc=65, person_close_m=0.90,
        allow_auto_jump=True, now=t + 1.6,
    )
    assert d2_child.tier == 2
    assert d2_child.nav_flag == NAV_FLAG_OBSTACLE_AVOIDANCE

    # Tier 3: Zero progress for >= 3.5 s -> fast abort into System-2 Unstick!
    d3 = d2_child
    for step in range(40):
        d3 = gait.update(
            cmd_ly=0.65, cmd_turn=0.5, vel_mps=0.0, vis_flow=0.2, vis_stalled_s=1.2,
            x_m=0.11, y_m=0.0, yaw_deg=0.0, dt=0.1, now=t + 1.7 + step * 0.1,
        )
    assert d3.tier == 3
    assert d3.abort_for_unstick is True


def test_depth_floor_scale_calibration_and_mppi_non_imprisonment() -> None:
    """Real-world regression: wide-lens depth scale self-calibrates on floor & 138 depth dots never freeze MPPI."""
    # 1. Synthetic wide-lens depth map overestimated by ~2.3x (matching Depth-Anything-V2 on Beni's 90.2 deg lens)
    h, w = 96, 128
    fx, fy, cx, cy = 64.0, 64.0, 64.0, 48.0
    cam_h = 0.21
    pitch_deg = 10.5
    pr = math.radians(pitch_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    y_cam = (vv - cy) / fy
    ray_dz = sp - y_cam * cp
    # True floor distance where ray points down; true box obstacle at 1.1m in center!
    true_d = np.where(ray_dz < -0.05, -cam_h / np.minimum(-0.05, ray_dz), 4.0).astype(np.float32)
    true_d[36:72, 48:80] = 1.10  # real obstacle at 1.1m ahead
    # Simulate 2.3x wide-lens raw depth overestimate
    raw_wide = true_d * 2.30

    res = compute_traversability_from_metric_depth(
        raw_wide,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        cam_height_m=cam_h,
        pitch_deg=pitch_deg,
        auto_calibrate_floor_scale=True,
    )
    assert res["ok"] is True
    assert 0.80 <= res["min_front_m"] <= 1.45
    assert len(res["obstacle_points_local"]) >= 4

    # 2. 138 noisy depth memory cells in a ring around Beni MUST NOT self-imprison MPPI when live depth is open!
    mem = LocalObstacleMemory()
    now = 500.0
    for i in range(138):
        ang = (i / 138.0) * 2.0 * math.pi
        r = 0.24 + (i % 5) * 0.07
        mem.stamp_world_point(math.cos(ang) * r, math.sin(ang) * r, weight=0.86, source="depth", now=now)
    open_depth = DepthTraversabilitySnapshot(ts=now, valid=True, min_front_m=3.0)
    planner = MPPIGridPlanner()
    dec = planner.plan(
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw_deg=0.0,
        goal_x=1.4,
        goal_y=0.0,
        depth_snap=open_depth,
        obstacle_memory=mem,
        now=now,
    )
    assert dec.blocked is False
    assert dec.cmd_ly > 0.0
