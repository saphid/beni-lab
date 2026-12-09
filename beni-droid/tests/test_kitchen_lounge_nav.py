"""Offline verification & 50-seed closed-loop simulator tests for Kitchen <-> Lounge navigation.

Directly implements all 6 offline verification gates recommended by the forensic hardware audit:
  1. Floorplan A* route geometry (hard furniture, wall clearance, no close via-points, fail-closed).
  2. EKF linear process noise + moving 2-frame consensus re-anchor + single-outlier immunity.
  3. Latency-compensated VLoc fusion at 60 deg/s with 0.35 s fix lag (< 5 deg post-update error).
  4. Visual optical-flow yaw sign, <= 15% error up to 15 deg, and >= 22 deg saturation rejection.
  5. 50-seed closed-loop unicycle simulation through a 0.55 m kitchen doorway slot (command lag,
     150 ms ray-cast depth, 300 ms noisy VLoc, under-reading/dropped flow -> <75s, >=0.12m clearance,
     <=6 turn-sign flips per 10s, zero reverse).
  6. Phase 1b doorway pose replay (zero MPPI-to-pivot cycling).
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from beni_droid.floorplan_mapper import (
    _point_hits_furniture,
    _point_to_segment_dist,
    plan_floorplan_waypoints,
)
from beni_droid.local_planner import (
    NUM_DEPTH_SECTORS,
    SECTOR_ANGLES_DEG,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
    wrap_angle_deg,
)
from beni_droid.navigator import NavStepState, compute_nav_control_step
from beni_droid.pose_ekf import PoseEKF
from beni_droid.visual_reflex import estimate_motion


def _house_fixture(*, slot_width_m: float = 0.65) -> tuple[dict[str, Any], Any]:
    """Fixture matching real house walls (`wall_01`..`wall_04`) with kids' table creating a doorway slot."""
    # Wall 04 east end is at (1.64, 0.91). Place kids' table east of the slot so gap = slot_width_m!
    # Table width=0.70, depth=0.60, yaw=0 -> west edge is at table_x - 0.35.
    table_x = 1.64 + slot_width_m + 0.35
    fp = {
        "walls": [
            {"id": "wall_01", "x1_m": 2.95, "y1_m": -2.40, "x2_m": 3.50, "y2_m": 2.90},
            {"id": "wall_02", "x1_m": 2.95, "y1_m": -2.40, "x2_m": -2.20, "y2_m": -1.80},
            {"id": "wall_04", "x1_m": 1.64, "y1_m": 0.91, "x2_m": -0.90, "y2_m": 1.54},
            {"id": "wall_06", "x1_m": 3.50, "y1_m": 2.90, "x2_m": -1.40, "y2_m": 3.10},
        ],
        "doors": [],
        "furniture": [
            {
                "id": "kids_table",
                "name": "kids table",
                "category": "table",
                "x_m": round(table_x, 3),
                "y_m": 1.35,
                "w_m": 0.70,
                "d_m": 0.60,
                "yaw_deg": 0.0,
                "blocks_floor": True,
            },
            {
                "id": "sofa",
                "name": "grey sofa",
                "category": "sofa",
                "x_m": 0.65,
                "y_m": 0.35,
                "w_m": 1.40,
                "d_m": 0.75,
                "yaw_deg": 14.0,
                "blocks_floor": True,
            },
        ],
    }
    axis = math.radians(76.0)
    ux, uy = math.sin(axis), -math.cos(axis)

    def geofence(x: float, y: float, room: str = "") -> tuple[bool, str]:
        u = x * ux + y * uy
        return (u >= -1.20), f"u={u:.2f}"

    return fp, geofence


def _ray_segment_dist(ox: float, oy: float, dx: float, dy: float, ax: float, ay: float, bx: float, by: float) -> float | None:
    vx, vy = bx - ax, by - ay
    denom = dx * vy - dy * vx
    if abs(denom) < 1e-8:
        return None
    wx, wy = ax - ox, ay - oy
    t = (wx * vy - wy * vx) / denom
    u = (wx * dy - wy * dx) / denom
    if t > 0.02 and 0.0 <= u <= 1.0:
        return t
    return None


def _raycast_depth(
    x: float,
    y: float,
    yaw_deg: float,
    segments: list[tuple[float, float, float, float]],
    *,
    ts: float,
    rng: random.Random,
) -> DepthTraversabilitySnapshot:
    sec_clr: list[float] = []
    obs_pts: list[tuple[float, float]] = []
    free_rays: list[tuple[float, float]] = []
    for ang_deg in SECTOR_ANGLES_DEG:
        ray_rad = math.radians(yaw_deg + float(ang_deg))
        dx, dy = math.cos(ray_rad), math.sin(ray_rad)
        best = 3.5
        for ax, ay, bx, by in segments:
            d = _ray_segment_dist(x, y, dx, dy, ax, ay, bx, by)
            if d is not None and d < best:
                best = d
        best = max(0.14, min(3.5, best + rng.gauss(0.0, 0.015)))
        sec_clr.append(round(best, 3))
        if best < 2.35 and abs(float(ang_deg)) <= 42.0:
            rad = math.radians(float(ang_deg))
            obs_pts.append((round(best * math.cos(rad), 3), round(best * math.sin(rad), 3)))
        free_rays.append((round(float(ang_deg), 1), round(max(0.15, best - 0.12), 3)))
    min_front = min(sec_clr[6:15])
    best_i = max(range(1, NUM_DEPTH_SECTORS - 1), key=lambda i: min(sec_clr[i - 1], sec_clr[i], sec_clr[i + 1]))
    return DepthTraversabilitySnapshot(
        ts=ts,
        valid=True,
        source="depth_anything_v2",
        sector_clearance_m=tuple(sec_clr),
        sector_lip_m=tuple([3.0] * NUM_DEPTH_SECTORS),
        sector_cliff_risk=tuple([0.0] * NUM_DEPTH_SECTORS),
        min_front_m=round(min_front, 3),
        best_gap_deg=float(SECTOR_ANGLES_DEG[best_i]),
        best_gap_clearance_m=min(sec_clr[best_i - 1 : best_i + 2]),
        obstacle_points_local=obs_pts,
        free_rays_local=free_rays,
        latency_ms=150.0,
    )


def _floorplan_to_segments(fp: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    segs: list[tuple[float, float, float, float]] = []
    for w in fp["walls"]:
        segs.append((float(w["x1_m"]), float(w["y1_m"]), float(w["x2_m"]), float(w["y2_m"])))
    for f in fp["furniture"]:
        if not f.get("blocks_floor", True):
            continue
        fx, fy = float(f["x_m"]), float(f["y_m"])
        hw, hd = 0.5 * float(f["w_m"]), 0.5 * float(f["d_m"])
        yaw = math.radians(float(f.get("yaw_deg", 0.0)))
        c, s = math.cos(yaw), math.sin(yaw)
        corners = []
        for lx, ly in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)):
            corners.append((fx + lx * c - ly * s, fy + lx * s + ly * c))
        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[(i + 1) % 4]
            segs.append((ax, ay, bx, by))
    return segs


# ---- TEST 1: Route geometry & fail-closed A* ----
def test_1_route_geometry_and_fail_closed() -> None:
    fp, geo = _house_fixture(slot_width_m=0.80)
    furns = fp["furniture"]
    for sx, sy, gx, gy, rm in [
        (1.62, 0.56, 0.05, 2.15, "kitchen"),
        (0.05, 2.15, -0.60, -0.95, "living room"),
    ]:
        wps = plan_floorplan_waypoints(sx, sy, gx, gy, fp, target_room=rm, geofence_fn=geo)
        assert len(wps) >= 2, f"Expected multi-waypoint route around wall_04, got {wps}"
        # No via-point < 0.50 m from start
        for wp in wps[:-1]:
            assert math.hypot(wp["x_m"] - sx, wp["y_m"] - sy) >= 0.50
        # Every segment >= 0.24 m from walls and outside furniture
        pts = [(sx, sy)] + [(w["x_m"], w["y_m"]) for w in wps]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            steps = max(4, int(math.hypot(bx - ax, by - ay) / 0.08))
            for k in range(1, steps):
                px = ax + (bx - ax) * (k / steps)
                py = ay + (by - ay) * (k / steps)
                wd = min(_point_to_segment_dist(px, py, w["x1_m"], w["y1_m"], w["x2_m"], w["y2_m"])[0] for w in fp["walls"])
                assert wd >= 0.24, f"Segment grazed wall ({wd:.2f}m) at ({px:.2f},{py:.2f})"
                assert not _point_hits_furniture(px, py, furns, margin_m=0.10), f"Segment hit furniture at ({px:.2f},{py:.2f})"

    # Fail closed when goal is unreachable (outside geofence or sealed across the full opening)
    assert plan_floorplan_waypoints(1.62, 0.56, -2.50, 0.0, fp, target_room="hallway", geofence_fn=geo) == []
    sealed_fp, sealed_geo = _house_fixture(slot_width_m=0.10)
    sealed_fp["furniture"].append(
        {"id": "seal", "name": "barrier", "category": "table", "x_m": 2.45, "y_m": 1.15, "w_m": 1.80, "d_m": 0.60, "yaw_deg": 0.0, "blocks_floor": True}
    )
    assert plan_floorplan_waypoints(1.62, 0.56, 0.05, 2.15, sealed_fp, target_room="kitchen", geofence_fn=sealed_geo) == []


# ---- TEST 2: EKF linear process noise + moving 2-frame consensus + single-outlier immunity ----
def test_2_ekf_linear_yaw_noise_and_moving_consensus() -> None:
    ekf = PoseEKF()
    ekf.reset_pose(1.80, 0.65, 90.0, sigma_xy_m=0.05, sigma_yaw_deg=5.0)
    # 100 deg of turning in 3 deg steps (33 steps) -> linear variance accumulation keeps sigma_yaw >= 15 deg!
    for _ in range(34):
        ekf.predict(ds_m=0.0, dyaw_deg=3.0, is_stationary=False)
    assert ekf.sigma_yaw_deg >= 15.0, f"Expected sigma_yaw >= 15 deg after 102 deg turn, got {ekf.sigma_yaw_deg:.1f}"

    # A 48-inlier fix 60 deg off is accepted directly OR on 2nd agreeing fix re-anchors cleanly
    ekf2 = PoseEKF()
    ekf2.reset_pose(1.80, 0.65, 90.0, sigma_xy_m=0.04, sigma_yaw_deg=3.0)
    r1 = ekf2.update_pnp(x_m=1.82, y_m=0.66, yaw_deg=150.0, inliers=48, reproj_err_px=2.6, is_stationary=False)
    if not r1["accepted"]:
        r2 = ekf2.update_pnp(x_m=1.84, y_m=0.67, yaw_deg=152.0, inliers=45, reproj_err_px=2.6, is_stationary=False)
        assert r2["accepted"] and r2["reason"] == "moving_consensus_reanchor"
    assert abs(wrap_angle_deg(ekf2.yaw_deg - 150.0)) < 12.0

    # A single 20-inlier outlier 150 deg off MUST NOT move the EKF state!
    ekf3 = PoseEKF()
    ekf3.reset_pose(1.80, 0.65, 90.0, sigma_xy_m=0.05, sigma_yaw_deg=4.0)
    r_bad = ekf3.update_pnp(x_m=1.80, y_m=0.65, yaw_deg=-120.0, inliers=20, reproj_err_px=2.5, is_stationary=False)
    assert r_bad["accepted"] is False
    assert abs(wrap_angle_deg(ekf3.yaw_deg - 90.0)) < 0.1


# ---- TEST 3: Latency-compensated VLoc at 60 deg/s with 0.35 s lag ----
def test_3_vloc_latency_compensation() -> None:
    ekf = PoseEKF()
    t0 = 100.0
    ekf.reset_pose(1.50, 0.50, 40.0, sigma_xy_m=0.05, sigma_yaw_deg=4.0)
    ekf._odom_history.clear()
    ekf._record_odom_history(mono_ts=t0)

    # Robot turns at 60 deg/s for 0.35 s (+21 deg -> true yaw = 61 deg at t0+0.35)
    # Flow under-reads slightly (10%) -> EKF predicts +18.9 deg -> 58.9 deg
    for step in range(1, 8):
        mt = t0 + step * 0.05
        ekf.predict(ds_m=0.0, dyaw_deg=3.0 * 0.90, is_stationary=False, now_mono=mt)

    # VLoc fix captured at t0 (true yaw=40.0 deg) arrives at t0 + 0.35 s!
    res = ekf.update_pnp(
        x_m=1.50,
        y_m=0.50,
        yaw_deg=40.0,
        inliers=60,
        reproj_err_px=1.8,
        is_stationary=False,
        capture_ts_mono=t0,
    )
    assert res["accepted"] is True
    true_yaw_now = 61.0
    err = abs(wrap_angle_deg(ekf.yaw_deg - true_yaw_now))
    assert err < 5.0, f"Latency-compensated yaw error {err:.2f} deg >= 5 deg (ekf={ekf.yaw_deg:.1f})"


# ---- TEST 4: Visual flow sign, accuracy <= 15% up to 15 deg, and >= 22 deg rejection ----
def test_4_visual_flow_accuracy_and_saturation_guard() -> None:
    # Build a synthetic non-periodic textured room horizon image (width=120, height=90, HFOV=90.2 deg)
    rng = np.random.default_rng(42)
    h, w = 90, 120
    hfov = 90.2
    pano_w = 360
    # Non-periodic random widths (walls, doors, cupboards, fridge) so large shifts never alias!
    col_profile = np.zeros(pano_w, dtype=np.float32)
    pos = 0
    while pos < pano_w:
        span = int(rng.integers(5, 22))
        col_profile[pos : min(pano_w, pos + span)] = float(rng.uniform(25, 235))
        pos += span
    pano = np.tile(col_profile[None, :], (h, 1)) + rng.normal(0.0, 3.0, (h, pano_w)).astype(np.float32)
    pano = np.clip(pano, 0, 255)

    def render_yaw(yaw_deg: float) -> np.ndarray:
        # Turning LEFT (+yaw) shifts scene RIGHT in camera image -> sample lower pano index
        shift_px = (yaw_deg / hfov) * w
        cx0 = 120.0 - shift_px
        xs = np.clip(np.arange(w, dtype=np.float32) + cx0, 0, pano_w - 1)
        x0 = np.floor(xs).astype(int)
        x1 = np.minimum(pano_w - 1, x0 + 1)
        a = xs - x0
        return (1.0 - a)[None, :] * pano[:, x0] + a[None, :] * pano[:, x1]

    img0 = render_yaw(0.0)
    for true_dyaw in (-14.0, -8.0, 6.0, 12.0, 15.0):
        img1 = render_yaw(true_dyaw)
        mot = estimate_motion(img0, img1, hfov_deg=hfov)
        assert mot.confidence >= 0.50
        assert (mot.yaw_delta_deg > 0) == (true_dyaw > 0), f"Wrong sign for {true_dyaw}: {mot.yaw_delta_deg}"
        rel_err = abs(mot.yaw_delta_deg - true_dyaw) / abs(true_dyaw)
        assert rel_err <= 0.15, f"Flow error {rel_err:.1%} > 15% for {true_dyaw} deg (got {mot.yaw_delta_deg:.2f})"

    # Saturated >= 22 deg jump MUST be flagged invalid!
    img_sat = render_yaw(24.0)
    mot_sat = estimate_motion(img0, img_sat, hfov_deg=hfov)
    assert mot_sat.confidence == 0.0 and mot_sat.yaw_delta_deg == 0.0


# ---- TEST 5: 50-seed closed-loop unicycle sim through a 0.55 m doorway slot ----
def test_5_closed_loop_50_seed_doorway_navigation() -> None:
    fp, geo = _house_fixture(slot_width_m=0.55)
    segs = _floorplan_to_segments(fp)
    planner = MPPIGridPlanner()

    # Taught gate chain through the 0.55 m slot between wall_04 end (1.64, 0.91) and table west edge (2.19, 1.35)
    # Slot center is around x=1.915, y=1.15
    waypoints = [
        {"x_m": 1.91, "y_m": 0.65, "kind": "gate", "tol_m": 0.25, "speed_scale": 0.85},
        {"x_m": 1.91, "y_m": 1.48, "kind": "gate", "tol_m": 0.25, "speed_scale": 0.80},
        {"x_m": 0.20, "y_m": 2.10, "kind": "goal", "tol_m": 0.28, "speed_scale": 1.0},
    ]

    for seed in range(50):
        rng = random.Random(1000 + seed)
        # True robot pose (starts south of doorway with varied heading)
        tx = 1.65 + rng.uniform(-0.12, 0.12)
        ty = 0.45 + rng.uniform(-0.10, 0.10)
        tyaw = 20.0 + rng.uniform(-35.0, 55.0)
        v_act = 0.0
        w_act = 0.0  # deg/s

        ekf = PoseEKF()
        ekf.reset_pose(tx, ty, tyaw, sigma_xy_m=0.05, sigma_yaw_deg=4.0)
        ekf._odom_history.clear()
        ekf._record_odom_history(mono_ts=0.0)

        obs_mem = LocalObstacleMemory()
        st = NavStepState(wp_idx=0, last_wp_xy=(tx, ty))
        dt = 0.05
        now = 0.0
        tau = 0.14  # first-order command lag (matching filter_param=0.14)

        pending_depth: list[tuple[float, float, DepthTraversabilitySnapshot]] = []
        pending_vloc: list[tuple[float, float, float, float, float]] = []
        latest_depth = _raycast_depth(tx, ty, tyaw, segs, ts=0.0, rng=rng)
        latest_depth_yaw = tyaw
        min_obs_dist = 9.9
        turn_flip_times: list[float] = []
        prev_turn_sign = 0
        arrived = False

        for tick in range(int(75.0 / dt)):
            now = tick * dt
            # Deliver delayed depth scans (150 ms latency)
            while pending_depth and pending_depth[0][0] <= now:
                _, cap_yaw, snap = pending_depth.pop(0)
                latest_depth = snap
                latest_depth_yaw = cap_yaw
                obs_mem.stamp_depth_frame(ekf.x_m, ekf.y_m, ekf.yaw_deg, snap, now=now)

            # Deliver delayed VLoc fixes (300 ms latency, 3 Hz)
            while pending_vloc and pending_vloc[0][0] <= now:
                _, cap_t, vx, vy, vyaw = pending_vloc.pop(0)
                ekf.update_pnp(
                    x_m=vx,
                    y_m=vy,
                    yaw_deg=vyaw,
                    inliers=65,
                    reproj_err_px=1.9,
                    is_stationary=False,
                    capture_ts_mono=cap_t,
                )

            # Schedule new depth scan (~6.7 Hz, 150 ms latency) & VLoc (~3.3 Hz, 300 ms latency)
            if tick % 3 == 0:
                snap = _raycast_depth(tx, ty, tyaw, segs, ts=now, rng=rng)
                pending_depth.append((now + 0.15, ekf.yaw_deg, snap))
            if tick % 6 == 0:
                pending_vloc.append(
                    (now + 0.30, now, tx + rng.gauss(0.0, 0.06), ty + rng.gauss(0.0, 0.06), tyaw + rng.gauss(0.0, 3.5))
                )

            out = compute_nav_control_step(
                state=st,
                planner=planner,
                cur_x=ekf.x_m,
                cur_y=ekf.y_m,
                cur_yaw=ekf.yaw_deg,
                nav_waypoints=waypoints,
                label="Kitchen",
                now=now,
                latest_depth=latest_depth,
                latest_depth_yaw=latest_depth_yaw,
                require_depth=True,
                obstacle_memory=obs_mem,
                geofence_fn=geo,
                nav_room="kitchen",
                floorplan_snap=fp,
                progress_timeout_s=10.0,
            )
            assert out.cmd_ly >= 0.0, f"Seed {seed}: unexpected reverse cmd_ly={out.cmd_ly}"
            assert not out.abort_reason, f"Seed {seed} aborted at t={now:.1f}s: {out.abort_reason}"
            if out.arrived:
                arrived = True
                break

            # Track turn-sign flips (non-trivial |turn| >= 0.12)
            cur_sign = 1 if out.cmd_turn_ccw >= 0.12 else (-1 if out.cmd_turn_ccw <= -0.12 else 0)
            if cur_sign != 0 and prev_turn_sign != 0 and cur_sign != prev_turn_sign:
                turn_flip_times.append(now)
            if cur_sign != 0:
                prev_turn_sign = cur_sign

            # Integrate unicycle physics with first-order lag
            v_cmd = out.cmd_ly * 0.62
            w_cmd = out.cmd_turn_ccw * 105.0
            alpha = dt / (tau + dt)
            v_act += alpha * (v_cmd - v_act)
            w_act += alpha * (w_cmd - w_act)
            dyaw_true = w_act * dt
            tyaw = wrap_angle_deg(tyaw + dyaw_true)
            ds_true = v_act * dt
            tx += ds_true * math.cos(math.radians(tyaw))
            ty += ds_true * math.sin(math.radians(tyaw))

            # Check true physical clearance from all wall & furniture segments
            d_obs = min(_point_to_segment_dist(tx, ty, ax, ay, bx, by)[0] for ax, ay, bx, by in segs)
            if d_obs < min_obs_dist:
                min_obs_dist = d_obs

            # Feed under-reading flow (15% under-read, 10% dropped frames) + wheel odom into EKF
            if rng.random() < 0.10:
                dyaw_meas = 0.0
                if abs(out.cmd_turn_ccw) >= 0.20:
                    ekf.inflate_yaw_for_dropped_flow(sigma_deg=8.0)
            else:
                dyaw_meas = dyaw_true * 0.85
            ekf.predict(ds_m=ds_true * 0.96, dyaw_deg=dyaw_meas, is_stationary=False, now_mono=now + dt)

        assert arrived, f"Seed {seed} did not arrive within 75 s (pos=({tx:.2f},{ty:.2f}) wp={st.wp_idx})"
        assert min_obs_dist >= 0.12, f"Seed {seed} grazed obstacle: min_obs_dist={min_obs_dist:.3f}m < 0.12m"
        # Check max turn-sign flips in any sliding 10 s window <= 6
        max_flips_10s = 0
        for i, tf in enumerate(turn_flip_times):
            cnt = sum(1 for t2 in turn_flip_times[i:] if t2 - tf <= 10.0)
            if cnt > max_flips_10s:
                max_flips_10s = cnt
        assert max_flips_10s <= 6, f"Seed {seed} dithered: {max_flips_10s} turn-sign flips in 10 s"


# ---- TEST 6: Phase 1b doorway pose replay (no MPPI-to-pivot cycling) ----
def test_6_phase1b_replay_no_mppi_pivot_cycling() -> None:
    fp, geo = _house_fixture(slot_width_m=0.65)
    planner = MPPIGridPlanner()
    st = NavStepState(wp_idx=0, last_wp_xy=(1.78, 0.83))
    wps = [{"x_m": 1.35, "y_m": 1.35, "kind": "goal", "tol_m": 0.28, "speed_scale": 1.0}]
    depth = DepthTraversabilitySnapshot(
        ts=10.0,
        valid=True,
        source="depth_anything_v2",
        sector_clearance_m=tuple([1.2] * NUM_DEPTH_SECTORS),
        min_front_m=1.2,
    )
    # Starting at Phase 1b pose (1.78, 0.83, yaw=75 deg) -> desired yaw to (1.35, 1.35) is +129.6 deg (err=+54.6 deg > 35 deg!)
    # Controller MUST enter clean in-place pivot and STAY pivoting until err <= 10 deg (zero MPPI<->pivot thrash!)
    phases = []
    cur_yaw = 75.0
    for i in range(25):
        now = 10.0 + i * 0.05
        out = compute_nav_control_step(
            state=st,
            planner=planner,
            cur_x=1.78,
            cur_y=0.83,
            cur_yaw=cur_yaw,
            nav_waypoints=wps,
            label="Kitchen Corridor",
            now=now,
            latest_depth=depth,
            latest_depth_yaw=cur_yaw,
            require_depth=True,
            geofence_fn=geo,
            floorplan_snap=fp,
        )
        phases.append(out.phase)
        if out.phase == "turning":
            assert out.cmd_ly == 0.0
            assert 0.0 < out.cmd_turn_ccw <= 0.50
            cur_yaw += out.cmd_turn_ccw * 105.0 * 0.05
    # Verify monotonic transition turning -> settling -> driving (no flip-flopping back into turning!)
    transitions = [phases[i] for i in range(len(phases)) if i == 0 or phases[i] != phases[i - 1]]
    assert transitions[0] == "turning"
    assert transitions.count("turning") == 1, f"Unexpected MPPI<->pivot cycling: {transitions}"


# ---- TEST 7: Stationary 2-frame VLoc consensus breaks out of a 28 deg stale-yaw lock ----
def test_7_stationary_consensus_reanchor_after_yaw_lock() -> None:
    ekf = PoseEKF()
    ekf.reset_pose(1.90, 0.65, -43.9, sigma_xy_m=0.02, sigma_yaw_deg=1.5, source="ekf_aruco_6dof")
    # First strong 141-inlier VLoc fix at true yaw=-72.0 deg (28.1 deg diff -> maha > 18)
    r1 = ekf.update_pnp(x_m=1.93, y_m=0.63, yaw_deg=-72.0, inliers=141, reproj_err_px=1.96, is_stationary=True)
    assert not r1["accepted"]
    assert r1["reason"] == "mahalanobis_outlier_rejected"
    # Second independent strong VLoc fix agreeing at -71.5 deg MUST re-anchor instead of rejecting forever!
    r2 = ekf.update_pnp(x_m=1.92, y_m=0.63, yaw_deg=-71.5, inliers=145, reproj_err_px=1.92, is_stationary=True)
    assert r2["accepted"] and r2["reason"] == "stationary_consensus_reanchor"
    assert abs(wrap_angle_deg(ekf.yaw_deg - (-71.5))) < 1.0
