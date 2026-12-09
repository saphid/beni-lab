"""MPPIGridPlanner checks fresh contacts on the SWEPT path (start pose -> every sample), and while Beni is near a
fresh contact any forward escape is a slow creep that never trades clearance (to the contact or to remembered depth)
for speed.

Regression for round-3 finding 1 (replay loop frame 393): Beni started 0.188 m from a fresh contact. A fast arc's
first sample already cleared the 0.24 m radius, a slow arc's did not, so only fast arcs survived the sampled-point
hard check and the planner drove ly=0.60 past a 1.5 s old depth cell (0.046 m) where c5ee840 pivoted.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from beni_droid.local_planner import (
    ESCAPE_MAX_LY,
    MEM_HIT_RADIUS_M,
    MEM_OPEN_CLEARANCE_M,
    SECTOR_ANGLES_DEG,
    STALL_BUMP_HARD_WINDOW_S,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
    swept_point_distances,
)

T0 = 1000.0


def _rollout(planner: MPPIGridPlanner, ly: float, turn: float, x0: float, y0: float, yaw_deg: float) -> np.ndarray:
    """The chosen command's path, start pose first (same kinematics as MPPIGridPlanner.plan, speed_scale 1)."""
    v, w = ly * 0.62, turn * math.radians(105.0)
    x, y, th = x0, y0, math.radians(yaw_deg)
    pts = [(x, y)]
    for _ in range(planner.horizon_steps):
        th += w * planner.dt
        x += v * math.cos(th) * planner.dt
        y += v * math.sin(th) * planner.dt
        pts.append((x, y))
    return np.asarray(pts)


def _swept_clearance(path: np.ndarray, p: tuple[float, float]) -> float:
    best = math.hypot(path[0, 0] - p[0], path[0, 1] - p[1])
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        u = 0.0 if float(ab @ ab) < 1e-12 else min(1.0, max(0.0, float((np.asarray(p) - a) @ ab) / float(ab @ ab)))
        q = a + u * ab
        best = min(best, math.hypot(q[0] - p[0], q[1] - p[1]))
    return best


# ---------------------------------------------------------------------------------------------- swept distances


def test_swept_distances_cover_the_start_pose_and_the_gaps_between_samples() -> None:
    xs = np.asarray([[0.5, 1.0], [0.0, 0.0]], dtype=np.float32)  # k0 drives +x in two 0.5 m steps; k1 pivots
    ys = np.asarray([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    pts = np.asarray([[0.25, 0.1], [0.0, 0.1], [0.75, -0.05]], dtype=np.float32)
    d = swept_point_distances(0.0, 0.0, xs, ys, pts)
    assert d.shape == (2, 2, 3)
    # Between the start and the first sample: 0.1 m (the samples alone say 0.27 m).
    assert d[0, 0, 0] == pytest.approx(0.1, abs=1e-6)
    assert np.min(np.hypot(xs[0] - 0.25, ys[0] - 0.1)) > 0.26
    # At the start pose itself (no sample is there).
    assert d[0, 0, 1] == pytest.approx(0.1, abs=1e-6)
    # Between the first and second samples.
    assert d[0, 1, 2] == pytest.approx(0.05, abs=1e-6)
    # A pivot never leaves the start pose: every step is the start distance.
    assert np.allclose(d[1], np.hypot(pts[:, 0], pts[:, 1])[None, :], atol=1e-6)


# --------------------------------------------------------------------------- starting inside a contact's radius

# Beni at R, facing +x, goal straight ahead. The contact cell (0, 0) is 0.188 m behind-left: a 0.90 arc's first
# sample is 0.254 m from it (clears 0.24 m), a 0.60 or 0.30 arc's is not (0.231 / 0.207 m), so the sampled-point
# check let only the fast arcs through.
R = (0.15, -0.113)
CONTACT = (0.0, 0.0)


def _inside_contact_plan(depth_cell: tuple[float, float] | None) -> tuple[MPPIGridPlanner, object, np.ndarray]:
    mem = LocalObstacleMemory()
    mem.stamp_world_point(*CONTACT, weight=1.35, source="stall_bump", now=T0)
    if depth_cell is not None:
        mem.stamp_world_point(*depth_cell, weight=0.85, source="depth", now=T0 + 0.5)  # seen 1.5 s before planning
    planner = MPPIGridPlanner()
    dec = planner.plan(cur_x=R[0], cur_y=R[1], cur_yaw_deg=0.0, goal_x=2.0, goal_y=R[1], obstacle_memory=mem, now=T0 + 2.0)
    return planner, dec, _rollout(planner, dec.cmd_ly, dec.cmd_turn, R[0], R[1], 0.0)


def test_geometry_fast_arc_first_sample_clears_the_radius_slow_ones_do_not() -> None:
    planner = MPPIGridPlanner()
    d0 = math.hypot(R[0] - CONTACT[0], R[1] - CONTACT[1])
    assert d0 == pytest.approx(0.188, abs=0.001) and d0 < MEM_HIT_RADIUS_M
    first = {ly: _rollout(planner, ly, 0.0, R[0], R[1], 0.0)[1] for ly in (0.9, 0.6, 0.3)}
    assert math.hypot(*first[0.9]) > MEM_HIT_RADIUS_M
    assert math.hypot(*first[0.6]) < MEM_HIT_RADIUS_M and math.hypot(*first[0.3]) < MEM_HIT_RADIUS_M


@pytest.mark.parametrize("depth_cell", [(0.6, 0.1), (0.6, -0.1), (0.5, 0.1), (0.7, 0.0), (0.6, -0.3), (0.5, -0.3)])
def test_escape_from_inside_a_contact_never_trades_depth_clearance_for_speed(depth_cell: tuple[float, float]) -> None:
    _, dec, path = _inside_contact_plan(depth_cell)
    d0_depth = math.hypot(depth_cell[0] - R[0], depth_cell[1] - R[1])
    assert dec.cmd_ly <= ESCAPE_MAX_LY + 1e-6, dec
    assert _swept_clearance(path, CONTACT) >= math.hypot(*R) - 1e-3, dec
    assert _swept_clearance(path, depth_cell) >= min(d0_depth, MEM_OPEN_CLEARANCE_M) - 1e-3, dec


def test_escape_from_inside_a_contact_with_free_space_creeps_away_instead_of_freezing() -> None:
    _, dec, path = _inside_contact_plan(None)
    assert dec.cmd_ly == pytest.approx(ESCAPE_MAX_LY), dec  # moves, but only at creep speed
    dist = np.hypot(path[:, 0] - CONTACT[0], path[:, 1] - CONTACT[1])
    assert np.all(np.diff(dist) >= -1e-6) and dist[-1] > MEM_HIT_RADIUS_M  # strictly away, and out of the radius


def test_near_a_contact_but_outside_its_radius_forward_is_creep_only() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_world_point(0.0, 0.0, weight=1.35, source="stall_bump", now=T0)
    planner = MPPIGridPlanner()
    # 0.30 m beside the contact, driving away from it toward an open goal.
    dec = planner.plan(cur_x=0.0, cur_y=-0.30, cur_yaw_deg=-90.0, goal_x=0.0, goal_y=-2.5, obstacle_memory=mem, now=T0 + 1.0)
    assert 0.05 < dec.cmd_ly <= ESCAPE_MAX_LY + 1e-6, dec
    # Once the contact's hardness is over the escape rule is gone and Beni cruises again.
    dec = planner.plan(cur_x=0.0, cur_y=-0.30, cur_yaw_deg=-90.0, goal_x=0.0, goal_y=-2.5, obstacle_memory=mem,
                       now=T0 + STALL_BUMP_HARD_WINDOW_S + 0.5)
    assert dec.cmd_ly > ESCAPE_MAX_LY, dec


# ------------------------------------------------------------------------ a contact between two forward samples


def test_forward_arc_cannot_slip_past_a_contact_between_two_samples() -> None:
    # Straight 0.90 arc: samples every 0.0781 m. The contact sits beside the gap between samples 6 and 7, 0.238 m
    # from the segment but >= 0.2405 m from both samples, and > 0.46 m from the start (no escape rule involved).
    planner = MPPIGridPlanner()
    step = 0.9 * 0.62 * planner.dt
    x0, y0 = 0.5 - 6.5 * step, -0.238
    pts = _rollout(planner, 0.9, 0.0, x0, y0, 0.0)
    assert np.hypot(pts[1:, 0] - 0.5, pts[1:, 1]).min() >= 0.2405
    assert _swept_clearance(pts, (0.5, 0.0)) < MEM_HIT_RADIUS_M
    assert math.hypot(x0 - 0.5, y0) > MEM_OPEN_CLEARANCE_M
    mem = LocalObstacleMemory()
    mem.stamp_world_point(0.5, 0.0, weight=1.35, source="stall_bump", now=T0)
    # Only two candidates, so the hard check alone decides: straight ahead at 0.90 (toward the goal) or a pivot.
    planner._cands = np.asarray([(0.9, 0.0), (0.0, 0.45)], dtype=np.float32)
    planner._K = 2
    dec = planner.plan(cur_x=x0, cur_y=y0, cur_yaw_deg=0.0, goal_x=2.5, goal_y=y0, obstacle_memory=mem, now=T0 + 1.0)
    assert dec.cmd_ly == 0.0 and dec.blocked, dec


# --------------------------------------------- closed loop with live depth: pivot, then forward after the window


def _scan(x: float, y: float, yaw: float, walls: list[tuple[float, float]], t: float) -> DepthTraversabilitySnapshot:
    """Ray-cast live depth. `walls` are what the camera sees (0.06 m radius posts); contacts are invisible to it."""
    w = np.asarray(walls, dtype=float).reshape(-1, 2)

    def ray(a_deg: float) -> float:
        a = yaw + math.radians(a_deg)
        c, s = math.cos(a), math.sin(a)
        if len(w) == 0:
            return 3.0
        rel = w - (x, y)
        along, lat = rel @ (c, s), np.abs(rel @ (-s, c))
        hit = (along > 0) & (lat < 0.06)
        return float(min(3.0, np.min(along[hit]))) if np.any(hit) else 3.0

    sec = tuple(ray(float(a)) for a in SECTOR_ANGLES_DEG)
    pts = []
    for wx, wy in w:
        f = (wx - x) * math.cos(yaw) + (wy - y) * math.sin(yaw)
        lft = -(wx - x) * math.sin(yaw) + (wy - y) * math.cos(yaw)
        if 0.22 <= f <= 2.0 and abs(math.degrees(math.atan2(lft, f))) <= 45.0:
            pts.append((f, lft))
    return DepthTraversabilitySnapshot(
        ts=t, valid=True, sector_clearance_m=sec, min_front_m=min(sec), best_gap_deg=0.0, best_gap_clearance_m=max(sec),
        obstacle_points_local=pts, free_rays_local=[(float(a), ray(float(a))) for a in range(-50, 51, 5)],
    )


DOOR_FRAME = [(1.0, yy / 10.0) for yy in range(-10, -3)] + [(1.0, yy / 10.0) for yy in range(4, 11)]
RING = [(round(0.3 * math.cos(math.radians(a)), 1), round(0.3 * math.sin(math.radians(a)), 1)) for a in range(0, 360, 45)]
CLOSED_LOOP = {
    # A toy depth cannot see, in the middle of a 0.7 m doorway, found by a stall.
    "doorway_contact": ([(1.0, 0.0)], DOOR_FRAME, (0.66, 0.0, 0.0)),
    # A stall on the doorway's left jamb, Beni angled toward it.
    "doorway_jamb_contact": ([(1.0, 0.4)], DOOR_FRAME, (0.75, 0.2, math.radians(45.0))),
    # Stalls all around Beni (cornered by low clutter depth cannot see).
    "ring_of_contacts": (RING, [], (0.0, 0.0, 0.0)),
}


@pytest.mark.parametrize("case", list(CLOSED_LOOP))
def test_contact_cases_pivot_then_resume_forward_after_the_window_without_deadlock(case: str) -> None:
    contacts, walls, (x, y, yaw) = CLOSED_LOOP[case]
    mem = LocalObstacleMemory()
    for c in contacts:
        mem.stamp_world_point(*c, weight=1.35, source="stall_bump", now=T0)
    planner = MPPIGridPlanner()
    dt, t = 0.2, T0 + 0.1
    first_forward_after_window = None
    while t < T0 + 60.0:
        snap = _scan(x, y, yaw, walls, t)
        mem.stamp_depth_frame(x, y, math.degrees(yaw), snap, now=t)
        dec = planner.plan(cur_x=x, cur_y=y, cur_yaw_deg=math.degrees(yaw), goal_x=2.0, goal_y=0.0, depth_snap=snap,
                           obstacle_memory=mem, now=t)
        if t - T0 <= STALL_BUMP_HARD_WINDOW_S and dec.cmd_ly > 0.05:
            path = _rollout(planner, dec.cmd_ly, dec.cmd_turn, x, y, math.degrees(yaw))
            for c in contacts:
                d0 = math.hypot(x - c[0], y - c[1])
                if d0 < MEM_OPEN_CLEARANCE_M:
                    assert dec.cmd_ly <= ESCAPE_MAX_LY + 1e-6, (case, round(t - T0, 1), dec)
                assert _swept_clearance(path, c) >= min(d0, MEM_HIT_RADIUS_M) - 1e-3, (case, round(t - T0, 1), dec)
        if t - T0 > STALL_BUMP_HARD_WINDOW_S and dec.cmd_ly > 0.05 and first_forward_after_window is None:
            first_forward_after_window = t - T0
        v, w = dec.cmd_ly * 0.62, dec.cmd_turn * math.radians(105.0)
        for _ in range(4):
            yaw += w * dt / 4
            x += v * math.cos(yaw) * dt / 4
            y += v * math.sin(yaw) * dt / 4
        t += dt
    assert first_forward_after_window is not None and first_forward_after_window < STALL_BUMP_HARD_WINDOW_S + 2.0, case
    assert math.hypot(2.0 - x, 0.0 - y) < 0.3, (case, round(x, 2), round(y, 2))  # reached the goal: no deadlock
