"""Physical `stall_bump` contacts in LocalObstacleMemory: never hidden by nearer soft cells in the planner, never
evicted for capacity ahead of depth cells, and never able to swallow a fresh depth hit once they have expired."""

from __future__ import annotations

import math

import numpy as np
import pytest

from beni_droid.local_planner import (
    NUM_DEPTH_SECTORS,
    STALL_BUMP_HARD_WINDOW_S,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
)
from beni_droid.navigator import NavStepState, compute_nav_control_step

T0 = 1000.0
# Robot at the origin facing +X stalls 0.34 m ahead: the contact cell is (0.30, 0.00).
CONTACT_DIST = 0.34
EXCLUSION_M = 0.24  # the planner's hard radius around a contact


def _false_clear_scan(ts: float) -> DepthTraversabilitySnapshot:
    """Depth claims everything ahead is open (a low toy the monocular model misses)."""
    return DepthTraversabilitySnapshot(
        ts=ts,
        valid=True,
        sector_clearance_m=tuple([3.0] * NUM_DEPTH_SECTORS),
        min_front_m=3.0,
        best_gap_deg=0.0,
        best_gap_clearance_m=3.0,
        obstacle_points_local=[],
        free_rays_local=[(float(a), 2.2) for a in range(-50, 51, 5)],
    )


def _hits(ts: float, points: list[tuple[float, float]]) -> DepthTraversabilitySnapshot:
    return DepthTraversabilitySnapshot(ts=ts, valid=True, obstacle_points_local=list(points), free_rays_local=[])


def _contact_xy(mem: LocalObstacleMemory) -> tuple[float, float]:
    cells = [c for c in mem._cells.values() if c["source"] == "stall_bump"]
    assert len(cells) == 1
    return float(cells[0]["x_m"]), float(cells[0]["y_m"])


# ------------------------------------------------------------------ fix 1: hardness independent of soft cells

SOFT_LAYOUTS = {
    "no_soft": [],
    "one_soft_nearer_on_path": [(0.20, 0.0)],
    "one_soft_beside_path": [(0.20, 0.10)],
    "soft_ring_around_contact": [(0.20, 0.0), (0.30, 0.10), (0.30, -0.10), (0.40, 0.10), (0.40, -0.10), (0.40, 0.0)],
    "soft_cells_both_sides": [(0.20, 0.10), (0.20, -0.10), (0.30, 0.10), (0.30, -0.10)],
    "soft_wall_in_front": [(0.10, y / 10.0) for y in range(-3, 4)] + [(0.20, y / 10.0) for y in range(-3, 4)],
}


def _memory_with_contact_and_soft(soft: list[tuple[float, float]]) -> tuple[LocalObstacleMemory, float]:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=CONTACT_DIST, now=T0)
    for i in range(3):  # false-clear scans after the stall
        ts = T0 + 0.5 + 0.5 * i
        mem.stamp_depth_frame(0.0, 0.0, 0.0, _false_clear_scan(ts), now=ts)
    now = T0 + 2.0
    for x, y in soft:
        mem.stamp_world_point(x, y, weight=0.85, source="depth", now=now)
    return mem, now


def _chosen_rollout(planner: MPPIGridPlanner, cmd_ly: float, cmd_turn: float) -> np.ndarray:
    """The planner's own rollout for the chosen candidate (same kinematics as MPPIGridPlanner.plan)."""
    v, w = cmd_ly * 0.62, cmd_turn * math.radians(105.0)
    x = y = th = 0.0
    pts = []
    for _ in range(planner.horizon_steps):
        th += w * planner.dt
        x += v * math.cos(th) * planner.dt
        y += v * math.sin(th) * planner.dt
        pts.append((x, y))
    return np.asarray(pts)


@pytest.mark.parametrize("layout", list(SOFT_LAYOUTS))
def test_nav_step_never_enters_contact_radius_with_nearer_soft_cells(layout: str) -> None:
    mem, now = _memory_with_contact_and_soft(SOFT_LAYOUTS[layout])
    cx, cy = _contact_xy(mem)
    _, _, hard = mem.active_points_with_flags(now=now)
    assert int(hard.sum()) == 1, "the contact must still be hard for this scenario"
    planner = MPPIGridPlanner()
    out = compute_nav_control_step(
        state=NavStepState(),
        planner=planner,
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw=0.0,
        nav_waypoints=[{"x_m": 2.0, "y_m": 0.0}],  # goal straight through the contact
        label="Kitchen",
        now=now,
        latest_depth=_false_clear_scan(now),
        latest_depth_yaw=0.0,
        require_depth=True,
        obstacle_memory=mem,
    )
    assert not out.arrived
    if out.cmd_ly > 0.05:
        path = _chosen_rollout(planner, out.cmd_ly, out.cmd_turn_ccw)
        closest = float(np.min(np.hypot(path[:, 0] - cx, path[:, 1] - cy)))
        assert closest >= EXCLUSION_M, f"{layout}: forward command enters the contact radius ({closest:.3f} m): {out}"
    # Same scenario, same answer, whatever soft cells surround the contact.
    base_mem, _ = _memory_with_contact_and_soft([])
    base = compute_nav_control_step(
        state=NavStepState(),
        planner=MPPIGridPlanner(),
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw=0.0,
        nav_waypoints=[{"x_m": 2.0, "y_m": 0.0}],
        label="Kitchen",
        now=now,
        latest_depth=_false_clear_scan(now),
        latest_depth_yaw=0.0,
        require_depth=True,
        obstacle_memory=base_mem,
    )
    assert base.cmd_ly == 0.0
    assert out.cmd_ly == 0.0, f"{layout}: soft cells nearer than the contact unlocked forward motion: {out}"


@pytest.mark.parametrize("layout", [k for k in SOFT_LAYOUTS if k != "no_soft"])
def test_planner_hard_blocks_every_forward_rollout_through_the_contact(layout: str) -> None:
    """Directly at the planner: no forward candidate whose rollout comes within 0.24 m of the contact may be
    chosen, whatever soft cells are nearer to its steps."""
    mem, now = _memory_with_contact_and_soft(SOFT_LAYOUTS[layout])
    cx, cy = _contact_xy(mem)
    planner = MPPIGridPlanner()
    dec = planner.plan(
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw_deg=0.0,
        goal_x=2.0,
        goal_y=0.0,
        depth_snap=_false_clear_scan(now),
        obstacle_memory=mem,
        now=now,
    )
    if dec.cmd_ly > 0.05:
        path = _chosen_rollout(planner, dec.cmd_ly, dec.cmd_turn)
        assert float(np.min(np.hypot(path[:, 0] - cx, path[:, 1] - cy))) >= EXCLUSION_M, dec


def test_soft_cells_alone_stay_soft() -> None:
    """Without a contact, the same soft cells never hard-block (depth memory must not self-imprison Beni)."""
    mem = LocalObstacleMemory()
    now = T0
    for x, y in SOFT_LAYOUTS["soft_ring_around_contact"]:
        mem.stamp_world_point(x, y, weight=0.85, source="depth", now=now)
    dec = MPPIGridPlanner().plan(
        cur_x=0.0, cur_y=0.0, cur_yaw_deg=0.0, goal_x=2.0, goal_y=0.0,
        depth_snap=_false_clear_scan(now), obstacle_memory=mem, now=now,
    )
    assert not dec.blocked
    assert dec.cmd_ly > 0.05


# ------------------------------------------------------------------ fix 3: capacity eviction keeps contacts


def _depth_burst_points() -> list[tuple[float, float]]:
    # 17 x 10 = 170 distinct cells, all clear of the contact cell, more than the 160-cell cap.
    return [(0.3 + 0.1 * i, 0.5 + 0.1 * j) for i in range(17) for j in range(10)]


def test_depth_burst_does_not_evict_a_recent_contact() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=CONTACT_DIST, now=T0)
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _hits(T0 + 2.0, _depth_burst_points()), now=T0 + 2.0)
    assert len(mem._cells) == mem.max_cells
    assert sum(c["source"] == "stall_bump" for c in mem._cells.values()) == 1
    _, _, hard = mem.active_points_with_flags(now=T0 + 2.0)
    assert int(hard.sum()) == 1


def test_eviction_order_depth_oldest_first_then_contacts_oldest_first() -> None:
    mem = LocalObstacleMemory(max_cells=40)
    mem.stamp_world_point(5.0, 0.0, weight=1.35, source="stall_bump", now=T0)  # past its hard window later
    mem.stamp_world_point(5.0, 1.0, weight=1.35, source="stall_bump", now=T0 + 40.0)  # fresh
    for i in range(40):  # depth cells, the first ones oldest
        mem.stamp_world_point(0.1 * i, 3.0, weight=0.85, source="depth", now=T0 + 41.0 + 0.01 * i)
    mem.prune(now=T0 + 42.0)
    keys = set(mem._cells)
    assert len(keys) == 40
    assert mem._key(5.0, 0.0) in keys and mem._key(5.0, 1.0) in keys
    assert mem._key(0.0, 3.0) not in keys and mem._key(0.1, 3.0) not in keys  # two oldest depth cells
    # Fill the whole capacity with contacts: depth goes first, then the stale contact, then the oldest fresh one.
    for i in range(39):
        mem.stamp_world_point(0.1 * i, -3.0, weight=1.35, source="stall_bump", now=T0 + 42.0 + 0.01 * i)
    mem.prune(now=T0 + 43.0)
    assert all(c["source"] == "stall_bump" for c in mem._cells.values())
    assert len(mem._cells) == 40  # the cap still holds when every cell is a contact
    assert mem._key(5.0, 0.0) not in mem._cells  # the contact past its hard window went first
    assert mem._key(5.0, 1.0) in mem._cells
    mem.stamp_world_point(9.0, 9.0, weight=1.35, source="stall_bump", now=T0 + 44.0)
    mem.prune(now=T0 + 44.0)
    assert len(mem._cells) == 40
    assert mem._key(5.0, 1.0) not in mem._cells  # then the oldest fresh contact
    assert mem._key(9.0, 9.0) in mem._cells
    assert T0 + 44.0 - (T0 + 42.0) < STALL_BUMP_HARD_WINDOW_S


def test_depth_only_eviction_is_unchanged_oldest_then_lightest() -> None:
    mem = LocalObstacleMemory(max_cells=40)
    for i in range(41):
        mem.stamp_world_point(0.1 * i, 0.0, weight=0.85 if i else 0.55, source="depth", now=T0)
    mem.stamp_world_point(0.0, 1.0, weight=0.85, source="depth", now=T0 + 1.0)
    mem.prune(now=T0 + 1.0)
    # Same timestamp: the lightest went; then the remaining oldest by insertion-stable sort.
    assert mem._key(0.0, 0.0) not in mem._cells
    assert mem._key(0.1, 0.0) not in mem._cells
    assert mem._key(0.0, 1.0) in mem._cells


# ------------------------------------------------------------------ fix 4: expiry before source rank


def test_depth_hit_on_expired_contact_becomes_a_soft_depth_cell() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=CONTACT_DIST, now=T0)
    cx, cy = _contact_xy(mem)
    t = T0 + 181.0  # past the 180 s contact TTL
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _hits(t, [(CONTACT_DIST, 0.0)]), now=t)
    cell = mem._cells.get(mem._key(cx, cy))
    assert cell is not None, "the fresh depth hit was absorbed by the expired contact and pruned with it"
    assert cell["source"] == "depth" and cell["ts"] == t
    xy, _, hard = mem.active_points_with_flags(now=t)
    assert len(xy) == 1 and not bool(hard[0])


def test_depth_hit_on_live_contact_is_still_absorbed() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=CONTACT_DIST, now=T0)
    cx, cy = _contact_xy(mem)
    t = T0 + 179.0  # inside the contact TTL
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _hits(t, [(CONTACT_DIST, 0.0)]), now=t)
    cell = mem._cells[mem._key(cx, cy)]
    assert cell["source"] == "stall_bump" and cell["ts"] == T0
