"""The 0.40 s command hold may not carry a forward arc past a fresh contact.

Review finding R1: with a fresh `stall_bump` contact at (0.30, 0.40), cruise started from (0, 0) (the contact is
0.50 m away, outside the escape zone). 0.14 m later Beni is 0.43 m from the contact, where the planner allows only
a creep that does not close on it, and replanning there returned ly=0; the held step still returned ly=0.90.
"""

from __future__ import annotations

from beni_droid.local_planner import (
    NUM_DEPTH_SECTORS,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
)
from beni_droid.navigator import NavStepState, compute_nav_control_step

T0 = 1000.0
CONTACT = (0.30, 0.40)
GOAL = [{"x_m": 2.5, "y_m": 0.0}]


def _clear_scan(ts: float) -> DepthTraversabilitySnapshot:
    return DepthTraversabilitySnapshot(
        ts=ts,
        valid=True,
        sector_clearance_m=tuple([3.0] * NUM_DEPTH_SECTORS),
        min_front_m=3.0,
        best_gap_deg=0.0,
        best_gap_clearance_m=3.0,
        obstacle_points_local=[],
        free_rays_local=[],
    )


def _step(state: NavStepState, mem: LocalObstacleMemory, x: float, now: float):
    return compute_nav_control_step(
        state=state,
        planner=MPPIGridPlanner(),
        cur_x=x,
        cur_y=0.0,
        cur_yaw=0.0,
        nav_waypoints=GOAL,
        label="Kitchen",
        now=now,
        latest_depth=_clear_scan(now),
        latest_depth_yaw=0.0,
        require_depth=True,
        obstacle_memory=mem,
    )


def _memory() -> LocalObstacleMemory:
    mem = LocalObstacleMemory()
    mem.stamp_world_point(*CONTACT, weight=1.35, source="stall_bump", now=T0)
    return mem


def test_held_arc_is_revalidated_from_the_current_pose_next_to_a_fresh_contact() -> None:
    mem = _memory()
    state = NavStepState()
    first = _step(state, mem, 0.0, T0 + 1.0)
    assert first.cmd_ly > 0.5, first  # cruise is allowed from the start pose
    # Replanning from scratch at the advanced pose: the contact is now inside the escape zone.
    fresh = _step(NavStepState(), mem, 0.14, T0 + 1.2)
    assert fresh.cmd_ly == 0.0, fresh
    # The same run 0.2 s later, still inside the 0.40 s hold: must not keep the old arc.
    held = _step(state, mem, 0.14, T0 + 1.2)
    assert held.cmd_ly == fresh.cmd_ly, held
    assert held.cmd_ly == 0.0, held


def test_hold_still_commits_without_fresh_contacts() -> None:
    mem = LocalObstacleMemory()
    state = NavStepState()
    first = _step(state, mem, 0.0, T0 + 1.0)
    assert first.cmd_ly > 0.5, first
    held = _step(state, mem, 0.14, T0 + 1.2)
    assert held.detail.startswith("Committed arc"), held
    assert held.cmd_ly == first.cmd_ly
