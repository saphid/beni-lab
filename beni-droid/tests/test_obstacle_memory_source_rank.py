"""A weaker depth stamp must never demote a physical `stall_bump` contact in LocalObstacleMemory."""

from __future__ import annotations

import math

import pytest

from beni_droid.local_planner import (
    MEMORY_SOURCE_RANK,
    NUM_DEPTH_SECTORS,
    STALL_BUMP_HARD_WINDOW_S,
    DepthTraversabilitySnapshot,
    LocalObstacleMemory,
    MPPIGridPlanner,
    memory_source_rank,
)
from beni_droid.navigator import NavStepState, compute_nav_control_step

T0 = 1000.0
# Robot at the origin facing +X; it stalls on something 0.35 m ahead.
CONTACT_XY = (0.35, 0.0)


def _depth_hit_on_contact(ts: float) -> DepthTraversabilitySnapshot:
    return DepthTraversabilitySnapshot(ts=ts, valid=True, obstacle_points_local=[CONTACT_XY], free_rays_local=[])


def _false_clear_scan(ts: float) -> DepthTraversabilitySnapshot:
    """Depth claims everything ahead is open (e.g. a low toy the monocular model misses)."""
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


def _contact_cell(mem: LocalObstacleMemory) -> dict:
    return mem._cells[mem._key(*CONTACT_XY)]


def _hard_near_contact(mem: LocalObstacleMemory, now: float) -> bool:
    xy, _, hard = mem.active_points_with_flags(now=now)
    return any(
        bool(h) and math.hypot(float(p[0]) - CONTACT_XY[0], float(p[1]) - CONTACT_XY[1]) < 0.11
        for p, h in zip(xy, hard)
    )


def _contact_then_depth_hit() -> LocalObstacleMemory:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.35, now=T0)
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(T0 + 0.2), now=T0 + 0.2)
    return mem


def test_source_order_is_explicit_and_covers_every_source_the_memory_stamps() -> None:
    assert MEMORY_SOURCE_RANK == {"depth": 0, "stall_bump": 2}
    assert memory_source_rank("depth") < memory_source_rank("something_else") < memory_source_rank("stall_bump")


def test_depth_hit_does_not_demote_stall_bump_source_ts_or_weight() -> None:
    mem = _contact_then_depth_hit()
    cell = _contact_cell(mem)
    assert cell["source"] == "stall_bump"
    assert cell["ts"] == T0  # hardness / protection / TTL still measured from the contact
    assert cell["weight"] == 1.35


def test_stall_bump_stays_hard_for_30s_under_repeated_false_clear_scans() -> None:
    mem = _contact_then_depth_hit()
    t = T0 + 0.5
    while t <= T0 + STALL_BUMP_HARD_WINDOW_S:
        mem.stamp_depth_frame(0.0, 0.0, 0.0, _false_clear_scan(t), now=t)
        assert _hard_near_contact(mem, t), f"contact lost hardness {t - T0:.1f} s after the stall"
        # A depth hit now and then (noisy depth) must not demote it either.
        if int((t - T0) * 2) % 7 == 0:
            mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(t), now=t)
        t += 0.5
    assert STALL_BUMP_HARD_WINDOW_S >= 30.0
    assert _contact_cell(mem)["source"] == "stall_bump"


def test_depth_hit_does_not_shorten_stall_bump_ttl() -> None:
    mem = _contact_then_depth_hit()
    # The 22 s depth TTL would have dropped it; the 180 s stall_bump TTL must still hold.
    xy, _ = mem.active_points(now=T0 + 100.0)
    assert len(xy) == 1
    assert _contact_cell(mem)["source"] == "stall_bump"
    assert len(mem.active_points(now=T0 + 181.0)[0]) == 0


def test_stronger_source_still_replaces_weaker_cell() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(T0), now=T0)
    assert _contact_cell(mem)["source"] == "depth"
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.35, now=T0 + 1.0)
    cell = _contact_cell(mem)
    assert cell["source"] == "stall_bump" and cell["ts"] == T0 + 1.0
    assert _hard_near_contact(mem, T0 + 1.0)


def test_depth_hit_on_depth_cell_is_unchanged() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_world_point(*CONTACT_XY, weight=0.85, source="depth", now=T0)
    mem.stamp_world_point(*CONTACT_XY, weight=0.55, source="depth", now=T0 + 1.0)
    cell = _contact_cell(mem)
    assert cell["source"] == "depth" and cell["ts"] == T0 + 1.0
    assert cell["weight"] == round(0.85 * 0.85, 3)


def test_nav_step_does_not_drive_into_contact_after_depth_hit_and_false_clears() -> None:
    mem = _contact_then_depth_hit()
    for i in range(10):
        ts = T0 + 1.0 + 0.5 * i
        mem.stamp_depth_frame(0.0, 0.0, 0.0, _false_clear_scan(ts), now=ts)
    now = T0 + 6.0
    out = compute_nav_control_step(
        state=NavStepState(),
        planner=MPPIGridPlanner(),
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
    # Either no forward motion at all, or an arc whose preview never reaches the contact cell.
    if out.cmd_ly > 0.05:
        assert out.mppi_preview, out
        closest = min(math.hypot(x - CONTACT_XY[0], y - CONTACT_XY[1]) for x, y in out.mppi_preview)
        assert closest >= 0.24, f"forward command into the contact: {out}"


# ----------------------------------------- depth seen on a contact keeps its own freshness (separate from the contact)


def _points_near_contact(mem: LocalObstacleMemory, now: float) -> list[tuple[float, bool]]:
    xy, w, hard = mem.active_points_with_flags(now=now)
    return [
        (float(wi), bool(h))
        for p, wi, h in zip(xy, w, hard)
        if math.hypot(float(p[0]) - CONTACT_XY[0], float(p[1]) - CONTACT_XY[1]) < 0.11
    ]


def test_depth_seen_on_a_contact_at_179_9_s_outlives_the_contact_at_180_1_s() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.35, now=T0)
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(T0 + 179.9), now=T0 + 179.9)
    assert _contact_cell(mem)["source"] == "stall_bump" and _contact_cell(mem)["ts"] == T0
    # The contact's 180 s TTL ends at T0 + 180; the depth hit 0.2 s old is still an obstacle (soft, not hard).
    near = _points_near_contact(mem, T0 + 180.1)
    assert len(near) == 1, near
    # Weighted as the plain depth overwrite of c5ee840 was: max(0.85, 0.85 * 1.35), decayed over 0.2 s.
    assert near[0][0] == pytest.approx(0.85 * 1.35 * math.exp(-0.2 / 15.0), abs=1e-3)
    assert near[0][1] is False
    cell = _contact_cell(mem)
    assert cell["source"] == "depth" and cell["ts"] == T0 + 179.9 and "under" not in cell
    # ... and it then ages out on the depth TTL (22 s), measured from the depth hit.
    assert len(_points_near_contact(mem, T0 + 179.9 + 21.9)) == 1
    assert _points_near_contact(mem, T0 + 179.9 + 22.1) == []


def test_depth_seen_on_an_old_contact_weighs_as_fresh_depth() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.35, now=T0)
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(T0 + 100.0), now=T0 + 100.0)
    (w, hard), = _points_near_contact(mem, T0 + 100.1)
    assert w == pytest.approx(0.85 * 1.35 * math.exp(-0.1 / 15.0), abs=1e-3)  # not the 100 s old contact's 0.53
    assert hard is False


def test_hardness_and_ray_clear_protection_still_end_30_s_after_the_contact() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.35, now=T0)
    t = T0 + 0.2
    while t <= T0 + STALL_BUMP_HARD_WINDOW_S:  # depth sees the object on every frame, up to the window's end
        mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(t), now=t)
        t += 0.5
    assert _contact_cell(mem)["ts"] == T0 and _contact_cell(mem)["weight"] == 1.35
    assert _hard_near_contact(mem, T0 + STALL_BUMP_HARD_WINDOW_S)
    assert not _hard_near_contact(mem, T0 + STALL_BUMP_HARD_WINDOW_S + 0.05)  # on schedule, not from the last hit
    assert _points_near_contact(mem, T0 + STALL_BUMP_HARD_WINDOW_S + 0.05)  # still an obstacle, just soft
    # Just past the window free rays clear the contact as they always did, depth hits underneath or not.
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _false_clear_scan(T0 + 30.5), now=T0 + 30.5)
    assert mem._key(*CONTACT_XY) not in mem._cells


def test_free_rays_inside_the_window_spare_the_contact() -> None:
    mem = _contact_then_depth_hit()
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _false_clear_scan(T0 + 29.0), now=T0 + 29.0)
    assert _contact_cell(mem)["weight"] == 1.35 and _hard_near_contact(mem, T0 + 29.0)


def test_free_rays_clear_the_depth_under_a_fresh_contact_but_not_the_contact() -> None:
    mem = _contact_then_depth_hit()
    assert _contact_cell(mem)["under"]["weight"] == round(0.85 * 1.35, 3)
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _false_clear_scan(T0 + 1.0), now=T0 + 1.0)
    cell = _contact_cell(mem)
    # Three of the 5-degree free rays cross the cell: 1.15 * 0.22^3 < 0.16, so the depth evidence is gone.
    assert cell["weight"] == 1.35 and "under" not in cell
    assert _hard_near_contact(mem, T0 + 1.0)
    # So once the contact expires there is nothing left that free rays had cleared.
    assert _points_near_contact(mem, T0 + 180.1) == []


def test_contact_on_a_live_depth_cell_keeps_the_depth_underneath() -> None:
    mem = LocalObstacleMemory()
    mem.stamp_depth_frame(0.0, 0.0, 0.0, _depth_hit_on_contact(T0), now=T0)
    mem.stamp_stall_point(0.0, 0.0, 0.0, dist_m=0.35, now=T0 + 1.0)
    cell = _contact_cell(mem)
    assert cell["source"] == "stall_bump" and cell["under"]["source"] == "depth" and cell["under"]["ts"] == T0
