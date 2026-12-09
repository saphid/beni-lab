"""Patrol must actually patrol: rug-capable pivots, cruise speed, end-to-end sweeps, reroute instead of quitting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from beni_droid.config import DroidConfig
from beni_droid.local_planner import MPPIGridPlanner
from beni_droid.motion_core import PLANNER_DPS_PER_TURN, PLANNER_MPS_PER_LY, PlantTable, is_soft_floor
from beni_droid.navigator import PIVOT_MAX_DPS, PIVOT_MIN_DPS, NavStepState, pivot_omega_dps
from beni_droid.patrol import AutoPatrolController
from beni_droid.world_model import RoomWorldModel


def test_pivot_is_a_rate_target_that_bites_on_the_rug() -> None:
    """The stop-align-drive pivot is a yaw-rate target; the plant table makes it a rug-breaking stick (replaces the
    old anti-stiction boost) while hard floor stays gentle."""
    plant = PlantTable.load(None)
    omega = pivot_omega_dps(110.0)
    assert omega == PIVOT_MAX_DPS
    rug_stick, _ = plant.select("grey rug").turn_mag_for(omega, rolling=False)
    hard_stick, _ = plant.select("cream tiles").turn_mag_for(omega, rolling=False)
    assert rug_stick >= 0.90  # what the old boost ramped up to after stalling, now from the first tick
    assert hard_stick <= 0.60
    assert plant.select("cream tiles", gait_tier=1).turn_mag_for(pivot_omega_dps(40.0), rolling=False)[0] >= 0.85


def test_pivot_rate_shrinks_near_alignment() -> None:
    assert pivot_omega_dps(-120.0) == -PIVOT_MAX_DPS
    assert abs(pivot_omega_dps(20.0)) == PIVOT_MIN_DPS
    assert abs(pivot_omega_dps(60.0)) < abs(pivot_omega_dps(100.0))


def test_planner_can_cruise() -> None:
    planner = MPPIGridPlanner()
    dec = planner.plan(cur_x=0.0, cur_y=0.0, cur_yaw_deg=0.0, goal_x=3.0, goal_y=0.0, speed_scale=1.0, now=0.0)
    assert dec.cmd_ly >= 0.85


def _controller(tmp_path) -> AutoPatrolController:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    cfg = DroidConfig(data_dir=data_dir)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    ctl = AutoPatrolController(wm, data_dir=data_dir, auto_patrol_enabled=True)
    ctl._geofence["house_axis_deg"] = 0.0  # sweep along +x for the test
    ctl._patrol_anchors = [
        {"id": "W", "x_m": -2.0, "y_m": 0.0, "room": "living room"},
        {"id": "M", "x_m": 0.5, "y_m": 0.2, "room": "living room"},
        {"id": "E", "x_m": 3.0, "y_m": 0.0, "room": "kitchen"},
    ]
    return ctl


def test_patrol_sweeps_end_to_end_and_back(tmp_path) -> None:
    ctl = _controller(tmp_path)
    first = ctl.select_next_patrol_anchor(0.0, 0.0, now=10.0)
    assert first["id"] == "E"  # far end, not a nearby hop
    back = ctl.select_next_patrol_anchor(3.0, 0.0, now=20.0)
    assert back["id"] == "W"  # at the east end: turn round and go to the other end
    again = ctl.select_next_patrol_anchor(-2.0, 0.0, now=30.0)
    assert again["id"] == "E"


def test_patrol_skips_blocked_end(tmp_path) -> None:
    ctl = _controller(tmp_path)
    ctl._blocked_until["E"] = 100.0
    nxt = ctl.select_next_patrol_anchor(0.0, 0.0, now=10.0)
    assert nxt["id"] in ("M", "W")
    assert nxt["id"] != "E"


@pytest.mark.asyncio
async def test_three_unsticks_reroute_instead_of_stopping(tmp_path) -> None:
    ctl = _controller(tmp_path)
    ctl._last_target_id = "E"
    ctl._consecutive_unsticks = 3
    calls = []

    async def s2(**kw):
        calls.append(kw)
        return {"ok": False}

    ex = SimpleNamespace(is_picked_up_or_tilted=False, _stop_gen=0, _launch_gen=0)
    res = await ctl._try_system2_unstick(
        on_system2_unstick=s2, executor=ex, link=SimpleNamespace(), on_relocalize=None,
        reason="system1_nav_blocked", stuck_context={"last_target_id": "E"}, ts=1000.0,
    )
    assert ctl.auto_patrol_enabled is True
    assert ctl._blocked_until["E"] >= 1300.0
    assert ctl._sweep_dir == -1.0
    assert calls  # still asks System-2 how to get out
    assert res is None


@pytest.mark.asyncio
async def test_patrol_pauses_only_after_six_unsticks_without_arrival(tmp_path) -> None:
    ctl = _controller(tmp_path)
    ctl._consecutive_unsticks = 6

    async def s2(**kw):
        raise AssertionError("should not call System-2 once paused")

    ex = SimpleNamespace(is_picked_up_or_tilted=False, _stop_gen=0, _launch_gen=0)
    res = await ctl._try_system2_unstick(
        on_system2_unstick=s2, executor=ex, link=SimpleNamespace(), on_relocalize=None,
        reason="x", stuck_context={}, ts=1000.0,
    )
    assert res["reason"] == "system2_max_unsticks_paused"
    assert ctl.auto_patrol_enabled is False


def test_plant_inverse_lifts_rug_dead_zone_commands() -> None:
    """What shape_command_for_rug did by hand, the rug plant table now does from measurements."""
    rug = PlantTable.load(None).select("grey sculpted rug")
    ly, _ = rug.ly_for(0.30 * PLANNER_MPS_PER_LY)  # the planner's gentle 0.3 forward
    assert ly >= 0.65
    assert rug.ly_for(0.90 * PLANNER_MPS_PER_LY)[0] == 1.0  # saturates at full stick
    piv, _ = rug.turn_mag_for(0.45 * PLANNER_DPS_PER_TURN, rolling=False)
    assert piv == 1.0  # in-place pivots are lifted out of the dead zone
    roll, _ = rug.turn_mag_for(0.14 * PLANNER_DPS_PER_TURN, rolling=True)
    assert roll < 0.30  # rolling turns already bite hard: small stick
    assert rug.ly_for(0.0) == (0.0, False)
    assert is_soft_floor("grey sculpted rug") and is_soft_floor("cream tiles", gait_tier=1)
    assert not is_soft_floor("cream tiles")


def test_avoid_commits_instead_of_pinging_back_to_goal() -> None:
    from beni_droid.navigator import compute_nav_control_step

    planner = MPPIGridPlanner()
    st = NavStepState()
    wps = [{"x_m": 3.0, "y_m": 0.0, "tol_m": 0.28}]
    # Facing the goal, obstacle 0.2 m ahead: turn away.
    out = compute_nav_control_step(
        state=st, planner=planner, cur_x=0.0, cur_y=0.0, cur_yaw=0.0, nav_waypoints=wps, label="g", now=10.0,
        hard_stop_front=True, escape_dir_hint="left",
    )
    assert out.phase == "avoiding" and out.cmd_turn_ccw > 0
    # 0.4 s later we are 50 deg off the goal: must NOT pivot straight back toward the obstacle.
    out2 = compute_nav_control_step(
        state=st, planner=planner, cur_x=0.0, cur_y=0.0, cur_yaw=50.0, nav_waypoints=wps, label="g", now=10.4,
    )
    assert out2.phase != "turning"
    # Once the commit window has passed, normal re-alignment resumes.
    st.hold_until = 0.0
    out3 = compute_nav_control_step(
        state=st, planner=planner, cur_x=0.0, cur_y=0.0, cur_yaw=50.0, nav_waypoints=wps, label="g", now=12.5,
    )
    assert out3.phase == "turning"


def test_fallback_never_picks_the_anchor_we_stand_on(tmp_path) -> None:
    ctl = _controller(tmp_path)
    ctl._blocked_until.update({"W": 100.0, "E": 100.0})
    # Standing 0.27 m from M with both ends cooling down: nothing to do, rather than "patrolling" to M forever.
    assert ctl.select_next_patrol_anchor(0.3, 0.0, now=10.0) is None


@pytest.mark.asyncio
async def test_patrol_routes_via_a_point_when_a_wall_blocks_the_straight_line(tmp_path, monkeypatch) -> None:
    import beni_droid.floorplan_mapper as fm

    def fake_blocked(x0, y0, x1, y1, _snap):
        crosses = (x0 - 2.0) * (x1 - 2.0) < 0
        through_arch = y0 > 0.9 and y1 > 0.9
        return (crosses and not through_arch), ("solid_wall:test" if crosses and not through_arch else "")

    monkeypatch.setattr(fm, "is_path_blocked_by_closed_door_or_wall", fake_blocked)
    ctl = _controller(tmp_path)
    ctl._patrol_anchors = [
        {"id": "W", "x_m": -2.0, "y_m": 0.0, "room": "living room"},
        {"id": "N", "x_m": 1.5, "y_m": 1.5, "room": "living room"},
        {"id": "E", "x_m": 3.0, "y_m": 1.5, "room": "kitchen"},
    ]
    ctl.world_model.apply_6dof_pnp_localization(
        {"localized": True, "room": "living room", "x_m": 0.0, "y_m": 0.0, "z_m": 0.24, "yaw_deg": 0.0, "inliers": 200, "reproj_err_px": 1.3},
        force_pose=True,
    )
    dispatched = []

    class FakeExec:
        is_picked_up_or_tilted = False

        async def start_map_navigation(self, **kwargs):
            dispatched.append(kwargs)
            return {"ok": True, "navigation": {"active": True}}

    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: None)
    res = await ctl.maybe_patrol_step(
        executor=FakeExec(), link=link, tel={"posture": "BALANCING", "battery_soc": 80, "targets": []},
        is_busy=False, idle_s=60.0, recent_speech_s=99.0, now=100.0,
    )
    assert res["acted"] is True and res["anchor"]["id"] == "E"
    wps = dispatched[0]["waypoints"]
    assert [(w["x_m"], w["y_m"]) for w in wps] == [(1.5, 1.5), (3.0, 1.5)]


@pytest.mark.asyncio
async def test_patrol_ticket_is_the_motion_lease(tmp_path) -> None:
    """Patrol recovery's cancel check is its MotionCore lease plus the patrol switches (no flag polling)."""
    from beni_droid.motion_core import MotionCore, ambient_lease
    from beni_droid.patrol import PatrolTicket

    state = {"stop": 0}
    core = MotionCore(SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=True), stop_gen=lambda: state["stop"])
    ex = SimpleNamespace(motion_core=core, _stop_gen=0, is_picked_up_or_tilted=False, busy=False)
    wm = SimpleNamespace(ekf=SimpleNamespace(initialized=True), room_type="lounge", pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)

    t = PatrolTicket(patrol, ex, "patrol:test")
    assert not t.cancelled() and ambient_lease() is t.lease  # nested executor moves inherit it
    manual = core.acquire("manual", bind_task=False, linger_s=2.0)  # the operator grabs the joystick
    assert t.cancelled()
    t.close()
    core.release(manual)
    t2 = PatrolTicket(patrol, ex, "patrol:test")
    assert t2.lease is None and "manual drive within" in t2.refused and t2.cancelled()  # 2 s linger
    t2.close()
    core._linger_until = 0.0
    t3 = PatrolTicket(patrol, ex, "patrol:test")
    assert not t3.cancelled()
    state["stop"] += 1  # STOP
    assert t3.cancelled()
    t3.close()
    t4 = PatrolTicket(patrol, ex, "patrol:test")
    patrol.hold_reason = "plant measurement"
    assert t4.cancelled()
    t4.close()
    assert ambient_lease() is None
    core.close()
