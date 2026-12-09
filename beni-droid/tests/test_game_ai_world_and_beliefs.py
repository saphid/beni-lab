from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from beni_droid.actions import DroidExecutor
from beni_droid.config import DroidConfig
from beni_droid.npc_brain import NpcDirector
from beni_droid.world_model import RoomWorldModel


def test_person_belief_assumes_lkp_when_looking_away_and_falsifies_when_empty_on_return(tmp_path: Path) -> None:
    npc = NpcDirector(tmp_path)
    try:
        bb = npc.blackboard
        bb.update_robot_state(x_m=0.0, y_m=0.0, yaw_deg=0.0)

        # 1. Beni sees Sam at (2.0, 0.0) straight ahead (0 deg) working on laptop
        b = bb.update_person_belief(
            "sam",
            display_name="Sam",
            room="living room",
            x_m=2.0,
            y_m=0.0,
            bearing_x=0.0,
            approx_dist_m=2.0,
            confidence=0.95,
            activity="working on laptop",
            posture="sitting",
            belief_state="VISIBLE",
            now=1000.0,
        )
        assert b.belief_state == "VISIBLE"
        assert b.activity == "working on laptop"

        # 2. Beni looks away (yaw=120 deg) for 10 frames -> Sam moves to ASSUMED_AT_LKP, NOT UNKNOWN!
        for i in range(10):
            falsified = bb.observe_camera_frustum(
                visible_person_ids=set(),
                robot_x_m=0.0,
                robot_y_m=0.0,
                robot_yaw_deg=120.0,
                now=1005.0 + i * 0.2,
            )
            assert falsified == []
        w_away = bb.where_is("sam", now=1010.0)
        assert w_away is not None
        assert w_away["state"] == "ASSUMED_AT_LKP"
        assert w_away["confidence"] >= 0.85
        assert w_away["activity"] == "working on laptop"

        # 3. Beni looks back toward Sam's LKP (yaw=4 deg) while an obstacle blocks view at 0.8m -> OCCLUDED, do NOT falsify!
        for i in range(5):
            falsified = bb.observe_camera_frustum(
                visible_person_ids=set(),
                robot_x_m=0.0,
                robot_y_m=0.0,
                robot_yaw_deg=4.0,
                min_obstacle_m=0.8,
                now=1015.0 + i * 0.2,
            )
            assert falsified == []
        assert bb.where_is("sam", now=1016.0)["state"] == "ASSUMED_AT_LKP"

        # 4. Unoccluded clear view right at Sam's LKP (yaw=3 deg) for 3 frames with Sam absent -> FALSIFIED -> UNKNOWN!
        assert bb.observe_camera_frustum(visible_person_ids=set(), robot_yaw_deg=3.0, now=1020.0) == []
        assert bb.observe_camera_frustum(visible_person_ids=set(), robot_yaw_deg=3.0, now=1020.2) == []
        falsified = bb.observe_camera_frustum(visible_person_ids=set(), robot_yaw_deg=3.0, now=1020.4)
        assert falsified == ["sam"]

        w_gone = bb.where_is("sam", now=1020.5)
        assert w_gone is not None
        assert w_gone["state"] == "UNKNOWN"
        assert w_gone["confidence"] == 0.0
        assert w_gone["falsified"] is True
    finally:
        npc.close()


def test_person_belief_falsification_works_with_frozen_lz110_xy_using_world_bearing(tmp_path: Path) -> None:
    """Physical LZ110 often keeps pos=(0,0) while yaw_deg updates: frustum falsification must still work via world_bearing_deg!"""
    npc = NpcDirector(tmp_path)
    try:
        bb = npc.blackboard
        bb.update_robot_state(x_m=0.0, y_m=0.0, yaw_deg=45.0)
        bb.update_person_belief(
            "rose",
            display_name="Rose",
            x_m=0.0,
            y_m=0.0,
            bearing_x=0.0,
            world_bearing_deg=45.0,
            approx_dist_m=1.8,
            belief_state="VISIBLE",
            now=2000.0,
        )
        # Look away to -90 deg -> ASSUMED_AT_LKP
        bb.observe_camera_frustum(visible_person_ids=set(), robot_x_m=0.0, robot_y_m=0.0, robot_yaw_deg=-90.0, now=2003.0)
        assert bb.where_is("rose", now=2003.5)["state"] == "ASSUMED_AT_LKP"

        # Look back to 42 deg with empty view -> falsifies to UNKNOWN after 3 frames!
        for k in range(2):
            assert bb.observe_camera_frustum(visible_person_ids=set(), robot_yaw_deg=42.0, now=2005.0 + k * 0.2) == []
        assert bb.observe_camera_frustum(visible_person_ids=set(), robot_yaw_deg=42.0, now=2005.4) == ["rose"]
        assert bb.where_is("rose", now=2005.5)["state"] == "UNKNOWN"
    finally:
        npc.close()


@pytest.mark.asyncio
async def test_quick_verify_person_turns_to_lkp_and_falsifies_or_confirms(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, beep_volume=0.0)
    npc = NpcDirector(tmp_path)
    wm = RoomWorldModel(cfg, npc_director=npc)
    try:
        yaw_state = {"yaw": 0.0}
        targets_state: list[SimpleNamespace] = []

        motion = SimpleNamespace(neutral=lambda: None, set_axes=lambda **kw: None)
        telemetry = SimpleNamespace(
            pitch_deg=0.0,
            roll_deg=0.0,
            yaw_deg=0.0,
            velocity_mps=0.0,
            pos_x_m=0.0,
            pos_y_m=0.0,
            obstacle_cm=0,
            robot_state=3,
            charging=False,
            is_locked=False,
            targets=targets_state,
        )
        link = SimpleNamespace(
            connected=True,
            is_physical=False,
            direct_ucp_plaintext=False,
            simulator=None,
            client=SimpleNamespace(motion=motion, telemetry=telemetry),
            get_latest_jpeg=lambda: None,
        )
        ex = DroidExecutor(link, cfg, world_model=wm, npc_director=npc)

        async def _fake_turn(deg: float) -> None:
            yaw_state["yaw"] = ((yaw_state["yaw"] + deg + 180.0) % 360.0) - 180.0
            telemetry.yaw_deg = yaw_state["yaw"]
            wm.pose_yaw_deg = yaw_state["yaw"]

        ex._drive_turn = _fake_turn  # type: ignore[method-assign]

        # Put Sam as ASSUMED_AT_LKP at +90 deg, but room is actually empty -> quick_verify_person turns +90 and marks UNKNOWN!
        import time as _time
        t_now = _time.time() - 10.0
        npc.blackboard.update_person_belief(
            "sam",
            display_name="Sam",
            x_m=0.0,
            y_m=2.0,
            world_bearing_deg=90.0,
            approx_dist_m=2.0,
            belief_state="ASSUMED_AT_LKP",
            now=t_now,
        )
        res = await ex.quick_verify_person("sam")
        assert abs(yaw_state["yaw"] - 90.0) < 5.0
        assert res["found"] is False
        assert res["state"] == "UNKNOWN"
        assert npc.blackboard.where_is("sam")["state"] == "UNKNOWN"

        # Put Milo as ASSUMED_AT_LKP at 0 deg and actually present in telemetry -> re-confirms VISIBLE!
        npc.blackboard.update_person_belief(
            "milo",
            display_name="Milo",
            x_m=1.8,
            y_m=0.0,
            world_bearing_deg=0.0,
            approx_dist_m=1.8,
            belief_state="ASSUMED_AT_LKP",
            now=t_now,
        )
        targets_state.append(
            SimpleNamespace(target_id=5, label="person", known_identity="milo", cx=0.5, cy=0.5, width=0.25, height=0.5, distance_m=1.7, locked=False)
        )
        res2 = await ex.quick_verify_person("milo")
        assert res2["found"] is True
        assert res2["state"] == "VISIBLE"
    finally:
        npc.close()
