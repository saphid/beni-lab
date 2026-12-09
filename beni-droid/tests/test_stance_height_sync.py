"""The depth camera height follows the stance MotionCore actually sends.

Port of the beni-depth-safety-fixes stance tests (843540f, 5d47bf4, 4aff620, 8026698) onto MotionCore. MotionCore
is the only body-height writer: `set_height` needs a valid lease (bound to the STOP and connection generations), and
every frame carries that height on the current connection. The navigator takes the stance from MotionCore
(`stance_height`), not from `DroidExecutor.active_cmd[2]`, which stop paths still reset to 16/31 between ticks.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import RobotPostureState

from beni_droid.actions import DroidExecutor
from beni_droid.brain import DroidAction
from beni_droid.config import DroidConfig
from beni_droid.stance_height import (
    StanceHeightLog,
    depth_camera_height_m,
    executor_stance_height,
    stance_height,
)

DEFAULT_H = 16.0 / 31.0
TALL_CAM_H = 0.18 + 0.12 * 0.96


class HeightMotion:
    """Call-mode motion double: records every height it was sent; `fail` makes sends raise (not delivered)."""

    def __init__(self) -> None:
        self.heights_sent: list[float] = []
        self.fail = False

    def set_axes(self, **kw: Any) -> int:
        if self.fail:
            raise OSError("no route to robot")
        if kw.get("height") is not None:
            self.heights_sent.append(float(kw["height"]))
        return 1

    def neutral(self) -> int:
        if self.fail:
            raise OSError("no route to robot")
        return 1


def _tel() -> SimpleNamespace:
    now = time.monotonic()
    return SimpleNamespace(pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.0, obstacle_cm=0, pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0,
                           session_odom_m=0.0, robot_state=int(RobotPostureState.BALANCING), robot_state_ts=now, battery_soc=85,
                           targets=[], tracking_active=False, charging=False, topic_ts={}, ts=now)


def _client() -> SimpleNamespace:
    return SimpleNamespace(connected=True, telemetry=_tel(), motion=HeightMotion())


def _executor(tmp_path: Path) -> DroidExecutor:
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, simulator=None, client=_client(),
                           get_latest_jpeg=lambda: None, connection_gen=1)
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", skip_startup_warmup=True, visual_obstacle_guard=False,
                      idle_life_enabled=False)
    return DroidExecutor(link, cfg)  # type: ignore[arg-type]


async def _ticks(n: int = 5) -> None:
    await asyncio.sleep(0.02 * n)


def _core(commanded: float | None, delivered: float | None) -> SimpleNamespace:
    return SimpleNamespace(stance_heights=lambda: (commanded, delivered))


def test_stance_height_prefers_delivered_then_commanded_then_default() -> None:
    assert stance_height(_core(0.96, 0.96)) == (0.96, "delivered")
    assert stance_height(_core(0.08, 0.96)) == (0.96, "delivered")  # not delivered yet: the robot still holds 0.96
    assert stance_height(_core(0.96, None)) == (0.96, "commanded")  # e.g. a new connection before its first send
    assert stance_height(_core(None, None)) == (pytest.approx(DEFAULT_H), "default")
    assert depth_camera_height_m(0.96) == pytest.approx(TALL_CAM_H)
    assert depth_camera_height_m(DEFAULT_H) == pytest.approx(0.18 + 0.12 * DEFAULT_H)
    assert depth_camera_height_m(5.0) == 0.32 and depth_camera_height_m(-1.0) == 0.18


def test_executor_without_motion_core_falls_back_to_active_cmd() -> None:
    assert executor_stance_height(SimpleNamespace(active_cmd=(0.0, 0.0, 0.7))) == (0.7, "active_cmd")
    assert executor_stance_height(SimpleNamespace()) == (pytest.approx(DEFAULT_H), "default")


@pytest.mark.parametrize(("level", "expected"), [("tall", 0.96), ("low", 0.08), ("normal", DEFAULT_H), (0.7, 0.7), (1.4, 1.0)])
def test_height_command_reaches_the_depth_camera(tmp_path: Path, level: Any, expected: float) -> None:
    ex = _executor(tmp_path)

    async def run() -> None:
        await ex._execute_one(DroidAction("height", {"level": level}))
        await _ticks()

    asyncio.run(run())
    assert ex.link.client.motion.heights_sent[-1] == pytest.approx(expected)
    assert ex.motion_core.stance_heights() == (pytest.approx(expected), pytest.approx(expected))
    assert executor_stance_height(ex) == (pytest.approx(expected), "delivered")


def test_stop_path_reset_of_active_cmd_does_not_move_the_depth_camera(tmp_path: Path) -> None:
    """Stop paths write active_cmd = (0, 0, 16/31) without sending a height; the robot is still tall."""
    ex = _executor(tmp_path)

    async def run() -> None:
        await ex._execute_one(DroidAction("height", {"level": "tall"}))
        await _ticks()
        await ex.preempt_stop(estop=False, beep=False)
        ex.motion_core.on_frame = None  # freeze the per-tick mirror so the reset below stays visible
        ex.active_cmd = (0.0, 0.0, DEFAULT_H)  # the reset as the stop paths write it, before the next tick mirrors
        await _ticks()

    asyncio.run(run())
    assert ex.active_cmd[2] == pytest.approx(DEFAULT_H)
    assert executor_stance_height(ex) == (0.96, "delivered")
    assert DEFAULT_H not in ex.link.client.motion.heights_sent  # STOP sent no stance change


def test_undelivered_height_is_not_the_camera_height(tmp_path: Path) -> None:
    ex = _executor(tmp_path)
    motion = ex.link.client.motion

    async def run() -> None:
        await ex._execute_one(DroidAction("height", {"level": "tall"}))
        await _ticks()
        motion.fail = True
        await ex._execute_one(DroidAction("height", {"level": "low"}))
        await _ticks()

    asyncio.run(run())
    assert ex.motion_core.stance_heights() == (pytest.approx(0.08), pytest.approx(0.96))
    assert executor_stance_height(ex) == (0.96, "delivered")


def test_new_connection_gets_motion_cores_height_and_the_camera_agrees(tmp_path: Path) -> None:
    """5d47bf4 on MotionCore: the new client gets MotionCore's stance, not a latch of its own, and the camera follows
    what was delivered to it. Under the stance rules (AGENTS.md) an operator height belongs to the connection it was
    set on, so MotionCore's stance for a new connection is DEFAULT_BODY_HEIGHT (16/31): the old 0.96 never crosses
    the reconnect, on the wire or in the depth camera height."""
    ex = _executor(tmp_path)

    async def run() -> SimpleNamespace:
        await ex._execute_one(DroidAction("height", {"level": "tall"}))
        await _ticks()
        new = _client()
        ex.link.client = new
        ex.link.connection_gen = 2
        await _ticks()
        return new

    new = asyncio.run(run())
    assert new.motion.heights_sent == [pytest.approx(DEFAULT_H)]
    assert ex.motion_core.stance_heights() == (pytest.approx(DEFAULT_H), pytest.approx(DEFAULT_H))
    assert executor_stance_height(ex) == (pytest.approx(DEFAULT_H), "delivered")


def test_stale_action_cannot_set_the_height_after_a_reconnect(tmp_path: Path) -> None:
    """4aff620 / 070765b on MotionCore: a lease from before the reconnect is fenced, so it cannot change the stance.
    Its own earlier raise ends with it too (stance rules: a temporary height ends with its lease, and a new connection
    starts at DEFAULT_BODY_HEIGHT), so neither the stale request (0.08) nor the pre-reconnect raise (0.96) goes out."""
    ex = _executor(tmp_path)
    core = ex.motion_core
    lease = core.acquire("drive", bind_task=False)
    assert core.set_height(0.96, lease=lease)
    assert core.stance_heights()[0] == 0.96
    ex.link.client = _client()
    ex.link.connection_gen = 2
    assert not core.set_height(0.08, lease=lease)
    commanded, delivered = core.stance_heights()
    assert commanded == pytest.approx(DEFAULT_H)
    assert delivered is None or delivered == pytest.approx(DEFAULT_H)  # nothing stale was delivered to the new client


def test_stance_height_log_once_a_minute_and_warns_while_undelivered(caplog: pytest.LogCaptureFixture) -> None:
    clock = SimpleNamespace(t=1000.0)
    log = StanceHeightLog(clock=lambda: clock.t)
    caplog.set_level(logging.INFO, logger="beni_droid.stance_height")

    assert log.maybe_log(core=_core(0.08, 0.96), used=0.96, source="delivered", cam_height_m=TALL_CAM_H)
    clock.t += 30.0
    assert not log.maybe_log(core=_core(0.96, 0.96), used=0.96, source="delivered", cam_height_m=TALL_CAM_H)
    clock.t += 31.0
    assert log.maybe_log(core=_core(0.96, 0.96), used=0.96, source="delivered", cam_height_m=TALL_CAM_H)
    recs = caplog.records
    assert len(recs) == 2
    assert recs[0].levelno == logging.WARNING and "NOT YET DELIVERED" in recs[0].getMessage()
    assert "commanded=0.080 delivered=0.960" in recs[0].getMessage()
    assert recs[1].levelno == logging.INFO and "NOT YET DELIVERED" not in recs[1].getMessage()


def test_navigator_depth_scan_uses_motion_cores_stance(tmp_path: Path) -> None:
    """End to end: `height tall`, a stop-path reset of active_cmd[2], then navigate. Every depth scan uses the stance
    MotionCore last delivered (0.96, then whatever gait tier the navigator itself commands), never the reset 16/31."""
    from beni_droid.world_model import RoomWorldModel

    ex = _executor(tmp_path)
    heights: list[float] = []
    delivered: list[float | None] = []

    async def run() -> None:
        await ex._execute_one(DroidAction("height", {"level": "tall"}))
        await _ticks()
        wm = RoomWorldModel(ex.config, scans_root=tmp_path / "no_scans")
        wm.apply_6dof_pnp_localization(
            {"localized": True, "room": "living room", "x_m": 0.5, "y_m": 0.5, "z_m": 0.24, "yaw_deg": 0.0,
             "inliers": 210, "reproj_err_px": 1.4, "confidence": 0.92},
            force_pose=True,
        )
        ex.world_model = wm
        frames = {"i": 0}

        def latest_frame() -> tuple[bytes, float]:
            frames["i"] += 1
            return b"jpg%d" % frames["i"], time.monotonic()

        def on_depth_scan(_jpg: bytes, _pitch: float, cam_h: float) -> dict[str, Any]:
            heights.append(cam_h)
            delivered.append(ex.motion_core.stance_heights()[1])
            ex.active_cmd = (0.0, 0.0, DEFAULT_H)  # a stop-path style reset racing the next scan
            return {"ok": False}

        ex.link.get_latest_frame = latest_frame
        ex._on_depth_scan = on_depth_scan
        mirror = ex.motion_core.on_frame

        def mirror_then_reset(frame: Any, rec: dict[str, Any]) -> None:
            # Worst-case interleaving, made deterministic: a stop path resets active_cmd[2] right after every tick.
            mirror(frame, rec)
            ex.active_cmd = (float(ex.active_cmd[0]), float(ex.active_cmd[1]), DEFAULT_H)

        ex.motion_core.on_frame = mirror_then_reset
        ex.active_cmd = (0.0, 0.0, DEFAULT_H)
        nav = asyncio.create_task(ex._navigate_to_xy(0.5, 1.3, label="Center", auto_stand=False))
        for _ in range(60):
            await asyncio.sleep(0.05)
            if len(heights) >= 2:
                break
        nav.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await nav

    asyncio.run(run())
    assert heights, "navigator never requested a depth scan"
    assert heights[0] == pytest.approx(TALL_CAM_H), heights
    assert all(d is not None and h == pytest.approx(depth_camera_height_m(d)) for h, d in zip(heights, delivered)), (heights, delivered)
