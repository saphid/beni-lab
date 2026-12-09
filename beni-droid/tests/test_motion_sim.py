"""MotionCore on the in-process nebi simulator (loopback only): goals arrive, STOP reaches the wire fast.

Ground truth is the simulator's own pose (`MockNebiRobot.pos_x/pos_y/yaw_rad`) and the joystick frame it last
received (`MockNebiRobot.joystick`). The robot is turned to face +y first: the simulated person stands ~3 m
along +x and MotionCore's people rule would (correctly) refuse to drive toward them.
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any

import pytest
from nebi.types import RobotPostureState

from beni_droid.actions import DroidExecutor
from beni_droid.config import DroidConfig
from beni_droid.robot_link import DroidRobotLink


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


async def _sim_executor(tmp_path: Path) -> tuple[DroidExecutor, DroidRobotLink, Any]:
    cfg = DroidConfig(data_dir=tmp_path, speaker_output="browser", idle_life_enabled=False, engine="reflex",
                      skip_startup_warmup=True, beep_volume=0.0)
    link = DroidRobotLink()
    ex = DroidExecutor(link, cfg)

    async def _quiet(*_a: Any, **_k: Any) -> None:
        return None

    ex.emit_beep = _quiet  # type: ignore[method-assign]
    await link.connect_simulator()
    sim = link.simulator
    sim.posture_state = RobotPostureState.BALANCING
    sim.yaw_rad = math.pi / 2  # face +y, away from the simulated person and the dock
    # Settle before moving: in the first ~second of a simulator session a changing joystick word can stall
    # nebi's simulator->client telemetry for good (reproduced with plain `motion.set_axes`, no beni-droid code),
    # and the drive goal stops on telemetry odometry.
    await asyncio.sleep(2.0)
    return ex, link, sim


@pytest.mark.asyncio
async def test_sim_90_degree_turn_via_motion_core_arrives(tmp_path: Path) -> None:
    ex, link, sim = await _sim_executor(tmp_path)
    try:
        yaw0 = math.degrees(sim.yaw_rad)
        t0 = time.monotonic()
        await ex._drive_turn(90.0)
        await asyncio.sleep(0.4)  # let the simulator's yaw lag settle
        turned = _wrap(math.degrees(sim.yaw_rad) - yaw0)
        assert turned == pytest.approx(90.0, abs=8.0), f"turned {turned:.1f} deg"
        assert time.monotonic() - t0 < 6.0
        assert ex.motion_core.last_frame.surface == "sim"
        # Right turn back
        yaw1 = math.degrees(sim.yaw_rad)
        await ex._drive_turn(-90.0)
        await asyncio.sleep(0.4)
        assert _wrap(math.degrees(sim.yaw_rad) - yaw1) == pytest.approx(-90.0, abs=8.0)
    finally:
        await link.shutdown()


@pytest.mark.asyncio
async def test_sim_3m_straight_drive_via_motion_core_arrives(tmp_path: Path) -> None:
    # nebi's simulator occasionally stops delivering /status/robot/status for good (a transport flake reproduced
    # with plain `motion.set_axes`, no beni-droid code). The distance goal then stops on stale telemetry (safety),
    # which is not what this test measures, so a run with a stalled telemetry stream is retried on a fresh simulator.
    for attempt in range(3):
        ex, link, sim = await _sim_executor(tmp_path / f"a{attempt}")
        peak = {"v": 0.0}

        async def _sample(sim: Any = sim, peak: dict[str, float] = peak) -> None:
            while True:  # observed simulator speed (not the configured cap)
                peak["v"] = max(peak["v"], abs(float(sim.vx_mps)))
                await asyncio.sleep(0.01)

        sampler = asyncio.create_task(_sample())
        try:
            x0, y0, yaw0 = sim.pos_x, sim.pos_y, sim.yaw_rad
            await ex._drive_move({"direction": "forward", "distance_m": 3.0, "speed": 1.0})
            tel_age = time.monotonic() - link.client.telemetry.robot_state_ts
            await asyncio.sleep(0.5)  # coast
            # Whatever happened, the move ended stopped: neutral on the simulator's received frame, robot at rest.
            assert abs(sim.joystick.ly) < 1e-3 and abs(sim.vx_mps) < 0.05, f"attempt {attempt} did not end stopped"
            assert peak["v"] <= ex.motion_core.speed_cap_mps + 0.03, f"peak {peak['v']:.2f} m/s over the cap"
            if tel_age > 0.6:
                continue  # stalled telemetry: the move stopped safely (asserted above); retry on a fresh simulator
            dx, dy = sim.pos_x - x0, sim.pos_y - y0
            dist = math.hypot(dx, dy)
            assert dist == pytest.approx(3.0, abs=0.2), f"drove {dist:.2f} m"
            heading = math.degrees(math.atan2(dy, dx))
            assert abs(_wrap(heading - math.degrees(yaw0))) < 5.0  # straight
            assert peak["v"] >= 0.3  # it really drove at (near) the clear-path cap
            return
        finally:
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
            await link.shutdown()
    pytest.fail("simulator telemetry stalled on all 3 attempts")


@pytest.mark.asyncio
async def test_sim_stop_reaches_the_wire_within_100ms(tmp_path: Path) -> None:
    ex, link, sim = await _sim_executor(tmp_path)
    try:
        lease = ex.motion_core.acquire("drive", bind_task=False)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and abs(sim.joystick.ly) < 0.05:
            ex.motion_core.set_target(0.3, 0.0, lease=lease)
            await asyncio.sleep(0.02)
        assert abs(sim.joystick.ly) >= 0.05, "the simulator never received the forward command"
        t0 = time.monotonic()
        await ex.preempt_stop(estop=False, beep=False)
        while time.monotonic() - t0 < 0.5 and abs(sim.joystick.ly) > 1e-3:
            await asyncio.sleep(0.002)
        latency = time.monotonic() - t0
        assert abs(sim.joystick.ly) <= 1e-3 and latency < 0.1, f"STOP reached the simulator after {latency * 1000:.0f} ms"
        assert not lease.valid
    finally:
        await link.shutdown()
