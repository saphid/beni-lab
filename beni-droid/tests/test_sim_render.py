"""nebi 0.2.0's simulator renderer raises (PIL rounded_rectangle: y1 < y0) for the sim person at a roll of ~77-100
deg, i.e. during every roll flip; the exception killed the sim's 25 Hz loop and froze all telemetry (the cause of
the flaky test_executor_full_stunts_and_preemption_on_simulator: roll stuck at ~60 deg -> tilt interlock)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest


def test_nebi_renderer_raises_mid_roll_flip_and_fail_soft_render_keeps_going() -> None:
    from nebi.simulator import MockNebiRobot

    from beni_droid.robot_link import fail_soft_render

    sim = MockNebiRobot(host="127.0.0.1", ucp_port=0, http_port=0)
    sim.last_rgb_frame = sim.render_fpv_frame(1.0)
    sim.roll_deg = 85.0
    with pytest.raises(ValueError):  # the nebi bug (if this stops raising, nebi fixed it: drop the workaround)
        sim.render_fpv_frame(1.0)
    fail_soft_render(sim)
    assert sim.render_fpv_frame(1.0) is sim.last_rgb_frame


@pytest.mark.asyncio
async def test_simulator_telemetry_survives_a_roll_flip(tmp_path: Any) -> None:
    from beni_droid.robot_link import DroidRobotLink

    link = DroidRobotLink(simulator_only=True)
    try:
        await link.connect_simulator()
        sim, tel = link.simulator, link.client.telemetry
        await asyncio.sleep(0.3)
        sim.stunt_dir, sim.stunt_timer = 4, 0.75  # a right (roll) flip, as the robot's joystick handler starts it
        await asyncio.sleep(1.5)
        age = time.monotonic() - float(tel.topic_ts.get("/status/robot/status", 0.0))
        assert age < 0.5, f"status telemetry stopped {age:.2f} s ago (sim loop died)"
        assert abs(float(tel.roll_deg)) < 5.0, tel.roll_deg  # the flip finished and the robot is upright again
    finally:
        await link.shutdown()
