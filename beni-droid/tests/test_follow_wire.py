"""Follow-me on the wire: real nebi `UcpClient` on MotionCore's motor loop against nebi's real `UcpServer`
(tests/ucp_rig.py). Assertions are on the words the 'robot' received, located by sn / arrival time.

1. STOP mid-follow: the confirmed neutral arrives, and nothing moving arrives after it.
2. Frozen targets (the detection stream stops while the follow keeps commanding, so the 300 ms deadman never fires):
   every word that arrives later than 0.5 s + one tick after the last fresh observation is neutral. Negative control:
   the same run with fresh targets keeps moving past that window.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest
import ucp_rig
from fake_ucp import _ROBOTS
from nebi.types import JoystickState
from ucp_rig import Link, Robot, is_neutral_word

from beni_droid.motion_core import FOLLOW_MAX_AGE_S, FOLLOW_SOURCE, MotionCore

TICK_S = 0.02
WIRE_SLACK_S = 0.03  # loopback delivery + the robot loop's receive timestamp


def _person(d: float = 2.6, tid: int = 101) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=0.5, cy=0.5, distance_m=d, target_id=tid, width=0.2, height=0.5)


class FollowRig:
    def __init__(self) -> None:
        self.st: dict[str, Any] = {"stop": 0, "targets": [_person()], "seen": time.monotonic(), "frozen": False}
        self.link = Link(physical=True)
        self.core = MotionCore(self.link, targets=lambda: self.st["targets"], targets_age=self._age, stop_gen=lambda: self.st["stop"],
                               speed_cap_mps=0.6, people_speed_cap_mps=0.6)
        self.core.start()
        self.robot = Robot()
        _ROBOTS.append(self.robot)

    def _age(self) -> float:
        if not self.st["frozen"]:
            self.st["seen"] = time.monotonic()
        return time.monotonic() - self.st["seen"]

    async def connect(self) -> None:
        self.link.client = await ucp_rig.connect_client(self.core, self.robot.port)

    def lease(self) -> Any:
        lease = self.core.acquire("follow", bind_task=False, preempt=True)
        lease.follow_target, lease.follow_identity = 101, "sam"
        return lease

    async def drive(self, lease: Any, seconds: float, v: float = 0.25) -> None:
        """The follow producer: re-commands at 20 Hz (as run_follow does) for `seconds`."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.core.set_target(v, 0.0, lease=lease, source=FOLLOW_SOURCE)
            await asyncio.sleep(0.05)

    def moving(self, since: float = 0.0) -> list[Any]:
        return [a for a in self.robot.snapshot(since) if JoystickState.unpack_wire(a.word).ly > 0.01]

    def close(self) -> None:
        self.core.close()


@pytest.mark.asyncio
async def test_stop_mid_follow_ends_with_a_receiver_observed_confirmed_neutral() -> None:
    rig = FollowRig()
    try:
        await rig.connect()
        lease = rig.lease()
        t0 = time.monotonic()
        await rig.drive(lease, 0.6)
        assert rig.moving(t0), "no follow motion reached the robot"
        rig.st["stop"] += 1  # the user's STOP: generation bump + confirmed neutral, as preempt_stop does
        confirmed = await rig.core.confirm_stop("STOP")
        assert confirmed is True
        confirm_sn = rig.core.neutral_confirm_sn
        await rig.drive(lease, 0.3)  # the (revoked) follow keeps commanding: refused
        await asyncio.sleep(0.1)
        arr = rig.robot.snapshot(t0)
        i = next(k for k, a in enumerate(arr) if a.sn == confirm_sn)
        assert is_neutral_word(arr[i].word)
        assert all(is_neutral_word(a.word) for a in arr[i:]), "a moving word arrived after the confirmed neutral"
        assert not lease.valid
    finally:
        rig.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("freeze", [True, False])
async def test_frozen_targets_go_neutral_within_the_age_limit_plus_one_tick(freeze: bool) -> None:
    rig = FollowRig()
    try:
        await rig.connect()
        lease = rig.lease()
        t0 = time.monotonic()
        await rig.drive(lease, 0.6)
        assert rig.moving(t0)
        t_last_fresh = time.monotonic()
        rig.st["frozen"] = freeze  # the detection stream stops (the producer does not)
        rig.st["seen"] = t_last_fresh
        await rig.drive(lease, 1.2)
        late = [a for a in rig.robot.snapshot(t_last_fresh + FOLLOW_MAX_AGE_S + TICK_S + WIRE_SLACK_S)]
        assert len(late) >= 20
        if freeze:
            assert all(is_neutral_word(a.word) for a in late), [JoystickState.unpack_wire(a.word).ly for a in late][:10]
            assert any("follow: target observation stale" in c for c in rig.core.last_frame.clamps)
        else:  # negative control: fresh targets keep the follow moving through the same window
            assert any(not is_neutral_word(a.word) for a in late)
    finally:
        rig.close()
