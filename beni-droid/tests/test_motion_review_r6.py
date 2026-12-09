"""Regression tests for review round 6 (Astra 5/10 on 215928d). Items 1-5 fail on 215928d (item 3's ENOBUFS case is a
companion to the EAGAIN repro). Loopback rig throughout (nebi's real UcpClient on the motor loop vs nebi's UcpServer)."""

from __future__ import annotations

import asyncio
import errno
import struct
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fake_ucp import attach
from nebi.transport.ucp_codec import UCP_CH_CONTROL, decode_ucp_datagram
from nebi.types import RobotPostureState
from test_motion_review_r3 import _FailingSock, _on_motor, _owner, _wait
from ucp_rig import is_neutral_word

FOLDED = int(RobotPostureState.FOLDED)


def _latches(sess: Any, since: float = 0.0) -> list[int]:
    return [(int(a.word) >> 59) & 1 for a in sess.robot.snapshot(since=since)]


def _executor(tmp_path: Any, *, plaintext: bool, state: int = FOLDED, state_age: float = 0.0) -> tuple[Any, Any, Any]:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=plaintext, client=None, get_latest_jpeg=lambda: None,
                           connection_gen=1, allow_blind_plaintext_motion=True)
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    ex.motion_core.start()
    tel = SimpleNamespace(targets=[], pitch_deg=0.0, roll_deg=0.0, tracking_active=False, charging=False, is_locked=False,
                          robot_state=state, robot_state_ts=time.monotonic() - state_age, battery_soc=90)
    link.client, sess = attach(ex.motion_core, telemetry=tel)
    return ex, link, sess


# ---------------------------------------------------------------------------
# 1. toolbar stand: a STOP while it waits for fresh posture voids it (no new lease afterwards)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_1_stand_waiting_for_fresh_posture_is_voided_by_a_stop(tmp_path: Any) -> None:
    ex, link, sess = _executor(tmp_path, plaintext=False, state_age=10.0)  # FOLDED, but the report is stale
    task = asyncio.ensure_future(ex._ensure_standing(force=True))  # what POST /api/robot/posture stand runs
    await asyncio.sleep(0.2)  # waiting for a fresh posture report
    await ex.preempt_stop(estop=False, beep=False)
    t_stop = time.monotonic()
    link.client.telemetry.robot_state_ts = time.monotonic()  # now a fresh FOLDED report arrives
    ok = await asyncio.wait_for(task, 8.0)
    await asyncio.sleep(0.1)
    assert not any(_latches(sess, t_stop)), "a stand requested before the STOP reached the wire after it"
    assert ok is False
    ex.motion_core.close()


# ---------------------------------------------------------------------------
# 2. HTTP sit: a STOP confirmed while the request is still in flight is never followed by a fold
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_2_http_sit_never_folds_after_a_stop_during_its_cleanup(tmp_path: Any) -> None:
    from fastapi import FastAPI

    from beni_droid.routes_nav import register_nav_and_media_routes

    ex, link, sess = _executor(tmp_path, plaintext=False, state=int(RobotPostureState.BALANCING))
    core = ex.motion_core
    stop: dict[str, float] = {}

    async def _second_stop() -> None:
        if "t" not in stop:
            stop["t"] = 0.0
            await ex.preempt_stop(estop=False, beep=False)  # a STOP from another client, confirmed mid-request
            stop["t"] = time.monotonic()

    raw_confirm = core.confirm_stop

    async def _confirm(reason: str, **kw: Any) -> bool:
        ok = await raw_confirm(reason, **kw)
        await _second_stop()
        return ok

    async def _camera_mode() -> dict[str, Any]:
        await _second_stop()
        return {}

    core.confirm_stop = _confirm  # type: ignore[method-assign]
    link.client.motion.start_manual_camera_mode = _camera_mode
    runtime = SimpleNamespace(link=link, executor=ex, npc=None, config=SimpleNamespace(api_token=""), _last_user_activity_ts=0.0)
    app = FastAPI()
    register_nav_and_media_routes(app, runtime, static_dir=tmp_path)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/robot/posture")
    res = await endpoint({"action": "sit"})
    await asyncio.sleep(0.2)
    assert stop.get("t"), "the second STOP never ran"
    assert not any(_latches(sess, stop["t"])), "the sit folded after a confirmed STOP"
    assert res.get("ok") is False, res
    core.close()


# ---------------------------------------------------------------------------
# 3. a refused datagram is gone: EAGAIN never queues a fold that drains later (and ENOBUFS never sends one)
# ---------------------------------------------------------------------------


class _RefuseFirstFold:
    """The endpoint's socket, except the first datagram carrying a channel-0 word with bit 59 = 1 is refused."""

    def __init__(self, real: Any, exc: OSError) -> None:
        self._real, self._exc, self.fired = real, exc, False

    def _check(self, data: bytes) -> None:
        if self.fired or data.startswith(b"ucp:"):
            return
        for s in decode_ucp_datagram(bytes(data)):
            if s.channel == UCP_CH_CONTROL and not s.reliable and len(s.payload) == 8 and (struct.unpack("<Q", s.payload)[0] >> 59) & 1:
                self.fired = True
                raise self._exc

    def send(self, data: bytes, *a: Any) -> int:
        self._check(data)
        return self._real.send(data, *a)

    def sendto(self, data: bytes, *a: Any) -> int:
        self._check(data)
        return self._real.sendto(data, *a)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


async def _sit_with_refused_first_fold(exc: OSError) -> tuple[Any, list[int], Any]:
    core, link, sess = _owner()
    ep = link.client.ucp
    tr = ep.inner._transport
    fake = _RefuseFirstFold(tr._sock, exc)
    _on_motor(core, lambda: setattr(tr, "_sock", fake))
    lease = core.acquire("posture", bind_task=False)
    res = await core.sit(lease)
    await asyncio.sleep(0.3)  # anything queued has drained by now
    assert fake.fired
    latches = _latches(sess)
    core.close()
    return res, latches, ep


@pytest.mark.asyncio
async def test_3a_eagain_on_a_fold_frame_is_dropped_not_queued() -> None:
    res, latches, ep = await _sit_with_refused_first_fold(BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable"))
    assert not res.ok and res.latch == 0, res
    assert not any(latches), "a fold reported unconfirmed reached the robot later (queued datagram drained)"
    assert ep.send_dropped == 1


@pytest.mark.asyncio
async def test_3b_enobufs_on_a_fold_frame_is_unconfirmed_and_never_sent() -> None:
    res, latches, _ = await _sit_with_refused_first_fold(OSError(errno.ENOBUFS, "No buffer space available"))
    assert not res.ok and res.latch == 0, res
    assert not any(latches)


# ---------------------------------------------------------------------------
# 4. a new connection's no-delivery deadline starts at activation; a delivered neutral precedes any motion
# ---------------------------------------------------------------------------


def _reconnect_with_failing_socket(core: Any, ep: Any) -> Any:
    st: dict[str, Any] = {}

    async def _go() -> None:
        await ep._connect_on_motor(2.0, 3, False)
        tr = ep.inner._transport  # before the first tick: no datagram after the handshake gets out
        st["tr"], st["real"] = tr, tr._sock
        tr._sock = _FailingSock(tr._sock)

    _on_motor(core, ep._close_on_motor)
    _on_motor(core, _go)
    return st


@pytest.mark.asyncio
async def test_4_failing_sends_from_connection_start_revoke_and_recover_neutral() -> None:
    core, link, sess = _owner()
    ep = link.client.ucp
    t0 = time.monotonic()
    st = _reconnect_with_failing_socket(core, ep)
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    await asyncio.sleep(0.17)  # ~9 failed sends
    assert not lease.valid and "stall" in lease.why_invalid, lease.why_invalid
    lease2 = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease2, ly=0.5)
    await asyncio.sleep(0.03)
    t_fix = time.monotonic()
    _on_motor(core, lambda: setattr(st["tr"], "_sock", st["real"]))
    assert await _wait(lambda: len(sess.robot.snapshot(since=t_fix)) >= 3)
    first = sess.robot.snapshot(since=t_fix)[0]  # nothing got out between the handshake and t_fix
    assert all(is_neutral_word(a.word) for a in sess.robot.snapshot(since=t0) if a.t < t_fix)
    assert is_neutral_word(first.word), "the first datagram after the failing sends was moving"
    core.close()


# ---------------------------------------------------------------------------
# 5. a sit never re-arms (1 -> 0 -> 1) without fresh BALANCING evidence, plaintext or not
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_5_second_sit_without_balancing_evidence_never_sends_a_stand_edge(tmp_path: Any) -> None:
    ex, link, sess = _executor(tmp_path, plaintext=True, state=FOLDED, state_age=10.0)
    core = ex.motion_core
    lease = core.acquire("posture", bind_task=False)
    assert (await ex.sit(link.client, lease=lease)).get("ok") is True  # latch 0 -> 1
    assert await _wait(lambda: 1 in _latches(sess))
    t1 = time.monotonic()
    res = await ex.sit(link.client, lease=lease)  # the latch is already 1 and nothing says the robot is balancing
    await asyncio.sleep(0.2)
    assert all(_latches(sess, t1)), "a second sit sent a 0 (stand) edge"
    assert res.get("ok") is False and res.get("reason") == "posture_unverified", res
    core.close()


# ---------------------------------------------------------------------------
# 6. [should] the connect seed is persisted only with a delivered joystick datagram
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_6_latch_seed_is_persisted_only_after_a_delivered_send(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from nebi import latch as nebi_latch

    monkeypatch.setenv("PYNEBI_LATCH_FORCE_KEY", "rig-robot")
    monkeypatch.setenv("PYNEBI_LATCH_FILE", str(tmp_path / "latch.json"))
    core, link, sess = _owner()
    ep = link.client.ucp
    assert await _wait(lambda: "rig-robot" in nebi_latch._read()["robots"])
    (tmp_path / "latch.json").unlink()
    st = _reconnect_with_failing_socket(core, ep)
    await asyncio.sleep(0.2)
    assert "rig-robot" not in nebi_latch._read()["robots"], "seed persisted before any joystick datagram was delivered"
    _on_motor(core, lambda: setattr(st["tr"], "_sock", st["real"]))
    assert await _wait(lambda: "rig-robot" in nebi_latch._read()["robots"])
    core.close()


def test_prebench_idle_deadline_is_not_counted_as_a_stall() -> None:
    """Fable pre-bench: a no-delivery expiry with nothing held is an idle expiry (e.g. first connect), not a motor stall."""
    from tests.test_motion_core import _core

    core, _sink, _state = _core()
    try:
        core._stall_revoke(0.15)
        s = core.stats.summary()
        assert s["stalls"] == 0 and s["idle_expiries"] == 1
    finally:
        core.close()


@pytest.mark.asyncio
async def test_prebench_plan_stop_step_bumps_the_stop_generation(tmp_path: Any) -> None:
    """Fable pre-bench: a `stop` step inside a plan must also fence in-flight requests (bump the STOP generation)."""
    from beni_droid.brain import DroidAction

    ex, _link, _sess = _executor(tmp_path, plaintext=False)
    try:
        before = ex._stop_gen
        await ex._execute_one(DroidAction("stop", {}))
        assert ex._stop_gen == before + 1
    finally:
        ex.motion_core.close()
