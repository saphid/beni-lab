"""A TEMPORARY stance never outlives the lease that raised it; an OPERATOR height does, until a new connection.

When a temporary height's lease ends for any reason other than tilt/pickup (normal finish, release, STOP,
preemption, revocation, a stall, a disconnect or reconnect) MotionCore itself returns the commanded body height to
the operator height (DEFAULT_BODY_HEIGHT when there is none): it never depends on the revoked producer's cleanup
(whose write is refused once its lease is gone). An operator height (`persist=True`: brain `height` command,
trackpad height) outlives its lease; every new connection starts at DEFAULT_BODY_HEIGHT. While the tilt interlock is
engaged no height is actuated (the last delivered one goes out); the base comes on the first tick after it clears. A
height change is not translation: sticks stay neutral. The raw wire values of these rules are pinned on the loopback
rig in tests/test_stance_wire.py.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from beni_droid import motion_core as mc
from beni_droid.motion_core import DEFAULT_BODY_HEIGHT, MotionCore

RAISED = 0.94


# ---------------------------------------------------------------------------
# MotionCore unit level (recording sink, stepped by hand)
# ---------------------------------------------------------------------------


class _Sink:
    """Records frames; every write is delivered. `delivered_height` stands in for an endpoint's `wire_height`: the last
    height delivered on this client and connection (`conn()`), None on any other."""

    def __init__(self, conn: Callable[[], Any] = lambda: 0) -> None:
        self.frames: list[mc.Frame] = []
        self.conn = conn
        self.delivered: tuple[Any, float | None] | None = None

    def write(self, frame: mc.Frame, *, client: Any = None, **_kw: Any) -> dict[str, Any]:
        self.frames.append(frame)
        self.delivered = ((id(client), self.conn()), frame.height)
        return {"t": frame.t, "delivered": True, "seq": frame.seq, "height": frame.height}

    def delivered_height(self, client: Any) -> float | None:
        d = self.delivered
        return d[1] if d is not None and d[0] == (id(client), self.conn()) else None


def _core() -> tuple[MotionCore, _Sink, dict[str, Any]]:
    st: dict[str, Any] = {"tilt": False, "stop": 0, "conn": 0}
    sink = _Sink(lambda: st["conn"])
    core = MotionCore(SimpleNamespace(connected=True, client=SimpleNamespace(), connection_gen=0, is_physical=True), sink=sink,
                      tilt_locked=lambda: st["tilt"], stop_gen=lambda: st["stop"], conn_gen=lambda: st["conn"],
                      is_physical=lambda: True, targets=list)
    return core, sink, st


def _raised(core: MotionCore, owner: str = "drive") -> mc.Lease:
    lease = core.acquire(owner, bind_task=False, preempt=True)
    assert core.set_height(RAISED, lease=lease)
    f = core.step()
    assert f.height == pytest.approx(RAISED)
    return lease


def _settled(core: MotionCore) -> mc.Frame:
    f = core.step()
    assert f.is_neutral, f  # a height change is not translation
    return f


@pytest.mark.parametrize("end", ["release", "stop", "stop_gen_only", "revoke_all", "reconnect", "stall", "task_finished"])
def test_height_returns_to_default_when_its_lease_ends(end: str) -> None:
    core, _, st = _core()
    try:
        lease = _raised(core)
        if end == "release":
            core.release(lease)  # normal finish without the producer's own lowering write
        elif end == "stop":
            st["stop"] += 1
            core.revoke_all("stop command")
        elif end == "stop_gen_only":
            st["stop"] += 1  # STOP generation bumped, nobody called revoke_all, no command queued
        elif end == "revoke_all":
            core.revoke_all("robot link lost (timeout)")
        elif end == "reconnect":
            st["conn"] += 1
        elif end == "stall":
            core._stall_revoke(0.2)
        elif end == "task_finished":
            lease.task = SimpleNamespace(done=lambda: True)
        assert not lease.valid
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
        assert not core.set_height(RAISED, lease=lease)  # the revoked lease cannot raise it again
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
    finally:
        core.close()


def test_preemption_restores_default_unless_the_new_owner_sets_a_height() -> None:
    core, _, _ = _core()
    try:
        drive = _raised(core)
        manual = core.acquire("manual", bind_task=False)
        assert not drive.valid
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
        core.release(manual)

        drive = _raised(core)
        manual = core.acquire("manual", bind_task=False)
        assert core.set_height(0.8, lease=manual)  # the new owner's own height wins
        assert _settled(core).height == pytest.approx(0.8)
        # a higher-priority owner may still raise the stance under its own lease
        assert core.set_height(RAISED, lease=manual)
        assert _settled(core).height == pytest.approx(RAISED)
        core.revoke_all("STOP")
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
    finally:
        core.close()


def test_tilt_holds_height_then_restores_default_after_clear() -> None:
    core, _, st = _core()
    try:
        lease = _raised(core)
        st["tilt"] = True
        for _ in range(3):  # no height actuation while tilted: the commanded height does not change
            f = _settled(core)
            assert f.height == pytest.approx(RAISED) and "tilt/pickup interlock" in f.clamps
        assert not lease.valid
        st["tilt"] = False
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
    finally:
        core.close()


def test_tilt_clear_restores_default_before_a_new_lease_moves() -> None:
    core, _, st = _core()
    try:
        _raised(core)
        st["tilt"] = True
        _settled(core)
        st["tilt"] = False
        nxt = core.acquire("drive", bind_task=False)  # granted before any tick saw the clear
        assert core.stance_heights()[0] == pytest.approx(DEFAULT_BODY_HEIGHT)
        assert core.set_target(0.2, 0.0, lease=nxt)
        assert core.step().height == pytest.approx(DEFAULT_BODY_HEIGHT)
    finally:
        core.close()


def test_a_lease_that_never_set_a_height_leaves_it_alone() -> None:
    core, _, _ = _core()
    try:
        lease = core.acquire("drive", bind_task=False)
        core.release(lease)
        assert core.step().height == pytest.approx(DEFAULT_BODY_HEIGHT)  # MotionCore always supplies the height
        lease = _raised(core)
        assert core.clear_height(lease)  # the producer ended its own raise
        assert core.step().height == pytest.approx(DEFAULT_BODY_HEIGHT)
        other = core.acquire("nav", bind_task=False, preempt=True)
        assert core.set_height(0.7, lease=other)
        core.release(lease)  # an old lease ending never touches the current owner's height
        assert core.step().height == pytest.approx(0.7)
    finally:
        core.close()


# ---------------------------------------------------------------------------
# Executor level: `_drive_move` with a raised stance, ended every way
# ---------------------------------------------------------------------------


class _Motion:
    """Call-mode controller double: records every height it is sent and the axes with it."""

    def __init__(self) -> None:
        self.heights: list[float] = []
        self.axes: list[dict[str, float]] = []

    def neutral(self) -> int:
        self.axes.append({})
        return 1

    def set_axes(self, **kw: float) -> int:
        if "height" in kw:
            self.heights.append(kw["height"])
        self.axes.append({k: v for k, v in kw.items() if k != "height"})
        return 1


def _executor(tmp_path: Any) -> tuple[Any, Any, _Motion]:
    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    motion = _Motion()
    tel = SimpleNamespace(robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0,
                          obstacle_cm=0.0, velocity_mps=0.0, battery_soc=90, tracking_active=False, session_odom_m=0.0,
                          robot_state_ts=time.monotonic())
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, simulator=None, connection_gen=0,
                           client=SimpleNamespace(motion=motion, telemetry=tel), get_latest_jpeg=lambda: None)
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    ex = DroidExecutor(link, cfg)
    ex.config.visual_obstacle_guard = False
    return ex, link, motion


async def _until(pred: Callable[[], bool], timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while not pred() and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    return pred()


def _last(m: _Motion) -> float | None:
    return m.heights[-1] if m.heights else None


async def _raised_move(ex: Any, m: _Motion) -> asyncio.Task[Any]:
    # A timed move (no odometry stop); high_clearance raises the stance to 0.94 before driving.
    task = asyncio.create_task(ex._drive_move({"direction": "forward", "duration_s": 3.0, "high_clearance": True}))
    assert await _until(lambda: _last(m) == RAISED), m.heights
    return task


async def _finish(task: asyncio.Task[Any]) -> None:
    try:
        await asyncio.wait_for(task, 2.0)
    except (asyncio.CancelledError, TimeoutError):
        pass


def _run(tmp_path: Any, scenario: Callable[[Any, Any, _Motion], Any]) -> None:
    ex, link, motion = _executor(tmp_path)
    try:
        asyncio.run(scenario(ex, link, motion))
    finally:
        ex.motion_core.close()


def test_move_normal_finish_lowers_to_default(tmp_path: Any) -> None:
    async def go(ex: Any, _link: Any, m: _Motion) -> None:
        await asyncio.wait_for(ex._drive_move({"direction": "forward", "duration_s": 0.3, "high_clearance": True}), 3.0)
        assert RAISED in m.heights
        assert await _until(lambda: _last(m) == DEFAULT_BODY_HEIGHT), m.heights

    _run(tmp_path, go)


def test_stop_mid_raised_move_lowers_to_default(tmp_path: Any) -> None:
    async def go(ex: Any, _link: Any, m: _Motion) -> None:
        task = await _raised_move(ex, m)
        await ex.preempt_stop()  # the operator's STOP: revokes every lease before the move's cleanup runs
        await _finish(task)
        assert await _until(lambda: _last(m) == DEFAULT_BODY_HEIGHT), m.heights

    _run(tmp_path, go)


def test_stop_command_mid_raised_move_lowers_to_default(tmp_path: Any) -> None:
    async def go(ex: Any, _link: Any, m: _Motion) -> None:
        task = await _raised_move(ex, m)
        ex.bump_stop_gen()  # the "stop" action: STOP generation + revoke_all, the move task keeps running
        ex.motion_core.revoke_all("stop command")
        assert await _until(lambda: _last(m) == DEFAULT_BODY_HEIGHT), m.heights
        await _finish(task)
        assert _last(m) == DEFAULT_BODY_HEIGHT

    _run(tmp_path, go)


def test_manual_preemption_mid_raised_move_lowers_to_default(tmp_path: Any) -> None:
    async def go(ex: Any, _link: Any, m: _Motion) -> None:
        task = await _raised_move(ex, m)
        assert ex.manual_drive(ly=0.0, turn=0.0)  # operator takes over without choosing a height
        assert await _until(lambda: _last(m) == DEFAULT_BODY_HEIGHT), m.heights
        await _finish(task)
        assert _last(m) == DEFAULT_BODY_HEIGHT
        ex.manual_release()

    _run(tmp_path, go)


def test_manual_preemption_keeps_the_manual_owners_height(tmp_path: Any) -> None:
    async def go(ex: Any, _link: Any, m: _Motion) -> None:
        task = await _raised_move(ex, m)
        assert ex.manual_drive(ly=0.0, turn=0.0, height=0.8)
        assert await _until(lambda: _last(m) == 0.8), m.heights
        await _finish(task)
        await asyncio.sleep(0.1)
        assert _last(m) == 0.8  # the preempted move's cleanup never overrides the new owner
        ex.manual_release()
        assert await _until(lambda: _last(m) == DEFAULT_BODY_HEIGHT), m.heights

    _run(tmp_path, go)


def test_reconnect_mid_raised_move_new_client_starts_at_default(tmp_path: Any) -> None:
    async def go(ex: Any, link: Any, m: _Motion) -> None:
        task = await _raised_move(ex, m)
        fresh = _Motion()
        link.connection_gen += 1  # reconnect: every lease bound to the old connection is revoked
        link.client = SimpleNamespace(motion=fresh, telemetry=link.client.telemetry)
        await _finish(task)
        assert await _until(lambda: bool(fresh.heights)), fresh.heights
        await asyncio.sleep(0.1)
        assert RAISED not in fresh.heights and fresh.heights[0] == DEFAULT_BODY_HEIGHT, fresh.heights

    _run(tmp_path, go)


def test_tilt_mid_raised_move_holds_then_lowers_after_clear(tmp_path: Any) -> None:
    async def go(ex: Any, _link: Any, m: _Motion) -> None:
        task = await _raised_move(ex, m)
        ex._tilt_interlock = True  # picked up
        ex.motion_core.revoke_all("tilt/pickup interlock")
        n = len(m.heights)
        await _finish(task)
        await asyncio.sleep(0.2)
        assert m.heights[n:] == [], m.heights  # no height actuated while tilted
        assert _last(m) == RAISED
        ex._tilt_interlock = False  # set down: interlock clears
        assert await _until(lambda: _last(m) == DEFAULT_BODY_HEIGHT), m.heights

    _run(tmp_path, go)


# ---------------------------------------------------------------------------
# OPERATOR height (`persist=True`): outlives its lease, never a new connection
# ---------------------------------------------------------------------------

OPERATOR = 0.3


def _operator(core: MotionCore, owner: str = "drive") -> mc.Lease:
    lease = core.acquire(owner, bind_task=False, preempt=True)
    assert core.set_height(OPERATOR, lease=lease, persist=True)
    assert core.step().height == pytest.approx(OPERATOR)
    return lease


def _end(core: MotionCore, st: dict[str, Any], lease: mc.Lease, end: str) -> None:
    if end == "release":
        core.release(lease)
    elif end == "stop":
        st["stop"] += 1
        core.revoke_all("stop command")
    elif end == "stop_gen_only":
        st["stop"] += 1
    elif end == "revoke_all":
        core.revoke_all("robot link lost (timeout)")
    elif end == "stall":
        core._stall_revoke(0.2)
    elif end == "task_finished":
        lease.task = SimpleNamespace(done=lambda: True)
    elif end == "preempt":
        core.release(core.acquire("manual", bind_task=False))  # a takeover that sets no height, then ends
    else:
        raise AssertionError(end)
    assert not lease.valid


@pytest.mark.parametrize("end", ["release", "stop", "stop_gen_only", "revoke_all", "stall", "task_finished", "preempt"])
def test_operator_height_persists_after_its_lease_ends(end: str) -> None:
    core, _, st = _core()
    try:
        lease = _operator(core)
        _end(core, st, lease, end)
        for _ in range(3):
            assert _settled(core).height == pytest.approx(OPERATOR)
        assert core.base_height() == pytest.approx(OPERATOR)
        nxt = core.acquire("manual", bind_task=False, preempt=True)  # a new lease starts at the operator height
        assert core.set_target(0.2, 0.0, lease=nxt)
        assert core.step().height == pytest.approx(OPERATOR)
    finally:
        core.close()


@pytest.mark.parametrize("end", ["release", "stop", "stop_gen_only", "revoke_all", "stall", "task_finished", "preempt"])
def test_temporary_raise_over_operator_height_restores_operator_height(end: str) -> None:
    core, _, st = _core()
    try:
        core.release(_operator(core))
        lease = _raised(core)  # TEMPORARY (the default) on top of the operator height
        _end(core, st, lease, end)
        assert _settled(core).height == pytest.approx(OPERATOR)
        assert _settled(core).height == pytest.approx(OPERATOR)
    finally:
        core.close()


def test_a_new_operator_height_replaces_the_old_one_and_a_temporary_one_never_does() -> None:
    core, _, _ = _core()
    try:
        core.release(_operator(core))
        lease = core.acquire("drive", bind_task=False, preempt=True)
        assert core.set_height(0.7, lease=lease, persist=True)
        core.release(lease)
        assert _settled(core).height == pytest.approx(0.7)
        lease = core.acquire("drive", bind_task=False, preempt=True)
        assert core.set_height(0.9, lease=lease)
        assert _settled(core).height == pytest.approx(0.9)
        core.release(lease)
        assert _settled(core).height == pytest.approx(0.7)
        assert core.status()["height"]["operator"] == pytest.approx(0.7)
    finally:
        core.close()


def test_reconnect_resets_operator_height_to_default() -> None:
    core, _, st = _core()
    try:
        core.release(_operator(core))
        assert _settled(core).height == pytest.approx(OPERATOR)
        st["conn"] += 1  # a new connection
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
        assert core.base_height() == pytest.approx(DEFAULT_BODY_HEIGHT)
        core.release(_raised(core))  # a temporary raise on the new connection returns to the default
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
    finally:
        core.close()


def test_reconnect_with_the_operator_lease_still_holding_resets_to_default() -> None:
    core, _, st = _core()
    try:
        lease = _operator(core)  # the operator's lease still holds motion when the connection is replaced
        st["conn"] += 1
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
        assert not lease.valid
    finally:
        core.close()


def test_reconnect_while_tilted_sends_default_never_the_old_height() -> None:
    core, _, st = _core()
    try:
        core.release(_operator(core))
        st["tilt"] = True
        st["conn"] += 1
        for _ in range(3):  # never the old connection's height: nothing was delivered on the new one yet
            f = _settled(core)
            assert f.height == pytest.approx(DEFAULT_BODY_HEIGHT) and "tilt/pickup interlock" in f.clamps
        st["tilt"] = False
        assert _settled(core).height == pytest.approx(DEFAULT_BODY_HEIGHT)
    finally:
        core.close()


def test_brain_height_command_persists_end_to_end(tmp_path: Any) -> None:
    from beni_droid.actions import HEIGHT_MAP
    from beni_droid.brain import _match_reflex

    low = HEIGHT_MAP["low"]

    async def go(ex: Any, link: Any, m: _Motion) -> None:
        plan = _match_reflex("crouch")  # "Stealth mode!"
        assert plan is not None and [a.cmd for a in plan.actions] == ["height"]
        assert (await ex.execute_plan(plan))["ok"]
        assert await _until(lambda: ex._active_task is not None and ex._active_task.done(), 3.0)
        assert await _until(lambda: _last(m) == low), m.heights
        await asyncio.sleep(0.2)  # the plan's lease is gone; the operator height stays
        assert _last(m) == low and ex.motion_core.status()["lease"] is None

        # A temporary raise on top returns to the operator height: on normal finish ...
        await asyncio.wait_for(asyncio.create_task(
            ex._drive_move({"direction": "forward", "duration_s": 0.3, "high_clearance": True})), 3.0)
        assert RAISED in m.heights
        assert await _until(lambda: _last(m) == low), m.heights
        # ... and on STOP mid-move
        task = await _raised_move(ex, m)
        await ex.preempt_stop()
        await _finish(task)
        assert await _until(lambda: _last(m) == low), m.heights
        await asyncio.sleep(0.1)
        assert _last(m) == low

        # A new connection starts at the default regardless of the operator height.
        fresh = _Motion()
        link.connection_gen += 1
        link.client = SimpleNamespace(motion=fresh, telemetry=link.client.telemetry)
        assert await _until(lambda: bool(fresh.heights)), fresh.heights
        await asyncio.sleep(0.1)
        assert low not in fresh.heights and fresh.heights[0] == DEFAULT_BODY_HEIGHT, fresh.heights

    _run(tmp_path, go)


def test_trackpad_height_persists_after_release_and_reverse_lift_stays_temporary(tmp_path: Any) -> None:
    from beni_droid.trackpad import TrackpadDriveHub

    async def go(ex: Any, link: Any, m: _Motion) -> None:
        rt = SimpleNamespace(executor=ex, link=link, config=SimpleNamespace(obstacle_stop_cm=38), _last_clearance=None,
                             _manual_drive_active=False, _manual_drive_ts=0.0, _manual_drive_cmd=(0.0, 0.0, DEFAULT_BODY_HEIGHT))
        hub = TrackpadDriveHub(rt)
        ws = object()
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.6, "h": OPERATOR})  # driving with a pinched-down height
        assert await _until(lambda: _last(m) == OPERATOR), m.heights
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.0, "h": OPERATOR})  # finger lifted: manual_release(height=...)
        assert ex.motion_core.status()["lease"] is None
        await asyncio.sleep(0.2)
        assert _last(m) == OPERATOR  # the manual lease ended; the operator's height stays

        # The automatic carpet reverse lift (no explicit height) is temporary: back to the operator height.
        lift = hub.config.reverse_lift_height
        await hub.handle_drive(ws, {"x": 0.0, "y": -0.8})
        assert await _until(lambda: _last(m) == lift), m.heights
        await hub.handle_drive(ws, {"x": 0.0, "y": 0.0})  # released inside the 220 ms lift hold
        assert await _until(lambda: _last(m) == OPERATOR), m.heights
        await hub.shutdown()
        await asyncio.sleep(0.1)
        assert _last(m) == OPERATOR

    _run(tmp_path, go)
