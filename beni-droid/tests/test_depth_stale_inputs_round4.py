"""Depth never fails open: review round 4 findings R1-R2.

R1  A rejected scan left the previous clear scan in force. Clear scan at 10.00 s, rejected (all-NaN) scan at 10.15 s:
    the navigator still drove forward at 12.49 s with depth required, because only a valid reply replaced the held
    scan (`resolve_effective_depth` keeps one up to 2.5 s / 40 deg). A request that raised was swallowed the same way.
R2  `/api/depth/scan` on a frozen video stream (telemetry still live) stamped the cached JPEG's free rays at the robot's
    current pose into the shared obstacle memory, clearing obstacles the camera never saw from there.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest

from beni_droid import navigator as navigator_mod
from beni_droid.depth_contract import DEPTH_CONTRACT_VERSION
from beni_droid.local_planner import NUM_DEPTH_SECTORS, DepthTraversabilitySnapshot, MPPIGridPlanner
from beni_droid.navigator import (
    DEPTH_REPLY_MAX_AGE_S,
    NavStepState,
    apply_depth_reply,
    compute_nav_control_step,
    depth_reply_snapshot,
    resolve_effective_depth,
)
from beni_droid.camera_frame import DEPTH_MAX_FRAME_AGE_S
from tests.test_depth_contract import _full_reply
from tests.test_depth_fail_closed_round2 import _Core, _Memory
from tests.test_stance_height_sync import _executor, _ticks

GOAL = [{"x_m": 2.5, "y_m": 0.0}]
REJECTED = {"ok": False, "reason": "insufficient_valid_depth", "contract": DEPTH_CONTRACT_VERSION}


def _clear(source: str = "test_clear") -> DepthTraversabilitySnapshot:
    return DepthTraversabilitySnapshot(
        valid=True,
        source=source,
        sector_clearance_m=tuple([3.0] * NUM_DEPTH_SECTORS),
        min_front_m=3.0,
        best_gap_deg=0.0,
        best_gap_clearance_m=3.0,
    )


def _step(latest: DepthTraversabilitySnapshot, latest_yaw: float, now: float) -> Any:
    return compute_nav_control_step(
        state=NavStepState(),
        planner=MPPIGridPlanner(),
        cur_x=0.0,
        cur_y=0.0,
        cur_yaw=0.0,
        nav_waypoints=GOAL,
        label="Kitchen",
        now=now,
        latest_depth=latest,
        latest_depth_yaw=latest_yaw,
        require_depth=True,
    )


def _fold(latest: DepthTraversabilitySnapshot, yaw: float, reply: Any, cap_ts: float, *, in_time: bool = True) -> Any:
    return apply_depth_reply(latest, yaw, depth_reply_snapshot(reply, cap_ts), cap_yaw=0.0, in_time=in_time)


def _held_clear() -> tuple[DepthTraversabilitySnapshot, float]:
    latest, yaw, use = _fold(DepthTraversabilitySnapshot(), 0.0, _clear(), 10.00)
    assert use and latest.valid and latest.ts == 10.00
    return latest, yaw


# ------------------------------------------------------------------------------------------------ R1 control step


def test_reviewers_repro_rejected_scan_after_a_clear_one_holds() -> None:
    latest, yaw = _held_clear()
    assert _step(latest, yaw, 10.10).cmd_ly > 0.5  # the clear scan drives
    assert resolve_effective_depth(latest, yaw, 0.0, 12.49) is not None  # what kept the old scan in force

    latest, yaw, use = _fold(latest, yaw, REJECTED, 10.15)
    assert not use and not latest.valid and latest.ts == 10.15
    assert latest.source.startswith("rejected:"), latest.source  # reason kept for diagnostics
    for now in (10.20, 11.0, 12.49):
        out = _step(latest, yaw, now)
        assert out.phase == "waiting_depth", out
        assert out.cmd_ly == 0.0 and out.v_mps == 0.0 and out.depth_used is None, out


@pytest.mark.parametrize(
    "reply",
    [DepthTraversabilitySnapshot(valid=False, source="unreachable"), None, "garbage", {"ok": True}],
    ids=["unreachable", "none", "not_a_dict", "malformed"],
)
def test_any_unusable_reply_after_a_clear_scan_holds(reply: Any) -> None:
    latest, yaw = _held_clear()
    latest, yaw, _ = _fold(latest, yaw, reply, 10.15)
    assert not latest.valid and latest.ts == 10.15
    assert _step(latest, yaw, 10.30).phase == "waiting_depth"


def test_late_valid_reply_is_dropped_and_the_clear_scan_keeps_its_normal_age() -> None:
    latest, yaw = _held_clear()
    latest2, yaw2, use = _fold(latest, yaw, _clear("late_blocked"), 10.15, in_time=False)
    assert not use and latest2 is latest and yaw2 == yaw
    assert _step(latest2, yaw2, 11.50).cmd_ly > 0.5  # still the clear scan, inside its 2.5 s window
    assert _step(latest2, yaw2, 12.60).phase == "waiting_depth"  # and it still expires on time


def test_late_invalid_reply_still_holds() -> None:
    """Lateness only makes a clearance claim stale. "No depth at 10.15 s" is newer evidence than the 10.00 s scan."""
    latest, yaw = _held_clear()
    latest, yaw, _ = _fold(latest, yaw, REJECTED, 10.15, in_time=False)
    assert not latest.valid and _step(latest, yaw, 11.0).phase == "waiting_depth"


def test_invalid_reply_captured_before_the_held_scan_does_not_replace_it() -> None:
    latest, yaw = _held_clear()
    latest2, _, _ = _fold(latest, yaw, REJECTED, 9.90)
    assert latest2 is latest


# ------------------------------------------------------------------------------------------------ R1 navigator loop


def _drive_navigator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_reply: Callable[[], Any], *, delay_s: float = 0.0
) -> tuple[list[tuple[DepthTraversabilitySnapshot, Any]], int]:
    """Run the real `_navigate_to_xy` loop (physical link, so depth is required). `on_depth_scan` answers a clear scan
    until a control step has used it, then `bad_reply()` (after `delay_s`). Returns every control step's (held scan,
    output) and how many steps ran before the bad reply was folded in."""
    from beni_droid.world_model import RoomWorldModel

    ex = _executor(tmp_path)
    steps: list[tuple[DepthTraversabilitySnapshot, Any]] = []
    marks = {"bad_at": -1}
    real_step = navigator_mod.compute_nav_control_step

    def spy(**kw: Any) -> Any:
        out = real_step(**kw)
        steps.append((kw["latest_depth"], out))
        return out

    monkeypatch.setattr(navigator_mod, "compute_nav_control_step", spy)

    async def run() -> None:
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

        async def on_depth_scan(_jpg: bytes, _pitch: float, _cam_h: float) -> Any:
            if not any(s.valid and s.source == "test_clear" for s, _ in steps):
                return _clear()
            if delay_s:
                await asyncio.sleep(delay_s)
            if marks["bad_at"] < 0:
                marks["bad_at"] = len(steps)  # folded in synchronously after this returns: no step in between
            return bad_reply()  # raises for the exception case

        ex.link.get_latest_frame = latest_frame
        ex._on_depth_scan = on_depth_scan
        nav = asyncio.create_task(ex._navigate_to_xy(1.5, 0.5, label="Ahead", auto_stand=False))
        for _ in range(120):
            await asyncio.sleep(0.05)
            if marks["bad_at"] >= 0 and len(steps) >= marks["bad_at"] + 4:
                break
        nav.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await nav

    asyncio.run(run())
    return steps, marks["bad_at"]


def _raise() -> Any:
    raise httpx.ConnectError("depth server gone")


@pytest.mark.parametrize(
    "bad_reply,delay_s,expect_source",
    [
        (lambda: dict(REJECTED), 0.0, "rejected:"),
        (_raise, 0.0, "error:ConnectError"),
        (lambda: dict(REJECTED), DEPTH_REPLY_MAX_AGE_S + 0.1, "rejected:"),
    ],
    ids=["rejected", "request_raises", "late_rejected"],
)
def test_navigator_loop_holds_after_an_unusable_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_reply: Callable[[], Any], delay_s: float, expect_source: str
) -> None:
    steps, bad_at = _drive_navigator(tmp_path, monkeypatch, bad_reply, delay_s=delay_s)
    assert bad_at >= 1, "the navigator never used a clear scan"
    assert any(s.valid and out.cmd_ly > 0.0 for s, out in steps[:bad_at]), [o.phase for _, o in steps[:bad_at]]
    after = steps[bad_at:]
    assert len(after) >= 3, len(after)
    for held, out in after:
        assert not held.valid and held.source.startswith(expect_source), held.source
        assert out.phase == "waiting_depth" and out.cmd_ly == 0.0 and out.v_mps == 0.0, out


def test_navigator_loop_drops_a_late_valid_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps, bad_at = _drive_navigator(tmp_path, monkeypatch, lambda: _clear("test_late"), delay_s=DEPTH_REPLY_MAX_AGE_S + 0.1)
    assert bad_at >= 1
    after = steps[bad_at:]
    assert after
    assert all(held.valid and held.source == "test_clear" for held, _ in after), [h.source for h, _ in after]


# ------------------------------------------------------------------------------------------------ R2 /api/depth/scan
# Since round 5 the route dates the frame itself (`get_latest_frame`), not the hub's last decode: see
# `tests/test_depth_frame_freshness_round5.py` for the hub-level repro.


def _route(tmp_path: Path, frame: Callable[[], Any] | None) -> tuple[Callable[[], Any], _Memory, list[httpx.Request]]:
    from fastapi import FastAPI

    from beni_droid.app import DroidRuntime
    from beni_droid.routes_nav import register_nav_and_media_routes

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_full_reply())

    memory = _Memory()
    link = SimpleNamespace(connected=True, telemetry_summary=lambda: {"pitch_deg": 0.0},
                           get_latest_jpeg=lambda: b"unstamped-frame")  # never used by the route
    if frame is not None:
        link.get_latest_frame = frame
    runtime = SimpleNamespace(
        config=SimpleNamespace(prefer_local_vloc=True, local_vloc_urls=("http://vloc.test:8488",), api_token=""),
        link=link,
        world_model=SimpleNamespace(ekf=SimpleNamespace(initialized=True), pose_x_m=1.0, pose_y_m=2.0, pose_yaw_deg=30.0),
        executor=SimpleNamespace(motion_core=_Core(0.5, 0.5), active_cmd=(0.0, 0.0, 16 / 31), obstacle_memory=memory),
        _vloc_http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        _depth_backoff_until={},
        _last_depth_snap=None,
    )
    runtime.run_depth_traversability = lambda **kw: DroidRuntime.run_depth_traversability(runtime, **kw)  # type: ignore[arg-type]
    app = FastAPI()
    register_nav_and_media_routes(app, runtime, static_dir=tmp_path)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/depth/scan")

    async def call() -> dict[str, Any]:
        try:
            return await endpoint()
        finally:
            await runtime._vloc_http.aclose()

    return call, memory, seen


@pytest.mark.parametrize("age_s", [5.0, DEPTH_MAX_FRAME_AGE_S + 0.2], ids=["frozen_5s", "just_over"])
def test_depth_scan_route_refuses_a_frozen_video_frame(tmp_path: Path, age_s: float) -> None:
    call, memory, seen = _route(tmp_path, lambda: (b"frame", time.monotonic() - age_s))
    res = asyncio.run(call())
    assert res["ok"] is False and res["reason"] == "stale_video_frame", res
    assert res["frame_age_s"] == pytest.approx(age_s, abs=0.15)
    assert seen == []  # no inference on the old frame
    assert memory.stamped == []  # and nothing stamped at the current pose


@pytest.mark.parametrize(
    "frame",
    [None, lambda: (None, None), lambda: (b"frame", math.nan), lambda: (b"", time.monotonic()), lambda: 1 / 0],
    ids=["no_api", "no_frame", "nan_stamp", "empty_bytes", "raises"],
)
def test_depth_scan_route_refuses_without_a_dated_frame(tmp_path: Path, frame: Any) -> None:
    call, memory, seen = _route(tmp_path, frame)
    res = asyncio.run(call())
    assert res["ok"] is False and res["reason"] == "no_video_frame", res
    assert seen == [] and memory.stamped == []


def test_depth_scan_route_scans_a_fresh_frame(tmp_path: Path) -> None:
    call, memory, seen = _route(tmp_path, lambda: (b"fresh-frame", time.monotonic() - 0.1))
    res = asyncio.run(call())
    assert res["ok"] is True, res
    assert len(seen) == 1 and seen[0].content == b"fresh-frame"  # the dated bytes, not get_latest_jpeg()
    assert len(memory.stamped) == 1
