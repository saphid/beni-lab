"""Depth never fails open: review round 2 findings R1-R4.

R1  An unusable metric depth map (all NaN / +Inf / zero ...) produced an `ok` all-clear scan and planner cruise,
    because holes were replaced with distances before anything checked coverage.
R2  The reply validator checked shape and finiteness but not ranges (350 m clearance, cliff risk -1 passed).
R3  A JSON body could override the query's contract (`?contract=1` + body `{"contract": null}` reached inference
    at the legacy 0.24 m; `?contract=2` + body 1 reached inference).
R4  `/api/depth/scan` sent the default 0.24 m camera height at any stance, then cleared obstacle memory with it.
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from beni_droid.depth_contract import (
    CLIFF_RISK_RANGE,
    DEPTH_CONTRACT_VERSION,
    DISTANCE_RANGE_M,
    SCAN_MAX_RANGE_M,
    check_depth_reply,
    resolve_request_contract,
)
from beni_droid.local_planner import (
    NUM_DEPTH_SECTORS,
    SECTOR_ANGLES_DEG,
    UNOBSERVED_SECTOR_CLEARANCE_M,
    UNOBSERVED_SECTOR_CLIFF_RISK,
    DepthTraversabilitySnapshot,
    MPPIGridPlanner,
    compute_traversability_from_metric_depth,
)
from beni_droid.stance_height import depth_camera_height_m
from tests.main_traversability_golden import main_compute_traversability_from_metric_depth
from tests.test_depth_contract import _app, _full_reply, vloc_server  # noqa: F401 (fixture)

# Beni's calibrated 90.2 deg HFOV, at the size the server downsamples to.
H, W = 120, 160
FX = FY = (W / 2.0) / math.tan(math.radians(45.1))
CX, CY = W / 2.0, H / 2.0
NEW_KEYS = {"depth_valid_fraction", "depth_valid_floor_fraction", "unobserved_sectors"}


def _floor(h: int = H, w: int = W, *, wall_m: float = 3.2, cam_h: float = 0.24, pitch_deg: float = 0.0) -> np.ndarray:
    """Open floor up to a wall, as seen by a camera `cam_h` above the floor pitched `pitch_deg` nose-up."""
    fy = FY * h / H
    y_cam = (np.arange(h, dtype=np.float32)[:, None] - h / 2.0) / fy
    pr = math.radians(pitch_deg)
    ray_dz = math.sin(pr) - y_cam * math.cos(pr)
    d = np.where(ray_dz < -0.01, -cam_h / np.minimum(-0.01, ray_dz), wall_m)
    return np.minimum(np.broadcast_to(d, (h, w)), wall_m).astype(np.float32)


def _run(depth: np.ndarray, fn: Any = compute_traversability_from_metric_depth, **kw: Any) -> dict[str, Any]:
    h, w = depth.shape
    return fn(depth, fx=FX * w / W, fy=FY * h / H, cx=w / 2.0, cy=h / 2.0, **kw)


def _plan(reply: dict[str, Any], goal: tuple[float, float] = (3.0, 0.0)) -> Any:
    """Plan on a reply from today's producer, as the server sends it to a contract-1 client."""
    snap = DepthTraversabilitySnapshot.from_api_dict({**reply, "contract": DEPTH_CONTRACT_VERSION}, now=10.0)
    assert snap.valid, snap.source
    return _plan_on(snap, goal)


def _main_plan(reply: dict[str, Any], goal: tuple[float, float] = (3.0, 0.0)) -> Any:
    """Plan on a reply from main's producer as main's client did (no contract check): the bugs as they were."""
    return _plan_on(DepthTraversabilitySnapshot._parse_checked_reply(reply, 10.0), goal)


def _plan_on(snap: DepthTraversabilitySnapshot, goal: tuple[float, float]) -> Any:
    return MPPIGridPlanner().plan(cur_x=0.0, cur_y=0.0, cur_yaw_deg=0.0, goal_x=goal[0], goal_y=goal[1], depth_snap=snap, now=10.0)


# ------------------------------------------------------------------------------------------------ R1 producer


@pytest.mark.parametrize("fill", [math.nan, math.inf, -math.inf, 0.0, -1.0, 25.0], ids=["nan", "+inf", "-inf", "zero", "negative", "beyond_model"])
@pytest.mark.parametrize("calibrate", [False, True], ids=["raw", "auto_calibrate"])
def test_unusable_depth_map_is_rejected_not_clear(fill: float, calibrate: bool) -> None:
    depth = np.full((H, W), fill, dtype=np.float32)
    res = _run(depth, auto_calibrate_floor_scale=calibrate, pitch_deg=11.0 if calibrate else 0.0)
    assert res["ok"] is False and res["reason"] == "insufficient_valid_depth", res
    assert res["depth_valid_fraction"] == 0.0
    assert DepthTraversabilitySnapshot.from_api_dict(res).valid is False


@pytest.mark.parametrize("fill", [math.nan, math.inf], ids=["nan", "+inf"])
def test_main_producer_read_an_unusable_map_as_clear(fill: float) -> None:
    """The bug as found: main's producer turned an all-NaN / all-+Inf map into an open scan the planner cruised on."""
    old = _run(np.full((H, W), fill, dtype=np.float32), fn=main_compute_traversability_from_metric_depth, auto_calibrate_floor_scale=True)
    assert old["ok"] is True and old["min_front_m"] > 2.0 and max(old["sector_cliff_risk"]) == 0.0
    assert _main_plan(old).cmd_ly >= 0.85


def test_map_without_valid_floor_is_rejected() -> None:
    """Half the pixels valid is not enough when the missing half is the floor (low toys, lips and drop-offs)."""
    depth = _floor()
    depth[H // 2 :, :] = math.nan
    res = _run(depth)
    assert res["ok"] is False and res["reason"] == "insufficient_valid_depth"
    assert res["depth_valid_floor_fraction"] < 0.5


def test_mostly_missing_map_is_rejected() -> None:
    depth = _floor()
    depth[:, : int(W * 0.6)] = math.nan
    assert _run(depth)["ok"] is False


def _sector_blocked(res: dict[str, Any], i: int) -> bool:
    return (
        res["sector_clearance_m"][i] == UNOBSERVED_SECTOR_CLEARANCE_M
        and res["sector_lip_m"][i] == UNOBSERVED_SECTOR_CLEARANCE_M
        and res["sector_cliff_risk"][i] == UNOBSERVED_SECTOR_CLIFF_RISK
    )


def test_half_nan_map_blocks_the_unobserved_side() -> None:
    """Left 40% of the image missing (robot-left sectors): those sectors read blocked and cannot clear memory; the
    measured side is unchanged."""
    depth = _floor()
    depth[:, : int(W * 0.4)] = math.nan
    res = _run(depth)
    assert res["ok"] is True, res
    blind = res["unobserved_sectors"]
    assert blind and all(SECTOR_ANGLES_DEG[i] > 0 for i in blind)
    assert all(_sector_blocked(res, i) for i in blind)
    assert 20 in blind  # the far-left sector is fully inside the hole
    seen = [i for i in range(NUM_DEPTH_SECTORS) if i not in blind]
    full = _run(_floor())
    assert all(res["sector_clearance_m"][i] == full["sector_clearance_m"][i] for i in seen if SECTOR_ANGLES_DEG[i] < 0)
    # Unobserved sectors never clear obstacle memory nor stamp a point at the lens.
    blind_angles = {round(float(SECTOR_ANGLES_DEG[i]), 1) for i in blind}
    assert not [r for r in res["free_rays_local"] if r[0] in blind_angles]
    assert res["obstacle_points_local"] == []  # open floor where seen; nothing stamped for the blind sectors
    assert res["min_front_m"] == UNOBSERVED_SECTOR_CLEARANCE_M  # sectors 13-14 are in the centre corridor
    assert check_depth_reply({**res, "contract": DEPTH_CONTRACT_VERSION}) == ""
    # The planner treats the blind side as blocked: no arc toward a goal over there (main cruised into it).
    dec = _plan(res, goal=(1.2, 1.6))
    assert dec.cmd_ly <= 0.3 and dec.cmd_turn <= 0.0, dec
    old = _main_plan(_run(depth, fn=main_compute_traversability_from_metric_depth), goal=(1.2, 1.6))
    assert old.cmd_ly >= 0.85 and old.cmd_turn > 0.0


def test_exactly_half_nan_map_blocks_the_unobserved_half() -> None:
    depth = _floor()
    depth[:, : W // 2] = math.nan
    res = _run(depth)
    assert res["ok"] is True  # exactly at the coverage threshold: kept, but every left sector reads blocked
    assert res["unobserved_sectors"] == [i for i in range(NUM_DEPTH_SECTORS) if SECTOR_ANGLES_DEG[i] > 0.0]
    assert all(_sector_blocked(res, i) for i in res["unobserved_sectors"])
    assert res["min_front_m"] == UNOBSERVED_SECTOR_CLEARANCE_M


def test_nan_in_the_centre_blocks_forward_cruise() -> None:
    depth = _floor()
    depth[:, int(W * 0.3) : int(W * 0.7)] = math.nan
    res = _run(depth)
    assert res["ok"] is True
    assert set(range(6, 15)) <= set(res["unobserved_sectors"])
    assert res["min_front_m"] == 0.0 and res["climbable_front"] is False
    dec = _plan(res)
    assert dec.cmd_ly == 0.0, dec  # main read this map as 3.5 m clear and cruised at 0.9
    old = _run(depth, fn=main_compute_traversability_from_metric_depth)
    assert old["min_front_m"] == SCAN_MAX_RANGE_M and _main_plan(old).cmd_ly >= 0.85


def test_scattered_holes_keep_the_measured_scan() -> None:
    depth = _floor()
    depth[np.random.default_rng(3).random(depth.shape) < 0.3] = math.nan
    res = _run(depth)
    assert res["ok"] is True and res["unobserved_sectors"] == []
    assert res["min_front_m"] == _run(_floor())["min_front_m"]


def _golden_maps() -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    maps: list[tuple[str, np.ndarray, dict[str, Any]]] = [("floor", _floor(), {})]
    obstacle = _floor()
    obstacle[42:102, 62:155] = 0.65  # tall toy garage centre-right
    maps.append(("tall_obstacle", obstacle, {}))
    lip = _floor(180, 240, wall_m=3.0)
    lip[int(90 + 0.319 * FY * 1.5) : int(90 + 0.362 * FY * 1.5) + 1, 70:170] = 0.58  # 4 cm rug lip
    maps.append(("rug_lip", lip, {}))
    pitched = _floor(96, 128, cam_h=0.26, pitch_deg=11.0, wall_m=4.0)
    pitched[36:72, 48:80] = 1.10
    maps.append(("wide_lens_auto_calibrate", pitched * 2.3, {"auto_calibrate_floor_scale": True, "pitch_deg": 11.0, "cam_height_m": 0.26}))
    maps.append(("nose_on_sofa", np.full((H, W), 0.5, np.float32), {"auto_calibrate_floor_scale": True, "pitch_deg": 11.0}))
    rng = np.random.default_rng(7)
    maps.append(("noise_full_model_range", rng.uniform(0.01, 20.0, (H, W)).astype(np.float32), {"pitch_deg": -6.0}))
    maps.append(("large_strided", _floor(360, 480), {"cam_height_m": 0.29}))
    return maps


@pytest.mark.parametrize("name,depth,kw", _golden_maps(), ids=[m[0] for m in _golden_maps()])
def test_valid_map_gives_exactly_mains_scan(name: str, depth: np.ndarray, kw: dict[str, Any]) -> None:
    """Golden: on a map where every pixel is a measurement the producer is unchanged from main (frozen copy).

    Documented exception (not among these maps): at steep nose-up pitch (about 19-25 deg) the outermost sectors see
    no floor even on a fully finite floor, so they read blocked (0 m) where main reported 3.5 m. See
    `test_depth_fail_closed_round3.test_steep_pitch_blocks_only_the_outermost_sectors`."""
    old = _run(depth, fn=main_compute_traversability_from_metric_depth, **kw)
    new = _run(depth, **kw)
    assert old["ok"] is True
    assert {k: new[k] for k in old} == old
    assert set(new) - set(old) == NEW_KEYS
    assert new["unobserved_sectors"] == [] and new["depth_valid_fraction"] == 1.0


# ------------------------------------------------------------------------------------------------ R2 reply bounds


def _producer_bounds_hold(res: dict[str, Any]) -> None:
    lo, hi = DISTANCE_RANGE_M
    for key in ("sector_clearance_m", "sector_lip_m"):
        assert all(lo <= v <= hi for v in res[key]), key
    assert all(CLIFF_RISK_RANGE[0] <= v <= CLIFF_RISK_RANGE[1] for v in res["sector_cliff_risk"])
    assert lo <= res["min_front_m"] <= hi
    reply = {**res, "contract": DEPTH_CONTRACT_VERSION}
    assert check_depth_reply(reply) == "", check_depth_reply(reply)


def test_reply_bounds_cover_everything_the_producer_emits() -> None:
    """The validator's bounds are the producer's: every scan it makes (valid, holed, noisy) passes them."""
    rng = np.random.default_rng(11)
    cases = [m[1] for m in _golden_maps()]
    for frac in (0.0, 0.3, 0.45):
        d = rng.uniform(0.01, 30.0, (H, W)).astype(np.float32)
        d[rng.random(d.shape) < frac] = math.nan
        cases.append(d)
    holed = _floor()
    holed[:, : int(W * 0.4)] = math.nan
    cases.append(holed)
    for d in cases:
        for kw in ({}, {"auto_calibrate_floor_scale": True, "pitch_deg": 11.0}):
            res = _run(d, **kw)
            if res["ok"]:
                _producer_bounds_hold(res)


def _flat(v: float) -> list[float]:
    return [v] * NUM_DEPTH_SECTORS


OUT_OF_RANGE = [
    {"sector_clearance_m": _flat(350.0), "min_front_m": 350.0, "best_gap_clearance_m": 350.0},  # the review's reply
    {"sector_clearance_m": _flat(350.0)},
    {"sector_clearance_m": _flat(3.6)},
    {"sector_clearance_m": [1.0] * 20 + [-0.1]},
    {"sector_lip_m": _flat(350.0)},
    {"sector_lip_m": [-1.0] + [1.0] * 20},
    {"sector_cliff_risk": _flat(-1.0)},
    {"sector_cliff_risk": [0.0] * 20 + [1.5]},
    {"min_front_m": 350.0},
    {"min_front_m": -0.5},
    {"min_front_m": 3.5, "sector_clearance_m": _flat(0.4)},  # front clearer than its own centre sectors
    {"best_gap_clearance_m": 9.0},
    {"climbable_landing_clear_m": 40.0},
    {"climbable_lip_dist_m": -2.0},
    {"best_gap_deg": 120.0},
    {"latency_ms": -5.0},
    {"free_rays_local": [[0.0, 350.0]]},
    {"free_rays_local": [[90.0, 1.0]]},
    {"obstacle_points_local": [[-0.4, 0.0]]},
    {"obstacle_points_local": [[1.0, 50.0]]},
]


@pytest.mark.parametrize("patch", OUT_OF_RANGE, ids=[",".join(p) for p in OUT_OF_RANGE])
def test_out_of_range_reply_is_invalid(patch: dict[str, Any]) -> None:
    reply = {**_full_reply(), **patch}
    assert check_depth_reply(reply).startswith(("out_of_range_", "min_front_m_exceeds")), check_depth_reply(reply)
    assert DepthTraversabilitySnapshot.from_api_dict(reply).valid is False


def test_reviewers_350m_reply_no_longer_authorizes_cruise() -> None:
    reply = {**_full_reply(), "sector_clearance_m": _flat(350.0), "min_front_m": 350.0, "sector_cliff_risk": _flat(-1.0)}
    snap = DepthTraversabilitySnapshot.from_api_dict(reply)
    assert snap.valid is False and snap.source.startswith("rejected:out_of_range")


def test_reply_at_the_bounds_is_valid() -> None:
    edge = {
        "sector_clearance_m": [0.0] * 10 + [SCAN_MAX_RANGE_M] * 11,
        "sector_lip_m": [0.0] * 10 + [SCAN_MAX_RANGE_M] * 11,
        "sector_cliff_risk": [1.0] * 10 + [0.0] * 11,
        "min_front_m": 0.0,
        "best_gap_deg": -45.0,
        "free_rays_local": [[45.0, 3.38]],
    }
    reply = {**_full_reply(), **edge}
    assert DepthTraversabilitySnapshot.from_api_dict(reply).valid


# ------------------------------------------------------------------------------------------------ R3 request


def test_resolve_request_contract_rules() -> None:
    assert resolve_request_contract(None, {"image_b64": ""}) == (None, "")  # legacy JSON
    assert resolve_request_contract("1", {}) == ("1", "")
    assert resolve_request_contract(None, {"contract": 1}) == (1, "")
    assert resolve_request_contract("1", {"contract": 1}) == (1, "")
    assert resolve_request_contract("1", {"contract": "1"}) == ("1", "")
    assert resolve_request_contract("", {"contract": 1}) == (1, "")  # a blank query is no contract
    for query, body in [
        ("1", {"contract": None}),
        (None, {"contract": None}),
        ("1", {"contract": ""}),
        ("2", {"contract": 1}),
        ("1", {"contract": 2}),
        ("abc", {"contract": 1}),
        ("1", {"contract": "abc"}),
    ]:
        c, why = resolve_request_contract(query, body)
        assert c is None and why, (query, body)


def test_json_body_cannot_override_the_query_contract(
    vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    from fastapi.testclient import TestClient

    app, depth = _app(vloc_server, monkeypatch, tmp_path)
    url = "/v1/depth/traversability"
    img = "anBn"  # b"jpg"
    with TestClient(app) as http:
        refused = [
            # The review's two reproductions.
            http.post(url, params={"contract": 1}, json={"image_b64": img, "contract": None}),
            http.post(url, params={"contract": 2}, json={"image_b64": img, "contract": 1, "cam_height_m": 0.25}),
            # Explicit null contract without any query contract; conflicting versions either way round.
            http.post(url, json={"image_b64": img, "contract": None, "cam_height_m": 0.25}),
            http.post(url, params={"contract": 1, "cam_height_m": 0.25}, json={"image_b64": img, "contract": 2}),
            # Under a contract, an explicit null height or a height that disagrees with the query's.
            http.post(url, params={"contract": 1, "cam_height_m": 0.25}, json={"image_b64": img, "cam_height_m": None}),
            http.post(url, params={"contract": 1, "cam_height_m": 0.25}, json={"image_b64": img, "cam_height_m": 0.30}),
        ]
        same = http.post(url, params={"contract": 1, "cam_height_m": 0.25}, json={"image_b64": img, "contract": "1", "cam_height_m": 0.25})
        body_only = http.post(url, params={"contract": 1}, json={"image_b64": img, "cam_height_m": 0.3})
        legacy = http.post(url, json={"image_b64": img, "pitch_deg": 2.0})
    for r in refused:
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False and body["reason"] and body["supported_contracts"] == [DEPTH_CONTRACT_VERSION], body
    assert [c["cam_height_m"] for c in depth.calls] == [0.25, 0.3, 0.24]  # nothing refused reached inference
    assert same.json()["contract"] == DEPTH_CONTRACT_VERSION
    assert body_only.json()["contract"] == DEPTH_CONTRACT_VERSION
    assert "contract" not in legacy.json()


# ------------------------------------------------------------------------------------------------ R4 /api/depth/scan


class _Core:
    def __init__(self, commanded: float | None, delivered: float | None) -> None:
        self._h = (commanded, delivered)

    def stance_heights(self) -> tuple[float | None, float | None]:
        return self._h


class _Memory:
    def __init__(self) -> None:
        self.stamped: list[Any] = []

    def stamp_depth_frame(self, *args: Any, **kw: Any) -> None:
        self.stamped.append((args, kw))

    def snapshot(self) -> dict[str, Any]:
        return {"cells": len(self.stamped)}


@pytest.mark.parametrize(
    "commanded,delivered,expect_h",
    [(0.92, 0.92, 0.92), (0.82, None, 0.82), (0.16, 0.16, 0.16)],
    ids=["delivered_climb", "commanded_rug", "low"],
)
def test_depth_scan_route_sends_the_motioncore_stance_camera_height(
    tmp_path: Path, commanded: float | None, delivered: float | None, expect_h: float
) -> None:
    from fastapi import FastAPI

    from beni_droid.app import DroidRuntime
    from beni_droid.routes_nav import register_nav_and_media_routes

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_full_reply())

    memory = _Memory()
    link = SimpleNamespace(connected=True, telemetry_summary=lambda: {"pitch_deg": 0.0},
                           get_latest_frame=lambda: (b"frame", time.monotonic()))
    runtime = SimpleNamespace(
        config=SimpleNamespace(prefer_local_vloc=True, local_vloc_urls=("http://vloc.test:8488",), api_token=""),
        link=link,
        world_model=SimpleNamespace(ekf=SimpleNamespace(initialized=True), pose_x_m=1.0, pose_y_m=2.0, pose_yaw_deg=30.0),
        # active_cmd holds the stale 16/31 mirror the stop paths leave behind: it must not be what is sent.
        executor=SimpleNamespace(motion_core=_Core(commanded, delivered), active_cmd=(0.0, 0.0, 16 / 31), obstacle_memory=memory),
        _vloc_http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        _depth_backoff_until={},
        _last_depth_snap=None,
    )
    runtime.run_depth_traversability = lambda **kw: DroidRuntime.run_depth_traversability(runtime, **kw)  # type: ignore[arg-type]
    app = FastAPI()
    register_nav_and_media_routes(app, runtime, static_dir=tmp_path)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/depth/scan")

    async def run() -> dict[str, Any]:
        try:
            return await endpoint()
        finally:
            await runtime._vloc_http.aclose()

    res = asyncio.run(run())
    cam_h = depth_camera_height_m(expect_h)
    assert len(seen) == 1
    q = dict(seen[0].url.params)
    assert q["contract"] == str(DEPTH_CONTRACT_VERSION)
    assert float(q["cam_height_m"]) == pytest.approx(cam_h, abs=1e-3)
    assert float(q["cam_height_m"]) != pytest.approx(0.24, abs=1e-3)  # never the legacy default at this stance
    assert res["ok"] is True and res["cam_height_m"] == round(cam_h, 3)
    assert res["stance_height"] == {"height": expect_h, "source": "delivered" if delivered is not None else "commanded"}
    assert len(memory.stamped) == 1  # the scan's free rays clear memory only with the stance-correct height
