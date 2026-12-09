"""Depth never fails open: review round 3 findings R1-R5.

R1  A blind near-floor strip (the bottom 12.5% NaN at 11 deg pitch) hid a close obstacle and turned stop into cruise:
    the sector's floor coverage overall was still enough.
R2  A new client cruised on an older server's all-clear reply to an all-NaN frame (an unversioned reply).
R3  The client ignored the producer's own coverage evidence (0% valid, all 21 sectors unobserved, yet open).
R4  Coverage was counted after stride sampling: a lattice of valid samples over a mostly empty map read 100%.
R5  Legacy requests skipped height validation (`cam_height_m=NaN` or `1e8` reached inference).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beni_droid import depth_contract, local_planner
from beni_droid.depth_contract import (
    CAM_HEIGHT_RANGE_M,
    DEPTH_CONTRACT_VERSION,
    DEPTH_MIN_VALID_COVERAGE,
    LEGACY_DEFAULT_CAM_HEIGHT_M,
    check_depth_reply,
    check_depth_request,
)
from beni_droid.local_planner import NUM_DEPTH_SECTORS, SECTOR_ANGLES_DEG, DepthTraversabilitySnapshot
from tests.main_traversability_golden import main_compute_traversability_from_metric_depth
from tests.test_depth_contract import _app, _full_reply, vloc_server  # noqa: F401 (fixture)
from tests.test_depth_fail_closed_round2 import _floor, _main_plan, _plan, _run, _sector_blocked
from tests.test_depth_reply_contract import _client_run

CENTRE = range(6, 15)

# ------------------------------------------------------------------------------------------------ R1 near floor


def _close_obstacle_11deg() -> np.ndarray:
    """360x480 at 11 deg pitch: open floor, and a close obstacle seen only in the bottom 12.5% of the image."""
    depth = _floor(360, 480, pitch_deg=11.0)
    depth[315:, 160:320] = 0.2
    return depth


def test_close_obstacle_in_the_bottom_strip_stops() -> None:
    res = _run(_close_obstacle_11deg(), pitch_deg=11.0)
    assert res["unobserved_sectors"] == [] and res["min_front_m"] < 0.3
    assert _plan(res).cmd_ly == 0.0


@pytest.mark.parametrize("calibrate", [False, True], ids=["raw", "auto_calibrate"])
def test_blind_near_floor_strip_blocks_instead_of_cruising(calibrate: bool) -> None:
    """The review's reproduction: the same frame with only that strip NaN used to read 3.5 m clear and cruise."""
    depth = _close_obstacle_11deg()
    depth[315:, :] = math.nan
    res = _run(depth, pitch_deg=11.0, auto_calibrate_floor_scale=calibrate)
    assert res["ok"] is True and res["depth_valid_floor_fraction"] >= DEPTH_MIN_VALID_COVERAGE  # overall coverage passes
    assert set(CENTRE) <= set(res["unobserved_sectors"])
    assert all(_sector_blocked(res, i) for i in res["unobserved_sectors"])
    blind_angles = {round(float(SECTOR_ANGLES_DEG[i]), 1) for i in res["unobserved_sectors"]}
    assert not [r for r in res["free_rays_local"] if r[0] in blind_angles]  # no obstacle-memory clearing
    assert res["min_front_m"] == 0.0
    assert _plan(res).cmd_ly == 0.0


def test_partly_holed_near_floor_band_still_counts() -> None:
    """Scattered holes in the nearest floor band (30%) leave it observed: only a blind band blocks."""
    depth = _floor(360, 480, pitch_deg=11.0)
    rng = np.random.default_rng(5)
    strip = depth[315:]
    strip[rng.random(strip.shape) < 0.3] = math.nan
    res = _run(depth, pitch_deg=11.0)
    assert res["unobserved_sectors"] == []


@pytest.mark.parametrize("pitch", [19.0, 25.0])
def test_steep_pitch_blocks_only_the_outermost_sectors(pitch: float) -> None:
    """Fully finite clear floor nose-up: only the outermost sectors (no floor in view there) read blocked. This is
    the one documented departure from main's scan on a fully valid map (main read them 3.5 m open); not reopened."""
    for depth in (_floor(pitch_deg=pitch), _floor(360, 480, pitch_deg=pitch)):
        res = _run(depth, pitch_deg=pitch)
        assert res["ok"] is True
        assert set(res["unobserved_sectors"]) <= {0, NUM_DEPTH_SECTORS - 1}
        assert min(res["sector_clearance_m"][i] for i in CENTRE) > 3.0
        assert _plan(res).cmd_ly >= 0.85


# ------------------------------------------------------------------------------------------------ R2 unversioned


def test_older_servers_all_clear_reply_to_a_nan_frame_is_no_scan() -> None:
    old = _run(np.full((120, 160), math.nan, np.float32), fn=main_compute_traversability_from_metric_depth, auto_calibrate_floor_scale=True)
    assert old["ok"] is True and _main_plan(old).cmd_ly >= 0.85  # what main's client did with it
    assert check_depth_reply(old) == "unversioned_reply"
    snap, rt = _client_run(old)
    assert snap.valid is False and rt._last_depth_snap is None and rt._depth_backoff_until


def test_unversioned_reply_from_todays_producer_is_no_scan() -> None:
    reply = {k: v for k, v in _full_reply().items() if k != "contract"}
    assert DepthTraversabilitySnapshot.from_api_dict(reply).valid is False


# ------------------------------------------------------------------------------------------------ R3 evidence


def test_coverage_thresholds_live_in_one_place() -> None:
    assert local_planner.DEPTH_MIN_VALID_COVERAGE is depth_contract.DEPTH_MIN_VALID_COVERAGE
    assert local_planner.UNOBSERVED_SECTOR_CLEARANCE_M is depth_contract.UNOBSERVED_SECTOR_CLEARANCE_M
    assert local_planner.UNOBSERVED_SECTOR_CLIFF_RISK is depth_contract.UNOBSERVED_SECTOR_CLIFF_RISK


def test_reply_declaring_itself_blind_but_open_is_rejected() -> None:
    """The review's reply: contract 1, 0% valid, all 21 sectors unobserved, yet open clearances."""
    reply = {**_full_reply(), "depth_valid_fraction": 0.0, "depth_valid_floor_fraction": 0.0, "unobserved_sectors": list(range(NUM_DEPTH_SECTORS))}
    assert check_depth_reply(reply)
    snap, rt = _client_run(reply)
    assert snap.valid is False and rt._last_depth_snap is None


def _blind(i: int, **patch: Any) -> dict[str, Any]:
    """A valid reply with sector `i` reported unobserved and read blocked, then `patch`."""
    reply = _full_reply()
    for key, v in (("sector_clearance_m", 0.0), ("sector_lip_m", 0.0), ("sector_cliff_risk", 1.0)):
        reply[key] = [v if j == i else x for j, x in enumerate(reply[key])]
    reply["min_front_m"] = min(reply["min_front_m"], 0.0 if i in CENTRE else 3.5)
    angle = round(float(SECTOR_ANGLES_DEG[i]), 1)
    reply["free_rays_local"] = [r for r in reply["free_rays_local"] if r[0] != angle]
    reply["unobserved_sectors"] = [i]
    for key, v in patch.items():
        if key in ("sector_clearance_m", "sector_lip_m", "sector_cliff_risk"):
            reply[key] = [v if j == i else x for j, x in enumerate(reply[key])]
        else:
            reply[key] = v
    return reply


def test_blind_sector_reply_that_reads_blocked_is_valid() -> None:
    assert check_depth_reply(_blind(2)) == ""
    assert DepthTraversabilitySnapshot.from_api_dict(_blind(10)).valid


EVIDENCE_VIOLATIONS = {
    "valid_fraction_below_threshold": {"depth_valid_fraction": 0.49},
    "floor_fraction_below_threshold": {"depth_valid_floor_fraction": 0.2},
    "fraction_above_one": {"depth_valid_fraction": 1.5},
    "fraction_nan": {"depth_valid_fraction": math.nan},
    "fraction_null": {"depth_valid_floor_fraction": None},
    "sectors_missing": {"unobserved_sectors": None},
    "sectors_not_ints": {"unobserved_sectors": ["2"]},
    "sector_bool": {"unobserved_sectors": [True]},
    "sector_out_of_range": {"unobserved_sectors": [21]},
    "blind_but_clear": {"sector_clearance_m": 0.5},
    "blind_but_lip_clear": {"sector_lip_m": 0.5},
    "blind_but_no_cliff": {"sector_cliff_risk": 0.9},
    "blind_but_free_ray": {"free_rays_local": [[-36.0, 1.0]]},
    "free_ray_near_blind_centre": {"free_rays_local": [[-34.0, 1.0]]},
}


@pytest.mark.parametrize("patch", EVIDENCE_VIOLATIONS.values(), ids=EVIDENCE_VIOLATIONS.keys())
def test_reply_breaking_its_own_coverage_evidence_is_rejected(patch: dict[str, Any]) -> None:
    reply = _blind(2, **patch)  # sector 2 is centred on -36 deg
    assert check_depth_reply(reply), patch
    assert DepthTraversabilitySnapshot.from_api_dict(reply).valid is False


# ------------------------------------------------------------------------------------------------ R4 footprint


def test_coverage_counts_the_full_resolution_footprint() -> None:
    """360x480 (stride 3): only every third row/column intersection finite (11.1% real) used to read 100%."""
    depth = _floor(360, 480, pitch_deg=11.0)
    lattice = np.zeros(depth.shape, bool)
    lattice[::3, ::3] = True
    depth[~lattice] = math.nan
    res = _run(depth, pitch_deg=11.0)
    assert res["ok"] is False and res["reason"] == "insufficient_valid_depth"
    assert res["depth_valid_fraction"] == pytest.approx(1 / 9, abs=0.01)


def test_holes_between_samples_count_against_their_sector() -> None:
    """The centre's samples valid but everything between them a hole: the centre is unobserved, not clear."""
    depth = _floor(360, 480)
    between = np.ones(depth.shape, bool)
    between[::3, ::3] = False
    between[:, :144] = between[:, 336:] = False
    depth[between] = math.nan
    res = _run(depth)
    assert res["ok"] is True and set(CENTRE) <= set(res["unobserved_sectors"])


def test_holed_samples_are_not_covered_by_the_pixels_around_them() -> None:
    """The inverse lattice: every sample a hole, everything else valid (8/9). Nothing is projected, so no coverage."""
    depth = _floor(360, 480, pitch_deg=11.0)
    depth[::3, ::3] = math.nan
    res = _run(depth, pitch_deg=11.0)
    assert res["ok"] is False and res["depth_valid_fraction"] == 0.0


def test_scattered_full_resolution_holes_count_once() -> None:
    """30% scattered holes at stride 3 keep ~70% coverage (not 0.7 x 0.7) and the measured scan."""
    depth = _floor(360, 480)
    depth[np.random.default_rng(3).random(depth.shape) < 0.3] = math.nan
    res = _run(depth)
    assert res["ok"] is True and res["unobserved_sectors"] == []
    assert res["depth_valid_fraction"] == pytest.approx(0.7, abs=0.02)


def test_ragged_footprint_edges() -> None:
    """Sizes that do not divide by the stride: the edge cells cover what is left and a valid map stays exact."""
    depth = _floor(290, 397)
    old = _run(depth, fn=main_compute_traversability_from_metric_depth)
    new = _run(depth)
    assert {k: new[k] for k in old} == old and new["depth_valid_fraction"] == 1.0


# ------------------------------------------------------------------------------------------------ R5 legacy height


def test_supplied_legacy_height_is_validated() -> None:
    lo, hi = CAM_HEIGHT_RANGE_M
    assert check_depth_request(None, None) == (LEGACY_DEFAULT_CAM_HEIGHT_M, "")  # omitted: old clients unchanged
    assert check_depth_request(None, 0.3) == (0.3, "")
    assert check_depth_request("", lo) == (lo, "")
    for height in (math.nan, math.inf, -math.inf, 1e8, lo - 0.01, hi + 0.01, 0.0, -0.2, "x", "nan"):
        h, why = check_depth_request(None, height)
        assert h is None and why, height


def test_server_refuses_bad_legacy_heights_before_inference(
    vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    from fastapi.testclient import TestClient

    app, depth = _app(vloc_server, monkeypatch, tmp_path)
    url = "/v1/depth/traversability"
    hdr = {"Content-Type": "image/jpeg"}
    json_hdr = {"Content-Type": "application/json"}
    with TestClient(app) as http:
        refused = [
            http.post(url, params={"cam_height_m": "nan"}, content=b"j", headers=hdr),
            http.post(url, params={"cam_height_m": 1e8}, content=b"j", headers=hdr),
            http.post(url, params={"cam_height_m": 0.05}, content=b"j", headers=hdr),
            http.post(url, content=b'{"image_b64": "ag==", "cam_height_m": NaN}', headers=json_hdr),
            http.post(url, json={"image_b64": "ag==", "cam_height_m": 1e8}),
            http.post(url, json={"image_b64": "ag==", "cam_height_m": None}),
            http.post(url, json={"image_b64": "ag==", "cam_height_m": "high"}),
            http.post(url, params={"cam_height_m": 0.25}, json={"image_b64": "ag==", "cam_height_m": 1e8}),
            http.post(url, params={"contract": 1, "cam_height_m": 0.25}, json={"image_b64": "ag==", "cam_height_m": None}),
        ]
        omitted = http.post(url, content=b"old", headers=hdr)
        given = http.post(url, json={"image_b64": "ag==", "cam_height_m": 0.3})
    for r in refused:
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False and body["reason"] and body["supported_contracts"] == [DEPTH_CONTRACT_VERSION], body
    assert omitted.json()["ok"] is True and given.json()["ok"] is True
    assert [c["cam_height_m"] for c in depth.calls] == [LEGACY_DEFAULT_CAM_HEIGHT_M, 0.3]  # nothing refused ran
