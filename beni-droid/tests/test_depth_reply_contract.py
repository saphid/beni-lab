"""Depth replies fail closed on the client; the server enforces the request contract it is asked for.

Review findings R2 (client: any `{"ok": true}` became a valid all-clear scan, because every missing field defaulted
to 3.0 m clearance and zero cliff risk) and R3 (server: the request version was counted, never enforced; an unknown
version reached inference and `contract=1` without a height silently used the legacy 0.24 m).
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from beni_droid.depth_contract import (
    CAM_HEIGHT_RANGE_M,
    DEPTH_CONTRACT_VERSION,
    LEGACY_DEFAULT_CAM_HEIGHT_M,
    check_depth_request,
)
from beni_droid.local_planner import NUM_DEPTH_SECTORS, DepthTraversabilitySnapshot
from tests.test_depth_contract import _app, _full_reply, vloc_server  # noqa: F401 (fixture)

# ------------------------------------------------------------------------------------------------ client (R2)


def test_bare_ok_reply_is_not_a_valid_scan() -> None:
    snap = DepthTraversabilitySnapshot.from_api_dict({"ok": True}, now=5.0)
    assert snap.valid is False
    assert snap.source.startswith("rejected:")


def test_bare_ok_reply_with_contract_is_not_a_valid_scan() -> None:
    assert DepthTraversabilitySnapshot.from_api_dict({"ok": True, "contract": 1}).valid is False


def test_full_contract_1_reply_is_valid() -> None:
    reply = _full_reply()
    snap = DepthTraversabilitySnapshot.from_api_dict(reply, now=5.0)
    assert snap.valid, snap.source
    assert snap.sector_clearance_m == tuple(reply["sector_clearance_m"])
    assert snap.min_front_m == reply["min_front_m"]
    assert snap.best_gap_clearance_m == reply["best_gap_clearance_m"]


@pytest.mark.parametrize("contract", [2, "2", 0, "v1", "x", True])
def test_reply_naming_an_unsupported_contract_is_rejected(contract: Any) -> None:
    snap = DepthTraversabilitySnapshot.from_api_dict({**_full_reply(), "contract": contract})
    assert snap.valid is False and "contract" in snap.source


@pytest.mark.parametrize("contract", [1, "1"])
def test_contract_1_reply_is_valid(contract: Any) -> None:
    assert DepthTraversabilitySnapshot.from_api_dict({**_full_reply(), "contract": contract}).valid


@pytest.mark.parametrize("key", ["sector_clearance_m", "sector_cliff_risk", "sector_lip_m"])
@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        None,
        [1.0] * (NUM_DEPTH_SECTORS - 1),
        [1.0] * (NUM_DEPTH_SECTORS + 1),
        [1.0] * (NUM_DEPTH_SECTORS - 1) + [math.nan],
        [1.0] * (NUM_DEPTH_SECTORS - 1) + [math.inf],
        [1.0] * (NUM_DEPTH_SECTORS - 1) + ["1.0"],
        [1.0] * (NUM_DEPTH_SECTORS - 1) + [None],
        "1.0",
    ],
)
def test_contract_1_reply_needs_every_sector_field_complete_and_finite(key: str, bad: Any) -> None:
    reply = {**_full_reply(), "contract": 1}
    if bad == "missing":
        reply.pop(key)
    else:
        reply[key] = bad
    assert DepthTraversabilitySnapshot.from_api_dict(reply).valid is False


@pytest.mark.parametrize("bad", ["missing", None, math.nan, math.inf, -math.inf, "1.2", True])
def test_reply_needs_a_finite_min_front(bad: Any) -> None:
    reply = {**_full_reply(), "contract": 1}
    if bad == "missing":
        reply.pop("min_front_m")
    else:
        reply["min_front_m"] = bad
    assert DepthTraversabilitySnapshot.from_api_dict(reply).valid is False


@pytest.mark.parametrize("ok", [None, "true", 1, False])
def test_only_a_literal_true_ok_is_ok(ok: Any) -> None:
    assert DepthTraversabilitySnapshot.from_api_dict({**_full_reply(), "ok": ok}).valid is False


def test_optional_fields_missing_from_a_contract_1_reply_default_to_blocked_not_clear() -> None:
    required = ("ok", "contract", "sector_clearance_m", "sector_lip_m", "sector_cliff_risk", "min_front_m")
    evidence = ("depth_valid_fraction", "depth_valid_floor_fraction", "unobserved_sectors")
    reply = {k: v for k, v in _full_reply().items() if k in required + evidence}
    snap = DepthTraversabilitySnapshot.from_api_dict(reply)
    assert snap.valid
    assert snap.climbable_front is False
    assert snap.climbable_landing_clear_m == 0.0
    assert snap.best_gap_clearance_m == 0.0  # a missing gap reads as narrow, never as 3 m wide
    assert snap.free_rays_local == []  # nothing to clear memory with


@pytest.mark.parametrize(
    "patch",
    [
        {"obstacle_points_local": [[0.5]]},
        {"obstacle_points_local": [["a", 0.1]]},
        {"free_rays_local": [[0.0, math.nan]]},
        {"best_gap_clearance_m": math.inf},
        {"climbable_landing_clear_m": "far"},
    ],
)
def test_malformed_optional_parts_invalidate_the_reply_without_raising(patch: dict[str, Any]) -> None:
    assert DepthTraversabilitySnapshot.from_api_dict({**_full_reply(), "contract": 1, **patch}).valid is False


def test_climbable_front_must_be_literally_true() -> None:
    snap = DepthTraversabilitySnapshot.from_api_dict({**_full_reply(), "contract": 1, "climbable_front": "false"})
    assert snap.valid and snap.climbable_front is False


def _client_run(reply: dict[str, Any]) -> tuple[Any, Any]:
    from beni_droid.app import DroidRuntime

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=reply)

    rt = SimpleNamespace(
        config=SimpleNamespace(prefer_local_vloc=True, local_vloc_urls=("http://vloc.test:8488",)),
        link=SimpleNamespace(connected=False),
        _vloc_http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        _depth_backoff_until={},
        _last_depth_snap=None,
    )

    async def run() -> Any:
        try:
            return await DroidRuntime.run_depth_traversability(rt, b"jpg", 10.0, 0.24)  # type: ignore[arg-type]
        finally:
            await rt._vloc_http.aclose()

    return asyncio.run(run()), rt


def test_client_rejects_a_bare_ok_reply_and_backs_off() -> None:
    snap, rt = _client_run({"ok": True})
    assert snap.valid is False
    assert rt._last_depth_snap is None
    assert rt._depth_backoff_until  # treated like a failed server


def test_client_accepts_a_contract_1_reply() -> None:
    snap, rt = _client_run(_full_reply())
    assert snap.valid and rt._last_depth_snap is snap


# ------------------------------------------------------------------------------------------------ server (R3)


def test_check_depth_request_rules() -> None:
    lo, hi = CAM_HEIGHT_RANGE_M
    assert check_depth_request(None, None) == (LEGACY_DEFAULT_CAM_HEIGHT_M, "")  # old clients
    assert check_depth_request("", 0.2) == (0.2, "")
    assert check_depth_request(1, 0.25) == (0.25, "")
    assert check_depth_request("1", lo) == (lo, "")
    assert check_depth_request(1, hi) == (hi, "")
    for contract in (2, "2", "abc", 0, -1, True):
        h, why = check_depth_request(contract, 0.25)
        assert h is None and why.startswith("unsupported_contract"), contract
    for height in (None, math.nan, math.inf, lo - 0.01, hi + 0.01, 0.0, -0.2, "x"):
        h, why = check_depth_request(1, height)
        assert h is None and why, height


def test_server_refuses_unsupported_contracts_and_v1_without_a_valid_height(
    vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    from fastapi.testclient import TestClient

    app, depth = _app(vloc_server, monkeypatch, tmp_path)
    url = "/v1/depth/traversability"
    hdr = {"Content-Type": "image/jpeg"}
    with TestClient(app) as http:
        bad = [
            http.post(url, params={"contract": 2, "cam_height_m": 0.25}, content=b"j", headers=hdr),
            http.post(url, params={"contract": "abc", "cam_height_m": 0.25}, content=b"j", headers=hdr),
            http.post(url, params={"contract": 1}, content=b"j", headers=hdr),  # no height
            http.post(url, params={"contract": 1, "cam_height_m": 0.9}, content=b"j", headers=hdr),
            http.post(url, params={"contract": 1, "cam_height_m": "nan"}, content=b"j", headers=hdr),
            http.post(url, json={"image_b64": "ag==", "contract": 1}),
            http.post(url, json={"image_b64": "ag==", "contract": 1, "cam_height_m": "high"}),
            http.post(url, json={"image_b64": "ag==", "contract": 3, "cam_height_m": 0.25}),
        ]
        good = http.post(url, params={"contract": 1, "cam_height_m": 0.25}, content=b"ok", headers=hdr)
        legacy = http.post(url, content=b"old", headers=hdr)
    for r in bad:
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False and body["reason"], body
        assert body["supported_contracts"] == [DEPTH_CONTRACT_VERSION]
    assert [c["jpg"] for c in depth.calls] == [b"ok", b"old"]  # nothing refused reached inference
    assert good.json()["contract"] == DEPTH_CONTRACT_VERSION and good.json()["cam_height_m"] == 0.25
    assert "contract" not in legacy.json()
    assert depth.calls[1]["cam_height_m"] == LEGACY_DEFAULT_CAM_HEIGHT_M
