"""Depth request contract version, and legacy-request counters in /health."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from beni_droid.depth_contract import (
    DEPTH_CONTRACT_VERSION,
    LEGACY_DEFAULT_CAM_HEIGHT_M,
    DepthContractMonitor,
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# ---------------------------------------------------------------- monitor


def test_monitor_counts_and_logs_at_most_once_per_minute(caplog: pytest.LogCaptureFixture) -> None:
    clock = Clock()
    mon = DepthContractMonitor(clock=clock)
    caplog.set_level(logging.WARNING, logger="beni_droid.depth_contract")

    mon.note(contract="1", height_given=True)
    assert not caplog.records  # a contract request with a height is not reported
    for _ in range(5):
        mon.note(contract=None, height_given=False)
        clock.t += 5.0
    assert len(caplog.records) == 1
    mon.note(contract=None, height_given=True)  # t = 1025: still inside the minute
    assert len(caplog.records) == 1
    clock.t = 1061.0
    mon.note(contract="", height_given=True)
    assert len(caplog.records) == 2
    assert "6 since last report (7 total)" in caplog.records[1].getMessage()
    assert mon.health_fields() == {
        "depth_contract_version": DEPTH_CONTRACT_VERSION,
        "requests_without_contract": 7,
        "requests_missing_height": 5,
    }
    assert mon.requests_total == 8 and mon.last_contract == "1"


def test_missing_height_with_contract_is_still_counted() -> None:
    mon = DepthContractMonitor(clock=Clock())
    mon.note(contract="1", height_given=False)
    assert mon.health_fields()["requests_missing_height"] == 1
    assert mon.health_fields()["requests_without_contract"] == 0


# ---------------------------------------------------------------- server endpoint


@pytest.fixture
def vloc_server(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import the real local_vloc_server with its GPU-only dependencies stubbed (not installed in this venv)."""
    for name in ("kornia", "kornia.feature", "torch", "torch.nn", "torch.nn.functional", "torchvision", "transformers", "timm"):
        if name not in sys.modules or isinstance(sys.modules[name], MagicMock):
            monkeypatch.setitem(sys.modules, name, MagicMock())
    for name in ("beni_droid.local_vloc_server", "beni_droid.vloc_builder"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    mod = importlib.import_module("beni_droid.local_vloc_server")
    yield mod
    for name in ("beni_droid.local_vloc_server", "beni_droid.vloc_builder"):
        sys.modules.pop(name, None)


class FakeLocalizer:
    def __init__(self, map_dir: Path, **_: Any) -> None:
        self.K = None
        self.work_w = 480
        self.work_h = 360
        self.device = "cpu"
        self.meta: dict[str, Any] = {}
        self.keyframes: list[Any] = []
        self.room_map_json = b"{}"


class FakeDepth:
    def __init__(self, **_: Any) -> None:
        self.loaded = True
        self.model_id = "fake"
        self.requests_served = 0
        self.last_ms = 0.0
        self.calls: list[dict[str, Any]] = []

    def analyze_jpeg(self, jpg: bytes, *, cam_height_m: float, pitch_deg: float) -> dict[str, Any]:
        self.calls.append({"jpg": jpg, "cam_height_m": cam_height_m, "pitch_deg": pitch_deg})
        return {"ok": True, "cam_height_m": cam_height_m, "pitch_deg": pitch_deg}


def _app(vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Any, FakeDepth]:
    made: list[FakeDepth] = []

    def make_depth(**kw: Any) -> FakeDepth:
        made.append(FakeDepth(**kw))
        return made[-1]

    monkeypatch.setattr(vloc_server, "Metric3DLocalizer", FakeLocalizer)
    monkeypatch.setattr(vloc_server, "MetricDepthTraversability", make_depth)
    return vloc_server.create_vloc_app(tmp_path), made[0]


def test_depth_endpoint_contract_counters_and_unchanged_defaults(
    vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from fastapi.testclient import TestClient

    app, depth = _app(vloc_server, monkeypatch, tmp_path)
    caplog.set_level(logging.WARNING, logger="beni_droid.depth_contract")
    url = "/v1/depth/traversability"
    hdr = {"Content-Type": "image/jpeg"}
    with TestClient(app) as http:
        h0 = http.get("/health").json()
        assert h0["requests_without_contract"] == 0 and h0["requests_missing_height"] == 0

        # 1. Legacy request, no contract and no height: same 0.24 m / 0 deg defaults as before.
        r1 = http.post(url, content=b"jpg1", headers=hdr)
        # 2. Legacy request with a height.
        r2 = http.post(url, params={"cam_height_m": 0.2, "pitch_deg": 11.0}, content=b"jpg2", headers=hdr)
        # 3. What the app sends now.
        r3 = http.post(url, params={"cam_height_m": 0.242, "pitch_deg": 9.5, "contract": 1}, content=b"jpg3", headers=hdr)
        # 4. JSON body without height or contract; 5. JSON body with both.
        r4 = http.post(url, json={"image_b64": "anBnNA==", "pitch_deg": 3.0})
        r5 = http.post(url, json={"image_b64": "anBnNQ==", "cam_height_m": 0.3, "contract": 1})
        # 6. Empty image: still rejected the same way, still counted.
        r6 = http.post(url, content=b"", headers=hdr)
        health = http.get("/health").json()

    assert [r.status_code for r in (r1, r2, r3, r4, r5, r6)] == [200] * 6
    assert r6.json() == {"ok": False, "reason": "empty_image"}
    assert [(c["jpg"], c["cam_height_m"], c["pitch_deg"]) for c in depth.calls] == [
        (b"jpg1", LEGACY_DEFAULT_CAM_HEIGHT_M, 0.0),
        (b"jpg2", 0.2, 11.0),
        (b"jpg3", 0.242, 9.5),
        (b"jpg4", LEGACY_DEFAULT_CAM_HEIGHT_M, 3.0),
        (b"jpg5", 0.3, 0.0),
    ]
    assert LEGACY_DEFAULT_CAM_HEIGHT_M == 0.24
    assert health["depth_contract_version"] == 1
    assert health["requests_without_contract"] == 4  # 1, 2, 4, 6
    assert health["requests_missing_height"] == 3  # 1, 4, 6
    assert len([r for r in caplog.records if "without contract" in r.getMessage()]) == 1


def test_depth_endpoint_unavailable_still_counts(vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    app, depth = _app(vloc_server, monkeypatch, tmp_path)
    depth.loaded = False
    with TestClient(app) as http:
        r = http.post("/v1/depth/traversability", content=b"x", headers={"Content-Type": "image/jpeg"})
        health = http.get("/health").json()
    assert r.json() == {"ok": False, "reason": "depth_estimator_unavailable"}
    assert health["requests_without_contract"] == 1 and health["requests_missing_height"] == 1


def test_depth_endpoint_unavailable_counts_json_body_fields(
    vloc_server: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the estimator unavailable, `contract` and `cam_height_m` sent in a JSON body count as supplied, as on
    the loaded path; the reply is unchanged, including for a body that is not valid JSON or not an object."""
    from fastapi.testclient import TestClient

    app, depth = _app(vloc_server, monkeypatch, tmp_path)
    depth.loaded = False
    url = "/v1/depth/traversability"
    unavailable = {"ok": False, "reason": "depth_estimator_unavailable"}
    with TestClient(app) as http:
        # Both fields in the body: counted as neither missing.
        r1 = http.post(url, json={"image_b64": "anBn", "cam_height_m": 0.242, "contract": 1})
        h1 = http.get("/health").json()
        # Height only in the body, contract only in the query.
        r2 = http.post(url, params={"contract": 1}, json={"image_b64": "anBn", "cam_height_m": 0.242})
        h2 = http.get("/health").json()
        # Neither field anywhere.
        r3 = http.post(url, json={"image_b64": "anBn"})
        h3 = http.get("/health").json()
        # Malformed JSON and a non-object body: same reply as before, counted as missing both.
        r4 = http.post(url, content=b"{not json", headers={"Content-Type": "application/json"})
        r5 = http.post(url, json=[1, 2])
        h5 = http.get("/health").json()
    assert [r.status_code for r in (r1, r2, r3, r4, r5)] == [200] * 5
    assert all(r.json() == unavailable for r in (r1, r2, r3, r4, r5))
    assert (h1["requests_without_contract"], h1["requests_missing_height"]) == (0, 0)
    assert (h2["requests_without_contract"], h2["requests_missing_height"]) == (0, 0)
    assert (h3["requests_without_contract"], h3["requests_missing_height"]) == (1, 1)
    assert (h5["requests_without_contract"], h5["requests_missing_height"]) == (3, 3)
    assert depth.calls == []


# ---------------------------------------------------------------- app client


def _full_reply() -> dict[str, Any]:
    """What the server sends a contract-1 client for an open floor (`compute_traversability_from_metric_depth`)."""
    import numpy as np

    from beni_droid.local_planner import compute_traversability_from_metric_depth

    h, w = 120, 160
    fx = fy = w * 0.5
    y_cam = (np.arange(h, dtype=np.float32)[:, None] - h * 0.5) / fy
    depth = np.minimum(np.full((h, w), 3.2, np.float32), np.where(y_cam > 0.04, 0.24 / np.maximum(0.04, y_cam), 3.2))
    res = compute_traversability_from_metric_depth(depth.astype(np.float32), fx=fx, fy=fy, cx=w * 0.5, cy=h * 0.5)
    assert res["ok"] is True
    return {**res, "contract": DEPTH_CONTRACT_VERSION}


def test_run_depth_traversability_sends_contract_and_unchanged_params() -> None:
    from beni_droid.app import DroidRuntime

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_full_reply())

    rt = SimpleNamespace(
        config=SimpleNamespace(prefer_local_vloc=True, local_vloc_urls=("http://vloc.test:8488",)),
        link=SimpleNamespace(connected=False),
        _vloc_http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        _depth_backoff_until={},
        _last_depth_snap=None,
    )

    async def run() -> Any:
        try:
            return await DroidRuntime.run_depth_traversability(rt, b"jpg", 11.04, 0.29523)  # type: ignore[arg-type]
        finally:
            await rt._vloc_http.aclose()

    snap = asyncio.run(run())
    assert snap.valid
    assert len(seen) == 1
    q = dict(seen[0].url.params)
    assert q == {"pitch_deg": "11.0", "cam_height_m": "0.295", "contract": str(DEPTH_CONTRACT_VERSION)}
    assert seen[0].url.path == "/v1/depth/traversability"
    assert seen[0].content == b"jpg"
