"""End-to-end tests for Beni Room Scanner against the real MockNebiRobot protocol stack."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from beni_scanner.app import create_app


def _wait_for_scan_done(client: TestClient, timeout_s: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = client.get("/api/status").json()
        scan = st["scan"]
        if not scan["running"] and scan["status"] in ("completed", "stopped", "error"):
            return scan
        time.sleep(0.15)
    raise AssertionError("Scan did not complete in time")


def test_ui_health_and_diagnostics(tmp_path: Path) -> None:
    app = create_app(start_simulator=False, scans_dir=tmp_path / "scans")
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "BENI" in r.text and "ROOM SCANNER" in r.text

        h = client.get("/api/health").json()
        assert h["ok"] is True
        assert h["connected"] is False

        d = client.get("/api/diagnostics").json()
        assert "hostname" in d
        assert "bluetooth" in d
        assert "os_wifi_switch" in d


def test_scan_list_reuses_only_unchanged_manifests(tmp_path: Path) -> None:
    scanner = create_app(scans_dir=tmp_path).state.scanner
    for name in ("saved", "active"):
        scan = tmp_path / name
        scan.mkdir()
        (scan / "manifest.json").write_text('{"frames":[{"filename":"a.jpg"}]}', encoding="utf-8")

    rows = scanner.list_scans()
    assert [row["cover_frame"] for row in rows] == ["a.jpg", "a.jpg"]
    rows[0]["cover_frame"] = "caller edit"
    floorplan = tmp_path / "saved" / "floorplan.png"
    floorplan.touch()
    manifest = tmp_path / "active" / "manifest.json"
    replacement = manifest.with_suffix(".json.tmp")
    replacement.write_text('{"frames":[{"filename":"b.jpg"}]}', encoding="utf-8")
    stamp = manifest.stat().st_mtime_ns
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(manifest)

    with patch("json.loads", wraps=json.loads) as decode:
        rows = scanner.list_scans()
    assert decode.call_count == 1
    assert [(r["scan_id"], r["cover_frame"], r["has_floorplan"]) for r in rows] == [
        ("saved", "a.jpg", True),
        ("active", "b.jpg", False),
    ]
    floorplan.unlink()
    assert not scanner.list_scans()[0]["has_floorplan"]


def test_scan_list_drops_invalid_and_removed_manifests(tmp_path: Path) -> None:
    scanner = create_app(scans_dir=tmp_path).state.scanner
    manifest = tmp_path / "scan" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text("{}", encoding="utf-8")
    assert scanner.list_scans()[0]["frame_count"] == 0
    manifest.write_text("{", encoding="utf-8")
    assert scanner.list_scans() == []
    manifest.write_text('{"frames":[{"filename":"new.jpg"}]}', encoding="utf-8")
    assert scanner.list_scans()[0]["frame_count"] == 1
    manifest.unlink()
    assert scanner.list_scans() == []


def test_scan_export_stores_large_jpegs_and_compresses_other_files(tmp_path: Path) -> None:
    scan = tmp_path / "sweep"
    files = {
        "frames/frame_0001.jpg": b"frame" * 20_000,
        "frames/frame_0002.jpg": b"blank",
        "panoramas/station_01_pano.JPEG": b"panorama" * 20_000,
        "manifest.json": b'{"scan_id": "sweep"}',
        "pointcloud.json": b'{"points": [' + b"0," * 50_000 + b"0]}",
    }
    for name, data in {**files, "thumbs/frame_0001.jpg": b"thumb", "manifest.json.tmp": b"pending"}.items():
        path = scan / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    with TestClient(create_app(scans_dir=tmp_path)) as client:
        response = client.get("/api/scans/sweep/export.zip")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.namelist() == sorted(files)
        for name, data in files.items():
            assert archive.read(name) == data
        assert archive.getinfo("frames/frame_0001.jpg").compress_type == zipfile.ZIP_STORED
        assert archive.getinfo("frames/frame_0002.jpg").compress_type == zipfile.ZIP_DEFLATED
        assert archive.getinfo("panoramas/station_01_pano.JPEG").compress_type == zipfile.ZIP_STORED
        assert archive.getinfo("manifest.json").compress_type == zipfile.ZIP_DEFLATED
        assert archive.getinfo("pointcloud.json").compress_type == zipfile.ZIP_DEFLATED


def test_simulator_connect_panorama_360_and_exports(tmp_path: Path) -> None:
    app = create_app(start_simulator=False, scans_dir=tmp_path / "scans")
    with TestClient(app) as client:
        # Connect to built-in 3D simulator
        conn = client.post("/api/connection", json={"mode": "simulator"})
        assert conn.status_code == 200, conn.text
        assert conn.json()["connected"] is True

        # Wait briefly for first decoded H.265 frame
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if client.get("/api/status").json()["video"]["frames_decoded"] > 0:
                break
            time.sleep(0.1)
        assert client.get("/api/status").json()["video"]["frames_decoded"] > 0

        # Run a fast 4-view 360° panorama scan
        start = client.post(
            "/api/scans/start",
            json={
                "name": "Test 360 Sweep",
                "mode": "panorama_360",
                "steps_per_360": 4,
                "turn_speed": 0.85,
                "settle_sec": 0.12,
                "auto_stand": True,
                "sit_on_complete": False,
            },
        )
        assert start.status_code == 200, start.text
        scan_id = start.json()["scan"]["scan_id"]

        final_state = _wait_for_scan_done(client, timeout_s=25.0)
        assert final_state["status"] == "completed", final_state
        assert final_state["frames_captured"] == 4
        assert final_state["panoramas_ready"] == 1

        # Verify manifest & assets
        manifest = client.get(f"/api/scans/{scan_id}").json()
        assert len(manifest["stations"]) == 1
        assert len(manifest["frames"]) == 4
        assert len(manifest["panoramas"]) == 1
        assert len(manifest["obstacle_rays"]) == 4

        frame_name = manifest["frames"][0]["filename"]
        f_resp = client.get(f"/api/scans/{scan_id}/frames/{frame_name}")
        assert f_resp.status_code == 200
        assert f_resp.headers["content-type"].startswith("image/jpeg")
        assert len(f_resp.content) > 1000

        t_resp = client.get(f"/api/scans/{scan_id}/frames/{frame_name}?thumb=1")
        assert t_resp.status_code == 200

        pano_name = manifest["panoramas"][0]["filename"]
        p_resp = client.get(f"/api/scans/{scan_id}/panoramas/{pano_name}")
        assert p_resp.status_code == 200
        assert len(p_resp.content) > 2000

        fp_resp = client.get(f"/api/scans/{scan_id}/floorplan.png")
        assert fp_resp.status_code == 200
        assert fp_resp.headers["content-type"].startswith("image/png")

        z_resp = client.get(f"/api/scans/{scan_id}/export.zip")
        assert z_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(z_resp.content)) as zf:
            names = set(zf.namelist())
            assert "manifest.json" in names
            assert "floorplan.png" in names
            assert f"panoramas/{pano_name}" in names
            assert f"frames/{frame_name}" in names

        # List and delete
        listing = client.get("/api/scans").json()["scans"]
        assert any(s["scan_id"] == scan_id for s in listing)

        del_r = client.delete(f"/api/scans/{scan_id}")
        assert del_r.status_code == 200
        assert client.get(f"/api/scans/{scan_id}").status_code == 404


def test_multi_station_explorer_and_manual_capture(tmp_path: Path) -> None:
    app = create_app(start_simulator=True, scans_dir=tmp_path / "scans")
    with TestClient(app) as client:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if client.get("/api/status").json()["video"]["frames_decoded"] > 0:
                break
            time.sleep(0.1)

        # 2-station explorer scan
        start = client.post(
            "/api/scans/start",
            json={
                "name": "Multi Station Test",
                "mode": "room_explorer",
                "stations": 2,
                "steps_per_360": 4,
                "step_distance_m": 0.6,
                "turn_speed": 0.85,
                "drive_speed": 0.55,
                "settle_sec": 0.1,
                "auto_stand": True,
            },
        )
        assert start.status_code == 200, start.text
        scan_id = start.json()["scan"]["scan_id"]
        final_state = _wait_for_scan_done(client, timeout_s=35.0)
        assert final_state["status"] == "completed", final_state

        manifest = client.get(f"/api/scans/{scan_id}").json()
        assert len(manifest["stations"]) == 2
        assert len(manifest["panoramas"]) == 2
        assert len(manifest["frames"]) == 8

        # Manual waypoint capture
        cap = client.post("/api/scans/capture", json={"label": "manual"})
        assert cap.status_code == 200, cap.text
        assert cap.json()["frame"]["elevation"] == "manual"


def test_simulator_ble_pairing_button_flow(tmp_path: Path) -> None:
    app = create_app(start_simulator=False, scans_dir=tmp_path / "scans")
    with TestClient(app) as client:
        reset = client.post("/api/sim/pairing-button", json={"reset": True, "require_button": True})
        assert reset.status_code == 200
        assert reset.json()["authorized"] is False

        press = client.post("/api/sim/pairing-button", json={"reset": False})
        assert press.status_code == 200
        assert press.json()["authorized"] is True

        boot = client.post(
            "/api/connection/ble-bootstrap",
            json={"use_simulator_ble": True, "wait_for_button_sec": 5.0},
        )
        assert boot.status_code == 200, boot.text
        assert boot.json()["ok"] is True
        assert boot.json()["credentials"]["ssid"]
