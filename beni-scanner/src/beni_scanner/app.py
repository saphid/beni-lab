"""FastAPI application serving the Beni Room Scanner API, live WebSockets, and Web UI."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from nebi.exceptions import NebiError
from nebi_cockpit.errors import http_status_for_nebi_error
from nebi_cockpit.schemas import (
    BleBootstrapBody,
    BleProvisionHomeWifiBody,
    ConnectionSwitchBody,
    DiscoveryScanBody,
    SimPairingButtonBody,
)
from pydantic import BaseModel, Field

from beni_scanner import __version__
from beni_scanner.robot_link import RobotLinkManager
from beni_scanner.scanner import RoomScannerEngine, ScanConfig

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_SCANS_DIR = Path(__file__).resolve().parents[2] / "scans"


class NudgeBody(BaseModel):
    lx: float = Field(0.0, ge=-1.0, le=1.0)
    ly: float = Field(0.0, ge=-1.0, le=1.0)
    rx: float = Field(0.0, ge=-1.0, le=1.0)
    ry: float = Field(0.0, ge=-1.0, le=1.0)
    duration_sec: float = Field(0.35, ge=0.05, le=5.0)


class SweepHereBody(BaseModel):
    steps_per_360: int = Field(12, ge=4, le=24)
    multi_elevation: bool = False


class CaptureLabelBody(BaseModel):
    label: str = "manual"


class NoCacheStaticFiles(StaticFiles):
    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


def create_app(*, start_simulator: bool = False, scans_dir: Path | None = None) -> FastAPI:
    robot_link = RobotLinkManager(start_simulator=start_simulator)
    scanner = RoomScannerEngine(robot_link=robot_link, scans_dir=scans_dir or DEFAULT_SCANS_DIR)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await robot_link.startup()
        try:
            yield
        finally:
            await scanner.shutdown()
            await robot_link.shutdown()

    app = FastAPI(
        title="Beni Room Scanner",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.robot_link = robot_link
    app.state.scanner = scanner

    # ------------------------------------------------------------------ error handlers

    @app.exception_handler(NebiError)
    async def handle_nebi_error(_request: Request, exc: NebiError) -> JSONResponse:
        status_code = http_status_for_nebi_error(exc)
        return JSONResponse(
            status_code=status_code,
            content={
                "ok": False,
                "error": exc.to_dict(),
                "connection": robot_link.manager.connection_summary(),
            },
        )

    @app.exception_handler(FileNotFoundError)
    async def handle_not_found(_request: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"ok": False, "detail": str(exc)})

    @app.exception_handler(ValueError)
    async def handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"ok": False, "detail": str(exc)})

    @app.exception_handler(RuntimeError)
    async def handle_runtime_error(_request: Request, exc: RuntimeError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"ok": False, "detail": str(exc)})

    # ------------------------------------------------------------------ status & diagnostics

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        conn = robot_link.manager.connection_summary()
        return {
            "ok": True,
            "version": __version__,
            "connected": robot_link.connected,
            "flow": conn["flow"],
            "stage": conn["stage"],
            "scan_running": scanner.running,
        }

    @app.get("/api/diagnostics")
    async def api_diagnostics() -> dict[str, Any]:
        return await robot_link.diagnostics()

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        st = robot_link.status_dict()
        st["scan"] = scanner.active_state()
        return st

    # ------------------------------------------------------------------ discovery & connection

    @app.post("/api/discovery/scan")
    async def api_discovery_scan(body: DiscoveryScanBody) -> dict[str, Any]:
        return await robot_link.discover(
            include_ble=body.include_ble,
            include_lan=body.include_lan,
            deep_lan_scan=body.deep_lan_scan,
            timeout=body.timeout,
        )

    @app.post("/api/connection")
    async def api_connect(body: ConnectionSwitchBody) -> dict[str, Any]:
        if scanner.running:
            await scanner.stop_scan()
        return await robot_link.connect(body)

    @app.post("/api/connection/ble-wifi")
    async def api_ble_wifi(body: BleProvisionHomeWifiBody) -> dict[str, Any]:
        if scanner.running:
            await scanner.stop_scan()
        return await robot_link.provision_home_wifi_via_ble(body)

    @app.post("/api/connection/ble-bootstrap")
    async def api_ble_bootstrap(body: BleBootstrapBody) -> dict[str, Any]:
        return await robot_link.ble_bootstrap(body)

    @app.post("/api/connection/disconnect")
    async def api_disconnect() -> dict[str, Any]:
        if scanner.running:
            await scanner.stop_scan()
        return await robot_link.disconnect()

    @app.post("/api/connection/retry")
    async def api_retry() -> dict[str, Any]:
        return await robot_link.retry()

    @app.post("/api/sim/pairing-button")
    async def api_sim_pairing_button(body: SimPairingButtonBody) -> dict[str, Any]:
        return await robot_link.sim_pairing_button(reset=body.reset, require_button=body.require_button)

    # ------------------------------------------------------------------ robot posture & safe nudge

    @app.post("/api/robot/stand")
    async def api_robot_stand() -> dict[str, Any]:
        client = robot_link.require_client()
        force = client.telemetry.posture_name in ("UNKNOWN", "")
        if force:
            # Verified on physical Beni: holding bit-59=1 for 0.75s before dropping to 0
            # reliably triggers stand-up over direct UCP without needing the physical remote.
            await client.motion.sit(force=True)
            await asyncio.sleep(0.75)
        await client.motion.stand(force=force)
        return {"ok": True, "posture": client.telemetry.posture_name, "forced": force}

    @app.post("/api/robot/sit")
    async def api_robot_sit() -> dict[str, Any]:
        if scanner.running:
            await scanner.stop_scan()
        client = robot_link.require_client()
        await client.motion.sit()
        return {"ok": True, "posture": client.telemetry.posture_name}

    @app.post("/api/robot/stop")
    async def api_robot_stop() -> dict[str, Any]:
        if scanner.running:
            await scanner.stop_scan()
        c = robot_link.client
        if c is not None and c.connected:
            c.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)
        return {"ok": True, "scan": scanner.active_state()}

    @app.post("/api/robot/estop")
    async def api_robot_estop() -> dict[str, Any]:
        if scanner.running:
            await scanner.stop_scan()
        client = robot_link.require_client()
        client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)
        await client.motion.emergency_stop()
        return {"ok": True, "estop": True}

    @app.post("/api/robot/nudge")
    async def api_robot_nudge(body: NudgeBody) -> dict[str, Any]:
        if scanner.running:
            raise RuntimeError("Stop the autonomous scan before using manual nudge.")
        client = robot_link.require_client()
        end_t = asyncio.get_running_loop().time() + body.duration_sec
        try:
            while asyncio.get_running_loop().time() < end_t and client.connected:
                client.motion.set_axes(lx=body.lx, ly=body.ly, rx=body.rx, ry=body.ry)
                await asyncio.sleep(0.05)
        finally:
            if client.connected:
                client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)
        return {"ok": True}

    @app.get("/api/video/snapshot.jpg")
    async def api_video_snapshot() -> Response:
        jpg = robot_link.video_hub.latest_jpeg
        if not jpg:
            raise HTTPException(status_code=503, detail="No video frame yet")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ room scanner routes

    @app.post("/api/scans/start")
    async def api_scan_start(body: ScanConfig) -> dict[str, Any]:
        manifest = await scanner.start_scan(body)
        return {"ok": True, "scan": manifest, "active": scanner.active_state()}

    @app.post("/api/scans/stop")
    async def api_scan_stop() -> dict[str, Any]:
        st = await scanner.stop_scan()
        return {"ok": True, "active": st}

    @app.post("/api/scans/capture")
    async def api_scan_capture(body: CaptureLabelBody | None = None) -> dict[str, Any]:
        label = body.label if body else "manual"
        frame = await scanner.capture_manual_frame(label=label)
        return {"ok": True, "frame": frame, "active": scanner.active_state()}

    @app.post("/api/scans/sweep-here")
    async def api_scan_sweep_here(body: SweepHereBody) -> dict[str, Any]:
        st = await scanner.run_sweep_here(
            steps_per_360=body.steps_per_360,
            multi_elevation=body.multi_elevation,
        )
        return {"ok": True, "active": st}

    @app.get("/api/scans")
    async def api_scans_list() -> dict[str, Any]:
        return {"scans": scanner.list_scans(), "active": scanner.active_state()}

    @app.get("/api/scans/{scan_id}")
    async def api_scan_detail(scan_id: str) -> dict[str, Any]:
        return scanner.get_scan(scan_id)

    @app.delete("/api/scans/{scan_id}")
    async def api_scan_delete(scan_id: str) -> dict[str, Any]:
        removed = scanner.delete_scan(scan_id)
        if not removed:
            raise FileNotFoundError(f"Scan '{scan_id}' not found")
        return {"ok": True, "deleted": scan_id}

    @app.get("/api/scans/{scan_id}/frames/{filename}")
    async def api_scan_frame(scan_id: str, filename: str, thumb: bool = Query(False)) -> FileResponse:
        subdir = "thumbs" if thumb else "frames"
        path = scanner.resolve_scan_asset(scan_id, subdir, filename)
        if thumb and not path.exists():
            path = scanner.resolve_scan_asset(scan_id, "frames", filename)
        if not path.exists():
            raise FileNotFoundError(f"Frame '{filename}' not found")
        return FileResponse(str(path), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/api/scans/{scan_id}/panoramas/{filename}")
    async def api_scan_panorama(scan_id: str, filename: str) -> FileResponse:
        path = scanner.resolve_scan_asset(scan_id, "panoramas", filename)
        if not path.exists():
            raise FileNotFoundError(f"Panorama '{filename}' not found")
        return FileResponse(str(path), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.get("/api/scans/{scan_id}/floorplan.png")
    async def api_scan_floorplan(scan_id: str) -> FileResponse:
        path = scanner.resolve_scan_asset(scan_id, "", "floorplan.png")
        if not path.exists():
            raise FileNotFoundError("Floorplan image not generated yet")
        return FileResponse(str(path), media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.get("/api/scans/{scan_id}/pointcloud.ply")
    async def api_scan_pointcloud_ply(scan_id: str) -> FileResponse:
        path = scanner.resolve_scan_asset(scan_id, "", "pointcloud.ply")
        if not path.exists():
            raise FileNotFoundError("3D point cloud (.ply) not generated for this scan")
        return FileResponse(
            str(path),
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{scan_id}.ply"',
                "Cache-Control": "no-cache",
            },
        )

    @app.get("/api/scans/{scan_id}/pointcloud.json")
    async def api_scan_pointcloud_json(scan_id: str) -> FileResponse:
        path = scanner.resolve_scan_asset(scan_id, "", "pointcloud.json")
        if not path.exists():
            raise FileNotFoundError("3D point cloud JSON not generated for this scan")
        return FileResponse(str(path), media_type="application/json", headers={"Cache-Control": "no-cache"})

    @app.get("/api/scans/{scan_id}/preview_3d_iso.png")
    async def api_scan_preview_3d(scan_id: str) -> FileResponse:
        path = scanner.resolve_scan_asset(scan_id, "", "preview_3d_iso.png")
        if not path.exists():
            raise FileNotFoundError("3D isometric preview not generated for this scan")
        return FileResponse(str(path), media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.get("/api/scans/{scan_id}/export.zip")
    async def api_scan_export(scan_id: str) -> Response:
        data = await asyncio.to_thread(scanner.export_zip_bytes, scan_id)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{scan_id}.zip"'},
        )

    # ------------------------------------------------------------------ WebSockets

    @app.websocket("/ws/state")
    async def ws_state(ws: WebSocket) -> None:
        await ws.accept()
        joy_active = False

        async def _push_loop() -> None:
            while True:
                payload = robot_link.status_dict()
                payload["type"] = "state"
                payload["scan"] = scanner.active_state()
                await ws.send_json(payload)
                await asyncio.sleep(0.1)

        push_task = asyncio.create_task(_push_loop())
        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get("type")
                if mtype == "joy" and not scanner.running:
                    c = robot_link.client
                    if c is not None and c.connected:
                        lx = max(-1.0, min(1.0, float(msg.get("lx", 0.0))))
                        ly = max(-1.0, min(1.0, float(msg.get("ly", 0.0))))
                        rx = max(-1.0, min(1.0, float(msg.get("rx", 0.0))))
                        ry = max(-1.0, min(1.0, float(msg.get("ry", 0.0))))
                        c.motion.set_axes(lx=lx, ly=ly, rx=rx, ry=ry)
                        joy_active = any(abs(v) > 1e-3 for v in (lx, ly, rx, ry))
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("ws_state closed: %r", exc)
        finally:
            push_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await push_task
            if joy_active and not scanner.running:
                c = robot_link.client
                if c is not None and c.connected:
                    with contextlib.suppress(Exception):
                        c.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)

    @app.websocket("/ws/video")
    async def ws_video(ws: WebSocket) -> None:
        await ws.accept()
        q = robot_link.video_hub.subscribe_jpeg()
        try:
            if robot_link.video_hub.latest_jpeg:
                await ws.send_bytes(robot_link.video_hub.latest_jpeg)
            while True:
                jpg = await q.get()
                await ws.send_bytes(jpg)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("ws_video closed: %r", exc)
        finally:
            robot_link.video_hub.unsubscribe_jpeg(q)

    # ------------------------------------------------------------------ Static UI

    if STATIC_DIR.exists():
        app.mount("/static", NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def root_ui() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})

    return app
