"""Autonomous & guided Room Scan Engine for Beni.

Orchestrates safe bounded turns, obstacle-guarded multi-station transit, synchronized
camera frame capture, obstacle-ray & detection projection, 360-degree panorama
stitching, 2D floorplan rendering, and disk persistence.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import math
import os
import shutil
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nebi.types import SpeedGear
from pydantic import BaseModel, Field

from beni_scanner.robot_link import RobotLinkManager
from beni_scanner.stitcher import make_thumbnail_bytes, render_floorplan_png, stitch_panorama_360

logger = logging.getLogger(__name__)

GEAR_SCALE = {
    SpeedGear.DEFAULT: 1.0,
    SpeedGear.SOFT: 0.55,
    SpeedGear.STANDARD: 1.0,
    SpeedGear.SPORT: 1.45,
}
DEFAULT_MAX_MPS = 2.0
DEFAULT_MAX_DPS = 90.0
CAMERA_HFOV_DEG = 68.0
DEFAULT_FREE_RAY_M = 3.2


class ScanConfig(BaseModel):
    name: str = ""
    mode: str = Field("room_explorer", pattern="^(panorama_360|room_explorer|manual)$")
    stations: int = Field(3, ge=1, le=8)
    steps_per_360: int = Field(12, ge=4, le=24)
    step_distance_m: float = Field(1.2, ge=0.4, le=3.5)
    clearance_cm: float = Field(45.0, ge=15.0, le=150.0)
    turn_speed: float = Field(0.48, ge=0.15, le=0.85)
    drive_speed: float = Field(0.28, ge=0.1, le=0.65)
    settle_sec: float = Field(0.32, ge=0.1, le=2.0)
    multi_elevation: bool = False
    auto_stand: bool = True
    sit_on_complete: bool = False


@dataclass
class _Pose:
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_deg: float = 0.0


def _wrap_deg(deg: float) -> float:
    return deg % 360.0


def _shortest_turn_deg(from_deg: float, to_deg: float) -> float:
    """Signed shortest angle in (-180, 180], positive = CCW (left), negative = CW (right)."""
    diff = (to_deg - from_deg + 180.0) % 360.0 - 180.0
    return diff


def _safe_scan_id(scan_id: str) -> str:
    cleaned = "".join(ch for ch in scan_id if ch.isalnum() or ch in ("-", "_"))
    if not cleaned or cleaned != scan_id:
        raise ValueError("Invalid scan_id")
    return cleaned


def _scan_summary(data: dict[str, Any], default_name: str) -> dict[str, Any]:
    frames = data.get("frames") or []
    return {
        "scan_id": data.get("scan_id", default_name),
        "name": data.get("name", default_name),
        "mode": data.get("mode", "panorama_360"),
        "status": data.get("status", "completed"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "station_count": len(data.get("stations") or []),
        "frame_count": len(frames),
        "panorama_count": len(data.get("panoramas") or []),
        "detection_count": len(data.get("detections") or []),
        "cover_frame": frames[0]["filename"] if frames else None,
    }


class RoomScannerEngine:
    """Owns the active room scan lifecycle and persisted scan library."""

    def __init__(self, robot_link: RobotLinkManager, scans_dir: Path) -> None:
        self.robot_link = robot_link
        self.scans_dir = scans_dir
        self.scans_dir.mkdir(parents=True, exist_ok=True)
        self._scan_summaries: dict[tuple[str, int, int, int, int, int], dict[str, Any]] = {}

        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._cancel = asyncio.Event()

        self._active_manifest: dict[str, Any] | None = None
        self._active_dir: Path | None = None
        self._pose = _Pose()
        self._phase: str = "idle"
        self._phase_detail: str = "Ready to scan."
        self._progress: float = 0.0
        self._last_error: str | None = None
        self._manual_session_id: str | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def active_state(self) -> dict[str, Any]:
        m = self._active_manifest
        return {
            "running": self.running,
            "manual_active": bool(self._manual_session_id and m and m.get("scan_id") == self._manual_session_id),
            "scan_id": m.get("scan_id") if m else None,
            "name": m.get("name") if m else None,
            "mode": m.get("mode") if m else None,
            "status": m.get("status") if m else "idle",
            "phase": self._phase,
            "phase_detail": self._phase_detail,
            "progress": round(self._progress, 3),
            "pose": {
                "x_m": round(self._pose.x_m, 3),
                "y_m": round(self._pose.y_m, 3),
                "yaw_deg": round(_wrap_deg(self._pose.yaw_deg), 1),
            },
            "stations_completed": len(m.get("stations", [])) if m else 0,
            "target_stations": (m.get("config") or {}).get("stations", 1) if m else 0,
            "frames_captured": len(m.get("frames", [])) if m else 0,
            "panoramas_ready": len(m.get("panoramas", [])) if m else 0,
            "last_frame": m["frames"][-1] if (m and m.get("frames")) else None,
            "last_error": self._last_error,
        }

    # ------------------------------------------------------------------ persistence

    def _manifest_path(self, scan_id: str) -> Path:
        sid = _safe_scan_id(scan_id)
        return self.scans_dir / sid / "manifest.json"

    def _save_manifest(self, manifest: dict[str, Any], scan_dir: Path) -> None:
        scan_dir.mkdir(parents=True, exist_ok=True)
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = scan_dir / "manifest.json.tmp"
        target = scan_dir / "manifest.json"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(target)

    def list_scans(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.scans_dir.exists():
            self._scan_summaries.clear()
            return items
        summaries = {}
        for entry in sorted(self.scans_dir.iterdir(), reverse=True):
            if not entry.is_dir():
                continue
            mp = entry / "manifest.json"
            try:
                with mp.open(encoding="utf-8") as manifest:
                    # Writers replace manifests atomically. Identify the file we actually opened.
                    st = os.fstat(manifest.fileno())
                    key = (entry.name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                    summary = self._scan_summaries.get(key)
                    if summary is None:
                        summary = _scan_summary(json.loads(manifest.read()), entry.name)
            except (OSError, ValueError, RecursionError):
                continue
            summaries[key] = summary
            items.append({**summary, "has_floorplan": (entry / "floorplan.png").exists()})
        self._scan_summaries = summaries
        items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return items

    def get_scan(self, scan_id: str) -> dict[str, Any]:
        sid = _safe_scan_id(scan_id)
        if self._active_manifest and self._active_manifest.get("scan_id") == sid:
            return dict(self._active_manifest)
        mp = self._manifest_path(sid)
        if not mp.exists():
            raise FileNotFoundError(f"Scan '{sid}' not found")
        return json.loads(mp.read_text(encoding="utf-8"))

    def delete_scan(self, scan_id: str) -> bool:
        sid = _safe_scan_id(scan_id)
        if self.running and self._active_manifest and self._active_manifest.get("scan_id") == sid:
            raise RuntimeError("Cannot delete a scan while it is actively running.")
        scan_dir = self.scans_dir / sid
        if not scan_dir.exists():
            return False
        shutil.rmtree(scan_dir)
        if self._active_manifest and self._active_manifest.get("scan_id") == sid:
            self._active_manifest = None
            self._active_dir = None
            self._manual_session_id = None
        return True

    def resolve_scan_asset(self, scan_id: str, subdir: str, filename: str) -> Path:
        sid = _safe_scan_id(scan_id)
        if "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid filename")
        base = (self.scans_dir / sid / subdir).resolve() if subdir else (self.scans_dir / sid).resolve()
        target = (base / filename).resolve()
        if base not in target.parents and target != base:
            raise ValueError("Path escapes scan directory")
        return target

    def export_zip_bytes(self, scan_id: str) -> bytes:
        sid = _safe_scan_id(scan_id)
        scan_dir = self.scans_dir / sid
        if not scan_dir.exists():
            raise FileNotFoundError(f"Scan '{sid}' not found")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(scan_dir.rglob("*")):
                if file_path.is_file() and not file_path.name.endswith(".tmp"):
                    if file_path.parent.name == "thumbs":
                        continue
                    # Small JPEGs can be nearly blank frames that still compress well.
                    compression = None
                    if file_path.suffix.lower() in {".jpg", ".jpeg"} and file_path.stat().st_size >= 64 * 1024:
                        compression = zipfile.ZIP_STORED
                    zf.write(file_path, arcname=str(file_path.relative_to(scan_dir)), compress_type=compression)
        return buf.getvalue()

    # ------------------------------------------------------------------ lifecycle

    async def start_scan(self, cfg: ScanConfig) -> dict[str, Any]:
        async with self._lock:
            if self.running:
                raise RuntimeError("A room scan is already running. Stop it first.")
            client = self.robot_link.require_client()

            now = datetime.now(timezone.utc)
            short_uid = uuid.uuid4().hex[:6]
            scan_id = f"scan-{now.strftime('%Y%m%d-%H%M%S')}-{short_uid}"
            default_label = {
                "panorama_360": "360° Panorama",
                "room_explorer": "Full Room Explorer",
                "manual": "Guided Manual Scan",
            }.get(cfg.mode, "Room Scan")
            title = cfg.name.strip() or f"{default_label} ({now.strftime('%H:%M')})"

            scan_dir = self.scans_dir / scan_id
            (scan_dir / "frames").mkdir(parents=True, exist_ok=True)
            (scan_dir / "thumbs").mkdir(parents=True, exist_ok=True)
            (scan_dir / "panoramas").mkdir(parents=True, exist_ok=True)

            eff_stations = 1 if cfg.mode == "panorama_360" else cfg.stations
            cfg_dict = cfg.model_dump()
            cfg_dict["stations"] = eff_stations

            manifest: dict[str, Any] = {
                "scan_id": scan_id,
                "name": title,
                "mode": cfg.mode,
                "status": "running",
                "created_at": now.isoformat(),
                "updated_at": now.isoformat(),
                "robot_flow": client.flow,
                "robot_host": client.host,
                "config": cfg_dict,
                "stations": [],
                "frames": [],
                "panoramas": [],
                "obstacle_rays": [],
                "detections": [],
                "events": [
                    {
                        "ts": time.time(),
                        "phase": "starting",
                        "message": f"Started {title} on {client.flow} ({client.host})",
                    }
                ],
            }

            self._active_manifest = manifest
            self._active_dir = scan_dir
            self._pose = _Pose(0.0, 0.0, 0.0)
            self._cancel = asyncio.Event()
            self._last_error = None
            self._progress = 0.0
            self._manual_session_id = scan_id if cfg.mode == "manual" else None
            self._save_manifest(manifest, scan_dir)

            if cfg.mode == "manual":
                self._phase = "manual_ready"
                self._phase_detail = "Manual scan session active. Drive Beni and click Capture or 360° Sweep."
                return manifest

            self._phase = "starting"
            self._phase_detail = "Preparing robot for autonomous room scan..."
            self._task = asyncio.create_task(self._run_autonomous_scan(cfg, manifest, scan_dir), name=f"scan-{scan_id}")
            return manifest

    async def stop_scan(self) -> dict[str, Any]:
        self._cancel.set()
        self._zero_robot_sticks()
        task = self._task
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if self._manual_session_id and self._active_manifest and self._active_dir:
            self._active_manifest["status"] = "completed"
            self._phase = "completed"
            self._phase_detail = "Manual scan session saved."
            await asyncio.to_thread(render_floorplan_png, self._active_manifest, self._active_dir / "floorplan.png")
            self._save_manifest(self._active_manifest, self._active_dir)
            self._manual_session_id = None
        return self.active_state()

    async def shutdown(self) -> None:
        if self.running:
            await self.stop_scan()

    # ------------------------------------------------------------------ manual capture helpers

    async def capture_manual_frame(self, label: str = "manual") -> dict[str, Any]:
        """Capture a single frame into the active scan (creating a manual scan if none is open)."""
        client = self.robot_link.require_client()
        if self._active_manifest is None or self._active_dir is None or self._active_manifest.get("status") != "running":
            await self.start_scan(ScanConfig(mode="manual", name="Guided Capture"))
        assert self._active_manifest is not None and self._active_dir is not None

        if not self._active_manifest["stations"]:
            station = {
                "station_id": "S1",
                "index": 1,
                "x_m": round(self._pose.x_m, 3),
                "y_m": round(self._pose.y_m, 3),
                "started_at": time.time(),
                "frame_count": 0,
            }
            self._active_manifest["stations"].append(station)
        else:
            station = self._active_manifest["stations"][-1]

        frame = await self._capture_frame(
            client,
            self._active_manifest,
            self._active_dir,
            station=station,
            elevation_label=label,
        )
        await asyncio.to_thread(render_floorplan_png, self._active_manifest, self._active_dir / "floorplan.png")
        self._save_manifest(self._active_manifest, self._active_dir)
        return frame

    async def run_sweep_here(self, steps_per_360: int = 12, multi_elevation: bool = False) -> dict[str, Any]:
        """Run a 360° sweep at the robot's current pose and append as a new station."""
        async with self._lock:
            if self.running:
                raise RuntimeError("A scan is already running.")
            self.robot_link.require_client()
            if self._active_manifest is None or self._active_dir is None or self._active_manifest.get("status") != "running":
                # release lock momentarily? No, start manually inline:
                now = datetime.now(timezone.utc)
                scan_id = f"scan-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
                scan_dir = self.scans_dir / scan_id
                (scan_dir / "frames").mkdir(parents=True, exist_ok=True)
                (scan_dir / "thumbs").mkdir(parents=True, exist_ok=True)
                (scan_dir / "panoramas").mkdir(parents=True, exist_ok=True)
                client = self.robot_link.require_client()
                self._active_manifest = {
                    "scan_id": scan_id,
                    "name": f"Guided Sweep ({now.strftime('%H:%M')})",
                    "mode": "manual",
                    "status": "running",
                    "created_at": now.isoformat(),
                    "updated_at": now.isoformat(),
                    "robot_flow": client.flow,
                    "robot_host": client.host,
                    "config": ScanConfig(mode="manual", steps_per_360=steps_per_360).model_dump(),
                    "stations": [],
                    "frames": [],
                    "panoramas": [],
                    "obstacle_rays": [],
                    "detections": [],
                    "events": [],
                }
                self._active_dir = scan_dir
                self._manual_session_id = scan_id
                self._save_manifest(self._active_manifest, scan_dir)

            assert self._active_manifest is not None and self._active_dir is not None
            self._cancel = asyncio.Event()
            cfg = ScanConfig(
                mode="panorama_360",
                stations=1,
                steps_per_360=steps_per_360,
                multi_elevation=multi_elevation,
                auto_stand=True,
                sit_on_complete=False,
            )
            self._task = asyncio.create_task(
                self._run_single_station_task(cfg, self._active_manifest, self._active_dir),
                name="sweep-here",
            )
            return self.active_state()

    async def _run_single_station_task(
        self, cfg: ScanConfig, manifest: dict[str, Any], scan_dir: Path
    ) -> None:
        try:
            client = self.robot_link.require_client()
            if cfg.auto_stand:
                await self._ensure_standing(client, manifest)
            station_idx = len(manifest["stations"]) + 1
            await self._sweep_station(client, cfg, manifest, scan_dir, station_idx, total_stations=station_idx)
            await asyncio.to_thread(render_floorplan_png, manifest, scan_dir / "floorplan.png")
            self._phase = "manual_ready"
            self._phase_detail = f"Station S{station_idx} 360° sweep complete."
            self._save_manifest(manifest, scan_dir)
        except Exception as exc:
            self._last_error = str(exc)
            self._phase = "error"
            self._phase_detail = f"Sweep error: {exc}"
            self._save_manifest(manifest, scan_dir)
        finally:
            self._zero_robot_sticks()

    # ------------------------------------------------------------------ autonomous core

    def _log_event(self, manifest: dict[str, Any], phase: str, message: str) -> None:
        self._phase = phase
        self._phase_detail = message
        manifest.setdefault("events", []).append({"ts": time.time(), "phase": phase, "message": message})
        if len(manifest["events"]) > 120:
            manifest["events"] = manifest["events"][-120:]

    def _zero_robot_sticks(self) -> None:
        c = self.robot_link.client
        if c is not None and c.connected:
            with contextlib.suppress(Exception):
                c.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)

    async def _kinematics(self, client: Any) -> tuple[float, float]:
        max_mps = DEFAULT_MAX_MPS
        max_dps = DEFAULT_MAX_DPS
        try:
            params = await client.system.get_parameters(timeout=2.0)
            if isinstance(params, dict):
                max_mps = float(params.get("md_function.max_speed", max_mps) or max_mps)
                max_dps = float(params.get("md_function.max_yaw_rate", max_dps) or max_dps)
        except Exception:
            pass
        gear = GEAR_SCALE.get(client.motion.joystick.speed_gear, 1.0)
        return max(0.3, max_mps * gear), max(25.0, max_dps * gear)

    async def _ensure_standing(self, client: Any, manifest: dict[str, Any]) -> None:
        posture = client.telemetry.posture_name
        if posture in ("BALANCING", "MOVING", "STANDING"):
            return
        force = posture in ("UNKNOWN", "")
        self._log_event(manifest, "standing", f"Standing Beni up (current posture: {posture}, force={force})...")
        if force:
            # Hardware-verified: hold bit-59=1 for 0.75s before dropping to 0 so Beni reliably stands over direct UCP.
            await client.motion.sit(force=True)
            await asyncio.sleep(0.75)
        await client.motion.stand(force=force)
        if force:
            await asyncio.sleep(2.4)
            self._log_event(manifest, "standing", "Stand-up pulse sent (direct UCP mode).")
            return
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._cancel.is_set():
                return
            if client.telemetry.posture_name in ("BALANCING", "MOVING"):
                self._log_event(manifest, "standing", "Beni is standing and balancing.")
                await asyncio.sleep(0.4)
                return
            await asyncio.sleep(0.15)
        self._log_event(
            manifest,
            "standing",
            f"Continuing after stand request (posture: {client.telemetry.posture_name}).",
        )

    async def _turn_by_deg(self, client: Any, delta_deg: float, speed: float) -> float:
        """Rotate in place by signed `delta_deg` (+ = left/CCW, - = right/CW). Returns estimated rotated degrees."""
        if abs(delta_deg) < 1.5 or self._cancel.is_set():
            return 0.0
        _, max_dps = await self._kinematics(client)
        rate_dps = max(15.0, speed * max_dps)
        hold_s = abs(delta_deg) / rate_dps + 0.08
        # In nebi kinematics: rx > 0 turns right (CW, negative yaw), rx < 0 turns left (CCW, positive yaw).
        rx_val = -speed if delta_deg > 0 else speed

        start_t = time.monotonic()
        try:
            while True:
                if self._cancel.is_set() or not client.connected:
                    break
                elapsed = time.monotonic() - start_t
                if elapsed >= hold_s:
                    break
                client.motion.set_axes(lx=0.0, ly=0.0, rx=rx_val, ry=0.0)
                await asyncio.sleep(0.05)
        finally:
            with contextlib.suppress(Exception):
                client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)

        actual_elapsed = max(0.0, time.monotonic() - start_t)
        frac = min(1.0, actual_elapsed / max(0.05, hold_s))
        rotated = delta_deg * frac
        self._pose.yaw_deg = _wrap_deg(self._pose.yaw_deg + rotated)
        return rotated

    async def _set_gimbal_tilt(self, client: Any, ry_val: float, hold_s: float = 0.45) -> None:
        if self._cancel.is_set():
            return
        start_t = time.monotonic()
        try:
            while time.monotonic() - start_t < hold_s:
                if self._cancel.is_set() or not client.connected:
                    break
                client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=ry_val)
                await asyncio.sleep(0.05)
        finally:
            with contextlib.suppress(Exception):
                client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)

    async def _drive_forward_guarded(
        self,
        client: Any,
        distance_m: float,
        speed: float,
        clearance_cm: float,
    ) -> dict[str, Any]:
        """Drive forward up to `distance_m`, stopping immediately if an obstacle enters `clearance_cm`."""
        max_mps, _ = await self._kinematics(client)
        nominal_mps = max(0.15, speed * max_mps)
        max_s = min(14.0, (distance_m / nominal_mps) * 2.2 + 1.5)

        t = client.telemetry
        if 0 < t.obstacle_cm < clearance_cm:
            return {"traveled_m": 0.0, "reason": "obstacle", "obstacle_cm": t.obstacle_cm}

        start_odom = t.session_odom_m
        start_t = time.monotonic()
        last_t = start_t
        integ_m = 0.0
        traveled = 0.0
        reason = "timeout"

        try:
            while True:
                if self._cancel.is_set():
                    reason = "cancelled"
                    break
                if not client.connected:
                    reason = "link_lost"
                    break
                now = time.monotonic()
                dt = now - last_t
                last_t = now
                elapsed = now - start_t

                cur_obs = client.telemetry.obstacle_cm
                if 0 < cur_obs < clearance_cm:
                    reason = "obstacle"
                    break

                integ_m += abs(client.telemetry.velocity_mps) * dt
                odom_delta = max(0.0, client.telemetry.session_odom_m - start_odom)
                fb = max(odom_delta, integ_m)
                traveled = fb if (fb > 0.01 or elapsed < 1.2) else nominal_mps * elapsed

                if traveled >= distance_m:
                    reason = "reached"
                    break
                if elapsed >= max_s:
                    reason = "timeout"
                    break

                client.motion.set_axes(lx=0.0, ly=speed, rx=0.0, ry=0.0)
                await asyncio.sleep(0.05)
        finally:
            with contextlib.suppress(Exception):
                client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)

        await asyncio.sleep(0.35)
        final_odom = max(0.0, client.telemetry.session_odom_m - start_odom)
        traveled = max(traveled, final_odom)

        yaw_rad = math.radians(self._pose.yaw_deg)
        self._pose.x_m += math.cos(yaw_rad) * traveled
        self._pose.y_m += math.sin(yaw_rad) * traveled
        return {
            "traveled_m": round(traveled, 3),
            "reason": reason,
            "obstacle_cm": client.telemetry.obstacle_cm,
        }

    async def _wait_for_fresh_jpeg(self, min_ts: float, timeout_s: float = 2.0) -> bytes:
        hub = self.robot_link.video_hub
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if hub.latest_jpeg and hub.last_frame_ts >= min_ts:
                return hub.latest_jpeg
            await asyncio.sleep(0.06)
        if hub.latest_jpeg:
            return hub.latest_jpeg
        raise RuntimeError("No camera frame received from Beni video stream.")

    async def _capture_frame(
        self,
        client: Any,
        manifest: dict[str, Any],
        scan_dir: Path,
        *,
        station: dict[str, Any],
        elevation_label: str = "level",
    ) -> dict[str, Any]:
        capture_gate = time.time()
        jpeg = await self._wait_for_fresh_jpeg(capture_gate - 0.15, timeout_s=2.0)
        thumb = await asyncio.to_thread(make_thumbnail_bytes, jpeg)

        frame_num = len(manifest["frames"]) + 1
        filename = f"frame_{frame_num:04d}.jpg"
        (scan_dir / "frames" / filename).write_bytes(jpeg)
        (scan_dir / "thumbs" / filename).write_bytes(thumb)

        t = client.telemetry
        yaw_deg = round(_wrap_deg(self._pose.yaw_deg), 1)
        yaw_rad = math.radians(yaw_deg)
        obs_cm = int(t.obstacle_cm or 0)

        # Record obstacle ray (or free-space ray) for top-down floorplan reconstruction
        if elevation_label == "level":
            hit = 0 < obs_cm < 500
            ray_len_m = (obs_cm / 100.0) if hit else DEFAULT_FREE_RAY_M
            ray = {
                "station_id": station["station_id"],
                "frame_filename": filename,
                "origin_x_m": round(self._pose.x_m, 3),
                "origin_y_m": round(self._pose.y_m, 3),
                "yaw_deg": yaw_deg,
                "obstacle_cm": obs_cm,
                "range_m": round(ray_len_m, 3),
                "hit": hit,
                "end_x_m": round(self._pose.x_m + math.cos(yaw_rad) * ray_len_m, 3),
                "end_y_m": round(self._pose.y_m + math.sin(yaw_rad) * ray_len_m, 3),
            }
            manifest["obstacle_rays"].append(ray)

        # Project AI detections (people / pets) into room world coordinates
        frame_targets: list[dict[str, Any]] = []
        for tgt in t.targets:
            # Horizontal offset angle inside camera HFOV: cx in [0..1], 0.5 is center
            angle_offset_deg = -(float(tgt.cx) - 0.5) * CAMERA_HFOV_DEG
            bearing_rad = math.radians(yaw_deg + angle_offset_deg)
            dist_m = float(tgt.distance_m or 2.0)
            wx = round(self._pose.x_m + math.cos(bearing_rad) * dist_m, 3)
            wy = round(self._pose.y_m + math.sin(bearing_rad) * dist_m, 3)
            det_rec = {
                "target_id": int(tgt.target_id),
                "label": str(tgt.label),
                "distance_m": round(dist_m, 2),
                "cx": round(float(tgt.cx), 4),
                "cy": round(float(tgt.cy), 4),
                "width": round(float(tgt.width), 4),
                "height": round(float(tgt.height), 4),
                "world_x_m": wx,
                "world_y_m": wy,
                "station_id": station["station_id"],
                "frame_filename": filename,
            }
            frame_targets.append(det_rec)
            # Deduplicate detections near same target_id by updating latest estimate
            existing_det = next(
                (d for d in manifest["detections"] if d["target_id"] == det_rec["target_id"]),
                None,
            )
            if existing_det is not None:
                existing_det.update(det_rec)
            else:
                manifest["detections"].append(det_rec)

        frame_meta: dict[str, Any] = {
            "index": frame_num,
            "station_id": station["station_id"],
            "filename": filename,
            "timestamp": time.time(),
            "elevation": elevation_label,
            "x_m": round(self._pose.x_m, 3),
            "y_m": round(self._pose.y_m, 3),
            "yaw_deg": yaw_deg,
            "pitch_deg": round(float(t.pitch_deg), 1),
            "roll_deg": round(float(t.roll_deg), 1),
            "gimbal_pitch_deg": round(float(t.gimbal_pitch_deg), 1),
            "height_cm": int(t.height_cm),
            "obstacle_cm": obs_cm,
            "battery_soc": int(t.battery_soc),
            "posture": str(t.posture_name),
            "width": self.robot_link.video_hub.latest_width,
            "height": self.robot_link.video_hub.latest_height,
            "targets": frame_targets,
        }
        manifest["frames"].append(frame_meta)
        station["frame_count"] = int(station.get("frame_count", 0)) + 1
        return frame_meta

    async def _sweep_station(
        self,
        client: Any,
        cfg: ScanConfig,
        manifest: dict[str, Any],
        scan_dir: Path,
        station_idx: int,
        total_stations: int,
    ) -> dict[str, Any]:
        station_id = f"S{station_idx}"
        station: dict[str, Any] = {
            "station_id": station_id,
            "index": station_idx,
            "x_m": round(self._pose.x_m, 3),
            "y_m": round(self._pose.y_m, 3),
            "start_yaw_deg": round(_wrap_deg(self._pose.yaw_deg), 1),
            "started_at": time.time(),
            "frame_count": 0,
            "panorama_filename": None,
        }
        manifest["stations"].append(station)
        self._log_event(
            manifest,
            "sweeping",
            f"Station {station_id} at ({station['x_m']:.2f}m, {station['y_m']:.2f}m): starting 360° sweep ({cfg.steps_per_360} views).",
        )

        step_deg = 360.0 / float(cfg.steps_per_360)
        level_frame_paths: list[Path] = []
        station_rays: list[tuple[float, float]] = []  # (yaw_deg, clearance_m)

        for step_i in range(cfg.steps_per_360):
            if self._cancel.is_set() or not client.connected:
                break

            base_progress = (station_idx - 1) / float(max(1, total_stations))
            step_progress = (step_i + 0.5) / float(cfg.steps_per_360) / float(max(1, total_stations))
            self._progress = min(0.98, base_progress + step_progress)

            if step_i > 0:
                self._phase = "turning"
                self._phase_detail = (
                    f"Station {station_id} · Rotating to view {step_i + 1}/{cfg.steps_per_360} "
                    f"({step_deg:.0f}° step)..."
                )
                # Turn clockwise (-step_deg) so left-to-right panorama reads naturally!
                await self._turn_by_deg(client, -step_deg, cfg.turn_speed)
                if self._cancel.is_set():
                    break

            self._phase = "settling"
            self._phase_detail = f"Station {station_id} · Stabilizing view {step_i + 1}/{cfg.steps_per_360}..."
            await asyncio.sleep(cfg.settle_sec)
            if self._cancel.is_set():
                break

            self._phase = "capturing"
            self._phase_detail = (
                f"Station {station_id} · Capturing frame {step_i + 1}/{cfg.steps_per_360} "
                f"(heading {_wrap_deg(self._pose.yaw_deg):.0f}°)..."
            )
            frame_meta = await self._capture_frame(
                client,
                manifest,
                scan_dir,
                station=station,
                elevation_label="level",
            )
            level_frame_paths.append(scan_dir / "frames" / frame_meta["filename"])
            obs_cm = int(frame_meta.get("obstacle_cm") or 0)
            clear_m = (obs_cm / 100.0) if (0 < obs_cm < 500) else DEFAULT_FREE_RAY_M
            station_rays.append((frame_meta["yaw_deg"], clear_m))

            if cfg.multi_elevation and not self._cancel.is_set():
                await self._set_gimbal_tilt(client, 0.55, hold_s=0.35)
                await asyncio.sleep(0.18)
                await self._capture_frame(client, manifest, scan_dir, station=station, elevation_label="up")
                await self._set_gimbal_tilt(client, -0.55, hold_s=0.45)
                await asyncio.sleep(0.18)
                await self._capture_frame(client, manifest, scan_dir, station=station, elevation_label="down")
                await self._set_gimbal_tilt(client, 0.0, hold_s=0.2)

            self._save_manifest(manifest, scan_dir)

        # Stitch 360° panorama for this station
        if len(level_frame_paths) >= 2:
            self._phase = "stitching"
            self._phase_detail = f"Stitching {station_id} 360° panorama ({len(level_frame_paths)} frames)..."
            pano_name = f"station_{station_idx:02d}_pano.jpg"
            pano_path = scan_dir / "panoramas" / pano_name
            try:
                pano_info = await asyncio.to_thread(
                    stitch_panorama_360,
                    level_frame_paths,
                    pano_path,
                    step_deg=step_deg,
                    fov_h_deg=CAMERA_HFOV_DEG,
                )
                station["panorama_filename"] = pano_name
                manifest["panoramas"].append(
                    {
                        "station_id": station_id,
                        "filename": pano_name,
                        "width": pano_info["width"],
                        "height": pano_info["height"],
                        "frame_count": pano_info["frame_count"],
                        "start_yaw_deg": station["start_yaw_deg"],
                        "step_deg": round(step_deg, 1),
                    }
                )
                self._log_event(
                    manifest,
                    "stitching",
                    f"Stitched {station_id} panorama ({pano_info['width']}×{pano_info['height']}px).",
                )
            except Exception as exc:
                logger.warning("Panorama stitching failed for %s: %s", station_id, exc)
                self._log_event(manifest, "stitching", f"Panorama stitch skipped for {station_id}: {exc}")

        station["completed_at"] = time.time()
        station["rays_summary"] = [{"yaw_deg": y, "clear_m": round(c, 2)} for y, c in station_rays]
        self._save_manifest(manifest, scan_dir)
        return station

    def _pick_next_exploration_heading(
        self,
        station: dict[str, Any],
        manifest: dict[str, Any],
        step_distance_m: float,
        clearance_cm: float,
    ) -> float | None:
        """Choose the safest open heading leading furthest from already-visited stations."""
        rays = station.get("rays_summary") or []
        if not rays:
            return _wrap_deg(self._pose.yaw_deg)

        min_clear_m = max(0.65, clearance_cm / 100.0 + 0.2)
        visited = [(float(s["x_m"]), float(s["y_m"])) for s in manifest.get("stations") or []]

        best_yaw: float | None = None
        best_score = -1e9
        for r in rays:
            yaw_deg = float(r["yaw_deg"])
            clear_m = float(r["clear_m"])
            if clear_m < min_clear_m:
                continue
            rad = math.radians(yaw_deg)
            proj_x = self._pose.x_m + math.cos(rad) * min(step_distance_m, clear_m * 0.7)
            proj_y = self._pose.y_m + math.sin(rad) * min(step_distance_m, clear_m * 0.7)
            min_dist_visited = min((math.hypot(proj_x - vx, proj_y - vy) for vx, vy in visited), default=2.0)
            # Prefer high open clearance + novelty (distance from visited stations)
            score = clear_m * 0.8 + min_dist_visited * 2.2
            if score > best_score:
                best_score = score
                best_yaw = yaw_deg

        return best_yaw

    async def _run_autonomous_scan(
        self, cfg: ScanConfig, manifest: dict[str, Any], scan_dir: Path
    ) -> None:
        total_stations = 1 if cfg.mode == "panorama_360" else cfg.stations
        try:
            client = self.robot_link.require_client()
            if cfg.auto_stand:
                await self._ensure_standing(client, manifest)
            if self._cancel.is_set():
                raise asyncio.CancelledError

            for station_idx in range(1, total_stations + 1):
                if self._cancel.is_set() or not client.connected:
                    break

                station = await self._sweep_station(
                    client, cfg, manifest, scan_dir, station_idx, total_stations=total_stations
                )
                await asyncio.to_thread(render_floorplan_png, manifest, scan_dir / "floorplan.png")

                if station_idx >= total_stations or self._cancel.is_set() or not client.connected:
                    break

                # Pick open corridor to next station
                next_yaw = self._pick_next_exploration_heading(
                    station, manifest, cfg.step_distance_m, cfg.clearance_cm
                )
                if next_yaw is None:
                    self._log_event(
                        manifest,
                        "exploring",
                        "No open corridor above clearance threshold; completing scan here.",
                    )
                    break

                turn_delta = _shortest_turn_deg(self._pose.yaw_deg, next_yaw)
                self._log_event(
                    manifest,
                    "turning",
                    f"Aligning to open corridor at {next_yaw:.0f}° (turn {turn_delta:+.0f}°) for Station S{station_idx + 1}...",
                )
                await self._turn_by_deg(client, turn_delta, cfg.turn_speed)
                if self._cancel.is_set():
                    break

                self._log_event(
                    manifest,
                    "driving",
                    f"Driving up to {cfg.step_distance_m:.2f} m toward Station S{station_idx + 1} (obstacle guard: {cfg.clearance_cm:.0f} cm)...",
                )
                drive_res = await self._drive_forward_guarded(
                    client,
                    distance_m=cfg.step_distance_m,
                    speed=cfg.drive_speed,
                    clearance_cm=cfg.clearance_cm,
                )
                self._log_event(
                    manifest,
                    "driving",
                    f"Moved {drive_res['traveled_m']:.2f} m ({drive_res['reason']}).",
                )
                if drive_res["traveled_m"] < 0.25 and drive_res["reason"] == "obstacle":
                    self._log_event(
                        manifest,
                        "exploring",
                        "Obstacle encountered immediately ahead; finishing scan safely.",
                    )
                    break

            if cfg.sit_on_complete and not self._cancel.is_set() and client.connected:
                self._log_event(manifest, "sitting", "Folding Beni back down to resting pose...")
                await client.motion.sit()

            await asyncio.to_thread(render_floorplan_png, manifest, scan_dir / "floorplan.png")
            if self._cancel.is_set():
                manifest["status"] = "stopped"
                self._log_event(
                    manifest,
                    "stopped",
                    f"Scan stopped by user ({len(manifest['frames'])} frames preserved).",
                )
            else:
                manifest["status"] = "completed"
                self._progress = 1.0
                self._log_event(
                    manifest,
                    "completed",
                    f"Scan complete: {len(manifest['stations'])} station(s), {len(manifest['frames'])} frames, {len(manifest['panoramas'])} panorama(s).",
                )
            self._save_manifest(manifest, scan_dir)

        except asyncio.CancelledError:
            manifest["status"] = "stopped"
            self._log_event(
                manifest,
                "stopped",
                f"Scan stopped ({len(manifest['frames'])} frames saved).",
            )
            with contextlib.suppress(Exception):
                await asyncio.to_thread(render_floorplan_png, manifest, scan_dir / "floorplan.png")
            self._save_manifest(manifest, scan_dir)
        except Exception as exc:
            logger.exception("Autonomous room scan failed")
            self._last_error = str(exc)
            manifest["status"] = "error"
            self._log_event(manifest, "error", f"Scan error: {exc}")
            with contextlib.suppress(Exception):
                await asyncio.to_thread(render_floorplan_png, manifest, scan_dir / "floorplan.png")
            self._save_manifest(manifest, scan_dir)
        finally:
            self._zero_robot_sticks()
