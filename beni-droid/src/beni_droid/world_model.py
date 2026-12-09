"""Spatial & semantic Room World Model for Beni.

Builds and maintains Beni's live understanding of:
  1. The room space itself (seeded from existing `beni-scanner` 3D scans like
     `scan-3d-20261121-085940`, plus live visual room/floor characterization).
  2. Furniture & objects in the room (cupboards, rug, couch, tables, doors, etc.)
     with approximate bearings, distances, and hazard tags.
  3. People in the room (appearance, posture, bbox, distance, facing/looking cues,
     and active-speaker attribution).
  4. Physical hazards discovered while moving (cupboard collisions, carpet lips, stalls).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from beni_droid.config import DroidConfig
from beni_droid.household import person_id_choices
from beni_droid.pose_ekf import PoseEKF

logger = logging.getLogger(__name__)

ROOM_SIGNATURES_FILENAME = "room_signatures.txt"

_SCANNER_SCANS_ROOT = Path(__file__).resolve().parents[3] / "beni-scanner" / "scans"

_SCENE_PROMPT = """Analyze this FPV camera frame from a small floor-level robot dog (eye height ~25cm) inside a home.
Return ONLY compact valid JSON matching this schema:
{
  "room_type": "living room|front entry|kitchen|dining nook|main hallway|bedroom 1|main bathroom|bedroom corridor|bedroom 2|unknown",
  "floor_surface": "short description e.g. dark carpet, grey sculpted rug, cream tiles, timber floorboards, laundry pile",
  "scene_summary": "1 concise sentence describing what is directly ahead, furniture, doors, and any floor mess",
  "front_hazard": {
    "blocked": false,
    "what": "empty or e.g. closed door, laundry pile, cupboard, wall, toy bin, carpet lip",
    "escape_side": "left|right|back"
  },
  "objects": [
    {
      "name": "short lowercase name e.g. grey sofa, wooden cubbies, wall tv, dining table, fridge, exercise bike, open shelf, doorway",
      "category": "furniture|cupboard|appliance|wall|rug|door|object",
      "bearing_x": 0.0,
      "approx_dist_m": 1.8,
      "bbox": [0.5, 0.5, 0.25, 0.3],
      "hazard": false
    }
  ],
  "clutter": [
    {
      "name": "short lowercase mess/clutter item e.g. black laundry pile, small toy car, flat picture book, blue jeans on floor, floor laptop, crumpled bathmat",
      "kind": "laundry|toys|shoes|bags|box|electronics|dishes|bathmat|mat|other",
      "severity": "low|medium|high",
      "blocking": false,
      "est_height_cm": 4,
      "traversability": "drive_over|high_clearance|avoid",
      "bearing_x": 0.0,
      "approx_dist_m": 1.2,
      "location_hint": "short placement e.g. corridor floor, front entry tiles, living rug, on armchair"
    }
  ],
  "doors": [
    {
      "label": "short doorway name e.g. main bathroom door, bedroom 1 door, hallway door, front door",
      "state": "open|closed|obstructed",
      "bearing_x": 0.0,
      "approx_dist_m": 1.6,
      "clue": "short visual clue e.g. silver handle, black handle, shower visible, laundry blocking floor"
    }
  ],
  "people": [
    {
      "label": "person_1",
      "matched_person_id": "__PERSON_IDS__|\"\"",
      "match_confidence": 0.0,
      "age_group": "adult|child|unknown",
      "appearance": "short identifier e.g. man in dark hoodie on couch",
      "posture": "standing|sitting|crouching|walking|lying",
      "activity": "short present-participle action e.g. working on laptop, playing with toy bus, watching TV, talking, walking",
      "bearing_x": 0.0,
      "approx_dist_m": 2.0,
      "bbox": [0.5, 0.45, 0.22, 0.55],
      "facing_beni": true,
      "looking_at_beni": true,
      "mouth_speaking": false,
      "gesture": "none|waving|pointing|beckoning|reaching"
    }
  ]
}
Rules:
- bearing_x is -1.0 (far left), 0.0 (center), +1.0 (far right).
- bbox is normalized [cx, cy, w, h] in 0..1.
- List up to 8 salient furniture/fixtures in objects (couches, shelves, cupboards, tables, TVs, appliances, beds, exercise bike, shower/toilet).
- List up to 8 visible mess/clutter items in clutter (floor laundry piles, clothes on chairs/floor, scattered toys, hampers, shoes, umbrellas, boxes, floor laptops, bathmats). Estimate est_height_cm and classify traversability:
  * "drive_over": flat <=2cm items Beni can safely roll right over (flat paper, flat road mat, thin book, carpet/tile seam). Do NOT mark blocking=true or front_hazard.blocked=true for these.
  * "high_clearance": low 2..7cm rigid items Beni can step over by raising his legs tall (small toy cars/blocks, thick rug lip, low flat cardboard, door threshold strip).
  * "avoid": tall >7cm obstacles (walls, closed doors, large toys, potty, hampers, shoes), tangling soft heaps (bunched laundry, blankets, cords, bathmats), or fragile electronics (laptops). Set blocking=true if in path.
- List any visible doors/doorways in doors with accurate state (open, closed, or obstructed).
- Include every visible person (even partially visible legs/torso or seated on a sofa).
- Set front_hazard.blocked=true ONLY for "avoid" obstacles (closed door, laundry heap, cupboard, wall, tall toy, furniture leg) within ~0.50m straight ahead.""".replace("__PERSON_IDS__", person_id_choices())


def _compress_jpeg(jpeg_bytes: bytes, max_width: int = 512, quality: int = 74) -> bytes:
    """Resize FPV frame to <=512px wide for fast ~350ms multimodal inference."""
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width:
                h = max(1, int(round(rgb.height * (max_width / rgb.width))))
                rgb = rgb.resize((max_width, h), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
    except Exception:
        return jpeg_bytes


def _extract_json(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.DOTALL).strip()
    try:
        val = json.loads(s)
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            return None
        try:
            val = json.loads(m.group(0))
            return val if isinstance(val, dict) else None
        except json.JSONDecodeError:
            return None


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


class RoomWorldModel:
    """Persistent + live spatial and semantic model of Beni's room, objects, people, and hazards."""

    def __init__(
        self,
        config: DroidConfig,
        *,
        scans_root: Path | None = None,
        analyzer: Any = None,
        person_binder: Any = None,
        npc_director: Any = None,
    ) -> None:
        self.config = config
        self._scans_root = scans_root or _SCANNER_SCANS_ROOT
        self._custom_analyzer = analyzer
        self.person_binder = person_binder
        self.npc_director = npc_director
        self._store_file = config.data_dir / "world_model.json"
        self._http: httpx.AsyncClient | None = None

        # Estimated robot pose (fused SE(2) EKF + 6-DoF PnP + wheel/visual odom)
        self.ekf = PoseEKF()
        self.pose_x_m: float = 0.0
        self.pose_y_m: float = 0.0
        self.pose_z_m: float = 0.24
        self.pose_yaw_deg: float = 0.0
        self.pose_pitch_deg: float = 0.0
        self.pose_roll_deg: float = 0.0
        self.pose_source: str = "visual_odometry"
        self.pose_confidence: float = 0.0
        self.room_confidence: float = 0.0
        self.vlm_room_hint: str = ""
        self.wheel_odom_m: float = 0.0
        self._last_session_odom_m: float | None = None
        self._last_reloc_ts: float = 0.0
        self.vloc_active: bool = False
        self.is_stationary: bool = True
        self.last_vloc: dict[str, Any] | None = None
        self.matched_3d_xyz: list[list[float]] = []

        # Seeded 3D scan metadata
        self.scan_meta: dict[str, Any] = {}
        self.floorplan_path: Path | None = None

        # Semantic state
        self.room_type: str = "living room"
        self.floor_surface: str = "thick rug / hardwood"
        self.scene_summary: str = ""
        self.front_hazard: dict[str, Any] = {"blocked": False, "what": "", "escape_side": "left"}
        self.objects: dict[str, dict[str, Any]] = {}
        self.clutter: dict[str, dict[str, Any]] = {}
        self.traversability: dict[str, dict[str, Any]] = self._default_traversability_priors()
        self.doors: dict[str, dict[str, Any]] = {}
        self.rooms: dict[str, dict[str, Any]] = {}
        self.people: list[dict[str, Any]] = []
        self.hazards: list[dict[str, Any]] = []
        self.active_speaker: dict[str, Any] | None = None
        self.speaker_locations: dict[str, dict[str, Any]] = {}
        self.last_scan_ts: float = 0.0
        self.last_scan_backend: str = ""
        self.last_scan_ms: float = 0.0
        self.last_scan_reason: str = ""
        self.survey_count: int = 0
        self.house_floorplan_json: Path | None = None
        self._scan_in_progress: bool = False
        self._local_vlm_backoff_until: dict[str, float] = {}
        self.last_reloc: dict[str, Any] | None = None

        self._load_existing_3d_scan()
        self._load_house_floorplan_seed()
        self._load_persisted()

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(14.0, connect=4.0))
        return self._http

    async def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self._http = None

    # ------------------------------------------------------------------ 3D scan & persistence

    def _load_existing_3d_scan(self) -> None:
        """Seed room geometry and floorplan from the latest completed `beni-scanner` 3D scan."""
        if not self._scans_root.is_dir():
            return
        candidates = sorted(
            (p for p in self._scans_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        for scan_dir in candidates:
            try:
                manifest = json.loads((scan_dir / "manifest.json").read_text(encoding="utf-8"))
                meta: dict[str, Any] = {
                    "scan_id": manifest.get("scan_id", scan_dir.name),
                    "name": manifest.get("name", scan_dir.name),
                    "status": manifest.get("status", "unknown"),
                    "created_at": manifest.get("created_at"),
                    "scan_dir": str(scan_dir),
                }
                pc_path = scan_dir / "pointcloud.json"
                if pc_path.is_file():
                    # Read only lightweight header fields if large (pointcloud.json is ~1.7 MB)
                    pc = json.loads(pc_path.read_text(encoding="utf-8"))
                    meta["room_dimensions_m"] = pc.get("room_dimensions_m")
                    meta["bounds_min"] = pc.get("bounds_min")
                    meta["bounds_max"] = pc.get("bounds_max")
                    meta["point_count"] = pc.get("total_voxel_points") or pc.get("point_count")
                fp = scan_dir / "floorplan.png"
                if fp.is_file():
                    self.floorplan_path = fp
                    meta["has_floorplan"] = True
                else:
                    meta["has_floorplan"] = False
                self.scan_meta = meta
                if "living room" in str(meta.get("name", "")).lower():
                    self.room_type = "living room"
                return
            except Exception as exc:
                logger.debug("Could not load scan %s: %s", scan_dir, exc)

    def _load_house_floorplan_seed(self) -> None:
        """Seed rooms, furniture, clutter hotspots, and dynamic doors from latest house floorplan.json."""
        if not self._scans_root.is_dir():
            return
        candidates = sorted(
            (p for p in self._scans_root.iterdir() if p.is_dir() and (p / "floorplan.json").is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        for scan_dir in candidates:
            fp_json = scan_dir / "floorplan.json"
            try:
                data = json.loads(fp_json.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                self.house_floorplan_json = fp_json
                for rm in data.get("rooms") or []:
                    if not isinstance(rm, dict) or not rm.get("id"):
                        continue
                    rid = str(rm["id"]).strip().lower()
                    self.rooms[rid] = {
                        "id": rid,
                        "name": str(rm.get("name") or rid),
                        "coverage": str(rm.get("coverage") or "unknown"),
                        "floor": str(rm.get("floor") or ""),
                        "est_size_m": rm.get("est_size_m"),
                        "furniture": list(rm.get("furniture") or []),
                        "clutter_notes": list(rm.get("clutter") or []),
                        "last_surveyed_ts": 0.0,
                        "survey_count": 0,
                    }
                for pin in data.get("clutter_pins") or []:
                    if not isinstance(pin, dict) or not pin.get("id"):
                        continue
                    cid = str(pin["id"]).strip()
                    key = cid.lower()
                    self.clutter[key] = {
                        "id": cid,
                        "name": str(pin.get("title") or cid).lower(),
                        "kind": "laundry" if "laundry" in str(pin.get("title", "")).lower() else "other",
                        "room": str(pin.get("room") or "living_room"),
                        "severity": str(pin.get("severity") or "medium").lower(),
                        "blocking": "block" in str(pin.get("detail", "")).lower(),
                        "detail": str(pin.get("detail") or "")[:180],
                        "status": "active",
                        "source": "seeded_floorplan",
                        "seen_count": 1,
                        "first_seen_ts": 0.0,
                        "last_seen_ts": 0.0,
                    }
                for dr in data.get("doors") or []:
                    if not isinstance(dr, dict) or not dr.get("id"):
                        continue
                    did = str(dr["id"]).strip().lower()
                    self.doors[did] = {
                        "door_id": did,
                        "label": str(dr.get("label") or did),
                        "connects": list(dr.get("connects") or []),
                        "state": str(dr.get("state") or "unknown").lower(),
                        "dynamic": bool(dr.get("dynamic", False)),
                        "revisit_needed": bool(dr.get("revisit_needed", False)),
                        "history": list(dr.get("history") or [])[-12:],
                        "last_seen_ts": 0.0,
                    }
                return
            except Exception as exc:
                logger.debug("Could not seed house floorplan from %s: %s", fp_json, exc)

    @staticmethod
    def _default_traversability_priors() -> dict[str, dict[str, Any]]:
        """Initial physical clearance priors for Beni (normal ~11cm belly, tall stance ~15cm)."""
        priors = [
            ("rug edge", "mat", "drive_over", 0.52, 1.5),
            ("flat road mat", "mat", "drive_over", 0.52, 1.0),
            ("flat book", "other", "drive_over", 0.52, 1.5),
            ("carpet seam", "mat", "drive_over", 0.52, 1.0),
            ("thick rug lip", "mat", "high_clearance", 0.92, 3.0),
            ("small toy car", "toys", "high_clearance", 0.92, 4.0),
            ("low toy block", "toys", "high_clearance", 0.92, 4.5),
            ("door threshold", "mat", "high_clearance", 0.90, 2.5),
            ("laundry heap", "laundry", "avoid", None, 14.0),
            ("tangled blanket", "laundry", "avoid", None, 10.0),
            ("bathmat", "bathmat", "avoid", None, 5.0),
            ("shoes", "shoes", "avoid", None, 11.0),
            ("laptop", "electronics", "avoid", None, 2.5),
            ("closed door", "door", "avoid", None, 200.0),
            ("toy barn", "toys", "avoid", None, 25.0),
            ("london bus", "toys", "avoid", None, 16.0),
            ("toddler potty", "other", "avoid", None, 18.0),
            ("hamper", "bags", "avoid", None, 35.0),
        ]
        out: dict[str, dict[str, Any]] = {}
        for name, kind, policy, rec_h, h_cm in priors:
            out[name] = {
                "name": name,
                "kind": kind,
                "policy": policy,
                "recommended_height": rec_h,
                "est_height_cm": h_cm,
                "clear_normal": 0,
                "clear_high": 0,
                "stuck_count": 0,
                "tilt_count": 0,
                "source": "prior",
                "updated_at": 0.0,
            }
        return out

    def _load_persisted(self) -> None:
        if not self._store_file.is_file():
            return
        try:
            data = json.loads(self._store_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            if data.get("room_type"):
                self.room_type = str(data["room_type"])
            if data.get("floor_surface"):
                self.floor_surface = str(data["floor_surface"])
            if isinstance(data.get("objects"), dict):
                self.objects = data["objects"]
            if isinstance(data.get("clutter"), dict):
                self.clutter.update(data["clutter"])
            if isinstance(data.get("traversability"), dict):
                for tk, tv in data["traversability"].items():
                    if isinstance(tv, dict):
                        base_t = self.traversability.get(tk, {})
                        base_t.update(tv)
                        self.traversability[tk] = base_t
            if isinstance(data.get("doors"), dict):
                self.doors.update(data["doors"])
            if isinstance(data.get("rooms"), dict):
                for rid, rinfo in data["rooms"].items():
                    if isinstance(rinfo, dict):
                        base = self.rooms.get(rid, {})
                        base.update(rinfo)
                        self.rooms[rid] = base
            if isinstance(data.get("hazards"), list):
                self.hazards = data["hazards"][-40:]
            self.survey_count = int(data.get("survey_count") or 0)
        except Exception as exc:
            logger.debug("World model load skipped: %s", exc)

    def _save_persisted(self) -> None:
        try:
            self._store_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "room_type": self.room_type,
                "floor_surface": self.floor_surface,
                "scene_summary": self.scene_summary,
                "objects": self.objects,
                "clutter": self.clutter,
                "traversability": self.traversability,
                "doors": self.doors,
                "rooms": self.rooms,
                "hazards": self.hazards[-40:],
                "survey_count": self.survey_count,
                "updated_at": time.time(),
            }
            tmp = self._store_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp.replace(self._store_file)
        except OSError as exc:
            logger.debug("Could not persist world model: %s", exc)

    # ------------------------------------------------------------------ pose & hazards

    def update_pose_from_telemetry(
        self,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        *,
        session_odom_m: float | None = None,
        velocity_mps: float = 0.0,
        cmd_vx: float = 0.0,
        cmd_wz: float = 0.0,
    ) -> None:
        """Fuse firmware VIO pose or real LZ110 wheel odometry (`session_odom_m`) into SE(2) EKF."""
        if abs(x_m) > 1e-4 or abs(y_m) > 1e-4:
            self.pose_x_m = float(x_m)
            self.pose_y_m = float(y_m)
            self.pose_yaw_deg = _wrap_deg(float(yaw_deg))
            self.pose_source = "vio"
            self.pose_confidence = 0.95
            self.is_stationary = abs(velocity_mps) < 0.025 and abs(cmd_vx) < 0.04 and abs(cmd_wz) < 0.04
            if session_odom_m is not None:
                self._last_session_odom_m = float(session_odom_m)
                self.wheel_odom_m = float(session_odom_m)
            return

        if abs(yaw_deg) > 1e-3:
            self.pose_yaw_deg = _wrap_deg(float(yaw_deg))
            if self.pose_source not in ("visual_reloc", "wheel_visual_odom", "visual_odometry", "pnp_6dof", "ekf_pnp_6dof", "ekf_odom"):
                self.pose_source = "vio_yaw_only"

        # Integrate real wheel distance from `/status/robot/status` (`session_odom_dis`) into SE(2) EKF
        ds = 0.0
        if session_odom_m is not None:
            cur_odom = float(session_odom_m)
            self.wheel_odom_m = cur_odom
            if self._last_session_odom_m is not None:
                raw_ds = cur_odom - self._last_session_odom_m
                if 0.004 < raw_ds < 1.5:
                    ds = raw_ds
            self._last_session_odom_m = cur_odom

        # Physical LZ110 inverted-pendulum balance hunting on carpet ticks `session_odom_m` by ±1-2cm
        # with zero commanded motion and |v| < 0.16 m/s — ignore balance hunting when uncommanded!
        balance_hunting_only = abs(cmd_vx) < 0.04 and abs(cmd_wz) < 0.04 and abs(velocity_mps) < 0.16
        if balance_hunting_only:
            ds = 0.0

        stationary = ds < 0.004 and abs(velocity_mps) < 0.16 and abs(cmd_vx) < 0.04 and abs(cmd_wz) < 0.04
        self.is_stationary = stationary

        # Also don't project pure in-place pivot wheel ticks (`cmd_vx == 0`, `|cmd_wz| > 0`) as linear forward travel!
        if ds >= 0.004 and (abs(cmd_vx) >= 0.04 or abs(cmd_wz) < 0.04):
            sign = -1.0 if (velocity_mps < -0.04 or (abs(velocity_mps) <= 0.04 and cmd_vx < -0.05)) else 1.0
            signed_ds = ds * sign
            if self.ekf.initialized:
                self.ekf.predict(ds_m=signed_ds, is_stationary=False)
                self.pose_x_m = self.ekf.x_m
                self.pose_y_m = self.ekf.y_m
                self.pose_yaw_deg = self.ekf.yaw_deg
                self.pose_source = self.ekf.last_source
                self.pose_confidence = self.ekf.confidence
            else:
                rad = math.radians(self.pose_yaw_deg)
                self.pose_x_m += signed_ds * math.cos(rad)
                self.pose_y_m += signed_ds * math.sin(rad)
                self.pose_source = "wheel_visual_odom"
                self.pose_confidence = max(0.35, self.pose_confidence - 0.04 * ds)

    def apply_6dof_pnp_localization(
        self,
        vloc: dict[str, Any],
        *,
        is_stationary: bool | None = None,
        force_pose: bool = False,
        capture_ts_mono: float | None = None,
        frame_id: str | None = None,
    ) -> dict[str, Any]:
        """Fuse geometrically verified 6-DoF PnP-RANSAC pose (`DINOv2+DISK+LightGlue`) via SE(2) EKF."""
        if not isinstance(vloc, dict) or not vloc.get("localized"):
            return {"accepted": False, "reason": str((vloc or {}).get("reason") or "not_localized")}

        stat = self.is_stationary if is_stationary is None else bool(is_stationary)
        res = self.ekf.update_pnp(
            x_m=float(vloc["x_m"]),
            y_m=float(vloc["y_m"]),
            yaw_deg=float(vloc["yaw_deg"]),
            z_m=float(vloc.get("z_m", 0.24) or 0.24),
            inliers=int(vloc.get("inliers", 0) or 0),
            reproj_err_px=float(vloc.get("reproj_err_px", 99.0) or 99.0),
            is_stationary=stat,
            force=force_pose,
            capture_ts_mono=capture_ts_mono,
            frame_id=frame_id,
        )
        self.vloc_active = True
        self.last_vloc = {k: v for k, v in vloc.items() if k != "matched_3d_xyz"}
        if not res.get("accepted"):
            return res

        self.pose_x_m = self.ekf.x_m
        self.pose_y_m = self.ekf.y_m
        self.pose_z_m = self.ekf.z_m
        self.pose_yaw_deg = self.ekf.yaw_deg
        self.pose_pitch_deg = float(vloc.get("pitch_deg", self.pose_pitch_deg) or 0.0)
        self.pose_roll_deg = float(vloc.get("roll_deg", self.pose_roll_deg) or 0.0)
        self.pose_source = self.ekf.last_source
        self.pose_confidence = self.ekf.confidence
        self._last_reloc_ts = time.time()
        self.matched_3d_xyz = list(vloc.get("matched_3d_xyz") or [])[:48]
        rm = str(vloc.get("room") or "").strip().lower()
        if rm:
            self.room_type = rm
        self.room_confidence = round(max(float(vloc.get("confidence", 0.8) or 0.8), self.ekf.confidence), 3)
        self.last_reloc = {
            "matched": True,
            "source": "vloc_6dof_pnp",
            "room": self.room_type,
            "x_m": round(self.pose_x_m, 3),
            "y_m": round(self.pose_y_m, 3),
            "z_m": round(self.pose_z_m, 3),
            "heading_deg": round(self.pose_yaw_deg, 1),
            "inliers": int(vloc.get("inliers", 0) or 0),
            "reproj_err_px": float(vloc.get("reproj_err_px", 0.0) or 0.0),
            "similarity": float(vloc.get("best_dino_sim", 0.0) or 0.0),
            "room_margin": 0.35,  # Geometric 2D-3D PnP inliers provide strong room certainty
            "confidence": self.room_confidence,
            "latency_ms": float(vloc.get("latency_ms", 0.0) or 0.0),
            "ts": round(self._last_reloc_ts, 2),
        }
        return res

    def apply_aruco_localization(
        self,
        aruco: dict[str, Any],
        *,
        is_stationary: bool | None = None,
        force_pose: bool = False,
    ) -> dict[str, Any]:
        """Fuse a fast local CPU 6-DoF ArUco tag pose fix into `PoseEKF`."""
        if not isinstance(aruco, dict) or not aruco.get("localized"):
            return {"accepted": False, "reason": str((aruco or {}).get("reason") or "not_localized")}

        stat = self.is_stationary if is_stationary is None else bool(is_stationary)
        res = self.ekf.update_aruco(
            x_m=float(aruco["x_m"]),
            y_m=float(aruco["y_m"]),
            yaw_deg=float(aruco["yaw_deg"]),
            z_m=float(aruco.get("z_m", 0.24) or 0.24),
            sigma_xy_m=float(aruco.get("sigma_xy_m", 0.04) or 0.04),
            sigma_yaw_deg=float(aruco.get("sigma_yaw_deg", 3.0) or 3.0),
            num_tags=int(aruco.get("num_tags", 1) or 1),
            reproj_err_px=float(aruco.get("reproj_err_px", 1.0) or 1.0),
            is_stationary=stat,
            force=force_pose,
        )
        if not res.get("accepted"):
            return res

        self.pose_x_m = self.ekf.x_m
        self.pose_y_m = self.ekf.y_m
        self.pose_z_m = self.ekf.z_m
        self.pose_yaw_deg = self.ekf.yaw_deg
        self.pose_pitch_deg = float(aruco.get("pitch_deg", self.pose_pitch_deg) or 0.0)
        self.pose_roll_deg = float(aruco.get("roll_deg", self.pose_roll_deg) or 0.0)
        self.pose_source = self.ekf.last_source
        self.pose_confidence = self.ekf.confidence
        self._last_reloc_ts = time.time()
        rm = str(aruco.get("room") or "").strip().lower()
        if rm:
            self.room_type = rm
        self.room_confidence = round(max(float(aruco.get("confidence", 0.85) or 0.85), self.ekf.confidence), 3)
        self.last_reloc = {
            "matched": True,
            "source": str(aruco.get("source") or "aruco_6dof"),
            "room": self.room_type,
            "x_m": round(self.pose_x_m, 3),
            "y_m": round(self.pose_y_m, 3),
            "z_m": round(self.pose_z_m, 3),
            "heading_deg": round(self.pose_yaw_deg, 1),
            "tag_ids": list(aruco.get("tag_ids") or []),
            "reproj_err_px": float(aruco.get("reproj_err_px", 0.0) or 0.0),
            "confidence": self.room_confidence,
            "latency_ms": float(aruco.get("latency_ms", 0.0) or 0.0),
            "ts": round(self._last_reloc_ts, 2),
        }
        return res

    def add_visual_odometry(self, *, forward_m: float = 0.0, strafe_m: float = 0.0, dyaw_deg: float = 0.0) -> None:
        """Integrate estimated motion (turns & strides) cleanly into right-handed SE(2) EKF."""
        if self.ekf.initialized:
            self.ekf.predict(ds_m=float(forward_m), strafe_m=float(strafe_m), dyaw_deg=float(dyaw_deg), is_stationary=False)
            self.pose_x_m = self.ekf.x_m
            self.pose_y_m = self.ekf.y_m
            self.pose_yaw_deg = self.ekf.yaw_deg
            self.pose_source = self.ekf.last_source
            self.pose_confidence = self.ekf.confidence
        else:
            self.pose_yaw_deg = _wrap_deg(self.pose_yaw_deg + float(dyaw_deg))
            rad = math.radians(self.pose_yaw_deg)
            if abs(forward_m) > 1e-4 or abs(strafe_m) > 1e-4:
                self.pose_x_m += forward_m * math.cos(rad) - strafe_m * math.sin(rad)
                self.pose_y_m += forward_m * math.sin(rad) + strafe_m * math.cos(rad)
            self.pose_source = "visual_odometry"
        if abs(dyaw_deg) >= 40.0 and self.front_hazard.get("blocked"):
            self.front_hazard = {"blocked": False, "what": "", "escape_side": "left"}

    def front_hazard_is_fresh(self, max_age_s: float = 20.0) -> bool:
        """True if VLM recently saw a close obstacle/cupboard straight ahead on this heading."""
        return bool(
            self.front_hazard.get("blocked")
            and self.last_scan_ts > 0
            and (time.time() - self.last_scan_ts) <= max_age_s
        )

    def find_object(self, query: str) -> dict[str, Any] | None:
        """Fuzzy-match a named object/furniture in the room model (e.g. 'couch', 'tv', 'cupboard')."""
        q = (query or "").strip().lower()
        if not q or not self.objects:
            return None
        if q in self.objects:
            return self.objects[q]
        # Strip articles like "the " / "a "
        for prefix in ("the ", "a ", "my ", "over to ", "to "):
            if q.startswith(prefix):
                q = q[len(prefix) :].strip()
        best: dict[str, Any] | None = None
        best_score = 0.0
        q_tokens = set(q.split())
        for name, obj in self.objects.items():
            if q in name or name in q:
                score = 2.0 + (1.0 / max(1.0, len(name)))
            else:
                overlap = len(q_tokens & set(name.split()))
                score = float(overlap)
            if score > best_score:
                best_score = score
                best = obj
        return best if best_score >= 1.0 else None

    def _room_key(self, room_name: str | None = None) -> str:
        raw = str(room_name or self.room_type or "unknown").strip().lower()
        aliases = {
            "living room": "living_room",
            "living": "living_room",
            "lounge": "living_room",
            "front entry": "front_entry",
            "entry": "front_entry",
            "kitchen": "kitchen",
            "dining nook": "dining_nook",
            "dining": "dining_nook",
            "dining room": "dining_nook",
            "main hallway": "main_hallway",
            "hallway": "main_hallway",
            "bedroom 1": "bedroom_1",
            "study": "bedroom_1",
            "office": "bedroom_1",
            "main bathroom": "main_bathroom",
            "bathroom": "main_bathroom",
            "bedroom corridor": "bedroom_corridor",
            "corridor": "bedroom_corridor",
            "bedroom 2": "bedroom_2",
        }
        if raw in aliases:
            return aliases[raw]
        return re.sub(r"[^a-z0-9]+", "_", raw).strip("_") or "unknown"

    def record_hazard(self, kind: str, detail: str, *, bearing_offset_deg: float = 0.0) -> dict[str, Any]:
        """Log a physical hazard (cupboard collision, carpet lip, stall) into the spatial map."""
        hz = {
            "kind": kind,
            "detail": detail[:120],
            "room": self._room_key(),
            "x_m": round(self.pose_x_m, 2),
            "y_m": round(self.pose_y_m, 2),
            "yaw_deg": round(_wrap_deg(self.pose_yaw_deg + bearing_offset_deg), 1),
            "ts": time.time(),
        }
        self.hazards.append(hz)
        if len(self.hazards) > 40:
            self.hazards = self.hazards[-40:]
        self._save_persisted()
        return hz

    def record_clutter(
        self,
        name: str,
        *,
        kind: str = "other",
        severity: str = "medium",
        blocking: bool = False,
        room: str | None = None,
        approx_dist_m: float = 1.5,
        bearing_x: float = 0.0,
        detail: str = "",
        source: str = "vlm_survey",
        traversability: str = "",
        est_height_cm: float | None = None,
    ) -> dict[str, Any]:
        """Upsert a mess/clutter detection into persistent room-level clutter inventory."""
        now = time.time()
        clean_name = str(name or "").strip().lower()[:70]
        if not clean_name:
            return {}
        rkey = self._room_key(room)
        slug = re.sub(r"[^a-z0-9]+", "_", clean_name).strip("_")
        key = f"{rkey}:{slug}"
        # Also match existing clutter item in same room by substring OR same kind+close proximity
        q_tokens = {t for t in re.split(r"[^a-z0-9]+", clean_name) if len(t) >= 3}
        norm_kind = str(kind or "other").strip().lower()[:24]
        for existing_key, existing_val in self.clutter.items():
            if existing_val.get("room") != rkey or existing_val.get("status") != "active":
                continue
            ex_name = str(existing_val.get("name") or "")
            ex_tokens = {t for t in re.split(r"[^a-z0-9]+", ex_name) if len(t) >= 3}
            if clean_name in ex_name or ex_name in clean_name or (q_tokens and len(q_tokens & ex_tokens) >= 1 and norm_kind == existing_val.get("kind")):
                key = existing_key
                break
            # Collapse repeated generic toy/laundry detections in the same room into the main cluster
            if norm_kind in ("toys", "laundry", "shoes", "bags") and norm_kind == existing_val.get("kind"):
                key = existing_key
                break
        existing = self.clutter.get(key, {})
        trav_info = self.classify_traversability(
            clean_name,
            kind=norm_kind,
            est_height_cm=est_height_cm,
            vlm_hint=traversability,
        )
        world_bearing = _wrap_deg(self.pose_yaw_deg - float(bearing_x) * 39.0)
        rad = math.radians(world_bearing)
        dist = max(0.15, min(8.0, float(approx_dist_m)))
        eff_blocking = bool(
            (blocking or existing.get("blocking", False)) and trav_info["policy"] == "avoid"
        )
        rec = {
            "id": existing.get("id") or f"L{len(self.clutter) + 1}",
            "name": clean_name,
            "kind": str(kind or existing.get("kind") or "other").strip().lower()[:24],
            "room": rkey,
            "severity": str(severity or existing.get("severity") or "medium").strip().lower(),
            "blocking": eff_blocking,
            "traversability": trav_info["policy"],
            "recommended_height": trav_info["recommended_height"],
            "est_height_cm": round(float(est_height_cm), 1) if est_height_cm is not None else existing.get("est_height_cm"),
            "detail": (detail or existing.get("detail") or clean_name)[:180],
            "approx_dist_m": round(dist, 2),
            "bearing_x": round(max(-1.0, min(1.0, float(bearing_x))), 3),
            "est_x_m": round(self.pose_x_m + dist * math.cos(rad), 2),
            "est_y_m": round(self.pose_y_m + dist * math.sin(rad), 2),
            "status": "active",
            "source": source,
            "seen_count": int(existing.get("seen_count", 0)) + 1,
            "first_seen_ts": float(existing.get("first_seen_ts") or now),
            "last_seen_ts": now,
        }
        self.clutter[key] = rec
        # Keep bounded (top 60)
        if len(self.clutter) > 60:
            ranked = sorted(self.clutter.items(), key=lambda kv: (kv[1].get("status") == "active", kv[1].get("last_seen_ts", 0)), reverse=True)
            self.clutter = dict(ranked[:60])
        return rec

    def classify_traversability(
        self,
        item_name: str,
        *,
        kind: str = "other",
        est_height_cm: float | None = None,
        vlm_hint: str = "",
    ) -> dict[str, Any]:
        """Classify whether Beni can drive over, step over tall (`high_clearance`), or must `avoid` an item.

        Learned empirical outcomes always take priority over VLM guesses or static priors!
        """
        q = str(item_name or "").strip().lower()
        k = str(kind or "other").strip().lower()
        hint = str(vlm_hint or "").strip().lower()

        # 1) Check empirical / seeded traversability memory (exact or substring match)
        matched: dict[str, Any] | None = None
        if q in self.traversability:
            matched = self.traversability[q]
        else:
            for tk, tv in self.traversability.items():
                if tk in q or (len(q) >= 4 and q in tk):
                    if matched is None or (tv.get("source") == "learned" and matched.get("source") != "learned"):
                        matched = tv
        if matched is not None and matched.get("source") == "learned":
            return {
                "policy": str(matched.get("policy") or "avoid"),
                "recommended_height": matched.get("recommended_height"),
                "source": "learned",
            }

        # 2) Never drive over fragile electronics, tangling laundry/bathmats, shoes, or tall solid items
        if k in ("electronics", "dishes", "shoes", "bathmat") or any(
            w in q for w in ("laptop", "macbook", "laundry", "jeans", "blanket", "hoodie", "umbrella", "potty", "hamper", "basket", "door", "barn", "bus", "dino", "stegosaurus", "shoe")
        ):
            return {"policy": "avoid", "recommended_height": None, "source": "safety_rule"}

        # 3) Trust explicit VLM traversability hint if valid
        if hint in ("drive_over", "high_clearance", "avoid"):
            rec_h = 0.52 if hint == "drive_over" else (0.92 if hint == "high_clearance" else None)
            return {"policy": hint, "recommended_height": rec_h, "source": "vlm"}

        # 4) Fallback to matched prior or estimated height
        if matched is not None:
            return {
                "policy": str(matched.get("policy") or "avoid"),
                "recommended_height": matched.get("recommended_height"),
                "source": "prior",
            }
        if est_height_cm is not None:
            h_cm = float(est_height_cm)
            if h_cm <= 2.2:
                return {"policy": "drive_over", "recommended_height": 0.52, "source": "height_est"}
            if h_cm <= 7.0:
                return {"policy": "high_clearance", "recommended_height": 0.92, "source": "height_est"}
            return {"policy": "avoid", "recommended_height": None, "source": "height_est"}
        return {"policy": "high_clearance" if k in ("mat", "toys") else "avoid", "recommended_height": 0.92 if k in ("mat", "toys") else None, "source": "default"}

    def record_traversability_outcome(
        self,
        item_name: str,
        *,
        kind: str = "other",
        height_used: float = 0.52,
        outcome: str = "cleared",
        max_tilt_deg: float = 0.0,
    ) -> dict[str, Any]:
        """Update Beni's empirical traversability memory from a real crossing/unstick attempt."""
        now = time.time()
        clean = str(item_name or self.floor_surface or "floor").strip().lower()[:60]
        rec = self.traversability.get(clean)
        if rec is None:
            init = self.classify_traversability(clean, kind=kind)
            rec = {
                "name": clean,
                "kind": str(kind or "other").strip().lower(),
                "policy": init["policy"],
                "recommended_height": init["recommended_height"],
                "est_height_cm": None,
                "clear_normal": 0,
                "clear_high": 0,
                "stuck_count": 0,
                "tilt_count": 0,
                "source": "learned",
                "updated_at": now,
            }
            self.traversability[clean] = rec

        rec["source"] = "learned"
        rec["updated_at"] = now
        high_stance = float(height_used) >= 0.80

        if outcome == "tilted" or float(max_tilt_deg) >= 16.0:
            rec["tilt_count"] = int(rec.get("tilt_count", 0)) + 1
            rec["policy"] = "avoid"
            rec["recommended_height"] = None
        elif outcome == "stalled":
            rec["stuck_count"] = int(rec.get("stuck_count", 0)) + 1
            if high_stance or rec["stuck_count"] >= 2:
                rec["policy"] = "avoid"
                rec["recommended_height"] = None
            else:
                # First low-stance snag -> try standing tall (`high_clearance`) next time!
                rec["policy"] = "high_clearance"
                rec["recommended_height"] = 0.92
        else:  # cleared!
            if high_stance:
                rec["clear_high"] = int(rec.get("clear_high", 0)) + 1
                if rec["tilt_count"] == 0:
                    rec["policy"] = "high_clearance"
                    rec["recommended_height"] = 0.92
            else:
                rec["clear_normal"] = int(rec.get("clear_normal", 0)) + 1
                if rec["tilt_count"] == 0 and rec["stuck_count"] == 0:
                    rec["policy"] = "drive_over"
                    rec["recommended_height"] = 0.52

        # Propagate learned policy to matching active clutter entries
        for c in self.clutter.values():
            if c.get("status") == "active" and (clean in str(c.get("name", "")) or str(c.get("name", "")) in clean):
                c["traversability"] = rec["policy"]
                c["recommended_height"] = rec["recommended_height"]
                c["blocking"] = rec["policy"] == "avoid"

        if len(self.traversability) > 60:
            ranked = sorted(self.traversability.items(), key=lambda kv: (kv[1].get("source") == "learned", kv[1].get("updated_at", 0)), reverse=True)
            self.traversability = dict(ranked[:60])
        self._save_persisted()
        return rec

    def recommended_clearance_for_front(self, max_age_s: float = 25.0) -> dict[str, Any]:
        """Decide normal vs. tall high-clearance (`0.92`) vs. avoid for what is straight ahead."""
        now = time.time()
        rkey = self._room_key()
        high_candidate: dict[str, Any] | None = None
        drive_over_candidate: dict[str, Any] | None = None

        for c in self.clutter.values():
            if c.get("status") != "active" or c.get("room") != rkey:
                continue
            if now - float(c.get("last_seen_ts", 0.0)) > max_age_s:
                continue
            bx = abs(float(c.get("bearing_x", 0.0)))
            dist = float(c.get("approx_dist_m", 9.0))
            if bx > 0.48 or dist > 1.15:
                continue
            pol = str(c.get("traversability") or "avoid")
            if pol == "avoid" and dist <= 0.65:
                return {"action": "avoid", "height": None, "item": str(c.get("name") or "obstacle"), "kind": str(c.get("kind") or "other")}
            if pol == "high_clearance" and dist <= 1.05:
                if high_candidate is None or dist < float(high_candidate.get("approx_dist_m", 9.0)):
                    high_candidate = c
            elif pol == "drive_over" and dist <= 1.05:
                drive_over_candidate = c

        if high_candidate is not None:
            return {
                "action": "high_clearance",
                "height": float(high_candidate.get("recommended_height") or 0.92),
                "item": str(high_candidate.get("name") or "low obstacle"),
                "kind": str(high_candidate.get("kind") or "other"),
            }
        if drive_over_candidate is not None:
            return {
                "action": "drive_over",
                "height": 16.0 / 31.0,
                "item": str(drive_over_candidate.get("name") or "flat item"),
                "kind": str(drive_over_candidate.get("kind") or "other"),
            }
        return {"action": "normal", "height": 16.0 / 31.0, "item": "", "kind": "other"}

    def resolve_clutter(self, clutter_key_or_id: str) -> bool:
        """Mark a clutter item as cleared/resolved."""
        q = str(clutter_key_or_id or "").strip().lower()
        for k, v in self.clutter.items():
            if k.lower() == q or str(v.get("id", "")).lower() == q:
                v["status"] = "cleared"
                v["cleared_ts"] = time.time()
                self._save_persisted()
                return True
        return False

    def record_door_state(
        self,
        label: str,
        state: str,
        *,
        clue: str = "",
        source: str = "vlm_survey",
        door_id: str | None = None,
    ) -> dict[str, Any]:
        """Track dynamic doorway open/closed/obstructed transitions and maintain revisit_queue."""
        now = time.time()
        norm_state = str(state or "unknown").strip().lower()
        if norm_state not in ("open", "closed", "obstructed", "unknown"):
            norm_state = "unknown"
        clean_label = str(label or door_id or "doorway").strip()
        # Ignore open shelving/closet/window recesses that VLMs sometimes emit as "doors"
        lbl_l = clean_label.lower()
        clue_l = clue.lower()
        if not door_id and any(w in lbl_l for w in ("shelf", "shelving", "recess", "closet", "wardrobe", "window", "cabinet", "alcove", "cupboard")):
            return {}
        did = str(door_id or "").strip().lower()
        if not did:
            if "bathroom" in lbl_l or "silver" in clue_l or "shower" in clue_l:
                did = "door_main_bathroom"
            elif "bedroom 1" in lbl_l or "study" in lbl_l or "exercise" in clue_l:
                did = "door_bedroom_1"
            elif "bedroom 2" in lbl_l or "corridor" in lbl_l:
                did = "door_bedroom_2_corridor"
            elif "front" in lbl_l or "entry" in lbl_l or "exterior" in lbl_l or "transom" in clue_l:
                did = "door_front_entry"
            elif "black" in clue_l or "hallway" in lbl_l or "beige" in lbl_l:
                did = "door_closed_north"
            elif "arch" in lbl_l or "kitchen" in lbl_l or "dining" in lbl_l:
                did = "arch_living_dining"
            else:
                # Collapse generic VLM "center/back/rear doorway" labels into a single room-scoped key
                did = f"door_{self._room_key()}_generic"
        portal = self.doors.get(did)
        if portal is None:
            portal = {
                "door_id": did,
                "label": clean_label,
                "connects": [self.room_type],
                "state": norm_state,
                "dynamic": False,
                "revisit_needed": norm_state in ("closed", "obstructed"),
                "history": [],
                "last_seen_ts": now,
            }
            self.doors[did] = portal
        else:
            prev = str(portal.get("state") or "unknown")
            if prev != "unknown" and norm_state != "unknown" and prev != norm_state:
                portal["dynamic"] = True
            portal["state"] = norm_state
            portal["last_seen_ts"] = now
            if norm_state in ("closed", "obstructed"):
                portal["revisit_needed"] = True
        stamp = time.strftime("%H:%M:%S", time.gmtime(now))
        entry = f"{norm_state} ({source} {stamp})" + (f" — {clue[:50]}" if clue else "")
        hist = list(portal.get("history") or [])
        if not hist or not hist[-1].startswith(f"{norm_state} ({source}"):
            hist.append(entry)
        portal["history"] = hist[-12:]
        return portal

    def revisit_queue(self) -> list[dict[str, Any]]:
        """Doors/areas currently blocked or closed that Beni should revisit once opened/cleared."""
        return [
            {
                "door_id": d.get("door_id"),
                "label": d.get("label"),
                "state": d.get("state"),
                "dynamic": bool(d.get("dynamic", False)),
                "connects": d.get("connects") or [],
            }
            for d in self.doors.values()
            if d.get("revisit_needed")
        ]

    def sync_onboard_targets(
        self,
        targets: list[dict[str, Any]],
        *,
        jpeg_bytes: bytes | None = None,
        npc_director: Any = None,
    ) -> None:
        """Keep visible person list fresh between VLM passes and run fast video->person re-ID."""
        now = time.time()
        person_targets = [t for t in (targets or []) if str(t.get("label", "")).lower() == "person"]
        if not person_targets:
            # Prune stale people older than 15s when nobody is visible
            self.people = [p for p in self.people if now - float(p.get("last_seen_ts", 0)) < 15.0]
            return

        # Match onboard targets to existing VLM people by horizontal proximity
        for idx, tg in enumerate(person_targets):
            cx = float(tg.get("cx", 0.5))
            cy = float(tg.get("cy", 0.5))
            w = float(tg.get("w", 0.2))
            h = float(tg.get("h", 0.4))
            bearing_x = max(-1.0, min(1.0, (cx - 0.5) * 2.0))
            dist = float(tg.get("distance_m") or 0.0)
            matched = None
            best_d = 0.28
            for p in self.people:
                pb = p.get("bbox") or [0.5, 0.5, 0.2, 0.4]
                d = abs(float(pb[0]) - cx)
                if d < best_d:
                    best_d = d
                    matched = p
            if matched is not None:
                matched["target_id"] = tg.get("id")
                matched["bbox"] = [round(cx, 3), round(cy, 3), round(w, 3), round(h, 3)]
                matched["bearing_x"] = round(bearing_x, 3)
                if dist > 0:
                    matched["approx_dist_m"] = round(dist, 2)
                matched["locked"] = bool(tg.get("locked", False))
                matched["last_seen_ts"] = now
            else:
                self.people.append(
                    {
                        "person_id": f"person_{tg.get('id', idx + 1)}",
                        "target_id": tg.get("id"),
                        "label": f"Person #{tg.get('id', idx + 1)}",
                        "appearance": "detected person",
                        "posture": "unknown",
                        "bbox": [round(cx, 3), round(cy, 3), round(w, 3), round(h, 3)],
                        "bearing_x": round(bearing_x, 3),
                        "approx_dist_m": round(dist, 2) if dist > 0 else 2.0,
                        "facing_beni": True,
                        "looking_at_beni": False,
                        "mouth_speaking": False,
                        "gesture": "none",
                        "speaking_score": 0.25,
                        "locked": bool(tg.get("locked", False)),
                        "is_active_speaker": False,
                        "last_seen_ts": now,
                    }
                )
        self.people = [p for p in self.people if now - float(p.get("last_seen_ts", 0)) < 20.0][:8]
        if self.person_binder is not None:
            self.person_binder.match_video_targets(
                self.people,
                jpeg_bytes=jpeg_bytes,
                room=self.room_type,
                pose=(self.pose_x_m, self.pose_y_m, self.pose_yaw_deg),
                npc_director=npc_director,
                now=now,
            )

    def set_active_speaker(self, speaker: dict[str, Any] | None) -> None:
        self.active_speaker = speaker
        sid = speaker.get("person_id") if speaker else None
        for p in self.people:
            p["is_active_speaker"] = bool(sid and p.get("person_id") == sid)
        if speaker:
            vsid = str(speaker.get("voice_speaker_id") or "").strip().lower()
            if vsid and vsid not in ("other", "unknown"):
                bearing_x = float(speaker.get("bearing_x", 0.0))
                dist_m = float(speaker.get("approx_dist_m", 2.0))
                # bearing_x in -1..+1 maps roughly to +39 deg (left) .. -39 deg (right)
                rel_deg = -bearing_x * 39.0
                world_rad = math.radians(self.pose_yaw_deg + rel_deg)
                wx = round(self.pose_x_m + dist_m * math.cos(world_rad), 2)
                wy = round(self.pose_y_m + dist_m * math.sin(world_rad), 2)
                self.speaker_locations[vsid] = {
                    "speaker_id": vsid,
                    "speaker_name": str(speaker.get("voice_speaker_name") or vsid.title()),
                    "person_id": str(speaker.get("person_id") or ""),
                    "target_id": speaker.get("target_id"),
                    "appearance": str(speaker.get("appearance") or ""),
                    "bearing_x": round(bearing_x, 3),
                    "approx_dist_m": round(dist_m, 2),
                    "est_x_m": wx,
                    "est_y_m": wy,
                    "matched_by": str(speaker.get("matched_by") or ""),
                    "ts": time.time(),
                }

    # ------------------------------------------------------------------ Vision Scene Understanding

    async def analyze_scene(
        self,
        jpeg_bytes: bytes | None,
        *,
        reason: str = "periodic",
        allow_cloud_fallback: bool = False,
    ) -> dict[str, Any]:
        """Run multimodal vision understanding on an FPV frame to update room, objects & people.

        Uses local MacBook VLM first; NEVER silently falls back to paid cloud OpenAI/Gemini
        unless `allow_cloud_fallback=True` or `config.allow_cloud_vlm_fallback=True`.
        """
        if not jpeg_bytes:
            return {"ok": False, "reason": "no_frame"}
        if self._scan_in_progress:
            return {"ok": False, "reason": "scan_in_progress"}
        self._scan_in_progress = True
        t0 = time.perf_counter()
        try:
            compact = _compress_jpeg(jpeg_bytes, max_width=512, quality=74)
            data: dict[str, Any] | None = None
            backend = ""

            if self._custom_analyzer is not None:
                res = self._custom_analyzer(compact, reason)
                if hasattr(res, "__await__"):
                    res = await res
                if isinstance(res, dict):
                    data = res
                    backend = "custom"

            if data is None and getattr(self.config, "prefer_local_vlm", True) and getattr(self.config, "local_vlm_urls", ()):
                local_res = await self._analyze_local_lan_vlm(compact)
                if local_res is not None:
                    data, backend = local_res

            cloud_ok = bool(allow_cloud_fallback or getattr(self.config, "allow_cloud_vlm_fallback", False))
            if data is None and cloud_ok and self.config.openai_api_key:
                data = await self._analyze_openai(compact)
                if data is not None:
                    backend = f"openai:{self.config.openai_vision_model}"

            if data is None and cloud_ok and self.config.gemini_api_key and not getattr(self, "_gemini_disabled", False):
                data = await self._analyze_gemini(compact)
                if data is not None:
                    backend = f"gemini:{self.config.gemini_vision_model}"

            ms = (time.perf_counter() - t0) * 1000.0
            if data is None:
                return {"ok": False, "reason": "no_vision_backend", "latency_ms": round(ms, 1)}

            self._ingest_scene_data(data, backend=backend, latency_ms=ms, reason=reason, jpeg_bytes=compact)
            return {
                "ok": True,
                "backend": backend,
                "reason": reason,
                "latency_ms": round(ms, 1),
                "room_type": self.room_type,
                "scene_summary": self.scene_summary,
                "objects_count": len(self.objects),
                "clutter_count": sum(1 for c in self.clutter.values() if c.get("status") == "active"),
                "doors_count": len(self.doors),
                "people_count": len(self.people),
            }
        finally:
            self._scan_in_progress = False

    def _home_room_signatures_hint(self) -> str:
        """House-specific visual room clues so the local VLM never confuses the living room with a bedroom.

        They describe YOUR home, so they live in the data dir (`room_signatures.txt`: one line per room, e.g.
        "- living room: dark carpet, grey sofa, wall TV"), never in the code. No file = no hint.
        """
        if not self.rooms:
            return ""
        path = self._store_file.with_name(ROOM_SIGNATURES_FILENAME)
        try:
            text = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
        except OSError:
            text = ""
        if not text:
            return ""
        return "\n\nHome room visual signatures (use these to choose `room_type` accurately):\n" + text

    def _scene_prompt_and_ref(self) -> tuple[str, bytes | None]:
        base = _SCENE_PROMPT + self._home_room_signatures_hint()
        if self.person_binder is None:
            return base, None
        roster = self.person_binder.prompt_roster_text()
        ref_sheet = self.person_binder.build_reference_contact_sheet()
        extra = f"\n\n{roster}"
        if ref_sheet is not None:
            extra += "\nImage 1 is the labeled household reference portrait strip; Image 2 is Beni's live FPV camera frame."
        return base + extra, ref_sheet

    async def _analyze_local_lan_vlm(self, jpeg_bytes: bytes) -> tuple[dict[str, Any], str] | None:
        """Try local LAN MLX VLM (MacBook Pro M5 Pro) first — zero cloud latency/cost when on LAN."""
        urls = getattr(self.config, "local_vlm_urls", ()) or ()
        if not urls:
            return None
        prompt_text, ref_sheet = self._scene_prompt_and_ref()
        compact_prompt = (
            prompt_text
            + "\nKeep JSON brief (max 4 objects, 3 clutter items, 2 doors) and close all brackets cleanly."
        )
        payload: dict[str, Any] = {
            "prompt": compact_prompt,
            "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
            "max_tokens": 850,
            "temperature": 0.1,
        }
        if ref_sheet is not None:
            payload["ref_image_b64"] = base64.b64encode(ref_sheet).decode("ascii")
        now_m = time.monotonic()
        for base_url in urls:
            base = str(base_url).rstrip("/")
            if now_m < self._local_vlm_backoff_until.get(base, 0.0):
                continue
            try:
                resp = await self._client().post(
                    f"{base}/v1/vision/analyze",
                    json=payload,
                    timeout=httpx.Timeout(18.0, connect=0.8),
                )
                if resp.status_code != 200:
                    self._local_vlm_backoff_until[base] = time.monotonic() + 25.0
                    logger.debug("Local LAN VLM %s HTTP %s: %s", base, resp.status_code, resp.text[:160])
                    continue
                body = resp.json()
                parsed = _extract_json(str(body.get("text") or ""))
                if parsed is not None:
                    model_name = str(body.get("model") or "gemma-4-e2b-it-4bit")
                    return parsed, f"local_lan:{model_name}"
                logger.debug("Local LAN VLM %s returned non-JSON/truncated text (len=%d)", base, len(str(body.get("text") or "")))
                # Do not retry Tailscale alias of the same MacBook if LAN HTTP 200 returned malformed JSON
                break
            except Exception as exc:
                self._local_vlm_backoff_until[base] = time.monotonic() + 25.0
                logger.debug("Local LAN VLM %s unreachable: %s", base, exc)
        return None

    async def _analyze_gemini(self, jpeg_bytes: bytes) -> dict[str, Any] | None:
        model = self.config.gemini_vision_model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        prompt_text, ref_sheet = self._scene_prompt_and_ref()
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        parts: list[dict[str, Any]] = [{"text": prompt_text}]
        if ref_sheet is not None:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(ref_sheet).decode("ascii")}})
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "maxOutputTokens": 650,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        try:
            resp = await self._client().post(url, params={"key": self.config.gemini_api_key}, json=payload)
            if resp.status_code != 200:
                if resp.status_code in (401, 402, 403):
                    self._gemini_disabled = True
                logger.warning("Gemini vision HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            out_parts = resp.json()["candidates"][0]["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in out_parts if isinstance(p, dict))
            return _extract_json(text)
        except Exception as exc:
            logger.warning("Gemini vision error: %s", exc)
            return None

    async def _analyze_openai(self, jpeg_bytes: bytes) -> dict[str, Any] | None:
        prompt_text, ref_sheet = self._scene_prompt_and_ref()
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        model = self.config.openai_vision_model or "gpt-5.4-mini"
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if ref_sheet is not None:
            rb64 = base64.b64encode(ref_sheet).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{rb64}", "detail": "low"}})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}})
        payload: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": 1000,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        }
        if model.startswith("gpt-5"):
            payload["reasoning_effort"] = "none"
        else:
            payload["temperature"] = 0.1
        try:
            resp = await self._client().post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                json=payload,
            )
            if resp.status_code != 200:
                logger.warning("OpenAI vision HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            out_content = resp.json()["choices"][0]["message"].get("content", "")
            return _extract_json(out_content)
        except Exception as exc:
            logger.warning("OpenAI vision error: %s", exc)
            return None

    def _ingest_scene_data(
        self,
        data: dict[str, Any],
        *,
        backend: str,
        latency_ms: float,
        reason: str = "periodic",
        jpeg_bytes: bytes | None = None,
    ) -> None:
        now = time.time()
        self.last_scan_ts = now
        self.last_scan_backend = backend
        self.last_scan_ms = latency_ms
        self.last_scan_reason = reason
        self.survey_count += 1

        if data.get("room_type") and str(data["room_type"]).lower() != "unknown":
            vlm_room = str(data["room_type"]).strip()[:40].lower()
            self.vlm_room_hint = vlm_room
            # Protect a fresh high-confidence 6-DoF PnP VLoc room anchor from noisy VLM misclassifications
            reloc_strong = (
                isinstance(self.last_reloc, dict)
                and bool(self.last_reloc.get("localized") or self.last_reloc.get("matched"))
                and (now - self._last_reloc_ts) < 90.0
                and (
                    int(self.last_reloc.get("inliers", 0) or 0) >= 30
                    or float(self.last_reloc.get("similarity", 0.0) or 0.0) >= 0.76
                )
            )
            prev_room = self.room_type
            if not reloc_strong or self._room_key(vlm_room) == self._room_key(prev_room):
                self.room_type = vlm_room
                if self._room_key(vlm_room) == self._room_key(prev_room):
                    self.room_confidence = round(max(self.room_confidence, 0.85), 3)
            else:
                logger.debug(
                    "Kept high-confidence VisualReloc room %r over disagreeing VLM room_type %r",
                    self.room_type,
                    vlm_room,
                )
        if data.get("floor_surface"):
            self.floor_surface = str(data["floor_surface"]).strip()[:60]
        if data.get("scene_summary"):
            self.scene_summary = str(data["scene_summary"]).strip()[:200]

        fh = data.get("front_hazard")
        if isinstance(fh, dict):
            self.front_hazard = {
                "blocked": bool(fh.get("blocked", False)),
                "what": str(fh.get("what", "")).strip()[:60],
                "escape_side": str(fh.get("escape_side", "left")).strip().lower(),
            }

        rkey = self._room_key()
        rm = self.rooms.setdefault(
            rkey,
            {
                "id": rkey,
                "name": self.room_type.title(),
                "coverage": "entered",
                "floor": self.floor_surface,
                "furniture": [],
                "clutter_notes": [],
                "last_surveyed_ts": now,
                "survey_count": 0,
            },
        )
        rm["last_surveyed_ts"] = now
        rm["survey_count"] = int(rm.get("survey_count", 0)) + 1
        if self.floor_surface:
            rm["floor"] = self.floor_surface

        # Merge furniture & fixture objects into persistent spatial memory
        raw_objects = data.get("objects") or []
        furn_list: list[str] = list(rm.get("furniture") or [])
        furn_lower = {f.lower() for f in furn_list}
        for obj in raw_objects:
            if not isinstance(obj, dict):
                continue
            name = str(obj.get("name", "")).strip().lower()
            if not name:
                continue
            bx = max(-1.0, min(1.0, float(obj.get("bearing_x", 0.0))))
            dist = max(0.15, min(10.0, float(obj.get("approx_dist_m", 2.0))))
            world_bearing = _wrap_deg(self.pose_yaw_deg - bx * 39.0)
            rad = math.radians(world_bearing)
            est_x = self.pose_x_m + dist * math.cos(rad)
            est_y = self.pose_y_m + dist * math.sin(rad)
            bbox = obj.get("bbox")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = [round(0.5 + bx * 0.4, 3), 0.55, 0.22, 0.28]
            cat = str(obj.get("category", "object")).strip().lower()
            existing = self.objects.get(name, {})
            self.objects[name] = {
                "name": name,
                "category": cat,
                "room": rkey,
                "bearing_x": round(bx, 3),
                "world_bearing_deg": round(world_bearing, 1),
                "approx_dist_m": round(dist, 2),
                "est_x_m": round(est_x, 2),
                "est_y_m": round(est_y, 2),
                "bbox": [round(float(v), 3) for v in bbox[:4]],
                "hazard": bool(obj.get("hazard", False)),
                "last_seen_ts": now,
                "seen_count": int(existing.get("seen_count", 0)) + 1,
            }
            if cat in ("furniture", "cupboard", "appliance", "rug") and name not in furn_lower:
                furn_list.append(name)
                furn_lower.add(name)
        rm["furniture"] = furn_list[:24]

        # Keep top 40 most recently seen objects across house
        if len(self.objects) > 40:
            ranked = sorted(self.objects.items(), key=lambda kv: kv[1].get("last_seen_ts", 0), reverse=True)
            self.objects = dict(ranked[:40])

        # Ingest mess / clutter detections
        for cl in data.get("clutter") or []:
            if not isinstance(cl, dict):
                continue
            cname = str(cl.get("name", "")).strip()
            if not cname:
                continue
            cdist = float(cl.get("approx_dist_m", 1.5))
            cbx = float(cl.get("bearing_x", 0.0))
            cblock = bool(cl.get("blocking", False))
            est_h = cl.get("est_height_cm")
            try:
                est_h_val = float(est_h) if est_h is not None else None
            except (TypeError, ValueError):
                est_h_val = None
            self.record_clutter(
                cname,
                kind=str(cl.get("kind") or "other"),
                severity=str(cl.get("severity") or "medium"),
                blocking=cblock,
                room=rkey,
                approx_dist_m=cdist,
                bearing_x=cbx,
                detail=str(cl.get("location_hint") or cname),
                source=f"vlm:{reason}",
                traversability=str(cl.get("traversability") or ""),
                est_height_cm=est_h_val,
            )

        # Ingest dynamic doorway states
        for dr in data.get("doors") or []:
            if not isinstance(dr, dict):
                continue
            dlabel = str(dr.get("label") or "").strip()
            dstate = str(dr.get("state") or "unknown").strip().lower()
            if dlabel or dstate != "unknown":
                self.record_door_state(
                    dlabel or "doorway",
                    dstate,
                    clue=str(dr.get("clue") or ""),
                    source=f"vlm:{reason}",
                )

        # Update live visible people (preserving any matched onboard target_id)
        prev_people = list(self.people)
        new_people: list[dict[str, Any]] = []
        for idx, p in enumerate(data.get("people") or []):
            if not isinstance(p, dict):
                continue
            bx = max(-1.0, min(1.0, float(p.get("bearing_x", 0.0))))
            dist = max(0.3, min(10.0, float(p.get("approx_dist_m", 2.0))))
            bbox = p.get("bbox")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = [round(0.5 + bx * 0.4, 3), 0.45, 0.22, 0.52]
            cx = float(bbox[0])
            facing = bool(p.get("facing_beni", False))
            looking = bool(p.get("looking_at_beni", facing))
            speaking = bool(p.get("mouth_speaking", False))
            gesture = str(p.get("gesture", "none")).strip().lower()
            score = (
                (0.25 if facing else 0.0)
                + (0.20 if looking else 0.0)
                + (0.25 if speaking else 0.0)
                + (0.22 if gesture not in ("", "none") else 0.0)
                + max(0.0, 0.12 * (1.0 - min(dist, 4.0) / 4.0))
            )
            # Carry forward onboard target_id if horizontally close
            tid = None
            locked = False
            for old in prev_people:
                ob = old.get("bbox") or [0.5, 0.5, 0.2, 0.4]
                if abs(float(ob[0]) - cx) < 0.22:
                    tid = old.get("target_id")
                    locked = bool(old.get("locked", False))
                    break
            new_people.append(
                {
                    "person_id": str(p.get("label") or f"person_{idx + 1}"),
                    "matched_person_id": str(p.get("matched_person_id") or "").strip().lower(),
                    "match_confidence": float(p.get("match_confidence") or 0.0),
                    "age_group": str(p.get("age_group") or "").strip().lower(),
                    "target_id": tid,
                    "label": str(p.get("label") or f"Person {idx + 1}"),
                    "appearance": str(p.get("appearance") or "person").strip()[:80],
                    "posture": str(p.get("posture") or "unknown").strip().lower(),
                    "activity": str(p.get("activity") or "").strip()[:80],
                    "bbox": [round(float(v), 3) for v in bbox[:4]],
                    "bearing_x": round(bx, 3),
                    "approx_dist_m": round(dist, 2),
                    "facing_beni": facing,
                    "looking_at_beni": looking,
                    "mouth_speaking": speaking,
                    "gesture": gesture,
                    "speaking_score": round(min(1.0, score), 3),
                    "locked": locked,
                    "is_active_speaker": False,
                    "last_seen_ts": now,
                }
            )
        if self.person_binder is not None and new_people:
            self.person_binder.reconcile_vlm_people(
                new_people,
                jpeg_bytes=jpeg_bytes,
                room=self.room_type,
                pose=(self.pose_x_m, self.pose_y_m, self.pose_yaw_deg),
                now=now,
            )
        # Push semantic activity, posture, and confirmed visibility into NPC Game-AI Blackboard
        if self.npc_director is not None and new_people:
            from beni_droid.household import canonical_person_id

            for p in new_people:
                kid = canonical_person_id(p.get("known_identity") or p.get("matched_person_id"))
                if not kid:
                    continue
                bx = float(p.get("bearing_x", 0.0) or 0.0)
                dist = float(p.get("approx_dist_m", 2.0) or 2.0)
                wb = _wrap_deg(self.pose_yaw_deg - bx * 34.0)
                rad = math.radians(wb)
                self.npc_director.blackboard.update_person_belief(
                    kid,
                    display_name=str(p.get("display_name") or kid.title()),
                    room=self.room_type,
                    x_m=self.pose_x_m + dist * math.cos(rad),
                    y_m=self.pose_y_m + dist * math.sin(rad),
                    bearing_x=bx,
                    world_bearing_deg=wb,
                    approx_dist_m=dist,
                    target_id=p.get("target_id"),
                    confidence=max(0.70, float(p.get("match_confidence") or 0.80)),
                    source=str(p.get("match_source") or "vlm_scan"),
                    activity=str(p.get("activity") or ""),
                    posture=str(p.get("posture") or ""),
                    belief_state="VISIBLE",
                    now=now,
                )
        self.people = new_people
        self._save_persisted()

    # ------------------------------------------------------------------ summaries

    def summary_for_llm(self) -> dict[str, Any]:
        """Compact room/object/clutter/door/people/hazard context injected into DroidBrain."""
        recent_objs = sorted(
            self.objects.values(), key=lambda o: float(o.get("last_seen_ts", 0)), reverse=True
        )[:8]
        active_clutter = sorted(
            (c for c in self.clutter.values() if c.get("status") == "active"),
            key=lambda c: (bool(c.get("blocking")), float(c.get("last_seen_ts", 0))),
            reverse=True,
        )[:6]
        return {
            "room": self.room_type,
            "floor": self.floor_surface,
            "scene": self.scene_summary[:110],
            "dimensions_m": self.scan_meta.get("room_dimensions_m"),
            "front_hazard": self.front_hazard if self.front_hazard.get("blocked") else None,
            "objects": [f"{o['name']}({o['approx_dist_m']}m)" for o in recent_objs],
            "clutter": [
                f"{c['name']}@{c.get('room','?')}" + (" [BLOCKING]" if c.get("blocking") else "")
                for c in active_clutter
            ],
            "doors": {
                d.get("label", k): d.get("state", "unknown")
                for k, d in list(self.doors.items())[:6]
            },
            "people": [
                {
                    "id": p.get("person_id"),
                    "name": p.get("display_name") or p.get("label"),
                    "known_identity": p.get("known_identity") or "",
                    "match_source": p.get("match_source") or "",
                    "desc": p.get("appearance"),
                    "dist_m": p.get("approx_dist_m"),
                    "facing": p.get("facing_beni"),
                    "speaker": p.get("is_active_speaker"),
                }
                for p in self.people[:4]
            ],
            "recent_hazards": [h["kind"] + ":" + h["detail"][:30] for h in self.hazards[-3:]],
        }

    def localization_summary(self) -> dict[str, Any]:
        """Unified room + pose + wheel-odom + visual-reloc summary for `/api/localization`."""
        rkey = self._room_key()
        nearby_objs = [
            {
                "name": o["name"],
                "approx_dist_m": o.get("approx_dist_m"),
                "bearing_x": o.get("bearing_x"),
            }
            for o in sorted(
                (o for o in self.objects.values() if o.get("room") == rkey),
                key=lambda o: float(o.get("last_seen_ts", 0.0)),
                reverse=True,
            )[:6]
        ]
        return {
            "room": self.room_type,
            "room_key": rkey,
            "room_confidence": round(self.room_confidence, 3),
            "vlm_room_hint": self.vlm_room_hint,
            "floor_surface": self.floor_surface,
            "vloc_active": self.vloc_active,
            "is_stationary": self.is_stationary,
            "pose": {
                "x_m": round(self.pose_x_m, 3),
                "y_m": round(self.pose_y_m, 3),
                "z_m": round(self.pose_z_m, 3),
                "yaw_deg": round(self.pose_yaw_deg, 1),
                "pitch_deg": round(self.pose_pitch_deg, 1),
                "roll_deg": round(self.pose_roll_deg, 1),
                "source": self.pose_source,
                "confidence": round(self.pose_confidence, 3),
            },
            "ekf": self.ekf.snapshot(),
            "wheel_odom_m": round(self.wheel_odom_m, 3),
            "last_reloc": self.last_reloc,
            "last_vloc": self.last_vloc,
            "matched_3d_xyz": list(self.matched_3d_xyz[:48]),
            "last_reloc_age_s": round(time.time() - self._last_reloc_ts, 1) if self._last_reloc_ts > 0 else None,
            "nearby_landmarks": nearby_objs,
        }

    def snapshot(self) -> dict[str, Any]:
        """Full JSON state for `/api/world`, `/api/survey`, and the `/live` + `/floorplan` UIs."""
        objs = sorted(self.objects.values(), key=lambda o: float(o.get("last_seen_ts", 0)), reverse=True)
        clutter_items = sorted(
            self.clutter.values(),
            key=lambda c: (c.get("status") == "active", bool(c.get("blocking")), float(c.get("last_seen_ts", 0))),
            reverse=True,
        )
        return {
            "room_type": self.room_type,
            "room_confidence": round(self.room_confidence, 3),
            "vlm_room_hint": self.vlm_room_hint,
            "floor_surface": self.floor_surface,
            "scene_summary": self.scene_summary,
            "front_hazard": self.front_hazard,
            "pose": {
                "x_m": round(self.pose_x_m, 2),
                "y_m": round(self.pose_y_m, 2),
                "yaw_deg": round(self.pose_yaw_deg, 1),
                "source": self.pose_source,
                "confidence": round(self.pose_confidence, 3),
                "wheel_odom_m": round(self.wheel_odom_m, 3),
            },
            "scan_3d": self.scan_meta,
            "objects": objs[:30],
            "clutter": clutter_items[:40],
            "traversability": dict(self.traversability),
            "active_clutter_count": sum(1 for c in self.clutter.values() if c.get("status") == "active"),
            "doors": dict(self.doors),
            "revisit_queue": self.revisit_queue(),
            "rooms": dict(self.rooms),
            "people": list(self.people),
            "active_speaker": self.active_speaker,
            "speaker_locations": dict(self.speaker_locations),
            "hazards": list(self.hazards[-15:]),
            "survey_count": self.survey_count,
            "last_reloc": self.last_reloc,
            "last_scan_ts": self.last_scan_ts,
            "last_scan_reason": self.last_scan_reason,
            "last_scan_backend": self.last_scan_backend,
            "last_scan_ms": round(self.last_scan_ms, 1),
        }
