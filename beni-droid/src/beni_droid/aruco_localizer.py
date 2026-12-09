"""Fast Local CPU 6-DoF ArUco Tag Localizer & Auto-Mapper (`DICT_4X4_50`).

Designed to work seamlessly with the calibrated printed tag catalog in
`dock-design/aruco/aruco_tag_catalog.json` (18 tags, IDs 00–17 across
80 mm, 60 mm, 40 mm, and 25 mm) and Beni's right-handed Frame-A `PoseEKF`:

  - `+X_w` = East, `+Y_w` = North, `+Z_w` = Up (floor = 0.0 m)
  - `yaw_deg = atan2(fwd_y, fwd_x)` CCW positive (`0° = East`, `+90° = North`)
  - Runs in < 3 ms on a desktop-class CPU at full `960x720` resolution.
  - Zero manual measuring: when Beni sees a new catalog tag while `PoseEKF`
    has a trusted pose (from DISK/LightGlue VLoc or another mapped ArUco tag),
    it averages the tag's Frame-A 6-DoF pose `T_wt` and persists it atomically
    to `data/aruco_tags.json`.
  - Uses `SOLVEPNP_IPPE_SQUARE` + EKF prior disambiguation for single tags
    (eliminating planar yaw-reflection flips) and joint `SOLVEPNP_SQPNP` across
    all `4*N` corners when 2+ known tags are visible (e.g. dock pair ID 4 + 5).
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - optional fallback if cv2 missing
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Calibrated physical Beni (LZ110) full-resolution intrinsics (`960x720` SIMPLE_RADIAL)
# Matches `vloc_builder.py` (`BASE_F_960 = 478.22`, `WORK_K1 = 0.0052`).
BASE_W = 960.0
BASE_H = 720.0
BASE_F_960 = 478.22
BASE_K1 = 0.0052

# Embedded fallback copy of `dock-design/aruco/aruco_tag_catalog.json` (IDs 00–17)
DEFAULT_TAG_CATALOG: dict[int, dict[str, Any]] = {
    0: {"id": 0, "size_m": 0.080, "size_mm": 80.0, "role": "primary_room_or_dock", "sheet": 1},
    1: {"id": 1, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 1},
    2: {"id": 2, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 1},
    3: {"id": 3, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 1},
    4: {"id": 4, "size_m": 0.040, "size_mm": 40.0, "role": "dock_pair_left", "sheet": 1},
    5: {"id": 5, "size_m": 0.040, "size_mm": 40.0, "role": "dock_pair_right", "sheet": 1},
    6: {"id": 6, "size_m": 0.040, "size_mm": 40.0, "role": "doorway_jamb", "sheet": 1},
    7: {"id": 7, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 2},
    8: {"id": 8, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 2},
    9: {"id": 9, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 2},
    10: {"id": 10, "size_m": 0.060, "size_mm": 60.0, "role": "room_baseboard", "sheet": 2},
    11: {"id": 11, "size_m": 0.040, "size_mm": 40.0, "role": "doorway_or_dock", "sheet": 2},
    12: {"id": 12, "size_m": 0.040, "size_mm": 40.0, "role": "doorway_or_dock", "sheet": 2},
    13: {"id": 13, "size_m": 0.040, "size_mm": 40.0, "role": "doorway_or_dock", "sheet": 2},
    14: {"id": 14, "size_m": 0.025, "size_mm": 25.0, "role": "dock_lip_micro", "sheet": 2},
    15: {"id": 15, "size_m": 0.025, "size_mm": 25.0, "role": "dock_lip_micro", "sheet": 2},
    16: {"id": 16, "size_m": 0.025, "size_mm": 25.0, "role": "dock_lip_micro", "sheet": 2},
    17: {"id": 17, "size_m": 0.025, "size_mm": 25.0, "role": "dock_lip_micro", "sheet": 2},
}


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(_wrap_deg(a - b))


def _orthonormalize_rotation(R: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation matrix in SO(3)."""
    U, _, Vt = np.linalg.svd(R)
    R_orth = U @ Vt
    if np.linalg.det(R_orth) < 0:
        U[:, -1] *= -1.0
        R_orth = U @ Vt
    return R_orth.astype(np.float64)


def camera_pose_to_se3(
    x_m: float,
    y_m: float,
    yaw_deg: float,
    z_m: float = 0.24,
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Frame-A robot camera pose to OpenCV camera-to-world `(R_wc, t_wc)`.

    OpenCV camera axes in Frame A (`+X=East, +Y=North, +Z=Up`):
      - `+Z_c` (forward) = `[cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), sin(pitch)]`
      - `+X_c` (right)   = `[sin(yaw), -cos(yaw), 0]`
      - `+Y_c` (down)    = `Z_c x X_c` -> `[cos(yaw)*sin(pitch), sin(yaw)*sin(pitch), -cos(pitch)]`
    """
    psi = math.radians(float(yaw_deg))
    th = math.radians(float(pitch_deg))
    c_p, s_p = math.cos(psi), math.sin(psi)
    c_t, s_t = math.cos(th), math.sin(th)
    x_c = np.array([s_p, -c_p, 0.0], dtype=np.float64)
    z_c = np.array([c_p * c_t, s_p * c_t, s_t], dtype=np.float64)
    y_c = np.cross(z_c, x_c)
    y_c = y_c / max(1e-9, float(np.linalg.norm(y_c)))
    R_wc = np.column_stack([x_c, y_c, z_c])
    t_wc = np.array([float(x_m), float(y_m), float(z_m)], dtype=np.float64)
    return R_wc, t_wc


def se3_to_camera_pose(R_wc: np.ndarray, t_wc: np.ndarray) -> dict[str, float]:
    """Extract Frame-A `(x_m, y_m, z_m, yaw_deg, pitch_deg, roll_deg)` from `(R_wc, t_wc)`."""
    fwd = R_wc[:, 2]
    right = R_wc[:, 0]
    up = -R_wc[:, 1]
    yaw_deg = _wrap_deg(math.degrees(math.atan2(float(fwd[1]), float(fwd[0]))))
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[2])))))
    roll_deg = math.degrees(math.atan2(float(right[2]), max(1e-6, float(up[2]))))
    return {
        "x_m": float(t_wc[0]),
        "y_m": float(t_wc[1]),
        "z_m": float(t_wc[2]),
        "yaw_deg": float(yaw_deg),
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "up_z": float(up[2]),
    }


def tag_pose_from_wall(
    x_m: float,
    y_m: float,
    z_m: float,
    normal_yaw_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(R_wt, t_wt)` for a vertically mounted tag facing along `normal_yaw_deg` in Frame A.

    Tag local frame `T` (matching `SOLVEPNP_IPPE_SQUARE` corners):
      - `+X_t` = right across the tag face (when looking at the tag from the front? Wait:
        in OpenCV standard corners `[(-s/2, +s/2, 0), (+s/2, +s/2, 0), (+s/2, -s/2, 0), (-s/2, -s/2, 0)]`:
        when camera faces the tag head-on along `-Z_t`, camera `+X_c` (right) aligns with `+X_t`,
        camera `+Y_c` (down) aligns with `-Y_t`, and camera `+Z_c` (into tag) aligns with `-Z_t`.
        Therefore `+Z_t` points OUT of the tag face toward the camera, `+Y_t` points UP (`+Z_w`),
        and `+X_t = Y_t x Z_t`!)
    """
    phi = math.radians(float(normal_yaw_deg))
    z_t = np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float64)  # outward normal
    y_t = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # tag top points Up (+Z_w)
    x_t = np.cross(y_t, z_t)  # right-handed: X_t x Y_t = Z_t
    x_t = x_t / max(1e-9, float(np.linalg.norm(x_t)))
    R_wt = np.column_stack([x_t, y_t, z_t])
    t_wt = np.array([float(x_m), float(y_m), float(z_m)], dtype=np.float64)
    return R_wt, t_wt


def tag_object_points(size_m: float) -> np.ndarray:
    """Standard OpenCV `SOLVEPNP_IPPE_SQUARE` 4 corners (TL, TR, BR, BL) in tag frame."""
    h = 0.5 * float(size_m)
    return np.array(
        [
            [-h, h, 0.0],
            [h, h, 0.0],
            [h, -h, 0.0],
            [-h, -h, 0.0],
        ],
        dtype=np.float64,
    )


def camera_intrinsics_for_size(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(K, dist_coeffs)` scaled from calibrated `960x720` Beni intrinsics."""
    sx = float(width) / BASE_W
    sy = float(height) / BASE_H
    fx = BASE_F_960 * sx
    fy = BASE_F_960 * sy
    cx = 0.5 * float(width)
    cy = 0.5 * float(height)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([BASE_K1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return K, dist


@dataclass
class TagDetection:
    tag_id: int
    size_m: float
    role: str
    corners_px: np.ndarray  # (4, 2) float64
    width_px: float
    known: bool
    candidates: list[tuple[np.ndarray, np.ndarray, float]]  # [(R_ct, t_ct, reproj_err_px), ...]


class ArucoLocalizer:
    """Local CPU 6-DoF ArUco tag detector, EKF localizer, and auto-mapper (`DICT_4X4_50`)."""

    def __init__(
        self,
        *,
        map_path: Path | str | None = None,
        catalog_path: Path | str | None = None,
        min_detect_px: float = 18.0,
        min_automap_px: float = 24.0,
        max_detect_dist_m: float = 3.2,
        max_automap_dist_m: float = 2.6,
    ) -> None:
        self._lock = threading.RLock()
        self.min_detect_px = float(min_detect_px)
        self.min_automap_px = float(min_automap_px)
        self.max_detect_dist_m = float(max_detect_dist_m)
        self.max_automap_dist_m = float(max_automap_dist_m)

        pkg_root = Path(__file__).resolve().parents[2]
        repo_root = pkg_root.parent
        self.map_path = Path(map_path) if map_path is not None else (pkg_root / "data" / "aruco_tags.json")
        self.captures_dir = self.map_path.parent / "aruco_captures"
        self.catalog_path = self._resolve_catalog_path(catalog_path, pkg_root, repo_root)

        self.dictionary_name = "DICT_4X4_50"
        self.catalog: dict[int, dict[str, Any]] = self._load_catalog()
        self.mapped_tags: dict[int, dict[str, Any]] = {}

        # Runtime telemetry / diagnostics
        self.frames_processed: int = 0
        self.total_detections: int = 0
        self.total_localizations: int = 0
        self.total_automap_updates: int = 0
        self.last_latency_ms: float = 0.0
        self.last_seen_ids: list[int] = []
        self.last_seen_ts: float = 0.0
        self.seen_tags: dict[int, dict[str, Any]] = {}
        self.last_fix: dict[str, Any] | None = None

        self._detector: Any = None
        if cv2 is not None and hasattr(cv2, "aruco"):
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.cornerRefinementWinSize = 5
            params.cornerRefinementMaxIterations = 30
            params.cornerRefinementMinAccuracy = 0.05
            params.minMarkerPerimeterRate = 0.022
            params.polygonalApproxAccuracyRate = 0.035
            # Reject low-contrast dark-carpet false positives (DICT_4X4_50 has small Hamming distance)
            params.minOtsuStdDev = 10.0
            params.errorCorrectionRate = 0.25
            params.maxErroneousBitsInBorderRate = 0.20
            params.perspectiveRemoveIgnoredMarginPerCell = 0.20
            self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        else:
            logger.warning("OpenCV cv2.aruco unavailable — ArUco localizer running in disabled mode")

        self._load_map()

    @property
    def available(self) -> bool:
        return self._detector is not None

    @staticmethod
    def _resolve_catalog_path(
        explicit: Path | str | None,
        pkg_root: Path,
        repo_root: Path,
    ) -> Path | None:
        if explicit is not None:
            p = Path(explicit)
            return p if p.is_file() else None
        candidates = [
            repo_root / "dock-design" / "aruco" / "aruco_tag_catalog.json",
            pkg_root / "data" / "aruco_tag_catalog.json",
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    def _load_catalog(self) -> dict[int, dict[str, Any]]:
        cat = {k: dict(v) for k, v in DEFAULT_TAG_CATALOG.items()}
        if self.catalog_path is not None and self.catalog_path.is_file():
            try:
                raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
                self.dictionary_name = str(raw.get("dictionary") or "DICT_4X4_50")
                for k, info in (raw.get("tags") or {}).items():
                    tid = int(info.get("id", k))
                    size_m = float(info.get("size_m") or (float(info.get("size_mm", 60.0)) / 1000.0))
                    cat[tid] = {
                        "id": tid,
                        "size_m": size_m,
                        "size_mm": round(size_m * 1000.0, 1),
                        "role": str(info.get("role") or "room_landmark"),
                        "sheet": int(info.get("sheet", 1)),
                    }
            except Exception as exc:
                logger.warning("Failed to read ArUco catalog %s (%s); using built-in defaults", self.catalog_path, exc)
        return cat

    def _load_map(self) -> None:
        if not self.map_path.is_file():
            return
        try:
            raw = json.loads(self.map_path.read_text(encoding="utf-8"))
            loaded: dict[int, dict[str, Any]] = {}
            for k, entry in (raw.get("tags") or {}).items():
                tid = int(entry.get("id", k))
                R_raw = entry.get("R_wt")
                if isinstance(R_raw, list) and len(R_raw) == 3:
                    R_wt = _orthonormalize_rotation(np.array(R_raw, dtype=np.float64))
                else:
                    R_wt, _ = tag_pose_from_wall(
                        float(entry.get("x_m", 0.0)),
                        float(entry.get("y_m", 0.0)),
                        float(entry.get("z_m", 0.20)),
                        float(entry.get("normal_yaw_deg", 0.0)),
                    )
                t_wt = np.array(
                    [float(entry.get("x_m", 0.0)), float(entry.get("y_m", 0.0)), float(entry.get("z_m", 0.20))],
                    dtype=np.float64,
                )
                cat_info = self.catalog.get(tid, {})
                loaded[tid] = {
                    "id": tid,
                    "size_m": float(entry.get("size_m") or cat_info.get("size_m", 0.06)),
                    "role": str(entry.get("role") or cat_info.get("role", "room_landmark")),
                    "room": str(entry.get("room") or "").strip().lower(),
                    "x_m": float(t_wt[0]),
                    "y_m": float(t_wt[1]),
                    "z_m": float(t_wt[2]),
                    "normal_yaw_deg": float(
                        entry.get(
                            "normal_yaw_deg",
                            _wrap_deg(math.degrees(math.atan2(float(R_wt[1, 2]), float(R_wt[0, 2])))),
                        )
                    ),
                    "R_wt": R_wt.tolist(),
                    "observations": int(entry.get("observations", 1)),
                    "weight_sum": float(entry.get("weight_sum", float(entry.get("observations", 1)))),
                    "best_width_px": float(entry.get("best_width_px", 0.0)),
                    "capture_path": str(entry.get("capture_path") or ""),
                    "source": str(entry.get("source") or "automap"),
                    "updated_at": float(entry.get("updated_at", time.time())),
                }
            with self._lock:
                self.mapped_tags = loaded
            if loaded:
                logger.info("Loaded %d mapped ArUco tags from %s", len(loaded), self.map_path)
        except Exception as exc:
            logger.warning("Failed to load ArUco tag map %s: %s", self.map_path, exc)

    def _save_map(self) -> None:
        with self._lock:
            payload = {
                "schema_version": 1,
                "dictionary": self.dictionary_name,
                "updated_at": round(time.time(), 2),
                "tags": {str(tid): dict(info) for tid, info in sorted(self.mapped_tags.items())},
            }
        self.map_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.map_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.map_path)

    def register_manual_tag(
        self,
        tag_id: int,
        *,
        x_m: float,
        y_m: float,
        z_m: float = 0.20,
        normal_yaw_deg: float = 0.0,
        room: str = "",
        size_m: float | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        """Manually register or override a vertically mounted tag's Frame-A pose."""
        tid = int(tag_id)
        cat = self.catalog.get(tid, {})
        sz = float(size_m if size_m is not None else cat.get("size_m", 0.06))
        rl = str(role if role is not None else cat.get("role", "room_landmark"))
        R_wt, t_wt = tag_pose_from_wall(x_m, y_m, z_m, normal_yaw_deg)
        entry = {
            "id": tid,
            "size_m": sz,
            "role": rl,
            "room": str(room or "").strip().lower(),
            "x_m": round(float(t_wt[0]), 4),
            "y_m": round(float(t_wt[1]), 4),
            "z_m": round(float(t_wt[2]), 4),
            "normal_yaw_deg": round(_wrap_deg(float(normal_yaw_deg)), 2),
            "R_wt": [[round(float(v), 6) for v in row] for row in R_wt.tolist()],
            "observations": 100,
            "weight_sum": 100.0,
            "source": "manual",
            "updated_at": round(time.time(), 2),
        }
        with self._lock:
            self.mapped_tags[tid] = entry
        self._save_map()
        return dict(entry)

    def delete_tag(self, tag_id: int | None = None) -> dict[str, Any]:
        """Remove one mapped tag (to force re-mapping after moving it) or clear all mapped tags."""
        with self._lock:
            if tag_id is None:
                n = len(self.mapped_tags)
                self.mapped_tags.clear()
                removed = n
            else:
                tid = int(tag_id)
                removed = 1 if self.mapped_tags.pop(tid, None) is not None else 0
        self._save_map()
        return {"ok": True, "removed": removed, "remaining": len(self.mapped_tags)}

    def _decode_gray(self, frame_or_jpeg: bytes | np.ndarray) -> tuple[np.ndarray | None, int, int]:
        if cv2 is None:
            return None, 0, 0
        if isinstance(frame_or_jpeg, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(frame_or_jpeg, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None, 0, 0
            h, w = img.shape[:2]
            return img, w, h
        if isinstance(frame_or_jpeg, np.ndarray):
            if frame_or_jpeg.ndim == 3:
                gray = cv2.cvtColor(frame_or_jpeg, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame_or_jpeg
            h, w = gray.shape[:2]
            return gray, w, h
        return None, 0, 0

    def detect_tags(self, frame_or_jpeg: bytes | np.ndarray) -> tuple[list[TagDetection], tuple[np.ndarray, np.ndarray] | None, float]:
        """Detect all `DICT_4X4_50` tags in a frame and solve IPPE_SQUARE candidates in <3 ms."""
        t0 = time.perf_counter()
        if not self.available or cv2 is None:
            return [], None, 0.0

        gray, w, h = self._decode_gray(frame_or_jpeg)
        if gray is None or w <= 0 or h <= 0:
            return [], None, (time.perf_counter() - t0) * 1000.0

        K, dist = camera_intrinsics_for_size(w, h)
        corners_list, ids, _ = self._detector.detectMarkers(gray)
        detections: list[TagDetection] = []
        if ids is not None and len(ids) > 0:
            with self._lock:
                known_ids = set(self.mapped_tags.keys())
            for raw_corners, raw_id in zip(corners_list, ids.flatten()):
                tid = int(raw_id)
                if tid not in self.catalog and tid not in known_ids:
                    continue
                pts = np.asarray(raw_corners, dtype=np.float64).reshape(4, 2)
                # Average side length in pixels + reject heavily skewed floor/carpet noise trapezoids
                sides = [
                    float(np.linalg.norm(pts[(i + 1) % 4] - pts[i]))
                    for i in range(4)
                ]
                width_px = float(sum(sides) * 0.25)
                min_side = min(sides)
                max_side = max(sides)
                if width_px < self.min_detect_px or min_side < 8.0 or (max_side / max(1e-6, min_side)) > 2.35:
                    continue
                # Quiet-zone vs black-border contrast gate: real printed ArUco tags sit inside a bright white
                # quiet zone around a solid dark border. Rejects wall dots (tag_14) & dark framed pictures (tag_17)!
                try:
                    dst_q = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]], dtype=np.float32)
                    M_q = cv2.getPerspectiveTransform(pts.astype(np.float32), dst_q)
                    warp_q = cv2.warpPerspective(gray, M_q, (60, 60))
                    qz_px = np.concatenate(
                        [
                            warp_q[1:7, 10:50].ravel(),
                            warp_q[53:59, 10:50].ravel(),
                            warp_q[10:50, 1:7].ravel(),
                            warp_q[10:50, 53:59].ravel(),
                        ]
                    )
                    blk_px = np.concatenate(
                        [
                            warp_q[11:16, 11:49].ravel(),
                            warp_q[44:49, 11:49].ravel(),
                            warp_q[11:49, 11:16].ravel(),
                            warp_q[11:49, 44:49].ravel(),
                        ]
                    )
                    qz_med = float(np.median(qz_px))
                    blk_med = float(np.median(blk_px))
                    if (qz_med - blk_med) < 35.0 or blk_med > 145.0:
                        continue
                except Exception:
                    pass
                cat = self.catalog.get(tid, {})
                size_m = float(
                    (self.mapped_tags.get(tid) or {}).get("size_m")
                    or cat.get("size_m", 0.06)
                )
                role = str((self.mapped_tags.get(tid) or {}).get("role") or cat.get("role", "room_landmark"))
                obj_pts = tag_object_points(size_m)
                try:
                    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                        obj_pts,
                        pts,
                        K,
                        dist,
                        flags=cv2.SOLVEPNP_IPPE_SQUARE,
                    )
                except Exception:
                    ok = False
                    rvecs, tvecs, errs = [], [], []
                if not ok or not rvecs:
                    continue
                cands: list[tuple[np.ndarray, np.ndarray, float]] = []
                for idx in range(len(rvecs)):
                    t_ct = np.asarray(tvecs[idx], dtype=np.float64).reshape(3)
                    dist_m = float(np.linalg.norm(t_ct))
                    if t_ct[2] <= 0.05 or dist_m > self.max_detect_dist_m:
                        continue
                    R_ct, _ = cv2.Rodrigues(np.asarray(rvecs[idx], dtype=np.float64))
                    err_val = float(errs[idx][0]) if errs is not None and len(errs) > idx else 1.0
                    cands.append((R_ct.astype(np.float64), t_ct, err_val))
                if not cands:
                    continue
                detections.append(
                    TagDetection(
                        tag_id=tid,
                        size_m=size_m,
                        role=role,
                        corners_px=pts,
                        width_px=width_px,
                        known=(tid in known_ids),
                        candidates=cands,
                    )
                )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.frames_processed += 1
            self.last_latency_ms = dt_ms
            if detections:
                self.total_detections += len(detections)
                self.last_seen_ids = [d.tag_id for d in detections]
                self.last_seen_ts = time.time()
        return detections, (K, dist), dt_ms

    def _solve_from_known_tags(
        self,
        known_dets: list[TagDetection],
        K: np.ndarray,
        dist: np.ndarray,
        ekf_prior: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not known_dets or cv2 is None:
            return None

        prior_valid = bool(
            ekf_prior
            and ekf_prior.get("initialized")
            and float(ekf_prior.get("sigma_yaw_deg", 180.0)) < 75.0
        )
        prior_x = float(ekf_prior.get("x_m", 0.0)) if prior_valid and ekf_prior else 0.0
        prior_y = float(ekf_prior.get("y_m", 0.0)) if prior_valid and ekf_prior else 0.0
        prior_yaw = float(ekf_prior.get("yaw_deg", 0.0)) if prior_valid and ekf_prior else 0.0

        # Path A: Multi-tag joint PnP (2+ known tags visible -> eliminates planar ambiguity!)
        if len(known_dets) >= 2:
            world_pts_all: list[np.ndarray] = []
            img_pts_all: list[np.ndarray] = []
            dists: list[float] = []
            rooms: list[str] = []
            with self._lock:
                for det in known_dets:
                    entry = self.mapped_tags.get(det.tag_id)
                    if not entry:
                        continue
                    R_wt = np.array(entry["R_wt"], dtype=np.float64)
                    t_wt = np.array([entry["x_m"], entry["y_m"], entry["z_m"]], dtype=np.float64)
                    pts_t = tag_object_points(det.size_m)
                    pts_w = (R_wt @ pts_t.T).T + t_wt[None, :]
                    world_pts_all.append(pts_w)
                    img_pts_all.append(det.corners_px)
                    dists.append(float(np.linalg.norm(det.candidates[0][1])))
                    if entry.get("room"):
                        rooms.append(str(entry["room"]))
            if len(world_pts_all) >= 2:
                W_pts = np.vstack(world_pts_all)
                I_pts = np.vstack(img_pts_all)
                try:
                    ok, rvec, tvec = cv2.solvePnP(W_pts, I_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
                except Exception:
                    ok = False
                    rvec, tvec = None, None
                if ok and rvec is not None and tvec is not None:
                    R_cw, _ = cv2.Rodrigues(rvec)
                    t_cw = tvec.reshape(3)
                    R_wc = R_cw.T
                    t_wc = -R_wc @ t_cw
                    pose = se3_to_camera_pose(R_wc, t_wc)
                    proj, _ = cv2.projectPoints(W_pts, rvec, tvec, K, dist)
                    reproj_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - I_pts, axis=1)))
                    if pose["up_z"] >= 0.75 and 0.06 <= pose["z_m"] <= 0.42 and reproj_err <= 4.5:
                        min_dist = min(dists) if dists else 0.8
                        sigma_xy = max(0.012, min(0.12, 0.008 + 0.018 * min_dist * min_dist + 0.006 * reproj_err))
                        sigma_yaw = max(0.8, min(6.0, 0.8 + 1.0 * min_dist + 0.4 * reproj_err))
                        room = max(set(rooms), key=rooms.count) if rooms else ""
                        return {
                            "localized": True,
                            "source": "aruco_multi_6dof",
                            "tag_ids": [d.tag_id for d in known_dets],
                            "num_tags": len(known_dets),
                            "min_dist_m": round(min_dist, 3),
                            "x_m": round(pose["x_m"], 4),
                            "y_m": round(pose["y_m"], 4),
                            "z_m": round(pose["z_m"], 4),
                            "yaw_deg": round(pose["yaw_deg"], 2),
                            "pitch_deg": round(pose["pitch_deg"], 2),
                            "roll_deg": round(pose["roll_deg"], 2),
                            "reproj_err_px": round(reproj_err, 3),
                            "sigma_xy_m": round(sigma_xy, 4),
                            "sigma_yaw_deg": round(sigma_yaw, 2),
                            "room": room,
                            "confidence": round(min(0.99, max(0.75, 0.99 - 0.04 * min_dist)), 3),
                        }

        # Path B: Single best known tag (pick largest/closest tag, disambiguate IPPE_SQUARE via EKF prior)
        best_det = max(known_dets, key=lambda d: d.width_px)
        with self._lock:
            entry = self.mapped_tags.get(best_det.tag_id)
        if not entry:
            return None
        tag_obs = int(entry.get("observations") or 0)
        tag_manual = str(entry.get("source") or "") == "manual"
        R_wt = np.array(entry["R_wt"], dtype=np.float64)
        t_wt = np.array([entry["x_m"], entry["y_m"], entry["z_m"]], dtype=np.float64)

        scored: list[tuple[float, dict[str, float], float, float]] = []
        min_err = max(1e-4, min(c[2] for c in best_det.candidates))
        for R_ct, t_ct, err_px in best_det.candidates:
            R_wc = R_wt @ R_ct.T
            t_wc = t_wt - R_wc @ t_ct
            pose = se3_to_camera_pose(R_wc, t_wc)
            # Physical camera height gate (3D map p10..p90 = 0.15..0.34m): reject impossible mid-air poses (e.g. z=0.59m)!
            dist_m = float(np.linalg.norm(t_ct))
            if pose["up_z"] < 0.75 or not (0.06 <= pose["z_m"] <= 0.40) or dist_m > 2.8:
                continue
            # Score lower = better
            err_ratio = err_px / min_err
            score = 0.5 * err_ratio + 0.15 * err_px
            if prior_valid:
                dyaw = _angle_diff_deg(pose["yaw_deg"], prior_yaw)
                dpos = math.hypot(pose["x_m"] - prior_x, pose["y_m"] - prior_y)
                # Unconfirmed auto-mapped single-observation tag must agree with active EKF prior (blocks oblique mirror flips!)
                if not tag_manual and tag_obs < 3 and (dyaw > 25.0 or dpos > 0.55):
                    continue
                score += (dyaw / 22.0) + (dpos / 0.55)
            # Small bonus for level camera (Beni rides upright ~0..18 deg pitch)
            score += abs(pose["roll_deg"]) / 30.0
            scored.append((score, pose, err_px, dist_m))

        if not scored:
            return None
        scored.sort(key=lambda item: item[0])
        _, pose, err_px, dist_m = scored[0]
        if err_px > 4.5:
            return None

        # Measurement uncertainty grows quadratically with range & inversely with tag pixel width
        px_factor = max(1.0, 40.0 / max(12.0, best_det.width_px))
        sigma_xy = max(0.018, min(0.18, (0.012 + 0.025 * dist_m * dist_m) * px_factor))
        sigma_yaw = max(1.5, min(10.0, (1.5 + 1.8 * dist_m) * px_factor))
        return {
            "localized": True,
            "source": "aruco_6dof",
            "tag_ids": [best_det.tag_id],
            "num_tags": 1,
            "min_dist_m": round(dist_m, 3),
            "width_px": round(best_det.width_px, 1),
            "x_m": round(pose["x_m"], 4),
            "y_m": round(pose["y_m"], 4),
            "z_m": round(pose["z_m"], 4),
            "yaw_deg": round(pose["yaw_deg"], 2),
            "pitch_deg": round(pose["pitch_deg"], 2),
            "roll_deg": round(pose["roll_deg"], 2),
            "reproj_err_px": round(err_px, 3),
            "sigma_xy_m": round(sigma_xy, 4),
            "sigma_yaw_deg": round(sigma_yaw, 2),
            "room": str(entry.get("room") or ""),
            "confidence": round(min(0.98, max(0.60, 0.96 - 0.07 * dist_m)), 3),
        }

    def _save_tag_capture(
        self,
        frame_or_jpeg: bytes | np.ndarray | None,
        det: TagDetection,
        dist_m: float,
    ) -> str:
        """Save an annotated visual-proof JPEG highlighting the detected ArUco tag for human review."""
        if frame_or_jpeg is None or cv2 is None:
            return ""
        try:
            if isinstance(frame_or_jpeg, (bytes, bytearray, memoryview)):
                arr = np.frombuffer(frame_or_jpeg, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            elif isinstance(frame_or_jpeg, np.ndarray):
                bgr = cv2.cvtColor(frame_or_jpeg, cv2.COLOR_GRAY2BGR) if frame_or_jpeg.ndim == 2 else frame_or_jpeg.copy()
            else:
                return ""
            if bgr is None:
                return ""
            pts = det.corners_px.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(bgr, [pts], isClosed=True, color=(40, 235, 90), thickness=3)
            cx = int(np.mean(det.corners_px[:, 0]))
            cy = int(np.min(det.corners_px[:, 1])) - 10
            cy = max(24, min(bgr.shape[0] - 12, cy))
            cx = max(10, min(bgr.shape[1] - 210, cx - 70))
            label = f"ID {det.tag_id:02d} ({int(round(det.size_m * 1000))}mm, {dist_m:.2f}m)"
            cv2.putText(bgr, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(bgr, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 255, 110), 2, cv2.LINE_AA)
            self.captures_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.captures_dir / f"tag_{det.tag_id:02d}.jpg"
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                tmp = out_path.with_suffix(".jpg.tmp")
                tmp.write_bytes(enc.tobytes())
                os.replace(tmp, out_path)
                return str(out_path)
        except Exception as exc:
            logger.debug("Failed to save ArUco proof capture for tag %d: %s", det.tag_id, exc)
        return ""

    def automap_detections(
        self,
        detections: list[TagDetection],
        *,
        robot_pose: dict[str, Any],
        room: str = "",
        source: str = "automap_vloc",
        frame_or_jpeg: bytes | np.ndarray | None = None,
    ) -> list[int]:
        """Auto-map newly seen (or low-observation) catalog tags using a trusted Frame-A robot pose."""
        if not detections or not robot_pose or not robot_pose.get("initialized"):
            return []
        sigma_xy = float(robot_pose.get("sigma_xy_m", 9.9))
        sigma_yaw = float(robot_pose.get("sigma_yaw_deg", 180.0))
        if sigma_xy > 0.45 or sigma_yaw > 25.0:
            return []

        R_wc, t_wc = camera_pose_to_se3(
            x_m=float(robot_pose["x_m"]),
            y_m=float(robot_pose["y_m"]),
            yaw_deg=float(robot_pose["yaw_deg"]),
            z_m=float(robot_pose.get("z_m", 0.24)),
            pitch_deg=float(robot_pose.get("pitch_deg", 0.0)),
        )
        updated_ids: list[int] = []
        changed = False
        now = time.time()

        for det in detections:
            if det.tag_id not in self.catalog:
                continue
            if det.width_px < self.min_automap_px:
                continue
            with self._lock:
                existing = self.mapped_tags.get(det.tag_id)
                if existing and existing.get("source") == "manual":
                    continue
                if existing and int(existing.get("observations", 0)) >= 25:
                    continue

            # Pick the physically vertical wall-mounted IPPE_SQUARE solution
            best_cand: tuple[float, np.ndarray, np.ndarray, float] | None = None
            min_err = max(1e-4, min(c[2] for c in det.candidates))
            for R_ct, t_ct, err_px in det.candidates:
                dist_m = float(np.linalg.norm(t_ct))
                if dist_m > self.max_automap_dist_m or err_px > 3.5:
                    continue
                # Reject overly oblique viewing angles (>68 deg off tag normal)
                # Camera ray to tag in tag frame: -R_ct.T @ t_ct; tag normal is +Z_t
                ray_t = -R_ct.T @ (t_ct / max(1e-6, dist_m))
                cos_ang = float(ray_t[2])
                if cos_ang < 0.37:  # cos(68 deg) ~ 0.375
                    continue
                R_wt = _orthonormalize_rotation(R_wc @ R_ct)
                t_wt = t_wc + R_wc @ t_ct
                # Physical wall-tag height gate: reject underground (z < 0.02m) & ceiling-high (z > 1.15m) false maps!
                if not (0.02 <= float(t_wt[2]) <= 1.15):
                    continue
                # Vertical wall-mounted tag prior: normal z-component near 0, tag top (+Y_t) points Up (+Z_w)
                normal_vert_err = abs(float(R_wt[2, 2]))
                top_up_z = float(R_wt[2, 1])
                if top_up_z < 0.45:
                    continue
                score = normal_vert_err * 3.0 + (1.0 - top_up_z) * 2.0 + 0.35 * (err_px / min_err)
                if existing is not None:
                    prev_pos = np.array([existing["x_m"], existing["y_m"], existing["z_m"]], dtype=np.float64)
                    # Reject wildly inconsistent outlier updates once mapped with >=3 observations
                    pos_diff = float(np.linalg.norm(t_wt - prev_pos))
                    if int(existing.get("observations", 0)) >= 3 and pos_diff > 0.45:
                        continue
                    score += pos_diff
                if best_cand is None or score < best_cand[0]:
                    best_cand = (score, R_wt, t_wt, dist_m)

            if best_cand is None:
                continue
            _, R_wt_new, t_wt_new, dist_m = best_cand
            # Higher weight for tighter robot pose + larger pixel width + closer tag distance
            px_w = max(0.25, (det.width_px / 40.0) ** 2)
            obs_w = px_w / max(0.05, (sigma_xy + 0.05) * (0.5 + dist_m))
            cat = self.catalog[det.tag_id]

            prev_best_px = float((existing or {}).get("best_width_px", 0.0))
            capture_path = str((existing or {}).get("capture_path") or "")
            if frame_or_jpeg is not None and (not capture_path or det.width_px > prev_best_px * 1.15):
                saved_cap = self._save_tag_capture(frame_or_jpeg, det, dist_m)
                if saved_cap:
                    capture_path = saved_cap
                    prev_best_px = max(prev_best_px, det.width_px)

            with self._lock:
                existing = self.mapped_tags.get(det.tag_id)
                if existing is None:
                    R_fused = R_wt_new
                    t_fused = t_wt_new
                    w_sum = obs_w
                    obs_n = 1
                else:
                    w_prev = float(existing.get("weight_sum", float(existing.get("observations", 1))))
                    R_prev = np.array(existing["R_wt"], dtype=np.float64)
                    t_prev = np.array([existing["x_m"], existing["y_m"], existing["z_m"]], dtype=np.float64)
                    w_sum = w_prev + obs_w
                    t_fused = (w_prev * t_prev + obs_w * t_wt_new) / w_sum
                    R_fused = _orthonormalize_rotation((w_prev * R_prev + obs_w * R_wt_new) / w_sum)
                    obs_n = int(existing.get("observations", 1)) + 1

                normal_yaw = _wrap_deg(math.degrees(math.atan2(float(R_fused[1, 2]), float(R_fused[0, 2]))))
                self.mapped_tags[det.tag_id] = {
                    "id": det.tag_id,
                    "size_m": float(cat["size_m"]),
                    "role": str(cat.get("role", "room_landmark")),
                    "room": str(room or (existing or {}).get("room") or "").strip().lower(),
                    "x_m": round(float(t_fused[0]), 4),
                    "y_m": round(float(t_fused[1]), 4),
                    "z_m": round(float(t_fused[2]), 4),
                    "normal_yaw_deg": round(normal_yaw, 2),
                    "R_wt": [[round(float(v), 6) for v in row] for row in R_fused.tolist()],
                    "observations": obs_n,
                    "weight_sum": round(w_sum, 4),
                    "best_width_px": round(max(prev_best_px, det.width_px), 1),
                    "capture_path": capture_path,
                    "source": source,
                    "updated_at": round(now, 2),
                }
                self.total_automap_updates += 1
                updated_ids.append(det.tag_id)
                changed = True

        if changed:
            try:
                self._save_map()
            except Exception as exc:
                logger.warning("Failed to persist aruco_tags.json: %s", exc)
        return updated_ids

    def process_frame(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        *,
        ekf_prior: dict[str, Any] | None = None,
        room: str = "",
        allow_automap: bool = True,
        automap_source: str = "automap_ekf",
    ) -> dict[str, Any]:
        """Detect tags, localize from any known tag(s), and auto-map unmapped tags in one <3 ms pass."""
        detections, cam_calib, dt_ms = self.detect_tags(frame_or_jpeg)
        if not detections or cam_calib is None:
            return {
                "ok": True,
                "localized": False,
                "detected_ids": [],
                "known_ids": [],
                "unknown_ids": [],
                "automapped_ids": [],
                "latency_ms": round(dt_ms, 2),
            }

        K, dist = cam_calib
        known_dets = [d for d in detections if d.known]
        unknown_dets = [d for d in detections if not d.known]

        # Record every seen catalog tag (even before EKF locks!) + save annotated visual proof JPEG
        now_seen = time.time()
        for d in detections:
            dist_m = float(np.linalg.norm(d.candidates[0][1]))
            with self._lock:
                prev = self.seen_tags.get(d.tag_id)
                prev_px = float((prev or {}).get("best_width_px", 0.0))
                cap_path = str((prev or {}).get("capture_path") or "")
            if not cap_path or d.width_px > prev_px * 1.15:
                saved = self._save_tag_capture(frame_or_jpeg, d, dist_m)
                if saved:
                    cap_path = saved
                    prev_px = max(prev_px, d.width_px)
            with self._lock:
                self.seen_tags[d.tag_id] = {
                    "id": d.tag_id,
                    "size_mm": round(d.size_m * 1000.0, 1),
                    "role": d.role,
                    "room": str(room or (prev or {}).get("room") or "").strip().lower(),
                    "count": int((prev or {}).get("count", 0)) + 1,
                    "best_width_px": round(max(prev_px, d.width_px), 1),
                    "last_dist_m": round(dist_m, 2),
                    "capture_path": cap_path,
                    "last_seen_ts": round(now_seen, 2),
                }

        fix = self._solve_from_known_tags(known_dets, K, dist, ekf_prior=ekf_prior) if known_dets else None
        automapped_ids: list[int] = []

        if fix is not None:
            with self._lock:
                self.total_localizations += 1
                self.last_fix = {**fix, "latency_ms": round(dt_ms, 2), "ts": round(time.time(), 2)}
            # Chain-map any unknown tags visible alongside the known tag(s)!
            if allow_automap and unknown_dets:
                chain_pose = {
                    "initialized": True,
                    "x_m": fix["x_m"],
                    "y_m": fix["y_m"],
                    "z_m": fix["z_m"],
                    "yaw_deg": fix["yaw_deg"],
                    "pitch_deg": fix["pitch_deg"],
                    "sigma_xy_m": fix["sigma_xy_m"],
                    "sigma_yaw_deg": fix["sigma_yaw_deg"],
                }
                automapped_ids = self.automap_detections(
                    unknown_dets,
                    robot_pose=chain_pose,
                    room=fix.get("room") or room,
                    source="automap_aruco_chain",
                    frame_or_jpeg=frame_or_jpeg,
                )
        elif allow_automap and ekf_prior and ekf_prior.get("initialized"):
            # Auto-map newly seen (or refining) tags from trusted EKF pose
            automapped_ids = self.automap_detections(
                detections,
                robot_pose=ekf_prior,
                room=room,
                source=automap_source,
                frame_or_jpeg=frame_or_jpeg,
            )

        out: dict[str, Any] = {
            "ok": True,
            "localized": bool(fix is not None),
            "detected_ids": [d.tag_id for d in detections],
            "known_ids": [d.tag_id for d in known_dets],
            "unknown_ids": [d.tag_id for d in unknown_dets],
            "automapped_ids": automapped_ids,
            "latency_ms": round(dt_ms, 2),
        }
        if fix is not None:
            out.update(fix)
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            mapped_summary = {
                str(tid): {
                    "id": info["id"],
                    "size_m": info["size_m"],
                    "role": info["role"],
                    "room": info.get("room", ""),
                    "x_m": info["x_m"],
                    "y_m": info["y_m"],
                    "z_m": info["z_m"],
                    "normal_yaw_deg": info["normal_yaw_deg"],
                    "observations": info.get("observations", 1),
                    "best_width_px": info.get("best_width_px", 0.0),
                    "capture_path": info.get("capture_path", ""),
                    "source": info.get("source", "automap"),
                }
                for tid, info in sorted(self.mapped_tags.items())
            }
            return {
                "available": self.available,
                "dictionary": self.dictionary_name,
                "catalog_count": len(self.catalog),
                "mapped_count": len(self.mapped_tags),
                "frames_processed": self.frames_processed,
                "total_detections": self.total_detections,
                "total_localizations": self.total_localizations,
                "total_automap_updates": self.total_automap_updates,
                "last_latency_ms": round(self.last_latency_ms, 2),
                "last_seen_ids": list(self.last_seen_ids),
                "last_seen_ts": round(self.last_seen_ts, 2),
                "seen_tags": {str(tid): dict(info) for tid, info in sorted(self.seen_tags.items())},
                "last_fix": dict(self.last_fix) if self.last_fix else None,
                "mapped_tags": mapped_summary,
            }
