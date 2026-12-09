"""Frame-A Manhattan-World Metric + Semantic House Floor Plan Mapper & Autonomous Mapping Mission.

Builds and persists an architectural house floor plan (`house_floorplan_semantic.json`)
strictly in unified Frame A (`right_handed_metric_z_up`: +X East, +Y North, +Z Up, CCW yaw):
  1. `walls`       — Orthogonal Manhattan-world architectural wall segments extracted from
                     upper-wall elevation slices (`z ∈ [1.00m, 2.15m]`) with walkable
                     camera free-space carving and L/T-corner snapping.
  2. `windows`     — Raised exterior/sliding windows snapped onto outer walls (kept separate
                     from walkable doors so Beni never tries to drive out a window!).
  3. `doors`       — Floor-level walkable doorways & room archways (`open|closed|obstructed`)
                     snapped onto Manhattan walls from 6-DoF-locked local Gemma-4 scans.
  4. `floor_zones` — Distinct floor material regions (`grey_rug`, `dark_carpet`, `timber`,
                     `cream_tile`, `tile`, `mat`) clamped inside the house envelope.
  5. `furniture`   — Permanent furniture footprints snapped to Manhattan house axes and
                     clamped cleanly inside the house walls.

Zero silent cloud spend: all VLM calls go strictly to the local Mac Gemma-4 server (`:8487`).
Zero `cv2`/`torch` dependency: pure Python + NumPy + PIL + httpx so it runs cleanly on any Linux or macOS host.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

FRAME_NAME = "right_handed_metric_z_up"
SCHEMA_VERSION = 3

# Conservative horizontal half-FOV (degrees) corresponding to bearing_x in [-1, +1]
CAMERA_HALF_FOV_DEG = 36.0

ARCHITECTURAL_VLM_PROMPT = """Analyze this floor-level robot dog FPV camera frame (eye height ~25cm) to build an architectural house floor plan.
Return ONLY compact valid JSON matching this schema:
{
  "room": "living room|dining nook|kitchen|front entry|main hallway|bedroom 1|main bathroom|bedroom corridor|bedroom 2|unknown",
  "floor_under_robot": "grey_rug|dark_carpet|timber|cream_tile|tile|mat|other",
  "floor_zones": [
    {"material": "grey_rug|dark_carpet|timber|cream_tile|tile|mat", "bearing_x": 0.0, "approx_dist_m": 1.3, "radius_m": 0.85}
  ],
  "doors": [
    {"label": "short specific name e.g. hallway archway, dining archway, front door, bathroom door, bedroom door", "state": "open|closed|obstructed", "bearing_x": 0.0, "approx_dist_m": 2.0, "width_m": 0.90, "connects": "hallway|bathroom|bedroom|kitchen|dining|outside|unknown"}
  ],
  "windows": [
    {"label": "short window name e.g. front sliding window, dining window, bedroom window", "bearing_x": 0.0, "approx_dist_m": 2.0, "width_m": 1.8}
  ],
  "furniture": [
    {"name": "short lowercase name e.g. grey sofa, dining table, wall tv, low cubby shelves, kids book rack, floating wall bookshelves, pantry cupboards, tall bookcase, wooden desk, armchair, fridge, bed", "category": "sofa|table|chair|shelf|cupboard|tv|appliance|bed|desk|fixture", "bearing_x": 0.0, "approx_dist_m": 1.8, "w_m": 1.4, "d_m": 0.6, "height_class": "low|medium|tall"}
  ]
}
Rules:
- bearing_x: -1.0 (far left), 0.0 (straight ahead), +1.0 (far right).
- approx_dist_m: realistic floor distance in meters (0.4 to 4.2).
- floor_under_robot: use "grey_rug" for a textured/sculpted/patterned grey area rug; "dark_carpet" for plain dark charcoal carpet; "timber" for wooden floorboards; "cream_tile" for cream/beige floor tiles.
- doors: list ONLY floor-level walkable doorways or room-to-room archways a robot on the floor can drive through! NEVER list raised windows above cubbies/furniture, NEVER list shelves/closets/cabinets, NEVER output vague "unknown doorway". If no real floor-level door is visible, return [].
- windows: list any raised glass window or sliding glass window above furniture/sills (max 2).
- furniture: list up to 5 permanent furniture pieces or built-ins (sofa, TV, cubbies, bookcases, pantry cupboards, tables, chairs, desk, appliances, bed). NEVER list toys, toy cars, toy workbenches, laundry, clutter, people, walls, or vague "play structure" / "wooden structure".
- Output strictly valid JSON with all brackets closed."""

_FLOOR_MATERIAL_ALIASES: dict[str, str] = {
    "dark carpet": "dark_carpet",
    "carpet": "dark_carpet",
    "charcoal carpet": "dark_carpet",
    "grey carpet": "dark_carpet",
    "rug": "grey_rug",
    "grey rug": "grey_rug",
    "gray rug": "grey_rug",
    "sculpted rug": "grey_rug",
    "circular rug": "grey_rug",
    "area rug": "grey_rug",
    "patterned rug": "grey_rug",
    "timber": "timber",
    "wood": "timber",
    "hardwood": "timber",
    "floorboards": "timber",
    "timber floorboards": "timber",
    "wood floor": "timber",
    "laminate": "timber",
    "cream tile": "cream_tile",
    "cream tiles": "cream_tile",
    "beige tile": "cream_tile",
    "tile": "tile",
    "tiles": "tile",
    "ceramic tile": "tile",
    "mat": "mat",
    "bathmat": "mat",
    "doormat": "mat",
    "play mat": "mat",
}

_VALID_FURNITURE_CATEGORIES = {
    "sofa",
    "table",
    "chair",
    "shelf",
    "cupboard",
    "tv",
    "appliance",
    "bed",
    "desk",
    "fixture",
}

_NON_DOOR_WORDS = ("shelf", "shelving", "recess", "cabinet", "alcove", "cupboard", "drawer", "unknown", "hatch")
_WINDOW_WORDS = ("window", "sliding glass", "exterior/bright", "glass panel", "blinds")
_NEGATIVE_LABEL_PHRASES = (
    "no window",
    "no door",
    "no furniture",
    "not visible",
    "none visible",
    "implied",
    "storage hatch",
    "interior window",
    "pass-through",
    "passthrough",
    "n/a",
)


def _is_bogus_label(raw: Any) -> bool:
    s = str(raw or "").strip().lower()
    if not s or s in ("none", "null", "unknown", "n/a", "empty"):
        return True
    return any(p in s for p in _NEGATIVE_LABEL_PHRASES)
_NON_FURNITURE_WORDS = (
    "person",
    "human",
    "man",
    "woman",
    "child",
    "wall",
    "floor",
    "ceiling",
    "shadow",
    "light",
    "doorway",
    "play structure",
    "wooden structure",
    "toy ",
    "workbench",
    "clutter",
    "laundry",
)


def _wrap_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _angle_diff_180(a_deg: float, b_deg: float) -> float:
    """Unsigned angle difference in [0, 90] degrees for undirected line segments."""
    d = abs((float(a_deg) - float(b_deg)) % 180.0)
    return min(d, 180.0 - d)


def _normalize_floor_material(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace("-", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    if not s:
        return "other"
    if s in _FLOOR_MATERIAL_ALIASES:
        return _FLOOR_MATERIAL_ALIASES[s]
    if "rug" in s:
        return "grey_rug"
    if "carpet" in s:
        return "dark_carpet"
    if any(w in s for w in ("timber", "wood", "board", "parquet", "laminate")):
        return "timber"
    if "cream" in s and "tile" in s:
        return "cream_tile"
    if "tile" in s:
        return "tile"
    if "mat" in s:
        return "mat"
    return "other"


def _normalize_furniture_category(cat_raw: Any, name_raw: str) -> str:
    c = str(cat_raw or "").strip().lower()
    if c in _VALID_FURNITURE_CATEGORIES:
        return c
    n = name_raw.lower()
    if any(w in n for w in ("sofa", "couch", "recliner", "loveseat")):
        return "sofa"
    if any(w in n for w in ("table", "island", "coffee")):
        return "table"
    if any(w in n for w in ("chair", "stool", "highchair", "bench")):
        return "chair"
    if any(w in n for w in ("shelf", "shelves", "bookcase", "bookshelf", "cubby", "cubbies", "rack")):
        return "shelf"
    if any(w in n for w in ("cupboard", "pantry", "cabinet", "wardrobe", "dresser", "closet")):
        return "cupboard"
    if any(w in n for w in ("tv", "television", "screen", "monitor")):
        return "tv"
    if any(w in n for w in ("fridge", "refrigerator", "oven", "dishwasher", "washer", "bike", "microwave")):
        return "appliance"
    if any(w in n for w in ("bed", "crib", "cot", "daybed")):
        return "bed"
    if "desk" in n:
        return "desk"
    if any(w in n for w in ("sink", "toilet", "shower", "bath", "vanity")):
        return "fixture"
    return "fixture"


def _compress_jpeg(jpeg_bytes: bytes, max_width: int = 512, quality: int = 76) -> bytes:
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


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float]:
    """Return `(dist, proj_x, proj_y)` from point `(px, py)` to segment `(x1, y1)->(x2, y2)`."""
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 <= 1e-9:
        return math.hypot(px - x1, py - y1), x1, y1
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
    qx = x1 + t * vx
    qy = y1 + t * vy
    return math.hypot(px - qx, py - qy), qx, qy


def _frame_a_to_uv(x: float, y: float, axis_deg: float) -> tuple[float, float]:
    rad = math.radians(axis_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return x * ca + y * sa, -x * sa + y * ca


def _uv_to_frame_a(u: float, v: float, axis_deg: float) -> tuple[float, float]:
    rad = math.radians(axis_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return u * ca - v * sa, u * sa + v * ca


def extract_manhattan_architecture(
    xyz: np.ndarray,
    *,
    cameras: list[dict[str, Any]] | None = None,
    z_upper_min: float = 1.00,
    z_mid_min: float = 0.45,
    z_max: float = 2.15,
    cell_m: float = 0.12,
    min_z_span_m: float = 0.55,
    min_length_m: float = 0.95,
    max_walls: int = 24,
) -> dict[str, Any]:
    """Extract clean Manhattan-world orthogonal house walls + dominant axis from a Frame-A 3D cloud.

    Why this looks like a real house (instead of crooked floating RANSAC sticks):
      1. Upper-wall elevation slicing (`z >= 1.00m`) + full-height verticality (`z_span >= 0.55m`)
         completely rejects floors, rugs, toys, sofa cushions, cubby shelves, and low tables.
      2. Dominant Manhattan house orientation `house_axis_deg ∈ [0°, 90°)` maximizes orthogonal
         1D projection sharpness — every wall snaps cleanly to `θ₀` or `θ₀ + 90°`.
      3. Walkable free-space carving around all camera poses (and short corridors `<= 1.15m`
         between neighboring cameras) guarantees no wall ever cuts across open walkable floor.
      4. Contiguous-run peak scoring filters out perpendicular wall-crossing artifacts.
      5. Orthogonal L-corner & T-junction snapping closes rooms cleanly while preserving real
         open doorways and room-to-room archways.
    """
    empty = {"house_axis_deg": 0.0, "envelope_uv": None, "walls": []}
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 20:
        return empty
    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2])
    pts = pts[finite]
    mid = pts[(pts[:, 2] >= z_mid_min) & (pts[:, 2] <= z_max)]
    hi = pts[(pts[:, 2] >= z_upper_min) & (pts[:, 2] <= z_max)]
    if len(hi) < 20:
        hi = mid
    if len(hi) < 20:
        return empty

    is_dense_scan = len(pts) >= 4000

    # 1. Estimate dominant Manhattan axis theta0 in [0, 90) degrees
    best_th, best_score = 0.0, -1.0
    for deg in np.linspace(0.0, 89.5, 180):
        rad = math.radians(float(deg))
        ca, sa = math.cos(rad), math.sin(rad)
        u = hi[:, 0] * ca + hi[:, 1] * sa
        v = -hi[:, 0] * sa + hi[:, 1] * ca
        hu, _ = np.histogram(u, bins=np.arange(float(u.min()) - 0.15, float(u.max()) + 0.25, cell_m))
        hv, _ = np.histogram(v, bins=np.arange(float(v.min()) - 0.15, float(v.max()) + 0.25, cell_m))
        score = float((hu * hu).sum() + (hv * hv).sum())
        if score > best_score:
            best_score = score
            best_th = float(deg)

    rad = math.radians(best_th)
    ca, sa = math.cos(rad), math.sin(rad)

    def _to_uv_arr(xy: np.ndarray) -> np.ndarray:
        return np.stack([xy[:, 0] * ca + xy[:, 1] * sa, -xy[:, 0] * sa + xy[:, 1] * ca], axis=1)

    mid_uv = _to_uv_arr(mid[:, :2])
    hi_uv = _to_uv_arr(hi[:, :2])

    cam_xy_list: list[list[float]] = []
    for cam in cameras or []:
        if isinstance(cam, dict) and "x_m" in cam and "y_m" in cam:
            cz = float(cam.get("z_m", 0.24))
            if 0.05 <= cz <= 0.60:
                cam_xy_list.append([float(cam["x_m"]), float(cam["y_m"])])
    cam_uv = _to_uv_arr(np.asarray(cam_xy_list, dtype=np.float64)) if cam_xy_list else np.zeros((0, 2), dtype=np.float64)

    # 2. Build 2D occupancy & verticality grid in Manhattan (U, V) space
    umin, umax = float(hi_uv[:, 0].min()) - 0.35, float(hi_uv[:, 0].max()) + 0.35
    vmin, vmax = float(hi_uv[:, 1].min()) - 0.35, float(hi_uv[:, 1].max()) + 0.35
    nu = int(math.ceil((umax - umin) / cell_m)) + 1
    nv = int(math.ceil((vmax - vmin) / cell_m)) + 1

    occ_hi = np.zeros((nv, nu), dtype=np.float64)
    zmin_g = np.full((nv, nu), 99.0, dtype=np.float64)
    zmax_g = np.full((nv, nu), -99.0, dtype=np.float64)
    for u, v, z in zip(mid_uv[:, 0], mid_uv[:, 1], mid[:, 2]):
        iu = int((u - umin) / cell_m)
        iv = int((v - vmin) / cell_m)
        if 0 <= iu < nu and 0 <= iv < nv:
            if z < zmin_g[iv, iu]:
                zmin_g[iv, iu] = float(z)
            if z > zmax_g[iv, iu]:
                zmax_g[iv, iu] = float(z)
            if z >= z_upper_min:
                occ_hi[iv, iu] += 1.0

    min_hi_pts = 2 if is_dense_scan else 1
    wall_mask = (occ_hi >= min_hi_pts) & ((zmax_g - zmin_g) >= min_z_span_m)

    # 3. Carve walkable free space from physically visited camera poses & adjacent paths
    free_mask = np.zeros((nv, nu), dtype=bool)
    if len(cam_uv) > 0:

        def _mark_disk(u0: float, v0: float, r_m: float) -> None:
            rc = int(math.ceil(r_m / cell_m))
            ic = int((u0 - umin) / cell_m)
            jc = int((v0 - vmin) / cell_m)
            for dj in range(-rc, rc + 1):
                jj = jc + dj
                if jj < 0 or jj >= nv:
                    continue
                for di in range(-rc, rc + 1):
                    ii = ic + di
                    if 0 <= ii < nu and (di * di + dj * dj) <= rc * rc:
                        free_mask[jj, ii] = True

        for cu, cv in cam_uv:
            _mark_disk(float(cu), float(cv), 0.28)
        for i in range(len(cam_uv)):
            for j in range(i + 1, len(cam_uv)):
                d = math.hypot(float(cam_uv[i, 0] - cam_uv[j, 0]), float(cam_uv[i, 1] - cam_uv[j, 1]))
                if 0.15 < d <= 1.15:
                    steps = max(2, int(math.ceil(d / cell_m)))
                    for s_i in range(1, steps):
                        t = s_i / steps
                        _mark_disk(
                            float(cam_uv[i, 0] * (1.0 - t) + cam_uv[j, 0] * t),
                            float(cam_uv[i, 1] * (1.0 - t) + cam_uv[j, 1] * t),
                            0.20,
                        )
    wall_mask = wall_mask & (~free_mask)

    # 4. Contiguous-run-filtered Manhattan wall detection along U (const U) and V (const V)
    min_run_cells = 7 if is_dense_scan else 5
    min_peak_score = 32.0 if is_dense_scan else 10.0
    min_seg_pts = 55 if is_dense_scan else 12
    min_seg_density = 0.38 if is_dense_scan else 0.30
    max_bridge_cells = int(round(0.85 / cell_m))  # bridge small occlusions/picture frames if NOT walked through

    def _extract_axis(is_u: bool) -> list[dict[str, Any]]:
        n_coord = nu if is_u else nv
        n_along = nv if is_u else nu
        coord_min = umin if is_u else vmin
        along_min = vmin if is_u else umin
        prof = np.zeros(n_coord, dtype=np.float64)

        for idx in range(n_coord):
            lo, hi_b = max(0, idx - 1), min(n_coord, idx + 2)
            if is_u:
                bm = wall_mask[:, lo:hi_b].any(axis=1)
                bp = (occ_hi[:, lo:hi_b] * wall_mask[:, lo:hi_b]).sum(axis=1)
            else:
                bm = wall_mask[lo:hi_b, :].any(axis=0)
                bp = (occ_hi[lo:hi_b, :] * wall_mask[lo:hi_b, :]).sum(axis=0)
            b = bm.copy()
            for k in range(1, n_along - 1):
                if b[k - 1] and b[k + 1]:
                    b[k] = True
            k = 0
            tot = 0.0
            while k < n_along:
                if not b[k]:
                    k += 1
                    continue
                j = k
                while j < n_along and b[j]:
                    j += 1
                if (j - k) >= min_run_cells:
                    tot += (j - k) * 2.5 + float(np.log1p(bp[k:j]).sum())
                k = j
            prof[idx] = tot

        order = np.argsort(prof)[::-1]
        peaks: list[int] = []
        min_sep = 8 if is_dense_scan else 6
        for idx in order:
            if prof[idx] < min_peak_score:
                break
            if all(abs(int(idx) - p) >= min_sep for p in peaks):
                peaks.append(int(idx))

        segs: list[dict[str, Any]] = []
        for idx in sorted(peaks):
            lo, hi_b = max(0, idx - 2), min(n_coord, idx + 3)
            if is_u:
                bocc = occ_hi[:, lo:hi_b] * wall_mask[:, lo:hi_b]
                active = bocc.sum(axis=1) > 0
                blocked = free_mask[:, idx]
                coords = coord_min + (np.arange(lo, hi_b) + 0.5) * cell_m
                csums = bocc.sum(axis=0)
                c_ref = float((coords * csums).sum() / max(1e-6, float(csums.sum())))
                palong = bocc.sum(axis=1)
                zsp = np.where(wall_mask[:, lo:hi_b], zmax_g[:, lo:hi_b] - zmin_g[:, lo:hi_b], 0.0)
                z_along = zsp.max(axis=1)
            else:
                bocc = occ_hi[lo:hi_b, :] * wall_mask[lo:hi_b, :]
                active = bocc.sum(axis=0) > 0
                blocked = free_mask[idx, :]
                coords = coord_min + (np.arange(lo, hi_b) + 0.5) * cell_m
                csums = bocc.sum(axis=1)
                c_ref = float((coords * csums).sum() / max(1e-6, float(csums.sum())))
                palong = bocc.sum(axis=0)
                zsp = np.where(wall_mask[lo:hi_b, :], zmax_g[lo:hi_b, :] - zmin_g[lo:hi_b, :], 0.0)
                z_along = zsp.max(axis=0)

            bridged = active.copy()
            on = np.flatnonzero(active)
            for a_i, b_i in zip(on[:-1], on[1:]):
                if 0 < (b_i - a_i - 1) <= max_bridge_cells and not np.any(blocked[a_i + 1 : b_i]):
                    bridged[a_i + 1 : b_i] = True
            idx_on = np.flatnonzero(bridged)
            if len(idx_on) == 0:
                continue
            st = prev = int(idx_on[0])
            runs: list[tuple[int, int]] = []
            for k in idx_on[1:]:
                ki = int(k)
                if ki > prev + 1:
                    runs.append((st, prev))
                    st = ki
                prev = ki
            runs.append((st, prev))

            for r0, r1 in runs:
                t0 = along_min + r0 * cell_m
                t1 = along_min + (r1 + 1) * cell_m
                length = t1 - t0
                supp = int(palong[r0 : r1 + 1].sum())
                density = float(active[r0 : r1 + 1].mean())
                mean_zspan = float(z_along[r0 : r1 + 1][active[r0 : r1 + 1]].mean()) if np.any(active[r0 : r1 + 1]) else 0.8
                if length >= min_length_m and supp >= min_seg_pts and density >= min_seg_density:
                    segs.append(
                        {
                            "orient": "U" if is_u else "V",
                            "c": c_ref,
                            "t0": t0,
                            "t1": t1,
                            "pts": supp,
                            "density": density,
                            "z_span_m": mean_zspan,
                        }
                    )
        return segs

    segs_uv = _extract_axis(True) + _extract_axis(False)
    if not segs_uv:
        return empty

    # 5. Snap orthogonal L-corners & T-junctions cleanly
    snap_d = 0.72
    u_segs = [s for s in segs_uv if s["orient"] == "U"]
    v_segs = [s for s in segs_uv if s["orient"] == "V"]
    for su in u_segs:
        for sv in v_segs:
            uc, vc = su["c"], sv["c"]
            du = 0.0 if (sv["t0"] <= uc <= sv["t1"]) else min(abs(uc - sv["t0"]), abs(uc - sv["t1"]))
            dv = 0.0 if (su["t0"] <= vc <= su["t1"]) else min(abs(vc - su["t0"]), abs(vc - su["t1"]))
            if du <= snap_d and dv <= snap_d:
                if abs(uc - sv["t0"]) <= snap_d:
                    sv["t0"] = uc
                elif abs(uc - sv["t1"]) <= snap_d:
                    sv["t1"] = uc
                if abs(vc - su["t0"]) <= snap_d:
                    su["t0"] = vc
                elif abs(vc - su["t1"]) <= snap_d:
                    su["t1"] = vc

    # Merge any collinear segments that now touch or overlap along the same axis coordinate
    segs_uv = _merge_manhattan_segments(segs_uv)

    # Compute clean Manhattan envelope [u_min, u_max, v_min, v_max]
    all_u: list[float] = []
    all_v: list[float] = []
    for seg in segs_uv:
        if seg["orient"] == "U":
            all_u.append(seg["c"])
            all_v.extend([seg["t0"], seg["t1"]])
        else:
            all_v.append(seg["c"])
            all_u.extend([seg["t0"], seg["t1"]])
    env_uv = [round(min(all_u), 3), round(max(all_u), 3), round(min(all_v), 3), round(max(all_v), 3)]

    # Convert back to Frame A (x_m, y_m)
    segs_uv.sort(key=lambda s: ((s["t1"] - s["t0"]), s["pts"]), reverse=True)
    walls_out: list[dict[str, Any]] = []
    for seg in segs_uv[:max_walls]:
        if seg["orient"] == "U":
            x1, y1 = _uv_to_frame_a(seg["c"], seg["t0"], best_th)
            x2, y2 = _uv_to_frame_a(seg["c"], seg["t1"], best_th)
            # Determine exterior vs interior partition
            is_ext = abs(seg["c"] - env_uv[0]) <= 0.35 or abs(seg["c"] - env_uv[1]) <= 0.35
        else:
            x1, y1 = _uv_to_frame_a(seg["t0"], seg["c"], best_th)
            x2, y2 = _uv_to_frame_a(seg["t1"], seg["c"], best_th)
            is_ext = abs(seg["c"] - env_uv[2]) <= 0.35 or abs(seg["c"] - env_uv[3]) <= 0.35
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < min_length_m:
            continue
        yaw = math.degrees(math.atan2(y2 - y1, x2 - x1))
        walls_out.append(
            {
                "id": f"wall_{len(walls_out) + 1:02d}",
                "x1_m": round(x1, 3),
                "y1_m": round(y1, 3),
                "x2_m": round(x2, 3),
                "y2_m": round(y2, 3),
                "length_m": round(seg_len, 2),
                "yaw_deg": round(_wrap_deg(yaw), 1),
                "axis": seg["orient"],
                "kind": "exterior" if is_ext else "interior",
                "support_pts": int(seg["pts"]),
                "z_span_m": round(float(seg.get("z_span_m", 0.9)), 2),
                "source": "manhattan_3d",
            }
        )

    return {
        "house_axis_deg": round(best_th, 1),
        "envelope_uv": env_uv,
        "walls": walls_out,
    }


def _merge_manhattan_segments(segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(s) for s in segs]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            if changed:
                break
            a = out[i]
            for j in range(i + 1, len(out)):
                b = out[j]
                if a["orient"] != b["orient"]:
                    continue
                if abs(a["c"] - b["c"]) > 0.22:
                    continue
                gap = max(b["t0"] - a["t1"], a["t0"] - b["t1"], 0.0)
                if gap > 0.30:
                    continue
                tot_pts = a["pts"] + b["pts"]
                out[i] = {
                    "orient": a["orient"],
                    "c": (a["c"] * a["pts"] + b["c"] * b["pts"]) / max(1, tot_pts),
                    "t0": min(a["t0"], b["t0"]),
                    "t1": max(a["t1"], b["t1"]),
                    "pts": tot_pts,
                    "density": max(a.get("density", 0.5), b.get("density", 0.5)),
                    "z_span_m": (a.get("z_span_m", 0.9) * a["pts"] + b.get("z_span_m", 0.9) * b["pts"]) / max(1, tot_pts),
                }
                out.pop(j)
                changed = True
                break
    return out


def extract_walls_from_point_cloud(
    xyz: np.ndarray,
    *,
    cameras: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Backwards-compatible wrapper returning clean Manhattan architectural walls from a 3D point cloud."""
    return extract_manhattan_architecture(xyz, cameras=cameras, **kwargs)["walls"]


def decode_3d_map_xyz(map_3d: dict[str, Any]) -> np.ndarray | None:
    """Decode `xyz_f32_b64` from `room_3d_map.json` into an `(N, 3)` float32 ndarray."""
    b64 = map_3d.get("xyz_f32_b64")
    if not b64 or not isinstance(b64, str):
        return None
    try:
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.float32)
        if arr.size < 3 or (arr.size % 3) != 0:
            return None
        return arr.reshape(-1, 3)
    except Exception:
        return None


class SemanticFloorplanStore:
    """Persistent Frame-A architectural floor plan store (`walls`, `windows`, `doors`, `floor_zones`, `furniture`, `mission`)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.store_path = self.data_dir / "house_floorplan_semantic.json"
        self.capture_dir = self.data_dir / "floorplan_capture"
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._default_doc()
        self._load()

    @staticmethod
    def _default_doc() -> dict[str, Any]:
        return {
            "version": SCHEMA_VERSION,
            "frame": FRAME_NAME,
            "house_axis_deg": 0.0,
            "envelope_uv": None,
            "updated_ts": 0.0,
            "walls": [],
            "windows": [],
            "doors": [],
            "floor_zones": [],
            "furniture": [],
            "rooms": {},
            "captures_count": 0,
            "system2_passages": [],
            "non_walkable_features": [],
            "system2_hazards": [],
            "system2_audit": {
                "updates_applied": 0,
                "last_ts": 0.0,
                "last_model": "",
                "last_trigger": "",
                "last_scene_note": "",
                "blind_spot_target": None,
                "removed_ids": {"windows": [], "doors": [], "furniture": []},
            },
            "mission": {
                "armed": False,
                "status": "idle",
                "goal": "Create house floor plan with distinct walls, doors, floor types, and furniture",
                "vantage_queue": [],
                "visited_anchors": [],
                "current_anchor_id": "",
                "current_heading_idx": 0,
                "anchor_start_yaw_deg": 0.0,
                "scans_completed": 0,
                "keyframes_saved": 0,
                "started_ts": 0.0,
                "completed_ts": 0.0,
                "last_note": "",
            },
        }

    def _load(self) -> None:
        if not self.store_path.is_file():
            return
        try:
            loaded = json.loads(self.store_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                return
            base = self._default_doc()
            for k in (
                "version",
                "frame",
                "house_axis_deg",
                "envelope_uv",
                "updated_ts",
                "walls",
                "windows",
                "doors",
                "floor_zones",
                "furniture",
                "rooms",
                "captures_count",
                "system2_passages",
                "non_walkable_features",
                "system2_hazards",
            ):
                if k in loaded:
                    base[k] = loaded[k]
            if isinstance(loaded.get("system2_audit"), dict):
                base["system2_audit"].update(loaded["system2_audit"])
            if isinstance(loaded.get("mission"), dict):
                base["mission"].update(loaded["mission"])
            self._data = base
        except Exception as exc:
            logger.warning("Could not load %s: %s", self.store_path, exc)

    def _save_locked(self) -> None:
        self._data["version"] = SCHEMA_VERSION
        self._data["updated_ts"] = round(time.time(), 3)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        os.replace(tmp, self.store_path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def seed_walls_from_3d_map(self, map_3d: dict[str, Any], *, force: bool = False) -> int:
        """Extract Manhattan-world Frame-A wall segments from `room_3d_map.json`."""
        with self._lock:
            if self._data["walls"] and not force:
                return len(self._data["walls"])
        xyz = decode_3d_map_xyz(map_3d)
        if xyz is None:
            return 0
        arch = extract_manhattan_architecture(xyz, cameras=map_3d.get("cameras"))
        walls = arch["walls"]
        if not walls:
            return 0
        with self._lock:
            self._data["walls"] = walls
            self._data["house_axis_deg"] = arch["house_axis_deg"]
            self._data["envelope_uv"] = arch["envelope_uv"]
            self._save_locked()
        logger.info(
            "Extracted %d Manhattan Frame-A walls (house_axis=%.1f°) from 3D point cloud",
            len(walls),
            arch["house_axis_deg"],
        )
        return len(walls)

    def arm_mission(self, *, armed: bool = True, reset: bool = False, note: str = "") -> dict[str, Any]:
        """Persistently arm, pause, or reset the next-boot house floor plan mapping mission."""
        with self._lock:
            m = self._data["mission"]
            if reset:
                self._data["windows"] = []
                self._data["doors"] = []
                self._data["floor_zones"] = []
                self._data["furniture"] = []
                self._data["rooms"] = {}
                m["vantage_queue"] = []
                m["visited_anchors"] = []
                m["current_anchor_id"] = ""
                m["current_heading_idx"] = 0
                m["anchor_start_yaw_deg"] = 0.0
                m["scans_completed"] = 0
                m["started_ts"] = 0.0
                m["completed_ts"] = 0.0
            m["armed"] = bool(armed)
            if armed:
                if m["status"] in ("idle", "paused", "completed") or reset:
                    m["status"] = "armed"
                if reset:
                    m["visited_anchors"] = []
                m["last_note"] = note or "Armed for next boot — will map walls, windows, doors, floor types, and furniture once Beni stands & locks 6-DoF."
            else:
                if m["status"] != "completed":
                    m["status"] = "paused"
                m["last_note"] = note or "Mapping mission paused by operator."
            self._save_locked()
            return json.loads(json.dumps(m))

    def update_mission(self, **updates: Any) -> dict[str, Any]:
        with self._lock:
            self._data["mission"].update(updates)
            self._save_locked()
            return json.loads(json.dumps(self._data["mission"]))

    def _clamp_inside_envelope_locked(self, x: float, y: float, margin_m: float = 0.22) -> tuple[float, float]:
        env = self._data.get("envelope_uv")
        if not (isinstance(env, list) and len(env) == 4):
            return x, y
        axis = float(self._data.get("house_axis_deg", 0.0))
        u, v = _frame_a_to_uv(x, y, axis)
        u_lo, u_hi, v_lo, v_hi = float(env[0]) + margin_m, float(env[1]) - margin_m, float(env[2]) + margin_m, float(env[3]) - margin_m
        if u_lo < u_hi:
            u = max(u_lo, min(u_hi, u))
        if v_lo < v_hi:
            v = max(v_lo, min(v_hi, v))
        return _uv_to_frame_a(u, v, axis)

    def _snap_yaw_to_manhattan_locked(self, yaw_deg: float) -> float:
        axis = float(self._data.get("house_axis_deg", 0.0))
        candidates = [_wrap_deg(axis + k * 90.0) for k in range(4)]
        return min(candidates, key=lambda c: abs(_wrap_deg(yaw_deg - c)))

    def _snap_furniture_yaw_locked(self, fx: float, fy: float, fallback_yaw: float) -> float:
        """Align furniture long edge parallel to the nearest Manhattan wall within 0.95m, else Manhattan axis."""
        best_dist = 0.95
        best_yaw: float | None = None
        for w in self._data["walls"]:
            dist, _, _ = _point_to_segment_dist(
                fx, fy, float(w["x1_m"]), float(w["y1_m"]), float(w["x2_m"]), float(w["y2_m"])
            )
            if dist < best_dist:
                best_dist = dist
                best_yaw = float(w.get("yaw_deg", fallback_yaw))
        if best_yaw is not None:
            return _wrap_deg(best_yaw)
        return self._snap_yaw_to_manhattan_locked(fallback_yaw)

    def _snap_opening_to_walls_locked(
        self,
        dx: float,
        dy: float,
        fallback_yaw: float,
        *,
        max_snap_dist: float = 0.95,
        exterior_only: bool = False,
    ) -> tuple[float, float, float, bool]:
        """Snap a door/window onto the nearest wall segment; returns `(x, y, wall_yaw, on_wall)`."""
        walls = self._data["walls"]
        if not walls:
            return dx, dy, self._snap_yaw_to_manhattan_locked(fallback_yaw), True
        cand_walls = [w for w in walls if w.get("kind") == "exterior"] if exterior_only else walls
        if exterior_only and not cand_walls:
            cand_walls = walls
        best_dist = max_snap_dist
        best_wall: dict[str, Any] | None = None
        best_proj = (dx, dy)
        for w in cand_walls:
            dist, qx, qy = _point_to_segment_dist(
                dx, dy, float(w["x1_m"]), float(w["y1_m"]), float(w["x2_m"]), float(w["y2_m"])
            )
            if dist < best_dist:
                best_dist = dist
                best_wall = w
                best_proj = (qx, qy)
        if best_wall is None:
            return dx, dy, self._snap_yaw_to_manhattan_locked(fallback_yaw), False
        wall_yaw = float(best_wall.get("yaw_deg", fallback_yaw))
        return best_proj[0], best_proj[1], _wrap_deg(wall_yaw), True

    def ingest_architectural_scan(
        self,
        scan_data: dict[str, Any],
        *,
        pose_x_m: float,
        pose_y_m: float,
        pose_yaw_deg: float,
        sigma_xy_m: float,
        sigma_yaw_deg: float,
        ekf_initialized: bool,
        inliers: int = 0,
        reproj_err_px: float = 0.0,
    ) -> dict[str, Any]:
        """Project a local Gemma-4 architectural scan into Frame A and merge cleanly.

        Strictly rejects unlocalized or high-uncertainty EKF poses so stale/drifted
        observations never corrupt the floor plan.
        """
        if not ekf_initialized or sigma_xy_m > 0.35 or sigma_yaw_deg > 15.0:
            return {
                "accepted": False,
                "reason": "ekf_not_locked",
                "sigma_xy_m": round(float(sigma_xy_m), 3),
                "sigma_yaw_deg": round(float(sigma_yaw_deg), 1),
            }
        if not isinstance(scan_data, dict):
            return {"accepted": False, "reason": "invalid_scan_data"}

        now = time.time()
        room = str(scan_data.get("room") or "unknown").strip().lower()[:40] or "unknown"

        added_doors = 0
        added_windows = 0
        added_zones = 0
        added_furniture = 0

        with self._lock:
            # 1. Update room metadata
            if room != "unknown":
                rkey = re.sub(r"[^a-z0-9]+", "_", room).strip("_") or "room"
                rm = self._data["rooms"].get(rkey)
                if rm is None:
                    rm = {
                        "id": rkey,
                        "name": room.title(),
                        "centroid_x_m": round(pose_x_m, 2),
                        "centroid_y_m": round(pose_y_m, 2),
                        "floor_materials": [],
                        "scans": 0,
                        "last_seen_ts": now,
                    }
                    self._data["rooms"][rkey] = rm
                n_prev = int(rm.get("scans", 0))
                n_new = n_prev + 1
                rm["centroid_x_m"] = round((float(rm["centroid_x_m"]) * n_prev + pose_x_m) / n_new, 2)
                rm["centroid_y_m"] = round((float(rm["centroid_y_m"]) * n_prev + pose_y_m) / n_new, 2)
                rm["scans"] = n_new
                rm["last_seen_ts"] = round(now, 3)

            # 2. Floor zones (floor directly ahead of paws + visible floor transitions, clamped inside house!)
            floor_samples: list[dict[str, Any]] = []
            under = _normalize_floor_material(scan_data.get("floor_under_robot"))
            if under != "other":
                rad_front = math.radians(pose_yaw_deg)
                fx, fy = self._clamp_inside_envelope_locked(
                    pose_x_m + 0.45 * math.cos(rad_front),
                    pose_y_m + 0.45 * math.sin(rad_front),
                    margin_m=0.30,
                )
                floor_samples.append({"material": under, "x_m": fx, "y_m": fy, "radius_m": 0.70})
            for fz in (scan_data.get("floor_zones") or [])[:4]:
                if not isinstance(fz, dict):
                    continue
                mat = _normalize_floor_material(fz.get("material"))
                if mat == "other":
                    continue
                bx = max(-1.0, min(1.0, float(fz.get("bearing_x", 0.0))))
                dist = max(0.35, min(3.8, float(fz.get("approx_dist_m", 1.2))))
                rad = math.radians(_wrap_deg(pose_yaw_deg - bx * CAMERA_HALF_FOV_DEG))
                fx, fy = self._clamp_inside_envelope_locked(
                    pose_x_m + dist * math.cos(rad),
                    pose_y_m + dist * math.sin(rad),
                    margin_m=0.30,
                )
                floor_samples.append(
                    {
                        "material": mat,
                        "x_m": fx,
                        "y_m": fy,
                        "radius_m": max(0.45, min(1.4, float(fz.get("radius_m", 0.8)))),
                    }
                )

            for fs in floor_samples:
                mat = fs["material"]
                fx, fy, fr = float(fs["x_m"]), float(fs["y_m"]), float(fs["radius_m"])
                if room != "unknown":
                    rkey = re.sub(r"[^a-z0-9]+", "_", room).strip("_")
                    if rkey in self._data["rooms"] and mat not in self._data["rooms"][rkey]["floor_materials"]:
                        self._data["rooms"][rkey]["floor_materials"].append(mat)
                matched_z = None
                best_d = 1.55
                for existing in self._data["floor_zones"]:
                    if existing.get("material") != mat:
                        continue
                    d = math.hypot(float(existing["x_m"]) - fx, float(existing["y_m"]) - fy)
                    if d < best_d:
                        best_d = d
                        matched_z = existing
                if matched_z is not None:
                    obs = int(matched_z.get("observations", 1))
                    n_obs = obs + 1
                    matched_z["x_m"] = round((float(matched_z["x_m"]) * obs + fx) / n_obs, 3)
                    matched_z["y_m"] = round((float(matched_z["y_m"]) * obs + fy) / n_obs, 3)
                    matched_z["radius_m"] = round(min(1.55, max(float(matched_z["radius_m"]), fr, 0.55 + 0.08 * min(n_obs, 8))), 2)
                    matched_z["observations"] = n_obs
                    matched_z["last_seen_ts"] = round(now, 3)
                else:
                    zid = f"floor_{len(self._data['floor_zones']) + 1:02d}"
                    self._data["floor_zones"].append(
                        {
                            "id": zid,
                            "material": mat,
                            "room": room,
                            "x_m": round(fx, 3),
                            "y_m": round(fy, 3),
                            "radius_m": round(fr, 2),
                            "observations": 1,
                            "last_seen_ts": round(now, 3),
                        }
                    )
                    added_zones += 1

            # 3. Windows (explicit + redirected raised sliding-glass detections)
            win_inputs: list[dict[str, Any]] = [w for w in (scan_data.get("windows") or [])[:3] if isinstance(w, dict)]

            # 4. Walkable Doors (projected + snapped onto nearest Manhattan wall!)
            for dr in (scan_data.get("doors") or [])[:4]:
                if not isinstance(dr, dict):
                    continue
                label = str(dr.get("label") or "").strip()
                if not label or _is_bogus_label(label):
                    continue
                lbl_l = label.lower()
                # Redirect raised windows / sliding glass misclassified as doors into the windows layer!
                if any(w in lbl_l for w in _WINDOW_WORDS):
                    win_inputs.append(
                        {
                            "label": label.replace("door", "window"),
                            "bearing_x": dr.get("bearing_x", 0.0),
                            "approx_dist_m": dr.get("approx_dist_m", 2.0),
                            "width_m": dr.get("width_m", 1.6),
                        }
                    )
                    continue
                if any(w in lbl_l for w in _NON_DOOR_WORDS):
                    continue
                state = str(dr.get("state") or "unknown").strip().lower()
                if state not in ("open", "closed", "obstructed", "unknown"):
                    state = "unknown"
                bx = max(-1.0, min(1.0, float(dr.get("bearing_x", 0.0))))
                dist = max(0.45, min(4.2, float(dr.get("approx_dist_m", 1.8))))
                width_m = max(0.65, min(1.60, float(dr.get("width_m", 0.85))))
                connects = str(dr.get("connects") or "unknown").strip().lower()[:32]
                world_bearing = _wrap_deg(pose_yaw_deg - bx * CAMERA_HALF_FOV_DEG)
                rad = math.radians(world_bearing)
                raw_x = pose_x_m + dist * math.cos(rad)
                raw_y = pose_y_m + dist * math.sin(rad)
                dx, dy, wall_yaw, on_wall = self._snap_opening_to_walls_locked(raw_x, raw_y, _wrap_deg(world_bearing + 90.0))
                if not on_wall:
                    continue

                matched_d = None
                best_dd = 1.15
                for existing in self._data["doors"]:
                    if _angle_diff_180(existing.get("wall_yaw_deg", wall_yaw), wall_yaw) > 25.0:
                        continue
                    d = math.hypot(float(existing["x_m"]) - dx, float(existing["y_m"]) - dy)
                    same_lbl = str(existing.get("label", "")).lower() == lbl_l
                    if d < best_dd or (same_lbl and d < 1.45):
                        best_dd = d
                        matched_d = existing
                if matched_d is not None:
                    obs = int(matched_d.get("observations", 1))
                    n_obs = obs + 1
                    mx = (float(matched_d["x_m"]) * obs + dx) / n_obs
                    my = (float(matched_d["y_m"]) * obs + dy) / n_obs
                    sx, sy, swy, _ = self._snap_opening_to_walls_locked(mx, my, wall_yaw)
                    matched_d["x_m"] = round(sx, 3)
                    matched_d["y_m"] = round(sy, 3)
                    matched_d["width_m"] = round((float(matched_d["width_m"]) * obs + width_m) / n_obs, 2)
                    matched_d["wall_yaw_deg"] = round(swy, 1)
                    if state != "unknown":
                        matched_d["state"] = state
                    if connects != "unknown" and connects not in matched_d.get("connects", []):
                        matched_d.setdefault("connects", []).append(connects)
                    matched_d["observations"] = n_obs
                    matched_d["confidence"] = round(min(0.98, 0.55 + 0.12 * n_obs), 2)
                    matched_d["last_seen_ts"] = round(now, 3)
                else:
                    did = f"door_{len(self._data['doors']) + 1:02d}"
                    conn_list = [room] if room != "unknown" else []
                    if connects != "unknown" and connects not in conn_list:
                        conn_list.append(connects)
                    self._data["doors"].append(
                        {
                            "id": did,
                            "label": label[:48],
                            "room": room,
                            "x_m": round(dx, 3),
                            "y_m": round(dy, 3),
                            "wall_yaw_deg": round(wall_yaw, 1),
                            "width_m": round(width_m, 2),
                            "state": state,
                            "connects": conn_list,
                            "observations": 1,
                            "confidence": 0.67,
                            "last_seen_ts": round(now, 3),
                        }
                    )
                    added_doors += 1

            # Ingest windows snapped strictly onto exterior walls
            for wn in win_inputs:
                wlabel = str(wn.get("label") or "window").strip()[:48]
                if _is_bogus_label(wlabel):
                    continue
                bx = max(-1.0, min(1.0, float(wn.get("bearing_x", 0.0))))
                dist = max(0.6, min(4.2, float(wn.get("approx_dist_m", 2.0))))
                width_m = max(0.7, min(2.8, float(wn.get("width_m", 1.8))))
                world_bearing = _wrap_deg(pose_yaw_deg - bx * CAMERA_HALF_FOV_DEG)
                rad = math.radians(world_bearing)
                wx, wy, wyaw, w_on_wall = self._snap_opening_to_walls_locked(
                    pose_x_m + dist * math.cos(rad),
                    pose_y_m + dist * math.sin(rad),
                    _wrap_deg(world_bearing + 90.0),
                    max_snap_dist=1.20,
                    exterior_only=True,
                )
                if not w_on_wall:
                    continue
                matched_w = None
                best_wd = 1.65
                for existing in self._data["windows"]:
                    if _angle_diff_180(existing.get("wall_yaw_deg", wyaw), wyaw) > 25.0:
                        continue
                    d = math.hypot(float(existing["x_m"]) - wx, float(existing["y_m"]) - wy)
                    if d < best_wd:
                        best_wd = d
                        matched_w = existing
                if matched_w is not None:
                    obs = int(matched_w.get("observations", 1))
                    n_obs = obs + 1
                    mx = (float(matched_w["x_m"]) * obs + wx) / n_obs
                    my = (float(matched_w["y_m"]) * obs + wy) / n_obs
                    sx, sy, swy, _ = self._snap_opening_to_walls_locked(
                        mx, my, wyaw, max_snap_dist=1.20, exterior_only=True
                    )
                    matched_w["x_m"] = round(sx, 3)
                    matched_w["y_m"] = round(sy, 3)
                    matched_w["width_m"] = round((float(matched_w["width_m"]) * obs + width_m) / n_obs, 2)
                    matched_w["wall_yaw_deg"] = round(swy, 1)
                    matched_w["observations"] = n_obs
                    matched_w["last_seen_ts"] = round(now, 3)
                else:
                    wid = f"win_{len(self._data['windows']) + 1:02d}"
                    self._data["windows"].append(
                        {
                            "id": wid,
                            "label": wlabel,
                            "room": room,
                            "x_m": round(wx, 3),
                            "y_m": round(wy, 3),
                            "wall_yaw_deg": round(wyaw, 1),
                            "width_m": round(width_m, 2),
                            "observations": 1,
                            "last_seen_ts": round(now, 3),
                        }
                    )
                    added_windows += 1

            # 5. Furniture footprints (clamped inside Manhattan envelope & axis-aligned!)
            for fn in (scan_data.get("furniture") or [])[:6]:
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "").strip().lower()[:48]
                if not name or _is_bogus_label(name) or any(w in name for w in _NON_FURNITURE_WORDS):
                    continue
                cat = _normalize_furniture_category(fn.get("category"), name)
                bx = max(-1.0, min(1.0, float(fn.get("bearing_x", 0.0))))
                dist = max(0.45, min(3.8, float(fn.get("approx_dist_m", 1.8))))
                w_m = max(0.30, min(2.6, float(fn.get("w_m", 1.0))))
                d_m = max(0.25, min(1.4, float(fn.get("d_m", 0.55))))
                h_cls = str(fn.get("height_class") or "medium").strip().lower()
                if h_cls not in ("low", "medium", "tall"):
                    h_cls = "medium"
                world_bearing = _wrap_deg(pose_yaw_deg - bx * CAMERA_HALF_FOV_DEG)
                rad = math.radians(world_bearing)
                center_dist = dist + 0.25 * d_m
                raw_fx = pose_x_m + center_dist * math.cos(rad)
                raw_fy = pose_y_m + center_dist * math.sin(rad)
                fx, fy = self._clamp_inside_envelope_locked(raw_fx, raw_fy, margin_m=max(0.28, 0.45 * d_m))
                yaw_deg = self._snap_furniture_yaw_locked(fx, fy, _wrap_deg(world_bearing + 90.0))

                matched_f = None
                cat_merge_d = 1.75 if cat == "sofa" else 1.25
                best_fd = max(cat_merge_d, 1.65)
                for existing in self._data["furniture"]:
                    d = math.hypot(float(existing["x_m"]) - fx, float(existing["y_m"]) - fy)
                    same_cat = existing.get("category") == cat
                    same_name = existing.get("name") == name
                    if (same_cat and d < min(best_fd, cat_merge_d)) or (same_name and d < min(best_fd, 1.65)):
                        best_fd = d
                        matched_f = existing
                if matched_f is not None:
                    obs = int(matched_f.get("observations", 1))
                    n_obs = obs + 1
                    matched_f["x_m"] = round((float(matched_f["x_m"]) * obs + fx) / n_obs, 3)
                    matched_f["y_m"] = round((float(matched_f["y_m"]) * obs + fy) / n_obs, 3)
                    matched_f["w_m"] = round((float(matched_f["w_m"]) * obs + w_m) / n_obs, 2)
                    matched_f["d_m"] = round((float(matched_f["d_m"]) * obs + d_m) / n_obs, 2)
                    matched_f["observations"] = n_obs
                    matched_f["confidence"] = round(min(0.98, 0.52 + 0.12 * n_obs), 2)
                    matched_f["last_seen_ts"] = round(now, 3)
                else:
                    fid = f"furn_{len(self._data['furniture']) + 1:02d}"
                    self._data["furniture"].append(
                        {
                            "id": fid,
                            "name": name,
                            "category": cat,
                            "room": room,
                            "x_m": round(fx, 3),
                            "y_m": round(fy, 3),
                            "w_m": round(w_m, 2),
                            "d_m": round(d_m, 2),
                            "yaw_deg": round(yaw_deg, 1),
                            "height_class": h_cls,
                            "observations": 1,
                            "confidence": 0.64,
                            "last_seen_ts": round(now, 3),
                        }
                    )
                    added_furniture += 1

            self._data["mission"]["scans_completed"] = int(self._data["mission"].get("scans_completed", 0)) + 1
            if (self._data["mission"]["scans_completed"] % 16) == 0:
                self._consolidate_locked(prune_noise=True)
            self._save_locked()

        return {
            "accepted": True,
            "room": room,
            "added_doors": added_doors,
            "added_windows": added_windows,
            "added_floor_zones": added_zones,
            "added_furniture": added_furniture,
            "totals": {
                "walls": len(self._data["walls"]),
                "windows": len(self._data["windows"]),
                "doors": len(self._data["doors"]),
                "floor_zones": len(self._data["floor_zones"]),
                "furniture": len(self._data["furniture"]),
            },
            "inliers": int(inliers),
            "reproj_err_px": round(float(reproj_err_px), 2),
        }

    def consolidate_semantics(self, *, prune_noise: bool = True) -> dict[str, Any]:
        """Agglomeratively merge duplicate windows, doors, floor zones, and furniture & strip bogus labels."""
        with self._lock:
            before = {
                "windows": len(self._data.get("windows", [])),
                "doors": len(self._data.get("doors", [])),
                "floor_zones": len(self._data.get("floor_zones", [])),
                "furniture": len(self._data.get("furniture", [])),
            }
            self._consolidate_locked(prune_noise=prune_noise)
            self._save_locked()
            after = {
                "windows": len(self._data.get("windows", [])),
                "doors": len(self._data.get("doors", [])),
                "floor_zones": len(self._data.get("floor_zones", [])),
                "furniture": len(self._data.get("furniture", [])),
            }
        return {"before": before, "after": after}

    def _consolidate_locked(self, *, prune_noise: bool = True) -> None:
        scans = int(self._data.get("mission", {}).get("scans_completed", 0))
        mature = prune_noise and scans >= 12
        very_mature = prune_noise and scans >= 24

        # 1. Windows: filter bogus phrases, snap strictly to exterior walls, merge same-wall windows <= 1.85m
        raw_wins = sorted(
            [w for w in self._data.get("windows", []) if not _is_bogus_label(w.get("label"))],
            key=lambda x: int(x.get("observations", 1)),
            reverse=True,
        )
        merged_wins: list[dict[str, Any]] = []
        for w in raw_wins:
            wx, wy, wyaw, ok = self._snap_opening_to_walls_locked(
                float(w["x_m"]), float(w["y_m"]), float(w.get("wall_yaw_deg", 0.0)), max_snap_dist=1.10, exterior_only=True
            )
            if not ok:
                continue
            wobs = int(w.get("observations", 1))
            ww = float(w.get("width_m", 1.8))
            hit = None
            for ex in merged_wins:
                if _angle_diff_180(ex["wall_yaw_deg"], wyaw) <= 20.0 and math.hypot(ex["x_m"] - wx, ex["y_m"] - wy) <= 1.85:
                    hit = ex
                    break
            if hit is not None:
                o1 = int(hit["observations"])
                tot = o1 + wobs
                mx = (hit["x_m"] * o1 + wx * wobs) / tot
                my = (hit["y_m"] * o1 + wy * wobs) / tot
                sx, sy, swy, _ = self._snap_opening_to_walls_locked(mx, my, wyaw, max_snap_dist=1.20, exterior_only=True)
                hit["x_m"], hit["y_m"], hit["wall_yaw_deg"] = round(sx, 3), round(sy, 3), round(swy, 1)
                hit["width_m"] = round(min(2.8, max(float(hit["width_m"]), ww, math.hypot(hit["x_m"] - wx, hit["y_m"] - wy) + 0.8)), 2)
                hit["observations"] = tot
                hit["last_seen_ts"] = max(float(hit.get("last_seen_ts", 0)), float(w.get("last_seen_ts", 0)))
            else:
                item = dict(w)
                item["x_m"], item["y_m"], item["wall_yaw_deg"] = round(wx, 3), round(wy, 3), round(wyaw, 1)
                item["observations"] = wobs
                merged_wins.append(item)
        if mature:
            merged_wins = [w for w in merged_wins if int(w.get("observations", 1)) >= 2]
        for i, w in enumerate(merged_wins, 1):
            w["id"] = f"win_{i:02d}"
        self._data["windows"] = merged_wins

        # 2. Doors: filter bogus phrases, suppress fake doors on top of stronger exterior windows, merge <= 1.25m
        raw_doors = sorted(
            [
                d
                for d in self._data.get("doors", [])
                if not _is_bogus_label(d.get("label"))
                and not any(tok in str(d.get("label", "")).lower() for tok in _NON_DOOR_WORDS)
                and not any(tok in str(d.get("label", "")).lower() for tok in _WINDOW_WORDS)
            ],
            key=lambda x: int(x.get("observations", 1)),
            reverse=True,
        )
        merged_doors: list[dict[str, Any]] = []
        for d in raw_doors:
            dx, dy, dyaw, ok = self._snap_opening_to_walls_locked(
                float(d["x_m"]), float(d["y_m"]), float(d.get("wall_yaw_deg", 0.0)), max_snap_dist=0.95
            )
            if not ok:
                continue
            dobs = int(d.get("observations", 1))
            # Reject fake door directly overlapping a stronger exterior window on the same wall
            on_window = any(
                _angle_diff_180(w["wall_yaw_deg"], dyaw) <= 20.0
                and math.hypot(w["x_m"] - dx, w["y_m"] - dy) <= 0.90
                and int(w.get("observations", 1)) >= dobs
                for w in merged_wins
            )
            if on_window:
                continue
            hit = None
            for ex in merged_doors:
                if _angle_diff_180(ex["wall_yaw_deg"], dyaw) <= 20.0 and math.hypot(ex["x_m"] - dx, ex["y_m"] - dy) <= 1.25:
                    hit = ex
                    break
            if hit is not None:
                o1 = int(hit["observations"])
                tot = o1 + dobs
                mx = (hit["x_m"] * o1 + dx * dobs) / tot
                my = (hit["y_m"] * o1 + dy * dobs) / tot
                sx, sy, swy, _ = self._snap_opening_to_walls_locked(mx, my, dyaw, max_snap_dist=1.0)
                hit["x_m"], hit["y_m"], hit["wall_yaw_deg"] = round(sx, 3), round(sy, 3), round(swy, 1)
                hit["width_m"] = round((float(hit["width_m"]) * o1 + float(d.get("width_m", 0.85)) * dobs) / tot, 2)
                hit["observations"] = tot
                hit["confidence"] = round(min(0.98, 0.55 + 0.12 * tot), 2)
                for c_rm in d.get("connects") or []:
                    if c_rm not in hit.get("connects", []):
                        hit.setdefault("connects", []).append(c_rm)
                hit["last_seen_ts"] = max(float(hit.get("last_seen_ts", 0)), float(d.get("last_seen_ts", 0)))
            else:
                item = dict(d)
                item["x_m"], item["y_m"], item["wall_yaw_deg"] = round(dx, 3), round(dy, 3), round(dyaw, 1)
                item["observations"] = dobs
                merged_doors.append(item)
        if mature:
            merged_doors = [d for d in merged_doors if int(d.get("observations", 1)) >= 2]
        for i, d in enumerate(merged_doors, 1):
            d["id"] = f"door_{i:02d}"
        self._data["doors"] = merged_doors

        # 3. Floor zones: merge same-material zones within 1.85m into crisp distinct surface regions
        raw_floors = sorted(
            [f for f in self._data.get("floor_zones", []) if _normalize_floor_material(f.get("material")) != "other"],
            key=lambda x: int(x.get("observations", 1)),
            reverse=True,
        )
        merged_floors: list[dict[str, Any]] = []
        for f in raw_floors:
            mat = _normalize_floor_material(f.get("material"))
            fx, fy = self._clamp_inside_envelope_locked(float(f["x_m"]), float(f["y_m"]), margin_m=0.35)
            fobs = int(f.get("observations", 1))
            fr = float(f.get("radius_m", 0.85))
            hit = None
            for ex in merged_floors:
                if ex["material"] == mat and math.hypot(ex["x_m"] - fx, ex["y_m"] - fy) <= 1.85:
                    hit = ex
                    break
            if hit is not None:
                o1 = int(hit["observations"])
                tot = o1 + fobs
                hit["x_m"] = round((hit["x_m"] * o1 + fx * fobs) / tot, 3)
                hit["y_m"] = round((hit["y_m"] * o1 + fy * fobs) / tot, 3)
                hit["radius_m"] = round(min(1.75, max(float(hit["radius_m"]), fr)), 2)
                hit["observations"] = tot
                hit["last_seen_ts"] = max(float(hit.get("last_seen_ts", 0)), float(f.get("last_seen_ts", 0)))
            else:
                item = dict(f)
                item["material"] = mat
                item["x_m"], item["y_m"] = round(fx, 3), round(fy, 3)
                item["observations"] = fobs
                merged_floors.append(item)
        if very_mature:
            merged_floors = [f for f in merged_floors if int(f.get("observations", 1)) >= 3 or f["material"] not in ("grey_rug", "dark_carpet")]
        for i, f in enumerate(merged_floors, 1):
            f["id"] = f"floor_{i:02d}"
        self._data["floor_zones"] = merged_floors

        # 4. Furniture: filter bogus labels, merge same-category/name clusters, seat parallel to walls!
        raw_furn = sorted(
            [
                fn
                for fn in self._data.get("furniture", [])
                if not _is_bogus_label(fn.get("name"))
                and not any(tok in str(fn.get("name", "")).lower() for tok in _NON_FURNITURE_WORDS)
            ],
            key=lambda x: int(x.get("observations", 1)),
            reverse=True,
        )
        merged_furn: list[dict[str, Any]] = []
        for fn in raw_furn:
            name = str(fn.get("name") or "").strip().lower()[:48]
            cat = _normalize_furniture_category(fn.get("category"), name)
            fw = float(fn.get("w_m", 1.0))
            fd = float(fn.get("d_m", 0.55))
            fx, fy = self._clamp_inside_envelope_locked(float(fn["x_m"]), float(fn["y_m"]), margin_m=max(0.30, 0.45 * fd))
            fobs = int(fn.get("observations", 1))
            merge_cat_d = 1.95 if cat == "sofa" else 1.35
            merge_name_d = 2.10 if cat == "sofa" else 1.75
            hit = None
            for ex in merged_furn:
                d = math.hypot(ex["x_m"] - fx, ex["y_m"] - fy)
                if (ex["category"] == cat and d <= merge_cat_d) or (ex["name"] == name and d <= merge_name_d):
                    hit = ex
                    break
            if hit is not None:
                o1 = int(hit["observations"])
                tot = o1 + fobs
                nx = (hit["x_m"] * o1 + fx * fobs) / tot
                ny = (hit["y_m"] * o1 + fy * fobs) / tot
                nx, ny = self._clamp_inside_envelope_locked(nx, ny, margin_m=max(0.30, 0.45 * float(hit["d_m"])))
                hit["x_m"], hit["y_m"] = round(nx, 3), round(ny, 3)
                hit["w_m"] = round((float(hit["w_m"]) * o1 + fw * fobs) / tot, 2)
                hit["d_m"] = round((float(hit["d_m"]) * o1 + fd * fobs) / tot, 2)
                hit["yaw_deg"] = round(self._snap_furniture_yaw_locked(nx, ny, float(hit.get("yaw_deg", 0.0))), 1)
                hit["observations"] = tot
                hit["confidence"] = round(min(0.98, 0.52 + 0.12 * tot), 2)
                hit["last_seen_ts"] = max(float(hit.get("last_seen_ts", 0)), float(fn.get("last_seen_ts", 0)))
            else:
                item = dict(fn)
                item["name"] = name
                item["category"] = cat
                item["x_m"], item["y_m"] = round(fx, 3), round(fy, 3)
                item["yaw_deg"] = round(self._snap_furniture_yaw_locked(fx, fy, float(fn.get("yaw_deg", 0.0))), 1)
                item["observations"] = fobs
                merged_furn.append(item)
        if very_mature:
            merged_furn = [f for f in merged_furn if int(f.get("observations", 1)) >= 4]
        elif mature:
            merged_furn = [f for f in merged_furn if int(f.get("observations", 1)) >= 2]
        merged_furn.sort(key=lambda x: int(x.get("observations", 1)), reverse=True)
        merged_furn = merged_furn[:14]
        for i, fn in enumerate(merged_furn, 1):
            fn["id"] = f"furn_{i:02d}"
        self._data["furniture"] = merged_furn

    def apply_system2_update(
        self,
        parsed: dict[str, Any],
        *,
        source_model: str = "gemini-4-neon:low",
        trigger_reason: str = "background",
    ) -> dict[str, Any]:
        """Apply a pose-grounded System-2 spatial audit & semantic update without altering 3D walls."""
        if not isinstance(parsed, dict):
            return {"ok": False, "pruned_counts": {}}

        with self._lock:
            now_ts = round(time.time(), 3)
            axis_deg = float(self._data.get("house_axis_deg") or 0.0)
            axis_rad = math.radians(axis_deg)
            vx, vy = math.cos(axis_rad), math.sin(axis_rad)
            ux, uy = math.sin(axis_rad), -math.cos(axis_rad)

            def uv_to_xy(u_m: float, v_m: float) -> tuple[float, float]:
                return (round(u_m * ux + v_m * vx, 3), round(u_m * uy + v_m * vy, 3))

            removals = parsed.get("audit_removals") if isinstance(parsed.get("audit_removals"), dict) else {}
            pruned_counts = {"windows": 0, "doors": 0, "furniture": 0}
            audit = self._data.setdefault("system2_audit", {})
            rem_log = audit.setdefault("removed_ids", {"windows": [], "doors": [], "furniture": []})

            # 1. Prune System-1 hallucinations explicitly disproved by System 2
            for field_name in ("windows", "doors", "furniture"):
                rem_items = removals.get(field_name) or []
                rem_ids = {
                    str(item.get("id") if isinstance(item, dict) else item).strip()
                    for item in rem_items
                    if (item.get("id") if isinstance(item, dict) else item)
                }
                if not rem_ids:
                    continue
                before = list(self._data.get(field_name) or [])
                kept = [entry for entry in before if str(entry.get("id") or "") not in rem_ids]
                removed_now = [str(entry.get("id") or "") for entry in before if str(entry.get("id") or "") in rem_ids]
                if removed_now:
                    self._data[field_name] = kept
                    pruned_counts[field_name] = len(removed_now)
                    prev_rem = list(rem_log.get(field_name) or [])
                    for rid in removed_now:
                        if rid not in prev_rem:
                            prev_rem.append(rid)
                    rem_log[field_name] = prev_rem[-40:]

            # 2. Merge verified walkable passages (stored in system2_passages & synced to doors)
            passages_in = parsed.get("verified_passages") or []
            existing_passages = list(self._data.get("system2_passages") or [])
            passages_added = 0
            for p in passages_in:
                if not isinstance(p, dict):
                    continue
                name = str(p.get("name") or "").strip()
                if not name or _is_bogus_label(name):
                    continue
                try:
                    u_m, v_m = float(p.get("u_m", 0.0)), float(p.get("v_m", 0.0))
                except (TypeError, ValueError):
                    continue
                px, py = uv_to_xy(u_m, v_m)
                state = str(p.get("state") or "open").strip().lower()
                if state not in ("open", "closed", "obstructed"):
                    state = "open"
                connects = [str(c).strip().lower() for c in (p.get("connects") or []) if str(c).strip()]
                hit = None
                for ep in existing_passages:
                    if math.hypot(float(ep.get("x_m", 0.0)) - px, float(ep.get("y_m", 0.0)) - py) <= 0.75:
                        hit = ep
                        break
                if hit is not None:
                    hit["name"] = name
                    hit["state"] = state
                    hit["connects"] = connects or hit.get("connects", [])
                    hit["x_m"], hit["y_m"] = px, py
                    hit["u_m"], hit["v_m"] = round(u_m, 2), round(v_m, 2)
                    hit["updated_ts"] = now_ts
                    hit["source"] = source_model
                else:
                    existing_passages.append(
                        {
                            "id": f"s2_pass_{len(existing_passages) + 1:02d}",
                            "name": name,
                            "state": state,
                            "connects": connects,
                            "x_m": px,
                            "y_m": py,
                            "u_m": round(u_m, 2),
                            "v_m": round(v_m, 2),
                            "updated_ts": now_ts,
                            "source": source_model,
                        }
                    )
                    passages_added += 1
            self._data["system2_passages"] = existing_passages[:16]

            # 3. Merge non-walkable architectural features (e.g. raised pass-through cutout above sofa)
            nw_in = parsed.get("non_walkable_features") or []
            existing_nw = list(self._data.get("non_walkable_features") or [])
            for nw in nw_in:
                if not isinstance(nw, dict):
                    continue
                name = str(nw.get("name") or "").strip()
                if not name:
                    continue
                try:
                    u_m, v_m = float(nw.get("u_m", 0.0)), float(nw.get("v_m", 0.0))
                except (TypeError, ValueError):
                    continue
                nx, ny = uv_to_xy(u_m, v_m)
                hit = next(
                    (e for e in existing_nw if math.hypot(float(e.get("x_m", 0.0)) - nx, float(e.get("y_m", 0.0)) - ny) <= 0.75),
                    None,
                )
                entry = {
                    "name": name,
                    "reason": str(nw.get("reason") or nw.get("why_not_walkable") or "non-walkable"),
                    "x_m": nx,
                    "y_m": ny,
                    "u_m": round(u_m, 2),
                    "v_m": round(v_m, 2),
                    "updated_ts": now_ts,
                }
                if hit is not None:
                    hit.update(entry)
                else:
                    existing_nw.append(entry)
            self._data["non_walkable_features"] = existing_nw[:16]

            # 4. Merge deduplicated System-2 furniture updates (with `blocks_floor` flag!)
            furn_in = parsed.get("furniture_updates") or []
            existing_furn = list(self._data.get("furniture") or [])
            furn_merged = 0
            for fn in furn_in:
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "").strip().lower()
                if not name or _is_bogus_label(name):
                    continue
                cat = str(fn.get("category") or "other").strip().lower()
                if cat not in _VALID_FURNITURE_CATEGORIES:
                    cat = "shelf" if "shelf" in name or "bookcase" in name else "fixture"
                try:
                    u_m, v_m = float(fn.get("u_m", 0.0)), float(fn.get("v_m", 0.0))
                except (TypeError, ValueError):
                    continue
                fx, fy = uv_to_xy(u_m, v_m)
                w_m = round(max(0.3, min(3.2, float(fn.get("w_m", 1.0) or 1.0))), 2)
                d_m = round(max(0.2, min(2.0, float(fn.get("d_m", 0.55) or 0.55))), 2)
                blocks_floor = bool(fn.get("blocks_floor", True))
                room = str(fn.get("room") or parsed.get("room") or "living room").strip().lower()

                hit = None
                for ef in existing_furn:
                    same_cat = str(ef.get("category") or "").lower() == cat
                    dist = math.hypot(float(ef.get("x_m", 0.0)) - fx, float(ef.get("y_m", 0.0)) - fy)
                    if (same_cat and dist <= 0.95) or dist <= 0.55:
                        hit = ef
                        break
                if hit is not None:
                    hit["name"] = name
                    hit["category"] = cat
                    hit["room"] = room
                    hit["x_m"], hit["y_m"] = fx, fy
                    hit["w_m"], hit["d_m"] = w_m, d_m
                    hit["blocks_floor"] = blocks_floor
                    hit["source"] = source_model
                    hit["last_seen_ts"] = now_ts
                    hit["confidence"] = round(max(float(hit.get("confidence", 0.85)), 0.92), 2)
                else:
                    existing_furn.append(
                        {
                            "id": f"furn_s2_{len(existing_furn) + 1:02d}",
                            "name": name,
                            "category": cat,
                            "room": room,
                            "x_m": fx,
                            "y_m": fy,
                            "w_m": w_m,
                            "d_m": d_m,
                            "yaw_deg": round(axis_deg, 1),
                            "height_class": "overhead" if not blocks_floor else "medium",
                            "blocks_floor": blocks_floor,
                            "observations": 10,
                            "confidence": 0.92,
                            "source": source_model,
                            "last_seen_ts": now_ts,
                        }
                    )
                furn_merged += 1
            self._data["furniture"] = existing_furn[:18]

            # 5. Merge floor zones (captures cream_tile & timber cleanly!)
            fz_in = parsed.get("floor_zones") or []
            existing_fz = list(self._data.get("floor_zones") or [])
            for fz in fz_in:
                if not isinstance(fz, dict):
                    continue
                mat = _normalize_floor_material(fz.get("material"))
                if mat == "other":
                    continue
                try:
                    u_m, v_m = float(fz.get("u_m", 0.0)), float(fz.get("v_m", 0.0))
                except (TypeError, ValueError):
                    continue
                fx, fy = uv_to_xy(u_m, v_m)
                room = str(fz.get("room") or parsed.get("room") or "living room").strip().lower()
                hit = next(
                    (
                        e
                        for e in existing_fz
                        if str(e.get("material")) == mat
                        and math.hypot(float(e.get("x_m", 0.0)) - fx, float(e.get("y_m", 0.0)) - fy) <= 1.25
                    ),
                    None,
                )
                if hit is not None:
                    hit["room"] = room
                    hit["last_seen_ts"] = now_ts
                    hit["observations"] = int(hit.get("observations", 1)) + 5
                else:
                    existing_fz.append(
                        {
                            "id": f"floor_s2_{len(existing_fz) + 1:02d}",
                            "material": mat,
                            "room": room,
                            "x_m": fx,
                            "y_m": fy,
                            "radius_m": 1.1,
                            "observations": 10,
                            "source": source_model,
                            "last_seen_ts": now_ts,
                        }
                    )
            self._data["floor_zones"] = existing_fz[:12]

            # 6. Record recent floor-level robot hazards
            hz_in = parsed.get("robot_hazards") or []
            existing_hz = list(self._data.get("system2_hazards") or [])
            for hz in hz_in:
                if not isinstance(hz, dict):
                    continue
                desc = str(hz.get("hazard") or "").strip()
                if not desc:
                    continue
                try:
                    u_m, v_m = float(hz.get("u_m", 0.0)), float(hz.get("v_m", 0.0))
                except (TypeError, ValueError):
                    u_m, v_m = 0.0, 0.0
                hx, hy = uv_to_xy(u_m, v_m)
                existing_hz.append(
                    {"hazard": desc, "x_m": hx, "y_m": hy, "u_m": round(u_m, 2), "v_m": round(v_m, 2), "ts": now_ts}
                )
            self._data["system2_hazards"] = existing_hz[-20:]

            # Update audit header
            audit["updates_applied"] = int(audit.get("updates_applied", 0)) + 1
            audit["last_ts"] = now_ts
            audit["last_model"] = source_model
            audit["last_trigger"] = trigger_reason
            audit["last_scene_note"] = str(parsed.get("scene_note") or "")
            bs = parsed.get("blind_spot_target")
            if isinstance(bs, dict) and "u_m" in bs and "v_m" in bs:
                try:
                    bx, by = uv_to_xy(float(bs["u_m"]), float(bs["v_m"]))
                    audit["blind_spot_target"] = {
                        "x_m": bx,
                        "y_m": by,
                        "u_m": round(float(bs["u_m"]), 2),
                        "v_m": round(float(bs["v_m"]), 2),
                        "reason": str(bs.get("reason") or ""),
                    }
                except (TypeError, ValueError):
                    pass

            self._save_locked()
            return {
                "ok": True,
                "pruned_counts": pruned_counts,
                "passages_added": passages_added,
                "furniture_merged": furn_merged,
                "total_windows": len(self._data["windows"]),
                "total_doors": len(self._data["doors"]),
                "total_passages": len(self._data["system2_passages"]),
                "total_furniture": len(self._data["furniture"]),
            }

    def save_capture_keyframe(
        self,
        jpeg_bytes: bytes,
        *,
        pose_x_m: float,
        pose_y_m: float,
        pose_z_m: float,
        pose_yaw_deg: float,
        room: str,
        anchor_id: str,
        heading_idx: int,
        inliers: int = 0,
    ) -> str:
        """Save pose-tagged FPV keyframe + JSON sidecar to `data/floorplan_capture/` for 3D map expansion."""
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        stem = f"fp_{stamp}_{anchor_id}_h{heading_idx}"
        jpg_path = self.capture_dir / f"{stem}.jpg"
        meta_path = self.capture_dir / f"{stem}.json"
        jpg_path.write_bytes(jpeg_bytes)
        meta = {
            "file": jpg_path.name,
            "ts": round(time.time(), 3),
            "frame": FRAME_NAME,
            "x_m": round(float(pose_x_m), 4),
            "y_m": round(float(pose_y_m), 4),
            "z_m": round(float(pose_z_m), 4),
            "yaw_deg": round(float(pose_yaw_deg), 2),
            "room": room,
            "anchor_id": anchor_id,
            "heading_idx": int(heading_idx),
            "inliers": int(inliers),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with self._lock:
            self._data["captures_count"] = int(self._data.get("captures_count", 0)) + 1
            self._data["mission"]["keyframes_saved"] = int(self._data["mission"].get("keyframes_saved", 0)) + 1
            self._save_locked()
        return str(jpg_path)


async def run_architectural_vlm_scan(
    jpeg_bytes: bytes,
    *,
    local_vlm_urls: tuple[str, ...] | list[str],
    http_client: httpx.AsyncClient | None = None,
    backoff_map: dict[str, float] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Run local MacBook Gemma-4 architectural VLM scan (ZERO cloud fallback / spend)."""
    if not jpeg_bytes or not local_vlm_urls:
        return None, ""
    compact = _compress_jpeg(jpeg_bytes, max_width=512, quality=76)
    payload = {
        "prompt": ARCHITECTURAL_VLM_PROMPT,
        "image_b64": base64.b64encode(compact).decode("ascii"),
        "max_tokens": 800,
        "temperature": 0.1,
    }
    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(22.0, connect=1.0))
    now_m = time.monotonic()
    try:
        for base_url in local_vlm_urls:
            base = str(base_url).rstrip("/")
            if backoff_map is not None and now_m < backoff_map.get(base, 0.0):
                continue
            try:
                resp = await client.post(
                    f"{base}/v1/vision/analyze",
                    json=payload,
                    timeout=httpx.Timeout(22.0, connect=1.0),
                )
                if resp.status_code != 200:
                    if backoff_map is not None:
                        backoff_map[base] = time.monotonic() + 20.0
                    logger.debug("Floorplan local VLM %s HTTP %s", base, resp.status_code)
                    continue
                body = resp.json()
                parsed = _extract_json(str(body.get("text") or ""))
                if parsed is not None:
                    model_name = str(body.get("model") or "gemma-4-e2b-it-4bit")
                    return parsed, f"local_lan:{model_name}"
                logger.debug("Floorplan local VLM %s returned non-JSON text", base)
                break
            except Exception as exc:
                if backoff_map is not None:
                    backoff_map[base] = time.monotonic() + 20.0
                logger.debug("Floorplan local VLM %s unreachable: %s", base, exc)
    finally:
        if own_client:
            await client.aclose()
    return None, ""


def _segments_intersect(
    ax1: float, ay1: float, ax2: float, ay2: float, bx1: float, by1: float, bx2: float, by2: float
) -> tuple[bool, float, float]:
    """Return `(intersects, ix, iy)` for two closed 2D segments."""
    dax, day = ax2 - ax1, ay2 - ay1
    dbx, dby = bx2 - bx1, by2 - by1
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-9:
        return False, 0.0, 0.0
    t = ((bx1 - ax1) * dby - (by1 - ay1) * dbx) / denom
    u = ((bx1 - ax1) * day - (by1 - ay1) * dax) / denom
    if 0.05 <= t <= 0.98 and 0.02 <= u <= 0.98:
        return True, ax1 + t * dax, ay1 + t * day
    return False, 0.0, 0.0


def is_path_blocked_by_closed_door_or_wall(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    floorplan_snap: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Check if moving straight from `(x0, y0)` to `(x1, y1)` would hit a closed door or solid wall.

    Allows crossing a wall segment ONLY if the intersection lies within `0.68 m` of an `open` door/archway.
    """
    if not isinstance(floorplan_snap, dict):
        return False, ""
    doors = floorplan_snap.get("doors") or []
    open_doors = [d for d in doors if str(d.get("state") or "").lower() == "open"]
    blocked_doors = [d for d in doors if str(d.get("state") or "").lower() in ("closed", "obstructed")]

    # 1. Never approach or cross a known closed/obstructed door!
    for d in blocked_doors:
        dx, dy = float(d.get("x_m", 0.0)), float(d.get("y_m", 0.0))
        dist_path, _, _ = _point_to_segment_dist(dx, dy, x0, y0, x1, y1)
        dist_goal = math.hypot(x1 - dx, y1 - dy)
        if dist_goal <= 0.65 or (dist_path <= 0.50 and math.hypot(x0 - dx, y0 - dy) > 0.35):
            return True, f"closed_door:{d.get('label') or d.get('id') or 'door'}"

    # 2. Never drive straight through a solid Manhattan wall (unless passing through an open doorway)
    for w in floorplan_snap.get("walls") or []:
        hit, ix, iy = _segments_intersect(
            x0, y0, x1, y1, float(w["x1_m"]), float(w["y1_m"]), float(w["x2_m"]), float(w["y2_m"])
        )
        if not hit:
            continue
        near_open = any(
            math.hypot(ix - float(od.get("x_m", 0.0)), iy - float(od.get("y_m", 0.0))) <= 0.68
            for od in open_doors
        )
        if not near_open:
            return True, f"solid_wall:{w.get('id') or 'wall'}"

    return False, ""


def _point_hits_furniture(
    px: float,
    py: float,
    furns: list[dict[str, Any]],
    *,
    margin_m: float = 0.20,
) -> bool:
    """Return True if `(px, py)` lies inside any blocking furniture oriented footprint + `margin_m`."""
    for f in furns:
        fx = float(f.get("x_m", 0.0))
        fy = float(f.get("y_m", 0.0))
        hw = 0.5 * max(0.25, float(f.get("w_m", 0.5))) + margin_m
        hd = 0.5 * max(0.25, float(f.get("d_m", 0.5))) + margin_m
        yaw = math.radians(float(f.get("yaw_deg", 0.0) or 0.0))
        dx = px - fx
        dy = py - fy
        # Fast bounding-circle reject
        if dx * dx + dy * dy > (hw * hw + hd * hd):
            continue
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        if abs(lx) <= hw and abs(ly) <= hd:
            return True
    return False


def _try_taught_route_waypoints(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    taught_routes: list[dict[str, Any]] | None,
    *,
    target_room: str = "",
) -> list[dict[str, Any]] | None:
    """Consult manually taught corridor node chains (`data/nav_routes.json`) before falling back to A*."""
    if not taught_routes:
        return None
    for rt in taught_routes:
        nodes = rt.get("nodes") or []
        if len(nodes) < 2:
            continue
        # Match forward or reverse along a taught chain when start & goal are near opposite ends
        pts = [(float(n["x_m"]), float(n["y_m"]), float(n.get("tol_m", 0.25)), str(n.get("kind") or "gate")) for n in nodes]
        d_s_fwd = min((math.hypot(x0 - p[0], y0 - p[1]), i) for i, p in enumerate(pts))
        d_g_fwd = min((math.hypot(x1 - p[0], y1 - p[1]), i) for i, p in enumerate(pts))
        if d_s_fwd[0] <= 1.25 and d_g_fwd[0] <= 1.50 and d_s_fwd[1] != d_g_fwd[1]:
            i0, i1 = d_s_fwd[1], d_g_fwd[1]
            step = 1 if i1 > i0 else -1
            chain = [pts[k] for k in range(i0, i1 + step, step)]
            wps: list[dict[str, Any]] = []
            for wx, wy, tol, kind in chain:
                if math.hypot(wx - x0, wy - y0) < 0.50:
                    continue
                wps.append(
                    {
                        "x_m": round(wx, 3),
                        "y_m": round(wy, 3),
                        "room_id": str(target_room or ""),
                        "kind": kind,
                        "tol_m": round(tol, 2),
                        "skill": "walk",
                        "speed_scale": 0.85,
                    }
                )
            wps.append(
                {
                    "x_m": round(float(x1), 3),
                    "y_m": round(float(y1), 3),
                    "room_id": str(target_room or ""),
                    "kind": "goal",
                    "tol_m": 0.28,
                    "skill": "walk",
                    "speed_scale": 1.0,
                }
            )
            return wps
    return None


def plan_floorplan_waypoints(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    floorplan_snap: dict[str, Any] | None,
    *,
    target_room: str = "",
    geofence_fn: Callable[[float, float, str], tuple[bool, str]] | None = None,
    grid_res_m: float = 0.12,
    wall_clearance_m: float = 0.28,
    furniture_margin_m: float = 0.14,
    taught_routes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Plan a wall-, furniture-, and geofence-safe multi-waypoint path in Frame A using taught chains or 2D A*.

    FAILS CLOSED: returns an empty list `[]` if no collision-free route exists (never returns a straight line through walls!).
    """
    import heapq

    taught = _try_taught_route_waypoints(x0, y0, x1, y1, taught_routes, target_room=target_room)
    if taught:
        return taught

    goal_wp = {
        "x_m": round(float(x1), 3),
        "y_m": round(float(y1), 3),
        "room_id": str(target_room or ""),
        "kind": "goal",
        "tol_m": 0.28,
        "skill": "walk",
        "speed_scale": 1.0,
    }
    if not isinstance(floorplan_snap, dict) or not (floorplan_snap.get("walls") or floorplan_snap.get("doors")):
        return [goal_wp]

    walls = list(floorplan_snap.get("walls") or [])
    doors = list(floorplan_snap.get("doors") or [])
    open_doors = [d for d in doors if str(d.get("state") or "").lower() == "open"]
    blocked_doors = [d for d in doors if str(d.get("state") or "").lower() in ("closed", "obstructed")]
    furns = [
        f
        for f in (floorplan_snap.get("furniture") or [])
        if isinstance(f, dict)
        and f.get("blocks_floor", True)
        and str(f.get("category") or "").lower() not in ("rug", "mat", "bed")
    ]

    def _point_wall_dist(px: float, py: float) -> float:
        near_open = any(
            math.hypot(px - float(od.get("x_m", 0.0)), py - float(od.get("y_m", 0.0))) <= 0.62
            for od in open_doors
        )
        if near_open:
            return 9.9
        best = 9.9
        for w in walls:
            d, _, _ = _point_to_segment_dist(px, py, float(w["x1_m"]), float(w["y1_m"]), float(w["x2_m"]), float(w["y2_m"]))
            if d < best:
                best = d
        return best

    def _point_blocked(px: float, py: float, *, check_furn: bool = True) -> bool:
        if geofence_fn is not None:
            ok_g, _ = geofence_fn(px, py, str(target_room or ""))
            if not ok_g:
                return True
        for bd in blocked_doors:
            if math.hypot(px - float(bd.get("x_m", 0.0)), py - float(bd.get("y_m", 0.0))) <= 0.55:
                return True
        if _point_wall_dist(px, py) < wall_clearance_m:
            return True
        if check_furn and _point_hits_furniture(px, py, furns, margin_m=furniture_margin_m):
            return True
        return False

    def _segment_clear(ax: float, ay: float, bx: float, by: float, min_clr: float = 0.30, *, skip_start_furn: bool = False) -> bool:
        blk, _ = is_path_blocked_by_closed_door_or_wall(ax, ay, bx, by, floorplan_snap)
        if blk:
            return False
        dist = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(dist / 0.10)))
        for i in range(1, steps):
            frac = i / float(steps)
            px = ax + (bx - ax) * frac
            py = ay + (by - ay) * frac
            if _point_wall_dist(px, py) < min_clr:
                return False
            if geofence_fn is not None:
                ok_g, _ = geofence_fn(px, py, str(target_room or ""))
                if not ok_g:
                    return False
            if not (skip_start_furn and (dist * frac) < 0.35):
                if _point_hits_furniture(px, py, furns, margin_m=furniture_margin_m):
                    return False
        return True

    # Reject goals that themselves sit inside a wall, closed door, geofence violation, or hard furniture
    if _point_blocked(float(x1), float(y1), check_furn=True):
        return []

    start_in_furn = _point_hits_furniture(float(x0), float(y0), furns, margin_m=furniture_margin_m)
    # Fast path: direct straight line is already wall-, furniture-, and geofence-clear
    if _segment_clear(float(x0), float(y0), float(x1), float(y1), min_clr=wall_clearance_m, skip_start_furn=start_in_furn):
        return [goal_wp]

    xs_all = [float(x0), float(x1)] + [float(w["x1_m"]) for w in walls] + [float(w["x2_m"]) for w in walls]
    ys_all = [float(y0), float(y1)] + [float(w["y1_m"]) for w in walls] + [float(w["y2_m"]) for w in walls]
    min_x = min(xs_all) - 1.0
    max_x = max(xs_all) + 1.0
    min_y = min(ys_all) - 1.0
    max_y = max(ys_all) + 1.0
    nx = max(4, min(110, int(math.ceil((max_x - min_x) / grid_res_m)) + 1))
    ny = max(4, min(110, int(math.ceil((max_y - min_y) / grid_res_m)) + 1))

    def _to_grid(x: float, y: float) -> tuple[int, int]:
        gx = max(0, min(nx - 1, int(round((x - min_x) / grid_res_m))))
        gy = max(0, min(ny - 1, int(round((y - min_y) / grid_res_m))))
        return gx, gy

    def _to_world(gx: int, gy: int) -> tuple[float, float]:
        return min_x + gx * grid_res_m, min_y + gy * grid_res_m

    sg = _to_grid(float(x0), float(y0))
    gg = _to_grid(float(x1), float(y1))

    blocked_cache: dict[tuple[int, int], bool] = {}
    pen_cache: dict[tuple[int, int], float] = {}

    def _cell_blocked(c: tuple[int, int]) -> bool:
        if c == sg:
            return False
        if c in blocked_cache:
            return blocked_cache[c]
        px, py = _to_world(c[0], c[1])
        # Allow escaping out of immediate start pocket (<= 0.25m) if robot started grazing furniture
        near_start_escape = start_in_furn and math.hypot(px - float(x0), py - float(y0)) <= 0.30
        if _point_blocked(px, py, check_furn=(not near_start_escape)):
            blocked_cache[c] = True
            return True
        wd = _point_wall_dist(px, py)
        pen = 0.0
        if wd < 0.55:
            pen += (0.55 - wd) * 2.4
        if _point_hits_furniture(px, py, furns, margin_m=furniture_margin_m + 0.18):
            pen += 0.9
        pen_cache[c] = pen
        blocked_cache[c] = False
        return False

    nbrs = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.414),
        (1, -1, 1.414),
        (-1, 1, 1.414),
        (-1, -1, 1.414),
    ]
    open_h: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, sg)]
    g_score: dict[tuple[int, int], float] = {sg: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    found = False
    expansions = 0

    while open_h and expansions < 12000:
        _, cur_g, cur = heapq.heappop(open_h)
        if cur == gg:
            found = True
            break
        if cur_g > g_score.get(cur, 1e9) + 1e-6:
            continue
        expansions += 1
        cx, cy = cur
        for dx, dy, step_c in nbrs:
            nx_i, ny_i = cx + dx, cy + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue
            nc = (nx_i, ny_i)
            if _cell_blocked(nc):
                continue
            # Prevent diagonal corner-cutting through two adjacent blocked cells
            if dx != 0 and dy != 0:
                if _cell_blocked((cx + dx, cy)) or _cell_blocked((cx, cy + dy)):
                    continue
            ng = cur_g + step_c * grid_res_m + pen_cache.get(nc, 0.0) * grid_res_m
            if ng < g_score.get(nc, 1e9):
                g_score[nc] = ng
                came_from[nc] = cur
                h = math.hypot(gg[0] - nx_i, gg[1] - ny_i) * grid_res_m
                heapq.heappush(open_h, (ng + h, ng, nc))

    if not found:
        # Fail closed: NEVER return a straight-line path through walls/furniture!
        return []

    raw_pts: list[tuple[float, float]] = []
    cur = gg
    while cur != sg:
        raw_pts.append(_to_world(cur[0], cur[1]))
        cur = came_from[cur]
    raw_pts.append((float(x0), float(y0)))
    raw_pts.reverse()
    raw_pts[-1] = (float(x1), float(y1))

    # Greedy line-of-sight string-pulling (every kept segment must be verified clear!)
    pulled: list[tuple[float, float]] = [raw_pts[0]]
    idx = 0
    while idx < len(raw_pts) - 1:
        best_j = idx + 1
        for j in range(len(raw_pts) - 1, idx + 1, -1):
            if _segment_clear(
                raw_pts[idx][0],
                raw_pts[idx][1],
                raw_pts[j][0],
                raw_pts[j][1],
                min_clr=wall_clearance_m,
                skip_start_furn=(idx == 0 and start_in_furn),
            ):
                best_j = j
                break
        pulled.append(raw_pts[best_j])
        idx = best_j

    # Drop any intermediate via-point < 0.50 m from start if start -> next point is clear (or merge tightly spaced via points)
    cleaned: list[tuple[float, float]] = [pulled[0]]
    for i in range(1, len(pulled) - 1):
        wx, wy = pulled[i]
        if len(cleaned) == 1 and math.hypot(wx - float(x0), wy - float(y0)) < 0.50:
            nxt = pulled[i + 1]
            if _segment_clear(float(x0), float(y0), nxt[0], nxt[1], min_clr=wall_clearance_m, skip_start_furn=start_in_furn):
                continue
        if math.hypot(wx - cleaned[-1][0], wy - cleaned[-1][1]) < 0.35:
            continue
        cleaned.append((wx, wy))
    cleaned.append(pulled[-1])

    # Verify every final segment is wall/furniture clear (fail closed if string-pulling left an invalid edge)
    for k in range(len(cleaned) - 1):
        if not _segment_clear(
            cleaned[k][0],
            cleaned[k][1],
            cleaned[k + 1][0],
            cleaned[k + 1][1],
            min_clr=max(0.26, wall_clearance_m - 0.04),
            skip_start_furn=(k == 0 and start_in_furn),
        ):
            return []

    wps: list[dict[str, Any]] = []
    for i, (wx, wy) in enumerate(cleaned[1:]):
        is_last = i == len(cleaned) - 2
        wps.append(
            {
                "x_m": round(float(wx), 3),
                "y_m": round(float(wy), 3),
                "room_id": str(target_room or ""),
                "kind": "goal" if is_last else "gate",
                "tol_m": 0.28 if is_last else 0.25,
                "skill": "walk",
                "speed_scale": 1.0 if is_last else 0.85,
            }
        )
    return wps


class HouseMappingMission:
    """Autonomous casual step-and-spin-360° house floor plan mapper (resumable & closed-door-safe)."""

    def __init__(
        self,
        store: SemanticFloorplanStore,
        world_model: Any,
        patrol: Any,
        config: Any,
        *,
        min_battery_soc: int = 22,
        idle_min_s: float = 5.0,
        step_interval_s: float = 2.0,
        headings_per_stop: int = 4,
        max_vantage_stops: int = 10,
        casual_speed_scale: float = 0.58,
        max_stride_m: float = 0.85,
        vlm_analyzer: Callable[[bytes], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> None:
        self.store = store
        self.world_model = world_model
        self.patrol = patrol
        self.config = config
        self.min_battery_soc = max(18, int(min_battery_soc))
        self.idle_min_s = max(1.0, float(idle_min_s))
        self.step_interval_s = max(0.5, float(step_interval_s))
        self.headings_per_stop = max(1, min(6, int(headings_per_stop)))
        self.max_vantage_stops = max(1, int(max_vantage_stops))
        self.casual_speed_scale = max(0.45, min(0.85, float(casual_speed_scale)))
        self.max_stride_m = max(0.45, min(1.50, float(max_stride_m)))
        self._custom_vlm = vlm_analyzer

        self._http: httpx.AsyncClient | None = None
        self._vlm_backoff: dict[str, float] = {}
        self._last_step_ts: float = 0.0
        self._first_wait_ekf_ts: float = 0.0
        self._ekf_glances_tried: int = 0
        self._nav_attempts: dict[str, int] = {}
        self._blocked_until: dict[str, float] = {}
        self._last_nav_anchor_id: str = ""
        self._scan_needed_after_stride: bool = False

    def pause(self, note: str = "Patrol paused — progress saved; say 'start patrol' to resume right where I left off.") -> dict[str, Any]:
        """Pause mapping without clearing visited anchors or heading progress."""
        return self.store.arm_mission(armed=False, reset=False, note=note)

    def resume(self, note: str = "Resuming patrol & 360° floor plan mapping from where I left off.") -> dict[str, Any]:
        """Resume mapping from exact saved checkpoint (or leave completed if already finished)."""
        snap = self.store.snapshot()
        if snap.get("mission", {}).get("status") == "completed":
            return snap["mission"]
        return self.store.arm_mission(armed=True, reset=False, note=note)

    async def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self._http = None

    @property
    def is_armed(self) -> bool:
        return bool(self.store.snapshot().get("mission", {}).get("armed", False))

    def _ensure_vantage_queue(self, cur_x: float, cur_y: float) -> list[dict[str, Any]]:
        snap = self.store.snapshot()
        m = snap["mission"]
        queue = list(m.get("vantage_queue") or [])
        if queue:
            return queue
        anchors = list(self.patrol.snapshot().get("patrol_anchors") or [])
        if not anchors:
            anchors = [{"id": "P1", "x_m": round(cur_x, 2), "y_m": round(cur_y, 2), "room": str(self.world_model.room_type or "living room")}]
        remaining = [dict(a, kind="anchor") for a in anchors]
        ordered: list[dict[str, Any]] = []
        px, py = cur_x, cur_y
        while remaining and len(ordered) < self.max_vantage_stops:
            best_i = min(range(len(remaining)), key=lambda i: math.hypot(float(remaining[i]["x_m"]) - px, float(remaining[i]["y_m"]) - py))
            nxt = remaining.pop(best_i)
            ordered.append(nxt)
            px, py = float(nxt["x_m"]), float(nxt["y_m"])
        self.store.update_mission(vantage_queue=ordered)
        return ordered

    def _maybe_enqueue_open_doorways(self, queue: list[dict[str, Any]], visited: set[str]) -> list[dict[str, Any]]:
        """Add safe approach points in front of newly discovered OPEN interior doorways (never exterior windows!)."""
        if len(queue) >= self.max_vantage_stops:
            return queue
        snap = self.store.snapshot()
        doors = snap.get("doors") or []
        updated = list(queue)
        changed = False
        cur_x = float(self.world_model.pose_x_m)
        cur_y = float(self.world_model.pose_y_m)
        for d in doors:
            if len(updated) >= self.max_vantage_stops:
                break
            if str(d.get("state") or "").lower() != "open":
                continue
            connects = [str(c).lower() for c in (d.get("connects") or [])]
            if "outside" in connects:
                continue  # Never queue driving outside an exterior door/window
            did = f"D_{d.get('id', 'door')}"
            if did in visited or any(q.get("id") == did for q in updated):
                continue
            dx, dy = float(d.get("x_m", 0.0)), float(d.get("y_m", 0.0))
            dist_to_door = math.hypot(dx - cur_x, dy - cur_y)
            if dist_to_door < 0.65 or dist_to_door > 3.2:
                continue
            ux = (cur_x - dx) / max(0.1, dist_to_door)
            uy = (cur_y - dy) / max(0.1, dist_to_door)
            ax = round(dx + 0.50 * ux, 2)
            ay = round(dy + 0.50 * uy, 2)
            if all(math.hypot(ax - float(q["x_m"]), ay - float(q["y_m"])) >= 0.65 for q in updated):
                updated.append(
                    {
                        "id": did,
                        "x_m": ax,
                        "y_m": ay,
                        "room": str((d.get("connects") or [d.get("room") or "doorway"])[-1]),
                        "kind": "doorway",
                        "label": str(d.get("label") or did),
                    }
                )
                changed = True
        if changed:
            self.store.update_mission(vantage_queue=updated)
        return updated

    async def _closed_loop_turn_to_yaw(
        self,
        executor: Any,
        target_yaw_deg: float,
        label: str,
        on_relocalize: Callable[[], Awaitable[dict[str, Any]]] | None,
    ) -> bool:
        """Turn cleanly to `target_yaw_deg` using closed-loop 6-DoF yaw verification (handles thick rugs!)."""
        if not (hasattr(executor, "run_exclusive_motion") and hasattr(executor, "_drive_turn")):
            return True
        for attempt in range(3):
            cur_yaw = float(self.world_model.pose_yaw_deg)
            err = _wrap_deg(target_yaw_deg - cur_yaw)
            if abs(err) <= 22.0 and attempt > 0:
                return True
            cmd_deg = err if attempt > 0 else (err if abs(err) >= 22.0 else 90.0)
            turn_res = await executor.run_exclusive_motion(
                f"{label}_a{attempt}",
                lambda _d=cmd_deg: executor._drive_turn(_d),
            )
            if isinstance(turn_res, dict) and turn_res.get("cancelled"):
                return False
            await asyncio.sleep(0.28)
            if on_relocalize is not None:
                with contextlib.suppress(Exception):
                    await on_relocalize()
            after_err = abs(_wrap_deg(target_yaw_deg - float(self.world_model.pose_yaw_deg)))
            if after_err <= 26.0:
                return True
        return True

    async def maybe_step(
        self,
        *,
        executor: Any,
        link: Any,
        tel: dict[str, Any],
        is_busy: bool,
        idle_s: float,
        recent_speech_s: float = 999.0,
        safety_hold: bool = False,
        on_relocalize: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        allow_sim: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Advance the armed next-boot house floor plan mapping mission by one safe, preemptible step."""
        snap = self.store.snapshot()
        mission = snap["mission"]
        if not mission.get("armed"):
            return {"acted": False, "reason": "mission_disarmed"}

        ts = time.monotonic() if now is None else float(now)
        if safety_hold or getattr(executor, "is_picked_up_or_tilted", False):
            return {"acted": False, "reason": "picked_up_safety_hold"}
        if is_busy or not getattr(link, "connected", False) or (not allow_sim and not getattr(link, "is_physical", False)):
            return {"acted": False, "reason": "busy_or_offline"}
        if str(tel.get("posture") or "").upper() != "BALANCING":
            return {"acted": False, "reason": "not_standing"}
        bat = tel.get("battery_soc")
        if bat is not None and int(bat) < self.min_battery_soc:
            self.store.update_mission(last_note=f"Paused — battery {bat}% below {self.min_battery_soc}% mapping floor.")
            return {"acted": False, "reason": "low_battery"}
        if recent_speech_s < 14.0:
            return {"acted": False, "reason": "social_conversation_hold"}
        targets = tel.get("targets") or []
        if any(
            (t.get("label") if isinstance(t, dict) else getattr(t, "label", "")) == "person"
            and 0.0 < float((t.get("distance_m") if isinstance(t, dict) else getattr(t, "distance_m", 9.9)) or 9.9) < 1.35
            for t in targets
        ):
            return {"acted": False, "reason": "person_close_social_hold"}
        if idle_s < self.idle_min_s or (ts - self._last_step_ts) < self.step_interval_s:
            return {"acted": False, "reason": "interval_wait"}

        ekf = getattr(self.world_model, "ekf", None)
        ekf_ready = bool(getattr(ekf, "initialized", False))
        if not ekf_ready:
            if self._first_wait_ekf_ts <= 0.0:
                self._first_wait_ekf_ts = ts
            if (ts - self._first_wait_ekf_ts) >= 12.0 and self._ekf_glances_tried < 3 and hasattr(executor, "run_exclusive_motion"):
                self._ekf_glances_tried += 1
                self._last_step_ts = ts
                self.store.update_mission(status="acquiring_vloc", last_note=f"Turning +65° to acquire first 6-DoF VLoc lock (attempt {self._ekf_glances_tried}/3)…")
                if hasattr(executor, "_drive_turn"):
                    await executor.run_exclusive_motion("floorplan:vloc_glance", lambda: executor._drive_turn(65.0))
                if on_relocalize is not None:
                    with contextlib.suppress(Exception):
                        await on_relocalize()
                return {"acted": True, "kind": "floorplan_vloc_glance", "attempt": self._ekf_glances_tried}
            return {"acted": False, "reason": "waiting_for_ekf_lock"}

        self._first_wait_ekf_ts = 0.0
        self._ekf_glances_tried = 0
        cur_x = float(self.world_model.pose_x_m)
        cur_y = float(self.world_model.pose_y_m)
        queue = self._ensure_vantage_queue(cur_x, cur_y)
        visited = set(mission.get("visited_anchors") or [])
        queue = self._maybe_enqueue_open_doorways(queue, visited)

        # If the previous patrol stride hit a closed door or obstacle, cool down that anchor & pick elsewhere!
        nav_st = executor.navigation_status() if hasattr(executor, "navigation_status") else {}
        if self._last_nav_anchor_id and isinstance(nav_st, dict) and str(nav_st.get("status") or "").lower() == "blocked":
            bad_id = self._last_nav_anchor_id
            self._last_nav_anchor_id = ""
            self._scan_needed_after_stride = False
            self._blocked_until[bad_id] = ts + 120.0
            self.store.update_mission(
                current_anchor_id="",
                current_heading_idx=0,
                last_note=f"Path toward {bad_id} blocked (closed door/obstacle) — heading somewhere else.",
            )
            snap = self.store.snapshot()
            mission = snap["mission"]

        # Pick next reachable unvisited vantage stop (never driving into closed doors or solid walls!)
        cur_anchor = str(mission.get("current_anchor_id") or "")
        target = None
        # Continue an in-progress 360° scan at current anchor first
        if cur_anchor and int(mission.get("current_heading_idx", 0)) > 0:
            target = next((q for q in queue if q.get("id") == cur_anchor and q.get("id") not in visited), None)
        if target is None:
            for q in queue:
                qid = str(q.get("id") or "")
                if not qid or qid in visited:
                    continue
                if ts < self._blocked_until.get(qid, 0.0):
                    continue
                qx, qy = float(q["x_m"]), float(q["y_m"])
                d_q = math.hypot(qx - cur_x, qy - cur_y)
                step_d = min(d_q, self.max_stride_m)
                sx = cur_x + ((qx - cur_x) / max(0.01, d_q)) * step_d if d_q > 0.1 else qx
                sy = cur_y + ((qy - cur_y) / max(0.01, d_q)) * step_d if d_q > 0.1 else qy
                blocked_geo, why_geo = is_path_blocked_by_closed_door_or_wall(cur_x, cur_y, sx, sy, snap)
                if blocked_geo:
                    self._blocked_until[qid] = ts + 120.0
                    logger.info("Floorplan patrol avoiding %s (%s) — picking another clear area", qid, why_geo)
                    continue
                target = q
                break

        if target is None:
            # Never lie about progress: if unvisited anchors remain behind closed doors/obstacles,
            # hold cleanly instead of falsely marking them visited and declaring completion!
            remaining_unvisited = [str(q.get("id") or "") for q in queue if q.get("id") not in visited]
            if remaining_unvisited:
                note = (
                    f"Floorplan mapping holding — {len(remaining_unvisited)} unvisited stop(s) currently blocked "
                    f"({', '.join(remaining_unvisited[:4])}); waiting for clear passage."
                )
                self.store.update_mission(
                    status="blocked_waiting",
                    visited_anchors=sorted(visited),
                    last_note=note,
                )
                logger.info(note)
                return {
                    "acted": False,
                    "reason": "all_remaining_stops_blocked",
                    "blocked_anchors": remaining_unvisited,
                    "note": note,
                    "floorplan": self.store.snapshot(),
                }
            self.store.consolidate_semantics(prune_noise=True)
            snap = self.store.snapshot()
            note = (
                f"House floor plan complete! Mapped {len(snap['walls'])} walls, "
                f"{len(snap.get('windows', []))} windows, {len(snap['doors'])} doors, "
                f"{len(snap['floor_zones'])} floor zones, {len(snap['furniture'])} furniture items across {len(visited)} stops."
            )
            self.store.update_mission(
                armed=False,
                status="completed",
                visited_anchors=sorted(visited),
                current_anchor_id="",
                current_heading_idx=0,
                completed_ts=round(time.time(), 3),
                last_note=note,
            )
            if hasattr(executor, "emit_beep"):
                with contextlib.suppress(Exception):
                    await executor.emit_beep("happy", subtitle="House floor plan complete!", expression="happy")
            logger.info(note)
            return {"acted": True, "kind": "floorplan_completed", "note": note, "floorplan": self.store.snapshot()}

        tid = str(target["id"])
        tx, ty = float(target["x_m"]), float(target["y_m"])
        dist = math.hypot(tx - cur_x, ty - cur_y)
        if not mission.get("started_ts"):
            self.store.update_mission(started_ts=round(time.time(), 3))

        heading_idx = int(mission.get("current_heading_idx", 0)) if cur_anchor == tid else 0
        # Phase A: Move a couple of steps at a time (<= max_stride_m) at casual speed, then spin 360° to capture!
        if heading_idx == 0 and not self._scan_needed_after_stride and dist > 0.65:
            attempts = self._nav_attempts.get(tid, 0)
            if attempts >= 4:
                # Cool down unreachable vantage WITHOUT falsely marking it visited!
                self._blocked_until[tid] = ts + 180.0
                self._nav_attempts[tid] = 0
                note = f"Deferred unreachable vantage {tid} after {attempts} strides (cooled down 180s) — trying another stop."
                self.store.update_mission(current_anchor_id="", current_heading_idx=0, last_note=note)
                self._last_step_ts = ts
                return {"acted": False, "kind": "floorplan_defer_anchor", "reason": "anchor_unreachable_deferred", "anchor_id": tid, "note": note}

            # Live pre-step closed-door / close-obstacle check before taking a step forward
            stride_m = min(dist, self.max_stride_m)
            step_x = round(cur_x + ((tx - cur_x) / max(0.01, dist)) * stride_m, 2)
            step_y = round(cur_y + ((ty - cur_y) / max(0.01, dist)) * stride_m, 2)
            step_yaw = math.degrees(math.atan2(step_y - cur_y, step_x - cur_x))
            yaw_err = abs(_wrap_deg(step_yaw - float(self.world_model.pose_yaw_deg)))
            obs_cm = float(tel.get("obstacle_cm") or 0.0)
            fh = getattr(self.world_model, "front_hazard", None) or {}
            front_door_blocked = bool(
                yaw_err <= 35.0
                and (
                    (2.0 < obs_cm < 42.0)
                    or (isinstance(fh, dict) and fh.get("blocked") and "door" in str(fh.get("what") or "").lower())
                )
            )
            if front_door_blocked:
                self._blocked_until[tid] = ts + 120.0
                self._last_step_ts = ts
                note = f"Closed door/obstacle directly ahead toward {tid} — going somewhere else."
                self.store.update_mission(current_anchor_id="", current_heading_idx=0, last_note=note)
                return {"acted": True, "kind": "floorplan_avoid_closed_door", "anchor_id": tid, "note": note}

            self._nav_attempts[tid] = attempts + 1
            self._last_step_ts = ts
            self._last_nav_anchor_id = tid
            self._scan_needed_after_stride = True
            is_partial = dist > (self.max_stride_m + 0.15)
            label = f"Patrol Step → {tid} · {str(target.get('room') or 'room').title()}"
            note = (
                f"Casual stride ({stride_m:.2f}m) toward {tid} ({step_x:+.2f}m, {step_y:+.2f}m)"
                + (" — will spin 360° after stepping" if is_partial else "")
            )
            self.store.update_mission(status="navigating", current_anchor_id=tid, current_heading_idx=0, last_note=note)
            nav_res = await executor.start_map_navigation(
                gx=step_x,
                gy=step_y,
                label=label,
                target_room=str(target.get("room") or "living room"),
                waypoints=[
                    {
                        "x_m": step_x,
                        "y_m": step_y,
                        "room_id": str(target.get("room") or "living room"),
                        "kind": "floorplan",
                        "skill": "walk",
                        "speed_scale": self.casual_speed_scale,
                    }
                ],
                auto_stand=False,
                is_patrol=True,
                on_relocalize=on_relocalize,
            )
            return {
                "acted": bool(nav_res.get("ok")),
                "kind": "floorplan_navigate",
                "anchor": target,
                "stride_m": round(stride_m, 2),
                "note": note,
                "navigation": nav_res.get("navigation"),
            }

        # Phase B: Closed-loop 4-heading 360° architectural scan after stepping!
        self._last_step_ts = ts
        self._last_nav_anchor_id = ""
        step_deg = 360.0 / float(self.headings_per_stop)
        if heading_idx == 0:
            start_yaw = float(self.world_model.pose_yaw_deg)
            self.store.update_mission(current_anchor_id=tid, anchor_start_yaw_deg=round(start_yaw, 1))
        else:
            start_yaw = float(mission.get("anchor_start_yaw_deg", self.world_model.pose_yaw_deg))
            target_yaw = _wrap_deg(start_yaw + heading_idx * step_deg)
            ok_turn = await self._closed_loop_turn_to_yaw(executor, target_yaw, f"floorplan:turn_{tid}_h{heading_idx}", on_relocalize)
            if not ok_turn:
                return {"acted": False, "reason": "preempted_by_stop"}

        vloc_res: dict[str, Any] = {}
        if on_relocalize is not None:
            with contextlib.suppress(Exception):
                vloc_res = await on_relocalize() or {}

        jpg = link.get_latest_jpeg() if hasattr(link, "get_latest_jpeg") else None
        if not jpg:
            return {"acted": False, "reason": "no_fpv_frame"}

        ekf_now = getattr(self.world_model, "ekf", None)
        ekf_snap = ekf_now.snapshot() if ekf_now is not None and hasattr(ekf_now, "snapshot") else {}
        ekf_init = bool(ekf_snap.get("initialized", getattr(ekf_now, "initialized", False)))
        sig_xy = float(ekf_snap.get("sigma_xy_m", 0.15))
        sig_yaw = float(ekf_snap.get("sigma_yaw_deg", 5.0))
        inliers = int(vloc_res.get("inliers", ekf_snap.get("last_pnp_inliers", 0)) or 0)
        reproj = float(vloc_res.get("reproj_err_px", ekf_snap.get("last_pnp_err_px", 0.0)) or 0.0)

        self.store.save_capture_keyframe(
            jpg,
            pose_x_m=float(self.world_model.pose_x_m),
            pose_y_m=float(self.world_model.pose_y_m),
            pose_z_m=float(getattr(self.world_model, "pose_z_m", 0.24)),
            pose_yaw_deg=float(self.world_model.pose_yaw_deg),
            room=str(self.world_model.room_type or "living room"),
            anchor_id=tid,
            heading_idx=heading_idx,
            inliers=inliers,
        )

        scan_data: dict[str, Any] | None = None
        backend = ""
        if self._custom_vlm is not None:
            res = self._custom_vlm(jpg)
            if hasattr(res, "__await__"):
                res = await res
            if isinstance(res, dict):
                scan_data = res
                backend = "custom"
        else:
            if self._http is None or self._http.is_closed:
                self._http = httpx.AsyncClient(timeout=httpx.Timeout(22.0, connect=1.0))
            urls = getattr(self.config, "local_vlm_urls", ()) or ()
            scan_data, backend = await run_architectural_vlm_scan(
                jpg,
                local_vlm_urls=urls,
                http_client=self._http,
                backoff_map=self._vlm_backoff,
            )

        ingest_res: dict[str, Any] = {"accepted": False, "reason": "vlm_unavailable"}
        if scan_data is not None:
            ingest_res = self.store.ingest_architectural_scan(
                scan_data,
                pose_x_m=float(self.world_model.pose_x_m),
                pose_y_m=float(self.world_model.pose_y_m),
                pose_yaw_deg=float(self.world_model.pose_yaw_deg),
                sigma_xy_m=sig_xy,
                sigma_yaw_deg=sig_yaw,
                ekf_initialized=ekf_init,
                inliers=inliers,
                reproj_err_px=reproj,
            )

        next_h = heading_idx + 1
        if next_h >= self.headings_per_stop:
            self._scan_needed_after_stride = False
            rem_dist = math.hypot(tx - float(self.world_model.pose_x_m), ty - float(self.world_model.pose_y_m))
            if rem_dist <= 0.75:
                visited.add(tid)
                note = f"Finished 360° scan at {tid} ({len(visited)}/{len(queue)} stops · {backend or 'capture-only'})."
                self.store.update_mission(
                    status="scanning",
                    visited_anchors=sorted(visited),
                    current_anchor_id="",
                    current_heading_idx=0,
                    last_note=note,
                )
            else:
                note = f"Captured 360° mid-stride ({rem_dist:.2f}m left to {tid}) — taking next couple of steps."
                self.store.update_mission(
                    status="scanning",
                    current_anchor_id=tid,
                    current_heading_idx=0,
                    last_note=note,
                )
        else:
            note = f"Scanning {tid} heading {next_h}/{self.headings_per_stop} (yaw={float(self.world_model.pose_yaw_deg):.0f}°, σ={sig_xy*100:.0f}cm)."
            self.store.update_mission(
                status="scanning",
                current_anchor_id=tid,
                current_heading_idx=next_h,
                last_note=note,
            )

        return {
            "acted": True,
            "kind": "floorplan_scan",
            "anchor_id": tid,
            "heading_idx": heading_idx,
            "backend": backend,
            "ingest": ingest_res,
            "note": note,
            "floorplan": self.store.snapshot(),
        }
