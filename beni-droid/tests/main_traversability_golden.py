"""Frozen copy of `compute_traversability_from_metric_depth` from origin/main (18b1e7b), for golden comparison.

Do not edit: tests compare today's producer against this on maps where every pixel is a valid measurement, so the
validity mask added for unusable maps must not change a normal scan.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

NUM_DEPTH_SECTORS = 21
SECTOR_HALF_FOV_DEG = 45.0
SECTOR_ANGLES_DEG = np.linspace(-SECTOR_HALF_FOV_DEG, SECTOR_HALF_FOV_DEG, NUM_DEPTH_SECTORS, dtype=np.float32)


def main_compute_traversability_from_metric_depth(
    depth_m: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_height_m: float = 0.24,
    pitch_deg: float = 0.0,
    latency_ms: float = 0.0,
    source: str = "depth_anything_v2",
    auto_calibrate_floor_scale: bool = False,
) -> dict[str, Any]:
    """Project a metric depth map `(H, W)` in meters into a 2.5D 21-sector robot-frame traversability scan.

    Camera conventions:
      - `u` increases left -> right; robot `+left` is `-((u - cx) / fx) * d`.
      - `v` increases top -> bottom; height above floor is `cam_height_m + (sin(pitch) - y_cam * cos(pitch)) * d`
        (compensated for camera optical pitch_deg: nose-up positive pitch).
      - When `auto_calibrate_floor_scale=True` (used for real `Depth-Anything-V2-Metric-Indoor-Small` output on
        Beni's 90.2 deg ultra-wide lens), calibrates the focal-length scale factor against the known floor-plane
        geometry in the bottom strip (clamped to `[0.36, 0.56]`, falling back to optical baseline `0.45` when nose
        is close to a wall/sofa with no visible floor).
    """
    if depth_m is None or depth_m.ndim != 2 or depth_m.size < 64:
        return {"ok": False, "reason": "invalid_depth_map"}

    # Downsample to fast working resolution (~96x128) for < 1.5 ms vectorized geometry!
    h_in, w_in = depth_m.shape
    stride_y = max(1, h_in // 96)
    stride_x = max(1, w_in // 128)
    d = np.asarray(depth_m[::stride_y, ::stride_x], dtype=np.float32)
    h, w = d.shape
    sx = float(w_in) / float(w)
    sy = float(h_in) / float(h)
    fx_s = float(fx) / sx
    fy_s = float(fy) / sy
    cx_s = float(cx) / sx
    cy_s = float(cy) / sy

    # Mask valid raw range before optional floor-plane scale calibration
    d_raw = np.clip(np.nan_to_num(d, nan=6.0, posinf=6.0, neginf=0.14), 0.14, 10.0)

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x_cam = (uu - cx_s) / max(1.0, fx_s)  # +right
    y_cam = (vv - cy_s) / max(1.0, fy_s)  # +down

    # Optical pitch compensation (+pitch_deg = camera pitched up; verified +10..11 deg on live physical Beni)
    pr = math.radians(max(-25.0, min(25.0, float(pitch_deg))))
    cp, sp = math.cos(pr), math.sin(pr)
    ray_dz = sp - y_cam * cp  # vertical component of camera ray in world Frame A (+up)

    depth_scale = 1.0
    if auto_calibrate_floor_scale:
        # Depth-Anything-V2-Metric-Indoor-Small (trained on NYU ~58 deg FOV) overestimates distances by ~2.2x
        # on Beni's 90.2 deg ultra-wide lens. Self-calibrate against the known floor plane in the bottom strip!
        floor_band = (vv >= h * 0.76) & (vv <= h * 0.97) & (ray_dz < -0.18)
        if int(np.count_nonzero(floor_band)) >= 40:
            d_band = d_raw[floor_band]
            # If bottom strip is already very close (<0.75m raw -> nose pressed against sofa/wall), use optical baseline
            if float(np.percentile(d_band, 25)) < 0.75:
                depth_scale = 0.45
            else:
                d_floor_exp = -float(cam_height_m) / np.minimum(-0.05, ray_dz[floor_band])
                ratios = d_floor_exp / np.maximum(0.15, d_band)
                # 25th percentile picks the farthest surface in the bottom band (the actual flat floor, not toys!)
                depth_scale = float(np.clip(np.percentile(ratios, 25), 0.36, 0.56))
        else:
            depth_scale = 0.45

    d_clipped = np.clip(d_raw * float(depth_scale), 0.14, 4.50)

    fwd_c = d_clipped
    up_c = -y_cam * d_clipped  # +up in camera frame
    left_m = -x_cam * d_clipped  # +left in robot Frame A convention

    fwd_m = fwd_c * cp - up_c * sp
    z_h = float(cam_height_m) + (fwd_c * sp + up_c * cp)

    # Ignore pixels behind camera or higher than robot head + margin (> 0.44 m)
    valid_fwd = (fwd_m >= 0.14) & (fwd_m <= 3.50)
    ang_deg = np.degrees(np.arctan2(left_m, np.maximum(0.05, fwd_m)))  # +left, -right

    # Band 1: Blocking body-height obstacles (6.5 cm .. 42 cm above floor)
    obs_mask = valid_fwd & (z_h >= 0.065) & (z_h <= 0.42)
    # Band 2: Climbable low lips / rug edges / flat toys / cords (2.2 cm .. 6.5 cm)
    lip_mask = valid_fwd & (z_h >= 0.022) & (z_h < 0.065) & (fwd_m <= 1.60)
    # Band 3: Floor drop-off / stair cliff risk (z < -0.07 m within 0.90 m in lower image)
    cliff_mask = valid_fwd & (vv >= h * 0.55) & (z_h < -0.07) & (fwd_m <= 0.90)

    half_step = SECTOR_HALF_FOV_DEG / max(1, (NUM_DEPTH_SECTORS - 1) / 2.0) * 0.5
    sector_clear: list[float] = []
    sector_lip: list[float] = []
    sector_cliff: list[float] = []
    obs_pts_local: list[list[float]] = []
    free_rays_local: list[list[float]] = []

    for center_deg in SECTOR_ANGLES_DEG:
        in_sec = (ang_deg >= (center_deg - half_step)) & (ang_deg < (center_deg + half_step))
        obs_d = fwd_m[obs_mask & in_sec]
        if obs_d.size >= 8:
            # 10th percentile ignores single-pixel depth noise while catching real thin chair legs!
            clr_m = float(np.percentile(obs_d, 10))
        else:
            clr_m = 3.50
        clr_m = round(max(0.14, min(3.50, clr_m)), 3)
        sector_clear.append(clr_m)

        lip_d = fwd_m[lip_mask & in_sec]
        if lip_d.size >= 10:
            l_m = float(np.percentile(lip_d, 15))
        else:
            l_m = 3.50
        sector_lip.append(round(max(0.14, min(3.50, l_m)), 3))

        cl_cnt = int(np.count_nonzero(cliff_mask & in_sec))
        tot_low = max(1, int(np.count_nonzero(valid_fwd & (vv >= h * 0.55) & in_sec)))
        cliff_r = round(min(1.0, (cl_cnt / float(tot_low)) * 2.5), 3)
        sector_cliff.append(cliff_r)

        # Compact obstacle point per blocked sector (< 2.4 m) for Frame-A clutter memory
        if clr_m < 2.35 and abs(float(center_deg)) <= 42.0:
            rad = math.radians(float(center_deg))
            obs_pts_local.append([round(clr_m * math.cos(rad), 3), round(clr_m * math.sin(rad), 3)])
        # Free ray for every sector so clear doorways & moved obstacles wipe stale clutter memory cleanly
        free_rays_local.append([round(float(center_deg), 1), round(max(0.15, clr_m - 0.12), 3)])

    # Center corridor [-18 deg .. +18 deg] -> sectors 6..14
    center_slice = sector_clear[6:15]
    min_front_m = min(center_slice) if center_slice else 3.0
    center_lips = sector_lip[7:14]
    min_lip_m = min(center_lips) if center_lips else 3.0
    climbable_front = bool(min_lip_m < 0.85 and min_front_m >= 1.05 and max(sector_cliff[6:15]) < 0.35)

    # Smooth 3-sector window to find widest safe navigable gap (avoiding narrow cracks < robot width!)
    best_idx = NUM_DEPTH_SECTORS // 2
    best_score = -1.0
    for i in range(1, NUM_DEPTH_SECTORS - 1):
        win_clr = min(sector_clear[i - 1], sector_clear[i], sector_clear[i + 1])
        cliff_pen = max(sector_cliff[i - 1], sector_cliff[i], sector_cliff[i + 1]) * 1.5
        center_bonus = 0.12 * (1.0 - abs(float(SECTOR_ANGLES_DEG[i])) / SECTOR_HALF_FOV_DEG)
        sc = win_clr - cliff_pen + center_bonus
        if sc > best_score:
            best_score = sc
            best_idx = i
    best_gap_deg = round(float(SECTOR_ANGLES_DEG[best_idx]), 1)
    best_gap_clr = round(min(sector_clear[max(0, best_idx - 1) : min(NUM_DEPTH_SECTORS, best_idx + 2)]), 3)

    return {
        "ok": True,
        "source": source,
        "sector_clearance_m": sector_clear,
        "sector_lip_m": sector_lip,
        "sector_cliff_risk": sector_cliff,
        "min_front_m": round(min_front_m, 3),
        "climbable_front": climbable_front,
        "climbable_lip_dist_m": round(min_lip_m, 3),
        "climbable_landing_clear_m": round(min_front_m, 3),
        "best_gap_deg": best_gap_deg,
        "best_gap_clearance_m": best_gap_clr,
        "obstacle_points_local": obs_pts_local,
        "free_rays_local": free_rays_local,
        "latency_ms": round(float(latency_ms), 1),
    }
