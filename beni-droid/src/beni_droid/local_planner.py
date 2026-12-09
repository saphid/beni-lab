"""Real-time 2.5D Obstacle-Proof Local Planner, Clutter Memory & Adaptive Rug Locomotion.

Designed specifically for physical wheeled-leg quadrupeds (Beni LZ110, 25 cm camera height,
calibrated 90.2 deg HFOV) running on real living-room floors with sculpted rugs, scattered toys,
and furniture legs:

  1. `DepthTraversabilitySnapshot` — compact 21-sector polar 2.5D clearance representation
     produced by `Depth-Anything-V2-Metric-Indoor-Small` on MacBook MPS (~12 ms/frame) or
     fallback visual clearance when offline.
  2. `LocalObstacleMemory` — decaying Frame-A `(x_m, y_m)` clutter map (180 s TTL, 0.10 m cells)
     stamped from both live depth obstacles and physical stall/bump hits, with free-ray clearing
     so Beni never drives back into the same toy garage or sofa corner 15 s later.
  3. `AdaptiveGaitController` — 4-tier closed-loop slip & obstacle gait controller that dynamically
     adjusts Beni's SDK `height` (`0.52 -> 0.82 -> 0.92`), `SpeedGear` (`STANDARD -> SPORT`),
     curved-arc steering (replacing wheel-binding zero-forward rug pivots), optional `AUTO_JUMP`
     over safe climbable lips, and fast early-abort (`3.5 s`) into System-2 Neon Unstick.
  4. `MPPIGridPlanner` — vectorized pure-NumPy 31-trajectory Model Predictive Path Integral
     local planner (`< 2 ms` on CPU) scoring smooth curved arcs over a 1.4 s horizon against
     2.5D depth, decaying clutter memory, static floorplan walls/closed doors, and the hard
     quiet-hours geofence.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from beni_droid.depth_contract import (
    DEPTH_MIN_VALID_COVERAGE,
    SCAN_MAX_RANGE_M,
    UNOBSERVED_SECTOR_CLEARANCE_M,
    UNOBSERVED_SECTOR_CLIFF_RISK,
    check_depth_reply,
)
from beni_droid.sdk_protocol import NAV_FLAG_AUTO_JUMP, NAV_FLAG_OBSTACLE_AVOIDANCE

# 21 polar angular sectors across [-45 deg, +45 deg] (CCW: +deg = LEFT, -deg = RIGHT)
NUM_DEPTH_SECTORS = 21
SECTOR_HALF_FOV_DEG = 45.0
SECTOR_ANGLES_DEG = np.linspace(-SECTOR_HALF_FOV_DEG, SECTOR_HALF_FOV_DEG, NUM_DEPTH_SECTORS, dtype=np.float32)

# Depth validity (`compute_traversability_from_metric_depth`). A pixel is a measurement only if its raw depth is
# finite, positive and no farther than the model can emit: Depth-Anything-V2-Metric-Indoor predicts in (0, 20] m.
# NaN, +-Inf, zero, negative or larger values are holes, never distances.
DEPTH_MAX_VALID_RAW_M = 20.0
# Fewer valid pixels than DEPTH_MIN_VALID_COVERAGE (`depth_contract`, shared with the client check) of the forward
# field (every pixel whose ray falls in the sector fan), or of its floor-facing part (rays that descend), and the
# whole scan is unusable: `ok: false`, never a scan built from what little is left.
# A sector is observed only with at least this many valid floor-facing pixels AND this share valid of its
# floor-facing pixels, of its nearest floor band (the DEPTH_NEAR_FLOOR_BAND_SHARE of its floor-facing pixels with the
# shortest ground range, where a close obstacle shows) and of its other pixels. An unobserved sector reads blocked
# (`depth_contract.UNOBSERVED_SECTOR_*`): no obstacle point and no free ray, so it neither stamps nor clears memory.
DEPTH_MIN_SECTOR_VALID_PX = 16
DEPTH_MIN_SECTOR_VALID_SHARE = 0.5
DEPTH_NEAR_FLOOR_BAND_SHARE = 0.25

DEFAULT_STANCE_HEIGHT = 16.0 / 31.0  # ~0.516
RUG_STANCE_HEIGHT = 0.82
CLIMB_STANCE_HEIGHT = 0.92


def wrap_angle_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


@dataclass
class DepthTraversabilitySnapshot:
    """Compact 2.5D robot-frame traversability scan from monocular metric depth."""

    ts: float = 0.0
    valid: bool = False
    source: str = "none"  # "depth_anything_v2" | "visual_fallback" | "none"
    sector_clearance_m: tuple[float, ...] = tuple([3.0] * NUM_DEPTH_SECTORS)
    sector_lip_m: tuple[float, ...] = tuple([3.0] * NUM_DEPTH_SECTORS)
    sector_cliff_risk: tuple[float, ...] = tuple([0.0] * NUM_DEPTH_SECTORS)
    min_front_m: float = 3.0
    climbable_front: bool = False
    climbable_lip_dist_m: float = 3.0
    climbable_landing_clear_m: float = 3.0
    best_gap_deg: float = 0.0
    best_gap_clearance_m: float = 3.0
    obstacle_points_local: list[tuple[float, float]] = field(default_factory=list)  # (fwd_m, left_m)
    free_rays_local: list[tuple[float, float]] = field(default_factory=list)  # (angle_deg, free_dist_m)
    latency_ms: float = 0.0

    @classmethod
    def from_api_dict(cls, data: dict[str, Any], *, now: float | None = None) -> DepthTraversabilitySnapshot:
        """Fail closed: valid only if `depth_contract.check_depth_reply` accepts the reply (every sector field present,
        NUM_DEPTH_SECTORS finite values, finite `min_front_m`, contract 1 with the producer's coverage evidence). Nothing
        safety-relevant defaults to "clear": optional fields missing from a contract-1 reply default to blocked /
        not climbable, and malformed points or rays invalidate the whole reply. Never raises."""
        ts = time.monotonic() if now is None else float(now)
        why = check_depth_reply(data)
        if why:
            return cls(ts=ts, valid=False, source=f"rejected:{why}")
        try:
            return cls._parse_checked_reply(data, ts)
        except (TypeError, ValueError, OverflowError) as exc:
            return cls(ts=ts, valid=False, source=f"rejected:malformed:{type(exc).__name__}")

    @classmethod
    def _parse_checked_reply(cls, data: dict[str, Any], ts: float) -> DepthTraversabilitySnapshot:
        def _finite_float(v: Any) -> float:
            f = float(v)
            if not math.isfinite(f):
                raise ValueError("non-finite")
            return f

        def _opt(key: str, conservative: float) -> float:
            return _finite_float(data[key]) if data.get(key) is not None else conservative

        obs_pts: list[tuple[float, float]] = []
        for pt in (data.get("obstacle_points_local") or [])[:48]:
            if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
                raise ValueError("obstacle point")
            obs_pts.append((_finite_float(pt[0]), _finite_float(pt[1])))
        free_rays: list[tuple[float, float]] = []
        for ray in (data.get("free_rays_local") or [])[:21]:
            if not (isinstance(ray, (list, tuple)) and len(ray) >= 2):
                raise ValueError("free ray")
            free_rays.append((_finite_float(ray[0]), _finite_float(ray[1])))

        return cls(
            ts=ts,
            valid=True,
            source=str(data.get("source") or "depth_anything_v2"),
            sector_clearance_m=tuple(float(v) for v in data["sector_clearance_m"]),
            sector_lip_m=tuple(float(v) for v in data["sector_lip_m"]),
            sector_cliff_risk=tuple(float(v) for v in data["sector_cliff_risk"]),
            min_front_m=float(data["min_front_m"]),
            # Conservative when absent: not climbable, no landing, no open gap (a missing gap reads as narrow).
            climbable_front=data.get("climbable_front") is True,
            climbable_lip_dist_m=_opt("climbable_lip_dist_m", 0.0),
            climbable_landing_clear_m=_opt("climbable_landing_clear_m", 0.0),
            best_gap_deg=_opt("best_gap_deg", 0.0),
            best_gap_clearance_m=_opt("best_gap_clearance_m", 0.0),
            obstacle_points_local=obs_pts,
            free_rays_local=free_rays,
            latency_ms=_opt("latency_ms", 0.0),
        )

    def to_summary(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "source": self.source,
            "min_front_m": round(self.min_front_m, 2),
            "climbable_front": self.climbable_front,
            "best_gap_deg": round(self.best_gap_deg, 1),
            "best_gap_clearance_m": round(self.best_gap_clearance_m, 2),
            "obstacle_points": len(self.obstacle_points_local),
            "latency_ms": round(self.latency_ms, 1),
        }

    def rotated_by_yaw_delta(self, dyaw_deg: float) -> DepthTraversabilitySnapshot | None:
        """Return a shifted polar snapshot compensated for robot rotation `dyaw_deg` (+CCW left).

        Returns None if `|dyaw_deg| > 40 deg` or this snapshot is invalid. Unobserved edge sectors
        default conservatively to `0.55 m` so Beni never drives blind into unmeasured corners.
        """
        if not self.valid or abs(float(dyaw_deg)) > 40.0:
            return None
        step_deg = (2.0 * SECTOR_HALF_FOV_DEG) / max(1, NUM_DEPTH_SECTORS - 1)  # 4.5 deg
        # If robot rotated +CCW left by +9 deg, an obstacle previously at +9 deg is now at 0 deg (index shifts DOWN)
        shift = int(round(float(dyaw_deg) / step_deg))
        if shift == 0:
            return self
        n = NUM_DEPTH_SECTORS
        new_clr = [0.55] * n
        new_lip = [3.0] * n
        new_cliff = [0.0] * n
        for i in range(n):
            src_i = i + shift
            if 0 <= src_i < n:
                new_clr[i] = float(self.sector_clearance_m[src_i])
                new_lip[i] = float(self.sector_lip_m[src_i])
                new_cliff[i] = float(self.sector_cliff_risk[src_i])
        min_front = min(new_clr[6:15]) if len(new_clr) >= 15 else min(new_clr)
        return DepthTraversabilitySnapshot(
            ts=self.ts,
            valid=True,
            source=f"{self.source}_rot",
            sector_clearance_m=tuple(round(v, 3) for v in new_clr),
            sector_lip_m=tuple(round(v, 3) for v in new_lip),
            sector_cliff_risk=tuple(round(v, 3) for v in new_cliff),
            min_front_m=round(min_front, 3),
            climbable_front=False,
            best_gap_deg=round(float(self.best_gap_deg) - float(dyaw_deg), 1),
            best_gap_clearance_m=self.best_gap_clearance_m,
            obstacle_points_local=[],
            free_rays_local=[],
            latency_ms=self.latency_ms,
        )


def compute_traversability_from_metric_depth(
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

    Fails closed on holes: only valid pixels (finite, positive, <= `DEPTH_MAX_VALID_RAW_M`) are projected, and
    coverage counts both the projected samples and the full-resolution pixels they stand for. If fewer than
    `DEPTH_MIN_VALID_COVERAGE` of the forward field is valid the reply is `ok: false` with
    `reason: "insufficient_valid_depth"`; otherwise every sector with too little valid depth, or a blind nearest
    floor band, reads blocked (`UNOBSERVED_SECTOR_*`). A map with every pixel valid gives exactly the scan it always
    did, with one exception: nose-up at steep pitch (about 19-25 deg), the outermost sectors (0 and
    NUM_DEPTH_SECTORS - 1) can see no floor at all even on a fully finite open floor. Their nearest floor band is then
    blind, so they read blocked (0 m) where the old producer reported open (3.5 m). That is intended (no floor seen
    is no floor known); they are not reopened.
    """
    if depth_m is None or depth_m.ndim != 2 or depth_m.size < 64:
        return {"ok": False, "reason": "invalid_depth_map"}

    # Validity mask: holes never become distances (they used to be filled with 6 m / 0.14 m and read as open floor).
    full = np.asarray(depth_m, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        valid_full = np.isfinite(full) & (full > 0.0) & (full <= DEPTH_MAX_VALID_RAW_M)

    # Downsample to fast working resolution (~96x128) for < 1.5 ms vectorized geometry!
    h_in, w_in = depth_m.shape
    stride_y = max(1, h_in // 96)
    stride_x = max(1, w_in // 128)
    d = full[::stride_y, ::stride_x]
    valid_px = valid_full[::stride_y, ::stride_x]
    h, w = d.shape
    sx = float(w_in) / float(w)
    sy = float(h_in) / float(h)
    fx_s = float(fx) / sx
    fy_s = float(fy) / sy
    cx_s = float(cx) / sx
    cy_s = float(cy) / sy

    # Valid share of the full-resolution pixels each working cell stands for (1.0 everywhere on a valid map). Coverage
    # of a field is the lesser of its valid samples (what gets projected) and its valid full-resolution pixels (what
    # was measured), so neither a lattice of valid samples over holes nor valid pixels around holed samples passes.
    pad = ((0, h * stride_y - h_in), (0, w * stride_x - w_in))

    def _footprint_sum(m: np.ndarray) -> np.ndarray:
        return np.pad(m, pad).reshape(h, stride_y, w, stride_x).sum(axis=(1, 3))

    footprint_valid = _footprint_sum(valid_full) / _footprint_sum(np.ones_like(valid_full))
    # Raw range clamp before optional floor-plane scale calibration (holes get a placeholder and are masked out below)
    d_raw = np.clip(np.where(valid_px, d, 1.0), 0.14, 10.0)

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x_cam = (uu - cx_s) / max(1.0, fx_s)  # +right
    y_cam = (vv - cy_s) / max(1.0, fy_s)  # +down

    # Optical pitch compensation (+pitch_deg = camera pitched up; verified +10..11 deg on live physical Beni)
    pr = math.radians(max(-25.0, min(25.0, float(pitch_deg))))
    cp, sp = math.cos(pr), math.sin(pr)
    ray_dz = sp - y_cam * cp  # vertical component of camera ray in world Frame A (+up)

    # Forward field: the pixels whose ray falls in the sector fan. A ray's bearing does not depend on its depth, so
    # every pixel, hole or not, has a sector: coverage is counted per sector from geometry, not from measurements.
    # Coverage is held separately for rays that descend to the floor (where low obstacles, lips and drop-offs show)
    # and for the rest: a map that is valid only above the horizon has not seen the floor, whatever its total.
    half_step = SECTOR_HALF_FOV_DEG / max(1, (NUM_DEPTH_SECTORS - 1) / 2.0) * 0.5
    ray_fwd = cp + y_cam * sp  # forward component of the unit-depth ray
    ray_ang_deg = np.degrees(np.arctan2(-x_cam, np.maximum(1e-6, ray_fwd)))
    in_fan = (ray_fwd > 0.0) & (ray_ang_deg >= -SECTOR_HALF_FOV_DEG - half_step) & (ray_ang_deg < SECTOR_HALF_FOV_DEG + half_step)
    ray_down = ray_dz < 0.0
    # Ground range of a floor-facing ray per metre of camera height (orders a sector's floor rays near to far).
    floor_range = ray_fwd / np.maximum(1e-6, -ray_dz)

    def _valid_n(field_mask: np.ndarray) -> float:
        return min(float(np.count_nonzero(field_mask & valid_px)), float(np.sum(footprint_valid[field_mask])))

    def _valid_share(field_mask: np.ndarray, empty: float) -> float:
        n = int(np.count_nonzero(field_mask))
        return _valid_n(field_mask) / float(n) if n else empty

    valid_fraction = _valid_share(in_fan, 0.0)
    floor_fraction = _valid_share(in_fan & ray_down, 0.0)  # no floor in view: nothing near the robot was seen
    if min(valid_fraction, floor_fraction) < DEPTH_MIN_VALID_COVERAGE:
        return {
            "ok": False,
            "reason": "insufficient_valid_depth",
            "depth_valid_fraction": round(valid_fraction, 3),
            "depth_valid_floor_fraction": round(floor_fraction, 3),
        }

    depth_scale = 1.0
    if auto_calibrate_floor_scale:
        # Depth-Anything-V2-Metric-Indoor-Small (trained on NYU ~58 deg FOV) overestimates distances by ~2.2x
        # on Beni's 90.2 deg ultra-wide lens. Self-calibrate against the known floor plane in the bottom strip!
        floor_band = valid_px & (vv >= h * 0.76) & (vv <= h * 0.97) & (ray_dz < -0.18)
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

    # Ignore holes, pixels behind camera or higher than robot head + margin (> 0.44 m)
    valid_fwd = valid_px & (fwd_m >= 0.14) & (fwd_m <= 3.50)
    ang_deg = np.degrees(np.arctan2(left_m, np.maximum(0.05, fwd_m)))  # +left, -right

    # Band 1: Blocking body-height obstacles (6.5 cm .. 42 cm above floor)
    obs_mask = valid_fwd & (z_h >= 0.065) & (z_h <= 0.42)
    # Band 2: Climbable low lips / rug edges / flat toys / cords (2.2 cm .. 6.5 cm)
    lip_mask = valid_fwd & (z_h >= 0.022) & (z_h < 0.065) & (fwd_m <= 1.60)
    # Band 3: Floor drop-off / stair cliff risk (z < -0.07 m within 0.90 m in lower image)
    cliff_mask = valid_fwd & (vv >= h * 0.55) & (z_h < -0.07) & (fwd_m <= 0.90)

    sector_clear: list[float] = []
    sector_lip: list[float] = []
    sector_cliff: list[float] = []
    obs_pts_local: list[list[float]] = []
    free_rays_local: list[list[float]] = []
    unobserved: list[int] = []

    for sec_i, center_deg in enumerate(SECTOR_ANGLES_DEG):
        geo_sec = in_fan & (ray_ang_deg >= (center_deg - half_step)) & (ray_ang_deg < (center_deg + half_step))
        floor_sec = geo_sec & ray_down
        if (
            _valid_n(floor_sec) < DEPTH_MIN_SECTOR_VALID_PX
            or _valid_share(floor_sec, 0.0) < DEPTH_MIN_SECTOR_VALID_SHARE
            or _valid_share(
                floor_sec & (floor_range <= np.quantile(floor_range[floor_sec], DEPTH_NEAR_FLOOR_BAND_SHARE)), 0.0
            )
            < DEPTH_MIN_SECTOR_VALID_SHARE
            or _valid_share(geo_sec & ~ray_down, 1.0) < DEPTH_MIN_SECTOR_VALID_SHARE
        ):
            # Not observed (holes, a blind nearest floor band, or outside the camera's view): blocked, and it neither
            # stamps nor clears memory.
            unobserved.append(sec_i)
            sector_clear.append(UNOBSERVED_SECTOR_CLEARANCE_M)
            sector_lip.append(UNOBSERVED_SECTOR_CLEARANCE_M)
            sector_cliff.append(UNOBSERVED_SECTOR_CLIFF_RISK)
            continue

        in_sec = (ang_deg >= (center_deg - half_step)) & (ang_deg < (center_deg + half_step))
        obs_d = fwd_m[obs_mask & in_sec]
        if obs_d.size >= 8:
            # 10th percentile ignores single-pixel depth noise while catching real thin chair legs!
            clr_m = float(np.percentile(obs_d, 10))
        else:
            clr_m = SCAN_MAX_RANGE_M
        clr_m = round(max(0.14, min(SCAN_MAX_RANGE_M, clr_m)), 3)
        sector_clear.append(clr_m)

        lip_d = fwd_m[lip_mask & in_sec]
        if lip_d.size >= 10:
            l_m = float(np.percentile(lip_d, 15))
        else:
            l_m = SCAN_MAX_RANGE_M
        sector_lip.append(round(max(0.14, min(SCAN_MAX_RANGE_M, l_m)), 3))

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
        "depth_valid_fraction": round(valid_fraction, 3),
        "depth_valid_floor_fraction": round(floor_fraction, 3),
        "unobserved_sectors": unobserved,
    }


# Strength order of `LocalObstacleMemory` cell sources (higher = stronger evidence). A stamp from a
# weaker source never replaces a stronger cell's source, timestamp or TTL: a monocular depth hit landing
# on a physical `stall_bump` contact must not strip its hardness, ray-clear protection or 180 s TTL.
# The memory stamps exactly two sources today: "depth" (stamp_depth_frame) and "stall_bump"
# (stamp_stall_point). Any other caller-supplied source ranks between them, because `_cell_ttl` already
# gives it the long TTL but `active_points_with_flags` never makes it hard.
MEMORY_SOURCE_RANK: dict[str, int] = {"depth": 0, "stall_bump": 2}
_MEMORY_SOURCE_RANK_OTHER = 1
# A fresh `stall_bump` contact hard-blocks forward motion, and is immune to free-ray clearing, for this long.
STALL_BUMP_HARD_WINDOW_S = 30.0


def memory_source_rank(source: Any) -> int:
    return MEMORY_SOURCE_RANK.get(str(source), _MEMORY_SOURCE_RANK_OTHER)


# Obstacle-memory clearance radii used by `MPPIGridPlanner` (swept rollout path to a memory cell centre).
MEM_HIT_RADIUS_M = 0.24  # a forward arc may not sweep this close to a fresh (hard) contact
MEM_OPEN_CLEARANCE_M = 0.46  # beyond this, a memory cell costs nothing
# Escape: while Beni starts within MEM_OPEN_CLEARANCE_M of a fresh contact (inside or at the edge of its exclusion
# zone), a forward arc must be a creep arc (nominal ly <= ESCAPE_MAX_LY) and must not reduce its clearance to ANY
# remembered cell (contact or depth, whatever live depth says at that step) below
# min(current clearance, MEM_OPEN_CLEARANCE_M). Pivots stay allowed, and the escape rule ends with the contact's
# hardness (STALL_BUMP_HARD_WINDOW_S), so it cannot trap Beni. No trading clearance for speed next to a contact.
ESCAPE_MAX_LY = 0.30


def swept_point_distances(
    x0: float, y0: float, xs: np.ndarray, ys: np.ndarray, pts: np.ndarray
) -> np.ndarray:
    """Distance from each swept rollout segment to each point: `[K, H, M]`.

    Step `s` of rollout `k` covers the segment from sample `s - 1` (the start pose `(x0, y0)` for `s = 0`) to
    sample `s`, so the check covers the start pose and everything between samples: a fast step can neither jump
    over a cell nor start inside one unnoticed. For a pivot (no translation) every segment is the start pose.
    """
    k_n = xs.shape[0]
    ax = np.concatenate([np.full((k_n, 1), x0, dtype=np.float64), xs[:, :-1].astype(np.float64)], axis=1)
    ay = np.concatenate([np.full((k_n, 1), y0, dtype=np.float64), ys[:, :-1].astype(np.float64)], axis=1)
    abx = xs.astype(np.float64) - ax
    aby = ys.astype(np.float64) - ay
    l2 = np.maximum(abx * abx + aby * aby, 1e-12)
    px = pts[:, 0].astype(np.float64)[None, None, :]
    py = pts[:, 1].astype(np.float64)[None, None, :]
    rel_x = px - ax[:, :, None]
    rel_y = py - ay[:, :, None]
    u = np.clip((rel_x * abx[:, :, None] + rel_y * aby[:, :, None]) / l2[:, :, None], 0.0, 1.0)
    return np.hypot(rel_x - u * abx[:, :, None], rel_y - u * aby[:, :, None])


class LocalObstacleMemory:
    """Short-term Frame-A `(x_m, y_m)` decaying clutter costmap (180 s TTL, 0.10 m cells).

    Remembers toys, shoes, chair legs, and rug-stall spots in unified world coordinates so Beni
    routes cleanly around them instead of bumping the same object 15 seconds later, while
    automatically clearing cells when free depth rays confirm the obstacle moved away!

    A cell holds its strongest evidence (`source`, `ts`, `weight`) and, separately, the latest weaker evidence
    stamped on it (`under`, e.g. a depth hit on a `stall_bump` contact) with its own `ts` / `weight` / TTL. The
    weaker evidence never touches the stronger one (a depth hit cannot extend a contact's hardness, ray-clear
    protection or TTL), but it is not lost either: the cell's weight is the stronger of the two, and when the
    contact expires the cell carries on as that depth obstacle, measured from the depth hit.
    """

    def __init__(self, *, cell_size_m: float = 0.10, ttl_s: float = 180.0, depth_ttl_s: float = 22.0, max_cells: int = 160) -> None:
        self.cell_size_m = max(0.05, float(cell_size_m))
        self.ttl_s = max(20.0, float(ttl_s))
        self.depth_ttl_s = max(12.0, min(self.ttl_s, float(depth_ttl_s)))
        self.max_cells = max(40, int(max_cells))
        # (gx, gy) -> {"x_m", "y_m", "weight", "ts", "source"}
        self._cells: dict[tuple[int, int], dict[str, Any]] = {}

    def _key(self, x_m: float, y_m: float) -> tuple[int, int]:
        return (int(round(float(x_m) / self.cell_size_m)), int(round(float(y_m) / self.cell_size_m)))

    def _cell_ttl(self, cell: dict[str, Any]) -> float:
        return self.depth_ttl_s if cell.get("source") == "depth" else self.ttl_s

    def _evidence_expired(self, ev: dict[str, Any] | None, t: float) -> bool:
        """One piece of evidence (`{"source", "ts", "weight"}`): a cell's own, or its `under` evidence."""
        return ev is None or (t - float(ev["ts"])) > self._cell_ttl(ev) or float(ev["weight"]) < 0.16

    def _is_expired(self, cell: dict[str, Any], t: float) -> bool:
        """A cell is gone only when its own evidence and its `under` (weaker) evidence have both expired."""
        return self._evidence_expired(cell, t) and self._evidence_expired(cell.get("under"), t)

    def _effective_weight(self, ev: dict[str, Any] | None, t: float) -> float:
        if self._evidence_expired(ev, t):
            return 0.0
        assert ev is not None
        age = max(0.0, t - float(ev["ts"]))
        return float(ev["weight"]) * math.exp(-age / max(15.0, self._cell_ttl(ev) * 0.60))

    def _settle(self, k: tuple[int, int], t: float) -> dict[str, Any] | None:
        """Drop the cell if all its evidence expired; if only its own (stronger) evidence expired, the cell
        becomes its `under` evidence (e.g. a contact past its 180 s TTL carries on as the depth hit seen on it)."""
        cell = self._cells.get(k)
        if cell is None:
            return None
        under = cell.get("under")
        if under is not None and self._evidence_expired(under, t):
            cell.pop("under", None)
            under = None
        if not self._evidence_expired(cell, t):
            return cell
        if under is None:
            self._cells.pop(k, None)
            return None
        cell = {"x_m": cell["x_m"], "y_m": cell["y_m"], "weight": under["weight"], "ts": under["ts"], "source": under["source"]}
        self._cells[k] = cell
        return cell

    def prune(self, now: float | None = None) -> None:
        """Drop expired cells, then enforce `max_cells`.

        Capacity eviction goes by source strength first, then age, then weight: every depth cell (oldest
        first) is dropped before any physical `stall_bump` contact, so a burst of depth hits can never push
        out a recent contact. Contacts are then dropped oldest first, so contacts past their hard window go
        before fresh (hard) ones. If every cell is a fresh contact (more than `max_cells` stalls within
        `STALL_BUMP_HARD_WINDOW_S`, not physically plausible) the cap still holds and the oldest contact,
        the one closest to losing its hardness, goes first: the planner's cost stays bounded (it is linear
        in the cell count) and the newest contacts, the ones nearest the robot, are kept.
        """
        t = time.monotonic() if now is None else float(now)
        for k in list(self._cells):
            self._settle(k, t)
        if len(self._cells) > self.max_cells:
            ordered = sorted(
                self._cells.items(),
                key=lambda kv: (memory_source_rank(kv[1].get("source")), float(kv[1]["ts"]), float(kv[1]["weight"])),
            )
            for k, _ in ordered[: len(self._cells) - self.max_cells]:
                self._cells.pop(k, None)

    def stamp_world_point(
        self,
        x_m: float,
        y_m: float,
        *,
        weight: float = 0.85,
        source: str = "depth",
        now: float | None = None,
    ) -> None:
        t = time.monotonic() if now is None else float(now)
        k = self._key(x_m, y_m)
        prev = self._cells.get(k)
        if prev is not None and self._evidence_expired(prev, t) and not self._evidence_expired(prev.get("under"), t):
            # Expiry first: a contact past its TTL is no evidence; the cell is now the depth hit seen under it.
            prev = self._settle(k, t)
        live_prev = prev is not None and not self._is_expired(prev, t)
        if live_prev and memory_source_rank(source) < memory_source_rank(prev.get("source")):
            # Weaker evidence (e.g. a depth hit on a stall_bump contact) goes to `under` and leaves the stronger
            # evidence untouched: the contact keeps its hardness, ray-clear protection and TTL, all measured from
            # the original contact (noisy depth cannot prolong a hard block), while the depth hit keeps its own
            # freshness for when the contact expires.
            under = prev.get("under")
            if self._evidence_expired(under, t):
                under = None
            if under is not None and memory_source_rank(source) < memory_source_rank(under.get("source")):
                return  # weaker still than the evidence already under the contact
            # Merged with the cell's weight as a plain overwrite always was (max(new, 0.85 * previous)), so once
            # the contact expires the cell is exactly the depth obstacle it was before contacts were kept apart.
            prev["under"] = self._evidence(under if under is not None else prev, k, weight=weight, source=source, t=t)
            return
        # Same or stronger source (or nothing live): merge as the memory always has (an expired cell not yet
        # pruned still merges, exactly as before).
        new_cell = self._evidence(prev, k, weight=weight, source=source, t=t)
        if live_prev and memory_source_rank(source) > memory_source_rank(prev.get("source")):
            # A contact on a live depth cell: the depth evidence (live, as `prev` was settled above) stays
            # underneath with its own freshness.
            new_cell["under"] = {key: prev[key] for key in ("x_m", "y_m", "weight", "ts", "source")}
        elif live_prev and prev.get("under") is not None and not self._evidence_expired(prev["under"], t):
            new_cell["under"] = prev["under"]  # same source again: what was underneath stays underneath
        self._cells[k] = new_cell

    def _evidence(
        self, prev: dict[str, Any] | None, k: tuple[int, int], *, weight: float, source: str, t: float
    ) -> dict[str, Any]:
        """New evidence stamped at `t`, merged with `prev` (same cell or same `under` slot) as the memory always
        has: weight = max(new, 0.85 * previous)."""
        new_w = max(float(weight), float(prev["weight"]) * 0.85) if prev else float(weight)
        return {
            "x_m": round(k[0] * self.cell_size_m, 2),
            "y_m": round(k[1] * self.cell_size_m, 2),
            "weight": round(min(1.5, new_w), 3),
            "ts": t,
            "source": source,
        }

    def stamp_stall_point(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw_deg: float,
        *,
        dist_m: float = 0.34,
        now: float | None = None,
    ) -> tuple[float, float]:
        """Stamp a high-confidence temporary obstacle ahead of Beni when wheels physically stall."""
        rad = math.radians(float(robot_yaw_deg))
        ox = float(robot_x) + math.cos(rad) * float(dist_m)
        oy = float(robot_y) + math.sin(rad) * float(dist_m)
        self.stamp_world_point(ox, oy, weight=1.35, source="stall_bump", now=now)
        self.prune(now)
        return (round(ox, 2), round(oy, 2))

    def stamp_depth_frame(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw_deg: float,
        depth_snap: DepthTraversabilitySnapshot,
        *,
        now: float | None = None,
    ) -> None:
        """Transform local depth hits into Frame A, stamp obstacles, and clear cells along free rays."""
        if not depth_snap.valid:
            return
        t = time.monotonic() if now is None else float(now)
        rad = math.radians(float(robot_yaw_deg))
        cy, sy = math.cos(rad), math.sin(rad)

        # 1. Exact-cell ray-clear along all 21 free rays (keeps thin table legs beside narrow doorways intact!)
        if self._cells and depth_snap.free_rays_local:
            for ang_deg, free_d in depth_snap.free_rays_local:
                ray_rad = rad + math.radians(float(ang_deg))
                rc, rs = math.cos(ray_rad), math.sin(ray_rad)
                step = 0.15
                max_clear = min(2.2, float(free_d) - 0.18)
                while step < max_clear:
                    px = float(robot_x) + rc * step
                    py = float(robot_y) + rs * step
                    cell = self._cells.get(self._key(px, py))
                    if cell is not None:
                        if cell.get("source") != "stall_bump" or (t - float(cell["ts"])) > STALL_BUMP_HARD_WINDOW_S:
                            cell["weight"] = round(float(cell["weight"]) * 0.22, 3)
                        under = cell.get("under")
                        if under is not None:  # never a fresh contact: `under` is always the weaker evidence
                            under["weight"] = round(float(under["weight"]) * 0.22, 3)
                    step += self.cell_size_m

        # 2. Stamp newly seen depth obstacles (ignore distant > 2.0 m noisy edges and robot self-ring < 0.22 m)
        for fwd_m, left_m in depth_snap.obstacle_points_local:
            if 0.22 <= fwd_m <= 2.00:
                wx = float(robot_x) + cy * fwd_m - sy * left_m
                wy = float(robot_y) + sy * fwd_m + cy * left_m
                w = 0.85 if fwd_m < 1.1 else 0.55
                self.stamp_world_point(wx, wy, weight=w, source="depth", now=t)

        self.prune(t)

    def active_points(self, now: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return `(xy [N, 2], weights [N])` of non-expired obstacle cells with exponential time decay."""
        xy, wts, _ = self.active_points_with_flags(now=now)
        return xy, wts

    def active_points_with_flags(self, now: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(xy [N, 2], weights [N], is_hard [N])`.

        Only fresh physical `stall_bump` cells (`age <= 30 s`) mark `is_hard=True`; monocular depth
        memory cells act purely as soft repulsive cost so noisy depth dots NEVER self-imprison Beni!
        """
        t = time.monotonic() if now is None else float(now)
        self.prune(t)
        if not self._cells:
            return (
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=bool),
            )
        pts = []
        wts = []
        hard = []
        for c in self._cells.values():
            age = max(0.0, t - float(c["ts"]))
            own_w = self._effective_weight(c, t)
            # The cell is as strong as its strongest live evidence; hardness comes only from its own (contact)
            # evidence, so depth seen on a contact never makes it hard for longer.
            eff_w = max(own_w, self._effective_weight(c.get("under"), t))
            if eff_w >= 0.14:
                pts.append((float(c["x_m"]), float(c["y_m"])))
                wts.append(eff_w)
                hard.append(bool(c.get("source") == "stall_bump" and age <= STALL_BUMP_HARD_WINDOW_S and own_w >= 0.65))
        if not pts:
            return (
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=bool),
            )
        return (
            np.asarray(pts, dtype=np.float32),
            np.asarray(wts, dtype=np.float32),
            np.asarray(hard, dtype=bool),
        )

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        t = time.monotonic() if now is None else float(now)
        self.prune(t)
        cells = [
            {
                "x_m": c["x_m"],
                "y_m": c["y_m"],
                "weight": round(float(c["weight"]) * math.exp(-max(0.0, t - float(c["ts"])) / max(30.0, self.ttl_s * 0.65)), 2),
                "source": c["source"],
                "age_s": round(max(0.0, t - float(c["ts"])), 1),
                **(
                    {"under_source": c["under"]["source"], "under_age_s": round(max(0.0, t - float(c["under"]["ts"])), 1)}
                    if c.get("under")
                    else {}
                ),
            }
            for c in self._cells.values()
        ]
        cells.sort(key=lambda item: -item["weight"])
        return {"count": len(cells), "ttl_s": self.ttl_s, "cells": cells[:80]}


@dataclass
class GaitDecision:
    """Output of the 4-tier adaptive wheeled-leg gait & rug locomotion controller."""

    tier: int = 0  # 0=normal, 1=rug_high_friction, 2=climbable_lip, 3=boxed_in_abort
    mode: str = "normal"
    height: float = DEFAULT_STANCE_HEIGHT
    speed_gear: str = "standard"  # "standard" | "sport"
    nav_flag: int = NAV_FLAG_OBSTACLE_AVOIDANCE
    slip_ratio: float = 0.0
    no_progress_s: float = 0.0
    prefer_curved_arc: bool = False
    diagonal_bias_deg: float = 0.0
    abort_for_unstick: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "mode": self.mode,
            "height": round(self.height, 2),
            "speed_gear": self.speed_gear,
            "nav_flag": self.nav_flag,
            "slip_ratio": round(self.slip_ratio, 2),
            "no_progress_s": round(self.no_progress_s, 1),
            "prefer_curved_arc": self.prefer_curved_arc,
            "abort_for_unstick": self.abort_for_unstick,
            "reason": self.reason,
        }


class AdaptiveGaitController:
    """Closed-loop 4-tier wheeled-leg slip, rug-breakout & obstacle-climb controller."""

    def __init__(self) -> None:
        self._slip_ema: float = 0.0
        self._no_progress_s: float = 0.0
        self._high_friction_until: float = 0.0
        self._last_pose: tuple[float, float, float] | None = None
        self._last_progress_ts: float = 0.0
        self._last_tier: int = 0
        self._diag_sign: float = 1.0

    def reset(self, *, x_m: float = 0.0, y_m: float = 0.0, yaw_deg: float = 0.0, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        self._slip_ema = 0.0
        self._no_progress_s = 0.0
        self._high_friction_until = 0.0
        self._last_pose = (float(x_m), float(y_m), float(yaw_deg))
        self._last_progress_ts = t
        self._last_tier = 0

    def update(
        self,
        *,
        cmd_ly: float,
        cmd_turn: float,
        vel_mps: float,
        vis_flow: float,
        vis_stalled_s: float,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        dt: float,
        depth_snap: DepthTraversabilitySnapshot | None = None,
        battery_soc: int | None = None,
        person_close_m: float | None = None,
        allow_auto_jump: bool = False,
        now: float | None = None,
    ) -> GaitDecision:
        t = time.monotonic() if now is None else float(now)
        dt_c = max(0.02, min(0.25, float(dt)))

        # Track genuine physical progress in pose (position >= 0.07m OR yaw >= 9 deg)
        if self._last_pose is None:
            self._last_pose = (float(x_m), float(y_m), float(yaw_deg))
            self._last_progress_ts = t
        else:
            d_pos = math.hypot(float(x_m) - self._last_pose[0], float(y_m) - self._last_pose[1])
            d_yaw = abs(wrap_angle_deg(float(yaw_deg) - self._last_pose[2]))
            if d_pos >= 0.07 or d_yaw >= 9.0:
                self._last_pose = (float(x_m), float(y_m), float(yaw_deg))
                self._last_progress_ts = t
                self._no_progress_s = max(0.0, self._no_progress_s - dt_c * 3.0)

        # Compute instantaneous slip ratio comparing commanded motion vs measured motion
        cmd_mag = max(abs(float(cmd_ly)), abs(float(cmd_turn)) * 0.85)
        if cmd_mag >= 0.28:
            # Visual flow >= 4.0 OR wheel velocity >= 0.14 m/s indicates crisp rolling
            meas_norm = max(min(1.0, abs(float(vel_mps)) / 0.22), min(1.0, float(vis_flow) / 4.2))
            inst_slip = max(0.0, min(1.0, 1.0 - (meas_norm / max(0.30, cmd_mag))))
            if vis_stalled_s >= 0.35:
                inst_slip = max(inst_slip, 0.72)
            self._slip_ema = 0.70 * self._slip_ema + 0.30 * inst_slip
            if inst_slip >= 0.58 and (t - self._last_progress_ts) >= 0.45:
                self._no_progress_s += dt_c
            elif meas_norm >= 0.50:
                self._no_progress_s = max(0.0, self._no_progress_s - dt_c * 2.0)
        else:
            self._slip_ema *= 0.85
            self._no_progress_s = max(0.0, self._no_progress_s - dt_c * 1.5)

        if self._slip_ema >= 0.48 or vis_stalled_s >= 0.55:
            self._high_friction_until = max(self._high_friction_until, t + 2.8)

        climbable = bool(depth_snap is not None and depth_snap.valid and depth_snap.climbable_front)
        # Fail-closed autonomous jump gate: disabled by default, and requires KNOWN battery >= 30%
        # plus explicit clear person distance >= 1.50 m and verified landing clearance >= 1.10 m!
        safe_auto_jump = bool(
            allow_auto_jump
            and climbable
            and battery_soc is not None
            and int(battery_soc) >= 30
            and person_close_m is not None
            and float(person_close_m) >= 1.50
            and depth_snap is not None
            and depth_snap.climbable_landing_clear_m >= 1.10
        )

        # Tier 3: Boxed in / zero progress for >= 3.5 s despite high-stance rug assist -> fast abort to System-2!
        if self._no_progress_s >= 3.5:
            self._last_tier = 3
            return GaitDecision(
                tier=3,
                mode="boxed_in_abort",
                height=CLIMB_STANCE_HEIGHT,
                speed_gear="sport",
                nav_flag=NAV_FLAG_OBSTACLE_AVOIDANCE,
                slip_ratio=self._slip_ema,
                no_progress_s=self._no_progress_s,
                prefer_curved_arc=True,
                abort_for_unstick=True,
                reason=f"Zero progress for {self._no_progress_s:.1f}s (slip {self._slip_ema:.0%}) -> escalating to System-2 Unstick",
            )

        # Tier 2: Climbable 2-6 cm rug lip / threshold (or sustained slip >= 1.3 s with clear front)
        front_clear_for_climb = (
            depth_snap is None
            or not depth_snap.valid
            or depth_snap.min_front_m >= 0.70
        )
        if climbable or (self._no_progress_s >= 1.35 and front_clear_for_climb):
            if self._last_tier != 2:
                self._diag_sign *= -1.0
            self._last_tier = 2
            return GaitDecision(
                tier=2,
                mode="climb_lip" if climbable else "rug_climb_boost",
                height=CLIMB_STANCE_HEIGHT,
                speed_gear="sport",
                nav_flag=NAV_FLAG_AUTO_JUMP if safe_auto_jump else NAV_FLAG_OBSTACLE_AVOIDANCE,
                slip_ratio=self._slip_ema,
                no_progress_s=self._no_progress_s,
                prefer_curved_arc=True,
                diagonal_bias_deg=28.0 * self._diag_sign if climbable else 0.0,
                abort_for_unstick=False,
                reason=(
                    f"High stance (0.92) + SPORT{' + AUTO_JUMP' if safe_auto_jump else ''} over climbable rug lip"
                    if climbable
                    else f"High stance (0.92) + SPORT breakout (slip {self._slip_ema:.0%})"
                ),
            )

        # Tier 1: High-friction rug mode (elevated suspension + SPORT torque + sweeping curved arcs)
        if t < self._high_friction_until or self._slip_ema >= 0.45:
            self._last_tier = 1
            return GaitDecision(
                tier=1,
                mode="rug_high_friction",
                height=RUG_STANCE_HEIGHT,
                speed_gear="sport",
                nav_flag=NAV_FLAG_OBSTACLE_AVOIDANCE,
                slip_ratio=self._slip_ema,
                no_progress_s=self._no_progress_s,
                prefer_curved_arc=True,
                abort_for_unstick=False,
                reason=f"Rug grip assist (height 0.82, SPORT, slip {self._slip_ema:.0%})",
            )

        # Tier 0: Calm standard cruising
        self._last_tier = 0
        return GaitDecision(
            tier=0,
            mode="normal",
            height=DEFAULT_STANCE_HEIGHT,
            speed_gear="standard",
            nav_flag=NAV_FLAG_OBSTACLE_AVOIDANCE,
            slip_ratio=self._slip_ema,
            no_progress_s=self._no_progress_s,
            prefer_curved_arc=False,
            abort_for_unstick=False,
            reason="Normal floor cruise",
        )


@dataclass
class MPPIDecision:
    """Best trajectory chosen by the 20 Hz vectorized MPPI curved-arc local planner."""

    cmd_ly: float
    cmd_turn: float  # in robot-frame CCW convention (+turn = turn LEFT, caller multiplies by -yaw_sign)
    best_cost: float
    blocked: bool = False
    escape_dir: str = "left"
    min_clearance_m: float = 3.0
    path_preview_xy: list[tuple[float, float]] = field(default_factory=list)
    detail: str = ""


class MPPIGridPlanner:
    """Vectorized pure-NumPy MPPI / Curved-Arc local planner (< 2 ms per 20 Hz tick).

    Scores 31 smooth trajectories over a 1.4 s horizon against:
      - Live 2.5D depth polar clearance & cliffs
      - Decaying Frame-A `LocalObstacleMemory` (toys, shoes, prior stall points)
      - Active quiet-hours geofence (`is_point_allowed`)
      - Static floorplan closed doors / solid walls (`floorplan_snap`)
      - Goal progress, heading smoothness, and rug-safe curved-arc bias!
    """

    def __init__(self, *, horizon_steps: int = 10, dt: float = 0.14) -> None:
        self.horizon_steps = int(horizon_steps)
        self.dt = float(dt)
        # Prebuild K=25 calm, perception-safe candidate controls: |turn| <= 0.45, ZERO reverse candidates!
        # Keeping |turn| <= 0.45 ensures 150-300 ms VLoc & depth loops never fall behind chassis rotation.
        cands: list[tuple[float, float]] = []
        # 7 cruising forward arcs (Beni rolls 0.9 stick on carpet and rug without trouble; 0.64 crawled)
        for w in (-0.42, -0.28, -0.14, 0.0, 0.14, 0.28, 0.42):
            cands.append((0.90, w))
        # 9 moderate forward arcs
        for w in (-0.45, -0.34, -0.22, -0.10, 0.0, 0.10, 0.22, 0.34, 0.45):
            cands.append((0.60, w))
        # 7 tight-doorway creeping arcs
        for w in (-0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45):
            cands.append((0.30, w))
        # 2 gentle in-place breakout pivots (no reverse!)
        cands.extend([(0.0, 0.45), (0.0, -0.45)])
        self._cands = np.asarray(cands, dtype=np.float32)  # [K, 2]
        self._K = len(cands)

    def plan(
        self,
        *,
        cur_x: float,
        cur_y: float,
        cur_yaw_deg: float,
        goal_x: float,
        goal_y: float,
        speed_scale: float = 1.0,
        prev_turn_ccw: float = 0.0,
        depth_snap: DepthTraversabilitySnapshot | None = None,
        obstacle_memory: LocalObstacleMemory | None = None,
        geofence_fn: Callable[[float, float, str], tuple[bool, str]] | None = None,
        target_room: str = "",
        floorplan_snap: dict[str, Any] | None = None,
        prefer_curved_arc: bool = False,
        diagonal_bias_deg: float = 0.0,
        now: float | None = None,
    ) -> MPPIDecision:
        """Select the lowest-cost collision-free curved arc toward `(goal_x, goal_y)`."""
        t = time.monotonic() if now is None else float(now)
        scale = max(0.55, min(1.0, float(speed_scale)))

        # Approximate physical LZ110 kinematics: ly=1.0 -> ~0.62 m/s, turn=1.0 -> ~105 deg/s
        ly_vec = self._cands[:, 0] * np.where(self._cands[:, 0] > 0.0, scale, 1.0)
        turn_vec = self._cands[:, 1]
        v_mps = ly_vec * 0.62
        omega_rad = turn_vec * math.radians(105.0)

        # Roll out all K trajectories over H steps in Frame A [K, H]
        yaw0 = math.radians(float(cur_yaw_deg))
        xs = np.empty((self._K, self.horizon_steps), dtype=np.float32)
        ys = np.empty((self._K, self.horizon_steps), dtype=np.float32)
        cx = np.full(self._K, float(cur_x), dtype=np.float32)
        cy = np.full(self._K, float(cur_y), dtype=np.float32)
        th = np.full(self._K, yaw0, dtype=np.float32)

        for step in range(self.horizon_steps):
            th = th + omega_rad * self.dt
            cx = cx + v_mps * np.cos(th) * self.dt
            cy = cy + v_mps * np.sin(th) * self.dt
            xs[:, step] = cx
            ys[:, step] = cy

        costs = np.zeros(self._K, dtype=np.float32)
        hard_blocked = np.zeros(self._K, dtype=bool)

        # 1. Goal progress & terminal heading alignment
        dist_start = math.hypot(float(goal_x) - float(cur_x), float(goal_y) - float(cur_y))
        dist_end = np.hypot(float(goal_x) - xs[:, -1], float(goal_y) - ys[:, -1])
        dist_mid = np.hypot(float(goal_x) - xs[:, self.horizon_steps // 2], float(goal_y) - ys[:, self.horizon_steps // 2])
        costs += (dist_end * 4.2) + (dist_mid * 1.4) - (dist_start * 3.0)

        # Heading alignment at end of rollout (plus optional diagonal bias over climbable rug lips)
        goal_ang = np.arctan2(float(goal_y) - ys[:, -1], float(goal_x) - xs[:, -1]) + math.radians(float(diagonal_bias_deg))
        head_err = np.abs(np.arctan2(np.sin(goal_ang - th), np.cos(goal_ang - th)))
        costs += head_err * 0.85

        # Strong command-commitment smoothness weight (2.2) eliminates turn-sign dithering!
        costs += np.abs(turn_vec - float(prev_turn_ccw)) * 2.2
        costs += np.where(ly_vec < 0.0, 8.0, 0.0)
        if prefer_curved_arc:
            # On high-friction rugs, penalize pure zero-forward pivots so wheels roll smoothly in arcs!
            costs += np.where(np.abs(ly_vec) < 0.15, 2.4, 0.0)
        else:
            costs += np.where(np.abs(ly_vec) < 0.05, 1.4, 0.0)

        # 2. Live 2.5D Depth Traversability Cost (in robot frame)
        min_clr_overall = 3.0
        live_open_mask = np.zeros((self._K, self.horizon_steps), dtype=bool)
        if depth_snap is not None and depth_snap.valid:
            min_clr_overall = float(depth_snap.min_front_m)
            sec_clr = np.asarray(depth_snap.sector_clearance_m, dtype=np.float32)
            sec_cliff = np.asarray(depth_snap.sector_cliff_risk, dtype=np.float32)
            # Transform rollout points into current robot frame (fwd, left)
            dx_w = xs - float(cur_x)
            dy_w = ys - float(cur_y)
            c0, s0 = math.cos(yaw0), math.sin(yaw0)
            fwd_loc = dx_w * c0 + dy_w * s0
            left_loc = -dx_w * s0 + dy_w * c0
            rad_dist = np.hypot(fwd_loc, left_loc)
            ang_loc = np.degrees(np.arctan2(left_loc, np.maximum(0.05, fwd_loc)))

            in_fov = (fwd_loc > 0.08) & (np.abs(ang_loc) <= SECTOR_HALF_FOV_DEG)
            # Map angle [-45, +45] to sector index [0, 20] and inflate by ±2 neighbor sectors (±9 deg)
            # for Beni's physical chassis width (~0.28 m) in narrow 0.55 m doorways!
            sec_idx = np.clip(
                np.round(((ang_loc + SECTOR_HALF_FOV_DEG) / (2.0 * SECTOR_HALF_FOV_DEG)) * (NUM_DEPTH_SECTORS - 1)).astype(np.int32),
                0,
                NUM_DEPTH_SECTORS - 1,
            )
            pad_clr = np.pad(sec_clr, (2, 2), mode="edge")
            sec_clr_inf1 = np.minimum(sec_clr, np.minimum(pad_clr[1:-3], pad_clr[3:-1]))
            sec_clr_inf2 = np.minimum(sec_clr_inf1, np.minimum(pad_clr[:-4], pad_clr[4:]))
            # Full ±2 sector chassis inflation for very close obstacles (< 0.42 m), ±1 sector farther out
            sec_clr_inf = np.where(sec_clr_inf2 < 0.42, sec_clr_inf2, sec_clr_inf1)
            clr_at_pt = sec_clr_inf[sec_idx]
            cliff_at_pt = sec_cliff[sec_idx]
            margin = clr_at_pt - rad_dist  # positive = safe clearance ahead of trajectory step
            live_open_mask = in_fov & (margin >= 0.45) & (cliff_at_pt < 0.25)

            # Hard barrier if trajectory enters within 0.27 m of a blocking obstacle
            hit_obs = in_fov & (margin < 0.27)
            hard_blocked |= np.any(hit_obs, axis=1)
            costs += np.sum(np.where(hit_obs, 45.0, 0.0), axis=1)

            # Smooth inflation cushion between 0.27 m and 0.65 m + gentle speed taper in narrow slots
            near_obs = in_fov & (margin >= 0.27) & (margin < 0.65)
            costs += np.sum(np.where(near_obs, ((0.65 - margin) / 0.38) ** 2 * 5.0, 0.0), axis=1)
            if min_clr_overall < 0.90:
                costs += np.where(ly_vec > 0.48, 2.5, 0.0)

            # Hard cliff penalty (require >=0.65 so brief pitch dips on glossy kitchen tiles don't phantom-block)
            hit_cliff = in_fov & (cliff_at_pt >= 0.65) & (rad_dist > 0.25)
            hard_blocked |= np.any(hit_cliff, axis=1)
            costs += np.sum(np.where(hit_cliff, 80.0, 0.0), axis=1)

        # 3. Decaying Frame-A Clutter Memory Cost (prevents repeat bumps WITHOUT self-imprisoning Beni!)
        if obstacle_memory is not None:
            obs_xy, obs_w, obs_hard = obstacle_memory.active_points_with_flags(now=t)
            if len(obs_xy) > 0:
                # Distance from every trajectory point [K, H, 1] to every active clutter cell [1, 1, M]: the soft
                # cost terms (unchanged)
                dd = np.hypot(
                    xs[:, :, None] - obs_xy[None, None, :, 0],
                    ys[:, :, None] - obs_xy[None, None, :, 1],
                )
                min_d_per_step = np.min(dd, axis=2)  # [K, H]
                nearest_idx = np.argmin(dd, axis=2)
                nearest_w = obs_w[nearest_idx]
                nearest_hard = obs_hard[nearest_idx]  # gates the soft cost below; hard blocking uses obs_hard
                # Trust live depth when it confirms open space in front of the camera (suppress stale depth ghosts,
                # while keeping recent physical stall_bump hits and blind-spot memory active!).
                mem_active = nearest_hard | (~live_open_mask)
                hit_mem = mem_active & (min_d_per_step < 0.24)
                # Only fresh physical `stall_bump` cells hard-block FORWARD motion (below). Depth memory is soft
                # repulsive cost, except that it bounds a forward escape next to a fresh contact (ESCAPE_MAX_LY);
                # pure-turn / reverse escape arcs are NEVER hard-blocked by memory!
                hit_cost = np.where(hit_mem, 16.0 * nearest_w, 0.0)
                costs += np.sum(hit_cost, axis=1)
                near_mem = mem_active & (min_d_per_step >= 0.24) & (min_d_per_step < 0.46)
                near_cost = np.where(near_mem, ((0.46 - min_d_per_step) / 0.22) ** 2 * 3.2 * nearest_w, 0.0)
                costs += np.sum(near_cost, axis=1)
                if np.any(obs_hard):
                    # Hardness is checked against the hard cells alone, never via the nearest cell: a softer
                    # depth cell nearer to a rollout step must not hide a contact within 0.24 m of that step
                    # (hard block), nor switch off the contact's cost when live depth reads open there.
                    dd_hard = dd[:, :, obs_hard]
                    min_d_hard = np.min(dd_hard, axis=2)
                    hard_w = obs_w[obs_hard][np.argmin(dd_hard, axis=2)]
                    hit_hard = min_d_hard < MEM_HIT_RADIUS_M
                    # The hard checks use the swept path (start pose -> every sample, segments included), so a
                    # fast arc can neither jump a contact between samples nor hide that it starts inside one.
                    swept = swept_point_distances(float(cur_x), float(cur_y), xs, ys, obs_xy)  # [K, H, M]
                    swept_min = np.min(swept, axis=1)  # [K, M]
                    d0 = np.hypot(obs_xy[:, 0] - float(cur_x), obs_xy[:, 1] - float(cur_y))
                    fwd_k = ly_vec > 0.05
                    # Forward arcs may not sweep within MEM_HIT_RADIUS_M of a fresh contact. One Beni already starts
                    # inside of is covered by the escape rule below (every swept path starts inside it).
                    outside = obs_hard & (d0 >= MEM_HIT_RADIUS_M)
                    if np.any(outside):
                        hard_blocked |= fwd_k & np.any(swept_min[:, outside] < MEM_HIT_RADIUS_M, axis=1)
                    if np.any(obs_hard & (d0 < MEM_OPEN_CLEARANCE_M)):
                        # Escape (see ESCAPE_MAX_LY): creep arcs only, never closer to any remembered cell than
                        # min(now, MEM_OPEN_CLEARANCE_M), live depth notwithstanding.
                        hard_blocked |= fwd_k & (self._cands[:, 0] > ESCAPE_MAX_LY + 1e-6)
                        floor = np.minimum(d0, MEM_OPEN_CLEARANCE_M)[None, :]
                        hard_blocked |= fwd_k & np.any(swept_min < floor - 1e-3, axis=1)
                    hard_step_cost = np.where(hit_hard, 16.0 * hard_w, 0.0) + np.where(
                        (min_d_hard >= 0.24) & (min_d_hard < 0.46),
                        ((0.46 - min_d_hard) / 0.22) ** 2 * 3.2 * hard_w,
                        0.0,
                    )
                    # Only the excess over what the nearest-cell terms above already charged: 0 at every step
                    # whose nearest cell is itself the hard one, so memory without mixed cells costs the same.
                    costs += np.sum(np.maximum(hard_step_cost - (hit_cost + near_cost), 0.0), axis=1)

        # 4. Hard Quiet-Hours Geofence Enforcement (check every rollout step + room allowlist!)
        if geofence_fn is not None:
            for k in range(self._K):
                for s_idx in range(self.horizon_steps):
                    ok_geo, _ = geofence_fn(float(xs[k, s_idx]), float(ys[k, s_idx]), str(target_room or ""))
                    if not ok_geo:
                        costs[k] += 1000.0
                        hard_blocked[k] = True
                        break

        # 5. Static Floorplan Solid Wall / Closed Door Check + Wall-Corner Cushion
        if floorplan_snap:
            from beni_droid.floorplan_mapper import _point_to_segment_dist, is_path_blocked_by_closed_door_or_wall

            walls = list(floorplan_snap.get("walls") or [])
            open_doors = [d for d in (floorplan_snap.get("doors") or []) if str(d.get("state") or "").lower() == "open"]
            for k in range(self._K):
                if ly_vec[k] > 0.05 and not hard_blocked[k]:
                    blk_fp, _ = is_path_blocked_by_closed_door_or_wall(
                        float(cur_x), float(cur_y), float(xs[k, -1]), float(ys[k, -1]), floorplan_snap
                    )
                    if blk_fp:
                        costs[k] += 90.0
                        hard_blocked[k] = True
                        continue
                    if walls:
                        # Check mid and end rollout steps against wall segments so Beni centers in doorway slots
                        for s_idx in (self.horizon_steps // 2, self.horizon_steps - 1):
                            px_w, py_w = float(xs[k, s_idx]), float(ys[k, s_idx])
                            if any(math.hypot(px_w - float(od.get("x_m", 0.0)), py_w - float(od.get("y_m", 0.0))) <= 0.62 for od in open_doors):
                                continue
                            wd = min(_point_to_segment_dist(px_w, py_w, float(w["x1_m"]), float(w["y1_m"]), float(w["x2_m"]), float(w["y2_m"]))[0] for w in walls)
                            if wd < 0.18:
                                costs[k] += 60.0
                                hard_blocked[k] = True
                                break
                            if wd < 0.36:
                                costs[k] += ((0.36 - wd) / 0.18) ** 2 * 6.0

        # Pick best candidate STRICTLY from non-hard-blocked trajectories (fail-closed -> neutral if all denied!)
        safe_mask = ~hard_blocked
        forward_free = safe_mask & (ly_vec > 0.12)
        all_forward_blocked = not bool(np.any(forward_free))

        # Determine cleanest escape side from depth or non-blocked left/right rollout costs
        left_mask = safe_mask & (turn_vec > 0.20)
        right_mask = safe_mask & (turn_vec < -0.20)
        left_best = float(np.min(costs[left_mask])) if np.any(left_mask) else 9999.0
        right_best = float(np.min(costs[right_mask])) if np.any(right_mask) else 9999.0
        escape_dir = "left" if left_best <= right_best else "right"
        if depth_snap is not None and depth_snap.valid and abs(depth_snap.best_gap_deg) >= 8.0:
            escape_dir = "left" if depth_snap.best_gap_deg > 0 else "right"

        if not bool(np.any(safe_mask)):
            return MPPIDecision(
                cmd_ly=0.0,
                cmd_turn=0.0,
                best_cost=9999.0,
                blocked=True,
                escape_dir=escape_dir,
                min_clearance_m=round(min_clr_overall, 2),
                path_preview_xy=[(round(float(cur_x), 2), round(float(cur_y), 2))],
                detail=f"MPPI all rollouts blocked/fenced (front={min_clr_overall:.2f}m) -> holding neutral",
            )

        masked_costs = np.where(safe_mask, costs, 1e9)
        best_k = int(np.argmin(masked_costs))
        best_ly = float(ly_vec[best_k])
        best_turn = float(turn_vec[best_k])

        preview = [(round(float(xs[best_k, i]), 2), round(float(ys[best_k, i]), 2)) for i in range(0, self.horizon_steps, 2)]
        detail = (
            f"MPPI arc ly={best_ly:+.2f} turn={best_turn:+.2f} (front={min_clr_overall:.2f}m)"
            if not all_forward_blocked
            else f"MPPI forward blocked (front={min_clr_overall:.2f}m) -> safe breakout {escape_dir}"
        )

        return MPPIDecision(
            cmd_ly=round(best_ly, 3),
            cmd_turn=round(best_turn, 3),
            best_cost=round(float(costs[best_k]), 2),
            blocked=all_forward_blocked,
            escape_dir=escape_dir,
            min_clearance_m=round(min_clr_overall, 2),
            path_preview_xy=preview,
            detail=detail,
        )
