"""Real 3D room reconstruction from Beni monocular video scans.

Pipeline:
1. Keyframe selection: filters out nose-down rug closeups and blurry frames,
   retaining crisp overlapping frames with visual diversity.
2. Structure-from-Motion (`pycolmap` SIFT + exhaustive matching + incremental
   mapping & bundle adjustment) to recover 6-DoF camera poses and sparse 3D
   room geometry.
3. Dense metric depth fusion: runs Depth Anything V2 Small (ONNX Runtime CPU),
   scale-aligns each frame's inverse depth against the COLMAP sparse 3D points
   via robust RANSAC, unprojects colored 3D points into world space, aligns
   gravity (+Y up) and floor plane (Y=0), and voxel-downsamples into a clean
   3D room point cloud (`pointcloud.ply`, `pointcloud.json`, `floorplan.png`).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import pycolmap
from huggingface_hub import hf_hub_download
from PIL import Image, ImageChops, ImageDraw, ImageStat

logger = logging.getLogger(__name__)

DEPTH_REPO = "onnx-community/depth-anything-v2-small"
DEPTH_FILE = "onnx/model_quantized.onnx"
_DEPTH_SESSION: ort.InferenceSession | None = None


def _get_depth_session() -> ort.InferenceSession:
    global _DEPTH_SESSION
    if _DEPTH_SESSION is None:
        model_path = hf_hub_download(repo_id=DEPTH_REPO, filename=DEPTH_FILE)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 2
        _DEPTH_SESSION = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    return _DEPTH_SESSION


def _sharpness(im: Image.Image) -> float:
    g = np.asarray(im.convert("L").resize((240, 180)), dtype=np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def _is_rug_or_blurry(im: Image.Image, sharp: float) -> bool:
    if sharp < 150.0:
        return True
    # Check if upper 40% of frame is mostly uniform floor/rug (low edge density)
    g = np.asarray(im.convert("L").resize((240, 180)), dtype=np.float32)
    top = g[:72, :]
    gx = np.abs(top[:, 1:] - top[:, :-1]).mean()
    gy = np.abs(top[1:, :] - top[:-1, :]).mean()
    if (gx + gy) < 4.5 or float(top.std()) < 22.0:
        return True
    return False


def select_keyframes(
    source_paths: list[Path],
    out_dir: Path,
    *,
    max_frames: int = 95,
    min_diff: float = 5.5,
) -> list[Path]:
    """Curate crisp, non-rug, visually distinct keyframes for SfM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    candidates: list[tuple[Path, Image.Image, float]] = []
    for p in source_paths:
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        sh = _sharpness(im)
        if _is_rug_or_blurry(im, sh):
            continue
        candidates.append((p, im, sh))

    if not candidates:
        raise RuntimeError("No sharp non-rug frames found for 3D reconstruction.")

    # Deduplicate near-identical consecutive frames, keeping the sharpest in each cluster
    selected: list[tuple[Path, Image.Image, float]] = [candidates[0]]
    for p, im, sh in candidates[1:]:
        prev_im = selected[-1][1]
        diff = sum(ImageStat.Stat(ImageChops.difference(prev_im.resize((160, 120)), im.resize((160, 120)))).mean) / 3.0
        if diff < min_diff:
            if sh > selected[-1][2]:
                selected[-1] = (p, im, sh)
        else:
            selected.append((p, im, sh))

    # Subsample evenly if over max_frames
    if len(selected) > max_frames:
        idxs = np.linspace(0, len(selected) - 1, max_frames, dtype=int)
        selected = [selected[i] for i in sorted(set(idxs))]

    kept: list[Path] = []
    for i, (src, _, _) in enumerate(selected, start=1):
        dst = out_dir / f"kf_{i:04d}.jpg"
        shutil.copy2(src, dst)
        kept.append(dst)
    return kept


def _predict_rel_inv_depth(im: Image.Image, target_w: int = 392, target_h: int = 294) -> np.ndarray:
    """Run Depth Anything V2 Small ONNX; returns relative inverse depth (higher = closer) at (target_h, target_w)."""
    sess = _get_depth_session()
    resized = im.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
    depth = np.squeeze(out).astype(np.float32)
    if depth.shape != (target_h, target_w):
        depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(depth, 1e-4)


def _fit_affine_ransac(x: np.ndarray, y: np.ndarray, iters: int = 250) -> tuple[float, float, int]:
    """Robustly fit y = a * x + b (with a > 0) using 2-point RANSAC + inlier least squares."""
    n = len(x)
    if n < 6:
        med = float(np.median(y / np.maximum(x, 1e-5)))
        return max(med, 1e-6), 0.0, n

    rng = np.random.default_rng(42)
    y_scale = max(float(np.std(y)), 1e-4)
    thresh = 0.25 * y_scale
    best_inliers = np.zeros(n, dtype=bool)
    best_cnt = 0

    for _ in range(iters):
        i, j = rng.integers(0, n, size=2)
        if i == j or abs(x[j] - x[i]) < 1e-4:
            continue
        a = (y[j] - y[i]) / (x[j] - x[i])
        if a <= 0:
            continue
        b = y[i] - a * x[i]
        res = np.abs(a * x + b - y)
        inliers = res < thresh
        cnt = int(inliers.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inliers

    if best_cnt >= 6:
        xi, yi = x[best_inliers], y[best_inliers]
        A = np.stack([xi, np.ones_like(xi)], axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, yi, rcond=None)
        a, b = float(sol[0]), float(sol[1])
        if a > 0:
            return a, b, best_cnt

    # Fallback: positive median ratio (b=0)
    med = float(np.median(y / np.maximum(x, 1e-5)))
    return max(med, 1e-6), 0.0, best_cnt


def _gravity_align_transform(cam_up_vectors: list[np.ndarray], cam_positions: np.ndarray) -> np.ndarray:
    """Build a 3x3 rotation matrix aligning the average camera-up vector with +Y (0, 1, 0)."""
    mean_up = np.mean(np.stack(cam_up_vectors, axis=0), axis=0)
    norm = float(np.linalg.norm(mean_up))
    if norm < 1e-6:
        return np.eye(3, dtype=np.float64)
    u = mean_up / norm
    target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v = np.cross(u, target)
    s = float(np.linalg.norm(v))
    c = float(np.dot(u, target))
    if s < 1e-6:
        return np.eye(3, dtype=np.float64) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    return R


def _voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel_size: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Fast NumPy voxel-grid averaging downsample."""
    if len(pts) == 0:
        return pts, cols
    coords = np.floor(pts / voxel_size).astype(np.int64)
    # Shift to non-negative for packed hashing
    cmin = coords.min(axis=0)
    shifted = coords - cmin
    dims = shifted.max(axis=0) + 1
    keys = shifted[:, 0] * (dims[1] * dims[2]) + shifted[:, 1] * dims[2] + shifted[:, 2]
    order = np.argsort(keys)
    keys_s = keys[order]
    pts_s = pts[order]
    cols_s = cols[order].astype(np.float64)

    uniq, first_idx, counts = np.unique(keys_s, return_index=True, return_counts=True)
    # Require >= 2 observations per voxel if we have plenty of points to kill stray noise
    keep_mask = counts >= (2 if len(uniq) > 25000 else 1)

    sum_pts = np.add.reduceat(pts_s, first_idx, axis=0)
    sum_cols = np.add.reduceat(cols_s, first_idx, axis=0)
    avg_pts = (sum_pts[keep_mask] / counts[keep_mask, None]).astype(np.float32)
    avg_cols = np.clip(sum_cols[keep_mask] / counts[keep_mask, None], 0, 255).astype(np.uint8)
    return avg_pts, avg_cols


def _write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    """Write binary little-endian PLY point cloud (x,y,z float32 + r,g,b uint8)."""
    n = len(pts)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec = np.empty(n, dtype=dtype)
    rec["x"] = pts[:, 0]
    rec["y"] = pts[:, 1]
    rec["z"] = pts[:, 2]
    rec["r"] = cols[:, 0]
    rec["g"] = cols[:, 1]
    rec["b"] = cols[:, 2]
    with path.open("wb") as f:
        f.write(header)
        rec.tofile(f)


def render_3d_floorplan_and_previews(
    pts: np.ndarray,
    cols: np.ndarray,
    cam_poses: list[dict[str, Any]],
    floorplan_path: Path,
    iso_preview_path: Path,
) -> None:
    """Render an orthographic 3D-derived floorplan PNG + a 3D isometric scatter preview PNG."""
    # --- 1. Top-down orthographic floorplan (X horizontal, Z depth, Y up) ---
    W, H = 960, 720
    img = Image.new("RGB", (W, H), (11, 15, 23))
    draw = ImageDraw.Draw(img)

    # Focus bounds on central 96% of points
    p_lo = np.percentile(pts, 2, axis=0)
    p_hi = np.percentile(pts, 98, axis=0)
    span_x = max(float(p_hi[0] - p_lo[0]), 1.5)
    span_z = max(float(p_hi[2] - p_lo[2]), 1.5)
    pad = 72
    scale = min((W - 2 * pad) / span_x, (H - 2 * pad) / span_z)
    cx_m = 0.5 * (p_lo[0] + p_hi[0])
    cz_m = 0.5 * (p_lo[2] + p_hi[2])

    def to_px(xm: float, zm: float) -> tuple[int, int]:
        px = int(round(W * 0.5 + (xm - cx_m) * scale))
        py = int(round(H * 0.5 + (zm - cz_m) * scale))
        return px, py

    # Grid lines every 0.5m
    grid_step = 0.5
    gx0 = math.floor((cx_m - W / (2 * scale)) / grid_step) * grid_step
    gx1 = math.ceil((cx_m + W / (2 * scale)) / grid_step) * grid_step
    gz0 = math.floor((cz_m - H / (2 * scale)) / grid_step) * grid_step
    gz1 = math.ceil((cz_m + H / (2 * scale)) / grid_step) * grid_step
    x = gx0
    while x <= gx1:
        px, _ = to_px(x, cz_m)
        draw.line([(px, 0), (px, H)], fill=(22, 30, 44), width=1)
        x += grid_step
    z = gz0
    while z <= gz1:
        _, py = to_px(cx_m, z)
        draw.line([(0, py), (W, py)], fill=(22, 30, 44), width=1)
        z += grid_step

    # Draw floor points softly first, then wall/furniture slice (Y in 0.25m..2.2m) brightly
    arr = np.asarray(img, dtype=np.uint8).copy()
    pxs = np.round(W * 0.5 + (pts[:, 0] - cx_m) * scale).astype(np.int32)
    pys = np.round(H * 0.5 + (pts[:, 2] - cz_m) * scale).astype(np.int32)
    valid = (pxs >= 1) & (pxs < W - 1) & (pys >= 1) & (pys < H - 1)

    # Sort by height Y ascending so higher structures overwrite floor cleanly
    order = np.argsort(pts[valid, 1])
    v_px = pxs[valid][order]
    v_py = pys[valid][order]
    v_y = pts[valid, 1][order]
    v_c = cols[valid][order]

    # Dim floor (<0.18m) slightly so walls & furniture pop
    dim = np.where(v_y[:, None] < 0.18, 0.52, 1.0)
    c_draw = np.clip(v_c.astype(np.float32) * dim, 0, 255).astype(np.uint8)
    arr[v_py, v_px] = c_draw
    # Thicken wall slice (0.25m..2.0m) by 1px for crisp architectural silhouette
    wall = (v_y >= 0.25) & (v_y <= 2.0)
    arr[v_py[wall], v_px[wall] + 1] = c_draw[wall]
    arr[v_py[wall] + 1, v_px[wall]] = c_draw[wall]

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Draw camera trajectory & viewing frustums
    cam_pts_px = [to_px(cp["x"], cp["z"]) for cp in cam_poses]
    if len(cam_pts_px) >= 2:
        draw.line(cam_pts_px, fill=(56, 189, 248), width=2)
    for cp in cam_poses:
        px, py = to_px(cp["x"], cp["z"])
        fx, fz = cp["fwd"][0], cp["fwd"][2]
        fl = math.hypot(fx, fz) + 1e-6
        ex = int(round(px + (fx / fl) * 16))
        ey = int(round(py + (fz / fl) * 16))
        draw.line([(px, py), (ex, ey)], fill=(250, 204, 21), width=1)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(56, 189, 248), outline=(255, 255, 255))

    # Scale bar (1.0 m) + title
    bar_px = int(round(1.0 * scale))
    bx0, by0 = 28, H - 32
    draw.rectangle([16, H - 54, max(240, bx0 + bar_px + 30), H - 14], fill=(15, 23, 42))
    draw.line([(bx0, by0), (bx0 + bar_px, by0)], fill=(248, 250, 252), width=3)
    draw.text((bx0, by0 - 16), f"1.0 m  |  {len(pts):,} 3D pts  |  {len(cam_poses)} posed views", fill=(226, 232, 240))
    draw.rectangle([16, 14, 420, 44], fill=(15, 23, 42))
    draw.text((24, 22), f"3D LIVING ROOM MAP (TOP-DOWN ORTHO)  ~{span_x:.1f}m x {span_z:.1f}m", fill=(248, 250, 252))
    img.save(floorplan_path, format="PNG")

    # --- 2. Isometric 3D perspective preview (2 views side by side) ---
    PW, PH = 1280, 640
    iso = Image.new("RGB", (PW, PH), (10, 14, 22))
    iso_arr = np.asarray(iso, dtype=np.uint8).copy()

    # Subsample up to 80k points for fast crisp preview
    if len(pts) > 80000:
        idx = np.random.default_rng(7).choice(len(pts), 80000, replace=False)
        p_sub, c_sub = pts[idx], cols[idx]
    else:
        p_sub, c_sub = pts, cols

    center = np.array([cx_m, float(np.median(pts[:, 1])), cz_m], dtype=np.float32)
    p_rel = p_sub - center
    radius = max(float(np.percentile(np.linalg.norm(p_rel, axis=1), 92)), 1.5)

    for panel_idx, (az_deg, el_deg, label) in enumerate([
        (38.0, 32.0, "3D Isometric View A (SfM + Depth Anything V2)"),
        (215.0, 28.0, "3D Isometric View B (Opposite Corner)"),
    ]):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        # Camera at spherical (radius*2.2, az, el) looking at origin
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        cam_dir = np.array([ce * sa, se, ce * ca], dtype=np.float32)
        cam_pos = cam_dir * (radius * 2.15)
        fwd = -cam_dir
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right) + 1e-6
        up = np.cross(right, fwd)

        rel = p_rel - cam_pos
        zc = rel @ fwd
        xc = rel @ right
        yc = rel @ up
        valid_p = zc > 0.2
        zc = zc[valid_p]
        xc = xc[valid_p]
        yc = yc[valid_p]
        cc = c_sub[valid_p]

        f_px = 560.0
        vw = PW // 2
        u = np.round(vw * 0.5 + f_px * (xc / zc)).astype(np.int32)
        v = np.round(PH * 0.5 - f_px * (yc / zc)).astype(np.int32)
        inb = (u >= 1) & (u < vw - 1) & (v >= 1) & (v < PH - 1)
        u, v, zc, cc = u[inb], v[inb], zc[inb], cc[inb]

        # Painter's algorithm (far to near)
        ord_z = np.argsort(-zc)
        u, v, cc = u[ord_z] + panel_idx * vw, v[ord_z], cc[ord_z]
        iso_arr[v, u] = cc
        iso_arr[v, np.minimum(u + 1, PW - 1)] = cc
        iso_arr[np.minimum(v + 1, PH - 1), u] = cc

    iso = Image.fromarray(iso_arr, mode="RGB")
    idraw = ImageDraw.Draw(iso)
    idraw.line([(PW // 2, 0), (PW // 2, PH)], fill=(38, 49, 68), width=2)
    idraw.rectangle([12, 12, 390, 38], fill=(15, 23, 42))
    idraw.text((20, 19), "3D Isometric View A (SfM + Depth Anything V2)", fill=(240, 244, 255))
    idraw.rectangle([PW // 2 + 12, 12, PW // 2 + 340, 38], fill=(15, 23, 42))
    idraw.text((PW // 2 + 20, 19), "3D Isometric View B (Opposite Corner)", fill=(240, 244, 255))
    iso.save(iso_preview_path, format="PNG")


def reconstruct_scan_3d(
    scan_dir: Path,
    extra_images: list[Path] | None = None,
    *,
    max_keyframes: int = 85,
    max_depth_frames: int = 42,
    voxel_size_m: float = 0.03,
) -> dict[str, Any]:
    """Run full COLMAP SfM + Depth Anything V2 metric 3D reconstruction on a scan directory."""
    t_start = time.monotonic()
    raw_dir = scan_dir / "raw_frames"
    source_paths = sorted(raw_dir.glob("*.jpg")) if raw_dir.exists() else sorted((scan_dir / "frames").glob("*.jpg"))
    if extra_images:
        source_paths.extend([p for p in extra_images if p.exists()])

    kf_dir = scan_dir / "sfm_keyframes"
    keyframes = select_keyframes(source_paths, kf_dir, max_frames=max_keyframes)
    logger.info("Selected %d keyframes from %d raw frames", len(keyframes), len(source_paths))
    print(f"[3D] Selected {len(keyframes)} crisp keyframes from {len(source_paths)} raw frames", flush=True)

    # 1. Run pycolmap Structure-from-Motion
    work_dir = scan_dir / "colmap_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir()

    t_sfm = time.monotonic()
    print("[3D] Extracting SIFT features (pycolmap)...", flush=True)
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(kf_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"),
    )
    print("[3D] Running exhaustive feature matching...", flush=True)
    pycolmap.match_exhaustive(database_path=str(db_path))

    print("[3D] Running incremental 3D SfM + bundle adjustment...", flush=True)
    recons = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(kf_dir),
        output_path=str(sparse_dir),
    )
    if not recons:
        raise RuntimeError("COLMAP incremental_mapping produced 0 reconstructions (insufficient overlap/parallax).")

    recon = max(recons.values(), key=lambda r: r.num_reg_images())
    sfm_sec = time.monotonic() - t_sfm
    print(
        f"[3D] SfM solved in {sfm_sec:.1f}s: {recon.num_reg_images()}/{len(keyframes)} images registered, "
        f"{recon.num_points3D()} sparse 3D points!",
        flush=True,
    )

    # Collect registered cameras & gravity alignment
    reg_images = sorted(recon.images.values(), key=lambda im: im.name)
    cam_ups: list[np.ndarray] = []
    cam_centers: list[np.ndarray] = []
    for rim in reg_images:
        cfw = rim.cam_from_world()
        R_cw = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t_cw = np.asarray(cfw.translation, dtype=np.float64)
        # Camera center in world: C = -R^T t; camera-up in world: -R^T [0, 1, 0] (OpenCV +Y is down)
        C = -(R_cw.T @ t_cw)
        up_w = -(R_cw.T @ np.array([0.0, 1.0, 0.0]))
        cam_centers.append(C)
        cam_ups.append(up_w)

    cam_centers_arr = np.stack(cam_centers, axis=0)
    R_align = _gravity_align_transform(cam_ups, cam_centers_arr)

    # Sparse 3D points in gravity-aligned frame to estimate metric scale
    sparse_pts = np.array([p.xyz for p in recon.points3D.values()], dtype=np.float64)
    sparse_aligned = (R_align @ sparse_pts.T).T
    cams_aligned = (R_align @ cam_centers_arr.T).T

    # Estimate metric scale:
    # A living room ceiling/wall height in sparse points (95th - 5th percentile of Y) is ~2.3m,
    # and floor-to-camera height is ~0.22m. Use robust room vertical span (~2.3m) as primary scale anchor.
    y_span = float(np.percentile(sparse_aligned[:, 1], 96) - np.percentile(sparse_aligned[:, 1], 4))
    xz_span = float(
        max(
            np.percentile(sparse_aligned[:, 0], 95) - np.percentile(sparse_aligned[:, 0], 5),
            np.percentile(sparse_aligned[:, 2], 95) - np.percentile(sparse_aligned[:, 2], 5),
        )
    )
    # Typical living room height visible from Beni (floor to ceiling lights) ~ 2.4m
    metric_scale = 2.4 / max(y_span, 0.2)
    # Sanity clamp against horizontal room size (3.0m .. 7.5m)
    est_room_w = xz_span * metric_scale
    if est_room_w > 8.0:
        metric_scale = 5.5 / max(xz_span, 0.5)
    elif est_room_w < 2.2:
        metric_scale = 3.8 / max(xz_span, 0.5)

    print(
        f"[3D] Gravity-aligned metric_scale={metric_scale:.3f} (est room {xz_span*metric_scale:.1f}m wide, "
        f"{y_span*metric_scale:.1f}m tall)",
        flush=True,
    )

    # Choose up to max_depth_frames evenly distributed across registered views for dense depth fusion
    if len(reg_images) > max_depth_frames:
        sel_idx = np.linspace(0, len(reg_images) - 1, max_depth_frames, dtype=int)
        depth_images = [reg_images[i] for i in sorted(set(sel_idx))]
    else:
        depth_images = reg_images

    # 2. Dense metric depth fusion (Depth Anything V2 Small ONNX -> aligned to COLMAP sparse 3D)
    t_depth = time.monotonic()
    dw, dh = 392, 294  # 4:3 matching 960x720
    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []

    # Also keep sparse points (high accuracy!)
    sp_cols = np.array([p.color for p in recon.points3D.values()], dtype=np.uint8)
    all_pts.append((sparse_aligned * metric_scale).astype(np.float32))
    all_cols.append(sp_cols)

    uu, vv = np.meshgrid(np.arange(0, dw, 2, dtype=np.float32), np.arange(0, dh, 2, dtype=np.float32))
    uu_flat = uu.ravel()
    vv_flat = vv.ravel()

    print(f"[3D] Fusing dense metric depth across {len(depth_images)} posed views...", flush=True)
    fused_count = 0
    for idx_d, rim in enumerate(depth_images, start=1):
        cam = recon.cameras[rim.camera_id]
        # SIMPLE_RADIAL params: [f, cx, cy, k]
        params = cam.params
        f_orig = float(params[0])
        cx_orig = float(params[1])
        cy_orig = float(params[2])
        sx = dw / float(cam.width)
        sy = dh / float(cam.height)
        fx = f_orig * sx
        fy = f_orig * sy
        cx = cx_orig * sx
        cy = cy_orig * sy

        im_path = kf_dir / rim.name
        im = Image.open(im_path).convert("RGB")
        d_rel = _predict_rel_inv_depth(im, target_w=dw, target_h=dh)

        cfw = rim.cam_from_world()
        R_cw = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t_cw = np.asarray(cfw.translation, dtype=np.float64)

        # Gather COLMAP 3D correspondences for this image to align depth scale & shift
        obs_drel = []
        obs_invz = []
        for p2d in rim.points2D:
            if not p2d.has_point3D():
                continue
            p3 = recon.points3D[p2d.point3D_id]
            Xc = R_cw @ np.asarray(p3.xyz, dtype=np.float64) + t_cw
            if Xc[2] <= 1e-3:
                continue
            u_d = int(round(p2d.xy[0] * sx))
            v_d = int(round(p2d.xy[1] * sy))
            if 0 <= u_d < dw and 0 <= v_d < dh:
                obs_drel.append(float(d_rel[v_d, u_d]))
                obs_invz.append(1.0 / float(Xc[2]))

        if len(obs_drel) < 8:
            continue

        a, b, inliers = _fit_affine_ransac(np.array(obs_drel, dtype=np.float64), np.array(obs_invz, dtype=np.float64))
        inv_z = a * d_rel + b

        # Reject flying edge pixels (large depth discontinuity)
        gx = np.abs(np.diff(d_rel, axis=1, prepend=d_rel[:, :1]))
        gy = np.abs(np.diff(d_rel, axis=0, prepend=d_rel[:1, :]))
        grad = gx + gy
        grad_thresh = float(np.percentile(grad, 88))

        inv_z_s = inv_z[::2, ::2].ravel()
        grad_s = grad[::2, ::2].ravel()
        rgb_s = np.asarray(im.resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.uint8)[::2, ::2].reshape(-1, 3)

        # Convert to metric Z (in meters)
        valid_z = (inv_z_s > 1e-4) & (grad_s < grad_thresh)
        z_sfm = np.where(valid_z, 1.0 / np.maximum(inv_z_s, 1e-4), -1.0)
        z_m = z_sfm * metric_scale
        mask = valid_z & (z_m >= 0.35) & (z_m <= 5.5)
        if mask.sum() < 100:
            continue

        zm = z_sfm[mask]
        x_cam = (uu_flat[mask] - cx) * zm / fx
        y_cam = (vv_flat[mask] - cy) * zm / fy
        X_cam = np.stack([x_cam, y_cam, zm], axis=1)  # (M, 3)

        # World coords: X_w = R_cw^T (X_cam - t_cw), then gravity-align & scale to meters
        X_w = (X_cam - t_cw[None, :]) @ R_cw
        X_m = ((X_w @ R_align.T) * metric_scale).astype(np.float32)

        all_pts.append(X_m)
        all_cols.append(rgb_s[mask])
        fused_count += 1
        if idx_d % 10 == 0 or idx_d == len(depth_images):
            print(f"  depth fused {idx_d}/{len(depth_images)} (inliers={inliers}, pts={mask.sum()})", flush=True)

    pts_raw = np.concatenate(all_pts, axis=0)
    cols_raw = np.concatenate(all_cols, axis=0)
    print(f"[3D] Raw merged cloud: {len(pts_raw):,} pts in {time.monotonic()-t_depth:.1f}s", flush=True)

    # Shift floor to Y = 0 and center XZ around cameras
    y_floor = float(np.percentile(pts_raw[:, 1], 4))
    cam_m = (cams_aligned * metric_scale).astype(np.float32)
    origin_xz = np.array([float(np.median(cam_m[:, 0])), y_floor, float(np.median(cam_m[:, 2]))], dtype=np.float32)
    pts_raw = pts_raw - origin_xz[None, :]
    cam_m = cam_m - origin_xz[None, :]

    # Clip extreme vertical outliers (keep -0.15m .. +3.2m) and horizontal (>5.5m radius)
    r_xz = np.hypot(pts_raw[:, 0], pts_raw[:, 2])
    in_room = (pts_raw[:, 1] >= -0.15) & (pts_raw[:, 1] <= 3.1) & (r_xz <= 5.5)
    pts_raw = pts_raw[in_room]
    cols_raw = cols_raw[in_room]

    # Voxel downsample for clean, lightweight, crisp 3D point cloud
    pts_ds, cols_ds = _voxel_downsample(pts_raw, cols_raw, voxel_size=voxel_size_m)
    print(f"[3D] Voxel-downsampled cloud ({voxel_size_m*100:.0f}cm): {len(pts_ds):,} pts", flush=True)

    # Build camera pose records in aligned metric frame
    cam_records: list[dict[str, Any]] = []
    for i, rim in enumerate(reg_images):
        cfw = rim.cam_from_world()
        R_cw = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        # Camera forward (+Z in OpenCV) in aligned world frame
        fwd = R_align @ (R_cw.T @ np.array([0.0, 0.0, 1.0]))
        fwd /= np.linalg.norm(fwd) + 1e-6
        cam_records.append({
            "name": rim.name,
            "x": round(float(cam_m[i, 0]), 3),
            "y": round(float(cam_m[i, 1]), 3),
            "z": round(float(cam_m[i, 2]), 3),
            "fwd": [round(float(v), 4) for v in fwd],
        })

    # Write PLY + compact web JSON (base64 float32 xyz + uint8 rgb for instant Three.js load!)
    ply_path = scan_dir / "pointcloud.ply"
    _write_ply(ply_path, pts_ds, cols_ds)

    # Cap web JSON cloud at 75,000 points for silky 60fps WebGL on phone & desktop
    if len(pts_ds) > 75000:
        widx = np.random.default_rng(13).choice(len(pts_ds), 75000, replace=False)
        wpts, wcols = pts_ds[widx], cols_ds[widx]
    else:
        wpts, wcols = pts_ds, cols_ds

    bounds_min = [round(float(v), 3) for v in np.percentile(pts_ds, 2, axis=0)]
    bounds_max = [round(float(v), 3) for v in np.percentile(pts_ds, 98, axis=0)]

    pc_json = {
        "scan_id": scan_dir.name,
        "point_count": int(len(wpts)),
        "total_voxel_points": int(len(pts_ds)),
        "registered_cameras": len(cam_records),
        "total_keyframes": len(keyframes),
        "sparse_sfm_points": int(recon.num_points3D()),
        "fused_depth_views": fused_count,
        "voxel_size_m": voxel_size_m,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "room_dimensions_m": [
            round(bounds_max[0] - bounds_min[0], 2),
            round(bounds_max[1] - bounds_min[1], 2),
            round(bounds_max[2] - bounds_min[2], 2),
        ],
        "xyz_f32_b64": base64.b64encode(np.ascontiguousarray(wpts, dtype="<f4").tobytes()).decode("ascii"),
        "rgb_u8_b64": base64.b64encode(np.ascontiguousarray(wcols, dtype="u1").tobytes()).decode("ascii"),
        "cameras": cam_records,
        "elapsed_sec": round(time.monotonic() - t_start, 1),
    }
    (scan_dir / "pointcloud.json").write_text(json.dumps(pc_json), encoding="utf-8")

    # Render 3D-derived floorplan & 3D isometric preview PNGs
    floorplan_path = scan_dir / "floorplan.png"
    iso_preview_path = scan_dir / "preview_3d_iso.png"
    render_3d_floorplan_and_previews(pts_ds, cols_ds, cam_records, floorplan_path, iso_preview_path)

    # Also populate standard beni-scanner manifest.json + frames + thumbs so the scanner web UI displays it natively!
    frames_dir = scan_dir / "frames"
    thumbs_dir = scan_dir / "thumbs"
    panos_dir = scan_dir / "panoramas"
    frames_dir.mkdir(exist_ok=True)
    thumbs_dir.mkdir(exist_ok=True)
    panos_dir.mkdir(exist_ok=True)

    from beni_scanner.stitcher import make_thumbnail_bytes
    from datetime import datetime, timezone

    manifest_frames = []
    # Pick up to 24 representative registered views for the gallery
    g_step = max(1, len(reg_images) // 24)
    for g_idx, rim in enumerate(reg_images[::g_step][:24], start=1):
        src = kf_dir / rim.name
        fname = f"frame_{g_idx:04d}.jpg"
        raw_b = src.read_bytes()
        (frames_dir / fname).write_bytes(raw_b)
        (thumbs_dir / fname).write_bytes(make_thumbnail_bytes(raw_b))
        # Find camera record
        rec = next((c for c in cam_records if c["name"] == rim.name), {"x": 0.0, "y": 0.2, "z": 0.0, "fwd": [0, 0, 1]})
        yaw = math.degrees(math.atan2(rec["fwd"][0], rec["fwd"][2])) % 360.0
        manifest_frames.append({
            "index": g_idx,
            "station_id": "3D",
            "filename": fname,
            "url": f"/api/scans/{scan_dir.name}/frames/{fname}",
            "thumb_url": f"/api/scans/{scan_dir.name}/frames/{fname}?thumb=1",
            "x_m": rec["x"],
            "y_m": rec["z"],
            "yaw_deg": round(yaw, 1),
            "elevation": "3d_posed",
            "width": 960,
            "height": 720,
            "captured_at": time.time(),
        })

    now_iso = datetime.now(timezone.utc).isoformat()
    manifest = {
        "scan_id": scan_dir.name,
        "name": f"Living Room 3D Map ({pc_json['room_dimensions_m'][0]:.1f}m × {pc_json['room_dimensions_m'][2]:.1f}m)",
        "mode": "room_explorer",
        "status": "completed",
        "created_at": now_iso,
        "updated_at": now_iso,
        "robot_flow": "softap",
        "robot_host": "192.168.7.1",
        "config": {"mode": "room_explorer", "stations": 3, "steps_per_360": len(reg_images)},
        "stations": [
            {"station_id": "3D", "index": 1, "x_m": 0.0, "y_m": 0.0, "frame_count": len(manifest_frames)}
        ],
        "frames": manifest_frames,
        "panoramas": [],
        "obstacle_rays": [],
        "detections": [],
        "has_3d": True,
        "model_3d": {
            "point_count": pc_json["point_count"],
            "total_voxel_points": pc_json["total_voxel_points"],
            "registered_cameras": pc_json["registered_cameras"],
            "sparse_sfm_points": pc_json["sparse_sfm_points"],
            "room_dimensions_m": pc_json["room_dimensions_m"],
            "ply_url": f"/api/scans/{scan_dir.name}/pointcloud.ply",
            "json_url": f"/api/scans/{scan_dir.name}/pointcloud.json",
            "iso_preview_url": f"/api/scans/{scan_dir.name}/preview_3d_iso.png",
        },
        "events": [
            {
                "ts": time.time(),
                "phase": "3d_reconstructed",
                "message": (
                    f"Reconstructed {pc_json['total_voxel_points']:,} 3D points across "
                    f"{pc_json['registered_cameras']} posed cameras ({pc_json['elapsed_sec']}s)."
                ),
            }
        ],
    }
    mp = scan_dir / "manifest.json"
    tmp = scan_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(mp)
    return pc_json
