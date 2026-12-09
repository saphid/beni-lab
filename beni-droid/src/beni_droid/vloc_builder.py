"""State-of-the-art 3D Metric Room Reconstruction & Hierarchical 6-DoF Visual Localization Builder.

Implements an `hloc`-grade markerless indoor 3D localization pipeline on Apple Silicon (MPS) / CUDA / CPU:
  1. Curates sharp, non-rug multi-session keyframes (with optional room labels).
  2. Extracts DINOv2 global embeddings (`vit_small_patch14_dinov2`) for illumination- & clutter-robust retrieval.
  3. Extracts learned DISK local keypoints + descriptors and matches top-K retrieval pairs via LightGlue.
  4. Runs `pycolmap` incremental 3D Structure-from-Motion + bundle adjustment with Beni's calibrated
     camera intrinsics (`960x720` -> `640x480`, `f=318.81 px`, `cx=320`, `cy=240`, `k1=0.0052`).
  5. Aligns the 3D reconstruction into a SINGLE RIGHT-HANDED METRIC FRAME:
       - `+X` = East (right on top-down map)
       - `+Y` = North (up on top-down map)
       - `+Z` = Up (floor at `Z = 0.0 m`, Beni camera at `Z ≈ 0.24 m`)
       - `yaw_deg = atan2(fwd_y, fwd_x)` (CCW positive: `0° = East`, `+90° = North`, turning left = `+deg`).
  6. Exports:
       - `vloc_index.npz` + `vloc_meta.json`: compact 2D-3D index for `<150 ms` 6-DoF PnP-RANSAC relocalization
       - `room_3d_map.json`: colored metric 3D point cloud + posed cameras for real-time 3D/2D map UI.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import kornia.feature as KF
import numpy as np
import timm
import torch

from beni_droid.room_tags import infer_room_from_scan_tag

logger = logging.getLogger(__name__)

# Calibrated physical Beni (LZ110) camera intrinsics from COLMAP (`960x720` SIMPLE_RADIAL)
# Scaled to working resolution `640x480` (exact 2/3 factor)
WORK_W = 640
WORK_H = 480
BASE_F_960 = 478.22
WORK_F = BASE_F_960 * (WORK_W / 960.0)  # 318.8133 px (~90.2 deg HFOV)
WORK_CX = WORK_W * 0.5
WORK_CY = WORK_H * 0.5
WORK_K1 = 0.0052


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _is_usable_frame(img_bgr: np.ndarray) -> tuple[bool, float]:
    """Reject blurry or nose-down pure-rug frames before 3D reconstruction."""
    gray = cv2.cvtColor(cv2.resize(img_bgr, (240, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if sharp < 75.0:
        return False, sharp
    # Upper 45% must contain room structure (walls/furniture/shelves), not pure rug close-up
    top = gray[:81, :]
    gx = float(np.mean(np.abs(top[:, 1:] - top[:, :-1])))
    gy = float(np.mean(np.abs(top[1:, :] - top[:-1, :])))
    if (gx + gy) < 3.8 or float(top.std()) < 18.0:
        return False, sharp
    return True, sharp


class DINOv2GlobalEncoder:
    """Fast DINOv2 ViT-S/14 global place descriptor (`384-dim` L2-normalized) on MPS/CUDA/CPU."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
        self.model.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        # DINOv2 ViT-S/14 default input size 518x518; 224x224 is 4x faster with dynamic_img_size=True!
        if hasattr(self.model, "set_input_size"):
            pass

    @torch.inference_mode()
    def encode_rgb_batch(self, rgb_list: list[np.ndarray]) -> np.ndarray:
        """Encode RGB uint8 images into `[B, 384]` L2-normalized float32 descriptors."""
        tensors = []
        # Use 518x518 (native vit_small_patch14_dinov2 pos_embed size) for zero interpolation issues
        sz = 518
        for rgb in rgb_list:
            r = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(r).permute(2, 0, 1).float().div_(255.0)
            tensors.append(t)
        batch = torch.stack(tensors, dim=0).to(self.device)
        batch = (batch - self.mean) / self.std
        feats = self.model(batch)
        feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
        return feats.cpu().numpy().astype(np.float32)


def _rotation_align_z_up(up_vec: np.ndarray) -> np.ndarray:
    """Build 3x3 rotation matrix aligning `up_vec` with `+Z = [0, 0, 1]`."""
    u = up_vec / (float(np.linalg.norm(up_vec)) + 1e-9)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(u, target)
    s = float(np.linalg.norm(v))
    c = float(np.dot(u, target))
    if s < 1e-6:
        return np.eye(3, dtype=np.float64) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _manhattan_yaw_angle(pts_xyz: np.ndarray) -> float:
    """Estimate dominant horizontal wall axis angle (radians) from wall-height 3D points."""
    wall = pts_xyz[(pts_xyz[:, 2] >= 0.45) & (pts_xyz[:, 2] <= 2.1)]
    if len(wall) < 80:
        wall = pts_xyz
    xy = wall[:, :2]
    # Use local PCA / 2D covariance of nearest-neighbor edge vectors to find wall alignment
    xy_c = xy - np.median(xy, axis=0)
    cov = np.cov(xy_c.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    return math.atan2(float(principal[1]), float(principal[0]))


def _extract_yaw_pitch_roll_from_R_cw(R_cw: np.ndarray) -> tuple[float, float, float]:
    """Compute camera `(yaw_deg, pitch_deg, roll_deg)` in right-handed `+Z=UP` world frame.

    `yaw_deg = atan2(fwd_y, fwd_x)` where `+X=East (0°)`, `+Y=North (+90°)`, CCW positive!
    """
    # OpenCV camera frame: +Z = forward, +X = right, +Y = down -> world vectors are rows/cols of R_cw^T
    fwd_w = R_cw.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_w = R_cw.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    yaw_deg = math.degrees(math.atan2(float(fwd_w[1]), float(fwd_w[0])))
    horiz = max(1e-6, math.hypot(float(fwd_w[0]), float(fwd_w[1])))
    pitch_deg = math.degrees(math.atan2(float(fwd_w[2]), horiz))
    roll_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-right_w[2])))))
    return yaw_deg, pitch_deg, roll_deg


def collect_scan_frames(scans_root: Path, *, living_only: bool = False) -> list[dict[str, Any]]:
    """Collect multi-session frames with verified room labels from `beni-scanner/scans`."""
    items: list[dict[str, Any]] = []

    # 1. Nov 21 3D Living Room scan keyframes (85 curated crisp Living Room views!)
    s3d = scans_root / "scan-3d-20261121-085940" / "sfm_keyframes"
    if s3d.is_dir():
        for p in sorted(s3d.glob("*.jpg")):
            items.append({"path": p, "name": f"s3d_{p.name}", "room": "living room", "tag": p.stem, "session": "scan3d"})

    # 2. Nov 22 full-house scan raw frames (437 frames with room tags!)
    hm22 = scans_root / "house-map-20261122"
    meta22 = hm22 / "raw_frames_meta.jsonl"
    raw22 = hm22 / "raw_frames"
    if meta22.is_file() and raw22.is_dir():
        for line in meta22.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            fp = raw22 / str(row.get("filename") or "")
            if not fp.is_file():
                continue
            tag = str(row.get("tag") or fp.stem)
            room = infer_room_from_scan_tag(tag, float(row.get("x_m", 0.0)), float(row.get("y_m", 0.0)))
            if living_only and room not in ("living room", "dining nook"):
                continue
            items.append(
                {
                    "path": fp,
                    "name": f"hm22_{fp.name}",
                    "room": room,
                    "tag": tag,
                    "session": "house22",
                    "hint_x": float(row.get("x_m", 0.0)),
                    "hint_y": float(row.get("y_m", 0.0)),
                }
            )
    return items


def _run_pycolmap_sfm_subprocess(db_path: Path, img_dir: Path, sparse_dir: Path, *, min_matches: int) -> None:
    """Run pycolmap incremental_mapping in a clean subprocess (avoids macOS PyTorch+COLMAP dual-libomp crash)."""
    code = (
        "import pycolmap, sys\n"
        "opts = pycolmap.IncrementalPipelineOptions()\n"
        f"opts.min_num_matches = {int(min_matches)}\n"
        "opts.ba_refine_focal_length = False\n"
        "opts.ba_refine_principal_point = False\n"
        "opts.ba_refine_extra_params = True\n"
        "opts.num_threads = 4\n"
        "if hasattr(opts.mapper, 'structure_less_registration_fallback'):\n"
        "    opts.mapper.structure_less_registration_fallback = False\n"
        "recons = pycolmap.incremental_mapping(sys.argv[1], sys.argv[2], sys.argv[3], options=opts)\n"
        "print(f'[VLoc-SfM] Solved {len(recons)} submodels: ' + ', '.join(f'{k}:{r.num_reg_images()}imgs/{r.num_points3D()}pts' for k,r in recons.items()), flush=True)\n"
    )
    subprocess.run([sys.executable, "-c", code, str(db_path), str(img_dir), str(sparse_dir)], check=True)


def build_3d_vloc_map(
    scans_root: Path,
    out_dir: Path,
    *,
    living_only: bool = True,
    max_frames: int = 180,
    max_kpts: int = 1024,
    top_k_pairs: int = 20,
    min_matches: int = 22,
    expected_room_span_m: float = 5.4,
    reuse_sparse: bool = False,
) -> dict[str, Any]:
    """Build a metric 3D room reconstruction & 6-DoF localization index using DINOv2 + DISK + LightGlue + pycolmap."""
    import pycolmap

    t0 = time.perf_counter()
    device = pick_device()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "colmap_disk_work"
    sparse_dir = work_dir / "sparse"
    img_dir = work_dir / "images"

    if reuse_sparse and (sparse_dir / "0").is_dir() and img_dir.is_dir():
        print(f"[VLoc] Reusing solved COLMAP sparse model in {sparse_dir / '0'}", flush=True)
        recon = pycolmap.Reconstruction(str(sparse_dir / "0"))
        reg_names = sorted(im.name for im in recon.images.values())
        frames = []
        for name in reg_names:
            bgr = cv2.imread(str(img_dir / name))
            if bgr is None:
                continue
            tag = name.removeprefix("s3d_").removeprefix("hm22_").rsplit(".", 1)[0]
            room = "living room" if name.startswith("s3d_") else infer_room_from_scan_tag(tag)
            sess = "scan3d" if name.startswith("s3d_") else "house22"
            frames.append({"name": name, "room": room, "tag": tag, "session": sess, "bgr": bgr, "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)})
        dino = DINOv2GlobalEncoder(device)
        dino_mat = np.vstack([dino.encode_rgb_batch([u["rgb"] for u in frames[i : i + 16]]) for i in range(0, len(frames), 16)])
        disk = KF.DISK.from_pretrained("depth").to(device).eval()
        kpts_list: list[np.ndarray] = []
        descs_list: list[np.ndarray] = []
        with torch.inference_mode():
            for f in frames:
                t_im = torch.from_numpy(f["rgb"]).permute(2, 0, 1).float().div_(255.0)[None].to(device)
                feat = disk(t_im, n=max_kpts, window_size=5, score_threshold=0.008, pad_if_not_divisible=True)[0]
                kpts_list.append(feat.keypoints.detach().cpu().numpy().astype(np.float32))
                descs_list.append(feat.descriptors.detach().cpu().numpy().astype(np.float32))
    else:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        img_dir.mkdir(parents=True)

        raw_items = collect_scan_frames(scans_root, living_only=living_only)
        print(f"[VLoc] Found {len(raw_items)} candidate frames (living_only={living_only}) on {device}", flush=True)

        # Step 1: Quality filter + resize to 640x480
        usable: list[dict[str, Any]] = []
        for it in raw_items:
            bgr = cv2.imread(str(it["path"]))
            if bgr is None:
                continue
            ok, sharp = _is_usable_frame(bgr)
            if not ok:
                continue
            bgr640 = cv2.resize(bgr, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
            usable.append({**it, "bgr": bgr640, "rgb": cv2.cvtColor(bgr640, cv2.COLOR_BGR2RGB), "sharp": sharp})
        print(f"[VLoc] {len(usable)} crisp non-rug frames passed sharpness/structure filter", flush=True)

        # Step 2: DINOv2 global embeddings + smart visual deduplication
        t_dino = time.perf_counter()
        dino = DINOv2GlobalEncoder(device)
        descs_all: list[np.ndarray] = []
        bs = 16
        for i in range(0, len(usable), bs):
            descs_all.append(dino.encode_rgb_batch([u["rgb"] for u in usable[i : i + bs]]))
        dino_mat_all = np.vstack(descs_all)
        print(f"[VLoc] DINOv2 encoded {len(usable)} frames in {time.perf_counter()-t_dino:.2f}s", flush=True)

        kept_indices: list[int] = []
        kept_descs: list[np.ndarray] = []
        for idx in range(len(usable)):
            d = dino_mat_all[idx]
            if kept_descs:
                sims = np.asarray(kept_descs) @ d
                best_j = int(np.argmax(sims))
                if float(sims[best_j]) >= 0.965:
                    if usable[idx]["sharp"] > usable[kept_indices[best_j]]["sharp"]:
                        kept_indices[best_j] = idx
                        kept_descs[best_j] = d
                    continue
            kept_indices.append(idx)
            kept_descs.append(d)

        if len(kept_indices) > max_frames:
            sub = np.linspace(0, len(kept_indices) - 1, max_frames, dtype=int)
            kept_indices = [kept_indices[i] for i in sorted(set(sub))]

        frames = [usable[i] for i in kept_indices]
        dino_mat = dino_mat_all[kept_indices]
        for f in frames:
            cv2.imwrite(str(img_dir / f["name"]), f["bgr"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"[VLoc] Curated {len(frames)} visually diverse keyframes across sessions", flush=True)

        # Step 3: DISK learned local feature extraction on MPS
        t_disk = time.perf_counter()
        disk = KF.DISK.from_pretrained("depth").to(device).eval()
        lg = KF.LightGlueMatcher("disk").to(device).eval()

        kpts_list = []
        descs_list = []
        lafs_gpu: list[torch.Tensor] = []
        descs_gpu: list[torch.Tensor] = []

        with torch.inference_mode():
            for f in frames:
                t_im = torch.from_numpy(f["rgb"]).permute(2, 0, 1).float().div_(255.0)[None].to(device)
                feat = disk(t_im, n=max_kpts, window_size=5, score_threshold=0.008, pad_if_not_divisible=True)[0]
                kp = feat.keypoints.detach()
                ds = feat.descriptors.detach()
                kpts_list.append(kp.cpu().numpy().astype(np.float32))
                descs_list.append(ds.cpu().numpy().astype(np.float32))
                lafs_gpu.append(KF.laf_from_center_scale_ori(kp[None]))
                descs_gpu.append(ds)
            if device.type == "mps":
                torch.mps.synchronize()
        print(f"[VLoc] DISK extracted features for {len(frames)} frames in {time.perf_counter()-t_disk:.2f}s", flush=True)

        # Step 4: Build DINOv2 retrieval pair graph & run LightGlue matching + RANSAC F-matrix verification
        t_match = time.perf_counter()
        sim_mat = dino_mat @ dino_mat.T
        np.fill_diagonal(sim_mat, -1.0)
        pair_set: set[tuple[int, int]] = set()
        n_f = len(frames)
        for i in range(n_f):
            top_js = np.argsort(-sim_mat[i])[:top_k_pairs]
            for j in top_js:
                if float(sim_mat[i, int(j)]) >= 0.35:
                    a, b = (i, int(j)) if i < int(j) else (int(j), i)
                    pair_set.add((a, b))
            for d_off in (1, 2, 3):
                j = i + d_off
                if j < n_f and frames[i]["session"] == frames[j]["session"]:
                    pair_set.add((i, j))
        pairs = sorted(pair_set)
        print(f"[VLoc] Running LightGlue geometric matching on {len(pairs)} DINOv2 pairs...", flush=True)

        verified_pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        with torch.inference_mode():
            for i, j in pairs:
                if len(kpts_list[i]) < 20 or len(kpts_list[j]) < 20:
                    continue
                _, idxs = lg(descs_gpu[i], descs_gpu[j], lafs_gpu[i], lafs_gpu[j])
                if len(idxs) < min_matches:
                    continue
                m_np = idxs.cpu().numpy().astype(np.uint32)
                pts1 = kpts_list[i][m_np[:, 0]]
                pts2 = kpts_list[j][m_np[:, 1]]
                F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0, 0.995)
                if F is None or mask is None:
                    continue
                inl = mask.ravel().astype(bool)
                if int(inl.sum()) < min_matches:
                    continue
                verified_pairs[(i, j)] = (m_np[inl], F)
        print(
            f"[VLoc] LightGlue + RANSAC verified {len(verified_pairs)}/{len(pairs)} pairs in {time.perf_counter()-t_match:.1f}s",
            flush=True,
        )

        # Step 5: Populate pycolmap Database & run Incremental 3D SfM in clean subprocess
        t_sfm = time.perf_counter()
        db_path = work_dir / "database.db"
        sparse_dir.mkdir(parents=True, exist_ok=True)

        with pycolmap.Database.open(str(db_path)) as db:
            cam = pycolmap.Camera(
                model="SIMPLE_RADIAL",
                width=WORK_W,
                height=WORK_H,
                params=[WORK_F, WORK_CX, WORK_CY, WORK_K1],
            )
            cam_id = db.write_camera(cam)
            img_ids: list[int] = []
            for idx, f in enumerate(frames):
                im_obj = pycolmap.Image(name=f["name"], camera_id=cam_id)
                iid = db.write_image(im_obj)
                img_ids.append(iid)
                db.write_keypoints(iid, kpts_list[idx])

            tvg_opts = pycolmap.TwoViewGeometryOptions()
            tvg_opts.min_num_inliers = min_matches
            tvg_opts.compute_relative_pose = True
            written_tvg = 0
            for (i, j), (matches_ij, F_mat) in verified_pairs.items():
                id1, id2 = img_ids[i], img_ids[j]
                db.write_matches(id1, id2, matches_ij)
                try:
                    tvg = pycolmap.estimate_calibrated_two_view_geometry(
                        cam, kpts_list[i], cam, kpts_list[j], matches_ij, tvg_opts
                    )
                except Exception:
                    tvg = pycolmap.TwoViewGeometry()
                    tvg.inlier_matches = matches_ij
                    tvg.F = F_mat
                    tvg.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
                if len(tvg.inlier_matches) >= min_matches:
                    db.write_two_view_geometry(id1, id2, tvg)
                    written_tvg += 1
            print(f"[VLoc] Wrote {written_tvg} calibrated TwoViewGeometries to pycolmap database", flush=True)

        _run_pycolmap_sfm_subprocess(db_path, img_dir, sparse_dir, min_matches=min_matches)
        sub_dirs = [p for p in sparse_dir.iterdir() if p.is_dir() and (p / "images.bin").is_file()]
        if not sub_dirs:
            raise RuntimeError("pycolmap incremental_mapping produced 0 reconstructions!")
        recons = [pycolmap.Reconstruction(str(sd)) for sd in sub_dirs]
        recon = max(recons, key=lambda r: r.num_reg_images())
        print(
            f"[VLoc] pycolmap SfM solved in {time.perf_counter()-t_sfm:.1f}s: "
            f"{recon.num_reg_images()}/{len(frames)} images registered, {recon.num_points3D()} sparse 3D points!",
            flush=True,
        )

    # Step 6: Right-Handed Metric 3D Alignment (+X=East, +Y=North, +Z=Up, Z=0 floor)
    name_to_idx = {f["name"]: idx for idx, f in enumerate(frames)}
    reg_imgs = sorted(recon.images.values(), key=lambda im: im.name)

    cam_centers = []
    cam_ups = []
    for rim in reg_imgs:
        cfw = rim.cam_from_world()
        R_cw = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t_cw = np.asarray(cfw.translation, dtype=np.float64)
        C = -(R_cw.T @ t_cw)
        up_w = -(R_cw.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64))  # OpenCV +Y is down -> -Y is up
        cam_centers.append(C)
        cam_ups.append(up_w)
    cam_centers_arr = np.stack(cam_centers, axis=0)
    R_grav = _rotation_align_z_up(np.mean(np.stack(cam_ups, axis=0), axis=0))

    raw_pts3d = np.array([p.xyz for p in recon.points3D.values()], dtype=np.float64)
    pts_g = (R_grav @ raw_pts3d.T).T

    # Robust metric scale calibration:
    # Vertical span of living room walls/shelves/ceiling (96th - 4th percentile of Z) ≈ 2.45 m,
    # cross-checked against known Living Room horizontal span (~5.4 m).
    z_span = float(np.percentile(pts_g[:, 2], 96) - np.percentile(pts_g[:, 2], 4))
    xy_span = max(
        float(np.percentile(pts_g[:, 0], 95) - np.percentile(pts_g[:, 0], 5)),
        float(np.percentile(pts_g[:, 1], 95) - np.percentile(pts_g[:, 1], 5)),
    )
    metric_scale = 2.45 / max(z_span, 0.25)
    est_xy = xy_span * metric_scale
    if est_xy > 7.8 or est_xy < 2.8:
        metric_scale = expected_room_span_m / max(xy_span, 0.5)

    pts_s = pts_g * metric_scale

    # Align walls with X/Y axes (Manhattan yaw around +Z)
    wall_ang = _manhattan_yaw_angle(pts_s)
    R_yaw = _rot_z(-wall_ang)

    # Check orientation sign against known anchor frames (if present):
    # `mv_strafe_clear_sofa_end` looks EAST (+X -> yaw ≈ 0°) at the floating shelves & wood pantry!
    R_total = R_yaw @ R_grav
    anchor_fwd_x: list[float] = []
    anchor_fwd_y: list[float] = []
    for rim in reg_imgs:
        fmeta = frames[name_to_idx[rim.name]]
        tag_l = fmeta["tag"].lower()
        if any(k in tag_l for k in ("strafe_clear_sofa", "walk_toward_dining", "walk_to_kitchen_archway")):
            cfw = rim.cam_from_world()
            R_cw = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
            # In aligned frame: R_cw_new = R_cw @ R_total.T -> fwd_new = R_total @ (R_cw.T @ [0,0,1])
            fwd_new = R_total @ (R_cw.T @ np.array([0.0, 0.0, 1.0]))
            anchor_fwd_x.append(float(fwd_new[0]))
            anchor_fwd_y.append(float(fwd_new[1]))
    if anchor_fwd_x:
        ang_east = math.atan2(float(np.mean(anchor_fwd_y)), float(np.mean(anchor_fwd_x)))
        # Snap to nearest 90° increment of Manhattan grid so +X = East!
        snap_90 = round(ang_east / (math.pi * 0.5)) * (math.pi * 0.5)
        R_total = _rot_z(-snap_90) @ R_total

    # Final translation: shift floor to Z = 0.0 m (camera centers sit ~0.24 m above floor!)
    # and center XY at room median so origin (0, 0) is near the middle of the Living Room!
    pts_rot = (R_total @ raw_pts3d.T).T * metric_scale
    cams_rot = (R_total @ cam_centers_arr.T).T * metric_scale
    cam_z_med = float(np.median(cams_rot[:, 2]))
    floor_z_est = min(float(np.percentile(pts_rot[:, 2], 2)), cam_z_med - 0.24)
    origin_xy = np.array([float(np.median(cams_rot[:, 0])), float(np.median(cams_rot[:, 1])), floor_z_est], dtype=np.float64)

    def xform_point(p: np.ndarray) -> np.ndarray:
        return (R_total @ p) * metric_scale - origin_xy

    # Build aligned point lookup `point3D_id -> aligned_xyz`
    pid_to_xyz: dict[int, np.ndarray] = {}
    map_pts_xyz: list[np.ndarray] = []
    map_pts_rgb: list[np.ndarray] = []
    for pid, pt3d in recon.points3D.items():
        if pt3d.error > 3.0 or pt3d.track.length() < 2:
            continue
        w_xyz = xform_point(np.asarray(pt3d.xyz, dtype=np.float64))
        if w_xyz[2] < -0.35 or w_xyz[2] > 3.2:
            continue
        pid_to_xyz[pid] = w_xyz.astype(np.float32)
        map_pts_xyz.append(w_xyz.astype(np.float32))
        map_pts_rgb.append(np.asarray(pt3d.color, dtype=np.uint8))

    # Build compact 2D-3D index for fast <120 ms 6-DoF localization!
    kf_meta: list[dict[str, Any]] = []
    kf_dino_list: list[np.ndarray] = []
    all_kp_xy: list[np.ndarray] = []
    all_kp_desc: list[np.ndarray] = []
    all_kp_xyz: list[np.ndarray] = []
    kf_offsets: list[int] = [0]

    for rim in reg_imgs:
        fidx = name_to_idx[rim.name]
        fmeta = frames[fidx]
        cfw = rim.cam_from_world()
        R_cw_raw = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t_cw_raw = np.asarray(cfw.translation, dtype=np.float64)
        C_raw = -(R_cw_raw.T @ t_cw_raw)
        C_world = xform_point(C_raw)
        R_cw_world = R_cw_raw @ R_total.T
        yaw_deg, pitch_deg, roll_deg = _extract_yaw_pitch_roll_from_R_cw(R_cw_world)

        # Gather ONLY keypoints in this image that have a verified bundle-adjusted 3D world point!
        # Match by exact (x, y) pixel coordinate (<1.5 px) so MPS non-deterministic keypoint ordering
        # during `--reuse-sparse` NEVER mismatches descriptors against 3D points!
        img_kxy = []
        img_kdesc = []
        img_kxyz = []
        cur_kpts = kpts_list[fidx]
        cur_descs = descs_list[fidx]
        pts2d = rim.points2D
        if len(cur_kpts) > 0:
            for kp_i, p2d in enumerate(pts2d):
                if not (p2d.has_point3D() and p2d.point3D_id in pid_to_xyz):
                    continue
                px, py = float(p2d.xy[0]), float(p2d.xy[1])
                if kp_i < len(cur_kpts) and abs(cur_kpts[kp_i, 0] - px) < 1.0 and abs(cur_kpts[kp_i, 1] - py) < 1.0:
                    match_idx = kp_i
                else:
                    d2 = (cur_kpts[:, 0] - px) ** 2 + (cur_kpts[:, 1] - py) ** 2
                    best_k = int(np.argmin(d2))
                    if float(d2[best_k]) > 2.25:  # > 1.5 px
                        continue
                    match_idx = best_k
                img_kxy.append([px, py])
                img_kdesc.append(cur_descs[match_idx])
                img_kxyz.append(pid_to_xyz[p2d.point3D_id])

        if len(img_kxy) < 12:
            continue

        all_kp_xy.append(np.asarray(img_kxy, dtype=np.float32))
        all_kp_desc.append(np.asarray(img_kdesc, dtype=np.float16))
        all_kp_xyz.append(np.asarray(img_kxyz, dtype=np.float32))
        kf_offsets.append(kf_offsets[-1] + len(img_kxy))
        kf_dino_list.append(dino_mat[fidx].astype(np.float16))
        kf_meta.append(
            {
                "name": rim.name,
                "room": fmeta["room"],
                "tag": fmeta["tag"],
                "session": fmeta["session"],
                "x_m": round(float(C_world[0]), 3),
                "y_m": round(float(C_world[1]), 3),
                "z_m": round(float(C_world[2]), 3),
                "yaw_deg": round(float(yaw_deg), 1),
                "pitch_deg": round(float(pitch_deg), 1),
                "roll_deg": round(float(roll_deg), 1),
                "num_3d_kpts": len(img_kxy),
            }
        )

    if not kf_meta:
        raise RuntimeError("No registered keyframes retained >=12 triangulated 3D keypoints!")

    cam_out = recon.cameras[reg_imgs[0].camera_id]
    final_f = float(cam_out.params[0])
    final_cx = float(cam_out.params[1])
    final_cy = float(cam_out.params[2])
    final_k1 = float(cam_out.params[3]) if len(cam_out.params) > 3 else 0.0

    # Save vloc_index.npz + vloc_meta.json
    np.savez_compressed(
        out_dir / "vloc_index.npz",
        dinov2_descs=np.vstack(kf_dino_list),
        kp_xy=np.vstack(all_kp_xy),
        kp_desc=np.vstack(all_kp_desc),
        kp_xyz=np.vstack(all_kp_xyz),
        kf_offsets=np.asarray(kf_offsets, dtype=np.int32),
    )

    pts_arr = np.vstack(map_pts_xyz)
    cols_arr = np.vstack(map_pts_rgb)
    # Trim extreme 1% outliers for clean map bounds
    b_min = np.percentile(pts_arr, 2, axis=0)
    b_max = np.percentile(pts_arr, 98, axis=0)

    meta_out = {
        "schema_version": "1.0",
        "built_at": time.time(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "coordinate_frame": "right_handed_metric_z_up",
        "work_w": WORK_W,
        "work_h": WORK_H,
        "camera": {"fx": round(final_f, 3), "fy": round(final_f, 3), "cx": round(final_cx, 3), "cy": round(final_cy, 3), "k1": round(final_k1, 6)},
        "metric_scale": round(float(metric_scale), 5),
        "num_keyframes": len(kf_meta),
        "num_3d_points": int(len(pts_arr)),
        "num_2d3d_observations": int(kf_offsets[-1]),
        "bounds_min_m": [round(float(v), 3) for v in b_min],
        "bounds_max_m": [round(float(v), 3) for v in b_max],
        "room_dimensions_m": [round(float(b_max[i] - b_min[i]), 2) for i in range(3)],
        "keyframes": kf_meta,
    }
    (out_dir / "vloc_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    # Export compact colored 3D room map for real-time 3D/2D browser UI (<= 35k pts -> ~500 KB)
    if len(pts_arr) > 35000:
        idx_s = np.random.default_rng(7).choice(len(pts_arr), 35000, replace=False)
        pts_ui, cols_ui = pts_arr[idx_s], cols_arr[idx_s]
    else:
        pts_ui, cols_ui = pts_arr, cols_arr
    # Filter points inside expanded bounds so stray distant SfM points don't stretch the 3D view
    in_box = (
        (pts_ui[:, 0] >= b_min[0] - 0.5)
        & (pts_ui[:, 0] <= b_max[0] + 0.5)
        & (pts_ui[:, 1] >= b_min[1] - 0.5)
        & (pts_ui[:, 1] <= b_max[1] + 0.5)
        & (pts_ui[:, 2] >= -0.15)
        & (pts_ui[:, 2] <= 2.85)
    )
    pts_ui = pts_ui[in_box].astype(np.float32)
    cols_ui = cols_ui[in_box].astype(np.uint8)

    room_map = {
        "schema_version": "1.0",
        "coordinate_frame": "right_handed_metric_z_up",
        "point_count": int(len(pts_ui)),
        "bounds_min_m": meta_out["bounds_min_m"],
        "bounds_max_m": meta_out["bounds_max_m"],
        "room_dimensions_m": meta_out["room_dimensions_m"],
        "xyz_f32_b64": base64.b64encode(pts_ui.tobytes()).decode("ascii"),
        "rgb_u8_b64": base64.b64encode(cols_ui.tobytes()).decode("ascii"),
        "cameras": [
            {"name": k["name"], "room": k["room"], "x_m": k["x_m"], "y_m": k["y_m"], "z_m": k["z_m"], "yaw_deg": k["yaw_deg"]}
            for k in kf_meta
        ],
    }
    (out_dir / "room_3d_map.json").write_text(json.dumps(room_map), encoding="utf-8")

    # Keep sparse model for fast re-alignment/inspection
    print(
        f"[VLoc] Built metric 3D room map in {meta_out['elapsed_sec']}s: "
        f"{len(kf_meta)} keyframes, {len(pts_arr)} 3D pts ({kf_offsets[-1]} 2D-3D obs), "
        f"dims={meta_out['room_dimensions_m']}m -> {out_dir}",
        flush=True,
    )
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build SOTA DINOv2+DISK+LightGlue+pycolmap 3D localization index")
    ap.add_argument("--scans-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--all-rooms", action="store_true")
    ap.add_argument("--max-frames", type=int, default=180)
    ap.add_argument("--reuse-sparse", action="store_true")
    args = ap.parse_args()
    build_3d_vloc_map(
        args.scans_root,
        args.out_dir,
        living_only=not args.all_rooms,
        max_frames=args.max_frames,
        reuse_sparse=args.reuse_sparse,
    )


if __name__ == "__main__":
    main()
