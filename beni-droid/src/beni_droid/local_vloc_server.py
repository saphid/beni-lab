"""Local LAN 6-DoF Visual Localization Server (`DINOv2 + DISK + LightGlue + PnP-RANSAC`) for Apple Silicon / CUDA.

Runs alongside `beni-local-stt` (:8486) and `beni-local-vlm` (:8487) on port `8488`:
  - Loads a prebuilt metric 3D room index (`vloc_index.npz`, `vloc_meta.json`, `room_3d_map.json`)
  - Localizes any live Beni FPV JPEG into exact right-handed metric 6-DoF `(x_m, y_m, z_m, yaw, pitch, roll)`
    in ~100-220 ms on MacBook Pro M5 Pro MPS GPU
  - Enforces strict geometric verification (min PnP inliers, max reprojection error, physical height sanity)
    so wrong views or blank walls are rejected cleanly instead of teleporting the robot.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import kornia.feature as KF
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response

from beni_droid.depth_contract import (
    DEPTH_CONTRACT_VERSION,
    DepthContractMonitor,
    check_depth_request,
    parse_contract,
    resolve_request_contract,
)
from beni_droid.local_planner import compute_traversability_from_metric_depth
from beni_droid.vloc_builder import (
    DINOv2GlobalEncoder,
    WORK_H,
    WORK_W,
    _extract_yaw_pitch_roll_from_R_cw,
    pick_device,
)

logger = logging.getLogger(__name__)

DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


class MetricDepthTraversability:
    """Real-time metric indoor monocular depth -> 2.5D robot-frame traversability (~12 ms on MPS FP16)."""

    def __init__(
        self,
        *,
        camera_K: np.ndarray,
        work_w: int = WORK_W,
        work_h: int = WORK_H,
        device: torch.device | None = None,
        model_id: str = DEFAULT_DEPTH_MODEL_ID,
    ) -> None:
        self.device = device or pick_device()
        self.model_id = str(model_id)
        self.work_w = int(work_w)
        self.work_h = int(work_h)
        # Store normalized intrinsics (fx/w, fy/h, cx/w, cy/h) so any output depth size scales cleanly!
        self.fx_norm = float(camera_K[0, 0]) / max(1.0, float(self.work_w))
        self.fy_norm = float(camera_K[1, 1]) / max(1.0, float(self.work_h))
        self.cx_norm = float(camera_K[0, 2]) / max(1.0, float(self.work_w))
        self.cy_norm = float(camera_K[1, 2]) / max(1.0, float(self.work_h))
        self._lock = threading.Lock()
        self._processor: Any = None
        self._model: Any = None
        self._dtype = torch.float16 if self.device.type in ("mps", "cuda") else torch.float32
        self.loaded: bool = False
        self.load_error: str = ""
        self.requests_served: int = 0
        self.last_ms: float = 0.0
        self._load_and_warmup()

    def _load_and_warmup(self) -> None:
        t0 = time.perf_counter()
        try:
            from PIL import Image
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id, dtype=self._dtype).to(self.device).eval()
            dummy = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
            with torch.inference_mode():
                inp = self._processor(images=dummy, return_tensors="pt")
                inp = {
                    k: (v.to(self.device, dtype=self._dtype) if v.is_floating_point() else v.to(self.device))
                    for k, v in inp.items()
                }
                _ = self._model(**inp).predicted_depth
                if self.device.type == "mps":
                    torch.mps.synchronize()
            self.loaded = True
            logger.info("MetricDepthTraversability ready (%s on %s) in %.2fs", self.model_id, self.device, time.perf_counter() - t0)
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)
            logger.warning("MetricDepthTraversability unavailable (%s): %s", self.model_id, exc)

    def analyze_jpeg(
        self,
        jpeg_bytes: bytes,
        *,
        cam_height_m: float = 0.24,
        pitch_deg: float = 0.0,
    ) -> dict[str, Any]:
        """Run metric monocular depth and project into 21-sector 2.5D robot-frame traversability."""
        if not self.loaded or self._model is None or self._processor is None:
            return {"ok": False, "reason": f"depth_model_unavailable:{self.load_error or 'not_loaded'}"}
        t0 = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"ok": False, "reason": "invalid_jpeg"}
        # Downscale large 960x720 camera frames to 480x360 before processor for minimal copy overhead
        if bgr.shape[1] > 480:
            bgr = cv2.resize(bgr, (480, 360), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image

        pil_img = Image.fromarray(rgb)
        with self._lock, torch.inference_mode():
            inp = self._processor(images=pil_img, return_tensors="pt")
            inp = {
                k: (v.to(self.device, dtype=self._dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inp.items()
            }
            pred = self._model(**inp).predicted_depth
            if self.device.type == "mps":
                torch.mps.synchronize()
            depth_np = pred.squeeze(0).float().cpu().numpy()

        h_d, w_d = depth_np.shape
        total_ms = (time.perf_counter() - t0) * 1000.0
        res = compute_traversability_from_metric_depth(
            depth_np,
            fx=self.fx_norm * w_d,
            fy=self.fy_norm * h_d,
            cx=self.cx_norm * w_d,
            cy=self.cy_norm * h_d,
            cam_height_m=float(cam_height_m),
            pitch_deg=float(pitch_deg),
            latency_ms=total_ms,
            source="depth_anything_v2",
            auto_calibrate_floor_scale=True,
        )
        self.requests_served += 1
        self.last_ms = round(total_ms, 1)
        return res


class Metric3DLocalizer:
    """Hierarchical 6-DoF visual localizer: DINOv2 retrieval -> DISK+LightGlue -> OpenCV PnP-RANSAC."""

    def __init__(self, map_dir: Path, *, device: torch.device | None = None) -> None:
        self.map_dir = Path(map_dir)
        self.device = device or pick_device()
        self._lock = threading.Lock()

        meta_path = self.map_dir / "vloc_meta.json"
        idx_path = self.map_dir / "vloc_index.npz"
        map_path = self.map_dir / "room_3d_map.json"
        if not (meta_path.is_file() and idx_path.is_file()):
            raise FileNotFoundError(f"Missing vloc_meta.json / vloc_index.npz in {self.map_dir}")

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.room_map_json: str = map_path.read_text(encoding="utf-8") if map_path.is_file() else "{}"
        self.work_w = int(self.meta.get("work_w", WORK_W))
        self.work_h = int(self.meta.get("work_h", WORK_H))
        cam = self.meta["camera"]
        self.K = np.array(
            [
                [float(cam["fx"]), 0.0, float(cam["cx"])],
                [0.0, float(cam["fy"]), float(cam["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.dist_coeffs = np.array([float(cam.get("k1", 0.0)), 0.0, 0.0, 0.0], dtype=np.float64)
        self.keyframes: list[dict[str, Any]] = list(self.meta.get("keyframes") or [])

        npz = np.load(idx_path)
        self.dino_db = npz["dinov2_descs"].astype(np.float32)  # [M, 384]
        self.kp_xy = npz["kp_xy"].astype(np.float32)           # [N, 2]
        self.kp_desc = npz["kp_desc"].astype(np.float32)       # [N, 128]
        self.kp_xyz = npz["kp_xyz"].astype(np.float32)         # [N, 3]
        self.kf_offsets = npz["kf_offsets"].astype(np.int32)   # [M+1]

        # Pre-upload per-keyframe DISK descriptors & LAFs onto MPS/CUDA for zero-copy LightGlue matching!
        self._kf_descs_dev: list[torch.Tensor] = []
        self._kf_lafs_dev: list[torch.Tensor] = []
        self._kf_xyz_np: list[np.ndarray] = []
        for i in range(len(self.keyframes)):
            a, b = int(self.kf_offsets[i]), int(self.kf_offsets[i + 1])
            d_t = torch.from_numpy(self.kp_desc[a:b]).to(self.device)
            xy_t = torch.from_numpy(self.kp_xy[a:b]).to(self.device)
            self._kf_descs_dev.append(d_t)
            self._kf_lafs_dev.append(KF.laf_from_center_scale_ori(xy_t[None]))
            self._kf_xyz_np.append(self.kp_xyz[a:b])

        t0 = time.perf_counter()
        self.dino = DINOv2GlobalEncoder(self.device)
        self.disk = KF.DISK.from_pretrained("depth").to(self.device).eval()
        self.lg = KF.LightGlueMatcher("disk").to(self.device).eval()
        self._warmup()
        logger.info(
            "Metric3DLocalizer ready on %s in %.2fs (%d keyframes, %d 3D pts)",
            self.device,
            time.perf_counter() - t0,
            len(self.keyframes),
            int(self.meta.get("num_3d_points", 0)),
        )

    @torch.inference_mode()
    def _warmup(self) -> None:
        dummy = np.zeros((self.work_h, self.work_w, 3), dtype=np.uint8)
        dummy[100:350, 150:450] = 180
        self.dino.encode_rgb_batch([dummy])
        t_im = torch.from_numpy(dummy).permute(2, 0, 1).float().div_(255.0)[None].to(self.device)
        f = self.disk(t_im, n=256, window_size=5, score_threshold=0.005, pad_if_not_divisible=True)[0]
        if len(f.keypoints) >= 4 and self._kf_descs_dev:
            lafs_q = KF.laf_from_center_scale_ori(f.keypoints[None])
            self.lg(f.descriptors, self._kf_descs_dev[0], lafs_q, self._kf_lafs_dev[0])
        if self.device.type == "mps":
            torch.mps.synchronize()

    def localize_jpeg(
        self,
        jpeg_bytes: bytes,
        *,
        top_k: int = 5,
        max_kpts: int = 768,
        min_inliers: int = 16,
        max_reproj_err_px: float = 4.0,
    ) -> dict[str, Any]:
        """Estimate metric 6-DoF pose `(x_m, y_m, z_m, yaw_deg, pitch_deg, roll_deg)` from a single RGB JPEG."""
        t0 = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"ok": False, "localized": False, "reason": "invalid_jpeg", "latency_ms": 0.0}
        bgr640 = cv2.resize(bgr, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)
        rgb640 = cv2.cvtColor(bgr640, cv2.COLOR_BGR2RGB)

        with self._lock, torch.inference_mode():
            # Stage 1: DINOv2 global place retrieval
            t_dino = time.perf_counter()
            q_dino = self.dino.encode_rgb_batch([rgb640])[0]
            sims = self.dino_db @ q_dino
            top_idxs = np.argsort(-sims)[: max(1, min(int(top_k), len(self.keyframes)))]
            dino_ms = (time.perf_counter() - t_dino) * 1000.0

            best_dino_sim = float(sims[int(top_idxs[0])])
            if best_dino_sim < 0.25:
                return {
                    "ok": True,
                    "localized": False,
                    "reason": "scene_unrecognized_by_dinov2",
                    "best_dino_sim": round(best_dino_sim, 3),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

            # Stage 2: DISK local keypoint extraction
            t_disk = time.perf_counter()
            t_im = torch.from_numpy(rgb640).permute(2, 0, 1).float().div_(255.0)[None].to(self.device)
            q_feat = self.disk(t_im, n=int(max_kpts), window_size=5, score_threshold=0.008, pad_if_not_divisible=True)[0]
            q_kp_dev = q_feat.keypoints.detach()
            q_desc_dev = q_feat.descriptors.detach()
            q_lafs_dev = KF.laf_from_center_scale_ori(q_kp_dev[None])
            q_kp_np = q_kp_dev.cpu().numpy().astype(np.float64)
            disk_ms = (time.perf_counter() - t_disk) * 1000.0

            if len(q_kp_np) < 16:
                return {
                    "ok": True,
                    "localized": False,
                    "reason": "too_few_features",
                    "num_kpts": len(q_kp_np),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

            # Stage 3: LightGlue matching against top-K 3D database keyframes
            t_lg = time.perf_counter()
            best_corr_per_qkp: dict[int, tuple[float, np.ndarray, str]] = {}
            top_kf_info: list[dict[str, Any]] = []
            for rank, kf_i in enumerate(top_idxs):
                kfi = int(kf_i)
                d_sim = float(sims[kfi])
                if rank > 0 and d_sim < 0.30:
                    break
                dists, idxs = self.lg(q_desc_dev, self._kf_descs_dev[kfi], q_lafs_dev, self._kf_lafs_dev[kfi])
                n_m = len(idxs)
                top_kf_info.append(
                    {
                        "name": self.keyframes[kfi]["name"],
                        "room": self.keyframes[kfi]["room"],
                        "dino_sim": round(d_sim, 3),
                        "matches": n_m,
                    }
                )
                if n_m > 0:
                    m_np = idxs.cpu().numpy()
                    dist_np = dists.cpu().numpy().ravel()
                    xyz_db = self._kf_xyz_np[kfi]
                    rm_lbl = self.keyframes[kfi]["room"]
                    for qi, di, score_d in zip(m_np[:, 0], m_np[:, 1], dist_np):
                        qi_int = int(qi)
                        # Lower distance = stronger match in LightGlueMatcher
                        prev = best_corr_per_qkp.get(qi_int)
                        if prev is None or float(score_d) < prev[0]:
                            best_corr_per_qkp[qi_int] = (float(score_d), xyz_db[int(di)], rm_lbl)
                # Fast early exit once we already have abundant geometric correspondences!
                if rank >= 1 and len(best_corr_per_qkp) >= 110:
                    break
            if self.device.type == "mps":
                torch.mps.synchronize()
            lg_ms = (time.perf_counter() - t_lg) * 1000.0

        total_corrs = len(best_corr_per_qkp)
        if total_corrs < max(10, int(min_inliers)):
            return {
                "ok": True,
                "localized": False,
                "reason": "insufficient_2d3d_matches",
                "total_corrs": total_corrs,
                "best_dino_sim": round(best_dino_sim, 3),
                "top_keyframes": top_kf_info,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Stage 4: OpenCV solvePnPRansac + Iterative LM Refinement
        t_pnp = time.perf_counter()
        q_indices = list(best_corr_per_qkp.keys())
        pts2d = np.array([q_kp_np[qi] for qi in q_indices], dtype=np.float64)
        pts3d = np.array([best_corr_per_qkp[qi][1] for qi in q_indices], dtype=np.float64)
        room_votes = [best_corr_per_qkp[qi][2] for qi in q_indices]

        ok_pnp, rvec, tvec, inliers_idx = cv2.solvePnPRansac(
            pts3d,
            pts2d,
            self.K,
            self.dist_coeffs,
            iterationsCount=400,
            reprojectionError=4.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok_pnp or inliers_idx is None or len(inliers_idx) < int(min_inliers):
            return {
                "ok": True,
                "localized": False,
                "reason": "pnp_ransac_rejected",
                "inliers": int(len(inliers_idx)) if inliers_idx is not None else 0,
                "total_corrs": total_corrs,
                "best_dino_sim": round(best_dino_sim, 3),
                "top_keyframes": top_kf_info,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        inl = inliers_idx.ravel()
        # Refine pose using only geometric inliers (Levenberg-Marquardt)
        ok_ref, rvec_ref, tvec_ref = cv2.solvePnP(
            pts3d[inl],
            pts2d[inl],
            self.K,
            self.dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok_ref:
            rvec, tvec = rvec_ref, tvec_ref

        # Reprojection error on inliers
        proj, _ = cv2.projectPoints(pts3d[inl], rvec, tvec, self.K, self.dist_coeffs)
        errs = np.linalg.norm(proj.reshape(-1, 2) - pts2d[inl], axis=1)
        med_err = float(np.median(errs))
        n_inliers = int(len(inl))
        inlier_ratio = n_inliers / max(1, total_corrs)

        R_cw, _ = cv2.Rodrigues(rvec)
        t_cw = tvec.reshape(3)
        C_world = -(R_cw.T @ t_cw)
        x_m, y_m, z_m = float(C_world[0]), float(C_world[1]), float(C_world[2])
        yaw_deg, pitch_deg, roll_deg = _extract_yaw_pitch_roll_from_R_cw(R_cw)
        pnp_ms = (time.perf_counter() - t_pnp) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Physical sanity gates: reject impossible poses (ceiling/underground or huge reproj error)
        if med_err > float(max_reproj_err_px) or not (-0.30 <= z_m <= 1.05):
            return {
                "ok": True,
                "localized": False,
                "reason": "physical_or_reproj_sanity_rejected",
                "inliers": n_inliers,
                "reproj_err_px": round(med_err, 2),
                "z_m": round(z_m, 3),
                "total_corrs": total_corrs,
                "latency_ms": round(total_ms, 1),
            }

        # Majority room label among geometric inliers
        rm_counts: dict[str, int] = {}
        for idx_i in inl:
            rm_l = room_votes[int(idx_i)]
            rm_counts[rm_l] = rm_counts.get(rm_l, 0) + 1
        best_room = max(rm_counts.items(), key=lambda kv: kv[1])[0] if rm_counts else "living room"

        # Calibrated confidence from geometric inliers + reprojection accuracy
        conf = min(
            0.99,
            max(
                0.25,
                0.55 * min(1.0, n_inliers / 65.0)
                + 0.30 * max(0.0, 1.0 - (med_err / 4.5))
                + 0.15 * min(1.0, inlier_ratio / 0.55),
            ),
        )

        # Return up to 48 inlier 3D world points so the 3D Room UI can highlight live locked features!
        inl_pts = pts3d[inl]
        if len(inl_pts) > 48:
            sub = np.linspace(0, len(inl_pts) - 1, 48, dtype=int)
            inl_pts = inl_pts[sub]

        return {
            "ok": True,
            "localized": True,
            "room": best_room,
            "x_m": round(x_m, 3),
            "y_m": round(y_m, 3),
            "z_m": round(z_m, 3),
            "yaw_deg": round(yaw_deg, 1),
            "pitch_deg": round(pitch_deg, 1),
            "roll_deg": round(roll_deg, 1),
            "inliers": n_inliers,
            "total_corrs": total_corrs,
            "inlier_ratio": round(inlier_ratio, 3),
            "reproj_err_px": round(med_err, 2),
            "best_dino_sim": round(best_dino_sim, 3),
            "confidence": round(conf, 3),
            "matched_3d_xyz": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in inl_pts],
            "top_keyframes": top_kf_info,
            "timing_ms": {
                "dino": round(dino_ms, 1),
                "disk": round(disk_ms, 1),
                "lightglue": round(lg_ms, 1),
                "pnp": round(pnp_ms, 1),
                "total": round(total_ms, 1),
            },
            "latency_ms": round(total_ms, 1),
        }


def _same_height(a: Any, b: Any) -> bool:
    """A height given in both the query and a JSON body counts once only if both are the same number."""
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def create_vloc_app(map_dir: Path, *, enable_depth: bool = True) -> FastAPI:
    loc = Metric3DLocalizer(map_dir)
    depth_est = (
        MetricDepthTraversability(
            camera_K=loc.K,
            work_w=loc.work_w,
            work_h=loc.work_h,
            device=loc.device,
        )
        if enable_depth
        else None
    )
    app = FastAPI(title="Beni Local 6-DoF VLoc & 2.5D Depth Server", version="2.0.0")
    depth_contract = DepthContractMonitor()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "device": str(loc.device),
            "coordinate_frame": loc.meta.get("coordinate_frame"),
            "num_keyframes": len(loc.keyframes),
            "num_3d_points": loc.meta.get("num_3d_points", 0),
            "room_dimensions_m": loc.meta.get("room_dimensions_m"),
            "bounds_min_m": loc.meta.get("bounds_min_m"),
            "bounds_max_m": loc.meta.get("bounds_max_m"),
            "depth_loaded": bool(depth_est is not None and depth_est.loaded),
            "depth_model": depth_est.model_id if depth_est is not None else "",
            "depth_requests_served": depth_est.requests_served if depth_est is not None else 0,
            "depth_last_ms": depth_est.last_ms if depth_est is not None else 0.0,
            **depth_contract.health_fields(),
        }

    @app.get("/v1/vloc/map")
    async def get_map() -> Response:
        return Response(content=loc.room_map_json, media_type="application/json")

    @app.post("/v1/vloc/localize")
    async def localize(request: Request, top_k: int = 5, min_inliers: int = 16) -> dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            body = await request.json()
            b64 = str(body.get("image_b64") or "")
            jpg = base64.b64decode(b64) if b64 else b""
            top_k = int(body.get("top_k", top_k))
            min_inliers = int(body.get("min_inliers", min_inliers))
        else:
            jpg = await request.body()
        if not jpg:
            return {"ok": False, "localized": False, "reason": "empty_image"}
        import asyncio
        return await asyncio.to_thread(loc.localize_jpeg, jpg, top_k=top_k, min_inliers=min_inliers)

    @app.post("/v1/depth/traversability")
    async def depth_traversability(
        request: Request,
        cam_height_m: float | None = None,
        pitch_deg: float = 0.0,
        contract: str | None = None,
    ) -> dict[str, Any]:
        # `contract` is optional: legacy requests keep the 0.24 m default height when they name none, but are
        # counted, logged at most once a minute and reported in /health. `check_depth_request` refuses, before
        # inference: an unsupported version, contract 1 without a height, and any supplied height (legacy too)
        # that is not finite and inside CAM_HEIGHT_RANGE_M.
        ctype = (request.headers.get("content-type") or "").lower()
        if depth_est is None or not depth_est.loaded:
            # Count from the JSON body too, as the loaded path does. Parsing is best effort and only feeds the
            # counters: the reply is the same as before, even for a malformed body.
            height_given = cam_height_m is not None
            if "application/json" in ctype:
                with contextlib.suppress(Exception):
                    body = await request.json()
                    if isinstance(body, dict):
                        contract = body.get("contract", contract)
                        height_given = height_given or "cam_height_m" in body
            depth_contract.note(contract=contract, height_given=height_given)
            return {"ok": False, "reason": "depth_estimator_unavailable"}
        refused = ""
        if "application/json" in ctype:
            body = await request.json()
            b64 = str(body.get("image_b64") or "")
            jpg = base64.b64decode(b64) if b64 else b""
            # The body may repeat the query's contract but never override it: an explicit null, or a version that
            # differs from the query's, is refused (`resolve_request_contract`), never read as legacy.
            query_contract = contract
            contract, refused = resolve_request_contract(query_contract, body)
            if refused:
                contract = query_contract if parse_contract(query_contract) is not None else body.get("contract")
            elif "cam_height_m" in body:
                if body["cam_height_m"] is None:
                    refused = "invalid_cam_height_m"  # an explicit null is no height, never the legacy default
                elif parse_contract(contract) is not None and cam_height_m is not None and not _same_height(
                    cam_height_m, body["cam_height_m"]
                ):
                    refused = "conflicting_cam_height_m"
                else:
                    cam_height_m = body["cam_height_m"]  # legacy or not, range-checked by check_depth_request
            pitch_deg = float(body.get("pitch_deg", pitch_deg))
        else:
            jpg = await request.body()
        depth_contract.note(contract=contract, height_given=cam_height_m is not None)
        if refused:
            return {"ok": False, "reason": refused, "supported_contracts": [DEPTH_CONTRACT_VERSION]}
        height_m, refused = check_depth_request(contract, cam_height_m)
        if height_m is None:
            return {"ok": False, "reason": refused, "supported_contracts": [DEPTH_CONTRACT_VERSION]}
        if not jpg:
            return {"ok": False, "reason": "empty_image"}
        import asyncio
        res = await asyncio.to_thread(
            depth_est.analyze_jpeg,
            jpg,
            cam_height_m=height_m,
            pitch_deg=pitch_deg,
        )
        if parse_contract(contract) is not None and isinstance(res, dict) and res.get("ok") is True:
            res = {**res, "contract": DEPTH_CONTRACT_VERSION}
        return res

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Run Beni 6-DoF Visual Localization Server")
    ap.add_argument("--map-dir", type=Path, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8488)
    args = ap.parse_args()
    app = create_vloc_app(args.map_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
