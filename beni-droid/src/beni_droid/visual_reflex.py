"""Real-time FPV camera visual reflex: cupboard/barrier guard, stall detection & visual yaw odometry.

Physical Beni (LZ110) firmware currently reports `obstacle_cm == 0` and `yaw_deg == 0.0` over Zenoh,
so ultrasonic and VIO-only guards cannot detect cupboards, walls, or rug-lip stalls.
This pure Pillow + NumPy module runs in ~3-5 ms per frame on Beni's 60 fps FPV camera to provide:
  1. `analyze_clearance(jpeg)` — detects close flat barriers (cupboards, walls, furniture fronts)
     and scores left vs right open floor to choose the cleanest escape turn.
  2. `estimate_motion(prev_gray, curr_gray)` — sub-pixel 1D phase-correlation horizontal shift
     (`yaw_delta_deg`) plus frame change energy (`flow_score`) to track true rotation and detect
     physical stalls (wedged against cupboards OR rear legs caught on a carpet lip).
  3. `VisualReflexTracker` — stateful per-maneuver tracker combining clearance + visual yaw + stall timer.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_FRAME_SIZE = (120, 90)
# Calibrated from physical LZ110 COLMAP intrinsics (f=478.22 px at 960x720 -> 2*atan(480/478.22) = 90.2 deg)
DEFAULT_HFOV_DEG = 90.2


def decode_gray(jpeg_bytes: bytes | None, size: tuple[int, int] = DEFAULT_FRAME_SIZE) -> np.ndarray | None:
    """Decode JPEG bytes into a small float32 grayscale array `(H, W)` in `[0, 255]`."""
    if not jpeg_bytes:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            gray = img.convert("L").resize(size, Image.Resampling.BILINEAR)
            return np.asarray(gray, dtype=np.float32)
    except Exception:
        return None


@dataclass
class VisualMotion:
    """Frame-to-frame visual odometry and motion energy."""

    dx_px: float = 0.0
    yaw_delta_deg: float = 0.0  # +CCW (turned left -> scene shifts right), -CW (turned right -> scene shifts left)
    flow_score: float = 0.0
    confidence: float = 0.0
    stalled_frame: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "dx_px": round(self.dx_px, 2),
            "yaw_delta_deg": round(self.yaw_delta_deg, 2),
            "flow_score": round(self.flow_score, 2),
            "confidence": round(self.confidence, 3),
            "stalled_frame": self.stalled_frame,
        }


@dataclass
class ClearanceEstimate:
    """Forward visual barrier risk & left/right open-space scores."""

    blocked_front: bool = False
    front_risk: float = 0.0  # 0.0 (wide open) .. 1.0 (nose against cupboard/wall)
    left_open_score: float = 0.5
    right_open_score: float = 0.5
    recommended_escape_dir: str = "left"
    reason: str = "clear"
    center_luma: float = 128.0
    center_texture: float = 30.0
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocked_front": self.blocked_front,
            "front_risk": round(self.front_risk, 3),
            "left_open_score": round(self.left_open_score, 3),
            "right_open_score": round(self.right_open_score, 3),
            "recommended_escape_dir": self.recommended_escape_dir,
            "reason": self.reason,
            "center_luma": round(self.center_luma, 1),
            "center_texture": round(self.center_texture, 1),
            "valid": self.valid,
        }


def estimate_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    *,
    hfov_deg: float = DEFAULT_HFOV_DEG,
) -> VisualMotion:
    """Estimate horizontal camera shift (`yaw_delta_deg`) and motion magnitude between two gray frames."""
    if prev_gray is None or curr_gray is None or prev_gray.shape != curr_gray.shape:
        return VisualMotion()
    h, w = prev_gray.shape
    if h < 20 or w < 30:
        return VisualMotion()

    # Focus on mid-horizon band (rows 18%..78%) for stable horizontal yaw correlation
    y0 = int(h * 0.18)
    y1 = int(h * 0.78)
    a = prev_gray[y0:y1, :]
    b = curr_gray[y0:y1, :]

    # Frame difference energy (robust to minor auto-exposure drift by zero-meaning)
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    flow_score = float(np.mean(np.abs(b0 - a0)))

    # 1D column signature combining luminance + vertical edge profile (very crisp for rooms/furniture)
    sig_a = np.mean(a0, axis=0) + 0.5 * np.mean(np.abs(np.diff(a0, axis=0)), axis=0)
    sig_b = np.mean(b0, axis=0) + 0.5 * np.mean(np.abs(np.diff(b0, axis=0)), axis=0)
    sig_a = sig_a - float(np.mean(sig_a))
    sig_b = sig_b - float(np.mean(sig_b))

    norm_a = float(np.linalg.norm(sig_a))
    norm_b = float(np.linalg.norm(sig_b))
    if norm_a < 1e-3 or norm_b < 1e-3:
        return VisualMotion(flow_score=flow_score, confidence=0.0, stalled_frame=flow_score < 2.2)

    # Search lag in [-max_lag, +max_lag] where positive lag means `curr` shifted RIGHT relative to `prev`
    # (i.e. robot turned LEFT / CCW -> +yaw_delta_deg).
    max_lag = min(30, w // 4)
    best_lag = 0
    best_corr = -1.0
    corrs: list[float] = []
    lags = list(range(-max_lag, max_lag + 1))
    for lag in lags:
        if lag >= 0:
            va = sig_a[: w - lag]
            vb = sig_b[lag:]
        else:
            va = sig_a[-lag:]
            vb = sig_b[: w + lag]
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        c = float(np.dot(va, vb) / denom) if denom > 1e-6 else 0.0
        corrs.append(c)
        if c > best_corr:
            best_corr = c
            best_lag = lag

    # Parabolic sub-pixel refinement around best_lag
    best_idx = best_lag + max_lag
    dx_px = float(best_lag)
    if 0 < best_idx < len(corrs) - 1:
        y_m, y_0, y_p = corrs[best_idx - 1], corrs[best_idx], corrs[best_idx + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if abs(denom) > 1e-6:
            delta = max(-0.5, min(0.5, 0.5 * (y_m - y_p) / denom))
            dx_px += delta

    yaw_delta_deg = (dx_px / float(w)) * hfov_deg
    confidence = max(0.0, min(1.0, best_corr))
    # Reject saturated / near-clipping shifts (>= 21 deg) or weak correlation (< 0.50) so EKF yaw is never corrupted!
    invalid_flow = abs(yaw_delta_deg) >= 21.0 or confidence < 0.50
    if invalid_flow:
        yaw_delta_deg = 0.0
        confidence = 0.0
    # Consider a frame stalled if both pixel shift AND overall scene flow are tiny
    stalled_frame = (not invalid_flow) and abs(dx_px) < 0.75 and flow_score < 2.4
    return VisualMotion(
        dx_px=dx_px,
        yaw_delta_deg=yaw_delta_deg if confidence >= 0.35 else 0.0,
        flow_score=flow_score,
        confidence=confidence,
        stalled_frame=stalled_frame,
    )


def _zone_openness(roi: np.ndarray) -> tuple[float, float, float]:
    """Return `(open_score, texture_std, edge_density)` for a grayscale ROI."""
    if roi.size < 16:
        return 0.5, 25.0, 0.1
    luma = float(np.mean(roi))
    std = float(np.std(roi))
    gx = np.abs(np.diff(roi, axis=1))
    gy = np.abs(np.diff(roi, axis=0))
    edge_density = float(np.mean(gx > 12.0) * 0.5 + np.mean(gy > 12.0) * 0.5)
    # Open living-room views have richer spatial structure (furniture edges, floor lines, depth)
    # and moderate brightness; nose-to-cupboard views are flat/low-variance or pitch-dark recesses.
    struct_score = min(1.0, (std / 36.0) * 0.55 + (edge_density / 0.22) * 0.45)
    bright_factor = 1.0 if luma >= 32.0 else max(0.15, luma / 32.0)
    return round(max(0.0, min(1.0, struct_score * bright_factor)), 3), std, edge_density


def analyze_clearance(jpeg_bytes: bytes | None) -> ClearanceEstimate:
    """Analyze a single FPV frame for close front barriers (cupboards/walls) and escape side."""
    gray = decode_gray(jpeg_bytes)
    if gray is None:
        return ClearanceEstimate(
            blocked_front=True,
            front_risk=1.0,
            reason="missing or corrupt camera frame",
            valid=False,
        )
    return analyze_clearance_gray(gray)


def analyze_clearance_gray(gray: np.ndarray) -> ClearanceEstimate:
    """Analyze a `(H, W)` grayscale frame for close front barriers and left/right openness."""
    h, w = gray.shape
    if h < 20 or w < 30:
        return ClearanceEstimate()

    # Center forward barrier ROI (middle 44% width, rows 24%..88%)
    y0, y1 = int(h * 0.24), int(h * 0.88)
    cx0, cx1 = int(w * 0.28), int(w * 0.72)
    center = gray[y0:y1, cx0:cx1]
    left = gray[y0:y1, int(w * 0.02) : int(w * 0.34)]
    right = gray[y0:y1, int(w * 0.66) : int(w * 0.98)]

    center_open, c_std, c_edges = _zone_openness(center)
    left_open, _, _ = _zone_openness(left)
    right_open, _, _ = _zone_openness(right)
    c_luma = float(np.mean(center))
    frame_luma = float(np.mean(gray))

    # Also check very bottom center (floor immediately ahead of front paws)
    floor_roi = gray[int(h * 0.68) : int(h * 0.96), cx0:cx1]
    _, f_std, f_edges = _zone_openness(floor_roi)

    # Risk cues for nose-to-cupboard / close flat wall / dark cabinet recess:
    risk = 0.0
    reasons: list[str] = []

    # Cue 1: Flat uniform close surface filling the center view (cupboard door / fridge / wall)
    if c_std < 13.5 and c_edges < 0.065:
        flat_score = min(1.0, (13.5 - c_std) / 9.5 * 0.65 + (0.065 - c_edges) / 0.055 * 0.35)
        risk = max(risk, 0.52 + 0.46 * flat_score)
        reasons.append("flat close barrier")

    # Cue 2: Very dark shadow / wedged under cupboard overhang (while rest of frame isn't pitch black)
    if c_luma < 24.0 and (frame_luma > 34.0 or c_std < 12.0):
        dark_score = min(1.0, (24.0 - c_luma) / 18.0)
        risk = max(risk, 0.58 + 0.38 * dark_score)
        reasons.append("dark close enclosure")

    # Cue 3: Floor immediately ahead has zero texture/edges AND center openness is very low
    if f_std < 9.5 and f_edges < 0.04 and center_open < 0.25:
        risk = max(risk, 0.72)
        reasons.append("no visible floor ahead")

    # Cue 4: Close textured vertical wood-grain cabinet/cupboard door filling center view
    # (strong vertical grain/seams gx >> gy with near-zero horizontal edges & uniform vertical brightness)
    c_gx = float(np.mean(np.abs(np.diff(center, axis=1))))
    c_gy = float(np.mean(np.abs(np.diff(center, axis=0))))
    top_mean = float(np.mean(center[: max(2, center.shape[0] // 2), :]))
    bot_mean = float(np.mean(center[center.shape[0] // 2 :, :]))
    if c_gx > max(4.0, c_gy * 4.5) and c_gy < 1.2 and abs(top_mean - bot_mean) < 8.0 and c_std < 38.0:
        risk = max(risk, 0.78)
        reasons.append("close vertical cabinet/wood panel")

    # Moderate caution if center is much less open than sides
    side_max = max(left_open, right_open)
    if center_open < 0.22 and side_max > center_open + 0.22:
        risk = max(risk, 0.68)
        reasons.append("blocked center, open side")

    risk = max(0.0, min(1.0, risk))
    blocked = risk >= 0.68
    escape_dir = "left" if left_open >= right_open else "right"
    reason = ", ".join(reasons) if reasons else "clear"

    return ClearanceEstimate(
        blocked_front=blocked,
        front_risk=risk,
        left_open_score=left_open,
        right_open_score=right_open,
        recommended_escape_dir=escape_dir,
        reason=reason,
        center_luma=c_luma,
        center_texture=c_std,
    )


def _column_profile(gray: np.ndarray) -> np.ndarray:
    """Vertical-bobbing-invariant 1D horizontal scene signature over the mid-horizon band."""
    h, _ = gray.shape
    band = gray[int(h * 0.16) : int(h * 0.80), :]
    b0 = band - float(np.mean(band))
    sig = np.mean(b0, axis=0) + 0.45 * np.mean(np.abs(np.diff(b0, axis=0)), axis=0)
    return (sig - float(np.mean(sig))).astype(np.float32)


def _net_scene_progress(anchor_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float]:
    """Measure bobbing-immune net horizontal shift (`abs_dx_px`) and profile divergence (`diff_score`).

    Trotting in place against a cupboard or carpet lip bounces the camera vertically every step,
    inflating frame-to-frame pixel diff. Comparing 1D horizontal profiles over a ~0.55s window
    cancels vertical bobbing and reliably exposes zero net translation / zero zoom expansion!
    """
    sig_a = _column_profile(anchor_gray)
    sig_b = _column_profile(curr_gray)
    na = float(np.linalg.norm(sig_a))
    nb = float(np.linalg.norm(sig_b))
    if na < 1e-3 or nb < 1e-3:
        return 0.0, 0.0

    # Normalize to unit scale so auto-exposure flicker doesn't look like motion
    ua = sig_a / na
    ub = sig_b / nb
    w = len(ua)
    max_lag = min(24, w // 5)
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.dot(ua[: w - lag], ub[lag:]))
        else:
            c = float(np.dot(ua[-lag:], ub[: w + lag]))
        if c > best_corr:
            best_corr = c
            best_lag = lag
    # Profile divergence: 0.0 = identical scene (no zoom/expansion/parallax), >0.25 = real forward/backward travel
    divergence = max(0.0, 1.0 - best_corr)
    return float(abs(best_lag)), divergence


class VisualReflexTracker:
    """Stateful helper tracking visual yaw, bobbing-immune stall duration, and clearance."""

    def __init__(self, *, hfov_deg: float = DEFAULT_HFOV_DEG) -> None:
        self.hfov_deg = hfov_deg
        self._prev_gray: np.ndarray | None = None
        self._prev_ts: float = 0.0
        self._anchor_gray: np.ndarray | None = None
        self._anchor_ts: float = 0.0
        self.accumulated_yaw_deg: float = 0.0
        self.stalled_s: float = 0.0
        self.last_motion: VisualMotion = VisualMotion()
        self.last_clearance: ClearanceEstimate = ClearanceEstimate()

    def reset(self, jpeg_bytes: bytes | None = None) -> None:
        gray = decode_gray(jpeg_bytes)
        now = time.monotonic()
        self._prev_gray = gray
        self._prev_ts = now
        self._anchor_gray = gray
        self._anchor_ts = now
        self.accumulated_yaw_deg = 0.0
        self.stalled_s = 0.0
        self.last_motion = VisualMotion()
        if gray is not None:
            self.last_clearance = analyze_clearance_gray(gray)
        else:
            self.last_clearance = ClearanceEstimate()

    def update(self, jpeg_bytes: bytes | None, *, commanding_motion: bool = True) -> tuple[VisualMotion, ClearanceEstimate]:
        """Process a new FPV frame, updating visual yaw, bobbing-immune stall timer, and clearance."""
        now = time.monotonic()
        curr = decode_gray(jpeg_bytes)
        if curr is None:
            # Fail-SAFE: never treat missing/corrupt frames as clear during active motion!
            invalid = ClearanceEstimate(
                blocked_front=bool(commanding_motion),
                front_risk=1.0 if commanding_motion else 0.0,
                reason="missing or corrupt camera frame",
                valid=False,
            )
            self.last_clearance = invalid
            return VisualMotion(stalled_frame=bool(commanding_motion)), invalid

        clearance = analyze_clearance_gray(curr)
        self.last_clearance = clearance

        if self._prev_gray is None:
            self._prev_gray = curr
            self._prev_ts = now
            self._anchor_gray = curr
            self._anchor_ts = now
            return self.last_motion, clearance

        dt = max(0.01, min(0.5, now - self._prev_ts))
        motion = estimate_motion(self._prev_gray, curr, hfov_deg=self.hfov_deg)
        self.last_motion = motion
        self.accumulated_yaw_deg += motion.yaw_delta_deg

        # Long-window bobbing-immune stall check (catches trotting in place against cupboards/carpet lip!)
        long_stalled = False
        if self._anchor_gray is not None:
            anchor_age = now - self._anchor_ts
            abs_dx, div = _net_scene_progress(self._anchor_gray, curr)
            if abs_dx >= 2.0 or div >= 0.14:
                # Real net travel or turn occurred -> advance anchor
                self._anchor_gray = curr
                self._anchor_ts = now
            elif anchor_age >= 0.35:
                long_stalled = True

        if commanding_motion and (motion.stalled_frame or long_stalled):
            self.stalled_s += dt
        else:
            self.stalled_s = max(0.0, self.stalled_s - dt * 1.8)

        self._prev_gray = curr
        self._prev_ts = now
        return motion, clearance
