"""Motion-Gated SE(2) Extended Kalman Filter (`PoseEKF`) for drift-free, teleport-free 3D room tracking.

Solves two core robotics localization bugs:
  1. **Zero Stationary Teleports**: When wheel odometry (`Δsession_odom_m == 0`), velocity (`~0`), and
     optical flow indicate the robot is stationary (and not picked up), process noise `Q = 0` and
     single-frame outlier jumps (>0.45 m) are gated out unless 2 consecutive geometrically verified
     high-inlier 6-DoF PnP fixes agree on a new location (kidnapping recovery).
  2. **Single Right-Handed Metric Coordinate Frame**:
       - `+X` = East (right on top-down map)
       - `+Y` = North (up on top-down map)
       - `+Z` = Up (height above floor)
       - `yaw_deg = atan2(vy, vx)` CCW positive (`0° = East`, `+90° = North`, turning left = `+deg`).
"""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Any

import numpy as np


# First VLoc anchor of an uninitialized EKF: one strong fix (same bar as the stationary re-anchor gate) or two
# agreeing weak ones from different camera frames. While uninitialized the app retries VLoc about every 6 s standing
# still (1.5 s moving), so the stationary window allows a few failed attempts between the two agreeing fixes.
INIT_STRONG_MIN_INLIERS = 26
INIT_STRONG_MAX_ERR_PX = 2.8
INIT_CONSENSUS_WINDOW_STATIONARY_S = 30.0
INIT_CONSENSUS_WINDOW_MOVING_S = 10.0
INIT_CONSENSUS_MAX_DIST_M = 0.30
INIT_CONSENSUS_MAX_YAW_DEG = 20.0


def _wrap_rad(rad: float) -> float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


class PoseEKF:
    """Right-handed SE(2) Extended Kalman Filter fusing wheel/visual odometry with 6-DoF PnP measurements."""

    def __init__(self) -> None:
        self.initialized: bool = False
        self.x: np.ndarray = np.zeros(3, dtype=np.float64)  # [x_m, y_m, yaw_rad]
        self.z_m: float = 0.24
        self.P: np.ndarray = np.diag([4.0, 4.0, (math.pi) ** 2])
        self.last_update_ts: float = 0.0
        self.last_pnp_ts: float = 0.0
        self.last_pnp_inliers: int = 0
        self.last_pnp_err_px: float = 0.0
        self.last_source: str = "uninitialized"
        self.rejected_jumps: int = 0
        self.accepted_pnp: int = 0
        self.generation: int = 0

        # Two-frame consensus buffers for stationary kidnapping & moving yaw recovery
        self._kidnap_candidate: tuple[float, float, float, float] | None = None  # (x, y, yaw_rad, ts)
        self._moving_consensus_cand: tuple[float, float, float, float] | None = None
        # First weak VLoc fix waiting for a second, agreeing one before it may anchor an uninitialized EKF
        self._init_candidate: tuple[float, float, float, float, str | None] | None = None  # (x, y, yaw_rad, mono_ts, frame_id)
        # Pure cumulative odometry history (NEVER jumps on VLoc updates -> zero feedback runaway!):
        # entries are (mono_ts, odom_x, odom_y, odom_yaw_rad)
        self._odom_x: float = 0.0
        self._odom_y: float = 0.0
        self._odom_yaw: float = 0.0
        self._odom_history: deque[tuple[float, float, float, float]] = deque(maxlen=200)

    def _record_odom_history(self, mono_ts: float | None = None) -> None:
        mt = time.monotonic() if mono_ts is None else float(mono_ts)
        self._odom_history.append((mt, self._odom_x, self._odom_y, self._odom_yaw))

    def _odom_at(self, mono_ts: float) -> tuple[float, float, float] | None:
        """Return interpolated pure cumulative odometry `(ox, oy, oyaw)` at `mono_ts`."""
        if not self._odom_history:
            return None
        hist = self._odom_history
        if mono_ts <= hist[0][0]:
            return hist[0][1], hist[0][2], hist[0][3]
        if mono_ts >= hist[-1][0]:
            return hist[-1][1], hist[-1][2], hist[-1][3]
        for i in range(len(hist) - 1, 0, -1):
            t1, x1, y1, th1 = hist[i]
            t0, x0, y0, th0 = hist[i - 1]
            if t0 <= mono_ts <= t1:
                dt = max(1e-6, t1 - t0)
                a = (mono_ts - t0) / dt
                dx = x0 + a * (x1 - x0)
                dy = y0 + a * (y1 - y0)
                dth = th0 + a * (th1 - th0)
                return dx, dy, dth
        return hist[-1][1], hist[-1][2], hist[-1][3]

    def compensate_latency(
        self,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        capture_ts_mono: float,
    ) -> tuple[float, float, float]:
        """Propagate a pose measured at `capture_ts_mono` forward to `now` using PURE odometry delta."""
        if not self.initialized or not self._odom_history:
            return float(x_m), float(y_m), float(yaw_deg)
        past = self._odom_at(float(capture_ts_mono))
        if past is None:
            return float(x_m), float(y_m), float(yaw_deg)
        px, py, pth = past
        nx, ny, nth = self._odom_x, self._odom_y, self._odom_yaw
        dx_o = nx - px
        dy_o = ny - py
        c_p, s_p = math.cos(pth), math.sin(pth)
        dx_b = dx_o * c_p + dy_o * s_p
        dy_b = -dx_o * s_p + dy_o * c_p
        dyaw = _wrap_rad(nth - pth)

        meas_th = _wrap_rad(math.radians(float(yaw_deg)))
        c_m, s_m = math.cos(meas_th), math.sin(meas_th)
        comp_x = float(x_m) + dx_b * c_m - dy_b * s_m
        comp_y = float(y_m) + dx_b * s_m + dy_b * c_m
        comp_yaw = math.degrees(_wrap_rad(meas_th + dyaw))
        return comp_x, comp_y, comp_yaw

    def inflate_yaw_for_dropped_flow(self, sigma_deg: float = 8.0) -> None:
        """Inflate yaw covariance when a visual-flow frame is saturated/invalid under an active turn command."""
        if not self.initialized:
            return
        sig_rad = math.radians(max(1.0, float(sigma_deg)))
        self.P[2, 2] = min(math.pi ** 2, float(self.P[2, 2]) + sig_rad * sig_rad)

    @property
    def x_m(self) -> float:
        return float(self.x[0])

    @property
    def y_m(self) -> float:
        return float(self.x[1])

    @property
    def yaw_deg(self) -> float:
        return _wrap_deg(math.degrees(float(self.x[2])))

    @property
    def sigma_xy_m(self) -> float:
        return float(math.sqrt(max(1e-6, 0.5 * (self.P[0, 0] + self.P[1, 1]))))

    @property
    def sigma_yaw_deg(self) -> float:
        return float(math.degrees(math.sqrt(max(1e-6, self.P[2, 2]))))

    @property
    def confidence(self) -> float:
        if not self.initialized:
            return 0.0
        # 0.05m sigma -> ~0.95 confidence; 0.50m sigma -> ~0.55; >1.5m -> ~0.20
        c_xy = math.exp(-self.sigma_xy_m / 0.75)
        c_yaw = math.exp(-self.sigma_yaw_deg / 45.0)
        return round(min(0.99, max(0.05, 0.70 * c_xy + 0.30 * c_yaw)), 3)

    def reset_pose(
        self,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        *,
        z_m: float = 0.24,
        sigma_xy_m: float = 0.12,
        sigma_yaw_deg: float = 5.0,
        source: str = "pnp_6dof",
    ) -> None:
        self.x = np.array([float(x_m), float(y_m), _wrap_rad(math.radians(float(yaw_deg)))], dtype=np.float64)
        self.z_m = float(z_m)
        s_xy = max(0.03, float(sigma_xy_m))
        s_yaw = math.radians(max(1.0, float(sigma_yaw_deg)))
        self.P = np.diag([s_xy * s_xy, s_xy * s_xy, s_yaw * s_yaw])
        self.initialized = True
        self.last_update_ts = time.time()
        self.last_source = source
        self._kidnap_candidate = None
        self._moving_consensus_cand = None
        self._init_candidate = None
        if not self._odom_history:
            self._record_odom_history()

    def invalidate(self, reason: str = "invalidated") -> None:
        """Invalidate EKF pose lock (e.g., on disconnect, reconnect, or pickup) so a fresh 6-DoF fix is required."""
        self.generation += 1
        self.initialized = False
        self.P = np.diag([6.0, 6.0, (math.pi) ** 2])
        self.last_source = reason
        self._kidnap_candidate = None
        self._moving_consensus_cand = None
        self._init_candidate = None
        self._odom_history.clear()

    def inflate_for_pickup(self) -> None:
        """Called when IMU tilt/carry interlock detects Beni was picked up — require fresh 6-DoF re-anchoring on setdown."""
        self.invalidate("pickup_invalidated")

    def predict(
        self,
        *,
        ds_m: float = 0.0,
        strafe_m: float = 0.0,
        dyaw_deg: float = 0.0,
        is_stationary: bool = False,
        now_mono: float | None = None,
    ) -> None:
        """SE(2) odometry prediction step. Strictly locks state (`Q = 0`) when robot is stationary."""
        if not self.initialized:
            return
        if is_stationary or (abs(ds_m) < 1e-4 and abs(strafe_m) < 1e-4 and abs(dyaw_deg) < 0.05):
            # Physical stationary invariant: zero drift, zero covariance inflation!
            self._record_odom_history(now_mono)
            return

        dyaw = math.radians(float(dyaw_deg))
        # Advance pure odometry frame first (completely decoupled from VLoc corrections!)
        oy_mid = self._odom_yaw + 0.5 * dyaw
        self._odom_x += ds_m * math.cos(oy_mid) - strafe_m * math.sin(oy_mid)
        self._odom_y += ds_m * math.sin(oy_mid) + strafe_m * math.cos(oy_mid)
        self._odom_yaw += dyaw
        self._record_odom_history(now_mono)

        yaw_mid = float(self.x[2]) + 0.5 * dyaw
        c = math.cos(yaw_mid)
        s = math.sin(yaw_mid)
        dx_w = ds_m * c - strafe_m * s
        dy_w = ds_m * s + strafe_m * c

        self.x[0] += dx_w
        self.x[1] += dy_w
        self.x[2] = _wrap_rad(float(self.x[2]) + dyaw)

        # Jacobian F = d(f)/d(x)
        F = np.array(
            [
                [1.0, 0.0, -dy_w],
                [0.0, 1.0, dx_w],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = math.hypot(ds_m, strafe_m)
        # Linear variance accumulation (step-size invariant!): ~0.20 m sigma per 1 m, ~20 deg sigma per 90 deg turn
        q_xy = (0.20 ** 2) * dist + (0.04 ** 2) * abs(dyaw) + 1e-5
        q_yaw = (math.radians(20.0) ** 2) * (abs(dyaw) / (math.pi / 2.0)) + (math.radians(8.0) ** 2) * dist + 1e-5
        Q = np.diag([q_xy, q_xy, q_yaw])
        self.P = F @ self.P @ F.T + Q
        self.last_update_ts = time.time()
        self.last_source = "ekf_odom"

    def update_pnp(
        self,
        *,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        z_m: float = 0.24,
        inliers: int = 30,
        reproj_err_px: float = 2.0,
        is_stationary: bool = False,
        force: bool = False,
        capture_ts_mono: float | None = None,
        frame_id: str | None = None,
    ) -> dict[str, Any]:
        """Fuse a geometrically verified 6-DoF PnP-RANSAC pose with latency compensation, Mahalanobis & 2-frame consensus gating.

        `frame_id` identifies the camera frame the fix came from, so a resubmitted frame can't confirm itself.
        """
        now = time.time()
        if inliers < 16 or reproj_err_px > 4.0 or not (-0.30 <= z_m <= 1.05):
            self.rejected_jumps += 1
            return {"accepted": False, "reason": "pnp_quality_gate"}

        if capture_ts_mono is not None and self.initialized and not force:
            x_m, y_m, yaw_deg = self.compensate_latency(x_m, y_m, yaw_deg, capture_ts_mono)

        meas_yaw = _wrap_rad(math.radians(float(yaw_deg)))
        # Measurement standard deviations scaled by inlier count & reprojection error
        sigma_xy = max(0.04, min(0.30, 0.05 + 0.04 * (reproj_err_px / 2.0) + 1.8 / max(12.0, float(inliers))))
        sigma_yaw = math.radians(max(1.8, min(14.0, 2.0 + 1.4 * reproj_err_px + 55.0 / max(12.0, float(inliers)))))

        if not self.initialized and not force:
            # First anchor: a single weak fix (e.g. 20 inliers in a room the keyframe map doesn't cover) must not
            # become the pose; the EKF would then reject every later correction as a jump. Accept one strong fix,
            # or two weak fixes from different frames that agree. Until then the pose stays uninitialized
            # (dead-reckoned, confidence 0).
            strong = inliers >= INIT_STRONG_MIN_INLIERS and reproj_err_px <= INIT_STRONG_MAX_ERR_PX
            reason = "initial_anchor"
            if not strong:
                cand = self._init_candidate
                now_mono = time.monotonic()
                # Without frame identity a resubmitted frame could confirm itself, so it can never confirm.
                same_frame = cand is not None and (frame_id is None or frame_id == cand[4])
                window_s = INIT_CONSENSUS_WINDOW_STATIONARY_S if is_stationary else INIT_CONSENSUS_WINDOW_MOVING_S
                agrees = (
                    cand is not None
                    and not same_frame
                    and cand[4] is not None
                    and 0.0 <= (now_mono - cand[3]) <= window_s
                    and math.hypot(x_m - cand[0], y_m - cand[1]) <= INIT_CONSENSUS_MAX_DIST_M
                    and abs(math.degrees(_wrap_rad(meas_yaw - cand[2]))) <= INIT_CONSENSUS_MAX_YAW_DEG
                )
                if not agrees:
                    if not same_frame:
                        self._init_candidate = (float(x_m), float(y_m), meas_yaw, now_mono, frame_id)
                    self.rejected_jumps += 1
                    return {
                        "accepted": False,
                        "reason": "initial_anchor_awaiting_confirmation",
                        "inliers": int(inliers),
                        "reproj_err_px": round(float(reproj_err_px), 2),
                    }
                reason = "initial_consensus_anchor"
            self.reset_pose(
                x_m,
                y_m,
                yaw_deg,
                z_m=z_m,
                sigma_xy_m=sigma_xy,
                sigma_yaw_deg=math.degrees(sigma_yaw),
                source="pnp_6dof",
            )
            self.last_pnp_ts = now
            self.last_pnp_inliers = int(inliers)
            self.last_pnp_err_px = float(reproj_err_px)
            self.accepted_pnp += 1
            return {"accepted": True, "reason": reason, "jump_m": 0.0}

        if force:
            self.reset_pose(
                x_m,
                y_m,
                yaw_deg,
                z_m=z_m,
                sigma_xy_m=sigma_xy,
                sigma_yaw_deg=math.degrees(sigma_yaw),
                source="pnp_6dof",
            )
            self.last_pnp_ts = now
            self.last_pnp_inliers = int(inliers)
            self.last_pnp_err_px = float(reproj_err_px)
            self.accepted_pnp += 1
            return {"accepted": True, "reason": "forced_anchor", "jump_m": 0.0}

        # Innovation vector nu = z - x
        nu = np.array(
            [
                float(x_m) - float(self.x[0]),
                float(y_m) - float(self.x[1]),
                _wrap_rad(meas_yaw - float(self.x[2])),
            ],
            dtype=np.float64,
        )
        jump_m = float(math.hypot(nu[0], nu[1]))
        jump_yaw_deg = abs(math.degrees(float(nu[2])))

        # Stationary Anti-Teleport Gate:
        # If Beni hasn't moved a millimeter on wheel odom / flow, NEVER jump >0.45 m on a single frame!
        # Require 2 consecutive high-inlier PnP fixes agreeing within 0.25 m (handles silent kidnapping cleanly!).
        if is_stationary and (jump_m > 0.45 or jump_yaw_deg > 35.0):
            if inliers >= 26 and reproj_err_px <= 2.8:
                cand = self._kidnap_candidate
                if (
                    cand is not None
                    and (now - cand[3]) <= 20.0
                    and math.hypot(x_m - cand[0], y_m - cand[1]) <= 0.28
                    and abs(math.degrees(_wrap_rad(meas_yaw - cand[2]))) <= 20.0
                ):
                    # Confirmed silent kidnapping by 2 independent geometric PnP frames -> re-anchor!
                    self.reset_pose(
                        x_m,
                        y_m,
                        yaw_deg,
                        z_m=z_m,
                        sigma_xy_m=sigma_xy,
                        sigma_yaw_deg=math.degrees(sigma_yaw),
                        source="pnp_6dof_reloc",
                    )
                    self.last_pnp_ts = now
                    self.last_pnp_inliers = int(inliers)
                    self.last_pnp_err_px = float(reproj_err_px)
                    self.accepted_pnp += 1
                    return {"accepted": True, "reason": "confirmed_stationary_reanchor", "jump_m": round(jump_m, 2)}
                self._kidnap_candidate = (float(x_m), float(y_m), meas_yaw, now)
                self.rejected_jumps += 1
                return {
                    "accepted": False,
                    "reason": "stationary_jump_awaiting_confirmation",
                    "jump_m": round(jump_m, 2),
                    "jump_yaw_deg": round(jump_yaw_deg, 1),
                }
            self.rejected_jumps += 1
            return {
                "accepted": False,
                "reason": "stationary_outlier_rejected",
                "jump_m": round(jump_m, 2),
                "jump_yaw_deg": round(jump_yaw_deg, 1),
            }

        self._kidnap_candidate = None

        # Standard Mahalanobis innovation gate (H = I_3)
        R = np.diag([sigma_xy * sigma_xy, sigma_xy * sigma_xy, sigma_yaw * sigma_yaw])
        S = self.P + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
        maha_sq = float(nu.T @ S_inv @ nu)

        # Chi-squared 3-DoF threshold (~16.3 = 99.9%); allow strong high-inlier fixes while moving
        strong_moving_pnp = (not is_stationary) and (
            (inliers >= 40 and reproj_err_px <= 2.4) or (inliers >= 65 and reproj_err_px <= 3.1)
        )
        if maha_sq > 18.0 and not strong_moving_pnp:
            # 2-frame consensus recovery (moving OR stationary):
            # If EKF yaw drifted (e.g., failed stand twist, turn slip, or stale tag) and two consecutive solid
            # PnP fixes agree within 0.30 m and 20 deg, re-anchor cleanly instead of rejecting VLoc forever!
            cons_window_s = 90.0 if is_stationary else 10.0
            cons_min_inliers = 35 if is_stationary else 30
            if inliers >= cons_min_inliers and reproj_err_px <= 3.0:
                mc = self._moving_consensus_cand
                if (
                    mc is not None
                    and (now - mc[3]) <= cons_window_s
                    and math.hypot(x_m - mc[0], y_m - mc[1]) <= 0.30
                    and abs(math.degrees(_wrap_rad(meas_yaw - mc[2]))) <= 20.0
                ):
                    self.reset_pose(
                        x_m,
                        y_m,
                        yaw_deg,
                        z_m=z_m,
                        sigma_xy_m=sigma_xy,
                        sigma_yaw_deg=math.degrees(sigma_yaw),
                        source="pnp_6dof_consensus",
                    )
                    self.last_pnp_ts = now
                    self.last_pnp_inliers = int(inliers)
                    self.last_pnp_err_px = float(reproj_err_px)
                    self.accepted_pnp += 1
                    return {
                        "accepted": True,
                        "reason": "stationary_consensus_reanchor" if is_stationary else "moving_consensus_reanchor",
                        "jump_m": round(jump_m, 2),
                        "jump_yaw_deg": round(jump_yaw_deg, 1),
                        "maha_sq": round(maha_sq, 2),
                    }
                self._moving_consensus_cand = (float(x_m), float(y_m), meas_yaw, now)
            self.rejected_jumps += 1
            return {
                "accepted": False,
                "reason": "mahalanobis_outlier_rejected",
                "maha_sq": round(maha_sq, 2),
                "jump_m": round(jump_m, 2),
                "jump_yaw_deg": round(jump_yaw_deg, 1),
            }

        self._moving_consensus_cand = None

        # If Beni is actively moving and wheel/carpet slip caused odometry to lag behind a rock-solid
        # high-inlier 6-DoF PnP fix, inflate prior covariance P so Kalman gain trusts the geometric fix immediately!
        if strong_moving_pnp and maha_sq > 12.0:
            self.P = self.P + np.diag([1.2, 1.2, math.radians(55.0) ** 2])
            S = self.P + R
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                S_inv = np.linalg.pinv(S)

        # Joseph-form Kalman Update (numerically stable, preserves PSD covariance)
        K = self.P @ S_inv
        self.x = self.x + K @ nu
        self.x[2] = _wrap_rad(float(self.x[2]))
        I_KH = np.eye(3, dtype=np.float64) - K
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.z_m = 0.7 * self.z_m + 0.3 * float(z_m)
        self.last_update_ts = now
        self.last_pnp_ts = now
        self.last_pnp_inliers = int(inliers)
        self.last_pnp_err_px = float(reproj_err_px)
        self.last_source = "ekf_pnp_6dof"
        self.accepted_pnp += 1
        return {
            "accepted": True,
            "reason": "ekf_fused",
            "jump_m": round(jump_m, 3),
            "jump_yaw_deg": round(jump_yaw_deg, 1),
            "maha_sq": round(maha_sq, 2),
        }

    def update_aruco(
        self,
        *,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        z_m: float = 0.24,
        sigma_xy_m: float = 0.04,
        sigma_yaw_deg: float = 3.0,
        num_tags: int = 1,
        reproj_err_px: float = 1.0,
        is_stationary: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Fuse a local CPU 6-DoF ArUco tag fix with tight metric covariance & anti-teleport gating."""
        now = time.time()
        if reproj_err_px > 4.5 or not (-0.30 <= z_m <= 1.05):
            self.rejected_jumps += 1
            return {"accepted": False, "reason": "aruco_quality_gate"}

        meas_yaw = _wrap_rad(math.radians(float(yaw_deg)))
        sigma_xy = max(0.012, min(0.25, float(sigma_xy_m)))
        sigma_yaw = math.radians(max(0.8, min(14.0, float(sigma_yaw_deg))))

        if not self.initialized or force:
            self.reset_pose(
                x_m,
                y_m,
                yaw_deg,
                z_m=z_m,
                sigma_xy_m=sigma_xy,
                sigma_yaw_deg=math.degrees(sigma_yaw),
                source="aruco_6dof",
            )
            self.last_pnp_ts = now
            self.last_pnp_inliers = int(max(4, num_tags * 4))
            self.last_pnp_err_px = float(reproj_err_px)
            self.accepted_pnp += 1
            return {"accepted": True, "reason": "aruco_initial_anchor", "jump_m": 0.0}

        nu = np.array(
            [
                float(x_m) - float(self.x[0]),
                float(y_m) - float(self.x[1]),
                _wrap_rad(meas_yaw - float(self.x[2])),
            ],
            dtype=np.float64,
        )
        jump_m = float(math.hypot(nu[0], nu[1]))
        jump_yaw_deg = abs(math.degrees(float(nu[2])))

        # Stationary Anti-Teleport Gate (require 2 consecutive agreeing tag fixes for large stationary jumps)
        if is_stationary and (jump_m > 0.45 or jump_yaw_deg > 35.0):
            cand = self._kidnap_candidate
            if (
                cand is not None
                and (now - cand[3]) <= 15.0
                and math.hypot(x_m - cand[0], y_m - cand[1]) <= 0.25
                and abs(math.degrees(_wrap_rad(meas_yaw - cand[2]))) <= 18.0
            ):
                self.reset_pose(
                    x_m,
                    y_m,
                    yaw_deg,
                    z_m=z_m,
                    sigma_xy_m=sigma_xy,
                    sigma_yaw_deg=math.degrees(sigma_yaw),
                    source="aruco_6dof_reloc",
                )
                self.last_pnp_ts = now
                self.last_pnp_inliers = int(max(4, num_tags * 4))
                self.last_pnp_err_px = float(reproj_err_px)
                self.accepted_pnp += 1
                return {"accepted": True, "reason": "aruco_confirmed_stationary_reanchor", "jump_m": round(jump_m, 2)}
            self._kidnap_candidate = (float(x_m), float(y_m), meas_yaw, now)
            self.rejected_jumps += 1
            return {
                "accepted": False,
                "reason": "aruco_stationary_jump_awaiting_confirmation",
                "jump_m": round(jump_m, 2),
                "jump_yaw_deg": round(jump_yaw_deg, 1),
            }

        self._kidnap_candidate = None
        R = np.diag([sigma_xy * sigma_xy, sigma_xy * sigma_xy, sigma_yaw * sigma_yaw])
        S = self.P + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
        maha_sq = float(nu.T @ S_inv @ nu)

        # Multi-tag overrides drift cleanly; single-tag moving fix MUST agree within 28 deg of active EKF yaw
        # so oblique planar IPPE mirror flips can never yaw-fight with VLoc!
        strong_moving_tag = (not is_stationary) and (
            num_tags >= 2 or (sigma_xy <= 0.06 and reproj_err_px <= 2.2 and jump_yaw_deg <= 28.0)
        )
        if num_tags == 1 and jump_yaw_deg > 28.0 and (now - self.last_pnp_ts) <= 5.0:
            self.rejected_jumps += 1
            return {
                "accepted": False,
                "reason": "aruco_single_tag_yaw_conflict",
                "jump_yaw_deg": round(jump_yaw_deg, 1),
                "jump_m": round(jump_m, 2),
            }
        if maha_sq > 24.0 and not strong_moving_tag:
            self.rejected_jumps += 1
            return {
                "accepted": False,
                "reason": "aruco_mahalanobis_rejected",
                "maha_sq": round(maha_sq, 2),
                "jump_m": round(jump_m, 2),
            }

        if strong_moving_tag and maha_sq > 14.0:
            self.P = self.P + np.diag([1.2, 1.2, math.radians(55.0) ** 2])
            S = self.P + R
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                S_inv = np.linalg.pinv(S)

        K = self.P @ S_inv
        self.x = self.x + K @ nu
        self.x[2] = _wrap_rad(float(self.x[2]))
        I_KH = np.eye(3, dtype=np.float64) - K
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.z_m = 0.7 * self.z_m + 0.3 * float(z_m)
        self.last_update_ts = now
        self.last_pnp_ts = now
        self.last_pnp_inliers = int(max(4, num_tags * 4))
        self.last_pnp_err_px = float(reproj_err_px)
        self.last_source = "ekf_aruco_6dof"
        self.accepted_pnp += 1
        return {
            "accepted": True,
            "reason": "ekf_aruco_fused",
            "jump_m": round(jump_m, 3),
            "maha_sq": round(maha_sq, 2),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "initialized": self.initialized,
            "x_m": round(self.x_m, 3),
            "y_m": round(self.y_m, 3),
            "z_m": round(self.z_m, 3),
            "yaw_deg": round(self.yaw_deg, 1),
            "sigma_xy_m": round(self.sigma_xy_m, 3),
            "sigma_yaw_deg": round(self.sigma_yaw_deg, 1),
            "confidence": self.confidence,
            "source": self.last_source,
            "last_pnp_inliers": self.last_pnp_inliers,
            "last_pnp_err_px": round(self.last_pnp_err_px, 2),
            "accepted_pnp": self.accepted_pnp,
            "rejected_jumps": self.rejected_jumps,
        }
