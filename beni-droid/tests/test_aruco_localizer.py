"""End-to-end synthetic-camera OpenCV tests for `ArucoLocalizer` + `PoseEKF` fusion & auto-mapping."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from beni_droid.aruco_localizer import (
    ArucoLocalizer,
    camera_intrinsics_for_size,
    camera_pose_to_se3,
    se3_to_camera_pose,
    tag_object_points,
    tag_pose_from_wall,
)
from beni_droid.pose_ekf import PoseEKF


def _render_tags_jpeg(
    *,
    cam_x: float,
    cam_y: float,
    cam_yaw_deg: float,
    cam_z: float = 0.24,
    tags: list[dict],
    width: int = 960,
    height: int = 720,
) -> bytes:
    """Render physically accurate perspective-warped DICT_4X4_50 ArUco tags onto a 960x720 frame."""
    canvas = np.full((height, width, 3), 232, dtype=np.uint8)
    K, dist = camera_intrinsics_for_size(width, height)
    R_wc, t_wc = camera_pose_to_se3(cam_x, cam_y, cam_yaw_deg, z_m=cam_z, pitch_deg=0.0)
    R_cw = R_wc.T
    t_cw = -R_cw @ t_wc
    rvec_cw, _ = cv2.Rodrigues(R_cw)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    for tg in tags:
        tid = int(tg["id"])
        size_m = float(tg["size_m"])
        R_wt, t_wt = tag_pose_from_wall(
            float(tg["x_m"]),
            float(tg["y_m"]),
            float(tg.get("z_m", 0.22)),
            float(tg["normal_yaw_deg"]),
        )
        # Render tag with 1-bit white quiet border (8x8 cells total for 4x4+1 border + 1 quiet)
        marker_px = 240
        quiet = 40
        marker = cv2.aruco.generateImageMarker(aruco_dict, tid, marker_px)
        padded = np.full((marker_px + 2 * quiet, marker_px + 2 * quiet), 255, dtype=np.uint8)
        padded[quiet : quiet + marker_px, quiet : quiet + marker_px] = marker
        padded_bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

        # Map the exact black marker square corners (accounting for pixel centers at i + 0.5)
        marker_t = tag_object_points(size_m)
        marker_w = (R_wt @ marker_t.T).T + t_wt[None, :]
        proj, _ = cv2.projectPoints(marker_w, rvec_cw, t_cw, K, dist)
        dst_pts = proj.reshape(4, 2).astype(np.float32)

        q0 = float(quiet) - 0.5
        q1 = float(quiet + marker_px) - 0.5
        src_pts = np.array([[q0, q0], [q1, q0], [q1, q1], [q0, q1]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(padded_bgr, H, (width, height), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(
            np.full((padded.shape[0], padded.shape[1]), 255, dtype=np.uint8),
            H,
            (width, height),
            flags=cv2.INTER_NEAREST,
        )
        canvas[mask > 128] = warped[mask > 128]

    ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return enc.tobytes()


def test_se3_camera_roundtrip() -> None:
    for yaw in (-175.0, -90.0, 0.0, 42.5, 135.0, 179.0):
        R_wc, t_wc = camera_pose_to_se3(1.23, -0.45, yaw, z_m=0.26, pitch_deg=5.0)
        assert abs(np.linalg.det(R_wc) - 1.0) < 1e-9
        pose = se3_to_camera_pose(R_wc, t_wc)
        assert math.isclose(pose["x_m"], 1.23, abs_tol=1e-6)
        assert math.isclose(pose["y_m"], -0.45, abs_tol=1e-6)
        assert math.isclose(pose["z_m"], 0.26, abs_tol=1e-6)
        assert abs(((pose["yaw_deg"] - yaw + 180.0) % 360.0) - 180.0) < 1e-5
        assert pose["up_z"] > 0.99


def test_catalog_has_all_18_printed_tags(tmp_path: Path) -> None:
    loc = ArucoLocalizer(map_path=tmp_path / "aruco_tags.json")
    assert loc.available
    assert loc.dictionary_name == "DICT_4X4_50"
    assert len(loc.catalog) >= 18
    assert loc.catalog[0]["size_m"] == pytest.approx(0.080)
    assert loc.catalog[1]["size_m"] == pytest.approx(0.060)
    assert loc.catalog[4]["size_m"] == pytest.approx(0.040)
    assert loc.catalog[5]["size_m"] == pytest.approx(0.040)
    assert loc.catalog[14]["size_m"] == pytest.approx(0.025)


def test_single_tag_6dof_localization_and_ekf_disambiguation(tmp_path: Path) -> None:
    loc = ArucoLocalizer(map_path=tmp_path / "aruco_tags.json")
    # Mount Tag ID 1 (60 mm) on wall at (1.20, 0.50, 0.22) facing South-West (-150 deg)
    loc.register_manual_tag(1, x_m=1.20, y_m=0.50, z_m=0.22, normal_yaw_deg=-150.0, room="living room")

    # Camera at (0.45, 0.12, 0.24) facing +28 deg (nearly head-on to tag!)
    jpg = _render_tags_jpeg(
        cam_x=0.45,
        cam_y=0.12,
        cam_yaw_deg=28.0,
        cam_z=0.24,
        tags=[{"id": 1, "size_m": 0.060, "x_m": 1.20, "y_m": 0.50, "z_m": 0.22, "normal_yaw_deg": -150.0}],
    )
    prior = {"initialized": True, "x_m": 0.48, "y_m": 0.15, "yaw_deg": 24.0, "sigma_yaw_deg": 12.0}
    res = loc.process_frame(jpg, ekf_prior=prior, allow_automap=False)
    assert res["localized"] is True
    assert res["tag_ids"] == [1]
    assert res["room"] == "living room"
    assert abs(res["x_m"] - 0.45) < 0.035
    assert abs(res["y_m"] - 0.12) < 0.035
    assert abs(res["z_m"] - 0.24) < 0.030
    assert abs(((res["yaw_deg"] - 28.0 + 180.0) % 360.0) - 180.0) < 2.5


def test_multitag_dock_pair_sqpnp_sub_cm(tmp_path: Path) -> None:
    loc = ArucoLocalizer(map_path=tmp_path / "aruco_tags.json")
    # Dock pair: ID 4 (left) & ID 5 (right), 40 mm each, mounted 10 cm apart on East wall facing West (180 deg)
    loc.register_manual_tag(4, x_m=1.00, y_m=0.05, z_m=0.20, normal_yaw_deg=180.0, room="living room")
    loc.register_manual_tag(5, x_m=1.00, y_m=-0.05, z_m=0.20, normal_yaw_deg=180.0, room="living room")

    jpg = _render_tags_jpeg(
        cam_x=0.52,
        cam_y=0.01,
        cam_yaw_deg=-2.5,
        cam_z=0.22,
        tags=[
            {"id": 4, "size_m": 0.040, "x_m": 1.00, "y_m": 0.05, "z_m": 0.20, "normal_yaw_deg": 180.0},
            {"id": 5, "size_m": 0.040, "x_m": 1.00, "y_m": -0.05, "z_m": 0.20, "normal_yaw_deg": 180.0},
        ],
    )
    # No EKF prior at all — multi-tag SQPNP should still solve unambiguously to sub-cm!
    res = loc.process_frame(jpg, ekf_prior=None, allow_automap=False)
    assert res["localized"] is True
    assert res["source"] == "aruco_multi_6dof"
    assert sorted(res["tag_ids"]) == [4, 5]
    assert abs(res["x_m"] - 0.52) < 0.012
    assert abs(res["y_m"] - 0.01) < 0.012
    assert abs(((res["yaw_deg"] - (-2.5) + 180.0) % 360.0) - 180.0) < 1.2


def test_zero_measure_automap_and_hallway_tag_chaining(tmp_path: Path) -> None:
    map_file = tmp_path / "aruco_tags.json"
    loc = ArucoLocalizer(map_path=map_file)

    # Step 1: Beni sees unmapped Tag ID 6 (40 mm) at hallway mouth while VLoc-locked at (-1.50, 1.10, yaw=120)
    tag6 = {"id": 6, "size_m": 0.040, "x_m": -1.80, "y_m": 1.62, "z_m": 0.22, "normal_yaw_deg": -60.0}
    jpg1 = _render_tags_jpeg(cam_x=-1.50, cam_y=1.10, cam_yaw_deg=120.0, cam_z=0.24, tags=[tag6])
    vloc_prior = {
        "initialized": True,
        "x_m": -1.50,
        "y_m": 1.10,
        "z_m": 0.24,
        "yaw_deg": 120.0,
        "pitch_deg": 0.0,
        "sigma_xy_m": 0.06,
        "sigma_yaw_deg": 3.0,
    }
    res1 = loc.process_frame(jpg1, ekf_prior=vloc_prior, room="main hallway", allow_automap=True)
    assert res1["localized"] is False
    assert res1["automapped_ids"] == [6]
    assert map_file.is_file()

    # Reload from disk to verify persistence + annotated proof JPEG capture!
    loc2 = ArucoLocalizer(map_path=map_file)
    assert 6 in loc2.mapped_tags
    m6 = loc2.mapped_tags[6]
    assert abs(m6["x_m"] - (-1.80)) < 0.03
    assert abs(m6["y_m"] - 1.62) < 0.03
    assert m6["room"] == "main hallway"
    assert m6["capture_path"] and Path(m6["capture_path"]).is_file()

    # Step 2: Move to a pose seeing BOTH mapped Tag 6 AND unmapped Bedroom-corridor Tag 7 (60 mm) -> chain-map!
    tag7 = {"id": 7, "size_m": 0.060, "x_m": -2.15, "y_m": 1.48, "z_m": 0.22, "normal_yaw_deg": -45.0}
    jpg2 = _render_tags_jpeg(cam_x=-1.48, cam_y=0.95, cam_yaw_deg=130.0, cam_z=0.24, tags=[tag6, tag7])
    res2 = loc2.process_frame(jpg2, ekf_prior=vloc_prior, room="main hallway", allow_automap=True)
    assert res2["localized"] is True
    assert res2["tag_ids"] == [6]
    assert res2["automapped_ids"] == [7]
    assert 7 in loc2.mapped_tags

    # Step 3: Now deep down hallway seeing ONLY Tag 7 (zero VLoc!) -> localizes cleanly!
    jpg3 = _render_tags_jpeg(cam_x=-1.60, cam_y=0.98, cam_yaw_deg=135.0, cam_z=0.24, tags=[tag7])
    ekf_drifted = {"initialized": True, "x_m": -1.75, "y_m": 1.05, "yaw_deg": 125.0, "sigma_yaw_deg": 18.0}
    res3 = loc2.process_frame(jpg3, ekf_prior=ekf_drifted, room="main hallway", allow_automap=False)
    assert res3["localized"] is True
    assert res3["tag_ids"] == [7]
    assert abs(res3["x_m"] - (-1.60)) < 0.08
    assert abs(res3["y_m"] - 0.98) < 0.08


def test_pose_ekf_update_aruco_fusion_and_stationary_gate() -> None:
    ekf = PoseEKF()
    r0 = ekf.update_aruco(x_m=1.0, y_m=2.0, yaw_deg=90.0, sigma_xy_m=0.03, sigma_yaw_deg=2.0)
    assert r0["accepted"] is True
    assert ekf.initialized
    assert ekf.last_source == "aruco_6dof"

    # Small consistent moving refinement fuses cleanly
    ekf.predict(ds_m=0.2, dyaw_deg=0.0, is_stationary=False)
    r1 = ekf.update_aruco(x_m=1.01, y_m=2.19, yaw_deg=91.0, sigma_xy_m=0.025, sigma_yaw_deg=1.8, is_stationary=False)
    assert r1["accepted"] is True
    assert ekf.last_source == "ekf_aruco_6dof"
    assert abs(ekf.y_m - 2.19) < 0.03

    # Stationary large jump requires 2 agreeing frames (anti-teleport + kidnap recovery)
    r2 = ekf.update_aruco(x_m=-2.0, y_m=0.5, yaw_deg=-90.0, is_stationary=True)
    assert r2["accepted"] is False
    assert r2["reason"] == "aruco_stationary_jump_awaiting_confirmation"
    r3 = ekf.update_aruco(x_m=-2.02, y_m=0.51, yaw_deg=-89.0, is_stationary=True)
    assert r3["accepted"] is True
    assert r3["reason"] == "aruco_confirmed_stationary_reanchor"
    assert abs(ekf.x_m - (-2.02)) < 0.03
