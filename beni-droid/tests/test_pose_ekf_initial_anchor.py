"""The first VLoc fix may only anchor an uninitialized EKF when it is strong, or confirmed by a second agreeing fix.

Live case, 2026-12-01: after an app restart Beni stood in the main hallway, which the keyframe map doesn't cover.
A single weak fix ("dining nook", 20 inliers, 2.12 px) became the anchor, and every later correction was then
rejected as a jump.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from beni_droid import pose_ekf
from beni_droid.pose_ekf import PoseEKF


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Drives both wall and monotonic time (the consensus window uses monotonic)."""
    now = [1_000.0]
    monkeypatch.setattr(pose_ekf.time, "time", lambda: now[0])
    monkeypatch.setattr(pose_ekf.time, "monotonic", lambda: now[0])
    return now


def test_single_weak_first_fix_does_not_anchor(clock: list[float]) -> None:
    ekf = PoseEKF()
    res = ekf.update_pnp(x_m=1.50, y_m=-0.10, yaw_deg=176.6, z_m=0.30, inliers=20, reproj_err_px=2.12, is_stationary=True)
    assert res["accepted"] is False
    assert res["reason"] == "initial_anchor_awaiting_confirmation"
    assert ekf.initialized is False
    assert ekf.confidence == 0.0


def test_strong_first_fix_anchors(clock: list[float]) -> None:
    ekf = PoseEKF()
    res = ekf.update_pnp(x_m=1.0, y_m=2.0, yaw_deg=45.0, inliers=26, reproj_err_px=2.8, is_stationary=True)
    assert res == {"accepted": True, "reason": "initial_anchor", "jump_m": 0.0}
    assert ekf.initialized is True
    assert ekf.x_m == pytest.approx(1.0)
    assert ekf.yaw_deg == pytest.approx(45.0)


@pytest.mark.parametrize("inliers,err", [(25, 1.0), (60, 2.9)])
def test_just_below_strong_bar_needs_confirmation(clock: list[float], inliers: int, err: float) -> None:
    ekf = PoseEKF()
    res = ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=inliers, reproj_err_px=err)
    assert res["accepted"] is False
    assert ekf.initialized is False


def test_two_agreeing_weak_fixes_anchor_on_the_second(clock: list[float]) -> None:
    ekf = PoseEKF()
    assert ekf.update_pnp(x_m=1.50, y_m=-0.10, yaw_deg=176.6, inliers=20, reproj_err_px=2.1, is_stationary=True, frame_id="f1")["accepted"] is False
    clock[0] += 6.0  # next VLoc retry while standing still and uninitialized
    res = ekf.update_pnp(x_m=1.62, y_m=-0.02, yaw_deg=-170.0, inliers=19, reproj_err_px=2.5, is_stationary=True, frame_id="f2")
    assert res["accepted"] is True
    assert res["reason"] == "initial_consensus_anchor"
    assert ekf.initialized is True
    assert ekf.x_m == pytest.approx(1.62)
    assert ekf.yaw_deg == pytest.approx(-170.0)  # 176.6 -> -170.0 is 13.4 deg across the wrap


def test_disagreeing_weak_fixes_never_anchor_and_latest_becomes_candidate(clock: list[float]) -> None:
    ekf = PoseEKF()
    ekf.update_pnp(x_m=1.50, y_m=-0.10, yaw_deg=176.6, inliers=20, reproj_err_px=2.1, is_stationary=True, frame_id="f1")
    clock[0] += 6.0
    far = ekf.update_pnp(x_m=-2.0, y_m=3.0, yaw_deg=176.6, inliers=20, reproj_err_px=2.1, is_stationary=True, frame_id="f2")
    assert far["accepted"] is False
    clock[0] += 6.0
    turned = ekf.update_pnp(x_m=-2.0, y_m=3.0, yaw_deg=120.0, inliers=20, reproj_err_px=2.1, is_stationary=True, frame_id="f3")
    assert turned["accepted"] is False  # same place, but 56.6 deg off the candidate
    assert ekf.initialized is False
    clock[0] += 6.0
    agree = ekf.update_pnp(x_m=-1.9, y_m=3.1, yaw_deg=125.0, inliers=20, reproj_err_px=2.1, is_stationary=True, frame_id="f4")
    assert agree["accepted"] is True
    assert agree["reason"] == "initial_consensus_anchor"


def test_candidate_expires_after_window(clock: list[float]) -> None:
    ekf = PoseEKF()
    ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=True, frame_id="f1")
    clock[0] += pose_ekf.INIT_CONSENSUS_WINDOW_STATIONARY_S + 1.0
    assert ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=True, frame_id="f2")["accepted"] is False
    clock[0] += 5.0  # ...but the expired fix was replaced, so the next agreeing one anchors
    assert ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=True, frame_id="f3")["accepted"] is True


def test_moving_window_is_short(clock: list[float]) -> None:
    ekf = PoseEKF()
    ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=False, frame_id="f1")
    clock[0] += pose_ekf.INIT_CONSENSUS_WINDOW_MOVING_S + 1.0
    assert ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=False, frame_id="f2")["accepted"] is False


def test_invalidate_drops_pending_candidate(clock: list[float]) -> None:
    ekf = PoseEKF()
    ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=True, frame_id="f1")
    ekf.invalidate("picked_up")
    clock[0] += 5.0
    assert ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=True, frame_id="f2")["accepted"] is False
    assert ekf.initialized is False


def test_quality_gate_still_applies_first(clock: list[float]) -> None:
    ekf = PoseEKF()
    res = ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=15, reproj_err_px=1.0)
    assert res["reason"] == "pnp_quality_gate"
    assert ekf._init_candidate is None


def test_force_anchors_a_weak_fix(clock: list[float]) -> None:
    ekf = PoseEKF()
    res = ekf.update_pnp(x_m=2.0, y_m=1.0, yaw_deg=90.0, inliers=18, reproj_err_px=3.5, force=True)
    assert res == {"accepted": True, "reason": "forced_anchor", "jump_m": 0.0}
    assert ekf.initialized is True
    ekf.update_pnp(x_m=2.0, y_m=1.0, yaw_deg=90.0, inliers=90, reproj_err_px=1.0)
    res2 = ekf.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=18, reproj_err_px=3.5, force=True)
    assert res2["reason"] == "forced_anchor"
    assert ekf.x_m == pytest.approx(0.0)


def test_world_model_keeps_dead_reckoned_pose_until_confirmed(clock: list[float], tmp_path: Path) -> None:
    from beni_droid.config import DroidConfig
    from beni_droid.world_model import RoomWorldModel

    wm = RoomWorldModel(DroidConfig(data_dir=tmp_path / "data"), scans_root=tmp_path / "no_scans")
    weak = {"localized": True, "x_m": 1.50, "y_m": -0.10, "yaw_deg": 176.6, "z_m": 0.30, "inliers": 20,
            "reproj_err_px": 2.12, "room": "dining nook", "confidence": 0.372}
    res = wm.apply_6dof_pnp_localization(weak, is_stationary=True, frame_id="f1")
    assert res["accepted"] is False
    assert wm.ekf.initialized is False
    assert wm.pose_source != "pnp_6dof"
    assert wm.last_vloc["inliers"] == 20  # still visible for diagnostics
    clock[0] += 6.0
    res2 = wm.apply_6dof_pnp_localization(dict(weak, x_m=1.52), is_stationary=True, frame_id="f2")
    assert res2["accepted"] is True
    assert wm.pose_x_m == pytest.approx(1.52)
    assert wm.pose_source == "pnp_6dof"


def test_same_frame_cannot_confirm_itself(clock: list[float]) -> None:
    ekf = PoseEKF()
    kw = dict(x_m=1.50, y_m=-0.10, yaw_deg=176.6, inliers=20, reproj_err_px=2.1, is_stationary=True)
    assert ekf.update_pnp(**kw, frame_id="frame-a")["accepted"] is False
    clock[0] += 6.0  # stalled video: the cached JPEG is resubmitted and yields the identical fix
    assert ekf.update_pnp(**kw, frame_id="frame-a")["accepted"] is False
    assert ekf.initialized is False
    clock[0] += 6.0
    res = ekf.update_pnp(**dict(kw, x_m=1.55), frame_id="frame-b")
    assert res["accepted"] is True
    assert res["reason"] == "initial_consensus_anchor"


def test_weak_fixes_without_frame_identity_never_confirm(clock: list[float]) -> None:
    ekf = PoseEKF()
    kw = dict(x_m=1.50, y_m=-0.10, yaw_deg=176.6, inliers=20, reproj_err_px=2.1, is_stationary=True)
    assert ekf.update_pnp(**kw)["accepted"] is False
    clock[0] += 6.0
    assert ekf.update_pnp(**kw)["accepted"] is False
    clock[0] += 6.0
    assert ekf.update_pnp(**kw, frame_id="frame-b")["accepted"] is False  # an id-less candidate can't be confirmed
    assert ekf.initialized is False
    clock[0] += 6.0
    assert ekf.update_pnp(**kw, frame_id="frame-c")["accepted"] is True
    # A strong fix still anchors without any frame identity.
    ekf2 = PoseEKF()
    assert ekf2.update_pnp(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=40, reproj_err_px=1.5)["accepted"] is True


def test_consensus_window_ignores_wall_clock_jumps(monkeypatch: pytest.MonkeyPatch) -> None:
    wall, mono = [1_000.0], [500.0]
    monkeypatch.setattr(pose_ekf.time, "time", lambda: wall[0])
    monkeypatch.setattr(pose_ekf.time, "monotonic", lambda: mono[0])
    ekf = PoseEKF()
    kw = dict(x_m=0.0, y_m=0.0, yaw_deg=0.0, inliers=20, reproj_err_px=2.0, is_stationary=False)
    ekf.update_pnp(**kw, frame_id="a")
    wall[0] -= 3_600.0  # NTP step backwards
    mono[0] += pose_ekf.INIT_CONSENSUS_WINDOW_MOVING_S + 1.0
    assert ekf.update_pnp(**kw, frame_id="b")["accepted"] is False
    assert ekf.initialized is False


def _weak_vloc_runtime(tmp_path: Path):
    from types import SimpleNamespace

    from beni_droid.app import DroidRuntime
    from beni_droid.config import DroidConfig

    cfg = DroidConfig(
        data_dir=tmp_path / "vloc",
        engine="reflex",
        prefer_local_vloc=True,
        local_vloc_urls=("http://127.0.0.1:9999",),
        skip_startup_warmup=True,
    )
    rt = DroidRuntime(cfg)

    class _WeakVlocHttp:
        is_closed = False

        async def post(self, _url: str, **_kw):
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "localized": True, "room": "dining nook", "x_m": 1.50, "y_m": -0.10, "z_m": 0.30,
                    "yaw_deg": 176.6, "inliers": 20, "reproj_err_px": 2.12, "confidence": 0.372,
                },
            )

        async def aclose(self) -> None:
            pass

    rt._vloc_http = _WeakVlocHttp()  # type: ignore[assignment]
    return rt


@pytest.mark.asyncio
async def test_runtime_resubmitted_jpeg_does_not_anchor_but_a_new_frame_does(tmp_path: Path) -> None:
    rt = _weak_vloc_runtime(tmp_path)
    try:
        jpg_a = b"\xff\xd8frame-a\xff\xd9"
        jpg_b = b"\xff\xd8frame-b\xff\xd9"
        r1 = await rt.run_6dof_vloc(jpeg_bytes=jpg_a, reason="boot")
        r2 = await rt.run_6dof_vloc(jpeg_bytes=jpg_a, reason="periodic_frozen_vio")
        assert r1["ekf"]["reason"] == r2["ekf"]["reason"] == "initial_anchor_awaiting_confirmation"
        assert rt.world_model.ekf.initialized is False
        r3 = await rt.run_6dof_vloc(jpeg_bytes=jpg_b, reason="periodic_frozen_vio")
        assert r3["ekf"]["accepted"] is True
        assert rt.world_model.ekf.initialized is True
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_relocalize_goal_does_not_claim_success_for_a_pending_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = _weak_vloc_runtime(tmp_path)
    try:
        monkeypatch.setattr(type(rt.link), "connected", property(lambda _self: True))
        monkeypatch.setattr(rt.link, "get_latest_jpeg", lambda: b"\xff\xd8frame-a\xff\xd9")
        res = await rt.dispatch_mind_goal("relocalize_now")
        assert "Relocalized" not in res["reply"]
        assert "waiting for a confirming fix" in res["reply"]
    finally:
        await rt.shutdown()


@pytest.mark.asyncio
async def test_automatic_recovery_forces_aruco_but_not_vloc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt = _weak_vloc_runtime(tmp_path)
    try:
        seen: list[bool] = []

        async def _aruco(**kw):
            seen.append(bool(kw.get("force_pose")))
            return {"localized": False, "unknown_ids": []}

        monkeypatch.setattr(type(rt.aruco), "available", property(lambda _self: True))
        monkeypatch.setattr(rt, "run_aruco_localize", _aruco)
        res = await rt.run_6dof_vloc(jpeg_bytes=b"\xff\xd8boot\xff\xd9", reason="boot", force_pose=False, aruco_force_pose=True)
        assert seen == [True]
        assert res["ekf"]["reason"] == "initial_anchor_awaiting_confirmation"  # VLoc PnP itself was not forced
        await rt.run_6dof_vloc(jpeg_bytes=b"\xff\xd8op\xff\xd9", reason="manual_api", force_pose=True)
        assert seen == [True, True]  # aruco_force_pose defaults to force_pose
        assert rt.world_model.ekf.initialized is True  # explicit operator force still anchors VLoc
    finally:
        await rt.shutdown()
