"""Plant observability: sport_mode in telemetry and post-shaping axes in the flight log."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import RobotPostureState, RobotTelemetrySnapshot

from beni_droid.config import DroidConfig
from beni_droid.navigator import flight_log_record
from beni_droid.robot_link import DroidRobotLink
from beni_droid.telemetry_fields import motion_telemetry, sport_mode_label
from beni_droid.world_model import RoomWorldModel


def test_motion_telemetry_reads_sport_mode_and_trusted_motion_sources() -> None:
    t = RobotTelemetrySnapshot()
    t.sport_mode = 3
    t.velocity_mps = 0.21
    t.session_odom_m = 4.5678
    out = motion_telemetry(t)
    assert out["sport_mode"] == 3
    assert out["sport_mode_label"] == "sport"
    assert out["velocity_mps"] == 0.21
    assert out["session_odom_m"] == 4.568
    assert motion_telemetry(None)["sport_mode"] is None
    assert sport_mode_label(7) == "unknown_7"
    assert sport_mode_label("x") == "unknown"
    nan_tel = SimpleNamespace(sport_mode=float("nan"), velocity_mps=float("inf"), session_odom_m=None)
    assert motion_telemetry(nan_tel)["sport_mode"] is None
    assert motion_telemetry(nan_tel)["velocity_mps"] == 0.0


@pytest.mark.asyncio
async def test_api_telemetry_summary_exposes_sport_mode_on_simulator() -> None:
    link = DroidRobotLink(simulator_only=True)
    try:
        await link.connect_simulator()
        summary = link.telemetry_summary()
        assert summary["connected"] is True
        assert isinstance(summary["sport_mode"], int)
        assert summary["sport_mode_label"] in ("soft", "standard", "sport") or summary["sport_mode_label"].startswith("unknown")
    finally:
        await link.shutdown()


def test_flight_log_record_keeps_plan_and_sent_axes_separately() -> None:
    tel = SimpleNamespace(velocity_mps=0.12, session_odom_m=2.0, trip_odom_m=9.0, sport_mode=2)
    rec = flight_log_record(
        elapsed_s=1.234,
        wp_idx=0,
        pose=(0.5, 0.6, 90.0),
        err_deg=-12.3,
        plan=(0.0, -0.2),
        sent={"t": 10.0, "ly": 0.0, "lx": -0.733333, "rx": 0.0},
        telemetry=tel,
        phase="pivot",
        vis_flow=0.0,
        depth=None,
        vloc=None,
    )
    assert rec["v"] == 2
    assert (rec["ly"], rec["turn"]) == (0.0, -0.2)
    assert rec["sent"]["lx"] == -0.733
    assert rec["vel"] == 0.12 and rec["odom"] == 2.0 and rec["sport_mode"] == 2
    json.dumps(rec)


@pytest.mark.asyncio
async def test_physical_rug_flight_log_records_post_shaping_axes(tmp_path: Path) -> None:
    from beni_droid.actions import DroidExecutor

    cfg = DroidConfig(data_dir=tmp_path / "data", visual_obstacle_guard=False)
    wm = RoomWorldModel(cfg, scans_root=tmp_path / "no_scans")
    assert "rug" in wm.floor_surface  # default surface is soft -> rug shaping is active
    wm.apply_6dof_pnp_localization(
        {"localized": True, "room": "living room", "x_m": 0.5, "y_m": 0.5, "z_m": 0.24, "yaw_deg": 0.0,
         "inliers": 210, "reproj_err_px": 1.4, "confidence": 0.92},
        force_pose=True,
    )
    sent_log: list[dict[str, float]] = []

    class FakeMotion:
        def neutral(self) -> None:
            pass

        def set_axes(self, **kw: Any) -> None:
            sent_log.append({k: float(v) for k, v in kw.items()})
            dyaw = -(kw.get("rx", 0.0) or kw.get("lx", 0.0)) * 14.0
            wm.add_visual_odometry(forward_m=float(kw.get("ly", 0.0)) * 0.09, dyaw_deg=dyaw)
            tel.session_odom_m += abs(float(kw.get("ly", 0.0))) * 0.09

        async def start_manual_camera_mode(self) -> None:
            pass

    tel = SimpleNamespace(
        pos_x_m=0.0, pos_y_m=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, velocity_mps=0.07, obstacle_cm=0,
        robot_state=int(RobotPostureState.BALANCING), charging=False, tracking_active=False,
        session_odom_m=1.0, trip_odom_m=0.0, sport_mode=2,
    )
    client = SimpleNamespace(telemetry=tel, motion=FakeMotion())
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None)
    ex = DroidExecutor(link, cfg, world_model=wm)

    async def fake_beep(*_a: Any, **_k: Any) -> None:
        pass

    async def fake_reloc() -> dict[str, Any]:
        return {"localized": True, "matched": True, "inliers": 180}

    ex.emit_beep = fake_beep  # type: ignore[method-assign]
    await ex._navigate_to_xy(0.5, 1.3, label="L", target_room="living_room", auto_stand=False, on_relocalize=fake_reloc)

    logs = sorted((cfg.data_dir / "nav_logs").glob("nav_*.jsonl"))
    assert logs, "physical navigation must write a flight log"
    recs = [json.loads(line) for line in logs[-1].read_text().splitlines() if line.strip()]
    assert recs and all(r["v"] == 2 for r in recs)
    for r in recs:
        assert set(r["sent"]) >= {"ly", "lx", "rx", "delivered"}
        assert r["sent"]["rx"] == 0.0  # physical LZ110 steers on lx
        assert r["sport_mode"] == 2 and r["vel"] == 0.07 and r["odom"] is not None
        # MotionCore extras: physical target, chosen stick, lease owner, clamp reasons
        assert set(r) >= {"target", "cmd", "stick", "lease", "clamps", "surface"}
        assert r["lease"].startswith("nav") or r["mode"] == "idle"
    driving = [r for r in recs if r["mode"] == "target" and abs(r["target"]["v"]) > 0.01]
    assert driving, "the leg never commanded a forward target"
    # The plant inverse is visible: the stick MotionCore chose is not the planner's ly.
    assert any(abs(r["stick"]["ly"] - r["ly"]) > 0.05 for r in driving)
    # The log mirrors what actually reached set_axes.
    assert {round(s["lx"], 3) for s in sent_log if "lx" in s} >= {round(r["sent"]["lx"], 3) for r in recs}


def test_sink_records_effective_state_and_dropped_frames() -> None:
    from nebi.types import JoystickState

    from beni_droid.motion_core import Frame, NebiSink

    class RemappingMotion:
        """Like nebi in roll_mode: lx is redirected to roll, and 0 is returned when no link is open."""

        def __init__(self, seq: int) -> None:
            self.joystick = JoystickState()
            self.seq = seq

        def set_axes(self, **kw: float) -> int:
            self.joystick.ly = kw["ly"]
            self.joystick.rx = kw["rx"]
            self.joystick.roll = kw["lx"]  # remapped: lx never reaches the wire
            return self.seq

        def neutral(self) -> int:
            return self.seq

    link = SimpleNamespace(connected=True, is_physical=True, client=SimpleNamespace(motion=RemappingMotion(seq=7)))
    sink = NebiSink(link)
    rec = sink.write(Frame(t=1.0, ly=0.4, lx=0.6), client=link.client, physical=True, gear_bits={})
    assert rec["delivered"] is True and rec["seq"] == 7
    assert rec["ly"] == 0.4
    assert rec["lx"] == 0.0  # effective joystick, not the requested 0.6

    link.client = SimpleNamespace(motion=RemappingMotion(seq=0))
    rec = sink.write(Frame(t=1.1, ly=0.4, lx=0.6), client=link.client, physical=True, gear_bits={})
    assert rec["delivered"] is False

    class Boom:
        def set_axes(self, **_kw: float) -> int:
            raise OSError("bus closed")

    link.client = SimpleNamespace(motion=Boom())
    rec = sink.write(Frame(t=1.2, ly=0.2), client=link.client, physical=True, gear_bits={})
    assert rec["delivered"] is False and "bus closed" in rec["error"]
    assert rec["ly"] == 0.2  # requested value when the controller has no joystick model
