"""Comprehensive tests for the 50 Hz Mac Trackpad control engine, shaper, WebSocket hub, and Mac Glass processor."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from beni_droid.actions import DroidExecutor
from beni_droid.motion_core import MotionCore
from beni_droid.trackpad import TrackpadConfig, TrackpadShaper, register_trackpad_routes

MAC_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "mac_trackpad_pilot.py"


def _load_mac_pilot_module():
    spec = importlib.util.spec_from_file_location("mac_trackpad_pilot", MAC_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. TrackpadShaper kinematics & terrain physics tests
# ---------------------------------------------------------------------------


def test_shaper_deadzone_and_expo_curve() -> None:
    cfg = TrackpadConfig(deadzone=0.08, expo=0.5, rug_assist=False, auto_bank=False, max_speed=1.0, max_turn=1.0)
    shaper = TrackpadShaper(cfg)

    # Inside radial deadzone -> exact zero
    z = shaper.shape(0.05, 0.05, now=1.0)
    assert z.ly == 0.0 and z.rx == 0.0 and not z.active

    # Mild push -> finer than linear due to cubic expo blend
    mid = shaper.shape(0.0, 0.54, now=1.1)
    assert 0.25 < mid.ly < 0.45
    assert mid.rx == 0.0 and mid.active

    # Full rim -> exact 1.0
    full = shaper.shape(0.0, 1.0, now=1.2)
    assert full.ly == pytest.approx(1.0, abs=1e-4)


def test_shaper_steering_maps_and_yaw_sign() -> None:
    for smap in ("curvature", "agile", "tank"):
        cfg = TrackpadConfig(steering_map=smap, rug_assist=False, expo=0.0, deadzone=0.0, max_speed=1.0, max_turn=1.0)
        shaper = TrackpadShaper(cfg)
        fwd_right = shaper.shape(0.5, 0.5, now=1.0, yaw_sign=1.0)
        assert fwd_right.ly > 0.0 and fwd_right.rx > 0.0

        # Inverted yaw calibration flips rx cleanly
        inv = shaper.shape(0.5, 0.5, now=1.1, yaw_sign=-1.0)
        assert inv.rx == pytest.approx(-fwd_right.rx, abs=1e-4)

        # Pure horizontal drag produces pure spin in place
        spin = shaper.shape(1.0, 0.0, now=1.2, yaw_sign=1.0)
        assert abs(spin.ly) < 1e-4
        assert spin.rx == pytest.approx(1.0, abs=1e-4)


def test_shaper_rug_stiction_floor_and_breakaway_kick() -> None:
    cfg = TrackpadConfig(
        rug_assist=True,
        rug_ly_floor=0.26,
        rug_rx_floor=0.36,
        breakaway_boost=0.16,
        breakaway_ms=100.0,
        deadzone=0.05,
        expo=0.0,
        max_speed=0.9,
    )
    shaper = TrackpadShaper(cfg)

    # First motion tick from standstill triggers breakaway kick
    kick = shaper.shape(0.0, 0.20, now=10.00)
    assert kick.breakaway_active is True
    assert kick.ly >= 0.26 + 0.16

    # After breakaway_ms elapses, settles cleanly to smooth stiction-floored value
    steady = shaper.shape(0.0, 0.20, now=10.15)
    assert steady.breakaway_active is False
    assert 0.26 < steady.ly < kick.ly


def test_shaper_carpet_reverse_lift_auto_bank_and_car_reverse() -> None:
    cfg = TrackpadConfig(
        rug_assist=False,
        auto_bank=True,
        bank_gain=0.6,
        carpet_reverse_lift=True,
        reverse_lift_height=0.80,
        car_reverse_steer=True,
        deadzone=0.05,
    )
    shaper = TrackpadShaper(cfg)

    # Forward right turn banks right (positive roll)
    fwd_r = shaper.shape(0.7, 0.7, now=1.0)
    assert fwd_r.rx > 0.0
    assert fwd_r.roll > 0.1
    assert fwd_r.reverse_lifted is False

    # Reversing right lifts height for carpet lip and flips turn when car_reverse_steer=True
    rev_r = shaper.shape(0.7, -0.7, now=1.2)
    assert rev_r.ly < -0.2
    assert rev_r.rx < 0.0  # flipped by car_reverse_steer
    assert rev_r.reverse_lifted is True
    assert rev_r.height == pytest.approx(0.80, abs=1e-3)

    # Stopping right after reverse briefly holds height while decelerating off carpet lip
    stop_soon = shaper.shape(0.0, 0.0, now=1.30)
    assert stop_soon.ly == 0.0
    assert stop_soon.reverse_lifted is True
    assert stop_soon.height == pytest.approx(0.80, abs=1e-3)

    # After 250ms, returns to normal base height
    stop_later = shaper.shape(0.0, 0.0, now=1.60)
    assert stop_later.reverse_lifted is False
    assert stop_later.height == pytest.approx(cfg.base_height, abs=1e-3)


def test_shaper_front_obstacle_guard_allows_turn_and_reverse() -> None:
    cfg = TrackpadConfig(obstacle_guard=True, rug_assist=False, deadzone=0.05)
    shaper = TrackpadShaper(cfg)

    blocked_fwd = shaper.shape(0.5, 0.8, now=1.0, obstacle_blocked_front=True)
    assert blocked_fwd.obstacle_clamped is True
    assert blocked_fwd.ly == 0.0
    assert blocked_fwd.rx > 0.0  # can still turn away from obstacle!

    rev = shaper.shape(0.0, -0.8, now=1.1, obstacle_blocked_front=True)
    assert rev.obstacle_clamped is False
    assert rev.ly < -0.5  # can always reverse away!


# ---------------------------------------------------------------------------
# 2. Native macOS GlassTrackpadProcessor gesture math tests
# ---------------------------------------------------------------------------


def test_mac_glass_processor_anchor_follow_and_multifinger_gestures() -> None:
    mod = _load_mac_pilot_module()
    proc = mod.GlassTrackpadProcessor(radius=0.20, absolute_center=False)

    # Touch down sets anchor -> (0, 0)
    p0 = proc.process([{"id": 1, "state": 4, "x": 0.50, "y": 0.50, "size": 1.0}], now=1.0)
    assert p0["x"] == 0.0 and p0["y"] == 0.0

    # Drag up 0.20 -> full forward (+1.0)
    p1 = proc.process([{"id": 1, "state": 4, "x": 0.50, "y": 0.70, "size": 1.0}], now=1.02)
    assert p1["y"] == pytest.approx(1.0, abs=1e-3)

    # Drag even further up to 0.90 -> elastic anchor follows to 0.70!
    p2 = proc.process([{"id": 1, "state": 4, "x": 0.50, "y": 0.90, "size": 1.0}], now=1.04)
    assert p2["y"] == pytest.approx(1.0, abs=1e-3)
    assert proc.anchor_y == pytest.approx(0.70, abs=1e-3)

    # Pull back slightly to 0.80 -> immediately drops to +0.50 (zero dead travel!)
    p3 = proc.process([{"id": 1, "state": 4, "x": 0.50, "y": 0.80, "size": 1.0}], now=1.06)
    assert p3["y"] == pytest.approx(0.50, abs=1e-2)

    # Lift finger -> 0 ms instant neutral
    lift = proc.process([], now=1.08)
    assert lift["x"] == 0.0 and lift["y"] == 0.0

    # Palm rejection ignores huge contacts
    palm = proc.process([{"id": 9, "state": 4, "x": 0.90, "y": 0.90, "size": 3.5}], now=1.10)
    assert palm["x"] == 0.0 and palm["y"] == 0.0

    # 2 fingers adjust pitch & height while keeping chassis stopped
    _ = proc.process(
        [{"id": 1, "state": 4, "x": 0.40, "y": 0.50, "size": 1.0}, {"id": 2, "state": 4, "x": 0.60, "y": 0.50, "size": 1.0}],
        now=2.0,
    )
    two = proc.process(
        [{"id": 1, "state": 4, "x": 0.30, "y": 0.60, "size": 1.0}, {"id": 2, "state": 4, "x": 0.70, "y": 0.60, "size": 1.0}],
        now=2.05,
    )
    assert two["x"] == 0.0 and two["y"] == 0.0
    assert two["ry"] > 0.2
    assert two["h"] > 16.0 / 31.0

    # 3-finger quick tap -> jump!
    _ = proc.process(
        [
            {"id": 1, "state": 4, "x": 0.3, "y": 0.5, "size": 1.0},
            {"id": 2, "state": 4, "x": 0.5, "y": 0.5, "size": 1.0},
            {"id": 3, "state": 4, "x": 0.7, "y": 0.5, "size": 1.0},
        ],
        now=3.0,
    )
    jump = proc.process([], now=3.12)
    assert jump["t"] == "act" and jump["action"] == "jump"

    # 4-finger tap -> estop!
    estop = proc.process(
        [{"id": i, "state": 4, "x": 0.2 * i, "y": 0.5, "size": 1.0} for i in range(1, 5)],
        now=4.0,
    )
    assert estop["t"] == "estop"


# ---------------------------------------------------------------------------
# 3. FastAPI routes & /ws/trackpad WebSocket integration tests
# ---------------------------------------------------------------------------


def _make_fake_runtime():
    motion = MagicMock()
    motion.set_axes = MagicMock()
    motion.neutral = MagicMock()
    motion.sit = AsyncMock()
    motion.jump = AsyncMock()
    motion.turn_around = AsyncMock()
    motion.set_speed_gear = AsyncMock()

    telemetry = SimpleNamespace(obstacle_cm=0, robot_state=3)
    client = SimpleNamespace(connected=True, motion=motion, telemetry=telemetry)
    link = SimpleNamespace(
        connected=True,
        client=client,
        status=lambda: {"connected": True, "physical": True, "flow": "softap"},
        telemetry_summary=lambda: {"connected": True, "posture": "BALANCING", "battery_soc": 80, "rtt_ms": 2.4},
    )
    executor = SimpleNamespace(
        busy=False,
        yaw_sign=1.0,
        _last_activity_ts=0.0,
        preempt_stop=AsyncMock(return_value={"ok": True}),
        _ensure_standing=AsyncMock(return_value=True),
        calibration_status=lambda: {"yaw_sign": 1.0, "calibrated": True},
        calibrate_yaw=AsyncMock(return_value={"ok": True, "yaw_sign": 1.0}),
        motion_core=MotionCore(link),  # the only motor writer; manual drive goes through its manual lease
        _manual_lease=None,
    )
    executor.manual_drive = types.MethodType(DroidExecutor.manual_drive, executor)
    executor.manual_release = types.MethodType(DroidExecutor.manual_release, executor)
    runtime = SimpleNamespace(
        link=link,
        executor=executor,
        config=SimpleNamespace(obstacle_stop_cm=38),
        _last_clearance=SimpleNamespace(blocked_front=False, to_dict=lambda: {"blocked_front": False}),
        _manual_drive_active=False,
        _manual_drive_ts=0.0,
    )
    return runtime, motion


def test_trackpad_routes_and_websocket_drive_and_failsafe() -> None:
    import contextlib

    runtime, motion = _make_fake_runtime()
    hub_box: list[Any] = []

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if hub_box:
                await hub_box[0].shutdown()

    app = FastAPI(lifespan=_lifespan)
    hub = register_trackpad_routes(app, runtime)
    hub_box.append(hub)

    with TestClient(app) as tc:
        # HTML page & helper script download
        page = tc.get("/trackpad")
        assert page.status_code == 200
        assert "BENI TRACKPAD PILOT" in page.text

        helper = tc.get("/api/trackpad/mac-pilot.py")
        assert helper.status_code == 200
        assert "GlassTrackpadProcessor" in helper.text

        # Config POST endpoint
        cfg_res = tc.post("/api/trackpad/config", json={"steering_map": "agile", "max_speed": 0.72})
        assert cfg_res.status_code == 200
        assert cfg_res.json()["config"]["steering_map"] == "agile"
        assert cfg_res.json()["config"]["max_speed"] == pytest.approx(0.72, abs=1e-4)

        # WebSocket drive, ack echo, and disconnect fail-safe neutral
        with tc.websocket_connect("/ws/trackpad?role=browser") as ws:
            hello = ws.receive_json()
            assert hello["t"] == "hello"

            ws.send_json({"t": "d", "x": 0.4, "y": 0.8, "ts": 12345.5, "mode": "tether"})
            ack = ws.receive_json()
            assert ack["t"] == "ack"
            assert ack["ts"] == 12345.5
            assert ack["shaped"]["ly"] > 0.4
            assert ack["shaped"]["rx"] > 0.2
            assert runtime.executor.motion_core.flush()
            assert motion.set_axes.called

            ws.send_json({"t": "s"})
            stopped = ws.receive_json()
            assert stopped["t"] == "stopped"
            assert runtime.executor.motion_core.flush()
            assert motion.neutral.called

            # Re-engage then abruptly close socket -> must neutralize!
            motion.neutral.reset_mock()
            ws.send_json({"t": "d", "x": 0.0, "y": 0.9, "mode": "tether"})
            _ = ws.receive_json()

        # After socket exit, disconnect fail-safe neutralized Beni
        assert runtime.executor.motion_core.flush()
        assert motion.neutral.called
        assert hub._active_driver is None
        assert runtime._manual_drive_active is False


def test_trackpad_mac_glass_mirrors_to_browser_viewer() -> None:
    import contextlib

    runtime, _motion = _make_fake_runtime()
    hub_box: list[Any] = []

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if hub_box:
                await hub_box[0].shutdown()

    app = FastAPI(lifespan=_lifespan)
    hub_box.append(register_trackpad_routes(app, runtime))

    with TestClient(app) as tc:
        with tc.websocket_connect("/ws/trackpad?role=browser") as browser_ws:
            _ = browser_ws.receive_json()  # hello
            with tc.websocket_connect("/ws/trackpad?role=mac_glass") as mac_ws:
                _ = mac_ws.receive_json()  # hello
                # Connecting mac_glass triggers mirror notification
                connect_mirror = browser_ws.receive_json()
                assert connect_mirror["t"] == "mirror"
                assert connect_mirror["mac_glass"] is True

                mac_ws.send_json(
                    {
                        "t": "d",
                        "x": 0.25,
                        "y": 0.75,
                        "mode": "mac_glass",
                        "fingers": [{"id": 1, "x": 0.52, "y": 0.68, "size": 1.1, "state": 4}],
                    }
                )
                ack = mac_ws.receive_json()
                assert ack["t"] == "ack"
                assert ack["mac_glass"] is True
