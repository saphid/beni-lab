"""Offline/sim-only mode: the dev boot and smoke test can never reach the robot, LAN hosts or cloud."""

from __future__ import annotations

from pathlib import Path

import pytest

from beni_droid.config import DroidConfig
from beni_droid.robot_link import DroidRobotLink


@pytest.mark.asyncio
async def test_shutdown_stops_the_video_worker_even_after_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    link = DroidRobotLink(simulator_only=True)
    hub = link.video_hub
    monkeypatch.setattr(hub, "_decode_one", lambda *_: None)
    try:
        for _ in range(2):
            hub.on_h265_access_unit(b"frame", is_keyframe=True, ts_us=0)
            worker = hub._thread
            assert worker is not None and worker.is_alive()
            await link.shutdown()
            assert not worker.is_alive()
        await link.shutdown()
    finally:
        hub.close()


@pytest.mark.asyncio
async def test_simulator_only_link_refuses_physical_paths() -> None:
    link = DroidRobotLink(simulator_only=True)
    assert await link.probe_physical_beni() is None
    for flow in ("auto", "lan_sta", "softap", "usb"):
        with pytest.raises(RuntimeError, match="simulator-only"):
            await link.connect_robot(flow=flow, host="192.168.7.1")
    with pytest.raises(RuntimeError, match="simulator-only"):
        await link.pair_ble_and_provision_wifi("ssid", "pw", ble_address="AA:BB:CC:DD:EE:FF")
    assert link.client is None


def test_offline_profile_disables_robot_lan_and_cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BENI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("BENI_SYSTEM2_API_KEY", "dummy-not-a-secret")
    cfg = DroidConfig.from_env().apply_offline_profile()
    assert cfg.data_dir == tmp_path / "d"
    assert cfg.data_dir.is_dir()
    assert cfg.start_simulator and cfg.simulator_only and cfg.flight_log_sim
    assert not cfg.auto_hunt and not cfg.robot_host
    assert not cfg.system2_enabled
    assert not cfg.allow_cloud_llm_fallback and not cfg.allow_cloud_vlm_fallback
    assert cfg.local_stt_urls == () and cfg.local_vlm_urls == () and cfg.local_vloc_urls == ()


def _forbid(name: str):
    def _boom(*_a: object, **_k: object) -> None:
        raise AssertionError(f"{name} must not be called in simulator-only mode")

    return _boom


@pytest.mark.asyncio
async def test_simulator_only_never_touches_scanner_discovery_or_ble(monkeypatch: pytest.MonkeyPatch) -> None:
    import beni_droid.ble_onboarding as ble
    import beni_droid.robot_link as rl

    for name in ("request_scanner_release", "check_scanner_owner", "discover_robots", "list_network_interfaces"):
        monkeypatch.setattr(rl, name, _forbid(name))
    monkeypatch.setattr(ble.NebiBleClient, "scan", _forbid("NebiBleClient.scan"))

    link = DroidRobotLink(simulator_only=True)
    take = await link.take_control_from_scanner()
    assert take["ok"] is False and "simulator-only" in take["detail"]
    assert (await link.discover())["robots"] == []
    assert await link.probe_physical_beni() is None
    assert await ble.scan_ble_robots(timeout=0.1, simulator=None, mock_only=True) == []
    try:
        await link.connect_simulator()
        devices = await ble.scan_ble_robots(timeout=0.1, simulator=link.simulator, mock_only=True)
        assert isinstance(devices, list)  # only the simulator's mock peripheral, never the host adapter
    finally:
        await link.shutdown()


def test_offline_app_endpoints_skip_real_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    import beni_droid.app as app_mod
    import beni_droid.robot_link as rl

    for name in ("request_scanner_release", "check_scanner_owner", "discover_robots", "list_network_interfaces"):
        monkeypatch.setattr(rl, name, _forbid(name))
    calls: list[bool] = []
    real_scan = app_mod.scan_ble_robots

    async def _spy_scan(*a: object, mock_only: bool = False, **k: object) -> list:
        calls.append(mock_only)
        assert mock_only, "offline /api/ble/scan must not use the host adapter"
        return await real_scan(*a, mock_only=mock_only, **k)

    monkeypatch.setattr(app_mod, "scan_ble_robots", _spy_scan)
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, skip_startup_warmup=True)
    cfg.apply_offline_profile()
    app = app_mod.create_app(cfg)
    with TestClient(app) as client:
        assert client.post("/api/scanner/take-control").json()["ok"] is False
        assert client.get("/api/discover").json()["robots"] == []
        assert client.get("/api/ble/scan").status_code == 200
        r = client.post("/api/connect", json={"flow": "lan_sta", "host": "192.168.7.1"})
        assert r.status_code == 503 and "simulator-only" in r.text
    assert calls == [True]


@pytest.mark.asyncio
async def test_idle_work_only_runs_while_connected(tmp_path: Path) -> None:
    import asyncio
    import time
    from unittest.mock import Mock, patch

    from beni_droid.app import DroidRuntime

    runtime = DroidRuntime(DroidConfig(data_dir=tmp_path).apply_offline_profile())
    runtime._last_user_activity_ts = time.monotonic() - 60
    link = Mock(spec=DroidRobotLink, is_physical=False, connected=False)
    link.get_latest_jpeg.return_value = None
    link.telemetry_summary.side_effect = lambda: {"connected": link.connected}
    ticks = iter([False, True, False])
    idle_calls: list[bool] = []
    sleep = asyncio.sleep

    async def next_tick(delay: float) -> None:
        await sleep(0)  # Let the previous tick's scheduled work run before changing the link.
        connected = next(ticks, None)
        if connected is None:
            raise asyncio.CancelledError
        link.connected = connected

    async def record_idle() -> None:
        idle_calls.append(link.connected)

    try:
        with (
            patch.object(runtime, "link", link),
            patch.object(runtime.executor, "idle_tick", record_idle),
            patch.object(asyncio, "sleep", next_tick),
        ):
            await runtime._telemetry_loop()
        assert idle_calls == [True]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_offline_mode_never_uses_cloud_stt_or_llm_even_after_settings_change(tmp_path: Path) -> None:
    import httpx

    from beni_droid.brain import DroidBrain

    cfg = DroidConfig(data_dir=tmp_path, groq_api_key="g-test", openai_api_key="o-test", stt_provider="openai")
    cfg.apply_offline_profile()
    assert (cfg.groq_api_key, cfg.openai_api_key, cfg.gemini_api_key, cfg.system2_api_key) == ("", "", "", "")
    assert cfg.stt_provider == "local_lan" and cfg.local_stt_urls == ()
    # Settings changes after boot (e.g. POST /api/settings) must not re-enable a cloud route.
    cfg.stt_provider = "auto"
    cfg.openai_api_key = "o-late"
    cfg.groq_api_key = "g-late"
    cfg.allow_cloud_llm_fallback = True

    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(500)

    brain = DroidBrain(cfg)
    brain._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await brain.warmup()
        res = await brain.transcribe_detailed(b"RIFF0000WAVE")
        assert res.provider == "local_lan:none" and res.rejected_reason == "no_local_stt_urls"
        assert (await brain._transcribe_openai(b"x")).rejected_reason == "offline_mode_no_cloud_stt"
        assert (await brain._transcribe_groq(b"x", model="m")).rejected_reason == "offline_mode_no_cloud_stt"
        assert await brain._plan_groq("hi", "hi", {}, 0.0) is None
        assert await brain._plan_openai("hi", "hi", {}, 0.0) is None
    finally:
        await brain.close()
    assert sent == []
