"""Tests for BLE MD-TS onboarding, beni-scanner single-owner coordination, and JPEG frame access."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from nebi.ble import SoftApCredentials
from nebi.md_ts import MdTsIdentityStore
from nebi.simulator import MockNebiRobot

from beni_droid import ble_onboarding, robot_link
from beni_droid.ble_onboarding import (
    BleOnboardingManager,
    check_scanner_owner,
    host_wifi_capabilities,
    request_scanner_release,
    scan_ble_robots,
)
from beni_droid.camera_frame import DEPTH_MAX_FRAME_AGE_S
from beni_droid.robot_link import DroidRobotLink


class _MockScannerServer:
    """Lightweight local HTTP server mimicking beni-scanner's /api/status and /api/connection/disconnect."""

    def __init__(self, initial_state: dict[str, Any]) -> None:
        self.state: dict[str, Any] = dict(initial_state)
        self.disconnect_calls: int = 0
        self.status_calls: int = 0

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/status":
                    outer.status_calls += 1
                    self._send_json(200, outer.state)
                elif self.path == "/api/health":
                    conn = outer.state.get("connection") or {}
                    scan = outer.state.get("scan") or {}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "connected": outer.state.get("connected", False),
                            "flow": conn.get("flow", "disconnected"),
                            "stage": conn.get("stage", "disconnected"),
                            "scan_running": bool(scan.get("running", False)),
                        },
                    )
                else:
                    self._send_json(404, {"detail": "not found"})

            def do_POST(self) -> None:
                if self.path == "/api/connection/disconnect":
                    outer.disconnect_calls += 1
                    outer.state = {
                        "connected": False,
                        "connection": {
                            "connected": False,
                            "flow": "disconnected",
                            "stage": "disconnected",
                            "host": "",
                        },
                        "scan": {"running": False},
                    }
                    self._send_json(200, outer.state)
                else:
                    self._send_json(404, {"detail": "not found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def start(self) -> _MockScannerServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_check_scanner_owner_yields_on_physical_and_allows_sim_or_disconnected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Unreachable scanner never raises and does not block
    dead = await check_scanner_owner("http://127.0.0.1:1")
    assert dead == {
        "reachable": False,
        "owns_physical": False,
        "flow": "",
        "scanning": False,
        "host": "",
    }

    # 2. Scanner actively owning physical Beni (SoftAP + scanning)
    srv = _MockScannerServer(
        {
            "connected": True,
            "connection": {"connected": True, "flow": "softap", "host": "192.168.7.1"},
            "scan": {"running": True},
        }
    ).start()
    try:
        owner = await check_scanner_owner(srv.url)
        assert owner["reachable"] is True
        assert owner["owns_physical"] is True
        assert owner["flow"] == "softap"
        assert owner["scanning"] is True
        assert owner["host"] == "192.168.7.1"

        # DroidRobotLink.probe_physical_beni() MUST yield without touching network probes
        probe_called = False

        async def _fake_find_iface(subnet: str):
            nonlocal probe_called
            probe_called = True
            return None

        monkeypatch.setattr(robot_link, "find_interface_for_subnet_async", _fake_find_iface)

        link = DroidRobotLink(scanner_url=srv.url)
        found = await link.probe_physical_beni()
        assert found is None
        assert probe_called is False
        assert link.scanner_state["owns_physical"] is True
        assert link.status()["scanner_state"]["owns_physical"] is True

        # 3. Scanner running simulator -> does NOT own physical Beni, probe proceeds
        srv.state = {
            "connected": True,
            "connection": {"connected": True, "flow": "simulator", "host": "127.0.0.1"},
            "scan": {"running": False},
        }
        owner_sim = await check_scanner_owner(srv.url)
        assert owner_sim["reachable"] is True
        assert owner_sim["owns_physical"] is False
        assert owner_sim["flow"] == "simulator"

        async def _fake_discover(**_kwargs):
            return []

        monkeypatch.setattr(robot_link, "discover_robots", _fake_discover)
        await link.probe_physical_beni()
        assert probe_called is True
        assert link.scanner_state["owns_physical"] is False

        # 4. Scanner disconnected -> does NOT own physical Beni
        srv.state = {
            "connected": False,
            "connection": {"connected": False, "flow": "disconnected", "host": ""},
            "scan": {"running": False},
        }
        owner_disc = await check_scanner_owner(srv.url)
        assert owner_disc["reachable"] is True
        assert owner_disc["owns_physical"] is False
        assert owner_disc["flow"] == "disconnected"
    finally:
        srv.stop()


@pytest.mark.asyncio
async def test_take_control_from_scanner_disconnect_handshake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv = _MockScannerServer(
        {
            "connected": True,
            "connection": {"connected": True, "flow": "lan_sta", "host": "10.0.0.55"},
            "scan": {"running": True},
        }
    ).start()
    try:
        link = DroidRobotLink(scanner_url=srv.url)

        # Before takeover, probe_physical_beni yields to beni-scanner
        assert await link.probe_physical_beni() is None
        assert link.scanner_state["owns_physical"] is True

        # After scanner releases, simulate finding Beni on LAN STA and connecting
        class _FakeRobot:
            host = "10.0.0.55"
            flow = "lan_sta"

        async def _fake_find_iface(_subnet: str):
            return None

        async def _fake_discover(**_kwargs):
            return [_FakeRobot()]

        connect_calls: list[dict[str, Any]] = []

        async def _fake_connect_robot(
            *,
            flow: str = "auto",
            host: str = "",
            ucp_port: int = 9007,
            bind_interface: str = "",
            ble_address: str = "",
            timeout: float = 5.0,
        ) -> dict[str, Any]:
            connect_calls.append({"flow": flow, "host": host, "bind_interface": bind_interface})
            link.active_flow = flow
            return {**link.status(), "connected": True, "physical": True, "flow": flow, "host": host}

        async def _fake_tcp_probe(*_args, **_kwargs) -> bool:
            return False

        monkeypatch.setattr(robot_link, "_tcp_probe", _fake_tcp_probe)
        monkeypatch.setattr(robot_link, "find_interface_for_subnet_async", _fake_find_iface)
        monkeypatch.setattr(robot_link, "discover_robots", _fake_discover)
        monkeypatch.setattr(link, "connect_robot", _fake_connect_robot)

        res = await link.take_control_from_scanner()
        assert srv.disconnect_calls == 1
        assert res["ok"] is True
        assert res["released"] is True
        assert res["scanner_state"]["owns_physical"] is False
        assert res["found"] == {"flow": "lan_sta", "host": "10.0.0.55", "bind_interface": ""}
        assert connect_calls == [{"flow": "lan_sta", "host": "10.0.0.55", "bind_interface": ""}]

        # Direct request_scanner_release against dead port fails cleanly without raising
        dead_rel = await request_scanner_release("http://127.0.0.1:1")
        assert dead_rel["ok"] is False
        assert dead_rel["reachable"] is False
        assert dead_rel["released"] is False
    finally:
        srv.stop()


@pytest.mark.asyncio
async def test_pair_ble_and_provision_wifi_end_to_end_with_mock_ble_peripheral() -> None:
    link = DroidRobotLink()
    ucp_port = robot_link._pick_free_port(19217, udp=True)
    http_port = robot_link._pick_free_port(18290, udp=False)
    sim = MockNebiRobot(host="127.0.0.1", ucp_port=ucp_port, http_port=http_port)
    await sim.start()
    link.simulator = sim

    try:
        # 1. BLE scan discovers simulator's MockBlePeripheral
        found_ble = await scan_ble_robots(timeout=0.1, simulator=sim)
        sim_ads = [ad for ad in found_ble if ad.get("is_simulated")]
        assert len(sim_ads) == 1
        assert sim_ads[0]["address"] == sim.ble_peripheral.address

        # 2. Require physical button press so we exercise ble_awaiting_button_auth stage too
        sim.reset_ble_auth(require_button=True)

        async def _press_button_soon() -> None:
            await asyncio.sleep(0.15)
            sim.press_pairing_button()

        btn_task = asyncio.create_task(_press_button_soon())
        observed_stages: list[str] = []

        def _on_stage(stage: str, detail: str) -> None:
            observed_stages.append(stage)

        res = await link.pair_ble_and_provision_wifi(
            "RebelBase5G",
            "droid-secret-pw",
            ble_address=sim.ble_peripheral.address,
            use_simulator_ble=True,
            on_stage=_on_stage,
            wait_for_button_sec=5.0,
        )
        await btn_task

        assert res["ok"] is True
        assert res["manual_wifi_required"] is False
        assert res["ssid"] == "RebelBase5G"
        assert res["connected"] is True
        assert link.connected is True
        assert link.client is not None
        assert sim.wifi_ssid == "RebelBase5G"

        # Stage progression & safe status (no plaintext password leaked)
        assert "ble_connecting" in observed_stages
        assert "ble_awaiting_button_auth" in observed_stages
        assert "wifi_provisioning" in observed_stages
        assert "connected" in observed_stages
        assert link.onboarding.stage == "connected"
        assert len(link.onboarding.stage_history) >= 4

        st = link.status()
        assert "onboarding" in st
        assert "scanner_state" in st
        assert st["onboarding"]["stage"] == "connected"
        softap_status = st["onboarding"]["softap_credentials"]
        assert softap_status is not None
        assert "password" not in softap_status
        assert softap_status["password_set"] is True
        assert "password" not in (res.get("softap_credentials") or {})
    finally:
        await link.shutdown()


@pytest.mark.asyncio
async def test_manual_wifi_fallback_without_nmcli_and_host_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caps = host_wifi_capabilities()
    assert "bluetooth" in caps
    assert "wifi_radios" in caps
    assert "nmcli_available" in caps
    assert "md_ts_identity" in caps
    assert "client_id_hex" in caps["md_ts_identity"]

    # Simulate Linux host without nmcli and not on SoftAP subnet
    monkeypatch.setattr(
        ble_onboarding,
        "_os_wifi_switch_info",
        lambda: {"supported": False, "tool": None, "note": "no nmcli"},
    )

    async def _no_softap_iface(_subnet: str):
        return None

    async def _fake_ble_fetch_softap(**kwargs):
        emit = kwargs["emit"]
        emit("ble_connecting", "Connecting to Beni BLE...")
        creds = SoftApCredentials(
            ssid="Beni-AP-99",
            password="hotspot-secret-value",
            ap_ip="192.168.7.1",
            country_code="US",
            device_name="Beni-AP-99",
            ble_address="AA:BB:CC:DD:EE:FF",
            md_ts_established=True,
            robot_public_key_hex="ab" * 32,
        )
        return creds, MdTsIdentityStore(in_memory=True), b"\xab" * 32

    monkeypatch.setattr(ble_onboarding, "find_interface_for_subnet_async", _no_softap_iface)
    monkeypatch.setattr(ble_onboarding, "ble_fetch_softap", _fake_ble_fetch_softap)

    mgr = BleOnboardingManager()
    res, client = await mgr.pair_and_provision_wifi("HomeWiFi", "home-pass", ble_address="AA:BB:CC:DD:EE:FF")
    assert client is None
    assert res["ok"] is True
    assert res["manual_wifi_required"] is True
    assert res["stage"] == "manual_wifi_required"
    assert res["softap_ssid"] == "Beni-AP-99"
    assert mgr.stage == "manual_wifi_required"
    assert mgr.manual_wifi_required is True
    # Safe status: never exposes plaintext hotspot password
    assert "password" not in (res["softap_credentials"] or {})
    assert res["softap_credentials"]["password_set"] is True
    assert "hotspot-secret-value" not in json.dumps(mgr.status())


@pytest.mark.asyncio
async def test_get_latest_jpeg_from_video_hub_and_simulator_fallback() -> None:
    link = DroidRobotLink()
    try:
        # Disconnected -> None (must not return VideoStreamHub's gray placeholder)
        assert link.get_latest_jpeg() is None

        await link.connect_simulator()

        # Wait for H.265 stream to decode at least one frame
        for _ in range(30):
            if link.video_hub.frames_decoded > 0 and link.video_hub.latest_jpeg:
                break
            await asyncio.sleep(0.1)

        assert link.video_hub.frames_decoded > 0
        jpg = link.get_latest_jpeg()
        assert isinstance(jpg, bytes)
        assert len(jpg) > 500
        assert jpg[:2] == b"\xff\xd8"
        assert jpg[-2:] == b"\xff\xd9"
        # The dated pair (depth's only frame source): the hub's JPEG, stamped when it was made, fresh while video flows.
        pair_jpg, made = link.get_latest_frame()
        assert pair_jpg is not None and made is not None and pair_jpg is link.video_hub.latest_frame[0]
        assert 0.0 <= time.monotonic() - made <= DEPTH_MAX_FRAME_AGE_S

        # Reset decoder so video_hub has no decoded frame yet -> falls back to simulator.last_rgb_frame
        link.video_hub.reset_decoder()
        assert link.video_hub.frames_decoded == 0
        assert link.video_hub.latest_jpeg is None
        fallback_jpg = link.get_latest_jpeg()
        assert isinstance(fallback_jpg, bytes)
        assert len(fallback_jpg) > 500
        assert fallback_jpg[:2] == b"\xff\xd8"
        assert fallback_jpg[-2:] == b"\xff\xd9"
        if link.video_hub.latest_frame is None:  # the stream has not republished yet: the simulator frame, stamped now
            sim_jpg, sim_made = link.get_latest_frame()
            assert sim_jpg is not None and sim_jpg[:2] == b"\xff\xd8"
            assert sim_made is not None and 0.0 <= time.monotonic() - sim_made <= DEPTH_MAX_FRAME_AGE_S

        # After disconnect -> None again
        await link.disconnect()
        assert link.get_latest_jpeg() is None
        assert link.get_latest_frame() == (None, None)
    finally:
        await link.shutdown()
