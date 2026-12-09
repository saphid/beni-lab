"""Robot link orchestration, host network/BLE diagnostics, and safe motion helpers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import socket
import subprocess
import sys
from typing import Any

from nebi.md_ts import DEFAULT_IDENTITY_STORE
from nebi.network import discover_robots, list_network_interfaces
from nebi.network.interfaces import find_interface_for_subnet_async
from nebi.types import SOFTAP_SUBNET, ConnectionStage
from nebi_cockpit.connection_manager import NebiServerManager
from nebi_cockpit.schemas import (
    BleBootstrapBody,
    BleProvisionHomeWifiBody,
    ConnectionSwitchBody,
)

logger = logging.getLogger(__name__)


def _check_bluetooth_ready() -> dict[str, Any]:
    """Best-effort check of local Bluetooth adapter state."""
    if sys.platform == "darwin":
        return {"available": True, "adapter": "macOS CoreBluetooth", "detail": "Ready"}
    if shutil.which("hciconfig"):
        try:
            out = subprocess.check_output(["hciconfig"], text=True, stderr=subprocess.DEVNULL, timeout=2.0)
            if "UP RUNNING" in out:
                first_line = out.splitlines()[0].split(":")[0] if out.splitlines() else "hci0"
                return {"available": True, "adapter": first_line, "detail": "UP RUNNING"}
            if out.strip():
                return {"available": False, "adapter": "hci0", "detail": "Adapter found but DOWN"}
        except Exception as exc:
            logger.debug("hciconfig probe failed: %r", exc)
    if shutil.which("bluetoothctl"):
        try:
            out = subprocess.check_output(
                ["bluetoothctl", "list"], text=True, stderr=subprocess.DEVNULL, timeout=2.0
            )
            if "Controller" in out:
                return {"available": True, "adapter": "BlueZ", "detail": out.strip().splitlines()[0]}
        except Exception as exc:
            logger.debug("bluetoothctl probe failed: %r", exc)
    return {"available": False, "adapter": "none", "detail": "No active Bluetooth adapter detected"}


def _check_wifi_radios() -> list[dict[str, str]]:
    """Detect wireless interfaces (including DOWN interfaces) on Linux."""
    radios: list[dict[str, str]] = []
    if not sys.platform.startswith("linux"):
        return radios
    try:
        out = subprocess.check_output(["ip", "-o", "link", "show"], text=True, stderr=subprocess.DEVNULL, timeout=2.0)
        for line in out.splitlines():
            parts = line.split(":")
            if len(parts) < 3:
                continue
            name = parts[1].strip().split("@")[0]
            if name.startswith(("wl", "wlan")):
                state = "UP" if "state UP" in line else ("DOWN" if "state DOWN" in line else "UNKNOWN")
                radios.append({"name": name, "state": state})
    except Exception as exc:
        logger.debug("ip link probe failed: %r", exc)
    return radios


def _detect_host_ips() -> dict[str, str]:
    """Best-effort LAN and Tailscale IP detection for display in the UI."""
    lan_ip = ""
    tailscale_ip = ""
    try:
        ifaces = list_network_interfaces(include_loopback=False)
        for iface in ifaces:
            ip = iface.ipv4
            if not ip:
                continue
            if iface.name.startswith("tailscale") or ip.startswith("100."):
                tailscale_ip = tailscale_ip or ip
            elif not iface.name.startswith(("br-", "docker", "veth")):
                lan_ip = lan_ip or ip
    except Exception as exc:
        logger.debug("interface ip detection failed: %r", exc)
    return {"lan_ip": lan_ip, "tailscale_ip": tailscale_ip}


def _os_wifi_switch_info() -> dict[str, Any]:
    if sys.platform == "darwin":
        return {
            "supported": True,
            "tool": "networksetup",
            "note": "Automatic Wi-Fi switching via macOS networksetup is available.",
        }
    if sys.platform.startswith("linux"):
        if shutil.which("nmcli"):
            return {
                "supported": True,
                "tool": "nmcli",
                "note": "Automatic Wi-Fi switching via NetworkManager (nmcli) is available.",
            }
        return {
            "supported": False,
            "tool": None,
            "note": (
                "NetworkManager (nmcli) is not installed on this Linux host, so it cannot auto-switch Wi-Fi "
                "onto Beni's hotspot. You can still pair over Bluetooth to fetch the hotspot password, "
                "connect Beni to Home Wi-Fi via the Mondo phone app, or connect over USB-C / Simulator."
            ),
        }
    return {
        "supported": False,
        "tool": None,
        "note": f"Automatic Wi-Fi switching is not supported on {sys.platform}.",
    }


class RobotLinkManager:
    """High-level wrapper around `NebiServerManager` adding diagnostics and scanner-friendly helpers."""

    def __init__(self, start_simulator: bool = False) -> None:
        self.manager = NebiServerManager(start_simulator=start_simulator)

    @property
    def video_hub(self):
        return self.manager.video_hub

    @property
    def client(self):
        return self.manager.client

    @property
    def connected(self) -> bool:
        return bool(self.manager.client and self.manager.client.connected)

    async def startup(self) -> None:
        await self.manager.startup()

    async def shutdown(self) -> None:
        await self.manager.shutdown()

    async def diagnostics(self) -> dict[str, Any]:
        interfaces_raw, bt, radios, ips, ssid = await asyncio.gather(
            asyncio.to_thread(list_network_interfaces, include_loopback=False),
            asyncio.to_thread(_check_bluetooth_ready),
            asyncio.to_thread(_check_wifi_radios),
            asyncio.to_thread(_detect_host_ips),
            self.manager.wifi_ssid.refresh_now(),
        )
        return {
            "hostname": socket.gethostname(),
            "platform": sys.platform,
            "lan_ip": ips["lan_ip"],
            "tailscale_ip": ips["tailscale_ip"],
            "current_wifi_ssid": ssid,
            "bluetooth": bt,
            "wifi_radios": radios,
            "os_wifi_switch": _os_wifi_switch_info(),
            "interfaces": [i.to_dict() for i in interfaces_raw],
            "md_ts_identity": DEFAULT_IDENTITY_STORE.summary_dict(),
        }

    async def discover(
        self,
        *,
        include_ble: bool = True,
        include_lan: bool = True,
        deep_lan_scan: bool = False,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        found = await discover_robots(
            include_ble=include_ble,
            include_lan=include_lan,
            deep_lan_scan=deep_lan_scan,
            simulator=self.manager.simulator,
            timeout=timeout,
        )
        diag = await self.diagnostics()
        return {
            "robots": [r.to_dict() for r in found],
            "diagnostics": diag,
        }

    async def connect(self, body: ConnectionSwitchBody) -> dict[str, Any]:
        try:
            return await self.manager.switch_connection(body)
        except Exception as exc:
            code = getattr(exc, "code", "")
            flow = (body.flow or body.mode or "").strip().lower()
            if code in ("ZENOH_AUTH_REQUIRED", "ZENOH_TUNNEL_TIMEOUT") and flow in (
                "softap",
                "lan_sta",
                "usb_ncm",
                "robot",
                "auto",
            ):
                logger.info("%s on %s — pausing 2s and retrying in direct UCP plaintext mode", code, flow)
                await asyncio.sleep(2.0)
                return await self._connect_direct_ucp(body)
            raise

    async def _connect_direct_ucp(self, body: ConnectionSwitchBody) -> dict[str, Any]:
        """Fallback direct UCP session (security_mode='plaintext'): streams live H.265 video and
        accepts 50 Hz UCP Ch0 joystick / bit-59 stand-fold commands without requiring BLE MD-TS pairing."""
        from nebi.client import AsyncNebiClient
        from nebi.types import SOFTAP_HOST, ConnectionFlow

        host = (body.host or "").strip() or SOFTAP_HOST
        iface = (body.bind_interface or "").strip() or None
        flow = (body.flow or body.mode or ConnectionFlow.SOFTAP.value).strip().lower()
        if flow in ("robot", "auto", ""):
            flow = ConnectionFlow.SOFTAP.value if host == SOFTAP_HOST else ConnectionFlow.LAN_STA.value

        async def _op() -> dict[str, Any]:
            await self.manager._drop_client()
            self.manager.last_error = None
            self.manager.active_flow = flow
            client = AsyncNebiClient(
                host=host,
                flow=flow,
                mode_label=f"{flow}-ucp",
                ucp_port=body.ucp_port,
                config_port=body.config_port,
                media_port=body.media_port,
                ota_port=body.ota_port,
                bind_interface=iface,
                auto_reconnect=body.auto_reconnect,
                security_mode="plaintext",
            )
            client.add_stage_listener(self.manager.record_stage)
            try:
                await client.connect(timeout=6.0)
            except BaseException:
                with contextlib.suppress(Exception):
                    await client.close()
                raise
            self.manager._attach(client)
            self.manager.record_stage(
                ConnectionStage.CONNECTED,
                f"Connected via direct UCP ({host}:9007, video + motion live; Zenoh telemetry unpaired)",
            )
            return self.manager.status_dict()

        return await self.manager.run_link_op("connect_direct_ucp", _op)

    async def disconnect(self) -> dict[str, Any]:
        return await self.manager.disconnect()

    async def retry(self) -> dict[str, Any]:
        return await self.manager.switch_connection(self.manager.last_conn_request)

    async def ble_bootstrap(self, body: BleBootstrapBody) -> dict[str, Any]:
        return await self.manager.ble_bootstrap(body)

    async def provision_home_wifi_via_ble(self, body: BleProvisionHomeWifiBody) -> dict[str, Any]:
        """Run BLE -> SoftAP -> Home Wi-Fi provisioning.

        On Linux hosts without `nmcli`, if `switch_os_wifi=True` and the host isn't already on
        Beni's SoftAP subnet (192.168.7.x), gracefully falls back to fetching the SoftAP credentials
        over BLE so the user gets the hotspot SSID/password immediately instead of a broken subprocess call.
        """
        wifi_info = _os_wifi_switch_info()
        is_sim = body.use_simulator_ble or body.ble_address.startswith("SIM-BLE")
        if not is_sim and body.switch_os_wifi and not wifi_info["supported"]:
            ap_if = await find_interface_for_subnet_async(SOFTAP_SUBNET)
            if ap_if is None:
                res = await self.manager.ble_bootstrap(
                    BleBootstrapBody(
                        ble_address=body.ble_address,
                        country_code=body.country_code,
                        wait_for_button_sec=body.wait_for_button_sec,
                        use_simulator_ble=False,
                    )
                )
                creds = res.get("credentials", {})
                self.manager.record_stage(
                    ConnectionStage.JOINING_SOFTAP,
                    (
                        f"Fetched SoftAP credentials for '{creds.get('ssid', 'Beni')}', "
                        "but automatic OS Wi-Fi switching is unavailable on this host."
                    ),
                )
                return {
                    "ok": True,
                    "manual_wifi_required": True,
                    "softap_credentials": creds,
                    "message": (
                        f"Bluetooth pairing succeeded and fetched Beni's hotspot credentials "
                        f"({creds.get('ssid', 'Beni')}). This host has no NetworkManager (nmcli) to "
                        f"auto-switch Wi-Fi. Join Beni's hotspot manually or use the Mondo app to put Beni "
                        f"on '{body.ssid}', then connect via Home Wi-Fi."
                    ),
                    "connection": self.manager.connection_summary(),
                }
        return await self.manager.provision_home_wifi_via_ble(body)

    async def sim_pairing_button(self, *, reset: bool = False, require_button: bool = True) -> dict[str, Any]:
        sim = await self.manager.ensure_simulator_started()
        if reset:
            sim.reset_ble_auth(require_button=require_button)
        else:
            sim.press_pairing_button()
        return {
            "ok": True,
            "authorized": sim.ble_peripheral.authorized,
            "require_button_auth": sim.ble_peripheral.require_button_auth,
        }

    def status_dict(self) -> dict[str, Any]:
        return self.manager.status_dict()

    def require_client(self):
        return self.manager.require_client()
