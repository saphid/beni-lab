"""One-time BLE MD-TS pairing, Home Wi-Fi onboarding, and beni-scanner single-owner coordination."""

from __future__ import annotations

import asyncio
import inspect
import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import httpx
from nebi.ble import NebiBleClient
from nebi.client import AsyncNebiClient
from nebi.flows import ble_fetch_softap
from nebi.md_ts import DEFAULT_IDENTITY_STORE, MdTsIdentityStore
from nebi.network.interfaces import find_interface_for_subnet_async
from nebi.types import SOFTAP_SUBNET, ConnectionStage

logger = logging.getLogger(__name__)

DEFAULT_SCANNER_URL = "http://127.0.0.1:8484"
SIM_BLE_PREFIX = "SIM-BLE"

ONBOARDING_STAGES: tuple[str, ...] = (
    "idle",
    "ble_connecting",
    "ble_awaiting_button_auth",
    "joining_softap",
    "wifi_provisioning",
    "discovering",
    "connected",
    "error",
    "manual_wifi_required",
)

_STAGE_MAP: dict[str, str] = {
    "idle": "idle",
    "disconnected": "idle",
    "ble_connecting": "ble_connecting",
    "ble_fetching_wifi_info": "ble_connecting",
    "ble_awaiting_button_auth": "ble_awaiting_button_auth",
    "joining_softap": "joining_softap",
    "wifi_provisioning": "wifi_provisioning",
    "discovering": "discovering",
    "probing_http": "discovering",
    "ucp_handshaking": "discovering",
    "zenoh_tunneling": "discovering",
    "security_handshaking": "discovering",
    "stream_starting": "discovering",
    "connected": "connected",
    "error": "error",
    "manual_wifi_required": "manual_wifi_required",
}


def _mask_credentials(creds: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a copy of SoftAP credentials with the plaintext password removed."""
    if creds is None:
        return None
    masked = {k: v for k, v in creds.items() if k != "password"}
    masked["password_set"] = bool(creds.get("password"))
    return masked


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


def _os_wifi_switch_info() -> dict[str, Any]:
    """Report whether automatic OS Wi-Fi switching is available on this host."""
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
                "onto Beni's hotspot. Pair over Bluetooth to authorize MD-TS, then join Beni's hotspot "
                "manually or use the Mondo app to move Beni onto Home Wi-Fi."
            ),
        }
    return {
        "supported": False,
        "tool": None,
        "note": f"Automatic Wi-Fi switching is not supported on {sys.platform}.",
    }


def host_wifi_capabilities() -> dict[str, Any]:
    """Report Bluetooth adapter readiness, Wi-Fi radios, `nmcli` availability, and MD-TS identity summary."""
    wifi_switch = _os_wifi_switch_info()
    return {
        "platform": sys.platform,
        "bluetooth": _check_bluetooth_ready(),
        "wifi_radios": _check_wifi_radios(),
        "nmcli_available": bool(shutil.which("nmcli")),
        "os_wifi_switch": wifi_switch,
        "md_ts_identity": DEFAULT_IDENTITY_STORE.summary_dict(),
    }


async def check_scanner_owner(scanner_url: str = DEFAULT_SCANNER_URL) -> dict[str, Any]:
    """Fast (0.5s timeout) HTTP check to `beni-scanner` reporting whether it owns physical Beni.

    Never raises on connection refused, timeout, or invalid responses.
    """
    default_state: dict[str, Any] = {
        "reachable": False,
        "owns_physical": False,
        "flow": "",
        "scanning": False,
        "host": "",
    }
    base = (scanner_url or "").strip().rstrip("/")
    if not base:
        return default_state

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(0.5)) as http:
            resp = await http.get(f"{base}/api/status")
            if resp.status_code == 404:
                resp = await http.get(f"{base}/api/health")
            if resp.status_code < 200 or resp.status_code >= 300:
                return default_state
            data = resp.json()
    except Exception:
        return default_state

    if not isinstance(data, dict):
        return default_state

    conn = data.get("connection") if isinstance(data.get("connection"), dict) else {}
    scan = data.get("scan") if isinstance(data.get("scan"), dict) else {}

    connected = bool(data.get("connected") or conn.get("connected"))
    flow = str(conn.get("flow") or data.get("flow") or "").strip().lower()
    host = str(conn.get("host") or data.get("host") or "").strip()
    scanning = bool(scan.get("running") if scan else data.get("scan_running", False))

    non_physical = flow in ("simulator", "disconnected") or (
        not flow and host in ("", "127.0.0.1", "localhost", "::1")
    )
    owns_physical = bool(connected and not non_physical)

    return {
        "reachable": True,
        "owns_physical": owns_physical,
        "flow": flow,
        "scanning": scanning,
        "host": host,
    }


async def request_scanner_release(scanner_url: str = DEFAULT_SCANNER_URL) -> dict[str, Any]:
    """Request `beni-scanner` to stop any active scan and disconnect from Beni (`POST /api/connection/disconnect`)."""
    base = (scanner_url or "").strip().rstrip("/")
    if not base:
        return {"ok": False, "reachable": False, "released": False, "detail": "Empty scanner URL"}

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.5)) as http:
            resp = await http.post(f"{base}/api/connection/disconnect")
            try:
                payload = resp.json()
            except Exception:
                payload = None
            if 200 <= resp.status_code < 300:
                return {
                    "ok": True,
                    "reachable": True,
                    "released": True,
                    "status_code": resp.status_code,
                    "detail": "beni-scanner released physical Beni",
                    "response": payload,
                }
            return {
                "ok": False,
                "reachable": True,
                "released": False,
                "status_code": resp.status_code,
                "detail": f"beni-scanner returned HTTP {resp.status_code}",
                "response": payload,
            }
    except Exception as exc:
        return {
            "ok": False,
            "reachable": False,
            "released": False,
            "detail": str(exc),
        }


async def scan_ble_robots(timeout: float = 4.0, simulator: Any = None, *, mock_only: bool = False) -> list[dict[str, Any]]:
    """Discover nearby Beni BLE peripherals (including `simulator.ble_peripheral` when running in simulator mode).

    `mock_only=True` (simulator-only mode) never touches the host Bluetooth adapter.
    """
    mock_peripheral = None
    if simulator is not None:
        mock_peripheral = getattr(simulator, "ble_peripheral", None)
        if mock_peripheral is None and hasattr(simulator, "advertisement"):
            mock_peripheral = simulator
    if mock_only:
        if mock_peripheral is not None and getattr(mock_peripheral, "advertising", False):
            return [mock_peripheral.advertisement().to_dict()]
        return []

    ads = await NebiBleClient.scan(timeout=timeout, mock_peripheral=mock_peripheral)
    return [ad.to_dict() for ad in ads]


def _normalize_stage(stage: ConnectionStage | str) -> tuple[str, str]:
    raw = stage.value if isinstance(stage, ConnectionStage) else str(stage).strip().lower()
    canonical = _STAGE_MAP.get(raw, raw if raw in ONBOARDING_STAGES else "discovering")
    return canonical, raw


def _invoke_stage_callback(
    cb: Callable[..., Any] | None,
    stage: str,
    detail: str,
    error: Any = None,
    bg_tasks: set[asyncio.Task[Any]] | None = None,
) -> None:
    if cb is None:
        return
    try:
        sig = inspect.signature(cb)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_varargs or len(pos_params) >= 3:
            res = cb(stage, detail, error)
        elif len(pos_params) == 2:
            res = cb(stage, detail)
        elif len(pos_params) == 1:
            res = cb(stage)
        else:
            res = cb()
        if inspect.isawaitable(res):
            try:
                loop = asyncio.get_running_loop()
                task = loop.create_task(res)
                if bg_tasks is not None:
                    bg_tasks.add(task)
                    task.add_done_callback(bg_tasks.discard)
            except RuntimeError:
                pass
    except Exception as exc:
        logger.debug("Onboarding stage callback failed: %r", exc)


class BleOnboardingManager:
    """Tracks live BLE MD-TS pairing + Home Wi-Fi provisioning state and executes onboarding flows."""

    def __init__(self, *, max_history: int = 40) -> None:
        self.stage: str = "idle"
        self.stage_detail: str = "Ready for BLE pairing"
        self.stage_history: list[dict[str, Any]] = []
        self.active: bool = False
        self.manual_wifi_required: bool = False
        self.last_error: str = ""
        self._max_history = max_history
        self._last_softap_credentials: dict[str, Any] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _record_stage(self, stage: str, detail: str, *, raw_stage: str | None = None) -> None:
        self.stage = stage
        self.stage_detail = detail or stage
        entry = {
            "ts": round(time.time(), 3),
            "stage": stage,
            "raw_stage": raw_stage or stage,
            "detail": self.stage_detail,
        }
        if (
            not self.stage_history
            or self.stage_history[-1]["stage"] != entry["stage"]
            or self.stage_history[-1]["detail"] != entry["detail"]
        ):
            self.stage_history.append(entry)
            if len(self.stage_history) > self._max_history:
                self.stage_history = self.stage_history[-self._max_history :]

    def reset(self) -> None:
        """Reset onboarding status back to idle (when not actively running)."""
        if self.active:
            return
        self.stage = "idle"
        self.stage_detail = "Ready for BLE pairing"
        self.stage_history = []
        self.manual_wifi_required = False
        self.last_error = ""

    def status(self) -> dict[str, Any]:
        """Return safe, JSON-serializable onboarding status (never includes plaintext passwords)."""
        return {
            "active": self.active,
            "stage": self.stage,
            "stage_detail": self.stage_detail,
            "manual_wifi_required": self.manual_wifi_required,
            "last_error": self.last_error,
            "stage_history": list(self.stage_history),
            "softap_credentials": _mask_credentials(self._last_softap_credentials),
            "md_ts_identity": DEFAULT_IDENTITY_STORE.summary_dict(),
        }

    async def pair_and_provision_wifi(
        self,
        ssid: str,
        password: str = "",
        *,
        ble_address: str = "",
        wifi_interface: str | None = None,
        wait_for_button_sec: float = 35.0,
        simulator: Any = None,
        on_stage: Callable[..., Any] | None = None,
        client_cls: type[AsyncNebiClient] = AsyncNebiClient,
    ) -> tuple[dict[str, Any], AsyncNebiClient | None]:
        """Run BLE MD-TS pairing + Home Wi-Fi onboarding via `AsyncNebiClient.pair_ble_and_provision_home_wifi`.

        On Linux hosts without `nmcli` when not already connected to Beni's SoftAP subnet (`192.168.7.x`),
        gracefully completes BLE pairing to fetch SoftAP credentials and returns `manual_wifi_required=True`
        with safe redacted status instead of failing on a missing `nmcli` binary.
        """
        if self.active:
            raise RuntimeError("BLE onboarding is already in progress")

        self.active = True
        self.manual_wifi_required = False
        self.last_error = ""
        self.stage_history = []

        def _handle_stage(stage: ConnectionStage | str, detail: str = "", error: Any = None) -> None:
            canonical, raw = _normalize_stage(stage)
            msg = detail or canonical
            self._record_stage(canonical, msg, raw_stage=raw)
            _invoke_stage_callback(on_stage, canonical, msg, error, self._bg_tasks)

        try:
            is_sim = bool(simulator is not None or (ble_address or "").startswith(SIM_BLE_PREFIX))

            # Graceful fallback on hosts without OS Wi-Fi switching (e.g. Linux without nmcli)
            if not is_sim:
                wifi_switch = _os_wifi_switch_info()
                if not wifi_switch["supported"]:
                    ap_if = await find_interface_for_subnet_async(SOFTAP_SUBNET)
                    if ap_if is None:
                        creds, _store, _robot_pub = await ble_fetch_softap(
                            ble_mock=None,
                            identity_store=None,
                            security_mode="auto",
                            ble_address=ble_address or None,
                            connect_timeout=8.0,
                            country_code="US",
                            wait_for_button_sec=wait_for_button_sec,
                            emit=_handle_stage,
                        )
                        creds_dict = creds.to_dict()
                        self._last_softap_credentials = creds_dict
                        self.manual_wifi_required = True
                        detail = (
                            f"BLE pairing succeeded for '{creds.ssid}', but automatic OS Wi-Fi switching "
                            "is unavailable on this host (nmcli not installed)."
                        )
                        _handle_stage("manual_wifi_required", detail, None)
                        return (
                            {
                                "ok": True,
                                "manual_wifi_required": True,
                                "stage": self.stage,
                                "ssid": ssid,
                                "softap_ssid": creds.ssid,
                                "softap_credentials": _mask_credentials(creds_dict),
                                "md_ts_established": bool(creds.md_ts_established),
                                "message": (
                                    f"Bluetooth MD-TS pairing succeeded for '{creds.ssid}', but this host has no "
                                    f"NetworkManager (nmcli) to auto-switch Wi-Fi. Join Beni's hotspot manually or "
                                    f"use the Mondo app to move Beni onto '{ssid}', then reconnect on Home Wi-Fi."
                                ),
                                "onboarding": self.status(),
                            },
                            None,
                        )

            wifi_switch = _os_wifi_switch_info()
            identity_store = MdTsIdentityStore(in_memory=True) if is_sim else None
            summary, lan_client = await client_cls.pair_ble_and_provision_home_wifi(
                ssid,
                password,
                security=2 if password else 0,
                ble_address=ble_address or None,
                wifi_interface=wifi_interface,
                switch_os_wifi=bool(wifi_switch["supported"]) and not is_sim,
                connect_lan_after=True,
                wait_for_button_sec=wait_for_button_sec,
                identity_store=identity_store,
                simulator=simulator,
                on_stage=_handle_stage,
            )

            raw_creds = summary.get("softap_credentials") or summary.get("ble_credentials")
            if isinstance(raw_creds, dict):
                self._last_softap_credentials = dict(raw_creds)

            lan_ip = str(summary.get("lan_ip") or summary.get("ipv4") or (lan_client.host if lan_client else ""))
            if self.stage != "connected":
                _handle_stage("connected", f"Home Wi-Fi '{ssid}' provisioned ({lan_ip})", None)

            safe_summary = dict(summary)
            if isinstance(safe_summary.get("softap_credentials"), dict):
                safe_summary["softap_credentials"] = _mask_credentials(safe_summary["softap_credentials"])
            if isinstance(safe_summary.get("ble_credentials"), dict):
                safe_summary["ble_credentials"] = _mask_credentials(safe_summary["ble_credentials"])

            result = {
                "ok": True,
                "manual_wifi_required": False,
                "stage": self.stage,
                **safe_summary,
                "ssid": ssid,
                "lan_ip": lan_ip,
                "onboarding": self.status(),
            }
            return result, lan_client
        except Exception as exc:
            self.last_error = str(exc)
            _handle_stage("error", str(exc), exc)
            raise
        finally:
            self.active = False
