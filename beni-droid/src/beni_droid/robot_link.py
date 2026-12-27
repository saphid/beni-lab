"""Clean Beni connection & media manager (Simulator + Auto-Hunting Real Robot with direct-UCP fallback)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import socket
import time
from collections.abc import Callable
from typing import Any

from nebi.client import AsyncNebiClient
from nebi.network import discover_robots, list_network_interfaces
from nebi.network.interfaces import find_interface_for_subnet_async
from nebi.types import SOFTAP_HOST, SOFTAP_SUBNET, USB_NCM_HOST, USB_NCM_SUBNET, ConnectionFlow, ConnectionStage

from beni_droid.ble_onboarding import (
    DEFAULT_SCANNER_URL,
    SIM_BLE_PREFIX,
    BleOnboardingManager,
    _invoke_stage_callback,
    check_scanner_owner,
    request_scanner_release,
)
from beni_droid.camera_frame import StampedVideoStreamHub
from beni_droid.sdk_protocol import (
    NAV_FLAG_OBSTACLE_AVOIDANCE,
    summarize_hms_alerts,
)
from beni_droid.telemetry_fields import motion_telemetry

logger = logging.getLogger(__name__)


def fail_soft_render(sim: Any) -> Any:
    """nebi 0.2.0's simulator renders the FPV frame inside its 25 Hz loop, which only catches CancelledError: one
    renderer exception (PIL `rounded_rectangle` raises "y1 must be greater than or equal to y0" for the sim person
    seen sideways during a roll flip) kills physics, video AND telemetry for the rest of the session, freezing every
    telemetry field at its last value (e.g. roll 60 deg -> the tilt interlock). Keep the loop alive: on a render
    error reuse the last good frame and detections (logged once per simulator)."""
    render = sim.render_fpv_frame
    state = {"logged": False}

    def _render(sim_t: float) -> Any:
        sim.beni_sim_t = sim_t  # the simulation time of the last frame (follow log ground truth)
        try:
            return render(sim_t)
        except Exception as exc:
            last = getattr(sim, "last_rgb_frame", None)
            if last is None:
                raise
            if not state["logged"]:
                state["logged"] = True
                logger.warning("nebi simulator render failed (%r): reusing the last frame", exc)
            return last

    sim.render_fpv_frame = _render
    return sim

_CONNECTION_BREAK_STAGES = frozenset(
    s.value
    for s in ConnectionStage
    if s.name in ("RECONNECTING", "DEGRADED", "DISCONNECTED", "FAILED", "ERROR", "LOST")
)


def _pick_free_port(start: int, *, udp: bool = False) -> int:
    kind = socket.SOCK_DGRAM if udp else socket.SOCK_STREAM
    for port in range(start, start + 60):
        with socket.socket(socket.AF_INET, kind) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


async def _tcp_probe(host: str, port: int = 8010, *, local_ip: str | None = None, timeout: float = 0.6) -> bool:
    """Fast TCP probe to check if a physical Beni HTTP config daemon is reachable."""
    try:
        kwargs: dict[str, Any] = {}
        if local_ip:
            kwargs["local_addr"] = (local_ip, 0)
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, **kwargs), timeout=timeout)
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        return True
    except Exception:
        return False


class DroidRobotLink:
    """Owns the active `AsyncNebiClient`, optional `MockNebiRobot`, FPV video hub, and robot mic tap."""

    def __init__(
        self,
        *,
        on_robot_pcm: Callable[[bytes], Any] | None = None,
        on_reconnected: Callable[[], Any] | None = None,
        scanner_url: str = DEFAULT_SCANNER_URL,
        simulator_only: bool = False,
    ) -> None:
        # Sim-only links refuse every physical connection path (dev boot / smoke / offline tests).
        self.simulator_only = bool(simulator_only)
        # Bumped on every client attach/detach so long-running owners can pin "this connection".
        self.connection_gen: int = 0
        self.client: AsyncNebiClient | None = None
        self.simulator: Any = None  # MockNebiRobot when running in simulator mode
        self.motion_core: Any = None  # MotionCore (set by DroidExecutor): the only writer of motion axes
        self._client_classes: dict[int, type[AsyncNebiClient]] = {}
        self.last_disconnect_neutral: bool | None = None  # was a neutral word confirmed before the last disconnect
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        # Dates every published JPEG (`get_latest_frame`): depth refuses an old view the hub keeps serving.
        self.video_hub = StampedVideoStreamHub(on_keyframe_needed=self._schedule_keyframe_request)
        self.active_flow: str = "disconnected"
        self.stage: str = ConnectionStage.DISCONNECTED.value
        self.stage_detail: str = "Not connected"
        self.last_error: str = ""
        self._direct_ucp_plaintext: bool = False
        self.scanner_url: str = scanner_url
        self.scanner_state: dict[str, Any] = {
            "reachable": False,
            "owns_physical": False,
            "flow": "",
            "scanning": False,
            "host": "",
        }
        self.onboarding = BleOnboardingManager()
        self._on_robot_pcm = on_robot_pcm
        self._on_reconnected = on_reconnected
        self._unsub_pcm: Callable[[], None] | None = None
        self._robot_mic_listening: bool = False
        self._mic_started_ts: float = 0.0
        self._lock = asyncio.Lock()
        self._mic_lock = asyncio.Lock()

    @property
    def direct_ucp_plaintext(self) -> bool:
        """Auto-clear false plaintext latch as soon as Zenoh telemetry or MD-TS arrives."""
        if not self._direct_ucp_plaintext:
            return False
        if self.client is not None and (
            bool(getattr(self.client, "md_ts_active", False))
            or int(getattr(getattr(getattr(self.client, "telemetry", None), "link", None), "zenoh_rx_msgs", 0) or 0) > 0
        ):
            self._direct_ucp_plaintext = False
            return False
        return True

    @direct_ucp_plaintext.setter
    def direct_ucp_plaintext(self, value: bool) -> None:
        self._direct_ucp_plaintext = bool(value)

    @property
    def connected(self) -> bool:
        return bool(self.client is not None and self.client.connected)

    @property
    def is_physical(self) -> bool:
        return self.connected and self.active_flow != ConnectionFlow.SIMULATOR.value

    def _is_intercom_stalled(self, st: dict[str, Any]) -> bool:
        """True if intercom reports active but received no RX frames for >8s (or 0 frames >8s after start)."""
        rx_age = st.get("rx_age_s")
        if rx_age is not None and float(rx_age) > 8.0:
            return True
        if (
            rx_age is None
            and int(st.get("rx_frames") or 0) == 0
            and self._mic_started_ts > 0.0
            and (time.monotonic() - self._mic_started_ts) > 8.0
        ):
            return True
        return False

    @property
    def robot_mic_listening(self) -> bool:
        if not (self._robot_mic_listening and self.connected and bool(self.client and self.client.intercom.active)):
            return False
        # Detect wedged intercom after failed auto-reconnect restore (active=True but no RX frames for >8s!)
        st = self.client.intercom.status() if hasattr(self.client.intercom, "status") else {}
        if self._is_intercom_stalled(st):
            return False
        return True

    def _on_stage(self, stage: ConnectionStage | str, detail: str = "", _error: Any = None) -> None:
        prev = self.stage
        stage_val = stage.value if isinstance(stage, ConnectionStage) else str(stage)
        self.stage = stage_val
        # The SDK's auto-reconnect rebuilds the transport under the SAME client object: treat entering a
        # reconnecting/degraded/disconnected stage as a new connection generation so pinned owners abort.
        if stage_val != prev and stage_val in _CONNECTION_BREAK_STAGES:
            self.connection_gen += 1
        self.stage_detail = detail or stage_val
        # Notify runtime on auto-reconnect recovery so blue eyes, exclusive control & mic re-arm immediately!
        if (
            stage_val == ConnectionStage.CONNECTED.value
            and prev in (ConnectionStage.RECONNECTING.value, ConnectionStage.DEGRADED.value)
            and self._on_reconnected is not None
        ):
            try:
                res = self._on_reconnected()
                if asyncio.iscoroutine(res):
                    loop = asyncio.get_running_loop()
                    task = loop.create_task(res)
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)
            except Exception as exc:
                logger.debug("on_reconnected callback failed: %s", exc)

    def _schedule_keyframe_request(self) -> None:
        """Sync callback for VideoStreamHub that safely schedules async keyframe request."""
        if self.client is None or not self.client.connected:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._request_keyframe())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _request_keyframe(self) -> None:
        if self.client is not None and self.client.connected:
            with contextlib.suppress(Exception):
                await self.client.camera.request_keyframe()

    def client_class(self) -> type[AsyncNebiClient]:
        """nebi client class for every connect path: with a MotionCore, nebi's UCP endpoint lives on its motor loop
        (`motor_link.motor_client_class`), so one thread owns the wire. Without one, plain nebi (no motion possible:
        MotionCore never finds a motor-owned endpoint)."""
        core = self.motion_core
        if core is None:
            return AsyncNebiClient
        cls = self._client_classes.get(id(core))
        if cls is None:
            from beni_droid.motor_link import motor_client_class

            cls = motor_client_class(core)
            self._client_classes = {id(core): cls}
        return cls

    def _attach_client(self, client: AsyncNebiClient, *, plaintext: bool = False) -> None:
        self.connection_gen += 1
        self.client = client
        self.direct_ucp_plaintext = plaintext
        self.video_hub.reset_decoder()
        client.add_video_listener(self.video_hub.on_h265_access_unit)
        client.add_stage_listener(self._on_stage)

    async def probe_physical_beni(self) -> dict[str, str] | None:
        """Fast non-disruptive probe for a live physical Beni on USB-C, SoftAP, or Home LAN.

        Respects single-owner coordination with `beni-scanner`: if `beni-scanner` actively owns
        physical Beni, records `self.scanner_state` and yields (`return None`).
        """
        if self.simulator_only:
            return None
        self.scanner_state = await check_scanner_owner(self.scanner_url)
        if self.scanner_state.get("owns_physical"):
            logger.debug(
                "Yielding physical Beni to beni-scanner (flow=%s host=%s scanning=%s)",
                self.scanner_state.get("flow"),
                self.scanner_state.get("host"),
                self.scanner_state.get("scanning"),
            )
            return None

        if self.onboarding.active:
            return None

        # 1. USB-C Ethernet-over-USB (192.168.123.1)
        usb_if = await find_interface_for_subnet_async(USB_NCM_SUBNET)
        if usb_if is not None and await _tcp_probe(USB_NCM_HOST, 8010, local_ip=usb_if.ipv4, timeout=0.5):
            return {"flow": ConnectionFlow.USB_NCM.value, "host": USB_NCM_HOST, "bind_interface": usb_if.name}

        # 2. SoftAP routed via gateway/bridge (e.g. a Raspberry Pi bridge routing 192.168.7.0/24) or direct local Wi-Fi
        if await _tcp_probe(SOFTAP_HOST, 8010, local_ip=None, timeout=0.6):
            return {"flow": ConnectionFlow.SOFTAP.value, "host": SOFTAP_HOST, "bind_interface": ""}
        ap_if = await find_interface_for_subnet_async(SOFTAP_SUBNET)
        if ap_if is not None and await _tcp_probe(SOFTAP_HOST, 8010, local_ip=ap_if.ipv4, timeout=0.7):
            return {"flow": ConnectionFlow.SOFTAP.value, "host": SOFTAP_HOST, "bind_interface": ap_if.name}

        # 3. Home Wi-Fi LAN discovery (mDNS / broadcast)
        try:
            robots = await discover_robots(include_ble=False, include_lan=True, timeout=1.2)
            for r in robots:
                host = getattr(r, "host", "")
                flow = str(getattr(r, "flow", "")).lower()
                if host and host not in ("127.0.0.1", "localhost") and flow != ConnectionFlow.SIMULATOR.value:
                    return {"flow": ConnectionFlow.LAN_STA.value, "host": host, "bind_interface": ""}
        except Exception:
            pass
        return None

    async def take_control_from_scanner(self) -> dict[str, Any]:
        """Ask `beni-scanner` to release physical Beni, probe for the robot, and connect."""
        if self.simulator_only:
            return {
                "ok": False,
                "released": False,
                "found": None,
                "connected": self.connected,
                "connection": self.status(),
                "detail": "simulator-only mode: refusing scanner takeover",
            }
        release = await request_scanner_release(self.scanner_url)
        if release.get("released"):
            await asyncio.sleep(0.15)

        self.scanner_state = await check_scanner_owner(self.scanner_url)
        if self.scanner_state.get("owns_physical"):
            return {
                "ok": False,
                "released": bool(release.get("released")),
                "release": release,
                "scanner_state": dict(self.scanner_state),
                "found": None,
                "connected": self.connected,
                "connection": self.status(),
                "detail": "beni-scanner still owns physical Beni after disconnect request",
            }

        found = await self.probe_physical_beni()
        if found is None:
            return {
                "ok": False,
                "released": bool(release.get("released")),
                "release": release,
                "scanner_state": dict(self.scanner_state),
                "found": None,
                "connected": self.connected,
                "connection": self.status(),
                "detail": "No physical Beni detected after scanner release",
            }

        try:
            conn_status = await self.connect_robot(
                flow=found["flow"],
                host=found["host"],
                bind_interface=found.get("bind_interface", ""),
            )
            return {
                "ok": bool(conn_status.get("connected")),
                "released": bool(release.get("released")),
                "release": release,
                "scanner_state": dict(self.scanner_state),
                "found": found,
                "connected": self.connected,
                "connection": conn_status,
            }
        except Exception as exc:
            return {
                "ok": False,
                "released": bool(release.get("released")),
                "release": release,
                "scanner_state": dict(self.scanner_state),
                "found": found,
                "connected": self.connected,
                "connection": self.status(),
                "error": str(exc),
                "detail": str(exc),
            }

    async def pair_ble_and_provision_wifi(
        self,
        ssid: str,
        password: str = "",
        ble_address: str = "",
        use_simulator_ble: bool = False,
        on_stage: Callable[..., Any] | None = None,
        *,
        wifi_interface: str | None = None,
        wait_for_button_sec: float = 35.0,
    ) -> dict[str, Any]:
        """Run one-time BLE MD-TS pairing + Home Wi-Fi onboarding and attach the resulting LAN client."""
        is_sim = bool(use_simulator_ble or (ble_address or "").startswith(SIM_BLE_PREFIX))
        if self.simulator_only and not is_sim:
            raise RuntimeError("simulator-only mode: refusing physical BLE pairing")

        async with self._lock:
            if is_sim:
                await self._disconnect_client_locked()
                if self.simulator is None or not getattr(self.simulator, "running", False):
                    from nebi.simulator import MockNebiRobot

                    up = _pick_free_port(19017, udp=True)
                    hp = _pick_free_port(18090, udp=False)
                    sim = fail_soft_render(MockNebiRobot(host="127.0.0.1", ucp_port=up, http_port=hp))
                    await sim.start()
                    self.simulator = sim
                sim_target = self.simulator
            else:
                await self._disconnect_locked()
                sim_target = None

        bg_tasks: set[asyncio.Task[Any]] = set()

        def _stage_bridge(stage: str, detail: str = "", error: Any = None) -> None:
            self._on_stage(stage, detail, error)
            _invoke_stage_callback(on_stage, stage, detail, error, bg_tasks)

        try:
            summary, lan_client = await self.onboarding.pair_and_provision_wifi(
                ssid,
                password,
                ble_address=ble_address,
                wifi_interface=wifi_interface,
                wait_for_button_sec=wait_for_button_sec,
                simulator=sim_target,
                on_stage=_stage_bridge,
                client_cls=self.client_class(),
            )
        except Exception as exc:
            self.last_error = str(exc)
            self.stage = ConnectionStage.ERROR.value
            self.stage_detail = str(exc)
            raise

        if lan_client is not None:
            async with self._lock:
                self._attach_client(lan_client, plaintext=False)
                self.active_flow = (
                    ConnectionFlow.SIMULATOR.value
                    if is_sim
                    else (lan_client.flow or ConnectionFlow.LAN_STA.value)
                )
                self.stage = ConnectionStage.CONNECTED.value
                self.stage_detail = f"Connected via {self.active_flow} ({lan_client.host})"
                self.last_error = ""

        return {
            **summary,
            "connected": self.connected,
            "connection": self.status(),
        }

    def get_latest_jpeg(self) -> bytes | None:
        """Return the latest decoded JPEG frame bytes from `video_hub` (or `simulator.last_rgb_frame` fallback)."""
        if self.video_hub.frames_decoded > 0 and self.video_hub.latest_jpeg:
            return self.video_hub.latest_jpeg
        sim_frame = getattr(self.simulator, "last_rgb_frame", None) if self.simulator is not None else None
        if sim_frame is not None:
            try:
                buf = io.BytesIO()
                sim_frame.save(buf, format="JPEG", quality=82)
                return buf.getvalue()
            except Exception as exc:
                logger.debug("Failed to encode simulator.last_rgb_frame to JPEG: %r", exc)
        return None

    def get_latest_frame(self) -> tuple[bytes, float] | tuple[None, None]:
        """The latest camera JPEG with the `time.monotonic()` it was made: `video_hub.latest_frame` (stamped at its JPEG
        encode), else a `simulator.last_rgb_frame` encoded and stamped now (the simulator renders it at 25 Hz), else
        (None, None). Same source order as `get_latest_jpeg`; the bytes are exactly the dated frame."""
        frame = self.video_hub.latest_frame
        if frame is not None:
            return frame
        sim_frame = getattr(self.simulator, "last_rgb_frame", None) if self.simulator is not None else None
        if sim_frame is not None:
            try:
                made = time.monotonic()
                buf = io.BytesIO()
                sim_frame.save(buf, format="JPEG", quality=82)
                return buf.getvalue(), made
            except Exception as exc:
                logger.debug("Failed to encode simulator.last_rgb_frame to JPEG: %r", exc)
        return None, None

    async def connect_simulator(self) -> dict[str, Any]:
        """Start an isolated in-process `MockNebiRobot` on free ports and connect."""
        async with self._lock:
            await self._disconnect_locked()
            from nebi.simulator import MockNebiRobot

            ucp_port = _pick_free_port(19017, udp=True)
            http_port = _pick_free_port(18090, udp=False)
            sim = fail_soft_render(MockNebiRobot(host="127.0.0.1", ucp_port=ucp_port, http_port=http_port))
            await sim.start()
            self.simulator = sim
            client = await self.client_class().connect_flow(
                ConnectionFlow.SIMULATOR,
                simulator=sim,
                auto_reconnect=True,
                on_stage=self._on_stage,
            )
            self._attach_client(client, plaintext=False)
            self.active_flow = ConnectionFlow.SIMULATOR.value
            self.last_error = ""
            return self.status()

    async def connect_robot(
        self,
        *,
        flow: str = "auto",
        host: str = "",
        ucp_port: int = 9007,
        bind_interface: str = "",
        ble_address: str = "",
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Connect to physical Beni via LAN STA, SoftAP, USB-NCM, Auto cascade, or BLE.

        Automatically falls back to direct UCP plaintext mode (50 Hz motion + stunts + 60 fps
        FPV video) when physical Beni has not yet completed BLE MD-TS pairing.
        """
        norm_flow = (flow or "auto").strip().lower()
        if self.simulator_only and norm_flow != "simulator":
            raise RuntimeError(f"simulator-only mode: refusing physical connect (flow={norm_flow!r})")
        async with self._lock:
            await self._disconnect_locked()
            if norm_flow == "simulator":
                from nebi.simulator import MockNebiRobot

                up = _pick_free_port(19017, udp=True)
                hp = _pick_free_port(18090, udp=False)
                sim = fail_soft_render(MockNebiRobot(host="127.0.0.1", ucp_port=up, http_port=hp))
                await sim.start()
                self.simulator = sim
                client = await self.client_class().connect_flow(
                    ConnectionFlow.SIMULATOR, simulator=sim, auto_reconnect=True, on_stage=self._on_stage
                )
                self._attach_client(client, plaintext=False)
                self.active_flow = ConnectionFlow.SIMULATOR.value
                self.last_error = ""
                return self.status()

            if norm_flow == "auto" and not host:
                found = await self.probe_physical_beni()
                if found is not None:
                    norm_flow = found["flow"]
                    host = found["host"]
                    bind_interface = bind_interface or found["bind_interface"]

            if norm_flow == "softap" and not bind_interface:
                # Only bind a local 192.168.7.x interface if default OS routing (e.g. via a Pi bridge) cannot reach 192.168.7.1
                if not await _tcp_probe(SOFTAP_HOST, 8010, local_ip=None, timeout=0.45):
                    ap_if = await find_interface_for_subnet_async(SOFTAP_SUBNET)
                    if ap_if is not None:
                        bind_interface = ap_if.name

            try:
                if host and ucp_port != 9007:
                    client = self.client_class()(
                        host=host,
                        ucp_port=ucp_port,
                        bind_interface=bind_interface or None,
                        auto_reconnect=True,
                    )
                    client.add_stage_listener(self._on_stage)
                    await client.connect(timeout=timeout)
                    self.active_flow = ConnectionFlow.LAN_STA.value
                else:
                    client = await self.client_class().connect_flow(
                        norm_flow,
                        host=host or None,
                        bind_interface=bind_interface or None,
                        ble_address=ble_address or None,
                        timeout=timeout,
                        auto_reconnect=True,
                        on_stage=self._on_stage,
                    )
                    self.active_flow = client.flow
                # Detect unpaired physical sessions where MD-TS Zenoh is inactive (direct UCP video + motion only)
                is_plaintext = (
                    self.active_flow != ConnectionFlow.SIMULATOR.value
                    and not bool(client.md_ts_active)
                    and client.telemetry.link.zenoh_rx_msgs == 0
                )
                self._attach_client(client, plaintext=is_plaintext)
                if self.is_physical and not is_plaintext:
                    # Initialize official Beni-SDK joystick bits (54..55 max_speed=standard, 56..57 nav_flag=OA)
                    # and query initial HMS active fault snapshot right after connecting!
                    core = self.motion_core
                    if core is not None:  # connection defaults: only on this connection and while nobody holds motion
                        with contextlib.suppress(Exception):
                            core.set_gear("standard", conn_gen=self.connection_gen)
                            core.set_nav_flag(NAV_FLAG_OBSTACLE_AVOIDANCE, conn_gen=self.connection_gen)
                    if hasattr(client.system, "query_active_faults"):
                        with contextlib.suppress(Exception):
                            await client.system.query_active_faults(timeout=1.5)
                self.last_error = ""
                return self.status()
            except Exception as exc:
                code = getattr(exc, "code", "")
                if code in ("ZENOH_AUTH_REQUIRED", "ZENOH_TUNNEL_TIMEOUT") and norm_flow in (
                    "softap",
                    "lan_sta",
                    "usb_ncm",
                    "auto",
                ):
                    logger.info("%s on %s — retrying in direct UCP plaintext mode", code, norm_flow)
                    await asyncio.sleep(1.5)
                    target_host = host or (USB_NCM_HOST if norm_flow == "usb_ncm" else SOFTAP_HOST)
                    target_flow = ConnectionFlow.SOFTAP.value if target_host == SOFTAP_HOST else norm_flow
                    client = self.client_class()(
                        host=target_host,
                        flow=target_flow,
                        mode_label=f"{target_flow}-ucp",
                        ucp_port=ucp_port,
                        bind_interface=bind_interface or None,
                        auto_reconnect=True,
                        security_mode="plaintext",
                    )
                    client.add_stage_listener(self._on_stage)
                    try:
                        await client.connect(timeout=6.0)
                    except BaseException:
                        with contextlib.suppress(Exception):
                            await client.close()
                        raise
                    self.active_flow = target_flow
                    self._attach_client(client, plaintext=True)
                    self.last_error = ""
                    return self.status()

                self.last_error = str(exc)
                self.stage = ConnectionStage.ERROR.value
                self.stage_detail = str(exc)
                raise

    async def set_robot_mic_listening(
        self, enabled: bool, *, should_enable: Callable[[], bool] | None = None
    ) -> dict[str, Any]:
        """Start or stop streaming Beni's built-in onboard microphone array via `robot.intercom`."""
        async with self._mic_lock:
            if not self.connected or self.client is None:
                self._robot_mic_listening = False
                return {"ok": False, "listening": False, "detail": "Not connected to Beni"}

            ic = self.client.intercom
            if enabled:
                # Re-check operator intent INSIDE _mic_lock so a queued watchdog/reconnect NEVER overrides Mic Off!
                if should_enable is not None and not should_enable():
                    return {"ok": False, "listening": False, "detail": "Mic muted by operator"}
                if self._unsub_pcm is None and self._on_robot_pcm is not None:
                    self._unsub_pcm = ic.add_pcm_listener(self._on_robot_pcm)
                # If intercom reports active=True but RX stalled (e.g. failed restore after reconnect), force restart!
                st = ic.status() if hasattr(ic, "status") else {}
                if ic.active and self._is_intercom_stalled(st):
                    with contextlib.suppress(Exception):
                        await ic.stop(timeout=1.0)
                    if hasattr(ic, "detach"):
                        ic.detach()
                if not ic.active:
                    await ic.start(timeout=2.5)
                    self._mic_started_ts = time.monotonic()
                elif self._mic_started_ts == 0.0:
                    self._mic_started_ts = time.monotonic()
                ic.speaker.adopt_session()
                self._robot_mic_listening = True
                return {"ok": True, "listening": True, "intercom": ic.status()}

            self._robot_mic_listening = False
            self._mic_started_ts = 0.0
            if self._unsub_pcm is not None:
                self._unsub_pcm()
                self._unsub_pcm = None
            if ic.active and not ic.speaker.release_session():
                with contextlib.suppress(Exception):
                    await ic.stop(timeout=2.0)
            return {"ok": True, "listening": False, "intercom": ic.status()}

    async def provision_home_wifi(self, ssid: str, password: str = "") -> dict[str, Any]:
        """Move connected Beni from SoftAP onto Home Wi-Fi STA."""
        if not self.connected or self.client is None:
            raise RuntimeError("Not connected to Beni")
        return await self.client.system.provision_home_wifi(ssid=ssid, password=password, security=2 if password else 0)

    async def discover(self) -> dict[str, Any]:
        """Run LAN + SoftAP + USB-NCM discovery for reachable Beni robots."""
        if self.simulator_only:
            return {"robots": [], "interfaces": [], "simulator_only": True}
        robots, ifaces = await asyncio.gather(
            discover_robots(timeout=2.0),
            asyncio.to_thread(list_network_interfaces, include_loopback=False),
        )
        return {
            "robots": [
                {
                    "host": r.host,
                    "flow": r.flow,
                    "serial": getattr(r, "serial_number", ""),
                    "label": getattr(r, "label", r.host),
                }
                for r in robots
            ],
            "interfaces": [
                {"name": i.name, "ipv4": i.ipv4}
                for i in ifaces
                if i.ipv4 and not i.name.startswith(("docker", "br-", "veth"))
            ],
        }

    async def disconnect(self) -> dict[str, Any]:
        async with self._lock:
            await self._disconnect_locked()
            return self.status()

    async def _disconnect_client_locked(self) -> None:
        self._robot_mic_listening = False
        self.direct_ucp_plaintext = False
        if self._unsub_pcm is not None:
            self._unsub_pcm()
            self._unsub_pcm = None
        if self.client is not None:
            core = self.motion_core
            if core is not None:  # neutral frame out before the link closes (MotionCore is the only writer)
                confirmed = False
                with contextlib.suppress(Exception):
                    confirmed = bool(await core.confirm_stop("disconnect"))
                self.last_disconnect_neutral = confirmed
                if not confirmed:
                    logger.warning("disconnect: STOP requested, neutral not confirmed before closing the link")
            self.connection_gen += 1
            with contextlib.suppress(Exception):
                await self.client.close()
            self.client = None
        self.video_hub.reset_decoder()

    async def _disconnect_locked(self) -> None:
        await self._disconnect_client_locked()
        if self.simulator is not None:
            with contextlib.suppress(Exception):
                await self.simulator.stop()
            self.simulator = None
        self.active_flow = "disconnected"
        self.stage = ConnectionStage.DISCONNECTED.value
        self.stage_detail = "Disconnected"

    async def shutdown(self) -> None:
        async with self._lock:
            await self._disconnect_locked()
            await asyncio.to_thread(self.video_hub.close)

    def telemetry_summary(self) -> dict[str, Any]:
        if not self.connected or self.client is None:
            return {"connected": False}
        t = self.client.telemetry
        mt = motion_telemetry(t)
        return {
            "connected": True,
            "physical": self.is_physical,
            "direct_ucp_plaintext": self.direct_ucp_plaintext,
            "mode": self.active_flow,
            "host": self.client.host,
            "posture": t.posture_name,
            "robot_state": t.robot_state,
            "battery_soc": t.battery_soc,
            "charging": t.charging,
            "is_locked": t.is_locked,
            "docked": t.docked,
            "velocity_mps": round(t.velocity_mps, 2),
            "sport_mode": mt["sport_mode"],
            "sport_mode_label": mt["sport_mode_label"],
            "trip_odom_m": round(float(getattr(t, "trip_odom_m", 0.0) or 0.0), 3),
            "session_odom_m": round(float(getattr(t, "session_odom_m", 0.0) or 0.0), 3),
            "obstacle_cm": t.obstacle_cm,
            "height_cm": t.height_cm,
            "pos_x_m": round(t.pos_x_m, 2),
            "pos_y_m": round(t.pos_y_m, 2),
            "yaw_deg": round(t.yaw_deg, 1),
            "pitch_deg": round(t.pitch_deg, 1),
            "roll_deg": round(getattr(t, "roll_deg", 0.0), 1),
            "gimbal_pitch_deg": round(t.gimbal_pitch_deg, 1),
            "mission": f"{t.mission_name}/{t.sub_mode_name}",
            "tracking_active": t.tracking_active,
            "locked_target_id": t.locked_target_id,
            "targets": [
                {
                    "id": tg.target_id,
                    "label": tg.label,
                    "cx": round(tg.cx, 3),
                    "cy": round(tg.cy, 3),
                    "w": round(tg.width, 3),
                    "h": round(tg.height, 3),
                    "distance_m": round(tg.distance_m, 2),
                    "locked": tg.locked,
                }
                for tg in t.targets
            ],
            "video_fps": round(t.link.video_fps, 1),
            "rtt_ms": round(t.link.rtt_ms, 1),
            "eyes": self.client.eyes.eyes_status(),
            "intercom": self.client.intercom.status(),
            "hms": summarize_hms_alerts(getattr(t, "hms_alerts", None)),
        }

    def status(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "physical": self.is_physical,
            "direct_ucp_plaintext": self.direct_ucp_plaintext,
            "flow": self.active_flow,
            "stage": self.stage,
            "stage_detail": self.stage_detail,
            "host": self.client.host if self.client else "",
            "robot_mic_listening": self.robot_mic_listening,
            "last_error": self.last_error,
            "scanner_state": dict(self.scanner_state),
            "onboarding": self.onboarding.status(),
        }
