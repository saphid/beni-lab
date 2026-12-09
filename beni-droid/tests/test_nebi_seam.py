"""Contract with nebi 0.2.0: the seam `motor_link` relies on. Fails loudly when nebi changes it.

`motor_link.motor_client_class` overrides `AsyncNebiClient._build_transports` and swaps `client.ucp` for a
`ThreadedUcpClient` (nebi's `UcpClient` on MotionCore's motor loop). That is only safe while every use nebi makes of
`client.ucp` / the UCP session outside `transport/ucp.py` is one the facade marshals. This test pins that list by
scanning nebi's source, and pins the private attributes the endpoint reads.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nebi
from nebi.client import AsyncNebiClient
from nebi.transport.ucp import UcpClient, UcpEndpointSession

from beni_droid.motion_core import MotionCore
from beni_droid.motor_link import SessionFacade, ThreadedUcpClient, motor_client_class

NEBI_ROOT = Path(nebi.__file__).parent

# Every `self.ucp.X`, `ucp.X` (a session from the getter) and `sess.X` (client.py's metrics alias) outside the transport.
EXPECTED_SEAM = {
    "client": {"close", "connect", "connected", "degraded", "rx_silence_ms", "session"},
    "session": {"rtt_ms", "video_fps", "video_kbps", "video_frames_rx", "audio_frames_rx", "send_joystick_word",
                "send_zenoh_frame", "tx_window_full"},
}


def _scan() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {"client": set(), "session": set()}
    for path in NEBI_ROOT.rglob("*.py"):
        rel = path.relative_to(NEBI_ROOT).as_posix()
        if rel.startswith("sim/") or rel in ("transport/ucp.py", "transport/__init__.py", "transport/zenoh_bus.py"):
            continue  # robot-side simulator; the transport itself; zenoh_bus's `sess` is the Zenoh session
        src = path.read_text(encoding="utf-8")
        for m in re.finditer(r"\bself\.ucp\.session\.([A-Za-z_]\w*)", src):
            found["session"].add(m.group(1))
        for m in re.finditer(r"\bself\.ucp\.([A-Za-z_]\w*)", src):
            found["client"].add(m.group(1))
        for m in re.finditer(r"(?<![\w.])(?:ucp|sess)\.([A-Za-z_]\w*)", src):
            found["session"].add(m.group(1))
    found["session"] -= {"py", "UcpServer"}  # module paths in docstrings
    return found


def test_nebi_is_the_pinned_version() -> None:
    assert importlib.metadata.version("nebi-lib") == "0.2.0"
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert '"nebi-lib==0.2.0"' in pyproject


def test_nebi_ucp_seam_is_exactly_what_the_facade_marshals() -> None:
    assert _scan() == EXPECTED_SEAM, "nebi's use of client.ucp / the UCP session changed: review motor_link before upgrading"
    ep = ThreadedUcpClient(SimpleNamespace(motor_ident=None), "127.0.0.1", 9)
    for name in EXPECTED_SEAM["client"]:
        assert hasattr(ep, name), name
    for name in EXPECTED_SEAM["session"]:
        assert hasattr(SessionFacade, name), name
    assert hasattr(SessionFacade, "send_audio_frame")  # nebi's audio controller holds the getter (unused in 0.2.0)


def test_private_nebi_attributes_the_endpoint_relies_on() -> None:
    params = inspect.signature(UcpClient.__init__).parameters
    for kw in ("host", "port", "on_video_frame", "on_audio_frame", "on_zenoh_frame", "bind_interface", "local_ip",
               "heartbeat_timeout", "degraded_silence_sec", "on_link_lost", "on_degraded_change"):
        assert kw in params, kw
    assert set(inspect.signature(UcpClient.connect).parameters) >= {"timeout", "retries", "reset_first"}
    c = UcpClient("127.0.0.1", 9)
    for attr in ("_connected", "_transport", "degraded", "session", "_send_raw"):
        assert hasattr(c, attr), attr
    s = c.session
    assert isinstance(s, UcpEndpointSession)
    for attr in ("_send_datagram", "_tx_window", "joystick_word", "send_joystick_word", "send_heartbeat_probe", "send_ack_only",
                 "handle_datagram", "rtt_ms", "liveview_enabled"):
        assert hasattr(s, attr), attr
    # handle_datagram ACKs every datagram with a reliable segment through send_ack_only -> send_heartbeat_probe,
    # which carries session.joystick_word: the reason the session must live on the motor thread.
    assert "send_ack_only" in inspect.getsource(UcpEndpointSession.handle_datagram)
    assert "joystick_word" in inspect.getsource(UcpEndpointSession.send_heartbeat_probe)
    for name in ("_build_transports", "_get_ucp_session", "_handle_video_frame", "_handle_audio_frame", "_handle_zenoh_ucp_frame",
                 "_on_ucp_link_lost", "_on_ucp_degraded_change"):
        assert callable(getattr(AsyncNebiClient, name, None)), name
    assert "self.ucp = UcpClient(" in inspect.getsource(AsyncNebiClient._build_transports)


def test_motor_client_class_puts_the_endpoint_on_the_core() -> None:
    core = MotionCore(SimpleNamespace(connected=False, client=None, connection_gen=0, is_physical=False))
    try:
        cls = motor_client_class(core)
        client = cls(host="127.0.0.1", ucp_port=9)
        assert isinstance(client.ucp, ThreadedUcpClient) and client.ucp.core is core
        assert client._get_ucp_session() is None  # not connected
        client._build_transports()  # reconnect / Wi-Fi handoff rebuild
        assert isinstance(client.ucp, ThreadedUcpClient) and client.ucp.core is core
    finally:
        core.close()


def test_zenoh_bus_internals_the_observation_trace_mirrors() -> None:
    """motor_link traces observation ages by replacing `ZenohTopicBus._on_zenoh_sample` (a 6-line mirror of nebi's)
    and wrapping `_dispatch_decoded`: fail loudly if either changes."""
    from nebi.transport.zenoh_bus import ZenohTopicBus

    src = inspect.getsource(ZenohTopicBus._on_zenoh_sample)
    assert "self._loop.call_soon_threadsafe(self._dispatch_decoded, key_str, topic, raw_bytes)" in src
    assert 'key_str[len(self._sub_strip) :]' in src and "sample.payload.to_bytes()" in src
    assert list(inspect.signature(ZenohTopicBus._dispatch_decoded).parameters) == ["self", "key_str", "topic", "raw_bytes"]
    assert "declare_subscriber(self._sub_wildcard, self._on_zenoh_sample)" in inspect.getsource(ZenohTopicBus)
    from nebi.telemetry import apply_topic_message

    assert "t.topic_ts[topic] = time.monotonic()" in inspect.getsource(apply_topic_message)


def test_nebi_latch_saves_are_disabled_for_motor_owned_clients(tmp_path: Any, monkeypatch: Any) -> None:
    """MotionCore alone persists the stand/fold latch (on confirmed sends). nebi's MotionController saves the latch it
    REQUESTS through the module attribute `nebi.domains.motion.save_latch`; motor_client_class replaces it with a
    no-op. Pin both: the name nebi calls, and that a nebi stand/fold request no longer touches the store."""
    import asyncio

    import nebi.domains.motion as nebi_motion
    from nebi.domains.motion import MotionController
    from nebi.latch import load_latch
    from nebi.latch import save_latch as real_save

    src = inspect.getsource(MotionController._set_stand_fold_bit) + inspect.getsource(MotionController._reconcile_latch)
    assert src.count("save_latch(self.latch_key") == 2  # nebi calls the module-level name (what we replace)
    assert "from nebi.latch import load_latch, save_latch" in inspect.getsource(nebi_motion)
    monkeypatch.setenv("PYNEBI_LATCH_FILE", str(tmp_path / "latch.json"))
    real_save("robot-a", True)
    core = MotionCore(SimpleNamespace(connected=False, client=None, connection_gen=0, is_physical=False))
    try:
        motor_client_class(core)
        assert getattr(nebi_motion.save_latch, "beni_disabled", False)
        mc = MotionController(SimpleNamespace(is_open=False, publish=lambda *a, **k: 0))  # type: ignore[arg-type]
        mc.latch_key = "robot-a"
        asyncio.run(mc._set_stand_fold_bit(False, nebi_motion.PostureCmd.HOLD, frames=1))
        assert load_latch("robot-a") is True  # nebi's request did not change the confirmed store
    finally:
        core.close()


def test_asyncio_datagram_transport_internals_the_endpoint_relies_on() -> None:
    """ThreadedUcpClient._never_queue sends on the transport's socket directly (asyncio queues on EAGAIN and sends
    later): pin the private attributes it uses and the queueing it replaces."""
    from asyncio import selector_events

    src = inspect.getsource(selector_events._SelectorDatagramTransport.sendto)
    assert "self._sock.send(data)" in src and "self._sock.sendto(data, addr)" in src and "self._buffer.append" in src
    assert "self._address = address" in inspect.getsource(selector_events._SelectorDatagramTransport.__init__)
