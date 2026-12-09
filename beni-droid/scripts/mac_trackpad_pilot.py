#!/usr/bin/env python3
"""Zero-dependency macOS Native Capacitive Glass Trackpad Pilot for Beni.

Reads raw 120 Hz multi-touch finger frames directly from Apple's built-in
`MultitouchSupport.framework` — NO clicking, NO cursor edge wall, NO scroll momentum,
and 0 ms hardware finger-lift deadman stop.

Streams compact 50 Hz drive packets over WebSocket to `beni-droid` (`/ws/trackpad?role=mac_glass`)
and mirrors live capacitive finger blobs to the browser `/trackpad` FPV Studio HUD.

Usage on MacBook (zero pip installs needed):
    python3 mac_trackpad_pilot.py
    python3 mac_trackpad_pilot.py --url wss://beni-host.example:8486/ws/trackpad
    BENI_TRACKPAD_URL=ws://<beni-host>:8485/ws/trackpad python3 mac_trackpad_pilot.py

Gestures (while ARMED):
    1 finger touch + drag  -> Steer direction & speed (elastic anchor-follow; lift = 0 ms stop!)
    2 fingers vertical     -> Tilt camera gimbal pitch (`ry`)
    2 fingers pinch/spread -> Adjust Beni body height (`h`)
    3-finger quick tap     -> Jump!
    4-finger tap           -> E-STOP!

Keyboard shortcuts in terminal:
    SPACE  -> Instant STOP & toggle ARMED / PAUSED
    m      -> Toggle Relative-Anchor vs Absolute-Pad-Center mode
    s / f  -> Stand / Fold (Sit)
    j      -> Jump
    1/2/3  -> Speed Gear: Soft / Standard / Sport
    q      -> Neutralize & quit
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import math
import os
import select
import signal
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.parse
from typing import Any

DEFAULT_WS_URL = os.environ.get("BENI_TRACKPAD_URL", "ws://127.0.0.1:8485/ws/trackpad?role=mac_glass")
DEFAULT_ANCHOR_RADIUS = 0.24  # fraction of glass width/height for 100% speed


# ---------------------------------------------------------------------------
# Pure-Python minimal RFC 6455 WebSocket client (zero external dependencies)
# ---------------------------------------------------------------------------


class SimpleWebSocket:
    """Minimal blocking/threaded RFC 6455 text WebSocket client with TCP_NODELAY."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self.connected = False

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self.url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self.timeout)
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if use_tls:
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"{host}:{port}" if parsed.port else host
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_hdr}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("WebSocket handshake closed before headers")
            buf += chunk
        header_part = buf.split(b"\r\n\r\n", 1)[0].decode("latin1")
        status_line = header_part.splitlines()[0]
        if " 101 " not in status_line:
            sock.close()
            raise ConnectionError(f"WebSocket upgrade rejected: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept not in header_part:
            sock.close()
            raise ConnectionError("Invalid Sec-WebSocket-Accept in handshake")

        sock.settimeout(0.05)
        self._sock = sock
        self.connected = True

    def send_text(self, text: str) -> None:
        if not self.connected or self._sock is None:
            return
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x81])
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self._lock:
            if self._sock is not None:
                self._sock.sendall(bytes(header) + masked)

    def send_json(self, obj: dict[str, Any]) -> None:
        self.send_text(json.dumps(obj, separators=(",", ":")))

    def drain_incoming(self) -> list[str]:
        """Non-blocking drain of incoming frames (handles server pings)."""
        if not self.connected or self._sock is None:
            return []
        messages: list[str] = []
        try:
            while True:
                head = self._recv_exact(2)
                if not head:
                    break
                opcode = head[0] & 0x0F
                masked = bool(head[1] & 0x80)
                length = head[1] & 0x7F
                if length == 126:
                    length = struct.unpack("!H", self._recv_exact(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", self._recv_exact(8))[0]
                mask = self._recv_exact(4) if masked else b""
                data = self._recv_exact(length) if length else b""
                if masked:
                    data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
                if opcode == 0x8:  # close
                    self.connected = False
                    break
                if opcode == 0x9:  # ping -> pong
                    self._send_pong(data)
                elif opcode == 0x1:
                    messages.append(data.decode("utf-8", errors="replace"))
        except (TimeoutError, BlockingIOError, ssl.SSLWantReadError):
            pass
        except OSError:
            self.connected = False
        return messages

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        out = bytearray()
        while len(out) < n:
            chunk = self._sock.recv(n - len(out))
            if not chunk:
                self.connected = False
                return b""
            out.extend(chunk)
        return bytes(out)

    def _send_pong(self, payload: bytes) -> None:
        if not self.connected or self._sock is None:
            return
        mask = os.urandom(4)
        header = bytearray([0x8A, 0x80 | len(payload)]) + bytearray(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self._lock:
            if self._sock is not None:
                self._sock.sendall(bytes(header) + masked)

    def close(self) -> None:
        self.connected = False
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None


# ---------------------------------------------------------------------------
# Pure gesture math (testable on Linux & macOS alike)
# ---------------------------------------------------------------------------


class GlassTrackpadProcessor:
    """Converts raw multi-touch glass fingers `(x, y in [0,1])` into Beni drive state."""

    def __init__(self, *, radius: float = DEFAULT_ANCHOR_RADIUS, absolute_center: bool = False) -> None:
        self.radius = max(0.08, min(0.45, radius))
        self.absolute_center = absolute_center
        self.armed: bool = True
        self.height: float = 16.0 / 31.0
        self.ry: float = 0.0
        self.anchor_x: float | None = None
        self.anchor_y: float | None = None
        self.active_finger_id: int | None = None
        self._two_anchor_y: float | None = None
        self._two_anchor_sep: float | None = None
        self._two_base_h: float = self.height
        self._tap3_start: float | None = None
        self._tap4_fired: bool = False

    def reset_touch(self) -> None:
        self.anchor_x = None
        self.anchor_y = None
        self.active_finger_id = None
        self._two_anchor_y = None
        self._two_anchor_sep = None
        self.ry = 0.0

    def process(self, fingers: list[dict[str, Any]], now: float) -> dict[str, Any]:
        """Process active capacitive touches (`size <= 2.4` palm-filtered) and return command dict."""
        clean = [
            f
            for f in fingers
            if f.get("state", 4) in (2, 3, 4)
            and float(f.get("size", 1.0)) <= 2.4
            and 0.0 <= float(f.get("x", 0.5)) <= 1.0
            and 0.0 <= float(f.get("y", 0.5)) <= 1.0
        ]
        n = len(clean)

        if not self.armed:
            self.reset_touch()
            return {"t": "d", "x": 0.0, "y": 0.0, "ry": 0.0, "fingers": clean, "mode": "mac_glass"}

        # 4+ fingers => immediate E-STOP
        if n >= 4:
            self.reset_touch()
            if not self._tap4_fired:
                self._tap4_fired = True
                return {"t": "estop", "fingers": clean}
            return {"t": "s", "fingers": clean}
        self._tap4_fired = False

        # 3-finger quick tap => Jump!
        if n == 3:
            self.reset_touch()
            if self._tap3_start is None:
                self._tap3_start = now
            return {"t": "d", "x": 0.0, "y": 0.0, "ry": 0.0, "fingers": clean, "mode": "mac_glass"}

        if self._tap3_start is not None and n == 0:
            dur = now - self._tap3_start
            self._tap3_start = None
            if dur < 0.28:
                return {"t": "act", "action": "jump", "fingers": []}
        elif n != 3:
            self._tap3_start = None

        # 0 fingers => instant 0 ms deadman neutral!
        if n == 0:
            self.reset_touch()
            return {"t": "d", "x": 0.0, "y": 0.0, "ry": 0.0, "fingers": [], "mode": "mac_glass"}

        # 2 fingers => camera gimbal pitch (vertical) + body height (pinch/spread), chassis neutral
        if n == 2:
            self.anchor_x = None
            self.anchor_y = None
            self.active_finger_id = None
            f0, f1 = clean[0], clean[1]
            mid_y = 0.5 * (float(f0["y"]) + float(f1["y"]))
            sep = math.hypot(float(f1["x"]) - float(f0["x"]), float(f1["y"]) - float(f0["y"]))
            if self._two_anchor_y is None or self._two_anchor_sep is None:
                self._two_anchor_y = mid_y
                self._two_anchor_sep = sep
                self._two_base_h = self.height
            self.ry = max(-1.0, min(1.0, (mid_y - self._two_anchor_y) * 3.8))
            dh = (sep - self._two_anchor_sep) * 1.9
            self.height = max(0.08, min(0.96, self._two_base_h + dh))
            pkt: dict[str, Any] = {"t": "d", "x": 0.0, "y": 0.0, "ry": round(self.ry, 3), "fingers": clean, "mode": "mac_glass"}
            # `h` is an OPERATOR height request (it persists in MotionCore): send it only for a deliberate pinch, never
            # as a cached value on ordinary packets, or a paused pilot would restore a stale height after a reconnect.
            if abs(self.height - self._two_base_h) > 1e-3:
                pkt["h"] = round(self.height, 3)
            return pkt

        # 1 finger => ultra-responsive directional & speed drive!
        self._two_anchor_y = None
        self._two_anchor_sep = None
        self.ry = 0.0
        f = clean[0]
        fx = float(f["x"])
        fy = float(f["y"])
        fid = int(f.get("id", 0))

        if self.absolute_center:
            dx = (fx - 0.5) / 0.42
            dy = (fy - 0.5) / 0.42
        else:
            if self.anchor_x is None or self.anchor_y is None or self.active_finger_id != fid:
                self.anchor_x = fx
                self.anchor_y = fy
                self.active_finger_id = fid
            # Elastic anchor-follow: if dragged past radius, pull anchor along so reversals have zero lag!
            rx_raw = fx - self.anchor_x
            ry_raw = fy - self.anchor_y
            dist = math.hypot(rx_raw, ry_raw)
            if dist > self.radius:
                scale = (dist - self.radius) / dist
                self.anchor_x += rx_raw * scale
                self.anchor_y += ry_raw * scale
                rx_raw = fx - self.anchor_x
                ry_raw = fy - self.anchor_y
            dx = rx_raw / self.radius
            dy = ry_raw / self.radius

        mag = math.hypot(dx, dy)
        if mag > 1.0:
            dx /= mag
            dy /= mag

        return {
            "t": "d",
            "x": round(dx, 4),
            "y": round(dy, 4),
            "ry": 0.0,
            "fingers": clean,
            "mode": "mac_glass",
            "anchor": {"x": round(self.anchor_x or 0.5, 4), "y": round(self.anchor_y or 0.5, 4)},
        }


# ---------------------------------------------------------------------------
# macOS MultitouchSupport.framework bindings (only loaded on Darwin)
# ---------------------------------------------------------------------------


class _MTPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class _MTReadout(ctypes.Structure):
    _fields_ = [("pos", _MTPoint), ("vel", _MTPoint)]


class _MTFinger(ctypes.Structure):
    _fields_ = [
        ("frame", ctypes.c_int),
        ("timestamp", ctypes.c_double),
        ("identifier", ctypes.c_int),
        ("state", ctypes.c_int),
        ("foo3", ctypes.c_int),
        ("foo4", ctypes.c_int),
        ("normalized", _MTReadout),
        ("size", ctypes.c_float),
        ("zero1", ctypes.c_int),
        ("angle", ctypes.c_float),
        ("majorAxis", ctypes.c_float),
        ("minorAxis", ctypes.c_float),
        ("mm", _MTReadout),
        ("zero2", ctypes.c_int * 2),
        ("unk2", ctypes.c_float),
    ]


_MT_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_MTFinger),
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_int,
)


def _start_macos_multitouch(on_frame: Any) -> tuple[list[Any], Any]:
    """Attach a 120 Hz contact callback to every built-in / Magic Trackpad on macOS."""
    mt = ctypes.CDLL("/System/Library/PrivateFrameworks/MultitouchSupport.framework/MultitouchSupport")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

    mt.MTDeviceCreateList.restype = ctypes.c_void_p
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    mt.MTRegisterContactFrameCallback.argtypes = [ctypes.c_void_p, _MT_CALLBACK]
    mt.MTDeviceStart.argtypes = [ctypes.c_void_p, ctypes.c_int]
    mt.MTDeviceStop.argtypes = [ctypes.c_void_p]

    dev_list = mt.MTDeviceCreateList()
    count = cf.CFArrayGetCount(dev_list) if dev_list else 0
    if count <= 0:
        raise RuntimeError("No Apple Multitouch trackpad devices found")

    @_MT_CALLBACK
    def _cb(_dev: Any, data_ptr: Any, n_fingers: int, _ts: float, _frame: int) -> int:
        fingers = []
        for i in range(max(0, min(n_fingers, 10))):
            f = data_ptr[i]
            fingers.append(
                {
                    "id": int(f.identifier),
                    "state": int(f.state),
                    "x": round(float(f.normalized.pos.x), 4),
                    "y": round(float(f.normalized.pos.y), 4),
                    "size": round(float(f.size), 2),
                }
            )
        on_frame(fingers)
        return 0

    devices = []
    for idx in range(count):
        dev = cf.CFArrayGetValueAtIndex(dev_list, idx)
        mt.MTRegisterContactFrameCallback(dev, _cb)
        mt.MTDeviceStart(dev, 0)
        devices.append((mt, dev))
    return devices, _cb


def main() -> int:
    parser = argparse.ArgumentParser(description="Native macOS Capacitive Glass Trackpad Pilot for Beni")
    parser.add_argument("--url", default=DEFAULT_WS_URL, help=f"Trackpad WebSocket URL (default: {DEFAULT_WS_URL})")
    parser.add_argument("--radius", type=float, default=DEFAULT_ANCHOR_RADIUS, help="Anchor drag radius (0.10..0.40)")
    parser.add_argument("--absolute", action="store_true", help="Use physical trackpad center instead of relative anchor")
    parser.add_argument("--hz", type=float, default=50.0, help="Send rate in Hz (default: 50)")
    args = parser.parse_args()

    if sys.platform != "darwin":
        print("mac_trackpad_pilot.py reads Apple MultitouchSupport.framework and must be run on macOS.", file=sys.stderr)
        print("Tip: Run this directly on your MacBook Air/Pro, or use the browser studio at /trackpad.", file=sys.stderr)
        return 2

    import termios
    import tty

    proc = GlassTrackpadProcessor(radius=args.radius, absolute_center=args.absolute)
    ws = SimpleWebSocket(args.url)
    latest_lock = threading.Lock()
    latest_fingers: list[dict[str, Any]] = []
    dirty_event = threading.Event()
    stop_flag = threading.Event()

    def _on_frame(fingers: list[dict[str, Any]]) -> None:
        with latest_lock:
            latest_fingers[:] = fingers
        dirty_event.set()

    print(f"Connecting to Beni Trackpad Hub: {args.url} ...")
    ws.connect()
    print("Connected! Starting 120 Hz native macOS Multitouch trackpad capture...")
    devices, _cb_keepalive = _start_macos_multitouch(_on_frame)
    print(
        "\r\n[BENI MAC GLASS PILOT LIVE]\r\n"
        "  1 finger drag  : Drive & steer (lift = instant 0 ms stop)\r\n"
        "  2 fingers      : Up/Down = Cam pitch · Pinch/Spread = Body height\r\n"
        "  3-finger tap   : Jump   |   4-finger tap : E-STOP\r\n"
        "  SPACE = Arm/Pause · m = Anchor/Center · s = Stand · f = Sit · 1/2/3 = Gear · q = Quit\r\n"
    )

    def _handle_sig(_sig: int, _frame: Any) -> None:
        stop_flag.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    fd = sys.stdin.fileno() if sys.stdin.isatty() else -1
    old_tty = termios.tcgetattr(fd) if fd >= 0 else None
    if fd >= 0:
        tty.setcbreak(fd)

    period = 1.0 / max(15.0, min(60.0, args.hz))
    last_send = 0.0
    was_active = False

    try:
        while not stop_flag.is_set() and ws.connected:
            # Handle terminal hotkeys
            if fd >= 0 and select.select([fd], [], [], 0.0)[0]:
                ch = os.read(fd, 1).decode("latin1", errors="ignore")
                if ch == "q":
                    break
                elif ch == " ":
                    proc.armed = not proc.armed
                    ws.send_json({"t": "s"})
                    sys.stdout.write(f"\r\n[{'ARMED' if proc.armed else 'PAUSED / SAFE'}]\r\n")
                    sys.stdout.flush()
                elif ch == "m":
                    proc.absolute_center = not proc.absolute_center
                    proc.reset_touch()
                    mode_lbl = "ABSOLUTE CENTER" if proc.absolute_center else "RELATIVE ANCHOR"
                    sys.stdout.write(f"\r\n[Mode: {mode_lbl}]\r\n")
                    sys.stdout.flush()
                elif ch == "s":
                    ws.send_json({"t": "act", "action": "stand"})
                elif ch == "f":
                    ws.send_json({"t": "act", "action": "sit"})
                elif ch == "j":
                    ws.send_json({"t": "act", "action": "jump"})
                elif ch == "1":
                    ws.send_json({"t": "act", "action": "gear", "args": {"gear": "soft"}})
                elif ch == "2":
                    ws.send_json({"t": "act", "action": "gear", "args": {"gear": "standard"}})
                elif ch == "3":
                    ws.send_json({"t": "act", "action": "gear", "args": {"gear": "sport"}})

            ws.drain_incoming()

            now = time.monotonic()
            with latest_lock:
                cur_fingers = list(latest_fingers)

            cmd = proc.process(cur_fingers, now)
            is_active = bool(cmd.get("t") == "d" and (abs(cmd.get("x", 0.0)) > 0.01 or abs(cmd.get("y", 0.0)) > 0.01 or abs(cmd.get("ry", 0.0)) > 0.01))

            # Unthrottled 0 ms send on stop/estop/action transitions; 50 Hz stream while active
            if cmd.get("t") in ("estop", "s", "act"):
                ws.send_json(cmd)
                was_active = False
                last_send = now
            elif not is_active and was_active:
                ws.send_json({"t": "d", "x": 0.0, "y": 0.0, "ry": 0.0, "fingers": [], "mode": "mac_glass"})
                ws.send_json({"t": "s"})
                was_active = False
                last_send = now
            elif is_active and (now - last_send) >= period:
                cmd["ts"] = int(time.time() * 1000)
                ws.send_json(cmd)
                was_active = True
                last_send = now
            elif cur_fingers and (now - last_send) >= 0.05:
                # Mirror resting finger blobs cleanly while armed
                ws.send_json(cmd)
                last_send = now

            status = (
                f"\r{'ARMED' if proc.armed else 'PAUSE'} | "
                f"fingers:{len(cur_fingers)} | "
                f"x:{cmd.get('x', 0.0):+5.2f} y:{cmd.get('y', 0.0):+5.2f} "
                f"h:{proc.height:4.2f} ry:{proc.ry:+4.2f}   "
            )
            sys.stdout.write(status)
            sys.stdout.flush()
            dirty_event.wait(timeout=0.012)
            dirty_event.clear()
    finally:
        if old_tty is not None and fd >= 0:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        try:
            ws.send_json({"t": "s"})
        except Exception:
            pass
        ws.close()
        for mt, dev in devices:
            try:
                mt.MTDeviceStop(dev)
            except Exception:
                pass
        print("\nStopped cleanly — Beni neutralized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
