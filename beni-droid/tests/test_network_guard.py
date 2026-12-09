"""The test-suite network guard must block non-loopback traffic and allow loopback."""

from __future__ import annotations

import errno
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest


def test_guard_blocks_robot_and_lan_addresses() -> None:
    for addr in (("192.168.7.1", 9007), ("10.0.0.211", 8486), ("8.8.8.8", 53)):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(RuntimeError, match="tests must stay offline"):
                s.connect(addr)
        finally:
            s.close()


def test_guard_blocks_dns_for_remote_hosts() -> None:
    with pytest.raises(RuntimeError, match="tests must stay offline"):
        socket.getaddrinfo("model-proxy.example.net", 8443)


def test_guard_allows_loopback() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        cli.connect(srv.getsockname())
    finally:
        cli.close()
        srv.close()


def test_guard_blocks_udp_sendto_non_loopback() -> None:
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(RuntimeError, match="tests must stay offline"):
            u.sendto(b"x", ("192.0.2.1", 9))
        with pytest.raises(RuntimeError, match="tests must stay offline"):
            u.sendto(b"x", 0, ("192.0.2.1", 9))
        with pytest.raises(RuntimeError, match="tests must stay offline"):
            u.sendmsg([b"x"], [], 0, ("192.0.2.1", 9))
        u.sendto(b"x", ("127.0.0.1", 9))  # loopback still fine
    finally:
        u.close()


# --- OS-level sandbox (scripts/verify runs pytest via scripts/lib/offline-run) --------------------------------

_SANDBOXED = bool(os.environ.get("BENI_NET_SANDBOX"))
_needs_sandbox = pytest.mark.skipif(not _SANDBOXED, reason="only meaningful under scripts/lib/offline-run (scripts/verify)")

_CHILD = """
import socket, sys
kind = sys.argv[1]
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM if kind == "tcp" else socket.SOCK_DGRAM)
s.settimeout(3.0)
try:
    s.connect(("192.0.2.1", 80)) if kind == "tcp" else s.sendto(b"x", ("192.0.2.1", 9))
except OSError as e:
    print("ERRNO", e.errno)
    sys.exit(0)
print("REACHED")
sys.exit(1)
"""


@_needs_sandbox
@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_os_sandbox_blocks_isolated_child_process(kind: str) -> None:
    """A `python -I` child bypasses conftest entirely; only the OS sandbox stops it."""
    r = subprocess.run([sys.executable, "-I", "-c", _CHILD, kind], check=False, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stdout + r.stderr
    errno_val = int(r.stdout.split("ERRNO", 1)[1].split()[0])
    assert errno_val in (errno.EPERM, errno.EACCES, errno.ENETUNREACH), r.stdout


@_needs_sandbox
def test_os_sandbox_uses_throwaway_home_and_scrubbed_env() -> None:
    home = Path(os.environ["HOME"])
    assert "beni-offline." in home.name
    assert not (home / ".env").exists() and not (home / ".hermes").exists()
    leaked = [k for k in os.environ if k.endswith(("_KEY", "_TOKEN", "_SECRET")) or k.startswith(("SSH_", "AWS_"))]
    assert leaked == []


# --- exit watchdog ---------------------------------------------------------------------------------------------

_WATCHDOG_CHILD = """
import importlib.util, sys, threading
spec = importlib.util.spec_from_file_location("beni_conftest", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.start_exit_watchdog(int(sys.argv[2]), grace_s=0.3)
threading.Thread(target=threading.Event().wait, name="stuck-worker", daemon=False).start()
"""


@pytest.mark.parametrize(("session_status", "expected"), [(0, 70), (1, 1)])
def test_exit_watchdog_never_turns_a_hang_into_success(session_status: int, expected: int) -> None:
    conftest = Path(__file__).with_name("conftest.py")
    r = subprocess.run([sys.executable, "-c", _WATCHDOG_CHILD, str(conftest), str(session_status)],
                       check=False, capture_output=True, text=True, timeout=30)
    assert r.returncode == expected, r.stderr
    assert "stuck-worker" in r.stderr


_CHILD6 = """
import socket, sys
s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
s.settimeout(3.0)
try:
    s.connect(("2001:db8::1", 80))
except OSError as e:
    print("ERRNO", e.errno)
    sys.exit(0)
print("REACHED")
sys.exit(1)
"""


@_needs_sandbox
def test_os_sandbox_blocks_ipv6_and_dns_for_isolated_child() -> None:
    r = subprocess.run([sys.executable, "-I", "-c", _CHILD6], check=False, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stdout + r.stderr
    dns = subprocess.run([sys.executable, "-I", "-c", "import socket; socket.getaddrinfo('example.com', 80)"],
                         check=False, capture_output=True, text=True, timeout=15)
    assert dns.returncode != 0 and "gaierror" in dns.stderr


@_needs_sandbox
@pytest.mark.skipif(sys.platform != "darwin", reason="file-write confinement is the macOS sandbox profile")
def test_os_sandbox_confines_file_writes(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_text("inside TMPDIR is fine")
    outside = f"/tmp/beni-offline-test-{os.getpid()}"
    r = subprocess.run([sys.executable, "-I", "-c", f"open({outside!r}, 'w').write('x')"],
                       check=False, capture_output=True, text=True, timeout=15)
    assert r.returncode != 0 and "PermissionError" in r.stderr
    assert not os.path.exists(outside)


@_needs_sandbox
def test_non_loopback_listener_is_refused() -> None:
    s = socket.socket()
    try:
        with pytest.raises(PermissionError):
            s.bind(("0.0.0.0", 0))
    finally:
        s.close()
    lo = socket.socket()
    try:
        lo.bind(("127.0.0.1", 0))
    finally:
        lo.close()
