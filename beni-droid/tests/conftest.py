"""Hermetic test guards: no real network, no home-directory secrets.

Every test runs offline. Any attempt to open a socket to a non-loopback address
(the robot at 192.168.7.1, LAN STT/VLM/VLoc hosts, System-2, cloud APIs)
raises ``BlockedNetworkError`` immediately instead of hanging or leaking traffic.
Set ``BENI_ALLOW_TEST_NETWORK=1`` only for deliberate local experiments.

Also: simulator ports come from the OS (not a fixed 19017/18090 scan) so concurrent test runs on
one machine can't cross-wire simulators, and a watchdog force-exits with pytest's status if the
interpreter is still alive after the session (a stuck worker thread used to hang the gate forever).
"""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
import threading
import time

import pytest

# Every test runs on the bundled FICTIONAL household, never on a real `household.json` in the data dir. Tests build
# non-simulator runtimes too, and the live guard refuses any roster marked `"example": true`, so they get a copy of
# the example without that mark: a fictional household that stands in for "the user's own roster".
# Set before any beni_droid import: the roster is resolved once, when `beni_droid.household` is first imported.
def _test_household_file() -> str:
    import json
    import tempfile

    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "beni_droid",
                       "household.example.json")
    with open(src, encoding="utf-8") as f:
        doc = json.load(f)
    doc.pop("example", None)
    import atexit

    fd, path = tempfile.mkstemp(prefix="beni-test-household-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    atexit.register(_remove_test_household)
    return path


def _remove_test_household() -> None:
    """Delete the test roster copy (atexit, and the exit watchdog, whose os._exit skips atexit)."""
    path = os.environ.get("BENI_HOUSEHOLD_FILE", "")
    if os.path.basename(path).startswith("beni-test-household-") and os.path.exists(path):
        os.unlink(path)


os.environ["BENI_HOUSEHOLD_FILE"] = _test_household_file()

import beni_droid.config as _config
import beni_droid.robot_link as _robot_link

EXIT_GRACE_S = 20.0

_ALLOWED_HOSTNAMES = {"localhost", "testserver", "testclient", ""}


class BlockedNetworkError(RuntimeError):
    """Raised when a test tries to reach a non-loopback network address."""


def _is_loopback(host: object) -> bool:
    if not isinstance(host, str):
        return False
    h = host.strip("[]").lower()
    if h in _ALLOWED_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(h.split("%", 1)[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _check_address(family: int, address: object) -> None:
    if family == getattr(socket, "AF_UNIX", object()):
        return
    if isinstance(address, tuple) and address and _is_loopback(address[0]):
        return
    raise BlockedNetworkError(f"tests must stay offline: blocked connect to {address!r}")


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_sendto = socket.socket.sendto
_real_sendmsg = socket.socket.sendmsg
_real_getaddrinfo = socket.getaddrinfo


def _guarded_connect(self: socket.socket, address: object) -> None:
    _check_address(self.family, address)
    return _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: object) -> int:
    _check_address(self.family, address)
    return _real_connect_ex(self, address)


def _guarded_sendto(self: socket.socket, data: bytes, *args: object) -> int:
    # sendto(data, address) or sendto(data, flags, address): the address is always last.
    if args:
        _check_address(self.family, args[-1])
    return _real_sendto(self, data, *args)  # type: ignore[arg-type]


def _guarded_sendmsg(self: socket.socket, buffers: object, ancdata: object = (), flags: int = 0, address: object = None) -> int:
    if address is not None:
        _check_address(self.family, address)
        return _real_sendmsg(self, buffers, ancdata, flags, address)  # type: ignore[arg-type]
    return _real_sendmsg(self, buffers, ancdata, flags)  # type: ignore[arg-type]


def _guarded_getaddrinfo(host: object, *args: object, **kwargs: object):
    if host is not None and not _is_loopback(host if isinstance(host, str) else str(host)):
        raise BlockedNetworkError(f"tests must stay offline: blocked DNS lookup of {host!r}")
    return _real_getaddrinfo(host, *args, **kwargs)


def _os_assigned_port(start: int, *, udp: bool = False) -> int:
    kind = socket.SOCK_DGRAM if udp else socket.SOCK_STREAM
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def pytest_configure(config: pytest.Config) -> None:
    # Never pick up real credentials from ./.env, ~/.env or ~/.hermes/.env during tests.
    _config.DEFAULT_ENV_FILES = ()
    _robot_link._pick_free_port = _os_assigned_port
    if os.environ.get("BENI_ALLOW_TEST_NETWORK") == "1":
        return
    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = _guarded_sendto  # type: ignore[method-assign,assignment]
    socket.socket.sendmsg = _guarded_sendmsg  # type: ignore[method-assign,assignment]
    socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]


def pytest_unconfigure(config: pytest.Config) -> None:
    socket.socket.connect = _real_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _real_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = _real_sendto  # type: ignore[method-assign]
    socket.socket.sendmsg = _real_sendmsg  # type: ignore[method-assign]
    socket.getaddrinfo = _real_getaddrinfo  # type: ignore[assignment]


HUNG_EXIT_STATUS = 70  # EX_SOFTWARE: a hang after a green session is itself a failure


def start_exit_watchdog(exitstatus: int, grace_s: float = EXIT_GRACE_S) -> threading.Thread:
    """Force the process to exit if it is still alive `grace_s` after the session.

    Keeps a failing status as-is; a passing session that then hangs exits HUNG_EXIT_STATUS (never 0).
    """
    status = int(exitstatus) if int(exitstatus) != 0 else HUNG_EXIT_STATUS

    def _watchdog() -> None:
        time.sleep(grace_s)
        names = sorted(t.name for t in threading.enumerate() if t is not threading.current_thread() and t.is_alive())
        sys.stderr.write(
            f"\nconftest: process still alive {grace_s:.0f}s after the test session (pytest status {int(exitstatus)}); "
            f"lingering threads: {names}. Forcing exit with status {status}.\n"
        )
        sys.stderr.flush()
        _remove_test_household()  # os._exit skips atexit
        os._exit(status)

    th = threading.Thread(target=_watchdog, name="pytest-exit-watchdog", daemon=True)
    th.start()
    return th


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    start_exit_watchdog(int(exitstatus))


@pytest.fixture(autouse=True)
def _close_motion_cores():
    """Every executor starts a MotionCore thread on its first command: stop them all after each test."""
    yield
    import sys

    from beni_droid import motion_core

    motion_core.close_all()
    rig = sys.modules.get("fake_ucp")
    if rig is not None:
        rig.close_robots()
