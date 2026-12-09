"""Loaded into every non-isolated Python started by scripts/lib/offline-run (via PYTHONPATH).

macOS sandbox profiles can't tell a wildcard bind (0.0.0.0 / ::) from a loopback bind, so the
"listen only on loopback" rule is enforced here instead: binding an IP socket to a non-loopback
address raises PermissionError. Outbound traffic is blocked by the OS sandbox itself.
"""

from __future__ import annotations

import ipaddress
import socket

_real_bind = socket.socket.bind


def _loopback_only_bind(self: socket.socket, address: object) -> None:
    if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and address:
        host = str(address[0]).strip("[]").split("%", 1)[0]
        ok = host == "localhost"
        if not ok:
            try:
                ok = ipaddress.ip_address(host).is_loopback
            except ValueError:
                ok = False
        if not ok:
            raise PermissionError(1, f"offline-run: refusing non-loopback bind to {address!r}")
    return _real_bind(self, address)


socket.socket.bind = _loopback_only_bind  # type: ignore[method-assign]
