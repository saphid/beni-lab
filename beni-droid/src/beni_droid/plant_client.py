"""Thin HTTP client for the service's `/api/plant/*` endpoints (used by scripts/gear_probe.py and sysid.py)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx


class PlantClient:
    def __init__(self, url: str, token: str = "", *, timeout: float = 10.0, transport: Any = None) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.http = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=timeout, trust_env=False, transport=transport)

    @classmethod
    def from_args(cls, url: str, token: str = "", **kw: Any) -> PlantClient:
        return cls(url, token or os.environ.get("BENI_API_TOKEN", ""), **kw)

    def close(self) -> None:
        self.http.close()

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        r = self.http.post(path, json=body)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            raise RuntimeError(f"{path} refused (HTTP {r.status_code}): {detail}")
        return r.json()

    def wait(self, *, poll_s: float = 0.5, timeout_s: float = 600.0, on_log: Any = None) -> dict[str, Any]:
        """Poll /api/plant/status until the measurement finishes. Ctrl-C sends /api/stop first."""
        seen = 0  # total log lines already printed (server keeps a running `log_total`)
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                st = self.http.get("/api/plant/status").json()
                lines = st.get("log") or []
                total = int(st.get("log_total", len(lines)))
                first = total - len(lines)  # index of lines[0] in the full log
                if on_log is not None:
                    for line in lines[max(0, seen - first):]:
                        on_log(line)
                seen = total
                if not st.get("running"):
                    return st
                if time.monotonic() > deadline:
                    self.http.post("/api/stop")
                    raise TimeoutError("plant measurement did not finish; sent STOP")
                time.sleep(poll_s)
        except KeyboardInterrupt:
            self.http.post("/api/stop")
            raise

    def fetch_run(self, name: str) -> bytes:
        r = self.http.get(f"/api/plant/runs/{name}")
        r.raise_for_status()
        return r.content
