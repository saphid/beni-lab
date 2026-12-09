"""Persistent call/token budget and upstream-quota backoff for System-2 (Gemini 4 Neon).

Every System-2 request spends a shared weekly Gemini quota on the model-proxy account.
On 27-28 Nov 2026 a 12 s background cadence spent the whole week's quota in ~2.6 h of patrol
(~430 calls, ~2.9M tokens). This budget makes that impossible:

* Rolling caps on calls per hour, calls per day and tokens per 7 days. They are counted
  when a call is reserved (before the HTTP request), so concurrent calls cannot overshoot.
* Background viewpoint updates may use only ``background_share`` of each cap. The rest is
  kept for stuck recovery, spoken commands and manual audits.
* An upstream 429 (quota exhausted or proxy cooldown) blocks every call until the reset time
  the proxy reports (``Retry-After``, else "Resets in 105h53m34s", else exponential backoff).
* State is saved to a JSON file, so a service restart does not reset the budget.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping

log = logging.getLogger(__name__)

HOUR_S = 3600.0
DAY_S = 86400.0
WEEK_S = 7 * DAY_S
MAX_UPSTREAM_WAIT_S = 30 * DAY_S  # sanity cap on a reset time reported by the upstream

BACKGROUND = "background"
# Purposes that may use the full cap (background is limited to background_share of it).
PRIORITY_PURPOSES = ("unstick", "command", "manual")

_DURATION_RE = re.compile(r"(?:resets in|remaining=)\s*((?:\d+h)?(?:\d+m)?(?:\d+(?:\.\d+)?s)?)", re.IGNORECASE)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)([hms])")
_QUOTA_WORDS = ("quota", "resource_exhausted", "cooling down", "cooldown", "rate limit", "rate_limit")


def _parse_duration_s(text: str) -> float | None:
    """Parse the first "Resets in 1h2m3s" / "remaining=1h2m3s" duration in ``text``."""
    for m in _DURATION_RE.finditer(text or ""):
        parts = _DURATION_PART_RE.findall(m.group(1))
        if not parts:
            continue
        mult = {"h": 3600.0, "m": 60.0, "s": 1.0}
        return sum(float(v) * mult[u] for v, u in parts)
    return None


class System2CallBudget:
    """Thread-safe, persistent budget shared by every System-2 call."""

    def __init__(
        self,
        *,
        state_path: Path | str | None = None,
        max_calls_per_hour: int = 10,
        max_calls_per_day: int = 32,
        max_tokens_per_week: int = 1_500_000,
        background_share: float = 0.6,
        min_backoff_s: float = 900.0,
        max_backoff_s: float = 8 * DAY_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.state_path = Path(state_path) if state_path else None
        self.max_calls_per_hour = max(0, int(max_calls_per_hour))
        self.max_calls_per_day = max(0, int(max_calls_per_day))
        self.max_tokens_per_week = max(0, int(max_tokens_per_week))
        self.background_share = min(1.0, max(0.0, float(background_share)))
        self.min_backoff_s = max(1.0, float(min_backoff_s))
        self.max_backoff_s = max(self.min_backoff_s, float(max_backoff_s))
        self._clock = clock
        self._lock = threading.Lock()
        # Each call: {"ts": epoch_s, "purpose": str, "tokens": int}
        self._calls: list[dict[str, Any]] = []
        self._blocked_until: float = 0.0
        self._block_reason: str = ""
        self._consecutive_quota_errors: int = 0
        self._refused: dict[str, int] = {}
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            now = self._clock()
            self._calls = [
                {"ts": float(c["ts"]), "purpose": str(c.get("purpose") or BACKGROUND), "tokens": int(c.get("tokens") or 0)}
                for c in data.get("calls") or []
                if now - float(c["ts"]) < WEEK_S
            ]
            self._blocked_until = float(data.get("blocked_until") or 0.0)
            self._block_reason = str(data.get("block_reason") or "")
            self._consecutive_quota_errors = int(data.get("consecutive_quota_errors") or 0)
        except Exception as exc:  # A corrupt file must not disable the guard: block for a full day, keep the evidence.
            log.warning("System-2 budget state unreadable (%s); blocking for 24 h", exc)
            try:  # copy, don't move: if installing the block below fails, the corrupt original still blocks next start
                shutil.copyfile(self.state_path, self.state_path.with_name(self.state_path.name + ".corrupt"))
            except OSError:
                pass
            self._calls = []
            self._blocked_until = self._clock() + DAY_S
            self._block_reason = "budget_state_unreadable"
            self._save_locked()  # persist the block so a restart cannot skip it

    def _save_locked(self) -> bool:
        if self.state_path is None:
            return True
        data = {
            "calls": self._calls,
            "blocked_until": self._blocked_until,
            "block_reason": self._block_reason,
            "consecutive_quota_errors": self._consecutive_quota_errors,
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".system2_budget.", dir=str(self.state_path.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, separators=(",", ":"))
            os.replace(tmp, self.state_path)
            return True
        except Exception as exc:
            log.warning("System-2 budget state not saved: %s", exc)
            return False

    # ------------------------------------------------------------------ accounting
    def _prune_locked(self, now: float) -> None:
        self._calls = [c for c in self._calls if now - c["ts"] < WEEK_S]

    def _usage_locked(self, now: float) -> tuple[int, int, int]:
        hour = sum(1 for c in self._calls if now - c["ts"] < HOUR_S)
        day = sum(1 for c in self._calls if now - c["ts"] < DAY_S)
        week_tokens = sum(int(c["tokens"]) for c in self._calls)
        return hour, day, week_tokens

    def _limits(self, purpose: str) -> tuple[float, float, float]:
        share = 1.0 if purpose in PRIORITY_PURPOSES else self.background_share
        return (
            self.max_calls_per_hour * share,
            self.max_calls_per_day * share,
            self.max_tokens_per_week * share,
        )

    def _check_locked(self, purpose: str, now: float, est_tokens: int = 0) -> tuple[bool, str]:
        if now < self._blocked_until:
            return False, "quota_backoff"
        self._prune_locked(now)
        hour, day, week_tokens = self._usage_locked(now)
        lim_h, lim_d, lim_w = self._limits(purpose)
        if hour >= lim_h:
            return False, "hourly_budget"
        if day >= lim_d:
            return False, "daily_budget"
        if week_tokens >= lim_w or (est_tokens and week_tokens + est_tokens > lim_w):
            return False, "weekly_token_budget"
        return True, "ok"

    def check(self, purpose: str = BACKGROUND) -> tuple[bool, str]:
        """Cheap, side-effect-free check (no disk I/O)."""
        with self._lock:
            return self._check_locked(purpose, self._clock())

    def reserve(self, purpose: str = BACKGROUND, *, est_tokens: int = 0) -> tuple[bool, str, dict[str, Any] | None]:
        """Atomically check the budget and count one call, reserving `est_tokens` until real usage is known.

        Returns (ok, reason, ticket). Refuses if the reservation cannot be persisted."""
        est_tokens = max(0, int(est_tokens))
        with self._lock:
            now = self._clock()
            ok, reason = self._check_locked(purpose, now, est_tokens)
            if not ok:
                self._refused[reason] = self._refused.get(reason, 0) + 1
                return False, reason, None
            ticket = {"ts": now, "purpose": purpose, "tokens": est_tokens}
            self._calls.append(ticket)
            if not self._save_locked():
                self._calls.remove(ticket)
                self._refused["budget_state_unwritable"] = self._refused.get("budget_state_unwritable", 0) + 1
                return False, "budget_state_unwritable", None
            return True, "ok", ticket

    def record_success(self, ticket: dict[str, Any] | None, *, tokens: int) -> None:
        with self._lock:
            if ticket is not None and int(tokens) > 0:  # unknown usage keeps the reserved estimate
                ticket["tokens"] = int(tokens)
            self._consecutive_quota_errors = 0
            self._save_locked()

    def record_quota_error(
        self,
        ticket: dict[str, Any] | None,
        *,
        status_code: int,
        headers: Mapping[str, str] | None,
        body: str,
    ) -> float | None:
        """Block all calls after an upstream quota/cooldown refusal. Returns the wait in seconds, or None."""
        text = body or ""
        lowered = text.lower()
        if status_code != 429 and not any(w in lowered for w in ("resource_exhausted", "quota")):
            return None
        wait: float | None = None
        retry_after = (headers or {}).get("retry-after") or (headers or {}).get("Retry-After")
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                try:  # HTTP-date form
                    wait = parsedate_to_datetime(str(retry_after)).timestamp() - self._clock()
                except (TypeError, ValueError):
                    wait = None
        if wait is None:
            wait = _parse_duration_s(text)
        with self._lock:
            self._consecutive_quota_errors += 1
            if wait is None:  # unknown reset: capped exponential backoff
                wait = min(self.max_backoff_s, self.min_backoff_s * (2 ** min(30, self._consecutive_quota_errors - 1)))
            # Honour the upstream's reported reset (sanity-capped); a 429 always waits at least min_backoff_s.
            wait = min(MAX_UPSTREAM_WAIT_S, max(self.min_backoff_s if status_code == 429 else 0.0, wait))
            now = self._clock()
            self._blocked_until = max(self._blocked_until, now + wait)
            self._block_reason = text[:200] if any(w in lowered for w in _QUOTA_WORDS) else f"http_{status_code}"
            if ticket is not None:
                ticket["tokens"] = 0
            self._save_locked()
        log.warning("System-2 paused for %.0fs after upstream %s", wait, status_code)
        return wait

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            hour, day, week_tokens = self._usage_locked(now)
            return {
                "calls_last_hour": hour,
                "calls_last_day": day,
                "tokens_last_week": week_tokens,
                "max_calls_per_hour": self.max_calls_per_hour,
                "max_calls_per_day": self.max_calls_per_day,
                "max_tokens_per_week": self.max_tokens_per_week,
                "background_share": self.background_share,
                "blocked_for_s": round(max(0.0, self._blocked_until - now), 1),
                "block_reason": self._block_reason if self._blocked_until > now else "",
                "refused": dict(self._refused),
                "persistent": self.state_path is not None,
            }
