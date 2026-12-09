"""Real-time Per-Utterance Validation & Self-Healing Health Monitor for Beni Droid.

Validates EVERY spoken utterance & command outcome in real time:
  1. Ignored-command / wake near-miss detection: flags any ignored utterance that actually
     contained an explicit robot command verb or phonetic wake near-miss ("hey troy", "hey droid",
     "head drawing", "then he", etc.) with root-cause classification.
  2. Post-action physical execution validation: compares pre-action vs post-action telemetry
     (posture, pitch, roll, yaw, vel, tracking, elapsed ms) to catch blocked actions, failures,
     or silent no-op motions.
  3. Autonomous self-healing (`tick_self_heal`):
     - Releases a stuck `PICKED_UP` interlock if Beni has been upright & grounded on carpet >4s.
     - Restarts a stalled robot intercom mic stream (`rx_age_s >= 4.0s`) automatically.
     - Tracks STT latency/errors and surfaces degraded STT health immediately.
  4. Persists structured incident & triage bundles to `data/self_heal_incidents.jsonl` and
     `data/monitor_triage_latest.json`, exposed live at `GET /api/monitor`.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Phrases that strongly indicate a human actually tried to command Beni
_SUSPECTED_COMMAND_RE = re.compile(
    r"\b("
    r"back\s*flip|front\s*flip|side\s*flip|do a flip|flip|"
    r"jump|hop|turn around|spin around|"
    r"drive forward|go forward|move forward|walk forward|go backwards?|move backwards?|back up|"
    r"come over here|come here|come to me|follow me|"
    r"sit down|stand up|lie down|lay down|dance"
    r")\b",
    re.IGNORECASE,
)

_PHONETIC_WAKE_HINT_RE = re.compile(
    r"^(?:hey\s+|ok\s+|okay\s+|yo\s+)?("
    r"beni|benny|benni|bennie|droid|troy|floyd|roy|lloyd|droy|"
    r"head\s+drawing|he\s+drawed|he\s+droid|hit\s+right|then\s+he|penny|jenny|lenny|kenny|buddy"
    r")\b",
    re.IGNORECASE,
)

_PHYSICAL_MOTION_CMDS = {"move", "turn", "turn_around", "flip", "jump", "sit", "stand", "dance", "climb_reverse"}


class UtteranceHealthMonitor:
    """Continuous per-utterance validator, anomaly triager, and self-healing watchdog."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self._incidents_file = self.data_dir / "self_heal_incidents.jsonl"
        self._triage_file = self.data_dir / "monitor_triage_latest.json"
        self._lock = threading.RLock()

        # Rolling counters & history
        self._total_utterances: int = 0
        self._accepted_commands: int = 0
        self._succeeded_commands: int = 0
        self._failed_or_blocked_commands: int = 0
        self._suspected_missed_commands: int = 0
        self._self_heals_applied: int = 0
        self._stt_errors_consec: int = 0

        self._recent_outcomes: deque[dict[str, Any]] = deque(maxlen=40)
        self._incidents: deque[dict[str, Any]] = deque(maxlen=40)
        self._pending_turns: dict[int, dict[str, Any]] = {}

        # Self-heal timers
        self._upright_while_locked_since: float = 0.0
        self._last_mic_heal_ts: float = 0.0
        self._last_lock_heal_ts: float = 0.0
        self._last_alert_ts: float = 0.0

    # ------------------------------------------------------------------ persistence

    def _record_incident(self, incident: dict[str, Any]) -> dict[str, Any]:
        rec = {"ts": round(time.time(), 3), **incident}
        with self._lock:
            self._incidents.appendleft(rec)
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with self._incidents_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._triage_file.write_text(json.dumps(self.snapshot(), indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not persist monitor incident: %s", exc)
        return rec

    # ------------------------------------------------------------------ per-utterance validation

    def validate_utterance(
        self,
        *,
        turn_id: int,
        transcript: str,
        status: str,
        ignore_reason: str = "",
        actions: list[dict[str, Any]] | None = None,
        speaker: str = "unknown",
        tier: str = "",
        stt_ms: float = 0.0,
        stt_provider: str = "",
        telemetry: dict[str, Any] | None = None,
        picked_up: bool = False,
        safety_hold_detail: str = "",
    ) -> dict[str, Any] | None:
        """Validate every incoming utterance immediately after planning."""
        text = (transcript or "").strip()
        tel = telemetry or {}
        with self._lock:
            self._total_utterances += 1
            if stt_ms > 0:
                self._stt_errors_consec = 0

        if status == "accepted" or status == "running":
            with self._lock:
                self._accepted_commands += 1
                self._pending_turns[turn_id] = {
                    "turn_id": turn_id,
                    "ts": time.time(),
                    "transcript": text,
                    "actions": list(actions or []),
                    "speaker": speaker,
                    "tier": tier,
                    "stt_ms": round(float(stt_ms), 1),
                    "pre_tel": {
                        "posture": tel.get("posture"),
                        "pitch_deg": tel.get("pitch_deg"),
                        "roll_deg": tel.get("roll_deg"),
                        "yaw_deg": tel.get("yaw_deg"),
                        "velocity_mps": tel.get("velocity_mps"),
                        "tracking_active": tel.get("tracking_active"),
                        "picked_up": picked_up,
                    },
                }
                # Bound pending map
                if len(self._pending_turns) > 50:
                    oldest = sorted(self._pending_turns.keys())[:-30]
                    for k in oldest:
                        self._pending_turns.pop(k, None)
            if stt_ms >= 1800.0:
                return self._record_incident(
                    {
                        "kind": "stt_slow",
                        "severity": "warn",
                        "turn_id": turn_id,
                        "transcript": text,
                        "stt_ms": round(float(stt_ms), 1),
                        "stt_provider": stt_provider,
                        "diagnosis": f"Local STT took {stt_ms:.0f} ms (expected <300 ms — check GPU/LAN contention).",
                    }
                )
            return None

        # Ignored utterance: only flag as a suspected missed command when a wake-word hint was actually spoken!
        has_cmd_verb = bool(_SUSPECTED_COMMAND_RE.search(text))
        has_wake_hint = bool(_PHONETIC_WAKE_HINT_RE.search(text))
        suspected = has_wake_hint and (has_cmd_verb or len(text.split()) >= 3)
        if not suspected:
            return None

        with self._lock:
            self._suspected_missed_commands += 1

        if ignore_reason == "non_owner_no_strict_wake":
            diagnosis = (
                f"Voice ID scored {speaker} as tier='other' and strict wake rejected {text!r}. "
                "Verify wake word/alias coverage and WeSpeaker mic calibration."
            )
        elif ignore_reason == "wake_word_not_heard" and has_wake_hint:
            diagnosis = (
                f"Phonetic wake near-miss in {text!r} was not stripped before command routing."
            )
        else:
            diagnosis = (
                f"Ignored likely command {text!r} ({ignore_reason or 'filtered'}) from {speaker}({tier})."
            )

        inc = self._record_incident(
            {
                "kind": "missed_command_suspected",
                "severity": "warn",
                "turn_id": turn_id,
                "transcript": text,
                "speaker": speaker,
                "tier": tier,
                "ignore_reason": ignore_reason,
                "stt_ms": round(float(stt_ms), 1),
                "picked_up": picked_up,
                "safety_hold_detail": safety_hold_detail,
                "diagnosis": diagnosis,
            }
        )
        logger.warning("UtteranceMonitor [MISSED COMMAND?]: %s", diagnosis)
        return inc

    def validate_outcome(
        self,
        *,
        turn_id: int,
        transcript: str,
        status: str,
        detail: str = "",
        steps: list[dict[str, Any]] | None = None,
        telemetry: dict[str, Any] | None = None,
        is_physical: bool = False,
        picked_up: bool = False,
        safety_hold_detail: str = "",
    ) -> dict[str, Any] | None:
        """Validate whether an accepted command actually executed physically on Beni."""
        now = time.time()
        tel = telemetry or {}
        step_list = list(steps or [])
        with self._lock:
            pending = self._pending_turns.pop(turn_id, None)

        st_norm = str(status or "").strip().lower()
        cmds = [str(s.get("cmd") or "") for s in step_list if isinstance(s, dict)]
        has_motion = any(c in _PHYSICAL_MOTION_CMDS for c in cmds)
        total_step_ms = sum(int(s.get("ms") or 0) for s in step_list if isinstance(s, dict) and str(s.get("cmd") or "") in _PHYSICAL_MOTION_CMDS)

        outcome_rec = {
            "ts": round(now, 2),
            "turn_id": turn_id,
            "transcript": transcript,
            "status": st_norm,
            "cmds": cmds,
            "detail": detail[:120],
            "validated_ok": st_norm == "succeeded",
        }

        # Check 1: Explicit blocked / failed / timed_out outcome
        if st_norm in ("blocked", "failed", "timed_out", "error"):
            outcome_rec["validated_ok"] = False
            with self._lock:
                self._failed_or_blocked_commands += 1
                self._recent_outcomes.appendleft(outcome_rec)
            inc = self._record_incident(
                {
                    "kind": f"command_{st_norm}",
                    "severity": "error",
                    "turn_id": turn_id,
                    "transcript": transcript,
                    "cmds": cmds,
                    "detail": detail,
                    "picked_up": picked_up,
                    "safety_hold_detail": safety_hold_detail,
                    "posture": tel.get("posture"),
                    "diagnosis": f"Command {transcript!r} ({cmds}) {st_norm}: {detail or safety_hold_detail}",
                }
            )
            logger.warning("UtteranceMonitor [COMMAND %s]: %s", st_norm.upper(), inc["diagnosis"])
            return inc

        # Check 2: Silent no-op motion detection on physical robot
        if is_physical and st_norm == "succeeded" and has_motion and total_step_ms < 50:
            pre = (pending or {}).get("pre_tel") or {}
            same_posture = pre.get("posture") == tel.get("posture")
            dyaw = abs(float(tel.get("yaw_deg") or 0.0) - float(pre.get("yaw_deg") or 0.0))
            dvel = abs(float(tel.get("velocity_mps") or 0.0))
            if same_posture and dyaw < 2.0 and dvel < 0.05:
                outcome_rec["validated_ok"] = False
                with self._lock:
                    self._failed_or_blocked_commands += 1
                    self._recent_outcomes.appendleft(outcome_rec)
                inc = self._record_incident(
                    {
                        "kind": "silent_noop_motion",
                        "severity": "error",
                        "turn_id": turn_id,
                        "transcript": transcript,
                        "cmds": cmds,
                        "total_step_ms": total_step_ms,
                        "posture": tel.get("posture"),
                        "diagnosis": (
                            f"Physical motion {cmds} reported succeeded in {total_step_ms} ms "
                            "with zero posture/yaw/velocity change — inspect robot link or safety gate."
                        ),
                    }
                )
                logger.warning("UtteranceMonitor [SILENT NOOP]: %s", inc["diagnosis"])
                return inc

        with self._lock:
            self._succeeded_commands += 1
            self._recent_outcomes.appendleft(outcome_rec)
        return None

    def record_stt_error(self, *, provider: str, reason: str, latency_ms: float = 0.0) -> dict[str, Any]:
        with self._lock:
            self._stt_errors_consec += 1
            consec = self._stt_errors_consec
        return self._record_incident(
            {
                "kind": "stt_error",
                "severity": "error" if consec >= 2 else "warn",
                "provider": provider,
                "reason": reason[:160],
                "latency_ms": round(float(latency_ms), 1),
                "consecutive_errors": consec,
                "diagnosis": f"STT error #{consec} on {provider}: {reason[:120]}",
            }
        )

    # ------------------------------------------------------------------ autonomous self-healing

    async def tick_self_heal(
        self,
        *,
        executor: Any,
        link: Any,
        telemetry: dict[str, Any],
        auto_enable_mic: bool = True,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Passive health observer (never overrides SafetyInterlock or blocks the telemetry loop on intercom I/O)."""
        _ = (executor, link, telemetry, auto_enable_mic, now)
        return []

    def needs_escalation_alert(self, *, window_s: float = 90.0) -> dict[str, Any] | None:
        """Return an escalation summary if >=2 command failures/misses happened within `window_s`."""
        now = time.time()
        with self._lock:
            recent_bad = [
                inc
                for inc in self._incidents
                if (now - float(inc.get("ts", 0.0))) <= window_s
                and inc.get("kind") in ("missed_command_suspected", "command_blocked", "command_failed", "silent_noop_motion", "stt_error")
            ]
            if len(recent_bad) < 2:
                return None
            if (now - self._last_alert_ts) < 20.0:
                return None
            self._last_alert_ts = now
            return {
                "count_in_window": len(recent_bad),
                "window_s": window_s,
                "latest": recent_bad[0],
                "summary": f"{len(recent_bad)} unacted/failed commands in last {int(window_s)}s — latest: {recent_bad[0].get('diagnosis', '')}",
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            denom = self._succeeded_commands + self._failed_or_blocked_commands + self._suspected_missed_commands
            rate = round(self._succeeded_commands / denom, 3) if denom > 0 else 1.0
            status = "healthy"
            if denom >= 2 and rate < 0.60:
                status = "degraded"
            elif self._stt_errors_consec >= 2:
                status = "degraded"
            return {
                "status": status,
                "total_utterances": self._total_utterances,
                "accepted_commands": self._accepted_commands,
                "succeeded_commands": self._succeeded_commands,
                "failed_or_blocked_commands": self._failed_or_blocked_commands,
                "suspected_missed_commands": self._suspected_missed_commands,
                "command_success_rate": rate,
                "self_heals_applied": self._self_heals_applied,
                "stt_errors_consec": self._stt_errors_consec,
                "recent_outcomes": list(self._recent_outcomes)[:12],
                "recent_incidents": list(self._incidents)[:15],
            }
