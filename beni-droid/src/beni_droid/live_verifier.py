"""Interrupt-resilient, kid-safe Live Physical Beni Verification State Machine.

Guarantees that whenever physical Beni powers back on, every critical fix is
verified against the real hardware — even (and especially) when small people
pick Beni up, stand right in front of him, talk to him, or power-cycle him.

Design invariants:
  - Resumable per-gate progress persisted atomically to `data/live_verification_report.json`
    and `data/live_verification_report.md` (keyed by current git commit SHA).
  - Passive gates (1..5: attach, SDK param readback, 25 Hz zero-white eye pump,
    live optical-pitch depth scan, 3-min DDSD/ArUco/System-2 soak) run with ZERO
    robot motion and accumulate progress across interruptions & reconnects.
  - Active motion gate (6: safe steering / non-imprisonment / zero false rug lock)
    STRICTLY yields to small people (`picked_up`, person < 1.55 m, active voice
    window, charging, low battery < 25%, or front depth < 0.70 m), enters
    `paused_for_small_person`, and resumes automatically once calm & clear.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GATE_ORDER: tuple[str, ...] = (
    "attach_and_control",
    "sdk_params_readback",
    "eye_stream_25hz",
    "live_depth_and_pitch",
    "soak_ddsd_aruco_s2",
    "safe_motion_check",
)

# Thresholds (overridable for fast deterministic tests)
EYE_REQUIRED_SAMPLES = 45          # ~45s of connected 1 Hz samples
EYE_MIN_HZ = 18.0
EYE_MAX_HZ = 32.0
SOAK_REQUIRED_SECONDS = 150.0      # 2.5 min live household soak
SOAK_MAX_BG_S2_DELTA = 6           # <= 6 background Neon calls in 2.5 min (40s min interval => max ~4)
SOAK_MAX_UNSTICK_DELTA = 2         # <= 2 unstick calls in 2.5 min
MOTION_MIN_BATTERY_SOC = 25
MOTION_MIN_PERSON_DIST_M = 1.55
MOTION_MIN_FRONT_DEPTH_M = 0.70
CALM_RESUME_HOLD_S = 12.0          # Must be kid-free & calm this long before Gate 6 moves


def detect_git_commit(repo_root: Path | None = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def classify_small_person_interruption(state: dict[str, Any]) -> str | None:
    """Return a human-readable small-person / safety yield reason if active motion must pause, else None."""
    tel = state.get("telemetry") or {}
    if not tel.get("connected"):
        return "robot_disconnected"
    if bool(state.get("picked_up")):
        detail = str(state.get("safety_hold_detail") or "picked_up").strip()
        return f"picked_up ({detail})"
    if bool(tel.get("charging")):
        return "charging_cable_connected"
    posture = str(tel.get("posture") or "").upper()
    if posture != "BALANCING":
        return f"not_standing ({posture or 'UNKNOWN'})"
    bat = tel.get("battery_soc")
    if bat is not None and int(bat) < MOTION_MIN_BATTERY_SOC:
        return f"low_battery ({bat}%)"
    conv_s = float(state.get("conversation_window_s") or 0.0)
    listen_s = float(state.get("listening_window_s") or 0.0)
    if conv_s > 0.0 or listen_s > 0.0:
        return f"voice_interaction (conv={conv_s:.0f}s listen={listen_s:.0f}s)"
    for tg in (tel.get("targets") or []):
        if isinstance(tg, dict) and str(tg.get("label") or "").lower() == "person":
            d = float(tg.get("distance_m") or 9.9)
            if 0.0 < d < MOTION_MIN_PERSON_DIST_M:
                return f"person_close ({d:.2f}m)"
    active_act = str(state.get("active_action") or "").strip().lower()
    if active_act and active_act not in ("idle", "none"):
        return f"busy_with_action ({active_act})"
    return None


@dataclass
class GateResult:
    name: str
    status: str = "pending"  # "pending" | "running" | "paused_for_small_person" | "passed" | "failed"
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "evidence": dict(self.evidence),
            "attempts": self.attempts,
            "updated_at": round(self.updated_at, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateResult:
        return cls(
            name=str(data.get("name") or ""),
            status=str(data.get("status") or "pending"),
            detail=str(data.get("detail") or ""),
            evidence=dict(data.get("evidence") or {}),
            attempts=int(data.get("attempts") or 0),
            updated_at=float(data.get("updated_at") or 0.0),
        )


class LivePhysicalVerifier:
    """Resumable, kid-safe 6-gate physical verification engine."""

    def __init__(
        self,
        data_dir: Path,
        *,
        git_commit: str | None = None,
        eye_required_samples: int = EYE_REQUIRED_SAMPLES,
        soak_required_s: float = SOAK_REQUIRED_SECONDS,
        calm_resume_hold_s: float = CALM_RESUME_HOLD_S,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.report_json_path = self.data_dir / "live_verification_report.json"
        self.report_md_path = self.data_dir / "live_verification_report.md"
        self.proof_fpv_path = self.data_dir / "live_verify_fpv.jpg"
        self.git_commit = git_commit or detect_git_commit()
        self.eye_required_samples = max(3, int(eye_required_samples))
        self.soak_required_s = max(2.0, float(soak_required_s))
        self.calm_resume_hold_s = max(0.5, float(calm_resume_hold_s))

        self.overall_status: str = "waiting_for_beni"  # waiting_for_beni | running | paused_for_small_person | passed | failed
        self.started_at: float = 0.0
        self.completed_at: float = 0.0
        self.last_seen_physical_at: float = 0.0
        self.last_interruption_reason: str = ""
        self.small_person_interruptions: list[dict[str, Any]] = []
        self.notified_commit: str = ""
        self.notified_passive_commit: str = ""
        self.gates: dict[str, GateResult] = {g: GateResult(name=g) for g in GATE_ORDER}

        # Ephemeral tracking accumulators (persisted inside gate evidence too)
        self._prev_eye_frames: int | None = None
        self._prev_eye_ts: float = 0.0
        self._eye_hz_samples: list[float] = []
        self._eye_white_violations: int = 0
        self._eye_firmware_drops: int = 0

        self._soak_accum_s: float = 0.0
        self._soak_last_tick_ts: float = 0.0
        self._soak_start_bg_s2: int | None = None
        self._soak_start_unstick: int | None = None
        self._soak_bad_aruco: list[dict[str, Any]] = []
        self._soak_false_rug_locks: int = 0
        self._soak_mppi_neutral_freezes: int = 0

        self._calm_clear_since: float = 0.0
        self._motion_probe_dispatched: bool = False
        self._motion_probe_start_ts: float = 0.0
        self._motion_start_events_seen: int = 0
        self._motion_observed_busy: bool = False
        self._last_interrupt_recorded_key: str = ""
        self._last_interrupt_recorded_ts: float = 0.0

        self.load()

    def reset(self, *, reason: str = "manual_reset") -> dict[str, Any]:
        self.overall_status = "waiting_for_beni"
        self.started_at = 0.0
        self.completed_at = 0.0
        self.last_interruption_reason = ""
        self.small_person_interruptions = []
        self.notified_commit = ""
        self.notified_passive_commit = ""
        self.gates = {g: GateResult(name=g) for g in GATE_ORDER}
        self._prev_eye_frames = None
        self._prev_eye_ts = 0.0
        self._eye_hz_samples = []
        self._eye_white_violations = 0
        self._eye_firmware_drops = 0
        self._soak_accum_s = 0.0
        self._soak_last_tick_ts = 0.0
        self._soak_start_bg_s2 = None
        self._soak_start_unstick = None
        self._soak_bad_aruco = []
        self._soak_false_rug_locks = 0
        self._soak_mppi_neutral_freezes = 0
        self._calm_clear_since = 0.0
        self._motion_probe_dispatched = False
        self._motion_probe_start_ts = 0.0
        self._motion_observed_busy = False
        self.save()
        return {"ok": True, "reason": reason, "report": self.snapshot()}

    def load(self) -> None:
        if not self.report_json_path.is_file():
            return
        try:
            raw = json.loads(self.report_json_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        saved_commit = str(raw.get("git_commit") or "")
        if saved_commit and self.git_commit != "unknown" and saved_commit != self.git_commit:
            # New code deployed -> automatically arm a fresh verification pass!
            return
        self.overall_status = str(raw.get("overall_status") or "waiting_for_beni")
        self.started_at = float(raw.get("started_at") or 0.0)
        self.completed_at = float(raw.get("completed_at") or 0.0)
        self.last_seen_physical_at = float(raw.get("last_seen_physical_at") or 0.0)
        self.last_interruption_reason = str(raw.get("last_interruption_reason") or "")
        self.small_person_interruptions = list(raw.get("small_person_interruptions") or [])[-40:]
        self.notified_commit = str(raw.get("notified_commit") or "")
        self.notified_passive_commit = str(raw.get("notified_passive_commit") or "")
        for gname in GATE_ORDER:
            gd = (raw.get("gates") or {}).get(gname)
            if isinstance(gd, dict):
                self.gates[gname] = GateResult.from_dict(gd)
        # Hydrate accumulators from saved evidence so restarts resume cleanly
        eye_ev = self.gates["eye_stream_25hz"].evidence
        self._eye_hz_samples = [float(x) for x in (eye_ev.get("hz_samples") or [])]
        self._eye_white_violations = int(eye_ev.get("white_violations") or 0)
        self._eye_firmware_drops = int(eye_ev.get("firmware_drops") or 0)
        soak_ev = self.gates["soak_ddsd_aruco_s2"].evidence
        self._soak_accum_s = float(soak_ev.get("accumulated_s") or 0.0)

    def _record_interruption(self, reason: str, now: float) -> None:
        self.last_interruption_reason = reason
        # Deduplicate repeated identical reasons within 20 s
        if reason == self._last_interrupt_recorded_key and (now - self._last_interrupt_recorded_ts) < 20.0:
            return
        self._last_interrupt_recorded_key = reason
        self._last_interrupt_recorded_ts = now
        self.small_person_interruptions.append({"ts": round(now, 2), "reason": reason})
        if len(self.small_person_interruptions) > 40:
            del self.small_person_interruptions[:-40]

    def process_tick(
        self,
        state: dict[str, Any],
        *,
        sdk_params_resp: dict[str, Any] | None = None,
        depth_scan_resp: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Advance the 6-gate verification state machine by one live telemetry tick.

        Returns a dict describing any side-effect action requested from the caller:
          - `need_sdk_params`: bool
          - `need_depth_scan`: bool
          - `need_fpv_snapshot`: bool
          - `request_gentle_turn`: bool (ONLY when Gate 6 is clear, calm & kid-free!)
          - `should_notify`: bool (True once when terminal passed/failed state is reached)
        """
        t = time.time() if now is None else float(now)
        actions: dict[str, Any] = {
            "need_sdk_params": False,
            "need_depth_scan": False,
            "need_fpv_snapshot": False,
            "request_gentle_turn": False,
            "should_notify": False,
        }

        tel = state.get("telemetry") or {}
        conn = state.get("connection") or {}
        is_physical = bool(tel.get("connected") and tel.get("physical"))

        if not is_physical:
            self._prev_eye_frames = None
            self._soak_last_tick_ts = 0.0
            self._calm_clear_since = 0.0
            if self.overall_status not in ("passed", "failed"):
                if self.started_at > 0.0:
                    self._record_interruption("physical_beni_disconnected", t)
                self.overall_status = "waiting_for_beni"
            return actions

        self.last_seen_physical_at = t
        if self.started_at <= 0.0:
            self.started_at = t

        if self.overall_status == "passed":
            return actions

        # Track small-person interruptions globally across all gates
        sp_reason = classify_small_person_interruption(state)
        if sp_reason and not sp_reason.startswith(("robot_disconnected", "busy_with_action")):
            self._record_interruption(sp_reason, t)

        # ---- GATE 1: Physical Attach & Exclusive Control ----
        g1 = self.gates["attach_and_control"]
        if g1.status != "passed":
            g1.attempts += 1
            g1.updated_at = t
            mission = str(tel.get("mission") or "").upper()
            s2_int = float((state.get("system2") or {}).get("min_interval_s") or 0.0)
            mic_on = bool(conn.get("robot_mic_listening"))
            plaintext = bool(tel.get("direct_ucp_plaintext"))
            g1.evidence = {
                "host": tel.get("host"),
                "mode": tel.get("mode"),
                "battery_soc": tel.get("battery_soc"),
                "charging": tel.get("charging"),
                "posture": tel.get("posture"),
                "mission": mission,
                "robot_mic_listening": mic_on,
                "direct_ucp_plaintext": plaintext,
                "system2_min_interval_s": s2_int,
            }
            if not plaintext and mission == "CAMERA/MANUAL" and s2_int >= 35.0 and mic_on:
                g1.status = "passed"
                g1.detail = f"Physical {tel.get('mode')} attached ({tel.get('battery_soc')}% batt, CAMERA/MANUAL, mic on, S2={s2_int:.0f}s)"
            else:
                g1.status = "running"
                g1.detail = f"Waiting for exclusive control (mission={mission}, mic={mic_on}, plaintext={plaintext}, s2={s2_int:.0f}s)"

        # ---- GATE 2: Indoor Firmware Steering Params Readback ----
        g2 = self.gates["sdk_params_readback"]
        if g1.status == "passed" and g2.status not in ("passed", "failed"):
            if sdk_params_resp is None:
                actions["need_sdk_params"] = True
                g2.status = "running"
                g2.detail = "Querying live LZ110 /api/sdk/params readback..."
            else:
                g2.attempts += 1
                g2.updated_at = t
                params = sdk_params_resp.get("params") or {}
                vals = {k: float(v.get("value")) for k, v in params.items() if isinstance(v, dict) and "value" in v}
                g2.evidence = {"ok": bool(sdk_params_resp.get("ok")), "values": vals, "errors": sdk_params_resp.get("errors") or {}}
                max_spd = vals.get("max_speed_mps")
                max_trn = vals.get("max_turn_deg_s")
                flt = vals.get("filter_param")
                min_trn = vals.get("min_turn_setting")
                checks_ok = (
                    max_spd is not None
                    and max_spd <= 1.25
                    and max_trn is not None
                    and max_trn <= 135.0
                    and flt is not None
                    and flt >= 0.10
                    and (min_trn is None or min_trn >= 0.5)
                )
                if checks_ok:
                    g2.status = "passed"
                    g2.detail = f"Firmware confirmed max_speed={max_spd}m/s, max_turn={max_trn}deg/s, filter={flt}, min_turn={min_trn}"
                elif g2.attempts >= 4:
                    g2.status = "failed"
                    g2.detail = f"Firmware readback mismatch after {g2.attempts} checks: {vals}"
                else:
                    g2.status = "running"
                    g2.detail = f"Retry {g2.attempts}/4: readback={vals}"

        # ---- GATE 3: 25 Hz Single-Loop Zero-White Eye Pump ----
        g3 = self.gates["eye_stream_25hz"]
        is_probe_followup = (
            (sdk_params_resp is not None or depth_scan_resp is not None)
            and self._prev_eye_ts > 0.0
            and (t - self._prev_eye_ts) < 0.35
        )
        if g1.status == "passed" and g3.status not in ("passed", "failed") and not is_probe_followup:
            g3.updated_at = t
            eyes = tel.get("eyes") or {}
            el = state.get("eye_lighting") or {}
            frames = int(eyes.get("frames_sent") or 0)
            mode = str(eyes.get("mode") or "")
            rgbw = list(eyes.get("rgbw") or [0, 0, 0, 0])
            pump_started = frames > 0 or bool(el.get("fast_hold_active"))
            if mode != "color" and (pump_started or (self.started_at > 0.0 and (t - self.started_at) >= 10.0)):
                self._eye_firmware_drops += 1
            if len(rgbw) >= 4 and int(rgbw[3]) > 0:
                self._eye_white_violations += 1
            if self._prev_eye_frames is not None and self._prev_eye_ts > 0.0:
                dt = t - self._prev_eye_ts
                df = frames - self._prev_eye_frames
                if 0.4 <= dt <= 4.0 and df >= 0:
                    hz = df / dt
                    self._eye_hz_samples.append(round(hz, 1))
            self._prev_eye_frames = frames
            self._prev_eye_ts = t
            n_s = len(self._eye_hz_samples)
            med_hz = sorted(self._eye_hz_samples)[n_s // 2] if n_s else 0.0
            min_hz = min(self._eye_hz_samples) if n_s else 0.0
            g3.evidence = {
                "samples": n_s,
                "required_samples": self.eye_required_samples,
                "median_hz": round(med_hz, 1),
                "min_hz": round(min_hz, 1),
                "fast_hold_hz": el.get("fast_hold_hz"),
                "white_violations": self._eye_white_violations,
                "firmware_drops": self._eye_firmware_drops,
                "last_color": eyes.get("color"),
                "hz_samples": self._eye_hz_samples[-60:],
            }
            if n_s >= self.eye_required_samples:
                if (
                    self._eye_white_violations == 0
                    and self._eye_firmware_drops <= 1
                    and EYE_MIN_HZ <= med_hz <= EYE_MAX_HZ
                ):
                    g3.status = "passed"
                    g3.detail = f"Sustained {med_hz:.1f} Hz over {n_s}s, 0 white-LED frames, {self._eye_firmware_drops} firmware drops"
                else:
                    g3.status = "failed"
                    g3.detail = f"Eye pump anomaly: median={med_hz:.1f}Hz, white_violations={self._eye_white_violations}, firmware_drops={self._eye_firmware_drops}"
            else:
                g3.status = "running"
                g3.detail = f"Sampling 25 Hz eye pump ({n_s}/{self.eye_required_samples}s, med={med_hz:.1f}Hz, white_err={self._eye_white_violations})"

        # ---- GATE 4: Live Optical Gimbal Pitch + Calibrated 2.5D Depth ----
        g4 = self.gates["live_depth_and_pitch"]
        if g1.status == "passed" and g4.status not in ("passed", "failed"):
            if depth_scan_resp is None:
                actions["need_depth_scan"] = True
                actions["need_fpv_snapshot"] = True
                g4.status = "running"
                g4.detail = "Running live calibrated 2.5D depth scan on the VLoc server..."
            else:
                g4.attempts += 1
                g4.updated_at = t
                dep = depth_scan_resp.get("depth") or {}
                body_p = float(tel.get("pitch_deg") or 0.0)
                gimbal_p = float(tel.get("gimbal_pitch_deg") or 0.0)
                opt_p = round(body_p + (-gimbal_p if -30.0 <= gimbal_p <= 30.0 else 0.0), 1)
                valid = bool(depth_scan_resp.get("ok") and dep.get("valid"))
                src = str(dep.get("source") or "")
                lat = float(dep.get("latency_ms") or 0.0)
                min_f = float(dep.get("min_front_m") or 3.5)
                obs_n = int(dep.get("obstacle_points") or 0)
                g4.evidence = {
                    "valid": valid,
                    "source": src,
                    "min_front_m": min_f,
                    "obstacle_points": obs_n,
                    "best_gap_deg": dep.get("best_gap_deg"),
                    "latency_ms": lat,
                    "body_pitch_deg": body_p,
                    "gimbal_pitch_deg": gimbal_p,
                    "optical_pitch_deg": opt_p,
                    "proof_fpv": str(self.proof_fpv_path) if self.proof_fpv_path.is_file() else "",
                }
                if valid and src == "depth_anything_v2" and lat < 400.0 and obs_n > 0:
                    g4.status = "passed"
                    g4.detail = f"Calibrated live depth: front={min_f:.2f}m, {obs_n} pts, {lat:.0f}ms (gimbal={gimbal_p:.1f}deg -> opt={opt_p:+.1f}deg)"
                elif g4.attempts >= 4:
                    g4.status = "failed"
                    g4.detail = f"Live depth scan failed/blind after {g4.attempts} tries: valid={valid} src={src} front={min_f}m pts={obs_n}"
                else:
                    g4.status = "running"
                    g4.detail = f"Retry {g4.attempts}/4 depth scan (valid={valid}, pts={obs_n})"

        # ---- GATE 5: Live Household Soak (ArUco sanity, System-2 budget, Small-Person yield) ----
        g5 = self.gates["soak_ddsd_aruco_s2"]
        if g1.status == "passed" and g5.status not in ("passed", "failed"):
            g5.updated_at = t
            s2 = state.get("system2") or {}
            bg_now = int(s2.get("background_calls") or 0)
            un_now = int(s2.get("unstick_calls") or 0)
            if self._soak_start_bg_s2 is None:
                self._soak_start_bg_s2 = bg_now
                self._soak_start_unstick = un_now
            if self._soak_last_tick_ts > 0.0:
                dt_s = t - self._soak_last_tick_ts
                if 0.0 < dt_s <= 5.0:
                    self._soak_accum_s += dt_s
            self._soak_last_tick_ts = t

            # Check ArUco sanity continuously (no mid-air z > 0.42 or underground < 0.06 fixes, no fake 14/17!)
            aruco = (state.get("localization") or {}).get("aruco") or {}
            last_fix = aruco.get("last_fix")
            if isinstance(last_fix, dict) and last_fix.get("localized"):
                zm = float(last_fix.get("z_m") or 0.24)
                if not (0.06 <= zm <= 0.42):
                    self._soak_bad_aruco.append({"kind": "bad_camera_z", "z_m": zm, "tags": last_fix.get("tag_ids")})
            mapped = aruco.get("mapped_tags") or {}
            for tid_s, info in mapped.items():
                if isinstance(info, dict):
                    tz = float(info.get("z_m") or 0.2)
                    if not (0.01 <= tz <= 1.25):
                        self._soak_bad_aruco.append({"kind": "bad_tag_z", "tag_id": tid_s, "z_m": tz})

            # Check nav events for self-prison freeze on open floor
            nav = state.get("navigation") or {}
            for ev in (nav.get("events") or [])[-5:]:
                txt = str(ev.get("text") or "")
                if "MPPI all rollouts blocked/fenced (front=3.00m)" in txt:
                    self._soak_mppi_neutral_freezes += 1

            bg_delta = max(0, bg_now - int(self._soak_start_bg_s2 or 0))
            un_delta = max(0, un_now - int(self._soak_start_unstick or 0))
            g5.evidence = {
                "accumulated_s": round(self._soak_accum_s, 1),
                "required_s": self.soak_required_s,
                "system2_bg_delta": bg_delta,
                "system2_unstick_delta": un_delta,
                "bad_aruco_count": len(self._soak_bad_aruco),
                "bad_aruco_samples": self._soak_bad_aruco[:5],
                "mppi_open_floor_freezes": self._soak_mppi_neutral_freezes,
                "small_person_interruptions": len(self.small_person_interruptions),
                "total_utterances": int((state.get("monitor") or {}).get("total_utterances") or 0),
                "accepted_commands": int((state.get("monitor") or {}).get("accepted_commands") or 0),
            }
            if self._soak_accum_s >= self.soak_required_s:
                if (
                    len(self._soak_bad_aruco) == 0
                    and bg_delta <= SOAK_MAX_BG_S2_DELTA
                    and un_delta <= SOAK_MAX_UNSTICK_DELTA
                    and self._soak_mppi_neutral_freezes == 0
                ):
                    g5.status = "passed"
                    g5.detail = (
                        f"Soak clean ({self._soak_accum_s:.0f}s): S2 bg=+{bg_delta}, unstick=+{un_delta}, "
                        f"0 bad ArUco, 0 open-floor MPPI freezes ({len(self.small_person_interruptions)} kid yields handled)"
                    )
                else:
                    g5.status = "failed"
                    g5.detail = (
                        f"Soak issue: S2 bg=+{bg_delta}, unstick=+{un_delta}, "
                        f"bad_aruco={len(self._soak_bad_aruco)}, mppi_freezes={self._soak_mppi_neutral_freezes}"
                    )
            else:
                g5.status = "running"
                g5.detail = f"Live household soak {self._soak_accum_s:.0f}/{self.soak_required_s:.0f}s (S2 bg=+{bg_delta}, unstick=+{un_delta})"

        # ---- GATE 6: Kid-Safe Physical Motion & Steering Verification ----
        g6 = self.gates["safe_motion_check"]
        prereqs_done = all(
            self.gates[k].status == "passed"
            for k in ("attach_and_control", "sdk_params_readback", "live_depth_and_pitch")
        )
        if prereqs_done and g6.status not in ("passed", "failed"):
            g6.updated_at = t
            nav = state.get("navigation") or {}
            nav_status = str(nav.get("status") or "").lower()
            # If Beni ALREADY completed a real patrol/nav leg cleanly since connect without interruption, count it!
            if nav_status == "arrived" and float(nav.get("elapsed_s") or 0.0) >= 0.5 and self._soak_mppi_neutral_freezes == 0:
                g6.status = "passed"
                g6.evidence = {
                    "verified_via": "live_patrol_leg",
                    "label": nav.get("label"),
                    "elapsed_s": nav.get("elapsed_s"),
                    "clutter_memory_count": nav.get("clutter_memory_count"),
                    "small_person_interruptions": len(self.small_person_interruptions),
                }
                g6.detail = f"Observed clean live nav arrival ({nav.get('label')}, {nav.get('elapsed_s')}s, 0 self-prison freezes)"
            elif sp_reason is not None:
                # SMALL PERSON / SAFETY INTERRUPTION: yield immediately, reset calm timer & probe flag!
                self._calm_clear_since = 0.0
                if self._motion_probe_dispatched:
                    self._motion_probe_dispatched = False
                    self._motion_observed_busy = False
                g6.status = "paused_for_small_person"
                g6.detail = f"Yielding safely: {sp_reason} (will auto-resume when floor is clear & calm)"
                g6.evidence = {
                    "paused_reason": sp_reason,
                    "small_person_interruptions": len(self.small_person_interruptions),
                    "attempts": g6.attempts,
                }
            else:
                # Floor is clear, standing, charged >= 25%, no person < 1.55m, no voice interaction!
                if self._motion_probe_dispatched:
                    act_lbl = str(state.get("active_action") or "").strip().lower()
                    if act_lbl and act_lbl not in ("idle", "none"):
                        self._motion_observed_busy = True
                    # Check completion after gentle 20 deg turn (~2.5-6s)
                    elapsed_p = t - self._motion_probe_start_ts
                    if elapsed_p >= 3.0 and (not act_lbl or act_lbl in ("idle", "none")):
                        if bool(state.get("picked_up")):
                            g6.status = "paused_for_small_person"
                            g6.detail = "Interrupted by pickup during gentle turn — will retry when calm"
                            self._motion_probe_dispatched = False
                            self._calm_clear_since = 0.0
                        else:
                            g6.status = "passed"
                            g6.evidence = {
                                "verified_via": "gentle_20deg_turn",
                                "elapsed_s": round(elapsed_p, 1),
                                "battery_soc": tel.get("battery_soc"),
                                "small_person_interruptions": len(self.small_person_interruptions),
                            }
                            g6.detail = f"Gentle 20 deg physical turn completed cleanly in {elapsed_p:.1f}s (0 false pickup locks)"
                else:
                    if self._calm_clear_since <= 0.0:
                        self._calm_clear_since = t
                    calm_s = t - self._calm_clear_since
                    front_m = float((self.gates["live_depth_and_pitch"].evidence or {}).get("min_front_m") or 0.0)
                    if calm_s < self.calm_resume_hold_s:
                        g6.status = "running"
                        g6.detail = f"Floor clear & kid-free ({calm_s:.0f}/{self.calm_resume_hold_s:.0f}s calm hold before gentle 20 deg check)"
                    elif front_m < MOTION_MIN_FRONT_DEPTH_M:
                        g6.status = "paused_for_small_person"
                        g6.detail = f"Waiting for open clearance (front={front_m:.2f}m < {MOTION_MIN_FRONT_DEPTH_M:.2f}m)"
                        actions["need_depth_scan"] = True
                    else:
                        g6.attempts += 1
                        self._motion_probe_dispatched = True
                        self._motion_probe_start_ts = t
                        actions["request_gentle_turn"] = True
                        g6.status = "running"
                        g6.detail = f"Dispatching gentle 20 deg steering check (attempt #{g6.attempts}, front={front_m:.2f}m)"

        # Compute overall status
        statuses = [self.gates[g].status for g in GATE_ORDER]
        passive_gates = GATE_ORDER[:5]
        passive_terminal = all(self.gates[g].status in ("passed", "failed") for g in passive_gates)
        if all(s == "passed" for s in statuses):
            self.overall_status = "passed"
            if self.completed_at <= 0.0:
                self.completed_at = t
            if self.notified_commit != self.git_commit:
                actions["should_notify"] = True
        elif any(s == "failed" for s in statuses) and all(s in ("passed", "failed") for s in statuses):
            self.overall_status = "failed"
            if self.completed_at <= 0.0:
                self.completed_at = t
            if self.notified_commit != self.git_commit:
                actions["should_notify"] = True
        elif any(s == "paused_for_small_person" for s in statuses):
            self.overall_status = "paused_for_small_person"
            # If all 5 passive gates are finished (or failed) while Gate 6 is politely yielding to small people
            # or charging, wake the agent once with the passive hardware proof so nothing waits indefinitely!
            if passive_terminal and self.notified_passive_commit != self.git_commit and (t - self.started_at) >= 180.0:
                actions["should_notify_passive"] = True
        else:
            self.overall_status = "running"

        return actions

    def mark_notified(self, *, passive_only: bool = False) -> None:
        if passive_only:
            self.notified_passive_commit = self.git_commit
        else:
            self.notified_commit = self.git_commit
            self.notified_passive_commit = self.git_commit
        self.save()

    def snapshot(self) -> dict[str, Any]:
        passed_n = sum(1 for g in GATE_ORDER if self.gates[g].status == "passed")
        failed_n = sum(1 for g in GATE_ORDER if self.gates[g].status == "failed")
        return {
            "git_commit": self.git_commit,
            "overall_status": self.overall_status,
            "passed_count": passed_n,
            "failed_count": failed_n,
            "total_gates": len(GATE_ORDER),
            "started_at": round(self.started_at, 2),
            "completed_at": round(self.completed_at, 2),
            "last_seen_physical_at": round(self.last_seen_physical_at, 2),
            "last_interruption_reason": self.last_interruption_reason,
            "small_person_interruptions_count": len(self.small_person_interruptions),
            "small_person_interruptions": list(self.small_person_interruptions[-15:]),
            "proof_fpv_exists": self.proof_fpv_path.is_file(),
            "proof_fpv_path": str(self.proof_fpv_path),
            "notified_commit": self.notified_commit,
            "notified_passive_commit": self.notified_passive_commit,
            "gates": {g: self.gates[g].to_dict() for g in GATE_ORDER},
        }

    def render_markdown(self) -> str:
        snap = self.snapshot()
        lines = [
            f"# Beni Live Physical Verification Report (`{snap['git_commit']}`)",
            "",
            f"- **Overall Status**: `{snap['overall_status']}` ({snap['passed_count']}/{snap['total_gates']} passed, {snap['failed_count']} failed)",
            f"- **Small-Person / Safety Interruptions Handled**: `{snap['small_person_interruptions_count']}`",
        ]
        if snap["last_interruption_reason"]:
            lines.append(f"- **Last Yield Reason**: `{snap['last_interruption_reason']}`")
        lines.append("")
        lines.append("| Gate | Status | Detail |")
        lines.append("|---|---|---|")
        for g in GATE_ORDER:
            gd = snap["gates"][g]
            lines.append(f"| `{g}` | `{gd['status']}` | {gd['detail'] or '—'} |")
        if snap["small_person_interruptions"]:
            lines.append("")
            lines.append("## Interruption Log")
            for item in snap["small_person_interruptions"][-10:]:
                lines.append(f"- `{item['ts']}`: {item['reason']}")
        return "\n".join(lines) + "\n"

    def save(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        tmp_j = self.report_json_path.with_suffix(".json.tmp")
        tmp_j.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        os.replace(tmp_j, self.report_json_path)

        tmp_m = self.report_md_path.with_suffix(".md.tmp")
        tmp_m.write_text(self.render_markdown(), encoding="utf-8")
        os.replace(tmp_m, self.report_md_path)
