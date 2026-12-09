"""Active Speaker Identification ("Who Is Talking?") for Beni.

Physical Beni (LZ110) has a mono onboard mic stream without hardware azimuth/DOA over Zenoh.
To determine WHICH person in a multi-person room said "follow me" or "come here", this module
combines:
  1. A rolling 3.5-second FPV frame ring buffer (~4 fps) so we inspect frames captured *during*
     the spoken utterance as well as immediately after.
  2. Per-person upper-body / head-region motion delta between during-speech and current frames.
  3. Fast 2-frame multimodal attribution (Gemini 2.5 Flash -> OpenAI gpt-4o-mini) scoring who is
     facing/looking at Beni, speaking, or gesturing/beckoning between frame 1 and frame 2.
  4. Onboard Zenoh AI target matching (`target_id`) so `client.tracking.lock_target(target_id)`
     locks onto the exact speaker instead of a random nearby bystander.
  5. Optional brisk panoramic scan when no person is currently in the camera's field of view.
"""

from __future__ import annotations

import base64
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx
import numpy as np

from beni_droid.config import DroidConfig
from beni_droid.household import KNOWN_VOICE_TIERS, is_child_group, person_id_choices
from beni_droid.visual_reflex import decode_gray
from beni_droid.world_model import RoomWorldModel, _compress_jpeg, _extract_json

logger = logging.getLogger(__name__)

_SPEAKER_PROMPT = """You are helping a floor-level robot dog identify WHICH person in the room just spoke a command to it ("{transcript}").
Image 1 was captured DURING the speech; Image 2 was captured right AFTER the speech (if only 1 image is provided, analyze it directly).
Return ONLY compact valid JSON:
{{
  "people": [
    {{
      "person_id": "person_1",
      "matched_person_id": "__PERSON_IDS__|\"\"",
      "match_confidence": 0.0,
      "age_group": "adult|child|unknown",
      "appearance": "short description e.g. man in grey shirt sitting on couch",
      "bbox": [0.5, 0.45, 0.22, 0.55],
      "bearing_x": 0.0,
      "approx_dist_m": 2.0,
      "facing_beni": true,
      "looking_at_beni": true,
      "mouth_speaking": false,
      "gesture": "none|waving|beckoning|pointing|leaning_in",
      "speaker_likelihood": 0.85,
      "reason": "short 4-10 word visual cue explanation"
    }}
  ],
  "likely_speaker_id": "person_1|\"\"",
  "ambiguous": false
}}
Rules:
- Rank people by who is most likely addressing the robot: looking directly at the camera, gesturing/beckoning/waving, leaning in, mouth open/talking, or moving between Image 1 and Image 2.
- bbox is normalized [cx, cy, w, h] in 0..1; bearing_x is -1.0 (left) to +1.0 (right).
- Set ambiguous=true ONLY if 2+ people are both actively looking at the robot with similar likelihood.""".replace("__PERSON_IDS__", person_id_choices())


@dataclass
class SpeakerMatch:
    """Result of identifying who spoke a person-directed command."""

    found: bool = False
    person_id: str = ""
    target_id: int | None = None
    appearance: str = ""
    bearing_x: float = 0.0
    approx_dist_m: float = 2.0
    bbox: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.25, 0.5])
    confidence: float = 0.0
    ambiguous: bool = False
    reason: str = ""
    backend: str = ""
    latency_ms: float = 0.0
    voice_speaker_id: str = ""
    voice_speaker_name: str = ""
    matched_by: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "person_id": self.person_id,
            "target_id": self.target_id,
            "appearance": self.appearance,
            "bearing_x": round(self.bearing_x, 3),
            "approx_dist_m": round(self.approx_dist_m, 2),
            "bbox": [round(v, 3) for v in self.bbox],
            "confidence": round(self.confidence, 3),
            "ambiguous": self.ambiguous,
            "reason": self.reason,
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 1),
            "voice_speaker_id": self.voice_speaker_id,
            "voice_speaker_name": self.voice_speaker_name,
            "matched_by": self.matched_by,
            "candidates": self.candidates,
        }


def compute_roi_motion(prev_jpeg: bytes | None, curr_jpeg: bytes | None, bbox: list[float]) -> float:
    """Measure normalized upper-body / head pixel motion (`0.0..1.0`) inside a person's bbox."""
    g1 = decode_gray(prev_jpeg, size=(120, 90))
    g2 = decode_gray(curr_jpeg, size=(120, 90))
    if g1 is None or g2 is None or g1.shape != g2.shape or len(bbox) < 4:
        return 0.0
    h, w = g1.shape
    cx, cy, bw, bh = [float(v) for v in bbox[:4]]
    x0 = max(0, int((cx - bw * 0.45) * w))
    x1 = min(w, int((cx + bw * 0.45) * w))
    # Focus on top 60% of person bbox (head, mouth, shoulders, waving hands)
    y0 = max(0, int((cy - bh * 0.50) * h))
    y1 = min(h, int((cy + bh * 0.12) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    patch1 = g1[y0:y1, x0:x1]
    patch2 = g2[y0:y1, x0:x1]
    diff = float(np.mean(np.abs((patch2 - float(np.mean(patch2))) - (patch1 - float(np.mean(patch1))))))
    return max(0.0, min(1.0, diff / 22.0))


class SpeakerLocator:
    """Identifies the active speaker in the room using rolling FPV frames + VLM + onboard AI tracking."""

    def __init__(
        self,
        config: DroidConfig,
        world_model: RoomWorldModel,
        *,
        analyzer: Any = None,
        person_binder: Any = None,
    ) -> None:
        self.config = config
        self.world = world_model
        self._custom_analyzer = analyzer
        self.person_binder = person_binder
        self._frames: deque[tuple[float, bytes]] = deque(maxlen=16)
        self._last_record_ts: float = 0.0
        self._http: httpx.AsyncClient | None = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=4.0))
        return self._http

    async def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self._http = None

    def record_frame(self, jpeg_bytes: bytes | None) -> None:
        """Sample FPV frames at ~4 Hz into the rolling speech-context buffer."""
        if not jpeg_bytes:
            return
        now = time.monotonic()
        if now - self._last_record_ts < 0.24:
            return
        self._last_record_ts = now
        self._frames.append((now, jpeg_bytes))

    def get_speech_window_frames(self, utterance_ms: int = 1200) -> tuple[bytes | None, bytes | None]:
        """Return `(frame_during_speech, latest_frame)` from the rolling buffer."""
        if not self._frames:
            return None, None
        now = time.monotonic()
        latest_ts, latest_jpg = self._frames[-1]
        lookback_s = max(0.35, min(2.8, (utterance_ms / 1000.0) * 0.65))
        target_ts = latest_ts - lookback_s
        during_jpg = self._frames[0][1]
        best_err = float("inf")
        for ts, jpg in self._frames:
            err = abs(ts - target_ts)
            if err < best_err:
                best_err = err
                during_jpg = jpg
        if now - latest_ts > 4.0:
            return None, None
        return during_jpg, latest_jpg

    def _match_onboard_target(self, bbox: list[float], targets: list[Any]) -> int | None:
        """Map a visual person bbox `[cx, cy, w, h]` to the closest onboard Zenoh `target_id`."""
        if not targets or len(bbox) < 4:
            return None
        cx = float(bbox[0])
        cy = float(bbox[1])
        best_id: int | None = None
        best_dist = 0.30
        for tg in targets:
            lbl = str(getattr(tg, "label", "") if not isinstance(tg, dict) else tg.get("label", "")).lower()
            if lbl and lbl != "person":
                continue
            tcx = float(getattr(tg, "cx", 0.5) if not isinstance(tg, dict) else tg.get("cx", 0.5))
            tcy = float(getattr(tg, "cy", 0.5) if not isinstance(tg, dict) else tg.get("cy", 0.5))
            tid = getattr(tg, "target_id", None) if not isinstance(tg, dict) else tg.get("id")
            d = abs(tcx - cx) + 0.4 * abs(tcy - cy)
            if d < best_dist and tid is not None:
                best_dist = d
                best_id = int(tid)
        return best_id

    async def identify_in_view(
        self,
        *,
        during_jpeg: bytes | None,
        current_jpeg: bytes | None,
        onboard_targets: list[Any],
        transcript: str = "follow me",
        voice_identity: dict[str, Any] | None = None,
    ) -> SpeakerMatch:
        """Identify the most likely speaker among people currently visible in the camera view."""
        t0 = time.perf_counter()
        if current_jpeg is None:
            current_jpeg = during_jpeg

        vlm_data: dict[str, Any] | None = None
        backend = "heuristic"

        if current_jpeg is not None:
            f1 = _compress_jpeg(during_jpeg, max_width=448, quality=72) if during_jpeg else None
            f2 = _compress_jpeg(current_jpeg, max_width=448, quality=72)

            if self._custom_analyzer is not None:
                res = self._custom_analyzer(f1, f2, transcript)
                if hasattr(res, "__await__"):
                    res = await res
                if isinstance(res, dict):
                    vlm_data = res
                    backend = "custom"

            if vlm_data is None and getattr(self.config, "allow_cloud_vlm_fallback", False):
                if self.config.openai_api_key:
                    vlm_data = await self._ask_openai(f1, f2, transcript)
                    if vlm_data is not None:
                        backend = f"openai:{self.config.openai_vision_model}"

                if vlm_data is None and self.config.gemini_api_key and not getattr(self, "_gemini_disabled", False):
                    vlm_data = await self._ask_gemini(f1, f2, transcript)
                    if vlm_data is not None:
                        backend = f"gemini:{self.config.gemini_vision_model}"

        candidates: list[dict[str, Any]] = []
        if vlm_data and isinstance(vlm_data.get("people"), list) and vlm_data["people"]:
            for idx, p in enumerate(vlm_data["people"]):
                if not isinstance(p, dict):
                    continue
                bbox = p.get("bbox")
                if not (isinstance(bbox, list) and len(bbox) == 4):
                    bx_raw = max(-1.0, min(1.0, float(p.get("bearing_x", 0.0))))
                    bbox = [0.5 + bx_raw * 0.4, 0.45, 0.24, 0.55]
                bbox_f = [float(v) for v in bbox[:4]]
                bx = max(-1.0, min(1.0, float(p.get("bearing_x", (bbox_f[0] - 0.5) * 2.0))))
                dist = max(0.3, min(10.0, float(p.get("approx_dist_m", 2.0))))
                motion_cue = compute_roi_motion(during_jpeg, current_jpeg, bbox_f)
                vlm_score = max(0.0, min(1.0, float(p.get("speaker_likelihood", 0.5))))
                facing = bool(p.get("facing_beni", False))
                looking = bool(p.get("looking_at_beni", facing))
                mouth = bool(p.get("mouth_speaking", False))
                gesture = str(p.get("gesture", "none")).strip().lower()
                # Blend VLM attribution (72%) + upper-body speech-window motion (18%) + facing/gesture tie-break (10%)
                cue_bonus = (0.04 if looking else 0.0) + (0.04 if mouth else 0.0) + (0.04 if gesture not in ("", "none") else 0.0)
                combined = min(1.0, vlm_score * 0.72 + motion_cue * 0.18 + cue_bonus)
                tid = self._match_onboard_target(bbox_f, onboard_targets)
                candidates.append(
                    {
                        "person_id": str(p.get("person_id") or f"person_{idx + 1}"),
                        "matched_person_id": str(p.get("matched_person_id") or "").strip().lower(),
                        "match_confidence": float(p.get("match_confidence") or 0.0),
                        "age_group": str(p.get("age_group") or "").strip().lower(),
                        "target_id": tid,
                        "label": str(p.get("person_id") or f"Person {idx + 1}"),
                        "appearance": str(p.get("appearance") or "person").strip()[:80],
                        "bbox": [round(v, 3) for v in bbox_f],
                        "bearing_x": round(bx, 3),
                        "approx_dist_m": round(dist, 2),
                        "facing_beni": facing,
                        "looking_at_beni": looking,
                        "mouth_speaking": mouth,
                        "gesture": gesture,
                        "motion_cue": round(motion_cue, 3),
                        "speaking_score": round(combined, 3),
                        "reason": str(p.get("reason") or ("looking at Beni" if looking else "visible person"))[:90],
                        "last_seen_ts": time.time(),
                    }
                )
        else:
            # Offline / fast fallback: rank onboard Zenoh person targets by upper-body motion + centrality + proximity
            people_targets = [
                tg
                for tg in (onboard_targets or [])
                if str(getattr(tg, "label", "") if not isinstance(tg, dict) else tg.get("label", "")).lower() in ("", "person")
            ]
            for idx, tg in enumerate(people_targets):
                cx = float(getattr(tg, "cx", 0.5) if not isinstance(tg, dict) else tg.get("cx", 0.5))
                cy = float(getattr(tg, "cy", 0.5) if not isinstance(tg, dict) else tg.get("cy", 0.5))
                bw = float(getattr(tg, "width", 0.25) if not isinstance(tg, dict) else tg.get("w", 0.25))
                bh = float(getattr(tg, "height", 0.5) if not isinstance(tg, dict) else tg.get("h", 0.5))
                dist = float(getattr(tg, "distance_m", 2.0) if not isinstance(tg, dict) else tg.get("distance_m", 2.0)) or 2.0
                tid = getattr(tg, "target_id", idx + 1) if not isinstance(tg, dict) else tg.get("id", idx + 1)
                known_id = str(getattr(tg, "known_identity", "") if not isinstance(tg, dict) else tg.get("known_identity", "")).strip()
                tg_app = str(getattr(tg, "appearance", "") if not isinstance(tg, dict) else tg.get("appearance", "")).strip()
                age_grp = str(getattr(tg, "age_group", "") if not isinstance(tg, dict) else tg.get("age_group", "")).strip().lower()
                bbox_f = [cx, cy, bw, bh]
                motion_cue = compute_roi_motion(during_jpeg, current_jpeg, bbox_f)
                centrality = max(0.0, 1.0 - abs(cx - 0.5) * 1.6)
                prox = max(0.0, 1.0 - min(dist, 4.5) / 4.5)
                score = min(1.0, motion_cue * 0.55 + centrality * 0.25 + prox * 0.20)
                candidates.append(
                    {
                        "person_id": known_id or f"person_{tid}",
                        "target_id": int(tid) if tid is not None else None,
                        "known_identity": known_id,
                        "age_group": age_grp,
                        "label": known_id.title() if known_id else f"Person #{tid}",
                        "appearance": tg_app or (known_id.title() if known_id else "detected person"),
                        "bbox": [round(v, 3) for v in bbox_f],
                        "bearing_x": round(max(-1.0, min(1.0, (cx - 0.5) * 2.0)), 3),
                        "approx_dist_m": round(dist, 2),
                        "facing_beni": True,
                        "looking_at_beni": centrality > 0.65,
                        "mouth_speaking": False,
                        "gesture": "motion" if motion_cue > 0.35 else "none",
                        "motion_cue": round(motion_cue, 3),
                        "speaking_score": round(score, 3),
                        "reason": (
                            f"active motion ({motion_cue:.2f}) during speech"
                            if motion_cue > 0.25
                            else "closest centered person"
                        ),
                        "last_seen_ts": time.time(),
                    }
                )

        ms = (time.perf_counter() - t0) * 1000.0
        if not candidates:
            return SpeakerMatch(found=False, reason="No people visible in current view", backend=backend, latency_ms=ms)

        # Reconcile visual candidates against household profiles (face contact sheet + torso re-ID + demographics)
        if self.person_binder is not None:
            self.person_binder.reconcile_vlm_people(
                candidates,
                jpeg_bytes=current_jpeg,
                room=getattr(self.world, "room_type", "living room"),
                pose=(
                    float(getattr(self.world, "pose_x_m", 0.0)),
                    float(getattr(self.world, "pose_y_m", 0.0)),
                    float(getattr(self.world, "pose_yaw_deg", 0.0)),
                ),
                active_voice_identity=voice_identity,
            )

        # Fuse voiceprint identity & role/age-group cues with visual person tracks
        vsid = str((voice_identity or {}).get("speaker_id") or (voice_identity or {}).get("identity") or "").strip().lower()
        vname = str((voice_identity or {}).get("speaker_name") or (vsid.title() if vsid not in ("", "other", "unknown") else "")).strip()
        vrole = str((voice_identity or {}).get("speaker_role") or "").strip().lower()
        vgroup = str((voice_identity or {}).get("family_group") or "").strip().lower()
        vtier = str((voice_identity or {}).get("tier") or "").strip().lower()
        has_known_voice = vsid not in ("", "other", "unknown") and vtier in KNOWN_VOICE_TIERS

        # Attach onboard known_identity / age_group metadata to VLM candidates by target_id when available
        tg_by_id = {
            int(getattr(tg, "target_id", -1) if not isinstance(tg, dict) else tg.get("id", -1)): tg
            for tg in (onboard_targets or [])
        }
        exact_match_count = 0
        for c in candidates:
            tg = tg_by_id.get(int(c["target_id"])) if c.get("target_id") is not None else None
            if tg is not None:
                if not c.get("known_identity"):
                    c["known_identity"] = str(getattr(tg, "known_identity", "") if not isinstance(tg, dict) else tg.get("known_identity", "")).strip()
                if not c.get("age_group"):
                    c["age_group"] = str(getattr(tg, "age_group", "") if not isinstance(tg, dict) else tg.get("age_group", "")).strip().lower()

            matched_by = ""
            if has_known_voice:
                haystack = " ".join(
                    [
                        str(c.get("known_identity") or ""),
                        str(c.get("person_id") or ""),
                        str(c.get("label") or ""),
                        str(c.get("appearance") or ""),
                    ]
                ).lower()
                tokens = set(haystack.replace("_", " ").replace("-", " ").split())
                if vsid in tokens or (vname and vname.lower() in tokens):
                    c["speaking_score"] = round(min(1.0, float(c["speaking_score"]) + 0.52), 3)
                    matched_by = "voice_identity_exact"
                    c["reason"] = f"matched {vname}'s voice to visible {c.get('appearance') or vsid}"[:90]
                    exact_match_count += 1
                else:
                    age_grp = str(c.get("age_group") or "").lower()
                    is_child_vis = age_grp == "child" or any(w in tokens for w in ("child", "boy", "kid", "toddler"))
                    is_adult_vis = age_grp == "adult" or any(w in tokens for w in ("adult", "man", "woman", "mum", "mom", "dad", "grandma"))
                    if is_child_group(vgroup) or vrole == "family_child":
                        if is_child_vis:
                            c["speaking_score"] = round(min(1.0, float(c["speaking_score"]) + 0.30), 3)
                            matched_by = "voice_role_child"
                            c["reason"] = f"matched child voice ({vname}) to child track"[:90]
                    elif vrole in ("owner", "family_adult"):
                        if is_adult_vis and not is_child_vis:
                            c["speaking_score"] = round(min(1.0, float(c["speaking_score"]) + 0.16), 3)
                            matched_by = "voice_role_adult"
                            c["reason"] = f"matched adult voice ({vname}) to adult track"[:90]
            c["matched_by"] = matched_by
            if matched_by:
                c["voice_speaker_id"] = vsid
                c["voice_speaker_name"] = vname

        candidates.sort(key=lambda c: float(c.get("speaking_score", 0.0)), reverse=True)
        best = candidates[0]
        ambiguous = bool(vlm_data.get("ambiguous", False)) if vlm_data else False
        if best.get("matched_by") == "voice_identity_exact" and exact_match_count == 1:
            # Unique voiceprint-to-person match resolves multi-person visual ambiguity cleanly!
            ambiguous = False
        elif len(candidates) >= 2:
            gap = float(best["speaking_score"]) - float(candidates[1]["speaking_score"])
            if gap < 0.14:
                ambiguous = True

        # Always tag best candidate with identified voice speaker when not ambiguous
        if has_known_voice and not ambiguous and not best.get("voice_speaker_id"):
            best["voice_speaker_id"] = vsid
            best["voice_speaker_name"] = vname

        # Update World Model with identified people & active speaker (+ named speaker room map!)
        self.world.people = list(candidates)
        best["is_active_speaker"] = True
        self.world.set_active_speaker(best)
        if self.person_binder is not None and has_known_voice and not ambiguous:
            self.person_binder.bind_voice_to_video(
                voice_identity=voice_identity,
                world_people=self.world.people,
                onboard_targets=onboard_targets,
                during_jpeg=during_jpeg,
                current_jpeg=current_jpeg,
                world_model=self.world,
                room=getattr(self.world, "room_type", "living room"),
                pose=(
                    float(getattr(self.world, "pose_x_m", 0.0)),
                    float(getattr(self.world, "pose_y_m", 0.0)),
                    float(getattr(self.world, "pose_yaw_deg", 0.0)),
                ),
                transcript=transcript,
            )

        return SpeakerMatch(
            found=True,
            person_id=str(best["person_id"]),
            target_id=best.get("target_id"),
            appearance=str(best.get("appearance", "")),
            bearing_x=float(best.get("bearing_x", 0.0)),
            approx_dist_m=float(best.get("approx_dist_m", 2.0)),
            bbox=list(best.get("bbox", [0.5, 0.5, 0.25, 0.5])),
            confidence=float(best.get("speaking_score", 0.5)),
            ambiguous=ambiguous,
            reason=str(best.get("reason", "")),
            backend=backend,
            latency_ms=ms,
            voice_speaker_id=str(best.get("voice_speaker_id") or ""),
            voice_speaker_name=str(best.get("voice_speaker_name") or ""),
            matched_by=str(best.get("matched_by") or ""),
            candidates=candidates,
        )

    async def locate_speaker(
        self,
        link: Any,
        *,
        utterance_ms: int = 1200,
        transcript: str = "follow me",
        voice_identity: dict[str, Any] | None = None,
        turn_step_fn: Callable[[float], Awaitable[None]] | None = None,
        max_scan_steps: int = 4,
    ) -> SpeakerMatch:
        """Identify the speaker in current view; scan around the room if unseen or voice-mismatched."""
        during_jpg, latest_jpg = self.get_speech_window_frames(utterance_ms=utterance_ms)
        live_jpg = link.get_latest_jpeg() if hasattr(link, "get_latest_jpeg") else latest_jpg
        targets = list(link.client.telemetry.targets) if (link.connected and link.client is not None) else []

        match = await self.identify_in_view(
            during_jpeg=during_jpg or live_jpg,
            current_jpeg=live_jpg or latest_jpg,
            onboard_targets=targets,
            transcript=transcript,
            voice_identity=voice_identity,
        )
        vsid = str((voice_identity or {}).get("speaker_id") or (voice_identity or {}).get("identity") or "").strip().lower()
        vtier = str((voice_identity or {}).get("tier") or "").strip().lower()
        want_exact_voice = vsid not in ("", "other", "unknown") and vtier in KNOWN_VOICE_TIERS
        # If front view has a known-identity person who is DIFFERENT from who spoke, scan the room to find the real speaker!
        front_is_wrong_known_person = (
            match.found
            and want_exact_voice
            and match.matched_by != "voice_identity_exact"
            and any(bool(c.get("known_identity")) for c in match.candidates)
        )
        if (match.found and not front_is_wrong_known_person) or turn_step_fn is None:
            return match

        # Nobody in front view (or the named voice speaker isn't in front) — brisk panoramic scan!
        import asyncio

        best_match = match if not front_is_wrong_known_person else SpeakerMatch(found=False)
        best_step_idx = -1
        for step_idx in range(max_scan_steps):
            await turn_step_fn(85.0)
            frame1 = link.get_latest_jpeg() if hasattr(link, "get_latest_jpeg") else None
            await asyncio.sleep(0.32)
            frame2 = link.get_latest_jpeg() if hasattr(link, "get_latest_jpeg") else frame1
            targets = list(link.client.telemetry.targets) if (link.connected and link.client is not None) else []
            step_match = await self.identify_in_view(
                during_jpeg=frame1,
                current_jpeg=frame2,
                onboard_targets=targets,
                transcript=transcript,
                voice_identity=voice_identity,
            )
            if step_match.found:
                if (
                    not best_match.found
                    or (step_match.matched_by == "voice_identity_exact" and best_match.matched_by != "voice_identity_exact")
                    or (step_match.matched_by == best_match.matched_by and step_match.confidence > best_match.confidence)
                ):
                    best_match = step_match
                    best_step_idx = step_idx
                # Exact voice-to-person match OR high-confidence visual speaker -> lock immediately!
                if step_match.matched_by == "voice_identity_exact" or (not want_exact_voice and step_match.confidence >= 0.65):
                    return step_match

        # If we found the best speaker at an earlier scan angle, turn back to face them!
        if best_match.found and 0 <= best_step_idx < (max_scan_steps - 1):
            steps_back = (max_scan_steps - 1) - best_step_idx
            await turn_step_fn(-85.0 * steps_back)
            return best_match
        # Never return the wrong known person when the real named speaker wasn't found during scan!
        if best_match.found:
            return best_match
        return SpeakerMatch(found=False) if front_is_wrong_known_person else match

    def _speaker_prompt_and_ref(self, transcript: str) -> tuple[str, bytes | None]:
        base = _SPEAKER_PROMPT.format(transcript=transcript[:120])
        if self.person_binder is None:
            return base, None
        roster = self.person_binder.prompt_roster_text()
        ref_sheet = self.person_binder.build_reference_contact_sheet()
        extra = f"\n\n{roster}"
        if ref_sheet is not None:
            extra += "\nFirst image is the labeled household reference portrait strip; the following image(s) are Beni's speech-window camera frames."
        return base + extra, ref_sheet

    async def _ask_gemini(self, frame1: bytes | None, frame2: bytes, transcript: str) -> dict[str, Any] | None:
        model = self.config.gemini_vision_model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        prompt_txt, ref_sheet = self._speaker_prompt_and_ref(transcript)
        parts: list[dict[str, Any]] = [{"text": prompt_txt}]
        if ref_sheet is not None:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(ref_sheet).decode("ascii")}})
        if frame1 is not None and frame1 != frame2:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(frame1).decode("ascii")}})
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(frame2).decode("ascii")}})
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "maxOutputTokens": 500,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        try:
            resp = await self._client().post(url, params={"key": self.config.gemini_api_key}, json=payload)
            if resp.status_code != 200:
                if resp.status_code in (401, 402, 403):
                    self._gemini_disabled = True
                logger.warning("Gemini speaker locator HTTP %s", resp.status_code)
                return None
            out_parts = resp.json()["candidates"][0]["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in out_parts if isinstance(p, dict))
            return _extract_json(text)
        except Exception as exc:
            logger.warning("Gemini speaker locator error: %s", exc)
            return None

    async def _ask_openai(self, frame1: bytes | None, frame2: bytes, transcript: str) -> dict[str, Any] | None:
        prompt_txt, ref_sheet = self._speaker_prompt_and_ref(transcript)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_txt}]
        if ref_sheet is not None:
            rb64 = base64.b64encode(ref_sheet).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{rb64}", "detail": "low"}})
        if frame1 is not None and frame1 != frame2:
            b64_1 = base64.b64encode(frame1).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_1}", "detail": "low"}})
        b64_2 = base64.b64encode(frame2).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_2}", "detail": "low"}})
        model = self.config.openai_vision_model or "gpt-5.4-mini"
        payload: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": 500,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        }
        if model.startswith("gpt-5"):
            payload["reasoning_effort"] = "none"
        else:
            payload["temperature"] = 0.1
        try:
            resp = await self._client().post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                json=payload,
            )
            if resp.status_code != 200:
                logger.warning("OpenAI speaker locator HTTP %s", resp.status_code)
                return None
            txt = resp.json()["choices"][0]["message"].get("content", "")
            return _extract_json(txt)
        except Exception as exc:
            logger.warning("OpenAI speaker locator error: %s", exc)
            return None
