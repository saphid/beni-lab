"""Wake-Word-Free Multimodal Device-Directed Speech Detection (DDSD) for Beni.

Designed so young children (who naturally treat Beni like a pet dog and don't
say "Hey Beni" first) and family members can talk directly to Beni without a wake word, while
still ignoring TV audio, adult-to-adult chatter, and parent-to-child redirection ("Hey <child's name>, stop!").

4-Signal Multimodal Fusion (< 6 ms total on CPU):
  1. Visual Head-Pose & Eye-Gaze (`HeadGazeEstimator` using OpenCV YuNet 5-point landmarks)
  2. Acoustic Prosody & Close-Mic SNR (`extract_speech_prosody` on raw 16 kHz PCM WAV)
  3. Speaker Identity Prior (`Wespeaker` — dedicated pet-interaction prior for `family_child`)
  4. Lexical Pet-Command vs Human-Vocative / Third-Person Anti-Signals + Recency Continuity

3-Tier Action Policy:
  - `p >= 0.72` -> `"act"`   : Execute immediately (wake-word-free!)
  - `0.48 <= p < 0.72` -> `"perk"`: Gentle Aqua eye-perk + arm 10s listening window (never hijacks patrol!)
  - `p < 0.48` -> `"ignore"` : Drop silently with zero patrol interruption
"""

from __future__ import annotations

import io
import logging
import math
import re
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from beni_droid.household import (
    CHILD_PERSON_IDS,
    EXTRA_WAKE_WORDS,
    KNOWN_VOICE_TIERS,
    VOCATIVE_NAMES,
    name_alternation,
)

logger = logging.getLogger(__name__)

# Default YuNet ONNX location inside repo `data/models/`
DEFAULT_YUNET_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "face_detection_yunet_2023mar.onnx"

# Household human names (from the roster) plus generic vocatives: utterances addressing these names
# ("Hey <child>, stop!", "<owner>, come here") are directed at a PERSON, NOT at Beni!
_GENERIC_VOCATIVES = (
    "mom",
    "mum",
    "mommy",
    "mummy",
    "dad",
    "daddy",
    "babe",
    "honey",
    "bro",
    "dude",
    "guys",
    "everyone",
)
_HUMAN_VOCATIVE_NAMES = tuple(dict.fromkeys((*VOCATIVE_NAMES, *_GENERIC_VOCATIVES)))
_HUMAN_VOCATIVE_START_RE = re.compile(
    r"^(?:hey\s+|hi\s+|yo\s+|ok\s+|okay\s+|no\s+|wait\s+|stop\s+)?\b("
    + name_alternation(_HUMAN_VOCATIVE_NAMES)
    + r")\b(?:[\s,!?.]+|$)"
)
_HUMAN_VOCATIVE_END_RE = re.compile(
    r"(?:[\s,]+)\b(" + name_alternation(_HUMAN_VOCATIVE_NAMES) + r")\s*[!?.]*$"
)

# Third-person references talking ABOUT Beni ("Benny is stuck", "I think Benny can't", "Put it on his head")
_THIRD_PERSON_RE = re.compile(
    r"\b(?:beni|benny|benni|bennie|he|him|his|the\s+robot|the\s+dog)\s+"
    r"(?:is|was|isn't|isnt|can't|cant|cannot|won't|wont|doesn't|doesnt|did|didn't|didnt|got|gets|keeps|looks|has|had)\b"
    r"|\b(?:on\s+his\s+head|on\s+its\s+head|leave\s+him\s+alone|let\s+him|watch\s+him|look\s+at\s+him|he's\s+|hes\s+)\b"
)

# Strong direct pet / robot imperative commands (classic commands children and adults say to Beni)
_STRONG_PET_COMMAND_RE = re.compile(
    r"^(?:please\s+|now\s+|ok\s+|okay\s+|hey\s+buddy\s+|buddy\s+|good\s+boy\s+)?"
    r"(?:"
    r"come\s+(?:over\s+)?here|come\s+on|come\s+to\s+me|come\s+with\s+me|come\s+boy|come\s+buddy"
    r"|sit|sit\s+down|lie\s+down|lay\s+down|down\s+boy|fold\s+down"
    r"|stand|stand\s+up|stand\s+still|get\s+up|wake\s+up"
    r"|stay|stay\s+there|stay\s+still|freeze|halt|stop\s+moving|stop\s+spinning|stop\s+patrol|pause\s+patrol"
    r"|do\s+a\s+(?:back\s*flip|front\s*flip|left\s*flip|right\s*flip|side\s*flip|flip|trick|dance|spin|jump)"
    r"|(?:back|front|left|right|side)\s*flip|flip|jump(?:\s+(?:up|twice|again|\d+\s+times))?|hop|bounce"
    r"|dance|boogie|wiggle|shake|spin(?:\s+around)?|turn\s+around|turn\s+(?:left|right)"
    r"|go\s+(?:forward|forwards|back|backward|backwards|left|right|to\s+(?:the\s+)?(?:kitchen|living\s+room|lounge|hallway|dining|couch|sofa|dock|charger))"
    r"|move\s+(?:forward|forwards|back|backward|backwards|left|right)|back\s+up|reverse|step\s+(?:forward|forwards|back|backward|backwards)"
    r"|follow\s+me|stop\s+following|look\s+at\s+me|look\s+here|look\s+this\s+way|face\s+me"
    r"|patrol|start\s+patrol|resume\s+patrol|scan\s+the\s+room|survey\s+the\s+room"
    r"|good\s+boy|good\s+dog|good\s+robot|hi\s+buddy|hey\s+buddy|hello\s+buddy|who's\s+a\s+good\s+boy"
    r"|go\s+home|go\s+charge|dock|undock|get\s+unstuck|back\s+out"
    r"|volume\s+(?:up|down)|louder|quieter|eyes?\s+(?:off|auto|brighter|dimmer|blue)"
    r")(?:\s+(?:please|now|boy|buddy|good\s+boy|for\s+me|right\s+now))?\s*[!?.]*$"
)

# Ambiguous short imperatives ("stop", "wait", "look", "come", "go") — need gaze/close-mic/child support!
# Bare greetings ("hi", "hey", "hello") are excluded here because TV cartoons say them constantly;
# use "hi beni" / "hi buddy" for greeting Beni directly.
_SOFT_IMPERATIVE_RE = re.compile(
    r"^(?:please\s+)?(?:stop|stop\s+it|wait|hold\s+on|come|look|go|again|one\s+more\s+time|do\s+that\s+again)(?:\s+(?:please|now))?\s*[!?.]*$"
)

# Direct robot-wake tokens (including possessive "benny's" when followed by action/vocative)
_EXPLICIT_WAKE_RE = re.compile(
    r"\b("
    + "|".join(re.escape(w) for w in dict.fromkeys(("beni", "benny", "benni", "bennie", *EXTRA_WAKE_WORDS, "bemi", "benin", "droid")))
    + r")\b"
)
_PET_NICKNAME_RE = re.compile(r"^(?:hey\s+|hi\s+|come\s+on\s+)?\b(buddy|boy|puppy|doggy|robo|robot|penny)\b")


def _clean_utterance(text: str) -> str:
    t = str(text or "").strip().lower()
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


@dataclass
class FaceGazeObservation:
    """Single detected face with 5-point landmark head-pose & eye-gaze estimate."""

    bbox_norm: tuple[float, float, float, float]  # (cx, cy, w, h) normalized [0..1]
    score: float
    head_yaw_deg: float  # 0 = straight into camera, + = turned right, - = turned left
    head_pitch_deg: float  # negative = looking slightly down toward floor-level Beni
    facing_beni: bool
    looking_at_beni: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_norm": [round(v, 3) for v in self.bbox_norm],
            "score": round(self.score, 3),
            "head_yaw_deg": round(self.head_yaw_deg, 1),
            "head_pitch_deg": round(self.head_pitch_deg, 1),
            "facing_beni": self.facing_beni,
            "looking_at_beni": self.looking_at_beni,
        }


class HeadGazeEstimator:
    """Fast (< 4 ms CPU) OpenCV YuNet 5-point face & head-pose estimator for Beni's FPV camera."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_YUNET_PATH
        self._lock = threading.Lock()
        self._detector: Any = None
        self._input_size: tuple[int, int] = (320, 240)
        self.available: bool = False
        self._init_detector()

    def _init_detector(self) -> None:
        if not self.model_path.is_file():
            self.available = False
            return
        try:
            import cv2

            if not hasattr(cv2, "FaceDetectorYN"):
                self.available = False
                return
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                self._input_size,
                0.52,  # score_threshold
                0.30,  # nms_threshold
                12,    # top_k
            )
            self.available = self._detector is not None
        except Exception as exc:
            logger.debug("YuNet HeadGazeEstimator unavailable: %s", exc)
            self.available = False

    def detect_faces(self, jpeg_bytes: bytes | None) -> list[FaceGazeObservation]:
        """Detect faces and estimate real head yaw/pitch & eye-gaze toward Beni from a single JPEG."""
        if not self.available or not jpeg_bytes:
            return []
        try:
            import cv2

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return []
            # Resize to fast working resolution (320x240) for < 4 ms CPU inference!
            h_in, w_in = bgr.shape[:2]
            tw, th = (320, max(120, int(round(320 * (h_in / max(1, w_in))))))
            small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)

            with self._lock:
                if (tw, th) != self._input_size:
                    self._detector.setInputSize((tw, th))
                    self._input_size = (tw, th)
                _, faces = self._detector.detect(small)

            if faces is None or len(faces) == 0:
                return []

            out: list[FaceGazeObservation] = []
            for row in faces:
                fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                rx, ry = float(row[4]), float(row[5])      # right eye (image-left when facing camera)
                lx, ly = float(row[6]), float(row[7])      # left eye
                nx, ny = float(row[8]), float(row[9])      # nose tip
                _mrx, mry = float(row[10]), float(row[11])  # right mouth corner
                _mlx, mly = float(row[12]), float(row[13])  # left mouth corner
                score = float(row[14])
                if fw < 10.0 or fh < 10.0 or score < 0.52:
                    continue

                eye_mid_x = 0.5 * (rx + lx)
                eye_mid_y = 0.5 * (ry + ly)
                mouth_mid_y = 0.5 * (mry + mly)
                eye_dist = max(4.0, math.hypot(lx - rx, ly - ry))
                eye_to_mouth = max(4.0, mouth_mid_y - eye_mid_y)

                # Geometric 5-point head yaw: when facing straight at camera, nose_x == eye_mid_x.
                # At ~45 deg profile turn, nose shifts by ~0.48 * eye_dist toward the turned side.
                nose_dx_norm = (nx - eye_mid_x) / eye_dist
                head_yaw_deg = max(-75.0, min(75.0, nose_dx_norm * 92.0))

                # Geometric vertical pitch: neutral nose sits ~0.55 of eye-to-mouth distance.
                # Looking slightly DOWN at 25cm-tall Beni shifts nose downward (ratio > 0.60 -> negative pitch).
                nose_v_ratio = (ny - eye_mid_y) / eye_to_mouth
                head_pitch_deg = max(-55.0, min(55.0, (0.55 - nose_v_ratio) * 95.0))

                cx_n = max(0.0, min(1.0, (fx + 0.5 * fw) / float(tw)))
                cy_n = max(0.0, min(1.0, (fy + 0.5 * fh) / float(th)))
                w_n = max(0.01, min(1.0, fw / float(tw)))
                h_n = max(0.01, min(1.0, fh / float(th)))

                facing = abs(head_yaw_deg) <= 32.0
                looking = bool(abs(head_yaw_deg) <= 22.0 and head_pitch_deg <= 26.0 and score >= 0.56)

                out.append(
                    FaceGazeObservation(
                        bbox_norm=(cx_n, cy_n, w_n, h_n),
                        score=score,
                        head_yaw_deg=head_yaw_deg,
                        head_pitch_deg=head_pitch_deg,
                        facing_beni=facing,
                        looking_at_beni=looking,
                    )
                )
            # Sort largest / most frontal faces first
            out.sort(key=lambda f: (0 if f.looking_at_beni else 1, -(f.bbox_norm[2] * f.bbox_norm[3])))
            return out
        except Exception as exc:
            logger.debug("HeadGazeEstimator.detect_faces error: %s", exc)
            return []

    def summarize_frame_gaze(
        self,
        jpeg_bytes: bytes | None,
        *,
        person_bbox: list[float] | tuple[float, ...] | None = None,
    ) -> dict[str, Any]:
        """Return compact gaze summary for the best matching face (or primary visible face)."""
        faces = self.detect_faces(jpeg_bytes)
        if not faces:
            return {
                "face_detected": False,
                "facing_beni": False,
                "looking_at_beni": False,
                "head_yaw_deg": 0.0,
                "head_pitch_deg": 0.0,
                "face_count": 0,
                "source": "yunet" if self.available else "unavailable",
            }
        chosen = faces[0]
        if person_bbox and len(person_bbox) >= 4:
            px, py, pw, ph = [float(v) for v in person_bbox[:4]]
            best_d = 999.0
            for f in faces:
                fx, fy, _, _ = f.bbox_norm
                # Face is typically in the upper half of a person bbox
                d = math.hypot(fx - px, fy - (py - ph * 0.22))
                if d < best_d and abs(fx - px) <= max(0.22, pw * 0.75):
                    best_d = d
                    chosen = f
        return {
            "face_detected": True,
            "facing_beni": chosen.facing_beni,
            "looking_at_beni": chosen.looking_at_beni,
            "head_yaw_deg": round(chosen.head_yaw_deg, 1),
            "head_pitch_deg": round(chosen.head_pitch_deg, 1),
            "face_score": round(chosen.score, 3),
            "face_bbox": [round(v, 3) for v in chosen.bbox_norm],
            "face_count": len(faces),
            "source": "yunet",
        }


def extract_speech_prosody(
    wav_bytes: bytes | None,
    *,
    audio_stats: dict[str, Any] | None = None,
    utterance_ms: int = 0,
) -> dict[str, Any]:
    """Compute < 2 ms acoustic prosody & close-mic SNR from raw 16 kHz PCM WAV (pure NumPy)."""
    dur_s = max(0.0, float(utterance_ms) / 1000.0)
    if not wav_bytes:
        # Fall back gracefully to audio_stats when WAV bytes aren't passed (e.g., text tests)
        snr_est = float((audio_stats or {}).get("snr_db", 0.0) or 0.0)
        peak_est = float((audio_stats or {}).get("peak_rms", 0.0) or 0.0)
        return {
            "available": bool(snr_est > 0.0 or peak_est > 0.0),
            "snr_db": round(snr_est, 1),
            "peak_rms": round(peak_est, 4),
            "duration_s": round(dur_s, 2),
            "pitch_hz": 0.0,
            "speech_burst": 0.25 <= dur_s <= 2.8,
            "close_mic": snr_est >= 12.0,
        }
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = int(wf.getframerate() or 16000)
            ch = int(wf.getnchannels() or 1)
            sw = int(wf.getsampwidth() or 2)
            raw = wf.readframes(wf.getnframes())
        if sw != 2 or not raw:
            return {"available": False, "snr_db": 0.0, "peak_rms": 0.0, "duration_s": round(dur_s, 2), "pitch_hz": 0.0, "speech_burst": False, "close_mic": False}
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
        if pcm.size < max(160, sr // 10):
            return {"available": False, "snr_db": 0.0, "peak_rms": 0.0, "duration_s": round(pcm.size / float(sr), 2), "pitch_hz": 0.0, "speech_burst": False, "close_mic": False}

        dur_s = pcm.size / float(sr)
        # 25 ms frame RMS energy profile
        win = max(160, int(sr * 0.025))
        n_frames = pcm.size // win
        frames = pcm[: n_frames * win].reshape(n_frames, win)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
        sig_rms = float(np.percentile(rms, 90))
        noise_rms = max(1e-4, float(np.percentile(rms, 15)))
        peak_rms = float(np.max(rms))
        snr_db = float(20.0 * math.log10(max(1e-4, sig_rms) / noise_rms))
        snr_db = max(0.0, min(45.0, snr_db))

        # Lightweight autocorrelation F0 pitch on peak voiced segment (distinguishes child/pet-directed speech!)
        pitch_hz = 0.0
        best_f = int(np.argmax(rms))
        seg_start = max(0, best_f * win - win)
        seg = pcm[seg_start : seg_start + min(pcm.size - seg_start, int(sr * 0.06))]
        if seg.size >= int(sr * 0.03) and peak_rms >= 0.02:
            seg = seg - float(np.mean(seg))
            ac = np.correlate(seg, seg, mode="full")[seg.size - 1 :]
            min_lag = max(10, int(sr / 450))  # 450 Hz max (young child)
            max_lag = min(ac.size - 1, int(sr / 85))  # 85 Hz min (deep adult)
            if max_lag > min_lag and ac[0] > 1e-6:
                sub = ac[min_lag:max_lag]
                pk_idx = int(np.argmax(sub))
                if float(sub[pk_idx]) / float(ac[0]) >= 0.32:
                    pitch_hz = float(sr) / float(min_lag + pk_idx)

        speech_burst = 0.25 <= dur_s <= 2.85
        close_mic = bool(snr_db >= 12.0 and peak_rms >= 0.045)
        return {
            "available": True,
            "snr_db": round(snr_db, 1),
            "peak_rms": round(peak_rms, 4),
            "duration_s": round(dur_s, 2),
            "pitch_hz": round(pitch_hz, 1),
            "speech_burst": speech_burst,
            "close_mic": close_mic,
        }
    except Exception as exc:
        logger.debug("extract_speech_prosody failed: %s", exc)
        return {"available": False, "snr_db": 0.0, "peak_rms": 0.0, "duration_s": round(dur_s, 2), "pitch_hz": 0.0, "speech_burst": False, "close_mic": False}


@dataclass
class AddresseeScore:
    """Explainable output of the 4-signal multimodal DDSD engine."""

    probability: float
    decision: str  # "act" | "perk" | "ignore"
    wake_word_matched: bool = False
    pet_command_match: bool = False
    human_vocative_blocked: bool = False
    components: dict[str, float] = field(default_factory=dict)
    gaze: dict[str, Any] = field(default_factory=dict)
    prosody: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "probability": round(self.probability, 3),
            "decision": self.decision,
            "wake_word_matched": self.wake_word_matched,
            "pet_command_match": self.pet_command_match,
            "human_vocative_blocked": self.human_vocative_blocked,
            "components": {k: round(float(v), 3) for k, v in self.components.items()},
            "gaze": dict(self.gaze),
            "prosody": dict(self.prosody),
            "reasons": list(self.reasons),
        }


class AddresseeDetector:
    """Wake-word-free multimodal addressee scorer (Visual Gaze + Acoustic Prosody + Speaker Prior + Lexical)."""

    def __init__(
        self,
        *,
        act_threshold: float = 0.72,
        perk_threshold: float = 0.48,
        gaze_estimator: HeadGazeEstimator | None = None,
    ) -> None:
        self.act_threshold = float(act_threshold)
        self.perk_threshold = float(perk_threshold)
        self.gaze_estimator = gaze_estimator or HeadGazeEstimator()

    def evaluate(
        self,
        transcript: str,
        *,
        voice_identity: dict[str, Any] | None = None,
        gaze: dict[str, Any] | None = None,
        prosody: dict[str, Any] | None = None,
        person_dist_m: float | None = None,
        recent_engagement_age_s: float = 999.0,
        recent_utterances: list[str] | None = None,
    ) -> AddresseeScore:
        """Compute `P(addressed_to_Beni)` and 3-tier decision (`act` / `perk` / `ignore`)."""
        c = _clean_utterance(transcript)
        gaze_info = dict(gaze or {})
        pros_info = dict(prosody or {})
        reasons: list[str] = []

        if not c:
            return AddresseeScore(probability=0.0, decision="ignore", gaze=gaze_info, prosody=pros_info, reasons=["empty"])

        # Signal 1: Lexical intent (explicit wake is a strong positive score, NEVER an early bypass
        # of human-vocative, third-person, or anti-TV/unverified-voice vetoes!)
        has_explicit_wake = bool(_EXPLICIT_WAKE_RE.search(c))
        is_third_person = bool(_THIRD_PERSON_RE.search(c))

        lexical = 0.0
        pet_cmd = False
        human_voc = False
        words = c.split()

        if _HUMAN_VOCATIVE_START_RE.search(c) or _HUMAN_VOCATIVE_END_RE.search(c):
            lexical -= 0.50
            human_voc = True
            reasons.append("human_vocative_detected")
        elif is_third_person:
            lexical -= 0.45
            reasons.append("third_person_about_beni")
        elif has_explicit_wake:
            lexical += 0.62
            reasons.append("explicit_wake_word")
            if _STRONG_PET_COMMAND_RE.search(c):
                lexical += 0.12
                pet_cmd = True
                reasons.append("wake_plus_pet_command")
        else:
            if _STRONG_PET_COMMAND_RE.match(c):
                lexical += 0.46
                pet_cmd = True
                reasons.append("strong_pet_command")
            elif _PET_NICKNAME_RE.match(c):
                lexical += 0.36
                pet_cmd = True
                reasons.append("pet_nickname_call")
            elif _SOFT_IMPERATIVE_RE.match(c):
                lexical += 0.28
                reasons.append("short_imperative")
            elif len(words) <= 6 and any(
                w in words
                for w in ("come", "sit", "stand", "stay", "flip", "backflip", "jump", "dance", "spin", "follow", "patrol", "kitchen", "couch", "sofa", "dock")
            ):
                lexical += 0.30
                pet_cmd = True
                reasons.append("robot_action_phrase")
            elif len(words) >= 9:
                lexical -= 0.24
                reasons.append("long_conversational_sentence")

        # ---- Signal 2: Visual Head-Pose & Eye-Gaze + Proximity ----
        gaze_score = 0.0
        face_detected = bool(gaze_info.get("face_detected", False))
        looking = bool(gaze_info.get("looking_at_beni", False))
        facing = bool(gaze_info.get("facing_beni", False))
        yaw_abs = abs(float(gaze_info.get("head_yaw_deg", 0.0) or 0.0))

        if looking:
            gaze_score += 0.32
            reasons.append(f"looking_at_beni(yaw={yaw_abs:.0f}deg)")
            if person_dist_m is not None and 0.15 <= float(person_dist_m) <= 2.6:
                gaze_score += 0.08
                reasons.append(f"close_person({float(person_dist_m):.1f}m)")
        elif facing:
            gaze_score += 0.20
            reasons.append(f"facing_beni(yaw={yaw_abs:.0f}deg)")
        elif face_detected and yaw_abs >= 38.0:
            gaze_score -= 0.24
            reasons.append(f"looking_away(yaw={yaw_abs:.0f}deg)")

        # ---- Signal 3: Acoustic Prosody & Close-Mic SNR ----
        acoustic = 0.0
        if pros_info.get("available"):
            snr = float(pros_info.get("snr_db", 0.0) or 0.0)
            burst = bool(pros_info.get("speech_burst", False))
            pitch_hz = float(pros_info.get("pitch_hz", 0.0) or 0.0)
            if snr >= 13.0 and burst:
                acoustic += 0.16
                reasons.append(f"close_crisp_mic(snr={snr:.0f}dB)")
            elif snr >= 9.0 and burst:
                acoustic += 0.08
                reasons.append(f"moderate_mic(snr={snr:.0f}dB)")
            elif snr < 6.0:
                acoustic -= 0.18
                reasons.append(f"distant_chatter(snr={snr:.0f}dB)")
            if pitch_hz >= 235.0 and burst and pet_cmd:
                # High-F0 child or pet-directed prosody boost!
                acoustic += 0.05
                reasons.append(f"pet_child_prosody(f0={pitch_hz:.0f}Hz)")

        # ---- Signal 4: Speaker Identity Prior (Wespeaker family voiceprint) ----
        speaker = 0.0
        vid = voice_identity or {}
        spk_tier = str(vid.get("tier") or "unavailable").strip().lower()
        spk_role = str(vid.get("speaker_role") or "").strip().lower()
        spk_id = str(vid.get("speaker_id") or "").strip().lower()
        raw_sim = vid.get("voice_sim", vid.get("similarity"))
        sim_ok_for_child = True if raw_sim is None else (float(raw_sim) >= 0.48)

        if (spk_role == "family_child" or spk_id in CHILD_PERSON_IDS) and sim_ok_for_child:
            # Dedicated pet-interaction prior for the household's children (they treat Beni like a real dog!)
            speaker += 0.18
            reasons.append(f"child_pet_prior({spk_id or 'child'})")
        elif spk_tier in KNOWN_VOICE_TIERS or spk_role in ("owner", "family_adult"):
            speaker += 0.10
            reasons.append(f"family_speaker({spk_id or spk_tier})")
        elif spk_tier == "other":
            speaker -= 0.20
            reasons.append("unverified_or_tv_voice")

        # ---- Signal 5: Recent Engagement Continuity ----
        recency = 0.0
        if float(recent_engagement_age_s) <= 22.0 and not human_voc and not is_third_person:
            recency += 0.10
            reasons.append(f"recent_engagement({float(recent_engagement_age_s):.0f}s)")

        # Safety guard 1: bare text with ZERO multimodal evidence (no face, no audio prosody, no verified family speaker)
        # must NEVER trigger wake-word-free activation!
        has_multimodal_or_family = bool(
            looking
            or facing
            or (pros_info.get("available") and pros_info.get("close_mic"))
            or spk_role in ("family_child", "owner", "family_adult")
            or spk_tier in KNOWN_VOICE_TIERS
        )
        raw_sum = lexical + gaze_score + acoustic + speaker + recency
        prob = max(0.0, min(0.99, raw_sum))
        if not has_multimodal_or_family:
            prob = min(prob, 0.44)
            reasons.append("no_multimodal_evidence")

        # Safety guard 2 (anti-TV / anti-chatter): WITHOUT any wake word or robot/pet lexical intent (`lexical <= 0`),
        # random conversational or TV speech MUST NEVER trigger `act` or `perk` even when a face is visible!
        if lexical <= 0.0 and not has_explicit_wake:
            if prob > 0.42:
                prob = 0.42
                reasons.append("no_lexical_robot_intent")

        # Even if a child says a human vocative ("Hey <child's name>, stop!"), NEVER act!
        if human_voc or is_third_person:
            prob = min(prob, 0.35)

        if prob >= self.act_threshold:
            decision = "act"
        elif prob >= self.perk_threshold:
            decision = "perk"
        else:
            decision = "ignore"

        return AddresseeScore(
            probability=prob,
            decision=decision,
            wake_word_matched=bool(has_explicit_wake and not is_third_person and not human_voc),
            pet_command_match=pet_cmd,
            human_vocative_blocked=human_voc,
            components={
                "lexical": lexical,
                "gaze": gaze_score,
                "acoustic": acoustic,
                "speaker": speaker,
                "recency": recency,
            },
            gaze=gaze_info,
            prosody=pros_info,
            reasons=reasons,
        )
