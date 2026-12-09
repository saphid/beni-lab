"""Local speaker-verification & household voiceprint matcher for Beni.

Combines:
  1. The owner's primary 256-dim Chatterbox speaker centroid (`owner_voice_centroid.npy`) for high-precision
     owner verification (`owner_high` / `owner_maybe`).
  2. Enrolled household speaker gallery (one entry per household roster member, ...) using
     channel-invariant WeSpeaker ResNet34-LM ONNX embeddings (`~15 ms` on CPU) + an optional spectral rolloff
     tie-break between two children (roster `child_voice_tiebreak`), so Beni can:
       - obey commands warmly from EVERY enrolled family member (`tier="family"`),
       - identify WHICH family member spoke (`speaker_id`, `speaker_name`, `family_group`),
       - match the speaking voice to that person's physical location in the room,
       - while still rejecting TV / unknown strangers (`tier="other"`) from stunts & false wakes.

IMPORTANT:
- Always feed PRE-DSP raw 16 kHz audio (before `clean_speech_wav()` bandpass/clipping).
- Utterances shorter than `min_speech_ms` (default 240 ms) return `tier="unverified_short"`.
- Emergency commands (`stop`, `estop`) ALWAYS execute regardless of speaker tier.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from beni_droid.household import (
    CHILD_PERSON_IDS,
    CHILD_VOICE_TIEBREAK,
    ChildVoiceTiebreak,
    FAMILY_TIER,
    KNOWN_VOICE_TIERS,
    OWNER_HIGH_TIER,
    OWNER_ID,
    OWNER_MAYBE_TIER,
    display_name,
)
from beni_droid.vad import resample_pcm16, wav_to_pcm16

logger = logging.getLogger(__name__)

DEFAULT_OWNER_CENTROID_CANDIDATES: tuple[Path, ...] = ()
DEFAULT_VOICE_ENCODER_REPO = "mlx-community/chatterbox-turbo-fp16"
DEFAULT_WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
DEFAULT_WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"


def onnx_providers(available: list[str] | None = None) -> list[str]:
    """ONNX Runtime providers for the WeSpeaker session: Core ML (Apple Neural Engine/GPU) when present.

    Core ML runs the ResNet34 embedder ~5x faster than CPU on Apple silicon (cos >= 0.9999 vs CPU output).
    CPU stays the fallback for nodes Core ML cannot place. `BENI_ONNX_COREML=0` forces CPU only.
    """
    if available is None:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    use_coreml = os.environ.get("BENI_ONNX_COREML", "1").lower() not in ("0", "false", "no")
    if use_coreml and "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


OWNER_CENTROID_FILENAME = "owner_voice_centroid.npy"
# Enrolment galleries written before the household roster split live in this subdirectory; still read first.
_LEGACY_GALLERY_SUBDIR = "frigate"


def owner_centroid_path(data_dir: Path) -> Path:
    """The owner's Chatterbox centroid in `data_dir`: `owner_voice_centroid.npy`, else the pre-split file named
    after the owner's person id (`<owner_id>_voice_centroid.npy`), if that is the one present."""
    current = Path(data_dir) / OWNER_CENTROID_FILENAME
    legacy = Path(data_dir) / f"{OWNER_ID}_voice_centroid.npy"
    return legacy if (not current.is_file() and legacy.is_file()) else current


def _default_household_gallery_candidates(data_dir: Path | None = None) -> list[Path]:
    out: list[Path] = []
    if data_dir is not None:
        out.append(Path(data_dir) / "household_speakers" / _LEGACY_GALLERY_SUBDIR)
        out.append(Path(data_dir) / "household_speakers")
    else:
        env_dir = os.environ.get("BENI_HOUSEHOLD_GALLERY_DIR", "").strip()
        if env_dir:
            out.append(Path(env_dir).expanduser())
        repo_root = Path(__file__).resolve().parents[2]
        out.append(repo_root / "data" / "household_speakers" / _LEGACY_GALLERY_SUBDIR)
        out.append(repo_root / "data" / "household_speakers")
    return out


@dataclass
class VoiceIdentityResult:
    """Speaker verification & household identification verdict for one utterance."""

    identity: str = "unknown"  # a household roster person id | "other" | "unknown"
    tier: str = "unavailable"  # "owner_high" | "owner_maybe" | "family" | "other" | "unverified_short" | "unavailable"
    similarity: float = 0.0
    ms: float = 0.0
    speech_ms: int = 0
    reason: str = ""
    speaker_id: str = ""
    speaker_name: str = ""
    speaker_role: str = ""  # "owner" | "family_adult" | "family_child" | "stranger" | ""
    family_group: str = ""  # "owner" | "adults" | "children" | "other" | ""
    family_similarity: float = 0.0
    family_candidates: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_owner(self) -> bool:
        return self.tier == OWNER_HIGH_TIER

    @property
    def is_probably_owner(self) -> bool:
        return self.tier in (OWNER_HIGH_TIER, OWNER_MAYBE_TIER)

    @property
    def is_family(self) -> bool:
        return self.tier in KNOWN_VOICE_TIERS

    def to_dict(self) -> dict[str, Any]:
        sid = self.speaker_id or self.identity
        return {
            "identity": self.identity,
            "tier": self.tier,
            "similarity": round(self.similarity, 4),
            "ms": round(self.ms, 1),
            "speech_ms": self.speech_ms,
            "reason": self.reason,
            "speaker_id": sid,
            "speaker_name": self.speaker_name or (sid.title() if sid not in ("", "other", "unknown") else ""),
            "speaker_role": self.speaker_role,
            "family_group": self.family_group,
            "family_similarity": round(self.family_similarity, 4),
            "family_candidates": list(self.family_candidates),
        }


def _wav_to_float32_16k(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    pcm, rate = wav_to_pcm16(wav_bytes)
    if rate != 16_000:
        pcm = resample_pcm16(pcm, rate, 16_000)
    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    return arr, 16_000


def _active_speech_ms(x: np.ndarray, sr: int) -> int:
    if x.size == 0 or sr <= 0:
        return 0
    win = max(1, int(sr * 0.02))
    n_frames = len(x) // win
    if n_frames == 0:
        return 0
    frames = x[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    # Gate against 90th-percentile RMS (robust to single loud plosive spikes!)
    ref = float(np.percentile(rms, 90)) if rms.size else 0.0
    thr = max(0.010, ref * 0.14)
    return int(np.sum(rms >= thr) * 20)


def _fast_spectral_rolloff_hz(x: np.ndarray, sr: int = 16_000, pct: float = 0.85) -> float:
    """Fast frame-median spectral rolloff (Hz) for child voice brightness tie-breaking."""
    win = 512
    hop = 256
    if x.size < win:
        return 0.0
    n = (x.size - win) // hop + 1
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    rolls: list[float] = []
    rms_all = np.sqrt(np.mean(x * x)) + 1e-8
    for i in range(min(n, 240)):
        fr = x[i * hop : i * hop + win]
        if float(np.sqrt(np.mean(fr * fr))) < max(0.004, rms_all * 0.25):
            continue
        mag = np.abs(np.fft.rfft(fr * hann))
        csum = np.cumsum(mag)
        if csum[-1] <= 1e-8:
            continue
        idx = int(np.searchsorted(csum, csum[-1] * pct))
        rolls.append(float(freqs[min(idx, len(freqs) - 1)]))
    return float(np.median(rolls)) if rolls else 0.0


def _role_and_group(sid: str, meta: dict[str, Any]) -> tuple[str, str]:
    low_id = sid.lower()
    role_txt = str(meta.get("role") or "").lower()
    if low_id == OWNER_ID or meta.get("is_owner"):
        return "owner", "owner"
    if low_id in CHILD_PERSON_IDS or any(w in role_txt for w in ("son", "child", "kid", "boy", "daughter")):
        return "family_child", "children"
    return "family_adult", "adults"


class OwnerVoiceVerifier:
    """Thread-safe local speaker verifier supporting the owner + enrolled household family gallery."""

    def __init__(
        self,
        *,
        centroid_path: Path | str | None = None,
        extra_centroids: list[Path | str] | None = None,
        household_gallery_dir: Path | str | None = None,
        data_dir: Path | str | None = None,
        encoder_repo: str = DEFAULT_VOICE_ENCODER_REPO,
        # Calibrated against real household MacBook Pro room recordings:
        # owner real/E2E: 0.806–0.936; real household speakers (far-field & normalized): 0.454–0.676.
        high_threshold: float = 0.75,
        maybe_threshold: float = 0.70,
        family_ws_threshold: float = 0.35,
        owner_ws_threshold: float = 0.54,
        adult_margin_ws_threshold: float = 0.26,
        adult_margin_min_gap: float = 0.08,
        adult_margin_min_speech_ms: int = 400,
        adapt_robot_mic_centroids: bool = False,
        min_speech_ms: int = 240,
        embedder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        family_embedder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        child_voice_tiebreak: ChildVoiceTiebreak | None = CHILD_VOICE_TIEBREAK,
    ) -> None:
        self.encoder_repo = encoder_repo
        self.high_threshold = float(high_threshold)
        self.maybe_threshold = float(maybe_threshold)
        self.family_ws_threshold = float(family_ws_threshold)
        self.owner_ws_threshold = float(owner_ws_threshold)
        self.adult_margin_ws_threshold = float(adult_margin_ws_threshold)
        self.adult_margin_min_gap = float(adult_margin_min_gap)
        self.adult_margin_min_speech_ms = int(adult_margin_min_speech_ms)
        self.adapt_robot_mic_centroids = bool(adapt_robot_mic_centroids)
        self.min_speech_ms = int(min_speech_ms)
        self._custom_embedder = embedder
        self._custom_family_embedder = family_embedder
        self.child_voice_tiebreak = child_voice_tiebreak
        self._ve: Any = None
        self._ve_lock = threading.Lock()
        self._ws_sess: Any = None
        self._ws_in_name: str = ""
        self._ws_lock = threading.Lock()
        self._centroids: list[np.ndarray] = []
        self._centroid_paths: list[str] = []
        self._household_gallery: dict[str, dict[str, Any]] = {}
        self._household_gallery_dir: str = ""

        candidates: list[Path] = []
        if centroid_path:
            candidates.append(Path(centroid_path).expanduser())
        if data_dir is None:
            env_path = os.environ.get("BENI_VOICEPRINT_PATH", "").strip()
            if env_path:
                candidates.append(Path(env_path).expanduser())
        for p in DEFAULT_OWNER_CENTROID_CANDIDATES:
            candidates.append(p)
        if extra_centroids:
            for ep in extra_centroids:
                candidates.append(Path(ep).expanduser())

        seen: set[str] = set()
        for path in candidates:
            key = str(path)
            if key in seen or not path.is_file():
                continue
            seen.add(key)
            try:
                vec = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    self._centroids.append(vec / norm)
                    self._centroid_paths.append(key)
            except Exception as exc:
                logger.warning("Failed to load voice centroid %s: %s", path, exc)

        # Load enrolled household speaker gallery (scoped to data_dir when provided so unit tests stay 100% isolated!).
        if household_gallery_dir is not None or self._custom_embedder is None:
            gallery_dirs = (
                [Path(household_gallery_dir).expanduser()]
                if household_gallery_dir is not None
                else _default_household_gallery_candidates(Path(data_dir) if data_dir is not None else None)
            )
            for gdir in gallery_dirs:
                if self._load_household_gallery(gdir):
                    break

    def _load_household_gallery(self, base_dir: Path) -> bool:
        profiles_path = base_dir / "profiles.json"
        gallery_sub = base_dir / "gallery"
        if not profiles_path.is_file() or not gallery_sub.is_dir():
            return False
        try:
            doc = json.loads(profiles_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed reading household profiles %s: %s", profiles_path, exc)
            return False
        speakers = doc.get("speakers") or {}
        loaded: dict[str, dict[str, Any]] = {}
        for sid, meta in speakers.items():
            ws_path = gallery_sub / sid / "wespeaker_centroid.npy"
            if not ws_path.is_file():
                continue
            try:
                vec = np.asarray(np.load(ws_path), dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-6:
                    continue
                role, group = _role_and_group(sid, meta)
                disp = str(meta.get("display_name") or sid.title()).split("(")[0].strip()
                first_name = disp.split()[0] if disp else sid.title()
                robot_ws_path = gallery_sub / sid / "robot_mic_centroid.npy"
                robot_ws_vec: np.ndarray | None = None
                if robot_ws_path.is_file():
                    try:
                        rvec = np.asarray(np.load(robot_ws_path), dtype=np.float32).reshape(-1)
                        rnorm = float(np.linalg.norm(rvec))
                        if rnorm > 1e-6 and rvec.shape == vec.shape:
                            robot_ws_vec = rvec / rnorm
                    except Exception:
                        robot_ws_vec = None
                loaded[sid] = {
                    "id": sid,
                    "display_name": disp,
                    "first_name": first_name,
                    "role": role,
                    "group": group,
                    "ws_centroid": vec / norm,
                    "robot_ws_centroid": robot_ws_vec,
                    "robot_ws_path": robot_ws_path,
                    "robot_ws_updates": 0,
                    "median_f0_hz": float(meta.get("median_f0_hz") or 0.0),
                    "median_rolloff_hz": float(meta.get("median_rolloff_hz") or 0.0),
                }
            except Exception as exc:
                logger.warning("Failed loading household centroid %s: %s", ws_path, exc)
        if not loaded:
            return False
        self._household_gallery = loaded
        self._household_gallery_dir = str(base_dir)
        return True

    @property
    def available(self) -> bool:
        has_owner = bool(self._centroids) and (
            self._custom_embedder is not None or importlib.util.find_spec("mlx_audio") is not None
        )
        has_family = bool(self._household_gallery) and (
            self._custom_family_embedder is not None
            or (importlib.util.find_spec("onnxruntime") is not None and importlib.util.find_spec("librosa") is not None)
        )
        return has_owner or has_family

    def status(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "centroids_loaded": len(self._centroids),
            "centroid_paths": list(self._centroid_paths),
            "encoder_loaded": self._ve is not None or self._custom_embedder is not None,
            "high_threshold": self.high_threshold,
            "maybe_threshold": self.maybe_threshold,
            "household_gallery_dir": self._household_gallery_dir,
            "household_speakers": sorted(self._household_gallery.keys()),
            "family_ws_threshold": self.family_ws_threshold,
        }

    def _ensure_embedder(self) -> Callable[[np.ndarray, int], np.ndarray]:
        if self._custom_embedder is not None:
            return self._custom_embedder
        with self._ve_lock:
            if self._ve is None:
                from mlx_audio.tts.utils import load

                model = load(self.encoder_repo)
                self._ve = model.ve

        def _mlx_embed(x: np.ndarray, sr: int) -> np.ndarray:
            with self._ve_lock:
                e = self._ve.embeds_from_wavs([np.asarray(x, dtype=np.float32)], sample_rate=sr, as_spk=False)
            vec = np.asarray(e, dtype=np.float32)[0].reshape(-1)
            return vec / (float(np.linalg.norm(vec)) + 1e-9)

        return _mlx_embed

    def _ensure_family_embedder(self) -> Callable[[np.ndarray, int], np.ndarray] | None:
        if self._custom_family_embedder is not None:
            return self._custom_family_embedder
        if not self._household_gallery:
            return None
        if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("librosa") is None:
            return None
        with self._ws_lock:
            import librosa

            if self._ws_sess is None:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download

                onnx_path = hf_hub_download(repo_id=DEFAULT_WESPEAKER_REPO, filename=DEFAULT_WESPEAKER_FILE)
                self._ws_sess = ort.InferenceSession(onnx_path, providers=onnx_providers())
                self._ws_in_name = self._ws_sess.get_inputs()[0].name

        def _ws_embed(x: np.ndarray, sr: int) -> np.ndarray:
            wav = np.asarray(x, dtype=np.float32).reshape(-1)
            if wav.size > 1:
                wav = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
            S = librosa.feature.melspectrogram(
                y=wav,
                sr=sr,
                n_fft=512,
                hop_length=160,
                win_length=400,
                n_mels=80,
                fmin=20.0,
                fmax=7600.0,
                power=2.0,
                center=False,
            )
            feats = np.log(np.maximum(S, 1e-10)).T.astype(np.float32)
            feats = feats - feats.mean(axis=0, keepdims=True)
            with self._ws_lock:
                out = self._ws_sess.run(None, {self._ws_in_name: feats[None, :, :]})[0][0]
            vec = np.asarray(out, dtype=np.float32).reshape(-1)
            return vec / (float(np.linalg.norm(vec)) + 1e-9)

        return _ws_embed

    def _maybe_adapt_robot_centroid(self, entry: dict[str, Any], emb: np.ndarray) -> None:
        """Gently adapt an indoor robot-mic prototype alongside the base enrolled centroid.

        Never overwrites `wespeaker_centroid.npy` and stays anchored (`cos >= 0.55`) to base.
        """
        if not self.adapt_robot_mic_centroids:
            return
        base = entry.get("ws_centroid")
        if base is None or base.shape != emb.shape:
            return
        with self._ws_lock:
            # Require strong similarity to the enrolled BASE centroid (never bootstrap off a drifted prototype!)
            if float(np.dot(emb, base)) < 0.52:
                return
            prev = entry.get("robot_ws_centroid")
            if prev is None or prev.shape != emb.shape:
                blended = 0.85 * base + 0.15 * emb
            else:
                blended = 0.92 * prev + 0.08 * emb
            norm = float(np.linalg.norm(blended))
            if norm <= 1e-6:
                return
            blended = blended / norm
            # Keep any adapted prototype tightly anchored (`cos >= 0.85`) to the enrolled base centroid
            if float(np.dot(blended, base)) < 0.85:
                return
            entry["robot_ws_centroid"] = blended
            entry["robot_ws_updates"] = int(entry.get("robot_ws_updates", 0)) + 1
            should_save = entry["robot_ws_updates"] == 1 or entry["robot_ws_updates"] % 5 == 0
            rpath = entry.get("robot_ws_path")
        if isinstance(rpath, Path) and should_save:
            try:
                rpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = rpath.with_suffix(".tmp.npy")
                np.save(tmp, blended.astype(np.float32))
                os.replace(tmp, rpath)
            except OSError as exc:
                logger.debug("Could not persist robot_mic_centroid %s: %s", rpath, exc)

    def _match_household(
        self, x: np.ndarray, sr: int, *, speech_ms: int = 0
    ) -> tuple[dict[str, Any] | None, float, list[dict[str, Any]]]:
        if not self._household_gallery:
            return None, 0.0, []
        fn = self._ensure_family_embedder()
        if fn is None:
            return None, 0.0, []
        try:
            emb = np.asarray(fn(x, sr), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(emb))
            if norm <= 1e-6:
                return None, 0.0, []
            emb = emb / norm
        except Exception as exc:
            logger.warning("Household WeSpeaker embedding failed: %s", exc)
            return None, 0.0, []

        ranked: list[tuple[dict[str, Any], float]] = []
        for entry in self._household_gallery.values():
            c = entry["ws_centroid"]
            if c.shape == emb.shape:
                sc = float(np.dot(emb, c))
                rc = entry.get("robot_ws_centroid")
                if rc is not None and rc.shape == emb.shape:
                    sc = max(sc, float(np.dot(emb, rc)))
                ranked.append((entry, sc))
        if not ranked:
            return None, 0.0, []
        ranked.sort(key=lambda item: -item[1])

        top_entry, top_sim = ranked[0]
        # Acoustic brightness tie-break between two children (roster `child_voice_tiebreak`) when WeSpeaker scores
        # are close (only swap when the tie-break winner also clears the family threshold, never downgrading a child
        # to stranger!). No tie-break configured: no swap.
        tb = self.child_voice_tiebreak
        if (
            tb is not None
            and len(ranked) >= 2
            and {ranked[0][0]["id"], ranked[1][0]["id"]} == set(tb.person_ids)
            and abs(ranked[0][1] - ranked[1][1]) <= tb.max_score_gap
            and ranked[1][1] >= self.family_ws_threshold
        ):
            roll_hz = _fast_spectral_rolloff_hz(x, sr)
            if roll_hz > 0.0:
                preferred_id = tb.bright_person_id if roll_hz >= tb.rolloff_split_hz else tb.dark_person_id
                if ranked[1][0]["id"] == preferred_id:
                    ranked[0], ranked[1] = ranked[1], ranked[0]
                    top_entry, top_sim = ranked[0]

        # Online indoor robot-mic adaptation on clean, unambiguous high-confidence matches
        second_sim = ranked[1][1] if len(ranked) >= 2 else 0.0
        if speech_ms >= 900 and top_sim >= 0.40 and (top_sim - second_sim) >= 0.12:
            self._maybe_adapt_robot_centroid(top_entry, emb)

        candidates = [
            {
                "id": e["id"],
                "name": e["first_name"],
                "role": e["role"],
                "group": e["group"],
                "score": round(sc, 4),
            }
            for e, sc in ranked[:3]
        ]
        return top_entry, top_sim, candidates

    def verify_sync(self, raw_wav_bytes: bytes) -> VoiceIdentityResult:
        if not self.available:
            return VoiceIdentityResult(identity="unknown", tier="unavailable", reason="voiceprint_or_mlx_unavailable")

        t0 = time.perf_counter()
        try:
            x, sr = _wav_to_float32_16k(raw_wav_bytes)
        except Exception as exc:
            return VoiceIdentityResult(identity="unknown", tier="unavailable", reason=f"bad_wav:{exc}")

        speech_ms = _active_speech_ms(x, sr)
        if speech_ms < self.min_speech_ms:
            return VoiceIdentityResult(
                identity="unknown",
                tier="unverified_short",
                speech_ms=speech_ms,
                ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"speech_ms={speech_ms}<{self.min_speech_ms}",
            )

        ve_sim = 0.0
        ve_ok = False
        if self._centroids and (self._custom_embedder is not None or importlib.util.find_spec("mlx_audio") is not None):
            try:
                embed_fn = self._ensure_embedder()
                emb = np.asarray(embed_fn(x, sr), dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(emb))
                if norm > 1e-6:
                    emb = emb / norm
                    ve_sim = max(float(np.dot(emb, c)) for c in self._centroids if c.shape == emb.shape)
                    ve_ok = True
            except Exception as exc:
                logger.warning("Chatterbox VE verification failed: %s", exc)

        fam_entry, fam_sim, fam_cands = self._match_household(x, sr, speech_ms=speech_ms)
        ms = (time.perf_counter() - t0) * 1000.0

        if not ve_ok and fam_entry is None:
            return VoiceIdentityResult(identity="unknown", tier="unavailable", speech_ms=speech_ms, ms=ms, reason="no_encoder_available")

        # 1. Verified owner via Chatterbox VE high threshold OR strong WeSpeaker owner match
        if (ve_ok and ve_sim >= self.high_threshold) or (
            fam_entry is not None
            and fam_entry["id"] == OWNER_ID
            and fam_sim >= self.owner_ws_threshold
        ):
            return VoiceIdentityResult(
                identity=OWNER_ID,
                tier=OWNER_HIGH_TIER,
                similarity=ve_sim if ve_ok else fam_sim,
                ms=ms,
                speech_ms=speech_ms,
                speaker_id=OWNER_ID,
                speaker_name=display_name(OWNER_ID),
                speaker_role="owner",
                family_group="owner",
                family_similarity=fam_sim if (fam_entry and fam_entry["id"] == OWNER_ID) else 0.0,
                family_candidates=fam_cands,
            )

        # 2. Enrolled household family member (any non-owner roster member) via WeSpeaker ResNet34-LM.
        # For enrolled adult family members (e.g. one whose base centroid came from far-field outdoor
        # audio), allow a margin-verified indoor robot-mic match when clearly #1 over the runner-up.
        second_sim = float(fam_cands[1]["score"]) if len(fam_cands) >= 2 else 0.0
        adult_margin_ok = (
            fam_entry is not None
            and fam_entry["id"] != OWNER_ID
            and fam_entry.get("role") == "family_adult"
            and speech_ms >= self.adult_margin_min_speech_ms
            and fam_sim >= self.adult_margin_ws_threshold
            and (fam_sim - second_sim) >= self.adult_margin_min_gap
        )
        if fam_entry is not None and fam_entry["id"] != OWNER_ID and (
            fam_sim >= self.family_ws_threshold or adult_margin_ok
        ):
            return VoiceIdentityResult(
                identity=fam_entry["id"],
                tier=FAMILY_TIER,
                similarity=fam_sim,
                ms=ms,
                speech_ms=speech_ms,
                reason="adult_margin_match" if (fam_sim < self.family_ws_threshold and adult_margin_ok) else "",
                speaker_id=fam_entry["id"],
                speaker_name=fam_entry["first_name"],
                speaker_role=fam_entry["role"],
                family_group=fam_entry["group"],
                family_similarity=fam_sim,
                family_candidates=fam_cands,
            )

        # 2b. Moderate WeSpeaker owner match (e.g. far-field / onboard robot mic on CPU-only Linux host without MLX)
        if fam_entry is not None and fam_entry["id"] == OWNER_ID and fam_sim >= self.family_ws_threshold:
            return VoiceIdentityResult(
                identity=OWNER_ID,
                tier=OWNER_MAYBE_TIER,
                similarity=ve_sim if ve_ok else fam_sim,
                ms=ms,
                speech_ms=speech_ms,
                speaker_id=OWNER_ID,
                speaker_name=display_name(OWNER_ID),
                speaker_role="owner",
                family_group="owner",
                family_similarity=fam_sim,
                family_candidates=fam_cands,
            )

        # 3. Borderline owner via Chatterbox VE
        if ve_ok and ve_sim >= self.maybe_threshold:
            return VoiceIdentityResult(
                identity=OWNER_ID,
                tier=OWNER_MAYBE_TIER,
                similarity=ve_sim,
                ms=ms,
                speech_ms=speech_ms,
                speaker_id=OWNER_ID,
                speaker_name=display_name(OWNER_ID),
                speaker_role="owner",
                family_group="owner",
                family_similarity=fam_sim,
                family_candidates=fam_cands,
            )

        # 4. Unrecognized stranger / TV voice
        return VoiceIdentityResult(
            identity="other",
            tier="other",
            similarity=ve_sim,
            ms=ms,
            speech_ms=speech_ms,
            speaker_id="other",
            speaker_name="Stranger",
            speaker_role="stranger",
            family_group="other",
            family_similarity=fam_sim,
            family_candidates=fam_cands,
        )

    async def verify(self, raw_wav_bytes: bytes) -> VoiceIdentityResult:
        return await asyncio.to_thread(self.verify_sync, raw_wav_bytes)
