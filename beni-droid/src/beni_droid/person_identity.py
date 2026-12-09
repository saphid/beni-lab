"""Cross-Modal Voice <-> Video Person Identity Binder for Beni.

Unifies:
  1. Household voiceprint identification (`OwnerVoiceVerifier`: WeSpeaker ResNet34-LM + Chatterbox)
     with live camera person detection (Zenoh onboard AI `targets` + VLM scene/speaker analysis).
  2. Lightweight local visual re-identification (<0.5 ms on CPU via Pillow + NumPy):
     24-dim L2-normalized upper-body HSV+RGB color signatures so once a person's voice is matched
     to a video track (or recognized by face/VLM), Beni keeps identifying them on video at 6+ Hz
     even while they walk around silently.
  3. Saved per-person reference portraits (`data/person_profiles/<id>/ref.jpg`) + compact labeled
     contact sheets passed to VLM calls so multimodal scans recognize household members by face
     and today's outfit instead of returning generic "Person #0".
  4. Persistent household profile memory (`data/person_profiles.json`) feeding live `world_model`
     and `npc_director` spatial beliefs (`where_is(<person_id>)`, `find_person(<person_id>)`, etc.).
"""

from __future__ import annotations

import io
import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from beni_droid.household import HOUSEHOLD_MEMBERS, KNOWN_VOICE_TIERS, OWNER_ID

logger = logging.getLogger(__name__)

# Same-day outfit / torso histogram decays after 14 hours so yesterday's shirt never misleads today.
OUTFIT_TTL_S = 14.0 * 3600.0
# Active Zenoh target_id -> person_id track persistence window.
TRACK_BIND_TTL_S = 45.0

def default_household_visual_roster() -> tuple[dict[str, Any], ...]:
    """Visual profile seeds for every household roster member (`household.py`)."""
    return tuple(
        {
            "person_id": m["person_id"],
            "display_name": m["display_name"],
            "role": m["role"],
            "age_group": m["age_group"],
            "gender_hint": m["gender"],
            "description": m["description"],
        }
        for m in HOUSEHOLD_MEMBERS.values()
    )

_CHILD_WORDS = frozenset({"child", "kid", "boy", "toddler", "young", "little", "son", "preschooler"})
_ADULT_WORDS = frozenset({"adult", "man", "woman", "male", "female", "dad", "mom", "mum", "mother", "father", "grandma", "grandmother", "lady", "guy"})
_MALE_WORDS = frozenset({"man", "male", "boy", "dad", "father", "guy", "beard", "bearded", "son"})
_FEMALE_WORDS = frozenset({"woman", "female", "girl", "mom", "mum", "mother", "lady", "grandma", "grandmother", "sister"})


def _tokenize(text: str) -> set[str]:
    clean = "".join(ch if ch.isalnum() else " " for ch in str(text or "").lower())
    return {tok for tok in clean.split() if tok}


def infer_visual_demographics(appearance: str, age_group_hint: str = "") -> tuple[str, str]:
    """Return `(age_group, gender_hint)` inferred from VLM appearance text & optional hint."""
    toks = _tokenize(appearance)
    # Explicit appearance text ("woman in dark clothing", "toddler boy") overrides noisy VLM hints
    if toks & _CHILD_WORDS and not (toks & _ADULT_WORDS):
        ag = "child"
    elif toks & _ADULT_WORDS and not (toks & _CHILD_WORDS):
        ag = "adult"
    else:
        ag = str(age_group_hint or "").strip().lower()
        if ag not in ("adult", "child"):
            ag = "unknown"
    if toks & _FEMALE_WORDS and not (toks & _MALE_WORDS):
        gender = "female"
    elif toks & _MALE_WORDS and not (toks & _FEMALE_WORDS):
        gender = "male"
    else:
        gender = "unknown"
    return ag, gender


def demographic_compatibility(
    profile: dict[str, Any], appearance: str, age_group_hint: str = ""
) -> float:
    """Score demographic compatibility in `[-0.55, +0.35]` between a household profile and visual cues."""
    vis_age, vis_gender = infer_visual_demographics(appearance, age_group_hint=age_group_hint)
    prof_age = str(profile.get("age_group") or "unknown").lower()
    prof_gender = str(profile.get("gender_hint") or "unknown").lower()

    score = 0.0
    if vis_age in ("adult", "child") and prof_age in ("adult", "child"):
        if vis_age == prof_age:
            score += 0.22
        else:
            return -0.55  # Hard contradiction (adult vs child)
    if vis_gender in ("male", "female") and prof_gender in ("male", "female"):
        if vis_gender == prof_gender:
            score += 0.13
        else:
            return -0.55  # Hard contradiction (e.g. "woman in dark clothing" can never bind to male child)
    return score


def extract_torso_signature(jpeg_bytes: bytes | None, bbox: list[float] | tuple[float, ...]) -> list[float] | None:
    """Compute a fast (<0.5 ms) 24-dim L2-normalized HSV+RGB upper-body color signature from an FPV frame."""
    if not jpeg_bytes or not bbox or len(bbox) < 4:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            rgb = img.convert("RGB")
            w_img, h_img = rgb.size
            if w_img < 16 or h_img < 16:
                return None
            cx, cy, bw, bh = [float(v) for v in bbox[:4]]
            bw = max(0.06, min(1.0, bw))
            bh = max(0.08, min(1.0, bh))
            # Inner torso band avoids background clutter at bbox edges and floor shadows at feet
            x0 = max(0, int((cx - bw * 0.30) * w_img))
            x1 = min(w_img, int((cx + bw * 0.30) * w_img))
            y0 = max(0, int((cy - bh * 0.15) * h_img))
            y1 = min(h_img, int((cy + bh * 0.28) * h_img))
            if x1 - x0 < 4 or y1 - y0 < 4:
                x0 = max(0, int((cx - bw * 0.40) * w_img))
                x1 = min(w_img, int((cx + bw * 0.40) * w_img))
                y0 = max(0, int((cy - bh * 0.35) * h_img))
                y1 = min(h_img, int((cy + bh * 0.35) * h_img))
            if x1 - x0 < 3 or y1 - y0 < 3:
                return None
            crop = rgb.crop((x0, y0, x1, y1)).resize((24, 24), Image.Resampling.BILINEAR)
            hsv_arr = np.asarray(crop.convert("HSV"), dtype=np.float32)
            rgb_arr = np.asarray(crop, dtype=np.float32) / 255.0

            h_chan = hsv_arr[:, :, 0].ravel()
            s_chan = hsv_arr[:, :, 1].ravel()
            v_chan = hsv_arr[:, :, 2].ravel()
            # Weight hue histogram by saturation so grey/white shirts don't pollute arbitrary hue bins
            hue_weights = np.clip(s_chan / 255.0, 0.08, 1.0)
            h_hist, _ = np.histogram(h_chan, bins=8, range=(0.0, 256.0), weights=hue_weights)
            s_hist, _ = np.histogram(s_chan, bins=4, range=(0.0, 256.0))
            v_hist, _ = np.histogram(v_chan, bins=4, range=(0.0, 256.0))
            h_hist = h_hist / (float(np.sum(h_hist)) + 1e-6)
            s_hist = s_hist / (float(np.sum(s_hist)) + 1e-6)
            v_hist = v_hist / (float(np.sum(v_hist)) + 1e-6)

            rgb_mean = np.mean(rgb_arr.reshape(-1, 3), axis=0)
            rgb_std = np.std(rgb_arr.reshape(-1, 3), axis=0)
            # 24-dim descriptor: 8 hue + 4 sat + 4 val + 3 mean RGB + 3 std RGB + 2 warm/cool ratios
            warm = float(rgb_mean[0] - rgb_mean[2])
            luma = float(0.299 * rgb_mean[0] + 0.587 * rgb_mean[1] + 0.114 * rgb_mean[2])
            feat = np.concatenate(
                [
                    h_hist * 1.4,
                    s_hist * 0.9,
                    v_hist * 0.8,
                    rgb_mean * 1.2,
                    rgb_std * 0.6,
                    np.array([warm, luma], dtype=np.float32),
                ]
            ).astype(np.float32)
            norm = float(np.linalg.norm(feat))
            if norm <= 1e-6:
                return None
            return [round(float(v), 5) for v in (feat / norm)]
    except Exception as exc:
        logger.debug("extract_torso_signature failed: %s", exc)
        return None


def crop_person_portrait(jpeg_bytes: bytes | None, bbox: list[float] | tuple[float, ...], max_size: int = 160) -> bytes | None:
    """Crop the upper half (head + shoulders) of a visible person for reference portrait storage."""
    if not jpeg_bytes or not bbox or len(bbox) < 4:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            rgb = img.convert("RGB")
            w_img, h_img = rgb.size
            cx, cy, bw, bh = [float(v) for v in bbox[:4]]
            bw = max(0.10, min(1.0, bw))
            bh = max(0.12, min(1.0, bh))
            x0 = max(0, int((cx - bw * 0.55) * w_img))
            x1 = min(w_img, int((cx + bw * 0.55) * w_img))
            y0 = max(0, int((cy - bh * 0.55) * h_img))
            y1 = min(h_img, int((cy + bh * 0.20) * h_img))
            if x1 - x0 < 20 or y1 - y0 < 20:
                return None
            crop = rgb.crop((x0, y0, x1, y1))
            crop.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=82)
            return buf.getvalue()
    except Exception:
        return None


def torso_similarity(sig_a: list[float] | np.ndarray | None, sig_b: list[float] | np.ndarray | None) -> float:
    """Cosine similarity in `[0.0, 1.0]` between two torso color signatures."""
    if sig_a is None or sig_b is None:
        return 0.0
    a = np.asarray(sig_a, dtype=np.float32).reshape(-1)
    b = np.asarray(sig_b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-6 or nb <= 1e-6:
        return 0.0
    return max(0.0, min(1.0, float(np.dot(a, b) / (na * nb))))


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


class PersonIdentityBinder:
    """Cross-modal identity engine binding Voice -> Person <-> Live Video Tracks."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        voice_verifier: Any = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.profiles_dir = self.data_dir / "person_profiles"
        self.store_file = self.data_dir / "person_profiles.json"
        self._lock = threading.RLock()
        self._profiles: dict[str, dict[str, Any]] = {}
        # Active Zenoh target_id -> {person_id, confidence, source, ts}
        self._active_tracks: dict[int, dict[str, Any]] = {}
        self._last_save_ts: float = 0.0
        self._last_bind_event: dict[str, Any] | None = None

        self._seed_defaults()
        self._load_persisted()
        if voice_verifier is not None:
            self.sync_from_voice_verifier(voice_verifier)

    def _seed_defaults(self) -> None:
        for row in default_household_visual_roster():
            pid = row["person_id"]
            self._profiles[pid] = {
                "person_id": pid,
                "display_name": row["display_name"],
                "role": row["role"],
                "age_group": row["age_group"],
                "gender_hint": row["gender_hint"],
                "description": row["description"],
                "voice_enrolled": False,
                "appearance_today": "",
                "appearance_ts": 0.0,
                "torso_hist": None,
                "torso_hist_ts": 0.0,
                "ref_portrait_path": "",
                "voice_matches": 0,
                "video_matches": 0,
                "cross_modal_binds": 0,
                "last_voice_ts": 0.0,
                "last_video_ts": 0.0,
                "last_room": "living room",
                "last_x_m": 0.0,
                "last_y_m": 0.0,
                "last_bearing_x": 0.0,
                "last_dist_m": 0.0,
                "last_target_id": None,
                "last_match_source": "",
                "last_confidence": 0.0,
            }

    def sync_from_voice_verifier(self, voice_verifier: Any) -> None:
        """Mark which household members have enrolled voiceprints and import any additional speakers."""
        gallery = getattr(voice_verifier, "_household_gallery", None) or {}
        has_owner_ve = bool(getattr(voice_verifier, "_centroids", None))
        with self._lock:
            if has_owner_ve and OWNER_ID in self._profiles:
                self._profiles[OWNER_ID]["voice_enrolled"] = True
            for sid, meta in gallery.items():
                pid = str(sid).strip().lower()
                if not pid or pid in ("other", "unknown"):
                    continue
                if pid not in self._profiles:
                    role = str(meta.get("role") or "family_adult")
                    self._profiles[pid] = {
                        "person_id": pid,
                        "display_name": str(meta.get("first_name") or pid.title()),
                        "role": role,
                        "age_group": "child" if role == "family_child" else "adult",
                        "gender_hint": "unknown",
                        "description": str(meta.get("display_name") or pid.title()),
                        "voice_enrolled": True,
                        "appearance_today": "",
                        "appearance_ts": 0.0,
                        "torso_hist": None,
                        "torso_hist_ts": 0.0,
                        "ref_portrait_path": "",
                        "voice_matches": 0,
                        "video_matches": 0,
                        "cross_modal_binds": 0,
                        "last_voice_ts": 0.0,
                        "last_video_ts": 0.0,
                        "last_room": "living room",
                        "last_x_m": 0.0,
                        "last_y_m": 0.0,
                        "last_bearing_x": 0.0,
                        "last_dist_m": 0.0,
                        "last_target_id": None,
                        "last_match_source": "",
                        "last_confidence": 0.0,
                    }
                else:
                    self._profiles[pid]["voice_enrolled"] = True
            # Auto-discover any saved reference portraits on disk (`data/person_profiles/<id>/ref.jpg`)
            for pid, prof in self._profiles.items():
                p_ref = self.profiles_dir / pid / "ref.jpg"
                if p_ref.is_file():
                    prof["ref_portrait_path"] = str(p_ref)

    def _load_persisted(self) -> None:
        if not self.store_file.is_file():
            return
        try:
            raw = json.loads(self.store_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            for pid, saved in (raw.get("profiles") or {}).items():
                if not isinstance(saved, dict):
                    continue
                key = str(pid).strip().lower()
                if key in self._profiles:
                    self._profiles[key].update(saved)
                else:
                    self._profiles[key] = dict(saved)
                p_ref = self.profiles_dir / key / "ref.jpg"
                if p_ref.is_file():
                    self._profiles[key]["ref_portrait_path"] = str(p_ref)
                # Purge any persisted contradictory appearance (e.g. "woman in dark clothing" on male child)
                app_saved = str(self._profiles[key].get("appearance_today") or "").strip()
                if app_saved and demographic_compatibility(self._profiles[key], app_saved) <= -0.50:
                    self._profiles[key]["appearance_today"] = ""
                    self._profiles[key]["appearance_ts"] = 0.0
                    self._profiles[key]["torso_hist"] = None
                    self._profiles[key]["torso_hist_ts"] = 0.0
        except Exception as exc:
            logger.debug("Could not load person_profiles.json: %s", exc)

    def _save_persisted(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_save_ts) < 2.5:
            return
        self._last_save_ts = now
        try:
            self.store_file.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                encoded = json.dumps(
                    {"updated_ts": round(time.time(), 2), "profiles": self._profiles},
                    indent=2,
                )
            tmp = self.store_file.with_suffix(".tmp")
            tmp.write_text(encoded, encoding="utf-8")
            tmp.replace(self.store_file)
        except OSError as exc:
            logger.debug("Could not save person_profiles.json: %s", exc)

    def get_portrait_path(self, person_id: str) -> Path | None:
        pid = str(person_id or "").strip().lower()
        p = self.profiles_dir / pid / "ref.jpg"
        return p if p.is_file() else None

    def _save_portrait(self, person_id: str, jpeg_bytes: bytes | None, bbox: list[float]) -> bool:
        crop = crop_person_portrait(jpeg_bytes, bbox)
        if not crop:
            return False
        pid = str(person_id or "").strip().lower()
        out_path = self.profiles_dir / pid / "ref.jpg"
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(crop)
            with self._lock:
                if pid in self._profiles:
                    self._profiles[pid]["ref_portrait_path"] = str(out_path)
            return True
        except OSError:
            return False

    # ------------------------------------------------------------------ VLM Roster & Contact Sheet

    def prompt_roster_text(self, *, now: float | None = None) -> str:
        """Compact household visual roster injected into VLM scene & speaker prompts."""
        t = time.time() if now is None else float(now)
        lines = ["Known household members (use matched_person_id if confident, else empty string):"]
        with self._lock:
            for pid, prof in self._profiles.items():
                parts = [f"- {pid} ({prof['display_name']}: {prof.get('description') or prof.get('role')})"]
                app_today = str(prof.get("appearance_today") or "").strip()
                app_age = t - float(prof.get("appearance_ts") or 0.0)
                if app_today and app_age <= OUTFIT_TTL_S:
                    parts.append(f"seen today wearing/as: {app_today}")
                if prof.get("ref_portrait_path") and Path(prof["ref_portrait_path"]).is_file():
                    parts.append("[in reference portrait strip]")
                lines.append("; ".join(parts))
        return "\n".join(lines)

    def build_reference_contact_sheet(self) -> bytes | None:
        """Build a compact labeled JPEG strip of saved family reference portraits for VLM face matching."""
        tiles: list[tuple[str, Path]] = []
        with self._lock:
            for pid, prof in self._profiles.items():
                rp = str(prof.get("ref_portrait_path") or "")
                p = Path(rp) if rp else (self.profiles_dir / pid / "ref.jpg")
                if p.is_file():
                    tiles.append((f"{pid}:{prof.get('display_name', pid.title())}", p))
        if not tiles:
            return None
        tile_w, tile_h, label_h = 96, 96, 18
        sheet = Image.new("RGB", (tile_w * len(tiles), tile_h + label_h), (24, 28, 36))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, path) in enumerate(tiles):
            try:
                with Image.open(path) as im:
                    im_r = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                    sheet.paste(im_r, (idx * tile_w, 0))
                draw.text((idx * tile_w + 4, tile_h + 3), lbl[:14], fill=(235, 245, 255))
            except Exception:
                continue
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=76)
        return buf.getvalue()

    # ------------------------------------------------------------------ Internal Profile Updates

    def _blend_torso_hist(self, prof: dict[str, Any], new_sig: list[float] | None, *, now: float) -> None:
        if not new_sig:
            return
        old_sig = prof.get("torso_hist")
        old_age = now - float(prof.get("torso_hist_ts") or 0.0)
        if isinstance(old_sig, list) and len(old_sig) == len(new_sig) and old_age <= OUTFIT_TTL_S:
            a = np.asarray(old_sig, dtype=np.float32)
            b = np.asarray(new_sig, dtype=np.float32)
            blended = 0.72 * a + 0.28 * b
            n = float(np.linalg.norm(blended))
            if n > 1e-6:
                prof["torso_hist"] = [round(float(v), 5) for v in (blended / n)]
            else:
                prof["torso_hist"] = list(new_sig)
        else:
            prof["torso_hist"] = list(new_sig)
        prof["torso_hist_ts"] = now

    def _estimate_world_xy(
        self, bearing_x: float, dist_m: float, pose: tuple[float, float, float]
    ) -> tuple[float, float]:
        px, py, pyaw = pose
        rel_deg = -float(bearing_x) * 39.0
        rad = math.radians(pyaw + rel_deg)
        d = max(0.3, min(10.0, float(dist_m or 2.0)))
        return round(px + d * math.cos(rad), 2), round(py + d * math.sin(rad), 2)

    def _apply_identity_to_person_dict(
        self,
        person: dict[str, Any],
        pid: str,
        *,
        confidence: float,
        source: str,
        is_voice_match: bool = False,
    ) -> None:
        prof = self._profiles.get(pid, {})
        disp = str(prof.get("display_name") or pid.title())
        person["person_id"] = pid
        person["known_identity"] = pid
        person["display_name"] = disp
        person["label"] = disp
        person["age_group"] = str(prof.get("age_group") or person.get("age_group") or "unknown")
        person["match_confidence"] = round(max(0.0, min(1.0, float(confidence))), 3)
        person["match_source"] = source
        if is_voice_match:
            person["voice_speaker_id"] = pid
            person["voice_speaker_name"] = disp
            if not person.get("matched_by"):
                person["matched_by"] = source

    # ------------------------------------------------------------------ 1. Voice -> Video Binding

    def bind_voice_to_video(
        self,
        *,
        voice_identity: dict[str, Any] | None,
        world_people: list[dict[str, Any]],
        onboard_targets: list[Any] | None = None,
        during_jpeg: bytes | None = None,
        current_jpeg: bytes | None = None,
        npc_director: Any = None,
        world_model: Any = None,
        room: str = "living room",
        pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        transcript: str = "",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Bind a voice-identified household speaker to the matching person in the live video frame."""
        t = time.time() if now is None else float(now)
        vid = voice_identity or {}
        tier = str(vid.get("tier") or "").strip().lower()
        pid = str(vid.get("speaker_id") or vid.get("identity") or "").strip().lower()
        if not pid or pid in ("other", "unknown") or tier not in KNOWN_VOICE_TIERS:
            return None

        with self._lock:
            if pid not in self._profiles:
                self._profiles[pid] = {
                    "person_id": pid,
                    "display_name": str(vid.get("speaker_name") or pid.title()),
                    "role": str(vid.get("speaker_role") or "family_adult"),
                    "age_group": "child" if str(vid.get("speaker_role") or "") == "family_child" else "adult",
                    "gender_hint": "unknown",
                    "description": str(vid.get("speaker_name") or pid.title()),
                    "voice_enrolled": True,
                    "appearance_today": "",
                    "appearance_ts": 0.0,
                    "torso_hist": None,
                    "torso_hist_ts": 0.0,
                    "ref_portrait_path": "",
                    "voice_matches": 0,
                    "video_matches": 0,
                    "cross_modal_binds": 0,
                    "last_voice_ts": 0.0,
                    "last_video_ts": 0.0,
                    "last_room": room,
                    "last_x_m": 0.0,
                    "last_y_m": 0.0,
                    "last_bearing_x": 0.0,
                    "last_dist_m": 0.0,
                    "last_target_id": None,
                    "last_match_source": "",
                    "last_confidence": 0.0,
                }
            prof = self._profiles[pid]
            prof["voice_matches"] = int(prof.get("voice_matches", 0)) + 1
            prof["last_voice_ts"] = t
            prof["voice_enrolled"] = True

        # Build candidate list from live world_people (falling back to onboard_targets if needed)
        candidates: list[dict[str, Any]] = [
            p for p in (world_people or []) if isinstance(p, dict) and (t - float(p.get("last_seen_ts") or t)) <= 12.0
        ]
        if not candidates and onboard_targets:
            for idx, tg in enumerate(onboard_targets):
                lbl = str(getattr(tg, "label", "") if not isinstance(tg, dict) else tg.get("label", "")).lower()
                if lbl not in ("", "person"):
                    continue
                cx = float(getattr(tg, "cx", 0.5) if not isinstance(tg, dict) else tg.get("cx", 0.5))
                cy = float(getattr(tg, "cy", 0.5) if not isinstance(tg, dict) else tg.get("cy", 0.5))
                bw = float(getattr(tg, "width", 0.24) if not isinstance(tg, dict) else tg.get("w", 0.24))
                bh = float(getattr(tg, "height", 0.50) if not isinstance(tg, dict) else tg.get("h", 0.50))
                dist = float((getattr(tg, "distance_m", 2.0) if not isinstance(tg, dict) else tg.get("distance_m", 2.0)) or 2.0)
                tid = getattr(tg, "target_id", idx + 1) if not isinstance(tg, dict) else tg.get("id", idx + 1)
                kid = str(getattr(tg, "known_identity", "") if not isinstance(tg, dict) else tg.get("known_identity", "")).strip().lower()
                tg_app = str(getattr(tg, "appearance", "") if not isinstance(tg, dict) else tg.get("appearance", "")).strip()
                age_grp = str(getattr(tg, "age_group", "") if not isinstance(tg, dict) else tg.get("age_group", "")).strip().lower()
                gaze_est = getattr(self, "_gaze_estimator", None)
                if gaze_est is None:
                    from beni_droid.addressee_detector import HeadGazeEstimator

                    gaze_est = HeadGazeEstimator()
                    self._gaze_estimator = gaze_est
                gaze_jpg = current_jpeg or during_jpeg
                real_gaze = (
                    gaze_est.summarize_frame_gaze(gaze_jpg, person_bbox=[cx, cy, bw, bh])
                    if (gaze_jpg and gaze_est.available)
                    else None
                )
                if real_gaze and real_gaze.get("face_detected"):
                    is_facing = bool(real_gaze.get("facing_beni", False))
                    is_looking = bool(real_gaze.get("looking_at_beni", False))
                    head_yaw_d = float(real_gaze.get("head_yaw_deg", 0.0))
                else:
                    # Conservative fallback when YuNet unavailable or face occluded/too far
                    is_facing = abs(cx - 0.5) < 0.30
                    is_looking = False
                    head_yaw_d = 0.0
                cand = {
                    "person_id": kid or f"person_{tid}",
                    "known_identity": kid,
                    "age_group": age_grp,
                    "target_id": tid,
                    "label": kid.title() if kid else f"Person #{tid}",
                    "appearance": tg_app or (kid.title() if kid else "detected person"),
                    "bbox": [round(cx, 3), round(cy, 3), round(bw, 3), round(bh, 3)],
                    "bearing_x": round(max(-1.0, min(1.0, (cx - 0.5) * 2.0)), 3),
                    "approx_dist_m": round(dist, 2),
                    "facing_beni": is_facing,
                    "looking_at_beni": is_looking,
                    "head_yaw_deg": round(head_yaw_d, 1),
                    "mouth_speaking": False,
                    "gesture": "none",
                    "speaking_score": 0.3,
                    "match_confidence": 0.92 if kid else 0.0,
                    "last_seen_ts": t,
                }
                candidates.append(cand)
                world_people.append(cand)

        if not candidates:
            self._save_persisted()
            return None

        # Precompute NPC prior bearing for this speaker if known
        npc_expected_bx: float | None = None
        if npc_director is not None and hasattr(npc_director, "blackboard"):
            b = npc_director.blackboard.where_is(pid)
            if b and float(b.get("age_s", 999.0)) <= 60.0:
                dx = float(b["x_m"]) - pose[0]
                dy = float(b["y_m"]) - pose[1]
                if math.hypot(dx, dy) >= 0.25:
                    rel_deg = _wrap_deg(math.degrees(math.atan2(dy, dx)) - pose[2])
                    if abs(rel_deg) <= 55.0:
                        npc_expected_bx = max(-1.0, min(1.0, -rel_deg / 39.0))

        from beni_droid.speaker_locator import compute_roi_motion

        best_cand: dict[str, Any] | None = None
        best_sig: list[float] | None = None
        best_score = -1.0
        second_score = -1.0
        solo = len(candidates) == 1

        with self._lock:
            prof_copy = dict(self._profiles[pid])
            prof_hist = prof_copy.get("torso_hist")
            hist_fresh = prof_hist is not None and (t - float(prof_copy.get("torso_hist_ts") or 0.0)) <= OUTFIT_TTL_S

        for c in candidates:
            bbox = list(c.get("bbox") or [0.5, 0.5, 0.24, 0.50])
            app = str(c.get("appearance") or "")
            ag_hint = str(c.get("age_group") or "")
            demo_score = demographic_compatibility(prof_copy, app, age_group_hint=ag_hint)
            if demo_score <= -0.50:
                # Never bind an adult voice to a visually confirmed child (or vice versa)
                continue

            score = 0.25 + demo_score
            if solo:
                score += 0.42

            existing_id = str(c.get("known_identity") or c.get("person_id") or "").strip().lower()
            if existing_id == pid:
                score += 0.55
            elif existing_id in self._profiles and existing_id != pid:
                # Never steal a track already confirmed as a DIFFERENT household member
                if float(c.get("match_confidence") or 0.0) >= 0.78 or str(c.get("known_identity") or "").strip():
                    continue
                score -= 0.35

            sig = extract_torso_signature(current_jpeg, bbox) if current_jpeg else None
            if hist_fresh and sig is not None:
                sim = torso_similarity(prof_hist, sig)
                score += 0.35 * sim

            if during_jpeg and current_jpeg:
                mot = compute_roi_motion(during_jpeg, current_jpeg, bbox)
                score += 0.32 * mot

            if c.get("mouth_speaking"):
                score += 0.22
            if c.get("looking_at_beni") or c.get("facing_beni"):
                score += 0.10
            if str(c.get("gesture") or "none").lower() not in ("", "none"):
                score += 0.10

            bx = float(c.get("bearing_x", 0.0))
            if npc_expected_bx is not None:
                err = abs(bx - npc_expected_bx)
                if err < 0.35:
                    score += 0.14 * (1.0 - err / 0.35)

            if score > best_score:
                second_score = best_score
                best_score = score
                best_cand = c
                best_sig = sig
            elif score > second_score:
                second_score = score

        if best_cand is None or best_score < 0.46:
            self._save_persisted()
            return None

        # Normalize score to [0.50, 0.99] confidence
        margin = max(0.0, best_score - max(0.0, second_score))
        confidence = min(0.99, max(0.50, 0.55 + (best_score - 0.46) * 0.45 + (0.10 if solo else min(0.12, margin * 0.3))))

        bbox = list(best_cand.get("bbox") or [0.5, 0.5, 0.24, 0.50])
        bx = float(best_cand.get("bearing_x", (bbox[0] - 0.5) * 2.0))
        dist = float(best_cand.get("approx_dist_m", 2.0) or 2.0)
        wx, wy = self._estimate_world_xy(bx, dist, pose)
        tid_val = best_cand.get("target_id")

        with self._lock:
            prof = self._profiles[pid]
            prof["cross_modal_binds"] = int(prof.get("cross_modal_binds", 0)) + 1
            prof["video_matches"] = int(prof.get("video_matches", 0)) + 1
            prof["last_video_ts"] = t
            prof["last_room"] = room
            prof["last_x_m"] = wx
            prof["last_y_m"] = wy
            prof["last_bearing_x"] = round(bx, 3)
            prof["last_dist_m"] = round(dist, 2)
            prof["last_target_id"] = tid_val
            prof["last_match_source"] = "voice+video"
            prof["last_confidence"] = round(confidence, 3)
            app_txt = str(best_cand.get("appearance") or "").strip()
            app_low = app_txt.lower()
            if (
                app_txt
                and app_low not in ("person", "detected person", "none", "none visible", "no person", "unknown", "empty")
                and "none visible" not in app_low
                and "no person" not in app_low
            ):
                prof["appearance_today"] = app_txt[:80]
                prof["appearance_ts"] = t
            self._blend_torso_hist(prof, best_sig, now=t)
            if tid_val is not None:
                self._active_tracks[int(tid_val)] = {
                    "person_id": pid,
                    "confidence": round(confidence, 3),
                    "source": "voice+video",
                    "ts": t,
                }
            self._apply_identity_to_person_dict(
                best_cand, pid, confidence=confidence, source="voice+video", is_voice_match=True
            )
            best_cand["is_active_speaker"] = True

        # Auto-capture a reference portrait crop when confidence is strong, person isn't clipped super-close,
        # and we don't have a fresh portrait yet
        app_low_portrait = str(best_cand.get("appearance") or "").lower()
        if (
            current_jpeg
            and confidence >= 0.72
            and dist >= 0.70
            and "lower body" not in app_low_portrait
            and "legs only" not in app_low_portrait
            and not self.get_portrait_path(pid)
        ):
            self._save_portrait(pid, current_jpeg, bbox)

        if world_model is not None and hasattr(world_model, "set_active_speaker"):
            world_model.set_active_speaker(best_cand)
        if npc_director is not None and hasattr(npc_director, "on_speaker_located"):
            npc_director.on_speaker_located(
                {
                    "found": True,
                    "person_id": pid,
                    "voice_speaker_id": pid,
                    "voice_speaker_name": prof_copy["display_name"],
                    "target_id": tid_val,
                    "bearing_x": round(bx, 3),
                    "approx_dist_m": round(dist, 2),
                    "confidence": round(confidence, 3),
                    "matched_by": "voice+video",
                }
            )

        self._save_persisted()
        res = {
            "person_id": pid,
            "display_name": prof_copy["display_name"],
            "target_id": tid_val,
            "bearing_x": round(bx, 3),
            "approx_dist_m": round(dist, 2),
            "bbox": [round(float(v), 3) for v in bbox[:4]],
            "appearance": str(best_cand.get("appearance") or ""),
            "confidence": round(confidence, 3),
            "source": "voice+video",
            "room": room,
            "transcript": transcript[:80],
            "ts": round(t, 2),
        }
        self._last_bind_event = res
        return res

    # ------------------------------------------------------------------ 2. Continuous Video -> Person Re-ID

    def match_video_targets(
        self,
        world_people: list[dict[str, Any]],
        *,
        jpeg_bytes: bytes | None = None,
        room: str = "living room",
        pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        npc_director: Any = None,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Fast (<1 ms) real-time video-to-person matching for onboard Zenoh tracks."""
        t = time.time() if now is None else float(now)
        if not world_people:
            return []

        matches: list[dict[str, Any]] = []
        used_pids: set[str] = set()

        with self._lock:
            # Prune expired target tracks
            self._active_tracks = {
                tid: info for tid, info in self._active_tracks.items() if (t - float(info.get("ts", 0.0))) <= TRACK_BIND_TTL_S
            }

            # Pass 1: Active bound Zenoh target_ids (highest priority, 0 ms)
            for p in world_people:
                if not isinstance(p, dict):
                    continue
                tid = p.get("target_id")
                if tid is not None and int(tid) in self._active_tracks:
                    info = self._active_tracks[int(tid)]
                    pid = info["person_id"]
                    if pid not in used_pids and pid in self._profiles:
                        used_pids.add(pid)
                        info["ts"] = t  # Refresh live track while target remains visible
                        self._apply_identity_to_person_dict(
                            p, pid, confidence=float(info["confidence"]), source="track_" + str(info["source"])
                        )
                        matches.append({"person_id": pid, "target_id": tid, "source": p["match_source"], "confidence": p["match_confidence"]})
                        continue
                # Preserve already-identified VLM person_id if valid
                cur_id = str(p.get("known_identity") or p.get("person_id") or "").strip().lower()
                if cur_id in self._profiles and cur_id not in used_pids:
                    used_pids.add(cur_id)
                    if tid is not None:
                        self._active_tracks[int(tid)] = {
                            "person_id": cur_id,
                            "confidence": float(p.get("match_confidence") or 0.72),
                            "source": str(p.get("match_source") or "vlm"),
                            "ts": t,
                        }

            # Pass 2: Lightweight visual torso-color re-ID for unbound visible people
            if jpeg_bytes:
                fresh_profiles = [
                    (pid, prof)
                    for pid, prof in self._profiles.items()
                    if pid not in used_pids
                    and prof.get("torso_hist") is not None
                    and (t - float(prof.get("torso_hist_ts") or 0.0)) <= OUTFIT_TTL_S
                ]
                if fresh_profiles:
                    scored_pairs: list[tuple[float, float, dict[str, Any], str]] = []
                    for p in world_people:
                        if not isinstance(p, dict):
                            continue
                        cur_id = str(p.get("known_identity") or p.get("person_id") or "").strip().lower()
                        if cur_id in self._profiles:
                            continue
                        bbox = list(p.get("bbox") or [])
                        sig = extract_torso_signature(jpeg_bytes, bbox)
                        if sig is None:
                            continue
                        per_prof: list[tuple[float, str]] = []
                        for pid, prof in fresh_profiles:
                            demo = demographic_compatibility(prof, str(p.get("appearance") or ""), str(p.get("age_group") or ""))
                            if demo <= -0.50:
                                continue
                            sim = torso_similarity(prof["torso_hist"], sig)
                            per_prof.append((sim + max(0.0, demo * 0.2), pid))
                        if not per_prof:
                            continue
                        per_prof.sort(key=lambda x: -x[0])
                        top_sim, top_pid = per_prof[0]
                        second_sim = per_prof[1][0] if len(per_prof) >= 2 else 0.0
                        margin = top_sim - second_sim
                        if top_sim >= 0.82 and (len(per_prof) == 1 or margin >= 0.07):
                            scored_pairs.append((top_sim, margin, p, top_pid))

                    # Greedy one-to-one assignment
                    scored_pairs.sort(key=lambda x: -x[0])
                    for top_sim, _margin, p, pid in scored_pairs:
                        if pid in used_pids:
                            continue
                        used_pids.add(pid)
                        conf = min(0.92, max(0.62, top_sim * 0.95))
                        self._apply_identity_to_person_dict(p, pid, confidence=conf, source="visual_reid")
                        tid = p.get("target_id")
                        if tid is not None:
                            self._active_tracks[int(tid)] = {
                                "person_id": pid,
                                "confidence": round(conf, 3),
                                "source": "visual_reid",
                                "ts": t,
                            }
                        prof = self._profiles[pid]
                        bx = float(p.get("bearing_x", 0.0))
                        dist = float(p.get("approx_dist_m", 2.0) or 2.0)
                        wx, wy = self._estimate_world_xy(bx, dist, pose)
                        prof["video_matches"] = int(prof.get("video_matches", 0)) + 1
                        prof["last_video_ts"] = t
                        prof["last_room"] = room
                        prof["last_x_m"] = wx
                        prof["last_y_m"] = wy
                        prof["last_bearing_x"] = round(bx, 3)
                        prof["last_dist_m"] = round(dist, 2)
                        prof["last_target_id"] = tid
                        prof["last_match_source"] = "visual_reid"
                        prof["last_confidence"] = round(conf, 3)
                        matches.append({"person_id": pid, "target_id": tid, "source": "visual_reid", "confidence": round(conf, 3)})

        # Feed visual sightings passively into NPC spatial blackboard so "where is X?" stays fresh
        if npc_director is not None and hasattr(npc_director, "blackboard"):
            for p in world_people:
                pid = str(p.get("known_identity") or "").strip().lower()
                if pid in self._profiles:
                    bx = float(p.get("bearing_x", 0.0))
                    dist = float(p.get("approx_dist_m", 2.0) or 2.0)
                    wx, wy = self._estimate_world_xy(bx, dist, pose)
                    npc_director.blackboard.update_person_belief(
                        pid,
                        display_name=str(p.get("display_name") or pid.title()),
                        role=str(self._profiles[pid].get("role") or "family_adult"),
                        room=room,
                        x_m=wx,
                        y_m=wy,
                        bearing_x=bx,
                        approx_dist_m=dist,
                        target_id=p.get("target_id"),
                        confidence=float(p.get("match_confidence") or 0.70),
                        source=str(p.get("match_source") or "video"),
                        now=t,
                    )

        return matches

    # ------------------------------------------------------------------ 3. VLM Scene/Speaker Reconciliation

    def reconcile_vlm_people(
        self,
        people: list[dict[str, Any]],
        *,
        jpeg_bytes: bytes | None = None,
        room: str = "living room",
        pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        active_voice_identity: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Fuse VLM `matched_person_id`, demographics, torso signatures, and active voice into canonical IDs."""
        t = time.time() if now is None else float(now)
        if not people:
            return people

        used_pids: set[str] = set()
        vsid = str((active_voice_identity or {}).get("speaker_id") or "").strip().lower()
        vtier = str((active_voice_identity or {}).get("tier") or "").strip().lower()
        has_voice = vsid in self._profiles and vtier in KNOWN_VOICE_TIERS

        # Count how many household members share each (age_group, gender_hint) bucket (e.g. only 1 adult male -> the owner)
        bucket_counts: dict[tuple[str, str], list[str]] = {}
        with self._lock:
            for pid, prof in self._profiles.items():
                key = (str(prof.get("age_group") or "unknown"), str(prof.get("gender_hint") or "unknown"))
                bucket_counts.setdefault(key, []).append(pid)

            scored_assignments: list[tuple[float, int, str, str, list[float] | None]] = []
            for idx, p in enumerate(people):
                if not isinstance(p, dict):
                    continue
                bbox = list(p.get("bbox") or [0.5, 0.5, 0.24, 0.50])
                app = str(p.get("appearance") or "")
                ag_hint = str(p.get("age_group") or "")
                vis_age, vis_gender = infer_visual_demographics(app, age_group_hint=ag_hint)
                p["age_group"] = vis_age
                sig = extract_torso_signature(jpeg_bytes, bbox) if jpeg_bytes else None

                # A0. Explicit onboard known_identity (highest trust)
                known_pid = str(p.get("known_identity") or "").strip().lower()
                if known_pid in self._profiles:
                    scored_assignments.append((0.96, idx, known_pid, "known_identity", sig))

                # A. Explicit VLM `matched_person_id`
                vlm_pid = str(p.get("matched_person_id") or "").strip().lower()
                if vlm_pid in self._profiles:
                    demo = demographic_compatibility(self._profiles[vlm_pid], app, age_group_hint=vis_age)
                    if demo > -0.50:
                        vlm_conf = float(p.get("match_confidence") or 0.80)
                        scored_assignments.append((min(0.95, max(0.65, vlm_conf)), idx, vlm_pid, "vlm_identity", sig))

                # B. Existing bound target_id track
                tid = p.get("target_id")
                if tid is not None and int(tid) in self._active_tracks:
                    info = self._active_tracks[int(tid)]
                    tpid = info["person_id"]
                    if tpid in self._profiles and demographic_compatibility(self._profiles[tpid], app, age_group_hint=vis_age) > -0.50:
                        scored_assignments.append((float(info.get("confidence", 0.78)), idx, tpid, "track_" + str(info["source"]), sig))

                # C. Torso color histogram similarity + demographic uniqueness (e.g. sole adult male = the owner)
                for pid, prof in self._profiles.items():
                    demo = demographic_compatibility(prof, app, age_group_hint=vis_age)
                    if demo <= -0.50:
                        continue
                    sc = 0.0
                    src = "visual_reid"
                    prof_hist = prof.get("torso_hist")
                    if sig is not None and prof_hist is not None and (t - float(prof.get("torso_hist_ts") or 0.0)) <= OUTFIT_TTL_S:
                        sim = torso_similarity(prof_hist, sig)
                        if sim >= 0.78:
                            sc = max(sc, sim * 0.90 + max(0.0, demo * 0.15))
                            src = "vlm+torso_reid"
                    # Unique demographic household match (e.g. only 1 adult male in household = the owner)
                    bucket = (vis_age, vis_gender)
                    if vis_age in ("adult", "child") and vis_gender in ("male", "female"):
                        members = bucket_counts.get(bucket) or []
                        if members == [pid]:
                            sc = max(sc, 0.76)
                            src = "vlm_household_unique"
                    if has_voice and pid == vsid and len(people) == 1:
                        sc = max(sc, 0.84)
                        src = "voice+vlm"
                    if sc >= 0.70:
                        scored_assignments.append((sc, idx, pid, src, sig))

            # Greedy one-to-one assignment (highest score wins, no duplicate person IDs in one frame!)
            scored_assignments.sort(key=lambda x: -x[0])
            assigned_indices: set[int] = set()
            for score, idx, pid, src, sig in scored_assignments:
                if idx in assigned_indices or pid in used_pids:
                    continue
                assigned_indices.add(idx)
                used_pids.add(pid)
                p = people[idx]
                self._apply_identity_to_person_dict(p, pid, confidence=score, source=src)
                prof = self._profiles[pid]
                bx = float(p.get("bearing_x", 0.0))
                dist = float(p.get("approx_dist_m", 2.0) or 2.0)
                wx, wy = self._estimate_world_xy(bx, dist, pose)
                prof["video_matches"] = int(prof.get("video_matches", 0)) + 1
                prof["last_video_ts"] = t
                prof["last_room"] = room
                prof["last_x_m"] = wx
                prof["last_y_m"] = wy
                prof["last_bearing_x"] = round(bx, 3)
                prof["last_dist_m"] = round(dist, 2)
                prof["last_match_source"] = src
                prof["last_confidence"] = round(score, 3)
                app_txt = str(p.get("appearance") or "").strip()
                app_low = app_txt.lower()
                if (
                    app_txt
                    and app_low not in ("person", "detected person", "none", "none visible", "no person", "unknown", "empty")
                    and "none visible" not in app_low
                    and "no person" not in app_low
                ):
                    prof["appearance_today"] = app_txt[:80]
                    prof["appearance_ts"] = t
                self._blend_torso_hist(prof, sig, now=t)
                tid = p.get("target_id")
                if tid is not None:
                    self._active_tracks[int(tid)] = {
                        "person_id": pid,
                        "confidence": round(score, 3),
                        "source": src,
                        "ts": t,
                    }

        if used_pids:
            self._save_persisted()
        return people

    # ------------------------------------------------------------------ 4. Manual Enrollment / Correction

    def manual_bind(
        self,
        person_id: str,
        *,
        world_people: list[dict[str, Any]],
        jpeg_bytes: bytes | None = None,
        target_id: int | None = None,
        bearing_x: float | None = None,
        appearance: str = "",
        room: str = "living room",
        pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        npc_director: Any = None,
    ) -> dict[str, Any]:
        """Manually bind a visible person in the live camera frame to a household member (captures portrait + torso sig)."""
        pid = str(person_id or "").strip().lower()
        if not pid:
            return {"ok": False, "reason": "empty_person_id"}
        t = time.time()
        chosen: dict[str, Any] | None = None
        if target_id is not None:
            chosen = next((p for p in world_people if p.get("target_id") == target_id), None)
        if chosen is None and bearing_x is not None and world_people:
            chosen = min(world_people, key=lambda p: abs(float(p.get("bearing_x", 0.0)) - float(bearing_x)))
        if chosen is None and world_people:
            chosen = world_people[0]

        bbox = list(chosen.get("bbox") or [0.5, 0.48, 0.32, 0.60]) if chosen else [0.5, 0.48, 0.40, 0.65]
        sig = extract_torso_signature(jpeg_bytes, bbox) if jpeg_bytes else None
        saved_portrait = self._save_portrait(pid, jpeg_bytes, bbox) if jpeg_bytes else False

        with self._lock:
            if pid not in self._profiles:
                self._profiles[pid] = {
                    "person_id": pid,
                    "display_name": pid.title(),
                    "role": "family_adult",
                    "age_group": "adult",
                    "gender_hint": "unknown",
                    "description": pid.title(),
                    "voice_enrolled": False,
                    "appearance_today": "",
                    "appearance_ts": 0.0,
                    "torso_hist": None,
                    "torso_hist_ts": 0.0,
                    "ref_portrait_path": "",
                    "voice_matches": 0,
                    "video_matches": 0,
                    "cross_modal_binds": 0,
                    "last_voice_ts": 0.0,
                    "last_video_ts": 0.0,
                    "last_room": room,
                    "last_x_m": 0.0,
                    "last_y_m": 0.0,
                    "last_bearing_x": 0.0,
                    "last_dist_m": 0.0,
                    "last_target_id": None,
                    "last_match_source": "manual",
                    "last_confidence": 0.99,
                }
            prof = self._profiles[pid]
            prof["cross_modal_binds"] = int(prof.get("cross_modal_binds", 0)) + 1
            prof["video_matches"] = int(prof.get("video_matches", 0)) + 1
            prof["last_video_ts"] = t
            prof["last_room"] = room
            prof["last_match_source"] = "manual"
            prof["last_confidence"] = 0.99
            app_val = (appearance or (chosen.get("appearance") if chosen else "") or "").strip()
            if app_val and app_val.lower() not in ("person", "detected person"):
                prof["appearance_today"] = app_val[:80]
                prof["appearance_ts"] = t
            if sig is not None:
                prof["torso_hist"] = list(sig)
                prof["torso_hist_ts"] = t
            if chosen is not None:
                bx = float(chosen.get("bearing_x", 0.0))
                dist = float(chosen.get("approx_dist_m", 2.0) or 2.0)
                wx, wy = self._estimate_world_xy(bx, dist, pose)
                prof["last_x_m"] = wx
                prof["last_y_m"] = wy
                prof["last_bearing_x"] = round(bx, 3)
                prof["last_dist_m"] = round(dist, 2)
                prof["last_target_id"] = chosen.get("target_id")
                self._apply_identity_to_person_dict(chosen, pid, confidence=0.99, source="manual", is_voice_match=True)
                if chosen.get("target_id") is not None:
                    self._active_tracks[int(chosen["target_id"])] = {
                        "person_id": pid,
                        "confidence": 0.99,
                        "source": "manual",
                        "ts": t,
                    }
                if npc_director is not None and hasattr(npc_director, "blackboard"):
                    npc_director.blackboard.update_person_belief(
                        pid,
                        display_name=prof["display_name"],
                        role=str(prof.get("role") or "family_adult"),
                        room=room,
                        x_m=wx,
                        y_m=wy,
                        bearing_x=bx,
                        approx_dist_m=dist,
                        target_id=chosen.get("target_id"),
                        confidence=0.99,
                        source="manual",
                        now=t,
                    )

        self._save_persisted(force=True)
        return {
            "ok": True,
            "person_id": pid,
            "display_name": self._profiles[pid]["display_name"],
            "has_torso_signature": sig is not None,
            "saved_portrait": saved_portrait,
            "target_id": chosen.get("target_id") if chosen else None,
        }

    # ------------------------------------------------------------------ Snapshot for UI / API

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            people_out: list[dict[str, Any]] = []
            for pid, prof in self._profiles.items():
                has_portrait = bool(self.get_portrait_path(pid))
                app_age = now - float(prof.get("appearance_ts") or 0.0)
                hist_age = now - float(prof.get("torso_hist_ts") or 0.0)
                people_out.append(
                    {
                        "person_id": pid,
                        "display_name": prof["display_name"],
                        "role": prof.get("role", ""),
                        "age_group": prof.get("age_group", "unknown"),
                        "gender_hint": prof.get("gender_hint", "unknown"),
                        "voice_enrolled": bool(prof.get("voice_enrolled", False)),
                        "has_portrait": has_portrait,
                        "portrait_url": f"/api/people/{pid}/portrait.jpg" if has_portrait else "",
                        "has_visual_signature": prof.get("torso_hist") is not None and hist_age <= OUTFIT_TTL_S,
                        "appearance_today": prof.get("appearance_today", "") if app_age <= OUTFIT_TTL_S else "",
                        "voice_matches": int(prof.get("voice_matches", 0)),
                        "video_matches": int(prof.get("video_matches", 0)),
                        "cross_modal_binds": int(prof.get("cross_modal_binds", 0)),
                        "last_voice_age_s": round(max(0.0, now - float(prof["last_voice_ts"])), 1)
                        if float(prof.get("last_voice_ts") or 0.0) > 0
                        else None,
                        "last_video_age_s": round(max(0.0, now - float(prof["last_video_ts"])), 1)
                        if float(prof.get("last_video_ts") or 0.0) > 0
                        else None,
                        "last_room": prof.get("last_room", ""),
                        "last_dist_m": prof.get("last_dist_m", 0.0),
                        "last_match_source": prof.get("last_match_source", ""),
                        "last_confidence": prof.get("last_confidence", 0.0),
                    }
                )
            return {
                "profiles": people_out,
                "active_tracks": {
                    str(k): {
                        "person_id": v["person_id"],
                        "confidence": v["confidence"],
                        "source": v["source"],
                        "age_s": round(max(0.0, now - float(v.get("ts", now))), 1),
                    }
                    for k, v in self._active_tracks.items()
                },
                "last_bind": self._last_bind_event,
            }
