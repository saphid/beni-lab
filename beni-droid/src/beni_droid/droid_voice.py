"""Authentic Star Wars astromech (R2-D2 / BB-8 / BD-1) procedural voice synthesizer.

Generates expressive multi-syllable droid beeps, FM frequency glides, harmonic warbles,
metallic ring-modulated trills, and emotional phrasing in pure NumPy in <3 ms at 48 kHz
s16le mono (matching Nebi's speaker downlink natively).
"""

from __future__ import annotations

import base64
import io
import math
import time
import wave
from dataclasses import dataclass

import numpy as np
from nebi.tts import SpeechAudio, register_engine

ROBOT_SAMPLE_RATE = 48_000


def _legacy_owner_greet_style() -> str:
    """The owner-greet style used to be named after the owner (`<owner id>_greet`); still accept that name."""
    from beni_droid.household import OWNER_ID

    return f"{OWNER_ID}_greet"

DROID_STYLES: tuple[str, ...] = (
    "affirmative",
    "excited",
    "happy",
    "curious",
    "alert",
    "sad",
    "playful",
    "giggle",
    "listening",
    "thinking",
    "fanfare",
    "scared",
    "sleepy",
    "smug",
    "indignant",
    "suspicious",
    "sheepish",
    "grumble",
    "purr",
    "owner_greet",
    "negative",
)

STYLE_TO_EXPRESSION: dict[str, str] = {
    "affirmative": "happy",
    "excited": "music_pulse",
    "happy": "happy",
    "curious": "wink",
    "alert": "angry",
    "sad": "sleepy",
    "playful": "wink",
    "giggle": "heart",
    "listening": "cool",
    "thinking": "cool",
    "fanfare": "music_pulse",
    "scared": "dizzy",
    "sleepy": "sleepy",
    "smug": "wink",
    "indignant": "angry",
    "suspicious": "cool",
    "sheepish": "dizzy",
    "grumble": "angry",
    "purr": "heart",
    "owner_greet": "heart",
    "negative": "angry",
}

STYLE_TO_COLOR: dict[str, tuple[int, int, int]] = {
    "affirmative": (40, 235, 160),
    "excited": (255, 180, 30),
    "happy": (255, 210, 50),
    "curious": (50, 225, 255),
    "alert": (255, 55, 30),
    "sad": (60, 100, 255),
    "playful": (255, 90, 210),
    "giggle": (255, 110, 180),
    "listening": (0, 240, 210),
    "thinking": (160, 110, 255),
    "fanfare": (255, 195, 20),
    "scared": (220, 70, 255),
    "sleepy": (75, 70, 190),
    "smug": (255, 200, 40),
    "indignant": (255, 95, 45),
    "suspicious": (80, 210, 255),
    "sheepish": (175, 130, 255),
    "grumble": (235, 120, 40),
    "purr": (255, 125, 190),
    "owner_greet": (60, 255, 175),
    "negative": (255, 45, 15),
}

PERSONA_PARAMS: dict[str, dict[str, float]] = {
    "astromech": {"pitch_mul": 1.0, "fm_scale": 1.0, "ring_mix": 0.14, "speed": 1.0},
    "bd1": {"pitch_mul": 1.28, "fm_scale": 1.15, "ring_mix": 0.09, "speed": 1.12},
    "chopper": {"pitch_mul": 0.78, "fm_scale": 1.35, "ring_mix": 0.28, "speed": 1.06},
}


@dataclass
class DroidUtterance:
    """Synthesized Star Wars droid audio ready for both Nebi's speaker and browser playback."""

    style: str
    persona: str
    pcm48: bytes
    wav_bytes: bytes
    duration_s: float
    synth_ms: float
    beats: list[tuple[float, float]]
    color: tuple[int, int, int]
    expression: str

    def wav_base64(self) -> str:
        return base64.b64encode(self.wav_bytes).decode("ascii")

    def to_speech_audio(self, text: str = "") -> SpeechAudio:
        arr = np.frombuffer(self.pcm48, dtype="<i2").astype(np.float32) / 32768.0
        return SpeechAudio(
            audio=arr,
            sample_rate=ROBOT_SAMPLE_RATE,
            text=text,
            emotion=self.style,
            mode="babble",
            beats=self.beats,
            color=self.color,
        )


def _synth_syllable(
    sr: int,
    dur_s: float,
    f_start: float,
    f_end: float,
    *,
    curve: float = 1.0,
    fm_rate: float = 0.0,
    fm_depth: float = 0.0,
    ring_hz: float = 0.0,
    ring_mix: float = 0.0,
    brightness: float = 0.45,
    amp: float = 0.9,
    chatter: float = 0.0,
) -> np.ndarray:
    """Render one expressive droid phoneme using exponential FM glide + harmonic formants."""
    n = max(48, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    u = t / max(dur_s, 1e-4)

    # Smooth exponential pitch glide with optional mid-note inflection
    u_shaped = np.power(np.clip(u, 0.0, 1.0), curve)
    base_freq = f_start * np.power(max(f_end, 40.0) / max(f_start, 40.0), u_shaped)

    if fm_rate > 0.0 and fm_depth > 0.0:
        mod = np.sin(2.0 * math.pi * fm_rate * t)
        freq = base_freq * (1.0 + fm_depth * mod)
    else:
        freq = base_freq

    phase = 2.0 * math.pi * np.cumsum(freq) / sr
    # Astromech timbre: pure sine whistle core + bright overtones + optional soft metallic formant
    sig = (
        np.sin(phase)
        + brightness * 0.36 * np.sin(2.0 * phase + 0.3)
        + brightness * 0.16 * np.sin(3.0 * phase)
    )
    if ring_hz > 0.0 and ring_mix > 0.0:
        carrier = np.sin(2.0 * math.pi * ring_hz * t)
        sig = (1.0 - ring_mix) * sig + ring_mix * (sig * carrier * 1.4)
    if chatter > 0.0:
        # Subtle staccato AM flutter (classic R2-D2 vocal trill)
        sig *= 0.65 + 0.35 * np.sin(2.0 * math.pi * chatter * t)

    # Crisp clickless envelope
    att_n = max(1, min(n // 3, int(0.008 * sr)))
    rel_n = max(1, min(n // 2, int(0.018 * sr)))
    env = np.ones(n, dtype=np.float64)
    env[:att_n] = np.linspace(0.0, 1.0, att_n)
    env[-rel_n:] = np.linspace(1.0, 0.0, rel_n)

    # Soft harmonic saturation for warm speaker presence
    out = np.tanh(sig * 1.05) * env * amp
    return out.astype(np.float32)


def _pcm16_to_wav(pcm16: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


class StarWarsDroidSynth:
    """Fast procedural Star Wars droid voice synthesizer (<3 ms per utterance)."""

    def __init__(self, sample_rate: int = ROBOT_SAMPLE_RATE, default_persona: str = "astromech") -> None:
        self.sample_rate = sample_rate
        self.default_persona = default_persona
        self._counter = 0

    def synthesize(
        self,
        style: str = "affirmative",
        *,
        persona: str | None = None,
        volume: float = 0.85,
        seed: int | None = None,
    ) -> DroidUtterance:
        t0 = time.perf_counter()
        style_key = style.lower().strip()
        if style_key == _legacy_owner_greet_style():
            style_key = "owner_greet"
        if style_key not in STYLE_TO_COLOR:
            style_key = "affirmative"
        persona_key = (persona or self.default_persona).lower().strip()
        p = PERSONA_PARAMS.get(persona_key, PERSONA_PARAMS["astromech"])

        self._counter += 1
        rng = np.random.default_rng(seed if seed is not None else (self._counter * 2654435761) & 0xFFFFFFFF)

        pm = p["pitch_mul"] * float(rng.uniform(0.95, 1.06))
        fm_s = p["fm_scale"]
        rm = p["ring_mix"]
        spd = p["speed"]
        sr = self.sample_rate

        # Each item: (dur_s, f_start, f_end, gap_s, opts)
        notes: list[tuple[float, float, float, float, dict[str, float]]] = []

        if style_key == "listening":
            # Crisp, audible two-note rising ear-perk chime ("bip-bweep? I'm listening!")
            notes = [
                (0.065, 980 * pm, 1480 * pm, 0.022, {"brightness": 0.45, "amp": 0.85}),
                (0.095, 1480 * pm, 2180 * pm, 0.018, {"curve": 1.35, "fm_rate": 18, "fm_depth": 0.05 * fm_s, "brightness": 0.55, "amp": 0.90}),
            ]
        elif style_key == "negative":
            # Unmistakable falling low double-buzz ("bwomp-bwooo" -> NO / can't do that!)
            notes = [
                (0.105, 640 * pm, 420 * pm, 0.032, {"ring_hz": 180, "ring_mix": rm * 1.6, "brightness": 0.40, "amp": 0.90}),
                (0.165, 430 * pm, 230 * pm, 0.022, {"curve": 0.85, "fm_rate": 24, "fm_depth": 0.08 * fm_s, "ring_hz": 140, "ring_mix": rm * 1.5, "brightness": 0.35, "amp": 0.88}),
            ]
        elif style_key == "thinking":
            notes = [
                (0.045, 920 * pm, 1180 * pm, 0.025, {"brightness": 0.3, "amp": 0.55}),
                (0.050, 1280 * pm, 1080 * pm, 0.015, {"brightness": 0.3, "amp": 0.50}),
            ]
        elif style_key == "affirmative":
            # Iconic upbeat "beep-boop-weep!"
            notes = [
                (0.070, 980 * pm, 1420 * pm, 0.024, {"brightness": 0.45, "ring_hz": 240, "ring_mix": rm}),
                (0.060, 1520 * pm, 1220 * pm, 0.022, {"brightness": 0.40}),
                (0.095, 1340 * pm, 2050 * pm, 0.020, {"fm_rate": 24, "fm_depth": 0.06 * fm_s, "brightness": 0.55}),
            ]
        elif style_key == "happy":
            # Bubbly ascending R2/BB-8 arpeggio with cheerful trill
            notes = [
                (0.065, 880 * pm, 1240 * pm, 0.020, {"brightness": 0.45}),
                (0.060, 1320 * pm, 1760 * pm, 0.018, {"brightness": 0.55, "ring_hz": 310, "ring_mix": rm}),
                (0.055, 1650 * pm, 1480 * pm, 0.020, {"brightness": 0.40}),
                (0.115, 1540 * pm, 2420 * pm, 0.020, {"fm_rate": 32, "fm_depth": 0.08 * fm_s, "chatter": 26, "brightness": 0.6}),
            ]
        elif style_key == "excited":
            # Energetic pre-stunt / flip rocket trill!
            notes = [
                (0.055, 1100 * pm, 1950 * pm, 0.014, {"brightness": 0.6}),
                (0.050, 1850 * pm, 2680 * pm, 0.014, {"fm_rate": 38, "fm_depth": 0.09 * fm_s, "brightness": 0.65}),
                (0.055, 1500 * pm, 2350 * pm, 0.016, {"ring_hz": 380, "ring_mix": rm * 1.2, "brightness": 0.6}),
                (0.125, 1900 * pm, 3150 * pm, 0.018, {"fm_rate": 42, "fm_depth": 0.11 * fm_s, "chatter": 32, "brightness": 0.7}),
            ]
        elif style_key == "fanfare":
            # Triumphant post-flip R2-D2 victory whistle!
            notes = [
                (0.075, 1050 * pm, 1580 * pm, 0.022, {"brightness": 0.55}),
                (0.070, 1580 * pm, 2120 * pm, 0.022, {"brightness": 0.60, "ring_hz": 280, "ring_mix": rm}),
                (0.065, 1800 * pm, 2400 * pm, 0.020, {"brightness": 0.60}),
                (0.165, 2200 * pm, 3050 * pm, 0.025, {"fm_rate": 28, "fm_depth": 0.09 * fm_s, "chatter": 22, "brightness": 0.65}),
                (0.090, 2650 * pm, 1980 * pm, 0.020, {"brightness": 0.45}),
            ]
        elif style_key == "curious":
            # Inquisitive "bwoo-oo-weep?" rising question hook
            notes = [
                (0.090, 960 * pm, 760 * pm, 0.025, {"brightness": 0.35, "ring_hz": 190, "ring_mix": rm}),
                (0.065, 840 * pm, 1140 * pm, 0.022, {"brightness": 0.45}),
                (0.140, 1050 * pm, 2180 * pm, 0.020, {"curve": 1.45, "fm_rate": 16, "fm_depth": 0.05 * fm_s, "brightness": 0.55}),
            ]
        elif style_key == "playful":
            # Cheeky BB-8 bounce
            notes = [
                (0.065, 1450 * pm, 980 * pm, 0.022, {"brightness": 0.5}),
                (0.060, 1120 * pm, 1920 * pm, 0.018, {"fm_rate": 28, "fm_depth": 0.08 * fm_s, "brightness": 0.55}),
                (0.085, 2150 * pm, 1380 * pm, 0.022, {"ring_hz": 320, "ring_mix": rm, "brightness": 0.5}),
                (0.075, 1520 * pm, 2250 * pm, 0.020, {"brightness": 0.55}),
            ]
        elif style_key == "giggle":
            # Rapid bubbly droid giggle
            for i in range(5):
                f0 = (1300 + i * 160 + float(rng.uniform(-90, 90))) * pm
                notes.append(
                    (0.048, f0, f0 * 1.38, 0.016, {"fm_rate": 36, "fm_depth": 0.07 * fm_s, "brightness": 0.55})
                )
        elif style_key == "alert":
            # Urgent crisp warning / stop double-warble
            notes = [
                (0.085, 2100 * pm, 1150 * pm, 0.022, {"fm_rate": 45, "fm_depth": 0.12 * fm_s, "ring_hz": 420, "ring_mix": rm * 1.5, "brightness": 0.75}),
                (0.095, 1850 * pm, 880 * pm, 0.020, {"fm_rate": 40, "fm_depth": 0.10 * fm_s, "ring_hz": 360, "ring_mix": rm * 1.5, "brightness": 0.70}),
            ]
        elif style_key == "scared":
            # Classic R2-D2 startled shriek-warble!
            notes = [
                (0.075, 2600 * pm, 1900 * pm, 0.015, {"fm_rate": 52, "fm_depth": 0.14 * fm_s, "brightness": 0.75}),
                (0.150, 2950 * pm, 1450 * pm, 0.018, {"fm_rate": 58, "fm_depth": 0.16 * fm_s, "chatter": 38, "brightness": 0.8}),
                (0.095, 1750 * pm, 920 * pm, 0.020, {"fm_rate": 34, "fm_depth": 0.10 * fm_s, "brightness": 0.6}),
            ]
        elif style_key == "sad":
            # Droopy descending droid sigh "bwooo-ooo-ooh..."
            notes = [
                (0.130, 1150 * pm, 790 * pm, 0.035, {"fm_rate": 9, "fm_depth": 0.03 * fm_s, "brightness": 0.25}),
                (0.160, 780 * pm, 480 * pm, 0.030, {"curve": 0.85, "fm_rate": 7, "fm_depth": 0.03 * fm_s, "brightness": 0.20}),
                (0.190, 520 * pm, 310 * pm, 0.025, {"brightness": 0.15, "amp": 0.75}),
            ]
        elif style_key == "sleepy":
            # Soft warm power-down lullaby boops
            notes = [
                (0.120, 760 * pm, 580 * pm, 0.040, {"brightness": 0.18, "amp": 0.7}),
                (0.180, 540 * pm, 340 * pm, 0.030, {"brightness": 0.14, "amp": 0.65}),
            ]
        elif style_key == "smug":
            # Jaunty BD-1/R2 "obviously!" proud flourish
            notes = [
                (0.060, 1120 * pm, 1520 * pm, 0.018, {"brightness": 0.50}),
                (0.055, 1620 * pm, 1280 * pm, 0.020, {"ring_hz": 260, "ring_mix": rm, "brightness": 0.45}),
                (0.115, 1480 * pm, 2280 * pm, 0.018, {"fm_rate": 24, "fm_depth": 0.07 * fm_s, "brightness": 0.60}),
                (0.065, 2120 * pm, 1780 * pm, 0.018, {"brightness": 0.45}),
            ]
        elif style_key == "indignant":
            # Outraged Chopper double-squawk-grumble ("Hey! Stuck / Not fair!")
            notes = [
                (0.070, 1480 * pm, 920 * pm, 0.018, {"fm_rate": 46, "fm_depth": 0.14 * fm_s, "ring_hz": 310, "ring_mix": rm * 1.6, "brightness": 0.70}),
                (0.055, 1780 * pm, 1150 * pm, 0.016, {"fm_rate": 40, "fm_depth": 0.12 * fm_s, "ring_hz": 340, "ring_mix": rm * 1.5, "brightness": 0.68}),
                (0.120, 880 * pm, 520 * pm, 0.022, {"fm_rate": 26, "fm_depth": 0.10 * fm_s, "chatter": 24, "brightness": 0.50}),
            ]
        elif style_key == "suspicious":
            # Low wary squint ("Who are you? Hmm...")
            notes = [
                (0.095, 780 * pm, 610 * pm, 0.032, {"ring_hz": 170, "ring_mix": rm * 1.3, "brightness": 0.30, "amp": 0.78}),
                (0.125, 640 * pm, 940 * pm, 0.022, {"curve": 1.35, "fm_rate": 14, "fm_depth": 0.05 * fm_s, "brightness": 0.38, "amp": 0.80}),
            ]
        elif style_key == "sheepish":
            # Quiet embarrassed "I meant to do that..." descending warble
            notes = [
                (0.080, 1180 * pm, 860 * pm, 0.028, {"brightness": 0.30, "amp": 0.72}),
                (0.095, 820 * pm, 580 * pm, 0.026, {"fm_rate": 12, "fm_depth": 0.04 * fm_s, "brightness": 0.24, "amp": 0.68}),
                (0.075, 620 * pm, 740 * pm, 0.020, {"brightness": 0.28, "amp": 0.62}),
            ]
        elif style_key == "grumble":
            # Cheeky Chopper reluctant mutter ("Again? ...Fine.")
            notes = [
                (0.085, 680 * pm, 470 * pm, 0.020, {"fm_rate": 32, "fm_depth": 0.11 * fm_s, "ring_hz": 220, "ring_mix": rm * 1.8, "brightness": 0.45}),
                (0.070, 560 * pm, 420 * pm, 0.025, {"fm_rate": 28, "fm_depth": 0.09 * fm_s, "ring_hz": 190, "ring_mix": rm * 1.6, "brightness": 0.40}),
                (0.095, 760 * pm, 1340 * pm, 0.018, {"curve": 1.3, "brightness": 0.50}),
            ]
        elif style_key == "purr":
            # Warm gentle affectionate droid purr when petted
            notes = [
                (0.140, 440 * pm, 520 * pm, 0.022, {"fm_rate": 22, "fm_depth": 0.06 * fm_s, "chatter": 18, "brightness": 0.22, "amp": 0.62}),
                (0.155, 510 * pm, 610 * pm, 0.020, {"fm_rate": 20, "fm_depth": 0.05 * fm_s, "chatter": 16, "brightness": 0.24, "amp": 0.58}),
            ]
        elif style_key == "owner_greet":
            # Unmistakable 4-syllable "my owner is here!" signature loyal droid warble!
            notes = [
                (0.060, 1020 * pm, 1480 * pm, 0.016, {"brightness": 0.52}),
                (0.055, 1520 * pm, 1980 * pm, 0.016, {"ring_hz": 280, "ring_mix": rm, "brightness": 0.58}),
                (0.065, 1720 * pm, 2380 * pm, 0.018, {"fm_rate": 30, "fm_depth": 0.08 * fm_s, "brightness": 0.62}),
                (0.130, 1950 * pm, 2860 * pm, 0.020, {"fm_rate": 36, "fm_depth": 0.10 * fm_s, "chatter": 26, "brightness": 0.68}),
            ]

        chunks: list[np.ndarray] = [np.zeros(int(0.012 * sr), dtype=np.float32)]
        beats: list[tuple[float, float]] = []
        cursor = 0.012

        for dur_s, f0, f1, gap_s, opts in notes:
            d = dur_s / spd
            g = gap_s / spd
            jitter = float(rng.uniform(0.96, 1.04))
            seg = _synth_syllable(sr, d, f0 * jitter, f1 * jitter, **opts)
            chunks.append(seg)
            beats.append((round(cursor, 3), round(float(opts.get("amp", 0.9)), 2)))
            cursor += len(seg) / sr
            gap = np.zeros(int(g * sr), dtype=np.float32)
            chunks.append(gap)
            cursor += len(gap) / sr

        audio = np.concatenate(chunks)
        peak = float(np.max(np.abs(audio))) if len(audio) else 1.0
        vol = max(0.0, min(1.0, float(volume)))
        # Perceptual power curve (~dB scaling): 0.0 = true mute, 0.25 = -29 dB, 0.35 = -22 dB, 1.0 = full
        gain = 0.0 if vol <= 0.001 else min(0.95, vol ** 2.4)
        audio = np.clip((audio / max(peak, 1e-6)) * gain, -1.0, 1.0)
        pcm16 = (audio * 32767.0).astype("<i2").tobytes()
        wav_bytes = _pcm16_to_wav(pcm16, sr)
        synth_ms = round((time.perf_counter() - t0) * 1000, 2)

        return DroidUtterance(
            style=style_key,
            persona=persona_key,
            pcm48=pcm16,
            wav_bytes=wav_bytes,
            duration_s=round(len(audio) / sr, 3),
            synth_ms=synth_ms,
            beats=beats,
            color=STYLE_TO_COLOR[style_key],
            expression=STYLE_TO_EXPRESSION[style_key],
        )


class StarWarsTtsAdapter:
    """Registers the Star Wars droid synthesizer as a `nebi.tts.TtsEngine`."""

    name = "starwars_droid"
    emotions = DROID_STYLES
    presets = tuple(PERSONA_PARAMS.keys())
    priority = 20

    def __init__(self, synth: StarWarsDroidSynth) -> None:
        self._synth = synth

    def synthesize(self, text: str | None, *, emotion: str, babble: bool, preset: str | None) -> SpeechAudio:
        utt = self._synth.synthesize(emotion or "affirmative", persona=preset or "astromech")
        return utt.to_speech_audio(text="" if babble else (text or ""))


_GLOBAL_SYNTH = StarWarsDroidSynth()


def get_droid_synth() -> StarWarsDroidSynth:
    return _GLOBAL_SYNTH


def register_droid_tts() -> None:
    """Register the Star Wars droid TTS engine into `nebi.tts`."""
    try:
        register_engine(StarWarsTtsAdapter(_GLOBAL_SYNTH), replace=True)
    except Exception:
        pass
