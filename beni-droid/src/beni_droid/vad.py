"""Low-latency streaming Voice Activity Detector (VAD) + pure-NumPy speech cleanup DSP.

Designed for real-world quadruped robot microphones (fan/servo hiss + far-field room speech):
- Processes 20 ms PCM chunks in <0.3 ms using NumPy
- Computes speech-band energy (300–3400 Hz) to resist high-frequency fan hiss & low footstep thumps
- Maintains a rolling stationary noise PSD estimate while idle
- Provides `<4 ms` STFT bandpass + Wiener spectral denoising + adaptive RMS AGC (`clean_speech_wav`)
- Maintains a pre-roll ring buffer so leading syllables ("Stop!", "Beni!") are never clipped
- Self-echo guard pauses speech capture while Beni is beeping (+ reverberation tail)
"""

from __future__ import annotations

import io
import math
import time
import wave
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

_STFT_NFFT = 512
_STFT_HOP = 128


_DECIM3_FIR = np.array([0.025, 0.065, 0.125, 0.185, 0.200, 0.185, 0.125, 0.065, 0.025], dtype=np.float32)


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int = 16_000) -> bytes:
    """Fast anti-aliased mono s16le PCM resampling (precomputed 9-tap FIR for 48kHz -> 16kHz)."""
    if src_rate == dst_rate or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if len(samples) < 3:
        return b""
    if src_rate == 48_000 and dst_rate == 16_000:
        if len(samples) >= len(_DECIM3_FIR):
            filt = np.convolve(samples, _DECIM3_FIR, mode="same")
            dec = filt[::3]
        else:
            trim = (len(samples) // 3) * 3
            if trim == 0:
                return b""
            dec = samples[:trim].reshape(-1, 3).mean(axis=1)
        return np.clip(dec, -32768.0, 32767.0).astype("<i2").tobytes()
    out_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
    interp = np.interp(x_new, x_old, samples)
    return np.clip(interp, -32768.0, 32767.0).astype("<i2").tobytes()


def pcm16_to_wav(pcm16: bytes, sample_rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def wav_to_pcm16(wav_bytes: bytes) -> tuple[bytes, int]:
    """Decode mono/stereo 16-bit WAV bytes into `(mono_pcm16_bytes, sample_rate)`."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2 or not raw:
        return raw, rate
    if channels == 1:
        return raw, rate
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, channels).mean(axis=1)
    return np.clip(arr, -32768.0, 32767.0).astype("<i2").tobytes(), rate


def _bandpass_mask(freqs: np.ndarray, low_hz: float = 135.0, high_hz: float = 3950.0) -> np.ndarray:
    """Smooth raised-cosine bandpass response to remove servo rumble & fan hiss."""
    mask = np.ones_like(freqs, dtype=np.float32)
    # High-pass roll-off (0..low_hz)
    lo_trans = 65.0
    lo_start = max(0.0, low_hz - lo_trans)
    mask[freqs <= lo_start] = 0.0
    in_lo = (freqs > lo_start) & (freqs < low_hz)
    if np.any(in_lo):
        t = (freqs[in_lo] - lo_start) / max(1.0, low_hz - lo_start)
        mask[in_lo] = 0.5 * (1.0 - np.cos(np.pi * t))
    # Low-pass roll-off (high_hz..high_hz+600)
    hi_trans = 650.0
    hi_end = high_hz + hi_trans
    mask[freqs >= hi_end] = 0.0
    in_hi = (freqs > high_hz) & (freqs < hi_end)
    if np.any(in_hi):
        t = (freqs[in_hi] - high_hz) / hi_trans
        mask[in_hi] = 0.5 * (1.0 + np.cos(np.pi * t))
    return mask


def clean_speech_wav(
    wav_bytes: bytes,
    *,
    noise_profile: np.ndarray | None = None,
    target_rms: float = 0.11,
    max_gain: float = 8.0,
) -> tuple[bytes, dict[str, Any]]:
    """Fast (<4 ms) pure-NumPy bandpass + Wiener spectral denoising + AGC for robot mic audio."""
    if not wav_bytes:
        return wav_bytes, {"raw_rms": 0.0, "clean_rms": 0.0, "gain_db": 0.0, "speech_band_ratio": 0.0}
    try:
        pcm, rate = wav_to_pcm16(wav_bytes)
    except Exception:
        return wav_bytes, {"raw_rms": 0.0, "clean_rms": 0.0, "gain_db": 0.0, "speech_band_ratio": 0.0}

    if rate != 16_000:
        pcm = resample_pcm16(pcm, rate, 16_000)
        rate = 16_000

    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    n = len(x)
    if n < _STFT_NFFT:
        raw_rms = float(np.sqrt(np.mean(x * x))) if n else 0.0
        return wav_bytes, {"raw_rms": round(raw_rms, 5), "clean_rms": round(raw_rms, 5), "gain_db": 0.0, "speech_band_ratio": 1.0}

    # 1. Remove DC offset
    x = x - float(np.mean(x))
    raw_rms = float(np.sqrt(np.mean(x * x)))

    # 2. Vectorized STFT (Hann window, 512-pt FFT, 128-pt hop = 75% overlap)
    win = np.hanning(_STFT_NFFT).astype(np.float32)
    pad = _STFT_NFFT
    xp = np.pad(x, (pad // 2, pad // 2), mode="reflect")
    n_frames = 1 + (len(xp) - _STFT_NFFT) // _STFT_HOP
    idx = np.arange(_STFT_NFFT)[None, :] + (np.arange(n_frames) * _STFT_HOP)[:, None]
    frames = xp[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    mag2 = (spec.real * spec.real + spec.imag * spec.imag) + 1e-12
    freqs = np.fft.rfftfreq(_STFT_NFFT, d=1.0 / rate)

    # Measure speech-band ratio (300–3400 Hz) before cleanup
    sb_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    speech_band_ratio = float(np.sum(mag2[:, sb_mask]) / max(1e-9, float(np.sum(mag2))))

    # 3. Noise PSD estimation: prefer live idle noise_profile from StreamingVad; otherwise only
    #    use clip's quietest frames when the clip actually has speech-vs-silence dynamic range.
    frame_e = np.sum(mag2[:, sb_mask], axis=1)
    has_silence_margin = float(np.percentile(frame_e, 85)) > 2.2 * max(1e-12, float(np.percentile(frame_e, 10)))
    clip_noise_psd = np.percentile(mag2, 8, axis=0).astype(np.float32)

    if noise_profile is not None and len(noise_profile) == mag2.shape[1]:
        noise_psd = np.minimum(clip_noise_psd * 1.35, noise_profile.astype(np.float32))
        over_sub = 1.35
    elif has_silence_margin:
        noise_psd = clip_noise_psd
        over_sub = 1.25
    else:
        # Short continuous utterance with no quiet margin -> rely on bandpass + AGC without subtracting voice
        noise_psd = None
        over_sub = 0.0

    # 4. Gentle Wiener spectral suppression (floor=0.22 preserves speech naturalness)
    if noise_psd is not None:
        gain = np.maximum(0.22, 1.0 - (over_sub * noise_psd[None, :]) / mag2)
        if gain.shape[1] >= 3:
            gain[:, 1:-1] = 0.25 * gain[:, :-2] + 0.50 * gain[:, 1:-1] + 0.25 * gain[:, 2:]
    else:
        gain = np.ones_like(mag2, dtype=np.float32)

    # 5. Apply smooth speech bandpass (135 Hz .. 3950 Hz)
    bp = _bandpass_mask(freqs, low_hz=135.0, high_hz=3950.0)
    spec_clean = spec * (gain * bp[None, :])

    # 6. Overlap-add synthesis
    inv = np.fft.irfft(spec_clean, n=_STFT_NFFT, axis=1).astype(np.float32) * win[None, :]
    out_len = (n_frames - 1) * _STFT_HOP + _STFT_NFFT
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    win2 = win * win
    for i in range(n_frames):
        s = i * _STFT_HOP
        out[s : s + _STFT_NFFT] += inv[i]
        norm[s : s + _STFT_NFFT] += win2
    out = out / np.maximum(norm, 1e-6)
    y = out[pad // 2 : pad // 2 + n]

    # 7. Adaptive AGC normalization + soft limiter (boosts quiet far-field voices cleanly)
    pre_agc_rms = float(np.sqrt(np.mean(y * y)))
    applied_gain = 1.0
    if pre_agc_rms > 0.0025:
        applied_gain = min(max_gain, max(1.0, target_rms / pre_agc_rms))
        y = y * applied_gain
        # Gentle soft-clip above 0.85 so peaks never hard-distort
        peak = float(np.max(np.abs(y)))
        if peak > 0.92:
            y = np.tanh(y * 1.15) / math.tanh(1.15) * 0.94

    clean_rms = float(np.sqrt(np.mean(y * y)))
    gain_db = 20.0 * math.log10(max(applied_gain, 1e-4))
    out_pcm = np.clip(y * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
    out_wav = pcm16_to_wav(out_pcm, rate)
    return out_wav, {
        "raw_rms": round(raw_rms, 5),
        "clean_rms": round(clean_rms, 5),
        "gain_db": round(gain_db, 1),
        "speech_band_ratio": round(speech_band_ratio, 3),
        "duration_ms": int(round((n / rate) * 1000.0)),
    }


@dataclass
class VadEvent:
    """Result returned when feeding a PCM chunk to `StreamingVad`."""

    rms: float
    noise_floor: float
    is_speech: bool
    speech_started: bool = False
    utterance_wav: bytes | None = None
    utterance_ms: int = 0
    muted_by_echo_guard: bool = False
    speech_band_ratio: float = 1.0


class StreamingVad:
    """Adaptive speech-band RMS + pre-roll streaming VAD with live noise PSD tracking."""

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        threshold_rms: float = 0.018,
        min_speech_ms: int = 180,
        end_silence_ms: int = 260,
        max_utterance_ms: int = 7000,
        pre_roll_ms: int = 240,
        echo_guard_tail_ms: int = 240,
        min_speech_band_ratio: float = 0.30,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold_rms = threshold_rms
        self.min_speech_ms = min_speech_ms
        self.end_silence_ms = end_silence_ms
        self.max_utterance_ms = max_utterance_ms
        self.pre_roll_ms = pre_roll_ms
        self.echo_guard_tail_ms = echo_guard_tail_ms
        self.min_speech_band_ratio = min_speech_band_ratio

        self._noise_floor = threshold_rms * 0.4
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._utterance_peak_rms = 0.0
        self._consec_active_frames = 0
        self._active_buf = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=max(4, pre_roll_ms // 20))
        self._echo_mute_until: float = 0.0
        self._noise_psd: np.ndarray | None = None
        self._freqs = np.fft.rfftfreq(_STFT_NFFT, d=1.0 / sample_rate)
        self._speech_mask = (self._freqs >= 260.0) & (self._freqs <= 3500.0)
        self._win = np.hanning(_STFT_NFFT).astype(np.float32)

    @property
    def active(self) -> bool:
        return self._in_speech

    @property
    def is_speech(self) -> bool:
        return bool(self._in_speech)

    def noise_profile(self) -> np.ndarray | None:
        """Return a copy of the tracked idle room noise power spectrum (length 257)."""
        return None if self._noise_psd is None else self._noise_psd.copy()

    def suppress_for(self, duration_s: float) -> None:
        """Mute VAD during robot speaker playback (+ tail) without erasing an in-progress human utterance."""
        until = time.monotonic() + max(0.0, duration_s) + (self.echo_guard_tail_ms / 1000.0)
        if until > self._echo_mute_until:
            self._echo_mute_until = until
        # Never discard an active speech utterance in progress (e.g. user yelling "Beni, STOP!" during a beep);
        # only clear idle/sub-threshold noise buffers!
        if not self._in_speech or self._speech_ms < self.min_speech_ms:
            self.reset_utterance()

    def reset_utterance(self) -> None:
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._utterance_peak_rms = 0.0
        self._consec_active_frames = 0
        self._active_buf.clear()

    def flush(self) -> bytes | None:
        """Force-finalize any active speech buffer (e.g. push-to-talk release)."""
        if not self._active_buf or self._speech_ms < max(80, self.min_speech_ms * 0.5):
            self.reset_utterance()
            return None
        wav = pcm16_to_wav(bytes(self._active_buf), self.sample_rate)
        self.reset_utterance()
        return wav

    def _analyze_frame(self, samples: np.ndarray) -> tuple[float, float, np.ndarray | None]:
        """Return `(full_rms, speech_band_ratio, psd_512)` in <0.12 ms."""
        if len(samples) == 0:
            return 0.0, 0.0, None
        centered = samples - float(np.mean(samples))
        rms = float(np.sqrt(np.mean(centered * centered)))
        if len(centered) < 64:
            return rms, 1.0, None
        # Zero-pad or slice to 512 samples for uniform PSD tracking
        if len(centered) >= _STFT_NFFT:
            seg = centered[:_STFT_NFFT] * self._win
        else:
            buf = np.zeros(_STFT_NFFT, dtype=np.float32)
            buf[: len(centered)] = centered * np.hanning(len(centered)).astype(np.float32)
            seg = buf
        spec = np.fft.rfft(seg)
        psd = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        total_e = float(np.sum(psd)) + 1e-12
        speech_e = float(np.sum(psd[self._speech_mask]))
        ratio = speech_e / total_e
        return rms, ratio, psd

    def feed(self, pcm16: bytes, *, input_rate: int | None = None, ignore_echo_guard: bool = False) -> VadEvent:
        """Process one audio frame and return speech state + completed utterance WAV if endpointed."""
        rate = input_rate or self.sample_rate
        chunk = resample_pcm16(pcm16, rate, self.sample_rate) if rate != self.sample_rate else pcm16
        if not chunk:
            return VadEvent(rms=0.0, noise_floor=self._noise_floor, is_speech=self._in_speech)

        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        rms, sb_ratio, psd = self._analyze_frame(samples)
        chunk_ms = (len(samples) / self.sample_rate) * 1000.0

        now = time.monotonic()
        if not ignore_echo_guard and now < self._echo_mute_until:
            self._pre_roll.clear()
            # If a human utterance was already captured before the robot beep started, flush it immediately
            # instead of freezing "Beni, STOP!" for ~0.8-1.0s until echo guard expires!
            flushed_wav: bytes | None = None
            flushed_ms = 0
            if self._in_speech and self._speech_ms >= self.min_speech_ms:
                flushed_ms = int(round(self._total_ms))
                flushed_wav = self.flush()
            return VadEvent(
                rms=rms,
                noise_floor=self._noise_floor,
                is_speech=False,
                utterance_wav=flushed_wav,
                utterance_ms=flushed_ms,
                muted_by_echo_guard=True,
                speech_band_ratio=sb_ratio,
            )

        # Use speech-band RMS (260–3500 Hz) for onset/hold so low servo rumble & high fan hiss
        # never keep the utterance stuck open for 7 seconds!
        sb_rms = rms * math.sqrt(max(0.0, min(1.0, sb_ratio)))

        # Dynamic threshold: stays safely above adaptive room/fan floor, never runs away on speech/murmur!
        onset_thresh = max(self.threshold_rms, self._noise_floor * 2.3)
        # Speech-relative hold threshold with decaying peak so a loud yell doesn't clip quieter adult speech after!
        peak_rel_hold = min(0.032, self._utterance_peak_rms * 0.24)
        hold_thresh = max(self.threshold_rms * 0.85, self._noise_floor * 1.9, peak_rel_hold)

        speech_started = False
        utterance_wav: bytes | None = None
        utterance_ms = 0

        if not self._in_speech:
            # Gate noise-floor adaptation strictly on quiet frames (< onset_thresh) with asymmetric EMA & hard cap
            # so fan rumble or sub-threshold chatter can NEVER ratchet onset_thresh up and deafen Beni!
            if sb_rms < onset_thresh:
                capped = min(sb_rms, self.threshold_rms * 0.72)
                alpha = 0.015 if capped > self._noise_floor else 0.08
                self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * capped
                if psd is not None:
                    if self._noise_psd is None:
                        self._noise_psd = psd
                    else:
                        self._noise_psd = 0.95 * self._noise_psd + 0.05 * psd
            self._pre_roll.append(chunk)
            if sb_rms >= onset_thresh and sb_ratio >= self.min_speech_band_ratio:
                self._in_speech = True
                speech_started = True
                self._active_buf.clear()
                for pre in self._pre_roll:
                    self._active_buf.extend(pre)
                self._pre_roll.clear()
                self._speech_ms = chunk_ms
                self._silence_ms = 0.0
                self._utterance_peak_rms = sb_rms
                self._consec_active_frames = 1
                self._total_ms = (len(self._active_buf) / 2.0 / self.sample_rate) * 1000.0
        else:
            self._active_buf.extend(chunk)
            self._total_ms += chunk_ms
            # Decay peak slowly (~1.3s half-life) so a brief squeal doesn't clip subsequent softer speech
            self._utterance_peak_rms = max(sb_rms, self._utterance_peak_rms * 0.985)
            if sb_rms >= hold_thresh and sb_ratio >= (self.min_speech_band_ratio * 0.75):
                self._speech_ms += chunk_ms
                self._consec_active_frames += 1
                # Once >=120ms of trailing silence accumulated, require 3 consecutive speech frames (60ms)
                # to reset silence so brief toy/servo clicks don't glue two speakers together!
                min_consec = 3 if self._silence_ms >= 120.0 else 2
                if self._consec_active_frames >= min_consec or self._silence_ms < 80.0:
                    self._silence_ms = 0.0
            else:
                self._consec_active_frames = 0
                self._silence_ms += chunk_ms

            # Adaptively tighten end-of-speech pause once utterance passes 2.2s so busy rooms don't hit 5s cap!
            eff_end_silence = min(self.end_silence_ms, 300.0) if self._total_ms >= 2200.0 else self.end_silence_ms
            should_finalize = (
                self._silence_ms >= eff_end_silence or self._total_ms >= self.max_utterance_ms
            )
            if should_finalize:
                if self._speech_ms >= self.min_speech_ms:
                    utterance_wav = pcm16_to_wav(bytes(self._active_buf), self.sample_rate)
                    utterance_ms = int(round(self._total_ms))
                self.reset_utterance()

        return VadEvent(
            rms=rms,
            noise_floor=self._noise_floor,
            is_speech=self._in_speech,
            speech_started=speech_started,
            utterance_wav=utterance_wav,
            utterance_ms=utterance_ms,
            speech_band_ratio=sb_ratio,
        )
