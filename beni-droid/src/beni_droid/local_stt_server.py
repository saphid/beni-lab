"""Ultra-fast local-LAN OpenAI-compatible STT server for Beni Droid (Apple Silicon MLX).

Runs on your Apple Silicon Mac (e.g. an M-series MacBook Pro), bound to 0.0.0.0:8486, and serves:
  - GET  /health
  - POST /v1/audio/transcriptions  (OpenAI-compatible multipart form)

Pre-loads `mlx-community/parakeet-tdt-0.6b-v2` into Metal RAM with a startup warmup
so steady-state LAN transcription takes ~90-120 ms with zero cloud/internet calls and
zero rate limits. Also supports `mlx_whisper` if a whisper model is requested.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger("beni_droid.local_stt_server")

# Ensure Homebrew ffmpeg is always on PATH even under minimal macOS LaunchAgent environments
for _extra_bin in (os.path.expanduser("~/.homebrew/bin"), "/opt/homebrew/bin", "/usr/local/bin"):
    if os.path.isdir(_extra_bin) and _extra_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{_extra_bin}{os.pathsep}{os.environ.get('PATH', '')}"

DEFAULT_PARAKEET_MODEL = os.environ.get("BENI_LOCAL_STT_MODEL", "mlx-community/parakeet-tdt-0.6b-v2")
DEFAULT_WHISPER_MODEL = os.environ.get("BENI_LOCAL_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
DEFAULT_VLM_MODEL = os.environ.get("BENI_LOCAL_VLM_MODEL", "mlx-community/gemma-4-e2b-it-4bit")


class VisionAnalyzeBody(BaseModel):
    prompt: str
    image_b64: str
    ref_image_b64: str | None = None
    max_tokens: int = 650
    temperature: float = 0.1


def _silent_wav_bytes(duration_s: float = 0.35, sample_rate: int = 16_000) -> bytes:
    import io

    n = int(duration_s * sample_rate)
    pcm = np.zeros(n, dtype="<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class LocalSttEngine:
    def __init__(
        self,
        *,
        parakeet_model: str = DEFAULT_PARAKEET_MODEL,
        whisper_model: str = DEFAULT_WHISPER_MODEL,
        vlm_model: str = DEFAULT_VLM_MODEL,
    ) -> None:
        self.parakeet_model_id = parakeet_model
        self.whisper_model_id = whisper_model
        self.vlm_model_id = vlm_model
        self._lock = threading.Lock()
        self._parakeet: Any = None
        self._vlm_model: Any = None
        self._vlm_processor: Any = None
        self._vlm_config: Any = None
        self._loaded_at: float = 0.0
        self._vlm_loaded_at: float = 0.0
        self._requests_served: int = 0
        self._vlm_requests_served: int = 0
        self._last_ms: float = 0.0
        self._last_vlm_ms: float = 0.0

    def warmup(self) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            if self._parakeet is None:
                from parakeet_mlx import from_pretrained

                self._parakeet = from_pretrained(self.parakeet_model_id)
                self._loaded_at = time.time()
            # Run a tiny silent warmup pass so MLX Metal kernels are JIT-compiled before real audio arrives
            wav = _silent_wav_bytes(0.35)
            self._run_parakeet_locked(wav)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.info("Local MLX Parakeet warmed up (%s) in %.1f ms", self.parakeet_model_id, ms)
            return {"model": self.parakeet_model_id, "warmup_ms": ms}

    def _run_parakeet_locked(self, wav_bytes: bytes) -> tuple[str, float]:
        if self._parakeet is None:
            from parakeet_mlx import from_pretrained

            self._parakeet = from_pretrained(self.parakeet_model_id)
            self._loaded_at = time.time()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            tmp_path = tf.name
        t0 = time.perf_counter()
        try:
            res = self._parakeet.transcribe(tmp_path)
            text = str(getattr(res, "text", res) or "").strip()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        ms = (time.perf_counter() - t0) * 1000.0
        return text, ms

    def _run_whisper_locked(self, wav_bytes: bytes, model_id: str, prompt: str = "") -> tuple[str, float, float | None]:
        import mlx_whisper

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            tmp_path = tf.name
        t0 = time.perf_counter()
        try:
            out = mlx_whisper.transcribe(
                tmp_path,
                path_or_hf_repo=model_id,
                language="en",
                condition_on_previous_text=False,
                initial_prompt=prompt or "Beni",
                verbose=False,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        ms = (time.perf_counter() - t0) * 1000.0
        text = str(out.get("text", "")).strip()
        segs = out.get("segments") or []
        no_speech = None
        if segs and isinstance(segs, list):
            vals = [float(s["no_speech_prob"]) for s in segs if isinstance(s, dict) and "no_speech_prob" in s]
            if vals:
                no_speech = sum(vals) / len(vals)
        return text, ms, no_speech

    def transcribe_sync(
        self,
        wav_bytes: bytes,
        *,
        model: str = "parakeet",
        prompt: str = "",
    ) -> dict[str, Any]:
        req_model = (model or "parakeet").strip().lower()
        with self._lock:
            if "whisper" in req_model:
                mid = (
                    self.whisper_model_id
                    if req_model in ("whisper", "whisper-large-v3-turbo", "whisper-large-v3", "mlx-whisper")
                    else model
                )
                text, ms, no_speech = self._run_whisper_locked(wav_bytes, mid, prompt=prompt)
                used_model = Path(mid).name
                segs = [{"no_speech_prob": no_speech}] if no_speech is not None else []
            else:
                text, ms = self._run_parakeet_locked(wav_bytes)
                used_model = Path(self.parakeet_model_id).name
                segs = []
            self._requests_served += 1
            self._last_ms = round(ms, 1)
            return {
                "text": text,
                "model": used_model,
                "language": "en",
                "elapsed_ms": round(ms, 1),
                "segments": segs,
            }

    def _ensure_vlm_locked(self) -> None:
        if self._vlm_model is not None:
            return
        import mlx_vlm
        from mlx_vlm.utils import load_config

        t0 = time.perf_counter()
        self._vlm_model, self._vlm_processor = mlx_vlm.load(self.vlm_model_id)
        self._vlm_config = load_config(self.vlm_model_id)
        self._vlm_loaded_at = time.time()
        logger.info("Local MLX VLM loaded (%s) in %.1f ms", self.vlm_model_id, (time.perf_counter() - t0) * 1000.0)

    def analyze_vision_sync(
        self,
        *,
        prompt: str,
        image_bytes: bytes,
        ref_image_bytes: bytes | None = None,
        max_tokens: int = 650,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        tmp_paths: list[str] = []
        try:
            if ref_image_bytes:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf_ref:
                    tf_ref.write(ref_image_bytes)
                    tmp_paths.append(tf_ref.name)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf_img:
                tf_img.write(image_bytes)
                tmp_paths.append(tf_img.name)

            with self._lock:
                self._ensure_vlm_locked()
                t0 = time.perf_counter()
                formatted = apply_chat_template(
                    self._vlm_processor,
                    self._vlm_config,
                    prompt,
                    num_images=len(tmp_paths),
                )
                out = mlx_vlm.generate(
                    self._vlm_model,
                    self._vlm_processor,
                    formatted,
                    image=tmp_paths,
                    max_tokens=max(64, min(1400, int(max_tokens))),
                    temp=max(0.0, min(1.0, float(temperature))),
                    verbose=False,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                text = str(getattr(out, "text", out) or "").strip()
                self._vlm_requests_served += 1
                self._last_vlm_ms = round(ms, 1)
                return {
                    "ok": True,
                    "text": text,
                    "model": Path(self.vlm_model_id).name,
                    "elapsed_ms": round(ms, 1),
                }
        finally:
            for p in tmp_paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": "mlx",
            "parakeet_loaded": self._parakeet is not None,
            "parakeet_model": self.parakeet_model_id,
            "whisper_model": self.whisper_model_id,
            "vlm_loaded": self._vlm_model is not None,
            "vlm_model": self.vlm_model_id,
            "requests_served": self._requests_served,
            "vlm_requests_served": self._vlm_requests_served,
            "last_ms": self._last_ms,
            "last_vlm_ms": self._last_vlm_ms,
            "loaded_at": self._loaded_at,
            "vlm_loaded_at": self._vlm_loaded_at,
        }


def create_stt_app(engine: LocalSttEngine | None = None, *, warmup_stt: bool = True) -> FastAPI:
    eng = engine or LocalSttEngine()
    app = FastAPI(title="Beni Local MLX STT + VLM", version="1.1.0")
    app.state.engine = eng

    @app.on_event("startup")
    async def _on_startup() -> None:
        if warmup_stt:
            await asyncio.to_thread(eng.warmup)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return eng.health()

    @app.post("/v1/audio/transcriptions")
    async def transcribe(
        file: UploadFile = File(...),
        model: str = Form("parakeet"),
        language: str = Form("en"),
        prompt: str = Form(""),
        response_format: str = Form("json"),
        temperature: str = Form("0"),
    ) -> dict[str, Any]:
        del language, response_format, temperature
        wav_bytes = await file.read()
        if not wav_bytes or len(wav_bytes) < 64:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        return await asyncio.to_thread(eng.transcribe_sync, wav_bytes, model=model, prompt=prompt)

    @app.post("/v1/vision/analyze")
    async def vision_analyze(body: VisionAnalyzeBody) -> dict[str, Any]:
        try:
            img_bytes = base64.b64decode(body.image_b64)
            ref_bytes = base64.b64decode(body.ref_image_b64) if body.ref_image_b64 else None
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
        if len(img_bytes) < 64:
            raise HTTPException(status_code=400, detail="Empty image payload")
        return await asyncio.to_thread(
            eng.analyze_vision_sync,
            prompt=body.prompt,
            image_bytes=img_bytes,
            ref_image_bytes=ref_bytes,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Beni Local MLX STT/VLM HTTP server")
    parser.add_argument("--host", default=os.environ.get("BENI_LOCAL_STT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BENI_LOCAL_STT_PORT", "8486")))
    parser.add_argument("--no-stt-warmup", action="store_true", help="Skip Parakeet warmup (for dedicated VLM worker)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_stt_app(warmup_stt=not args.no_stt_warmup), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
