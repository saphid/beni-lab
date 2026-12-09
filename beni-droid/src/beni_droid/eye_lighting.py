"""Eye LED brightness controller with automatic room-light adaptation from Beni's FPV camera.

On physical Beni (LZ110), `nebi`'s `LedController.play_expression` and `set_color` both
support `brightness` in `[0.0, 1.0]`, and when a finite expression finishes, the firmware
reverts to its bright default eyes unless we re-assert a dimmed idle color hold.
This controller:
  1. Continuously estimates room light level (0..255 trimmed mean luma) from FPV frames.
  2. Smoothly maps ambient light to comfortable eye brightness (auto mode) or obeys
     explicit manual brightness (0% = off .. 100% = full).
  3. Wraps all eye expressions and color pulses so every LED call respects brightness,
     and holds a solid vivid droid BLUE idle color continuously (zero white flicker!).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import time
from typing import Any

import numpy as np
from PIL import Image

from beni_droid.config import DroidConfig

logger = logging.getLogger(__name__)

# Matches nebi.domains.led actual LOOP_SECONDS (1.44s per loop; re-assert slightly before 1.44s to prevent flash!)
_EXPRESSION_LOOP_S = 1.40

# Vivid unmistakable droid BLUE idle eye color (R=0, G=64, B=255, W=0 — zero white LED!)
# Visually distinguishes `beni-droid` from Beni's default white firmware eyes at a glance.
_IDLE_RGBW = (0, 64, 255, 0)

# Physical SoftAP anti-flicker refresh interval (25 Hz, matching firmware's LED_FRAME_INTERVAL_S = 0.04s).
# Runs as the SINGLE authoritative LED pump on physical Beni (nebi's slower 5 Hz _hold_solid_led task is
# stopped so the two loops NEVER fight over stale pixels or drop frames across UDP jitter -> zero white flicker!).
_PHYSICAL_FAST_HOLD_S = 0.040

# Gapless RGBW color pulses for expressions on physical Beni (W=0 ALWAYS -> zero white LED flash!).
# Switching LedController to mode="expression" calls _stop_locked() and pauses 15 Hz color hold,
# which lets firmware briefly flash bright white between transitions. In-place color swaps eliminate it 100%.
_LISTENING_RGBW = (0, 240, 210, 0)  # Bright Aqua-Cyan: wake word heard, actively listening!
_YES_RGBW = (0, 255, 95, 0)         # Bright Emerald Green: YES, command accepted & doing it!
_NO_RGBW = (255, 40, 10, 0)         # Warm Red-Orange: NO, blocked / refused / didn't understand!

_PHYSICAL_EXPR_RGBW: dict[str, tuple[int, int, int, int]] = {
    "listening": _LISTENING_RGBW,
    "yes": _YES_RGBW,
    "affirmative": _YES_RGBW,
    "happy": _YES_RGBW,
    "excited": _YES_RGBW,
    "heart": _YES_RGBW,
    "music_pulse": _YES_RGBW,
    "cool": (0, 160, 255, 0),
    "curious": _LISTENING_RGBW,
    "wink": _LISTENING_RGBW,
    "no": _NO_RGBW,
    "negative": _NO_RGBW,
    "angry": _NO_RGBW,
    "scared": _NO_RGBW,
    "dizzy": (255, 120, 0, 0),
    "sleepy": (35, 40, 175, 0),
}


def _pack_rgbw_pixels(r: int, g: int, b: int, w: int, brightness: float) -> list[int]:
    k = max(0.0, min(1.0, float(brightness)))
    rr = round(max(0, min(255, int(r))) * k)
    gg = round(max(0, min(255, int(g))) * k)
    bb = round(max(0, min(255, int(b))) * k)
    ww = round(max(0, min(255, int(w))) * k)
    px = ((rr & 0xFF) << 24) | ((gg & 0xFF) << 16) | ((bb & 0xFF) << 8) | (ww & 0xFF)
    return [px] * 14


def measure_room_luma(jpeg_bytes: bytes) -> float | None:
    """Return robust trimmed mean luminance (0..255) from a JPEG camera frame."""
    if not jpeg_bytes:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            gray = img.convert("L").resize((96, 72), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32).ravel()
    except Exception:
        return None
    if arr.size < 16:
        return None
    # Trim extreme 10% highlights (lamps/windows) and shadows (furniture crevices)
    lo, hi = np.percentile(arr, [10, 90])
    mid = arr[(arr >= lo) & (arr <= hi)]
    return float(np.mean(mid)) if mid.size else float(np.mean(arr))


def luma_to_eye_brightness(luma: float) -> float:
    """Map room luminance (0..255) to comfortable eye LED brightness (0.10..0.95)."""
    x = max(0.0, min(255.0, float(luma)))
    # Piecewise linear curve tuned for living-room lighting:
    # dark (<=20) -> 0.10, dim (65) -> 0.28, normal (120) -> 0.55, bright (>=195) -> 0.95
    knots_x = (0.0, 20.0, 65.0, 120.0, 195.0, 255.0)
    knots_y = (0.10, 0.10, 0.28, 0.55, 0.95, 0.95)
    return round(float(np.interp(x, knots_x, knots_y)), 3)


def luma_label(luma: float | None) -> str:
    if luma is None:
        return "unknown"
    if luma < 35.0:
        return "dark"
    if luma < 80.0:
        return "dim"
    if luma < 155.0:
        return "normal"
    return "bright"


class EyeLightingController:
    """Manages Beni's 14 RGBW eye LEDs with manual + automatic room-light brightness."""

    def __init__(self, link: Any, config: DroidConfig) -> None:
        self.link = link
        self.config = config
        self._ema_luma: float | None = None
        self._auto_brightness: float = float(config.eye_brightness)
        self._last_applied_brightness: float | None = None
        self._last_sample_ts: float = 0.0
        self._last_idle_assert_ts: float = 0.0
        self._idle_restore_task: asyncio.Task[None] | None = None
        self._fast_hold_task: asyncio.Task[None] | None = None
        self._fast_hold_pixels: list[int] | None = None
        self._active_expr_until: float = 0.0
        self._continuous_expr: str | None = None

    @property
    def effective_brightness(self) -> float:
        if self.config.auto_eye_brightness and self._ema_luma is not None:
            return max(0.0, min(1.0, self._auto_brightness))
        return max(0.0, min(1.0, float(self.config.eye_brightness)))

    def status(self) -> dict[str, Any]:
        r, g, b, _w = _IDLE_RGBW
        fast_active = bool(self._fast_hold_task is not None and not self._fast_hold_task.done())
        return {
            "auto_enabled": bool(self.config.auto_eye_brightness),
            "manual_brightness": round(float(self.config.eye_brightness), 3),
            "effective_brightness": round(self.effective_brightness, 3),
            "room_luma": round(self._ema_luma, 1) if self._ema_luma is not None else None,
            "room_light": luma_label(self._ema_luma),
            "auto_target_brightness": round(self._auto_brightness, 3),
            "idle_color": f"#{r:02x}{g:02x}{b:02x}",
            "fast_hold_active": fast_active,
            "fast_hold_hz": round(1.0 / _PHYSICAL_FAST_HOLD_S, 1) if fast_active else 0.0,
        }

    def update_from_frame(self, jpeg_bytes: bytes | None) -> float | None:
        """Update ambient room light EMA from an FPV JPEG frame."""
        if not jpeg_bytes:
            return self._ema_luma
        luma = measure_room_luma(jpeg_bytes)
        if luma is None:
            return self._ema_luma
        if self._ema_luma is None:
            self._ema_luma = luma
        else:
            self._ema_luma = 0.75 * self._ema_luma + 0.25 * luma
        self._auto_brightness = luma_to_eye_brightness(self._ema_luma)
        return self._ema_luma

    def _can_drive_eyes(self) -> bool:
        return bool(
            self.link is not None
            and self.link.connected
            and self.link.client is not None
            and getattr(self.link.client, "eyes", None) is not None
            and not getattr(self.link, "direct_ucp_plaintext", False)
        )

    def _cancel_restore(self) -> None:
        if self._idle_restore_task is not None and not self._idle_restore_task.done():
            self._idle_restore_task.cancel()
        self._idle_restore_task = None

    def _schedule_idle_restore(self, delay_s: float) -> None:
        self._cancel_restore()

        async def _restore() -> None:
            try:
                await asyncio.sleep(max(0.1, delay_s))
                await self.apply_idle_hold(force=True)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("Idle eye brightness restore skipped: %s", exc)

        with contextlib.suppress(RuntimeError):
            self._idle_restore_task = asyncio.create_task(_restore(), name="eye-idle-restore")

    def _stop_fast_hold(self) -> None:
        if self._fast_hold_task is not None and not self._fast_hold_task.done():
            self._fast_hold_task.cancel()
        self._fast_hold_task = None
        self._fast_hold_pixels = None

    def _supports_fast_hold(self, client: Any) -> bool:
        return bool(
            getattr(self.link, "is_physical", False)
            and hasattr(client, "eyes")
            and callable(getattr(client.eyes, "_publish_led_pixels", None))
        )

    def _ensure_fast_hold(self, pixels: list[int], client: Any | None = None) -> None:
        """Keep a single gapless 25 Hz LED refresh loop on physical Beni so firmware NEVER grabs white eyes back."""
        self._fast_hold_pixels = list(pixels)
        if self._fast_hold_task is None or self._fast_hold_task.done():
            async def _loop() -> None:
                try:
                    while True:
                        await asyncio.sleep(_PHYSICAL_FAST_HOLD_S)
                        if not self._can_drive_eyes():
                            continue
                        cur_client = self.link.client
                        if cur_client is None or self._fast_hold_pixels is None:
                            continue
                        # If nebi spawned a separate 5 Hz _hold_solid_led task, cancel it and keep OUR 25 Hz task
                        # registered as `client.eyes._led_task` so eyes_status() stays accurate with zero loop fighting!
                        nebi_task = getattr(cur_client.eyes, "_led_task", None)
                        if nebi_task is not None and nebi_task is not self._fast_hold_task and not nebi_task.done():
                            nebi_task.cancel()
                        if hasattr(cur_client.eyes, "_led_task"):
                            cur_client.eyes._led_task = self._fast_hold_task
                        with contextlib.suppress(Exception):
                            cur_client.eyes._publish_led_pixels(self._fast_hold_pixels)
                except asyncio.CancelledError:
                    pass

            with contextlib.suppress(RuntimeError):
                self._fast_hold_task = asyncio.create_task(_loop(), name="eye-fast-hold")

        target_client = client if client is not None else (self.link.client if self.link is not None else None)
        if target_client is not None and hasattr(target_client, "eyes") and hasattr(target_client.eyes, "_led_task"):
            prev_task = getattr(target_client.eyes, "_led_task", None)
            if prev_task is not None and prev_task is not self._fast_hold_task and not prev_task.done():
                prev_task.cancel()
            target_client.eyes._led_task = self._fast_hold_task

    def _update_physical_color_inplace(
        self, client: Any, r: int, g: int, b: int, w: int, brightness: float
    ) -> None:
        """Swap the live 25 Hz LED pixels atomically with ZERO stop/start gap and ZERO competing nebi 5 Hz loop."""
        pixels = _pack_rgbw_pixels(r, g, b, w, brightness)
        if hasattr(client.eyes, "_led_state"):
            client.eyes._led_state = {
                "mode": "color",
                "color": f"#{r:02x}{g:02x}{b:02x}",
                "rgbw": [int(r), int(g), int(b), int(w)],
                "brightness": float(brightness),
                "hold_sec": None,
            }
        if hasattr(client.eyes, "_led_until"):
            client.eyes._led_until = None
        self._ensure_fast_hold(pixels, client=client)
        with contextlib.suppress(Exception):
            client.eyes._publish_led_pixels(pixels)

    async def restore_idle(self) -> bool:
        """Cancel any active/continuous expression and immediately restore steady droid BLUE eyes."""
        self._cancel_restore()
        self._continuous_expr = None
        self._active_expr_until = 0.0
        return await self.apply_idle_hold(force=True)

    async def show_listening(self, *, hold_sec: float = 14.0) -> bool:
        """Hold unmistakable Aqua-Cyan eyes (`W=0`) while armed & waiting for the user's command."""
        return await self.set_color(*_LISTENING_RGBW, hold_sec=max(1.5, float(hold_sec)))

    async def show_confirm_yes(self, *, hold_sec: float = 1.2) -> bool:
        """Pulse bright Emerald Green eyes (`W=0`) to signal YES — command accepted & executing!"""
        return await self.set_color(*_YES_RGBW, hold_sec=max(0.5, float(hold_sec)))

    async def show_reject_no(self, *, hold_sec: float = 1.4) -> bool:
        """Pulse bright Red-Orange eyes (`W=0`) to signal NO — blocked, refused, or not understood!"""
        return await self.set_color(*_NO_RGBW, hold_sec=max(0.6, float(hold_sec)))

    async def apply_idle_hold(self, *, force: bool = False) -> bool:
        """Hold Beni's idle eyes solid vivid BLUE at current effective brightness (zero white flicker!)."""
        if not self._can_drive_eyes():
            return False
        self._continuous_expr = None
        eff = self.effective_brightness
        client = self.link.client
        assert client is not None
        # Check if LedController is ALREADY holding solid color forever (`until_release=True`).
        # Avoid calling set_color() redundantly: stopping & restarting the LED task creates a white-flash gap!
        cur_st = client.eyes.eyes_status() if hasattr(client.eyes, "eyes_status") else {}
        r, g, b, w = _IDLE_RGBW
        want_hex = f"#{r:02x}{g:02x}{b:02x}"
        fast_hold_active = self._fast_hold_task is not None and not self._fast_hold_task.done()
        already_holding_any_color = fast_hold_active or (
            cur_st.get("mode") == "color" and cur_st.get("until_release") is True
        )
        cur_color = (
            getattr(client.eyes, "_led_state", {}).get("color")
            if isinstance(getattr(client.eyes, "_led_state", None), dict)
            else cur_st.get("color")
        )
        already_holding_blue = already_holding_any_color and (
            (eff <= 0.01 and cur_color == "#000000")
            or (eff > 0.01 and cur_color == want_hex)
        )
        if not force and already_holding_blue and self._last_applied_brightness is not None:
            if abs(eff - self._last_applied_brightness) < 0.06:
                return False

        try:
            target_rgbw = (0, 0, 0, 0) if eff <= 0.01 else _IDLE_RGBW
            target_eff = 0.0 if eff <= 0.01 else eff
            if self._supports_fast_hold(client):
                # Single authoritative 25 Hz physical LED pump: zero stop/start gap, zero competing 5 Hz loop!
                self._update_physical_color_inplace(client, *target_rgbw, target_eff)
            else:
                await client.eyes.set_color(*target_rgbw, hold_sec=None, brightness=target_eff)
            self._last_applied_brightness = eff
            self._last_idle_assert_ts = time.monotonic()
            return True
        except Exception as exc:
            logger.debug("apply_idle_hold failed: %s", exc)
            return False

    async def play_expression(self, name: str, *, loops: int = 1) -> bool:
        """Play an eye expression at current effective brightness without ever flashing white."""
        if not self._can_drive_eyes():
            return False
        eff = self.effective_brightness
        client = self.link.client
        assert client is not None
        if eff <= 0.01:
            await self.apply_idle_hold(force=True)
            return True
        # On physical Beni, NEVER call client.eyes.play_expression(): nebi's _stop_locked() + finite
        # animation loop creates gaps where firmware flashes bright white! Use gapless in-place W=0 pulses.
        if self._supports_fast_hold(client):
            rgbw = _PHYSICAL_EXPR_RGBW.get(str(name or "").strip().lower(), _IDLE_RGBW)
            hold = None if loops <= 0 else max(0.35, min(3.0, loops * 1.15))
            return await self.set_color(*rgbw, hold_sec=hold)
        try:
            self._cancel_restore()
            await client.eyes.play_expression(name, loops=loops, brightness=eff)
            self._last_applied_brightness = eff
            if loops > 0:
                self._continuous_expr = None
                # Re-assert vivid blue BEFORE firmware's 1.44s expression loop ends (zero gap = zero white flash!)
                dur = max(0.25, loops * 1.40 - 0.16)
                self._active_expr_until = time.monotonic() + dur
                self._schedule_idle_restore(dur)
            else:
                # Let LedController(loops=0) loop smoothly at 25 Hz without 1.24s stop/start races!
                self._continuous_expr = name
                self._active_expr_until = float("inf")
            return True
        except Exception as exc:
            logger.debug("play_expression(%s) failed: %s", name, exc)
            return False

    async def set_color(
        self, r: int, g: int, b: int, w: int = 0, *, hold_sec: float | None = 2.5
    ) -> bool:
        """Set a solid/pulsed eye color gaplessly (`hold_sec=None` on wire + internal restore timer = zero white flash!)."""
        if not self._can_drive_eyes():
            return False
        eff = self.effective_brightness
        client = self.link.client
        assert client is not None
        if eff <= 0.01:
            await self.apply_idle_hold(force=True)
            return True
        try:
            self._cancel_restore()
            self._continuous_expr = None
            if self._supports_fast_hold(client):
                self._update_physical_color_inplace(client, r, g, b, w, eff)
            else:
                await client.eyes.set_color(r, g, b, w, hold_sec=None, brightness=eff)
            self._last_applied_brightness = eff
            if hold_sec is not None and hold_sec > 0:
                self._active_expr_until = time.monotonic() + hold_sec
                self._schedule_idle_restore(hold_sec)
            return True
        except Exception as exc:
            logger.debug("set_color failed: %s", exc)
            return False

    async def set_manual_brightness(self, brightness: float, *, disable_auto: bool = True) -> dict[str, Any]:
        """Set manual eye brightness (0.0..1.0) and apply immediately."""
        self.config.eye_brightness = round(max(0.0, min(1.0, float(brightness))), 2)
        if disable_auto:
            self.config.auto_eye_brightness = False
        await self.apply_idle_hold(force=True)
        return self.status()

    async def set_auto(self, enabled: bool) -> dict[str, Any]:
        """Enable/disable automatic room-light eye brightness adaptation."""
        self.config.auto_eye_brightness = bool(enabled)
        if enabled and hasattr(self.link, "get_latest_jpeg"):
            self.update_from_frame(self.link.get_latest_jpeg())
        await self.apply_idle_hold(force=True)
        return self.status()

    async def tick(self) -> dict[str, Any] | None:
        """Periodic ~2.5s tick: measure room light and smoothly update idle/continuous eye brightness."""
        now = time.monotonic()
        if now - self._last_sample_ts < 2.2:
            return None
        self._last_sample_ts = now

        if hasattr(self.link, "get_latest_jpeg"):
            jpg = self.link.get_latest_jpeg()
            if jpg:
                luma = await asyncio.to_thread(measure_room_luma, jpg)
                if luma is not None:
                    self._ema_luma = luma if self._ema_luma is None else (0.75 * self._ema_luma + 0.25 * luma)
                    self._auto_brightness = luma_to_eye_brightness(self._ema_luma)

        if self._continuous_expr is not None:
            # Refresh continuous expression ONLY if effective brightness shifted meaningfully
            eff = self.effective_brightness
            if self._last_applied_brightness is None or abs(eff - self._last_applied_brightness) >= 0.06:
                await self.play_expression(self._continuous_expr, loops=0)
        elif now >= self._active_expr_until:
            await self.apply_idle_hold(force=False)
        return self.status()

    def close(self) -> None:
        self._cancel_restore()
        self._stop_fast_hold()
