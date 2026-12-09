"""Camera frames paired with the time they were made, for consumers that must not act on an old view (depth).

nebi_cockpit's `VideoStreamHub` keeps serving its last JPEG when the video freezes or a decoded frame fails to convert,
and its only clock (`last_frame_ts`) dates the last DECODE, not the JPEG it holds. `StampedVideoStreamHub` keeps
`latest_frame = (jpeg_bytes, made_mono)`, one tuple assigned at once, so a reader always gets bytes and their own
stamp. `made_mono` is `time.monotonic()` on the decode worker right after the JPEG encode of that very frame (the
robot-side capture and the network add a little more; nothing on this side can see that).

Depth consumers (`navigator._depth_stream`, `/api/depth/scan`) read the pair through `latest_camera_frame(link)` and
refuse a frame older than `DEPTH_MAX_FRAME_AGE_S` before any inference. They never fall back to `get_latest_jpeg()`,
which has no stamp.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from nebi_cockpit.video import VideoStreamHub

# A camera frame older than this (now minus its `made_mono`) is never sent for depth inference nor stamped into obstacle
# memory. The hub publishes >= 4 fps while video arrives (35 fps with a viewer), so a live stream stays well inside it.
DEPTH_MAX_FRAME_AGE_S = 1.0


class StampedVideoStreamHub(VideoStreamHub):
    """`VideoStreamHub` that also records when each published JPEG was made (`latest_frame`).

    Overrides two private methods of nebi_cockpit 0.3.0 (pinned exactly in pyproject.toml; the seam is checked by
    `tests/test_depth_frame_freshness_round5.py::test_nebi_cockpit_publish_seam_is_pinned`): its decode worker
    publishes with `self._call_on_loop(self._publish, gen, jpg, w, h)` right after the JPEG encode, and `_call_on_loop`
    either schedules `_publish` on the event loop or, with no loop, stores the frame directly. Both paths stamp here;
    `reset_decoder` clears the pair with the generation bump."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frame_lock = threading.Lock()  # no-loop publishes run on the worker; reset runs on the caller
        self.latest_frame: tuple[bytes, float] | None = None  # never the init placeholder

    @property
    def latest_jpeg_mono(self) -> float | None:
        frame = self.latest_frame
        return frame[1] if frame is not None else None

    def reset_decoder(self) -> None:
        with self._frame_lock:
            super().reset_decoder()
            self.latest_frame = None

    def _publish(self, gen: int, jpg: bytes, width: int, height: int) -> None:
        """Direct callers (no worker stamp): the frame is made now."""
        self._publish_made(time.monotonic(), gen, jpg, width, height)

    def _publish_made(self, made: float, gen: int, jpg: bytes, width: int, height: int) -> None:
        """Runs on the loop thread, like nebi's `_publish` (same generation check, then nebi's fan-out)."""
        if gen != self._generation:
            return
        self.latest_frame = (jpg, made)
        super()._publish(gen, jpg, width, height)

    def _call_on_loop(self, fn: Callable[..., None], *args: Any) -> None:
        if fn != self._publish:
            super()._call_on_loop(fn, *args)
            return
        made = time.monotonic()  # decode worker, right after this frame's JPEG encode
        gen, jpg, width, height = args
        loop = self._loop
        if loop is None or loop.is_closed():
            # No loop (synchronous use): keep the frame, no async fan-out (as nebi does), atomically with a reset.
            with self._frame_lock:
                if gen == self._generation:
                    self.latest_jpeg, self.latest_width, self.latest_height = jpg, width, height
                    self.latest_frame = (jpg, made)
            return
        with contextlib.suppress(RuntimeError):  # loop closed between the check and the call
            loop.call_soon_threadsafe(self._publish_made, made, gen, jpg, width, height)


def latest_camera_frame(link: Any) -> tuple[bytes, float] | tuple[None, None]:
    """`link.get_latest_frame()` validated: non-empty JPEG bytes and a finite monotonic stamp, else (None, None).
    A link without `get_latest_frame` has no dated frame. Never raises."""
    fn = getattr(link, "get_latest_frame", None)
    if fn is None:
        return None, None
    try:
        jpg, made = fn()
        made_f = float(made)
    except Exception:
        return None, None
    if not isinstance(jpg, bytes) or not jpg or not math.isfinite(made_f):
        return None, None
    return jpg, made_f  # the very object: callers de-duplicate frames by identity


def frame_age_s(made_mono: float, now: float | None = None) -> float:
    """Seconds since the frame was made (never negative)."""
    return max(0.0, (time.monotonic() if now is None else now) - float(made_mono))


def is_fresh_frame(made_mono: float | None, now: float | None = None, max_age_s: float = DEPTH_MAX_FRAME_AGE_S) -> bool:
    if made_mono is None:
        return False
    return frame_age_s(made_mono, now) <= max_age_s
