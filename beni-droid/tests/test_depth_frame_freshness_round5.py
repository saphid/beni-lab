"""Depth acts only on a camera frame it can date: final review findings R1-R2 (round 5).

R1  A new navigation leg treated a frozen cached JPEG as fresh: `_depth_stream` started with no de-dup identity and
    took `cap_ts` when it READ the cache. One 30 s old JPEG + a valid contract-1 open-floor reply: 48 of 65 control
    steps asked for forward motion (peak 0.558 m/s).
R2  `/api/depth/scan` dated the hub's last DECODE (`VideoStreamHub.last_frame_ts`), not the JPEG it scanned. A decoded
    frame whose `to_image()` raises advances `last_frame_ts` but keeps the old JPEG: the route returned ok and stamped
    the old view's free rays into obstacle memory.

Fix: `camera_frame.StampedVideoStreamHub` pairs every published JPEG with the monotonic time it was made;
`DroidRobotLink.get_latest_frame()` returns that pair, and both depth consumers refuse a frame older than
`DEPTH_MAX_FRAME_AGE_S` before any inference, then scan exactly those bytes.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import inspect
import io
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest
from nebi_cockpit.video import VideoStreamHub
from PIL import Image

from beni_droid import navigator as navigator_mod
from beni_droid.camera_frame import DEPTH_MAX_FRAME_AGE_S, StampedVideoStreamHub, latest_camera_frame
from beni_droid.local_planner import DepthTraversabilitySnapshot
from beni_droid.robot_link import DroidRobotLink
from tests.test_depth_contract import _full_reply
from tests.test_depth_fail_closed_round2 import _Core, _Memory
from tests.test_stance_height_sync import _executor, _ticks

OLD_S = 30.0  # the reviewer's cached frame age


def _jpeg(shade: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (shade, shade, shade)).save(buf, format="JPEG")
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ nebi_cockpit seam


def test_nebi_cockpit_publish_seam_is_pinned() -> None:
    """We override two private methods of nebi_cockpit's `VideoStreamHub`. Fail loudly if their role changes."""
    assert importlib.metadata.version("nebi-cockpit") == "0.3.0"
    assert list(inspect.signature(VideoStreamHub._publish).parameters) == ["self", "gen", "jpg", "width", "height"]
    assert list(inspect.signature(VideoStreamHub._call_on_loop).parameters) == ["self", "fn", "args"]
    decode = inspect.getsource(VideoStreamHub._decode_one)
    # The worker publishes every JPEG through `_call_on_loop(self._publish, ...)` right after encoding it ...
    assert "self._call_on_loop(self._publish, gen, buf.getvalue(), img.size[0], img.size[1])" in decode
    assert decode.index("img.save(buf") < decode.index("self._call_on_loop(self._publish")
    assert decode.index("self.last_frame_ts = time.time()") < decode.index("img = vf.to_image()")  # R2's trap
    # ... and those are the only two places `latest_jpeg` takes a frame.
    src = inspect.getsource(VideoStreamHub)
    writers = sorted(ln.strip() for ln in src.splitlines() if ln.strip().startswith("self.latest_jpeg") and " = " in ln)
    assert writers == sorted([
        "self.latest_jpeg: bytes | None = None",  # __init__
        "self.latest_jpeg = buf.getvalue()",  # __init__ placeholder (never a camera frame)
        "self.latest_jpeg = None",  # reset_decoder
        "self.latest_jpeg = jpg",  # _publish
        "self.latest_jpeg, self.latest_width, self.latest_height = jpg, w, h  # type: ignore[assignment]",  # no loop
    ]), writers
    assert "if fn == self._publish:" in inspect.getsource(VideoStreamHub._call_on_loop)
    assert "self._generation += 1" in inspect.getsource(VideoStreamHub.reset_decoder)


# ------------------------------------------------------------------------------------------------ the stamped hub


def test_hub_starts_without_a_frame() -> None:
    hub = StampedVideoStreamHub()
    assert hub.latest_jpeg  # nebi's grey placeholder ...
    assert hub.latest_frame is None and hub.latest_jpeg_mono is None  # ... is never a dated camera frame


def test_hub_stamps_a_no_loop_publish() -> None:
    hub = StampedVideoStreamHub()
    jpg = _jpeg()
    before = time.monotonic()
    hub._call_on_loop(hub._publish, hub._generation, jpg, 32, 24)  # what the worker does with no event loop
    assert hub.latest_jpeg is jpg
    assert hub.latest_frame is not None and hub.latest_frame[0] is jpg
    assert before <= hub.latest_frame[1] <= time.monotonic()


def test_hub_stamps_a_loop_publish_at_encode_time_not_at_delivery() -> None:
    async def run() -> tuple[StampedVideoStreamHub, bytes, float, float]:
        hub = StampedVideoStreamHub()
        hub._loop = asyncio.get_running_loop()
        jpg = _jpeg()
        sent = time.monotonic()
        hub._call_on_loop(hub._publish, hub._generation, jpg, 32, 24)  # scheduled with call_soon_threadsafe
        assert hub.latest_frame is None  # not delivered yet
        await asyncio.sleep(0.05)
        return hub, jpg, sent, time.monotonic()

    hub, jpg, sent, after = asyncio.run(run())
    assert hub.latest_jpeg is jpg and hub.latest_frame is not None and hub.latest_frame[0] is jpg
    assert sent <= hub.latest_frame[1] < sent + 0.04 < after  # the worker's stamp, not the loop's delivery time


def test_hub_stamps_a_direct_publish() -> None:
    hub = StampedVideoStreamHub()
    jpg = _jpeg()
    before = time.monotonic()
    hub._publish(hub._generation, jpg, 32, 24)
    assert hub.latest_jpeg is jpg and hub.latest_frame is not None and hub.latest_frame[0] is jpg
    assert hub.latest_frame[1] >= before


def test_hub_reset_clears_the_pair_and_drops_old_generation_publishes() -> None:
    hub = StampedVideoStreamHub()
    old_gen = hub._generation
    hub._call_on_loop(hub._publish, old_gen, _jpeg(), 32, 24)
    assert hub.latest_frame is not None
    hub.reset_decoder()
    assert hub.latest_frame is None and hub.latest_jpeg is None
    # A frame the worker finished for the previous generation (robot switch / reconnect) never lands.
    hub._call_on_loop(hub._publish, old_gen, _jpeg(), 32, 24)
    hub._publish_made(time.monotonic(), old_gen, _jpeg(), 32, 24)
    assert hub.latest_frame is None and hub.latest_jpeg is None


class _Frame:
    def __init__(self, img: Image.Image | None) -> None:
        self._img = img

    def to_image(self) -> Image.Image:
        if self._img is None:
            raise ValueError("unsupported pixel format")
        return self._img


class _Decoder:
    def __init__(self) -> None:
        self.next: list[_Frame] = []

    def decode(self, _packet: Any) -> list[_Frame]:
        out, self.next = self.next, []
        return out


def _hub_with_decoder() -> tuple[StampedVideoStreamHub, _Decoder]:
    hub = StampedVideoStreamHub()
    dec = _Decoder()
    hub._decoder, hub._decoder_gen = dec, hub._generation  # type: ignore[assignment]
    return hub, dec


def _decode(hub: StampedVideoStreamHub, dec: _Decoder, frame: _Frame) -> None:
    """nebi's real `_decode_one` (worker side, no loop) on one access unit that decodes to `frame`."""
    dec.next = [frame]
    hub._decode_one(hub._generation, b"\x00\x00\x00\x01au", True)


def test_hub_stamps_through_nebis_real_decode_path() -> None:
    hub, dec = _hub_with_decoder()
    before = time.monotonic()
    _decode(hub, dec, _Frame(Image.new("RGB", (32, 24), (40, 40, 40))))
    assert hub.frames_decoded == 1 and hub.latest_frame is not None
    assert hub.latest_frame[0] is hub.latest_jpeg and hub.latest_frame[0][:2] == b"\xff\xd8"
    assert before <= hub.latest_frame[1] <= time.monotonic()


def _cache_old_jpeg_then_fail_to_convert() -> tuple[StampedVideoStreamHub, bytes]:
    """R2's setup: the hub holds a JPEG made OLD_S ago, then decodes a frame whose `to_image()` raises."""
    hub, dec = _hub_with_decoder()
    _decode(hub, dec, _Frame(Image.new("RGB", (32, 24), (40, 40, 40))))
    old_jpg = hub.latest_jpeg
    assert old_jpg is not None and hub.latest_frame is not None
    hub.latest_frame = (old_jpg, time.monotonic() - OLD_S)  # that frame was made OLD_S ago
    hub.last_frame_ts = time.time() - OLD_S
    with pytest.raises(ValueError):  # nebi's worker loop swallows this
        _decode(hub, dec, _Frame(None))
    return hub, old_jpg


def test_a_frame_that_fails_to_convert_does_not_refresh_the_stamp() -> None:
    hub, old_jpg = _cache_old_jpeg_then_fail_to_convert()
    assert hub.frames_decoded == 2 and time.time() - hub.last_frame_ts < 1.0  # what the old guard read: "fresh"
    assert hub.latest_jpeg is old_jpg  # but the JPEG is the old one
    assert hub.latest_frame is not None and hub.latest_frame[0] is old_jpg
    assert time.monotonic() - hub.latest_frame[1] >= OLD_S - 0.5  # and the pair says so


# ------------------------------------------------------------------------------------------------ DroidRobotLink


def _link_ns(hub: Any, simulator: Any = None) -> SimpleNamespace:
    ns = SimpleNamespace(video_hub=hub, simulator=simulator)
    ns.get_latest_jpeg = partial(DroidRobotLink.get_latest_jpeg, ns)
    ns.get_latest_frame = partial(DroidRobotLink.get_latest_frame, ns)
    return ns


def test_link_builds_a_stamped_hub_and_returns_its_pair() -> None:
    link = DroidRobotLink(simulator_only=True)
    assert isinstance(link.video_hub, StampedVideoStreamHub)
    assert link.get_latest_frame() == (None, None)
    jpg = _jpeg()
    link.video_hub._call_on_loop(link.video_hub._publish, link.video_hub._generation, jpg, 32, 24)
    got, made = link.get_latest_frame()
    assert got is jpg and made == link.video_hub.latest_frame[1]  # type: ignore[index]
    link.video_hub.reset_decoder()
    assert link.get_latest_frame() == (None, None)


def test_link_simulator_fallback_is_stamped_when_encoded() -> None:
    sim = SimpleNamespace(last_rgb_frame=Image.new("RGB", (32, 24), (10, 120, 10)))
    link = _link_ns(StampedVideoStreamHub(), simulator=sim)
    before = time.monotonic()
    jpg, made = link.get_latest_frame()
    assert isinstance(jpg, bytes) and jpg[:2] == b"\xff\xd8"
    assert made is not None and before <= made <= time.monotonic()
    jpg2, made2 = latest_camera_frame(link)  # re-encoded and re-stamped on every read
    assert jpg2 == jpg and made2 is not None and made2 >= made


@pytest.mark.parametrize(
    "reply",
    [(None, None), (b"", 1.0), (b"x", float("nan")), (b"x", float("inf")), (bytearray(b"x"), 1.0), "x", None],
    ids=["none", "empty", "nan", "inf", "bytearray", "not_a_pair", "not_a_tuple"],
)
def test_latest_camera_frame_rejects_undated_frames(reply: Any) -> None:
    assert latest_camera_frame(SimpleNamespace(get_latest_frame=lambda: reply)) == (None, None)
    assert latest_camera_frame(SimpleNamespace(get_latest_jpeg=lambda: b"x")) == (None, None)  # never the unstamped API


# ------------------------------------------------------------------------------------------------ R2 /api/depth/scan


def _route(tmp_path: Path, link: Any) -> tuple[Callable[[], Any], _Memory, list[httpx.Request]]:
    from fastapi import FastAPI

    from beni_droid.app import DroidRuntime
    from beni_droid.routes_nav import register_nav_and_media_routes

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_full_reply())

    memory = _Memory()
    link.connected = True
    link.telemetry_summary = lambda: {"pitch_deg": 0.0}
    runtime = SimpleNamespace(
        config=SimpleNamespace(prefer_local_vloc=True, local_vloc_urls=("http://vloc.test:8488",), api_token=""),
        link=link,
        world_model=SimpleNamespace(ekf=SimpleNamespace(initialized=True), pose_x_m=1.0, pose_y_m=2.0, pose_yaw_deg=30.0),
        executor=SimpleNamespace(motion_core=_Core(0.5, 0.5), active_cmd=(0.0, 0.0, 16 / 31), obstacle_memory=memory),
        _vloc_http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        _depth_backoff_until={},
        _last_depth_snap=None,
    )
    runtime.run_depth_traversability = lambda **kw: DroidRuntime.run_depth_traversability(runtime, **kw)  # type: ignore[arg-type]
    app = FastAPI()
    register_nav_and_media_routes(app, runtime, static_dir=tmp_path)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/depth/scan")

    async def call() -> dict[str, Any]:
        try:
            return await endpoint()
        finally:
            await runtime._vloc_http.aclose()

    return call, memory, seen


def test_reviewers_repro_r2_route_refuses_the_old_jpeg_after_a_failed_conversion(tmp_path: Path) -> None:
    hub, _old = _cache_old_jpeg_then_fail_to_convert()
    call, memory, seen = _route(tmp_path, _link_ns(hub))
    res = asyncio.run(call())
    assert res["ok"] is False and res["reason"] == "stale_video_frame", res
    assert res["frame_age_s"] >= OLD_S - 0.5 and res["max_frame_age_s"] == DEPTH_MAX_FRAME_AGE_S
    assert seen == []  # no inference on the old frame
    assert memory.stamped == []  # and nothing stamped at the current pose


def test_route_scans_a_fresh_hub_frame_with_exactly_its_bytes(tmp_path: Path) -> None:
    hub, dec = _hub_with_decoder()
    _decode(hub, dec, _Frame(Image.new("RGB", (32, 24), (40, 40, 40))))
    link = _link_ns(hub)
    jpg = hub.latest_jpeg
    call, memory, seen = _route(tmp_path, link)
    res = asyncio.run(call())
    assert res["ok"] is True, res
    assert len(seen) == 1 and seen[0].content == jpg
    assert len(memory.stamped) == 1
    assert memory.stamped[0][1]["now"] == hub.latest_frame[1]  # type: ignore[index]  # dated at the frame, not the call


def test_route_scans_a_simulator_frame(tmp_path: Path) -> None:
    sim = SimpleNamespace(last_rgb_frame=Image.new("RGB", (32, 24), (10, 120, 10)))
    call, memory, seen = _route(tmp_path, _link_ns(StampedVideoStreamHub(), simulator=sim))
    res = asyncio.run(call())
    assert res["ok"] is True, res
    assert len(seen) == 1 and seen[0].content[:2] == b"\xff\xd8" and len(memory.stamped) == 1


# ------------------------------------------------------------------------------------------------ R1 navigator loop


def _run_leg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame: Callable[[float], tuple[bytes, float]],
    *,
    run_s: float = 3.4,
) -> tuple[list[tuple[DepthTraversabilitySnapshot, Any]], list[bytes], list[Any]]:
    """The real `_navigate_to_xy` loop on a physical link (depth required). `frame(elapsed_s)` is what the link's
    `get_latest_frame()` returns; `on_depth_scan` answers a valid contract-1 open-floor reply to every request.
    Returns every control step's (held scan, output), the frames sent to inference and every memory stamp."""
    from beni_droid.world_model import RoomWorldModel

    ex = _executor(tmp_path)
    steps: list[tuple[DepthTraversabilitySnapshot, Any]] = []
    scanned: list[bytes] = []
    stamped: list[Any] = []
    real_step = navigator_mod.compute_nav_control_step

    def spy(**kw: Any) -> Any:
        out = real_step(**kw)
        steps.append((kw["latest_depth"], out))
        return out

    monkeypatch.setattr(navigator_mod, "compute_nav_control_step", spy)

    async def run() -> None:
        await _ticks()
        wm = RoomWorldModel(ex.config, scans_root=tmp_path / "no_scans")
        wm.apply_6dof_pnp_localization(
            {"localized": True, "room": "living room", "x_m": 0.5, "y_m": 0.5, "z_m": 0.24, "yaw_deg": 0.0,
             "inliers": 210, "reproj_err_px": 1.4, "confidence": 0.92},
            force_pose=True,
        )
        ex.world_model = wm
        real_stamp = ex.obstacle_memory.stamp_depth_frame

        def stamp(*a: Any, **kw: Any) -> Any:
            stamped.append((a, kw))
            return real_stamp(*a, **kw)

        ex.obstacle_memory.stamp_depth_frame = stamp  # type: ignore[method-assign]

        async def on_depth_scan(jpg: bytes, _pitch: float, _cam_h: float) -> Any:
            scanned.append(jpg)
            return _full_reply()

        t0 = time.monotonic()
        ex.link.get_latest_frame = lambda: frame(time.monotonic() - t0)
        ex.link.get_latest_jpeg = lambda: frame(time.monotonic() - t0)[0]  # the same bytes, undated (as the link)
        ex._on_depth_scan = on_depth_scan
        nav = asyncio.create_task(ex._navigate_to_xy(2.5, 0.5, label="Ahead", auto_stand=False))
        await asyncio.sleep(run_s)
        nav.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await nav

    asyncio.run(run())
    return steps, scanned, stamped


def test_reviewers_repro_r1_a_new_leg_never_drives_on_a_frozen_cached_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = _jpeg()
    made = time.monotonic() - OLD_S  # the hub's one cached JPEG, made 30 s ago; the video has been frozen since
    steps, scanned, stamped = _run_leg(tmp_path, monkeypatch, lambda _t: (cached, made))
    assert len(steps) >= 30, len(steps)
    assert scanned == []  # no inference on the old frame ...
    assert stamped == []  # ... and nothing stamped into obstacle memory
    for held, out in steps:
        assert not held.valid, held
        assert out.phase == "waiting_depth" and out.cmd_ly == 0.0 and out.v_mps == 0.0, out
    assert any(held.source == "stale_frame" for held, _ in steps), {h.source for h, _ in steps}


def test_a_leg_with_no_frame_at_all_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps, scanned, stamped = _run_leg(tmp_path, monkeypatch, lambda _t: (None, None), run_s=1.5)  # type: ignore[arg-type,return-value]
    assert steps and scanned == [] and stamped == []
    assert all(out.phase == "waiting_depth" and out.cmd_ly == 0.0 for _, out in steps)


class _LiveVideo:
    """A live stream: a new JPEG every `period_s`, stamped when made, until `freeze_at_s` (then the last one stays)."""

    def __init__(self, period_s: float = 0.2, freeze_at_s: float = 1e9) -> None:
        self.period_s, self.freeze_at_s = period_s, freeze_at_s
        self.frames: dict[int, tuple[bytes, float]] = {}

    def __call__(self, elapsed_s: float) -> tuple[bytes, float]:
        k = int(min(elapsed_s, self.freeze_at_s) / self.period_s)
        if k not in self.frames:
            self.frames[k] = (b"\xff\xd8live%d\xff\xd9" % k, time.monotonic())
        return self.frames[k]


def test_fresh_frames_still_scan_drive_and_stamp_at_their_capture_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _LiveVideo()
    steps, scanned, stamped = _run_leg(tmp_path, monkeypatch, video, run_s=2.0)
    assert len(scanned) >= 3 and len(set(scanned)) == len(scanned)  # every new frame once (identity de-dup kept)
    assert stamped, "a fresh valid scan must stamp obstacle memory"
    made = {jpg: ts for jpg, ts in video.frames.values()}
    assert all(kw["now"] == made[scanned[i]] for i, (_, kw) in enumerate(stamped[:1]))  # dated at the frame
    assert any(held.valid and out.cmd_ly > 0.0 for held, out in steps), [o.phase for _, o in steps]


def test_video_freezing_mid_leg_holds_within_the_frame_age_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freeze = 1.0
    video = _LiveVideo(freeze_at_s=freeze)
    t_steps: list[float] = []
    real_now = time.monotonic
    t0 = real_now()
    orig = navigator_mod.compute_nav_control_step

    def timed(**kw: Any) -> Any:
        t_steps.append(real_now() - t0)
        return orig(**kw)

    monkeypatch.setattr(navigator_mod, "compute_nav_control_step", timed)
    steps, _scanned, _ = _run_leg(tmp_path, monkeypatch, video, run_s=3.4)
    assert len(t_steps) == len(steps)
    assert any(held.valid and out.cmd_ly > 0.0 for held, out in steps), "never drove on the live frames"
    # The last frame is made just before `freeze`; allow the frame-age limit plus one depth poll and slack.
    late = [(h, o) for (h, o), t in zip(steps, t_steps) if t > freeze + DEPTH_MAX_FRAME_AGE_S + 0.5]
    assert len(late) >= 5, len(late)
    for held, out in late:
        assert held.source == "stale_frame" and not held.valid, held
        assert out.phase == "waiting_depth" and out.cmd_ly == 0.0 and out.v_mps == 0.0, out
