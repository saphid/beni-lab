"""360-degree panorama stitching, thumbnails, and high-res 2D top-down floorplan rendering."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def make_thumbnail_bytes(jpeg_bytes: bytes, max_width: int = 360, quality: int = 78) -> bytes:
    """Create a fast JPEG thumbnail from raw JPEG bytes."""
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_h = max(1, int(round(img.height * ratio)))
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def stitch_panorama_360(
    frame_paths: list[Path],
    out_path: Path,
    *,
    step_deg: float = 30.0,
    fov_h_deg: float = 68.0,
    target_height: int = 540,
    quality: int = 86,
) -> dict[str, Any]:
    """Stitch ordered horizontal sweep frames into a feathered panoramic JPEG strip.

    Uses Beni's horizontal field of view (~68 deg) and step spacing to compute overlap,
    then cosine-blends adjacent images in float32 space for smooth transitions without
    hard vertical seams.
    """
    existing = [p for p in frame_paths if p.exists()]
    if not existing:
        raise ValueError("No frames available to stitch.")

    images: list[np.ndarray] = []
    for p in existing:
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.height != target_height:
                scale = target_height / float(im.height)
                new_w = max(1, int(round(im.width * scale)))
                im = im.resize((new_w, target_height), Image.Resampling.LANCZOS)
            images.append(np.asarray(im, dtype=np.float32))

    if len(images) == 1:
        out_img = Image.fromarray(np.clip(images[0], 0, 255).astype(np.uint8), mode="RGB")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_img.save(out_path, format="JPEG", quality=quality, optimize=True)
        return {"width": out_img.width, "height": out_img.height, "frame_count": 1}

    frame_h, frame_w = images[0].shape[:2]
    # Normalize all frames to identical width if resolution shifted mid-sweep.
    norm_images: list[np.ndarray] = []
    for arr in images:
        if arr.shape[1] != frame_w or arr.shape[0] != frame_h:
            resized = Image.fromarray(arr.astype(np.uint8)).resize((frame_w, frame_h), Image.Resampling.LANCZOS)
            norm_images.append(np.asarray(resized, dtype=np.float32))
        else:
            norm_images.append(arr)

    # Geometric stride between consecutive frames based on angular step vs camera HFOV.
    stride_ratio = max(0.32, min(0.92, abs(step_deg) / max(20.0, fov_h_deg)))
    stride_px = max(16, int(round(frame_w * stride_ratio)))
    overlap_px = max(0, frame_w - stride_px)

    total_w = frame_w + stride_px * (len(norm_images) - 1)
    canvas = np.zeros((frame_h, total_w, 3), dtype=np.float32)
    weights = np.zeros((frame_h, total_w, 1), dtype=np.float32)

    # Smooth horizontal feather weight profile for each tile.
    w_profile = np.ones((frame_w,), dtype=np.float32)
    feather = min(overlap_px, frame_w // 2)
    if feather > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, feather, dtype=np.float32)))
        ramp = np.maximum(ramp, 1e-4)
        w_profile[:feather] = ramp
        w_profile[-feather:] = ramp[::-1]

    for idx, arr in enumerate(norm_images):
        x0 = idx * stride_px
        x1 = x0 + frame_w
        tile_w = w_profile.copy()
        if idx == 0 and feather > 1:
            tile_w[:feather] = 1.0
        if idx == len(norm_images) - 1 and feather > 1:
            tile_w[-feather:] = 1.0
        w_2d = tile_w[None, :, None]
        canvas[:, x0:x1, :] += arr * w_2d
        weights[:, x0:x1, :] += w_2d

    stitched = canvas / np.maximum(weights, 1e-5)
    out_img = Image.fromarray(np.clip(stitched, 0, 255).astype(np.uint8), mode="RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, format="JPEG", quality=quality, optimize=True)
    return {
        "width": out_img.width,
        "height": out_img.height,
        "frame_count": len(norm_images),
        "stride_px": stride_px,
        "overlap_px": overlap_px,
    }


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_floorplan_png(
    manifest: dict[str, Any],
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 860,
) -> dict[str, Any]:
    """Render a crisp dark-blueprint 2D top-down room scan map to PNG."""
    bg = (11, 16, 26)
    img = Image.new("RGBA", (width, height), (*bg, 255))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    odraw = ImageDraw.Draw(overlay)

    stations: list[dict[str, Any]] = manifest.get("stations") or []
    frames: list[dict[str, Any]] = manifest.get("frames") or []
    rays: list[dict[str, Any]] = manifest.get("obstacle_rays") or []
    detections: list[dict[str, Any]] = manifest.get("detections") or []

    # Collect world bounds (meters)
    xs: list[float] = [0.0]
    ys: list[float] = [0.0]
    for s in stations:
        xs.append(float(s.get("x_m", 0.0)))
        ys.append(float(s.get("y_m", 0.0)))
    for f in frames:
        xs.append(float(f.get("x_m", 0.0)))
        ys.append(float(f.get("y_m", 0.0)))
    for r in rays:
        xs.append(float(r.get("end_x_m", 0.0)))
        ys.append(float(r.get("end_y_m", 0.0)))
    for d in detections:
        xs.append(float(d.get("world_x_m", 0.0)))
        ys.append(float(d.get("world_y_m", 0.0)))

    min_x, max_x = min(xs) - 1.2, max(xs) + 1.2
    min_y, max_y = min(ys) - 1.2, max(ys) + 1.2
    span_x = max(4.0, max_x - min_x)
    span_y = max(4.0, max_y - min_y)

    pad_left, pad_right, pad_top, pad_bottom = 72, 72, 86, 68
    usable_w = width - pad_left - pad_right
    usable_h = height - pad_top - pad_bottom
    px_per_m = min(usable_w / span_x, usable_h / span_y)
    cx_w = 0.5 * (min_x + max_x)
    cy_w = 0.5 * (min_y + max_y)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        sx = pad_left + usable_w * 0.5 + (wx - cx_w) * px_per_m
        sy = pad_top + usable_h * 0.5 - (wy - cy_w) * px_per_m
        return sx, sy

    # 1m metric grid
    gx_start = int(math.floor(cx_w - (usable_w * 0.5) / px_per_m)) - 1
    gx_end = int(math.ceil(cx_w + (usable_w * 0.5) / px_per_m)) + 1
    gy_start = int(math.floor(cy_w - (usable_h * 0.5) / px_per_m)) - 1
    gy_end = int(math.ceil(cy_w + (usable_h * 0.5) / px_per_m)) + 1

    for gx in range(gx_start, gx_end + 1):
        sx, _ = to_px(float(gx), 0.0)
        if pad_left <= sx <= width - pad_right:
            col = (34, 48, 72, 255) if gx == 0 else (20, 30, 46, 255)
            draw.line([(sx, pad_top), (sx, height - pad_bottom)], fill=col, width=1)
    for gy in range(gy_start, gy_end + 1):
        _, sy = to_px(0.0, float(gy))
        if pad_top <= sy <= height - pad_bottom:
            col = (34, 48, 72, 255) if gy == 0 else (20, 30, 46, 255)
            draw.line([(pad_left, sy), (width - pad_right, sy)], fill=col, width=1)

    # Free-space obstacle ray fans & camera FOV cones
    for r in rays:
        x0, y0 = to_px(float(r["origin_x_m"]), float(r["origin_y_m"]))
        x1, y1 = to_px(float(r["end_x_m"]), float(r["end_y_m"]))
        is_hit = bool(r.get("hit"))
        odraw.line([(x0, y0), (x1, y1)], fill=(56, 189, 248, 42 if is_hit else 24), width=2)
        if is_hit:
            odraw.ellipse([x1 - 4, y1 - 4, x1 + 4, y1 + 4], fill=(249, 115, 22, 220))

    # Camera FOV wedges for every frame
    fov_half = math.radians(30.0)
    wedge_len_m = 0.85
    for f in frames:
        fx = float(f.get("x_m", 0.0))
        fy = float(f.get("y_m", 0.0))
        yaw = math.radians(float(f.get("yaw_deg", 0.0)))
        p0 = to_px(fx, fy)
        p1 = to_px(fx + math.cos(yaw - fov_half) * wedge_len_m, fy + math.sin(yaw - fov_half) * wedge_len_m)
        p2 = to_px(fx + math.cos(yaw + fov_half) * wedge_len_m, fy + math.sin(yaw + fov_half) * wedge_len_m)
        odraw.polygon([p0, p1, p2], fill=(45, 212, 191, 34), outline=(45, 212, 191, 95))

    # Robot trajectory between stations
    if len(stations) >= 2:
        pts = [to_px(float(s["x_m"]), float(s["y_m"])) for s in stations]
        odraw.line(pts, fill=(96, 165, 250, 210), width=4)

    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)
    font_title = _load_font(22)
    font_sm = _load_font(13)
    font_xs = _load_font(12)

    # Detections (people / pets)
    for d in detections:
        dx, dy = to_px(float(d["world_x_m"]), float(d["world_y_m"]))
        kind = d.get("label", "target")
        col = (251, 146, 60, 255) if kind == "person" else (74, 222, 128, 255)
        draw.ellipse([dx - 7, dy - 7, dx + 7, dy + 7], fill=col, outline=(255, 255, 255, 220), width=2)
        draw.text((dx + 10, dy - 8), f"{kind} #{d.get('target_id', '')}", fill=col, font=font_xs)

    # Stations
    for idx, s in enumerate(stations, start=1):
        sx, sy = to_px(float(s["x_m"]), float(s["y_m"]))
        draw.ellipse([sx - 13, sy - 13, sx + 13, sy + 13], fill=(14, 165, 233, 255), outline=(224, 242, 254, 255), width=2)
        draw.text((sx - 8, sy - 7), f"S{idx}", fill=(255, 255, 255, 255), font=font_xs)

    # Header bar
    title = manifest.get("name") or manifest.get("scan_id") or "Beni Room Scan"
    summary = (
        f"{len(stations)} station(s) · {len(frames)} frames · "
        f"{len([r for r in rays if r.get('hit')])} obstacle hits · "
        f"mode: {manifest.get('mode', 'scan')}"
    )
    draw.rectangle([0, 0, width, 68], fill=(15, 23, 42, 245))
    draw.line([(0, 68), (width, 68)], fill=(30, 41, 59, 255), width=1)
    draw.text((28, 16), f"BENI ROOM SCAN — {title}", fill=(241, 245, 249, 255), font=font_title)
    draw.text((28, 44), summary, fill=(148, 163, 184, 255), font=font_sm)

    # Scale bar (1 meter)
    sb_y = height - 34
    sb_x0 = width - pad_right - int(round(px_per_m))
    sb_x1 = width - pad_right
    if sb_x1 - sb_x0 >= 30:
        draw.line([(sb_x0, sb_y), (sb_x1, sb_y)], fill=(203, 213, 225, 255), width=3)
        draw.line([(sb_x0, sb_y - 5), (sb_x0, sb_y + 5)], fill=(203, 213, 225, 255), width=2)
        draw.line([(sb_x1, sb_y - 5), (sb_x1, sb_y + 5)], fill=(203, 213, 225, 255), width=2)
        draw.text((sb_x0 + (sb_x1 - sb_x0) // 2 - 14, sb_y - 20), "1.0 m", fill=(203, 213, 225, 255), font=font_xs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path, format="PNG", optimize=True)
    return {"width": width, "height": height, "px_per_m": round(px_per_m, 2)}
