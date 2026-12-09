"""Asynchronous System-2 Spatial Understanding & Stuck-Recovery Engine (Gemini 4 Neon · low).

Dual-process split for Beni Droid:
  - System 1 (real-time <100 ms): ArUco 6-DoF, EKF, 3D point cloud, visual_reflex, local STT.
  - System 2 (asynchronous background + stuck escalation): sends pose-grounded FPV frames
    + a compact top-down metric camera-map PNG to `gemini-4-neon-xhigh` (`reasoning_effort="low"`)
    via the Model Hub OpenAI-compatible gateway whenever:
      1. The camera points in a meaningfully different direction (`|Δyaw| >= 28°`) or Beni moves
         `>= 0.45 m` (or a large visual scene change occurs while unlocalized), OR
      2. System 1 fails to get an answer or gets stuck (repeated relocalization failures or
         repeated blocked/timed-out patrol legs) — returning a safety-clamped unstick maneuver.

System 2 NEVER owns raw 3D wall geometry, ArUco tag coordinates, or low-level motion safety:
all unstick maneuvers are strictly clamped and checked against live tilt/battery/visual guards.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from beni_droid.system2_budget import BACKGROUND, System2CallBudget
import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def _wrap_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(_wrap_deg(float(a) - float(b)))


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _finite_num(val: Any) -> float | None:
    """A finite, non-boolean JSON number, else None (strings, NaN, inf and bools are malformed)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return None
    return float(val)


def robot_motion_fingerprint(executor: Any, link: Any) -> tuple[float, float, float] | None:
    """(last commanded-motion time, wheel odometry m, speed m/s), or None if any of them is unavailable.

    Proves Beni has not moved between the photo a System-2 drive-over was judged on and executing it, using
    sources that are live on the physical LZ110: every executor move and every joystick input stamps
    `safety.last_cmd_motion_ts`, and `/status/robot/status` updates wheel odometry and speed. (Telemetry
    yaw/x/y stay at their SDK defaults on hardware, so they cannot be used.)
    """
    cmd_ts = _finite_num(getattr(getattr(executor, "safety", None), "last_cmd_motion_ts", None))
    tel = getattr(getattr(link, "client", None), "telemetry", None)
    odom = _finite_num(getattr(tel, "session_odom_m", None))
    speed = _finite_num(getattr(tel, "velocity_mps", None))
    if cmd_ts is None or odom is None or speed is None:
        return None
    return (cmd_ts, odom, speed)


def unmoved_since(
    before: tuple[float, float, float] | None,
    after: tuple[float, float, float] | None,
    *,
    max_odom_m: float = 0.03,
    still_mps: float = 0.05,
) -> bool:
    """True only if Beni stood still at both samples, no motion was commanded in between and the wheels did not turn."""
    if before is None or after is None:
        return False
    return (
        before[0] == after[0]
        and abs(after[1] - before[1]) <= max_odom_m
        and abs(before[2]) <= still_mps
        and abs(after[2]) <= still_mps
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from raw or fenced LLM output."""
    text = str(raw_text or "").strip()
    if not text:
        return None
    # Strip markdown ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    # Fallback: outermost { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _compute_visual_signature(jpeg_bytes: bytes) -> tuple[np.ndarray | None, float]:
    """Return a tiny 16x12 grayscale normalized thumbnail and image std-dev (blur/blank check)."""
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            gray = im.convert("L").resize((16, 12), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32)
            std = float(np.std(arr))
            return arr, std
    except Exception:
        return None, 0.0


def _resize_jpeg_for_vlm(jpeg_bytes: bytes, *, max_width: int = 640, quality: int = 80) -> bytes:
    """Downscale robot FPV JPEG cleanly so Vision LLM calls stay fast (~5-8s)."""
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w > max_width:
                nh = max(1, int(round(h * (max_width / float(w)))))
                rgb = rgb.resize((max_width, nh), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue()
    except Exception:
        return jpeg_bytes


def _world_to_uv(x_m: float, y_m: float, house_axis_deg: float) -> tuple[float, float]:
    axis = math.radians(float(house_axis_deg))
    vx, vy = math.cos(axis), math.sin(axis)  # House North (+V)
    ux, uy = math.sin(axis), -math.cos(axis)  # House East (+U)
    return (x_m * ux + y_m * uy, x_m * vx + y_m * vy)


def _uv_to_world(u_m: float, v_m: float, house_axis_deg: float) -> tuple[float, float]:
    axis = math.radians(float(house_axis_deg))
    vx, vy = math.cos(axis), math.sin(axis)
    ux, uy = math.sin(axis), -math.cos(axis)
    return (u_m * ux + v_m * vx, u_m * uy + v_m * vy)


_COMPASS_8 = ("East (+U)", "North-East", "North (+V)", "North-West", "West (-U)", "South-West", "South (-V)", "South-East")


def _heading_uv_deg(yaw_deg: float, house_axis_deg: float) -> float:
    """World yaw -> heading in house UV space (0 = +U/East, 90 = +V/North, counter-clockwise)."""
    yaw = math.radians(float(yaw_deg))
    du, dv = _world_to_uv(math.cos(yaw), math.sin(yaw), house_axis_deg)
    return round((math.degrees(math.atan2(dv, du)) + 360.0) % 360.0, 1)


def _heading_words(yaw_deg: float, house_axis_deg: float) -> str:
    """Plain-words heading matching the arrow drawn on the mini map.

    The model misread raw world yaw + house_axis_deg (it audited the wall behind the camera),
    so every prompt states the heading in words instead.
    """
    h = _heading_uv_deg(yaw_deg, house_axis_deg)
    return f"faces {_COMPASS_8[int(((h + 22.5) % 360.0) // 45.0)]}; the camera's arrow on the map points this way"


def render_mini_camera_map_png(
    floorplan_snap: dict[str, Any],
    *,
    cameras: list[dict[str, Any]],
    width: int = 440,
    height: int = 380,
) -> bytes:
    """Render a compact, high-contrast top-down metric camera map in house-aligned (U, V) space."""
    axis_deg = float(floorplan_snap.get("house_axis_deg") or 0.0)
    walls = floorplan_snap.get("walls") or []
    windows = floorplan_snap.get("windows") or []
    doors = floorplan_snap.get("doors") or []

    us: list[float] = [-2.5, 3.0]
    vs: list[float] = [-2.2, 3.6]
    for w in walls:
        for xk, yk in (("x1_m", "y1_m"), ("x2_m", "y2_m")):
            u, v = _world_to_uv(float(w.get(xk, 0.0)), float(w.get(yk, 0.0)), axis_deg)
            us.append(u)
            vs.append(v)
    for c in cameras:
        if c.get("ekf_initialized", True):
            u, v = _world_to_uv(float(c.get("x_m", 0.0)), float(c.get("y_m", 0.0)), axis_deg)
            us.append(u)
            vs.append(v)

    u_min, u_max = min(us) - 0.8, max(us) + 0.8
    v_min, v_max = min(vs) - 0.7, max(vs) + 0.7
    span_u = max(2.0, u_max - u_min)
    span_v = max(2.0, v_max - v_min)
    scale = min((width - 28) / span_u, (height - 40) / span_v)
    ox = (width - span_u * scale) / 2.0
    oy = 26.0 + (height - 40 - span_v * scale) / 2.0

    def uv_px(u: float, v: float) -> tuple[float, float]:
        return (ox + (u - u_min) * scale, oy + (v_max - v) * scale)

    im = Image.new("RGB", (width, height), (14, 17, 23))
    draw = ImageDraw.Draw(im)

    # 1m grid
    for gi in range(int(math.floor(u_min)), int(math.ceil(u_max)) + 1):
        gx, _ = uv_px(float(gi), 0.0)
        draw.line([(gx, 22), (gx, height - 14)], fill=(38, 46, 60), width=1)
        draw.text((gx + 2, height - 13), f"{gi:+d}m", fill=(130, 145, 165))
    for gj in range(int(math.floor(v_min)), int(math.ceil(v_max)) + 1):
        _, gy = uv_px(0.0, float(gj))
        draw.line([(8, gy), (width - 8, gy)], fill=(38, 46, 60), width=1)
        draw.text((4, gy - 11), f"{gj:+d}m", fill=(130, 145, 165))

    # Walls
    for w in walls:
        u1, v1 = _world_to_uv(float(w["x1_m"]), float(w["y1_m"]), axis_deg)
        u2, v2 = _world_to_uv(float(w["x2_m"]), float(w["y2_m"]), axis_deg)
        p1, p2 = uv_px(u1, v1), uv_px(u2, v2)
        draw.line([p1, p2], fill=(235, 240, 248), width=4 if w.get("kind") == "exterior" else 3)

    # Existing System-1 windows (cyan)
    for win in windows:
        u, v = _world_to_uv(float(win["x_m"]), float(win["y_m"]), axis_deg)
        ang = math.radians(float(win.get("wall_yaw_deg", axis_deg)))
        du, dv = _world_to_uv(math.cos(ang), math.sin(ang), axis_deg)
        half = float(win.get("width_m", 1.5)) * 0.5
        draw.line([uv_px(u - du * half, v - dv * half), uv_px(u + du * half, v + dv * half)], fill=(56, 189, 248), width=5)
        cx, cy = uv_px(u, v)
        draw.text((cx - 14, cy + 4), str(win.get("id", "win")), fill=(56, 189, 248))

    # Existing System-1 doors (green open / red closed)
    for d in doors:
        u, v = _world_to_uv(float(d["x_m"]), float(d["y_m"]), axis_deg)
        ang = math.radians(float(d.get("wall_yaw_deg", axis_deg)))
        du, dv = _world_to_uv(math.cos(ang), math.sin(ang), axis_deg)
        half = float(d.get("width_m", 0.9)) * 0.5
        col = (34, 197, 94) if str(d.get("state", "open")).lower() == "open" else (239, 68, 68)
        draw.line([uv_px(u - du * half, v - dv * half), uv_px(u + du * half, v + dv * half)], fill=col, width=5)
        cx, cy = uv_px(u, v)
        draw.text((cx - 18, cy - 13), f"{d.get('id', 'd')}({str(d.get('state', '?'))[:1]})", fill=col)

    # Camera arrows
    for idx, c in enumerate(cameras):
        if not c.get("ekf_initialized", True):
            continue
        u, v = _world_to_uv(float(c.get("x_m", 0.0)), float(c.get("y_m", 0.0)), axis_deg)
        yaw = math.radians(float(c.get("yaw_deg", 0.0)))
        du, dv = _world_to_uv(math.cos(yaw), math.sin(yaw), axis_deg)
        p0 = uv_px(u, v)
        p1 = uv_px(u + du * 0.95, v + dv * 0.95)
        is_primary = idx == 0
        col = (250, 204, 21) if is_primary else (167, 139, 250)
        draw.line([p0, p1], fill=col, width=3 if is_primary else 2)
        draw.ellipse([p0[0] - 4, p0[1] - 4, p0[0] + 4, p0[1] + 4], fill=col)
        label = str(c.get("label") or f"C{idx + 1}")
        draw.ellipse([p1[0] - 9, p1[1] - 9, p1[0] + 9, p1[1] + 9], fill=col, outline=(15, 23, 42))
        draw.text((p1[0] - 6, p1[1] - 5), label, fill=(15, 23, 42))

    draw.rectangle([6, 4, width - 6, 21], fill=(22, 28, 38), outline=(60, 72, 92))
    draw.text((10, 7), "N=+V E=+U | Yellow=Current Cam | Cyan=S1 Win | Grn/Red=S1 Door", fill=(235, 240, 248))

    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


BACKGROUND_SPATIAL_PROMPT = """You are Beni's asynchronous System-2 spatial reasoning engine (Beni is a 25 cm-tall floor-level quadruped robot).
You are given:
  1. Image 1: Top-down metric house floorplan in house-aligned (U=East, V=North) meters showing 3D walls, current System-1 windows (cyan) and doors (green/red), and yellow/purple camera view arrows.
  2. Image 2 (C1): Current live FPV photo from Beni's eye camera (height ~25 cm).
  3. Optional extra images (C2, C3...): Recent nearby FPV views for cross-view verification.

Audit what is ACTUALLY visible in the photo(s) against the current System-1 floorplan metadata below. NEVER guess what is hidden behind walls or outside the field of view.
Return ONLY compact valid JSON matching this exact schema:
{
  "room": "living room|dining nook|kitchen|front entry|main hallway|bedroom 1|main bathroom|bedroom corridor|bedroom 2|unknown",
  "floor_under_robot": "grey_rug|dark_carpet|timber|cream_tile|tile|mat|other",
  "scene_note": "one short factual sentence describing what Beni sees ahead",
  "audit_removals": {
    "windows": [{"id": "win_XX", "reason": "why this window in view is actually a solid wall or cupboard"}],
    "doors": [{"id": "door_XX", "reason": "why this door in view is actually a raised cutout, cupboard, or solid wall"}],
    "furniture": [{"id": "furn_XX", "reason": "why this entry is a duplicate, wrong-room projection, or non-furniture"}]
  },
  "verified_passages": [
    {"name": "short specific name", "connects": ["room_a", "room_b"], "state": "open|closed", "u_m": 0.0, "v_m": 0.0}
  ],
  "non_walkable_features": [
    {"name": "e.g. raised kitchen pass-through above sofa", "u_m": 0.0, "v_m": 0.0, "reason": "above floor / blocked"}
  ],
  "furniture_updates": [
    {"name": "short lowercase name", "category": "sofa|shelf|cupboard|tv|table|platform|desk|appliance|bed|other", "room": "living room", "u_m": 0.0, "v_m": 0.0, "w_m": 1.2, "d_m": 0.6, "blocks_floor": true}
  ],
  "floor_zones": [
    {"material": "grey_rug|dark_carpet|timber|cream_tile|tile|mat", "room": "living room", "u_m": 0.0, "v_m": 0.0}
  ],
  "robot_hazards": [
    {"hazard": "specific floor-level snag e.g. loose sock, toy truck, bunched rug edge, child", "u_m": 0.0, "v_m": 0.0}
  ],
  "blind_spot_target": {"u_m": 0.0, "v_m": 0.0, "reason": "optional unseen area worth exploring next"}
}
Rules:
- Only put an item in `audit_removals` if the current photo(s) DIRECTLY look at that wall/location and disprove it. If unseen, leave it alone!
- Each camera (C1, C2...) sees only a ~70 deg cone in FRONT of its arrow (see its `heading`). Never list in `audit_removals` any id that is behind or beside every camera: those walls are NOT in the photo(s).
- Mark wall-mounted TVs, high floating bookshelves, and recessed wall niches with `"blocks_floor": false`.
- A walkable passage MUST show continuous floor-level access for a 25 cm robot (never a raised pass-through cutout or cupboard).
- Keep arrays concise (only features directly supported by the image(s)). Set `blind_spot_target` to null if not applicable.
- Output strictly valid JSON only."""


UNSTICK_PROMPT = """You are Beni's System-2 recovery advisor. System 1 (fast VLoc/ArUco/patrol) is STUCK or cannot make progress.
Your job is to find a way for Beni to GET PAST: over, around, or out, or else to go and patrol somewhere else. Beni is a 25 cm-tall LZ110 wheeled-leg quadruped and is very capable on household floors.
What Beni can do:
  - Roll straight over flat or soft-flat items up to ~2 cm (paper, flat mats, thin books, rug edges, carpet/tile seams, flat clothing).
  - Raise its body to tall stance (belly ~15 cm off the floor instead of ~11 cm) and drive over rigid items up to ~7 cm high without touching them (small toy cars, blocks, thick rug lips, door thresholds, low cardboard).
  - Back up, turn in place, and drive around larger objects.
Beni must NOT drive over or into: people, pets, walls, cupboards, furniture, rigid items taller than ~7 cm, cords/cables, tangling soft heaps (blankets, laundry piles), or fragile electronics.
You are given:
  1. Image 1: Top-down metric house map (if EKF is uninitialized, Beni's pose is unknown so no yellow arrow is drawn).
  2. Image 2: Beni's live FPV camera frame right now (~25 cm eye height).

Examine the FPV image carefully and choose the single best manoeuvre that gets Beni past the obstruction or out of the trap, toward open, landmark-rich floor or ArUco tags.
Return ONLY compact valid JSON matching this exact schema:
{
  "diagnosis": "short concrete explanation of why Beni is stuck right now",
  "clear_side": "left|right|ahead|none",
  "person_side": "left|right|ahead|none",
  "obstacle": "what is in the way, e.g. small toy truck, cupboard door, laundry heap",
  "obstacle_height_cm": null,
  "estimated_room": "living room|dining nook|kitchen|front entry|main hallway|bedroom 1|main bathroom|bedroom corridor|bedroom 2|unknown",
  "estimated_landmark": "nearest recognizable landmark or wall",
  "action": "drive_over|back_and_turn|turn_and_walk|turn_only|go_elsewhere|wait_human",
  "raise_body": false,
  "backup_m": 0.0,
  "turn_deg": 0.0,
  "forward_m": 0.0,
  "safe_to_execute": true,
  "reason": "short explanation of why this route gets Beni past safely"
}
Rules:
- Prefer getting past over giving up: drive over what Beni can clear, otherwise go around it, otherwise back out and turn toward open floor.
- `clear_side`: where the route is in the FPV photo. "ahead" = straight on (over the item); "left"/"right" = the half of the photo with the clearest lane (left half of the photo = "left"); "none" = no route visible. `turn_deg` is the turn MAGNITUDE only, 0 to 150 deg; the controller turns toward `clear_side` (no turn for "ahead").
- `drive_over`: use with `clear_side: "ahead"` when the item in front is low enough (limits above). Set `raise_body: true` for anything above ~2 cm, and `forward_m` 0.40-0.80 so Beni fully clears it.
- `raise_body: true` also helps on the thick sculpted grey living-room rug and whenever the belly may be snagged on something.
- `backup_m`: 0.0 to 0.35 m (use 0.20-0.30 if the nose is against a wall, furniture or a closed door).
- `forward_m`: 0.0 to 0.80 m (0.45-0.75 on a clear lane after turning; 0.0 if there is no route).
- RUG RULE: Pure `turn_only` frequently stalls on the thick grey living-room rug. If Beni timed out turning on the rug, prefer `back_and_turn` (`backup_m=0.25`) plus `forward_m=0.45` toward clear floor, with `raise_body: true`.
- `person_side`: where the nearest person or pet is in the FPV photo ("none" if nobody is visible). The controller refuses to drive toward that side.
- PEOPLE AND PETS: never drive toward, into or over a person or pet, and stay at least ~0.5 m away from them. If one is in the way, do NOT wait: go around them on the side away from them (`turn_and_walk` or `back_and_turn` toward the clear side). If there is no way around, use `"action": "go_elsewhere"`: back up and/or turn away from them with `forward_m` 0, and Beni will patrol somewhere else.
- Use `"action": "wait_human"` and `"safe_to_execute": false` ONLY when Beni has no safe move at all (being held, or boxed in on every side). Clutter or a person in the way is never a reason to wait.
- Output strictly valid JSON only."""


DIRECT_INSTRUCT_PROMPT = """You are Beni's System-2 Vision-Language Robot Controller (Beni is a 25 cm-tall quadruped robot dog).
The user gave Beni a custom instruction that is NOT a simple predefined quick button.
You are given:
  1. Image 1: Top-down metric house map in house-aligned (U=East, V=North) meters showing walls, allowed zone, and Beni's live yellow pose arrow.
  2. Image 2: Beni's live FPV camera view right now (~25 cm eye height).

Decide the smartest, safest concrete sequence of 1 to 4 robot control steps to fulfill the user's instruction while STRICTLY obeying any active geofence rule.
Allowed step `cmd` values ONLY:
  - `{"cmd": "stand", "args": {}}` (required first if posture != BALANCING and any movement is planned)
  - `{"cmd": "sit", "args": {}}` (fold/rest)
  - `{"cmd": "turn", "args": {"degrees": 45.0}}` (+deg = LEFT/CCW, -deg = RIGHT/CW, range -180..180)
  - `{"cmd": "move", "args": {"direction": "forward|backward", "distance_m": 0.65, "high_clearance": false}}` (distance_m 0.15..1.10; `high_clearance: true` raises Beni's body so the belly is ~15 cm off the floor, to drive over rigid items up to ~7 cm)
  - `{"cmd": "go_to_uv", "args": {"u_m": 1.2, "v_m": 1.8, "room": "dining nook", "label": "Dining Nook"}}` (closed-loop 6-DoF navigation to a metric UV coordinate in the allowed zone!)
  - `{"cmd": "scan_360", "args": {}}` (4x90° look-around scan for tags/objects)
  - `{"cmd": "start_patrol", "args": {}}` / `{"cmd": "stop_patrol", "args": {}}`
  - `{"cmd": "beep", "args": {"style": "affirmative|happy|curious|excited|alert"}}`
  - `{"cmd": "wait", "args": {"reason": "..."}}` (if instruction is unsafe, impossible, or violates the active geofence!)

Return ONLY compact valid JSON matching this exact schema:
{
  "understood_goal": "short clear goal statement",
  "reasoning": "1-2 sentences referencing what you see in the FPV photo & map",
  "spoken_reply": "short friendly confirmation/answer to show the user",
  "geofence_ok": true,
  "steps": [
    {"cmd": "stand", "args": {}},
    {"cmd": "turn", "args": {"degrees": 45}}
  ]
}
Rules:
- STRICTLY OBEY `geofence_rule` if present. If the user asks to go into a blocked area (like bedrooms/hallway during quiet hours), set `"geofence_ok": false`, explain politely in `spoken_reply`, and use `[{"cmd": "wait", "args": {"reason": "blocked by quiet-hours geofence"}}]`.
- If the user is asking a visual question (e.g. "what do you see?", "is there clutter ahead?", "is the blind down?"), answer directly in `spoken_reply` and return `steps: [{"cmd": "beep", "args": {"style": "affirmative"}}]`.
- If Beni is currently FOLDED and movement is needed, put `{"cmd": "stand", "args": {}}` as step 1.
- The FPV photo is ground truth for nearby obstacles. Beni drives over flat items up to ~2 cm, and over rigid items up to ~7 cm with `high_clearance: true`. If a wall, furniture, person, pet or anything Beni cannot drive over is closer than a requested move, shorten the move to stop short of it (or use `wait`) and say so in `spoken_reply`. Never trust the map over an obstacle you can see.
- Keep `steps` concise (1 to 4 steps). Output strictly valid JSON only."""


@dataclass
class ViewpointSample:
    ts: float
    x_m: float
    y_m: float
    yaw_deg: float
    ekf_initialized: bool
    room: str
    jpeg_small: bytes
    vis_sig: np.ndarray | None


class System2SpatialThinker:
    """Background + stuck-escalation System-2 multimodal spatial reasoner (Gemini 4 Neon · low)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        api_base: str = "",
        api_key: str = "",
        model: str = "gemini-4-neon-xhigh",
        reasoning_effort: str = "low",
        min_yaw_delta_deg: float = 28.0,
        min_pos_delta_m: float = 0.45,
        min_interval_s: float = 12.0,
        visual_change_threshold: float = 22.0,
        unstick_cooldown_s: float = 18.0,
        timeout_s: float = 45.0,
        floorplan_store: Any = None,
        world_model: Any = None,
        on_spatial_update: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        http_client: httpx.AsyncClient | None = None,
        budget: System2CallBudget | None = None,
    ) -> None:
        self.enabled = bool(enabled and api_key)
        # Shared Gemini quota guard. Default is in-memory; the app passes a persistent one.
        self.budget = budget if budget is not None else System2CallBudget()
        self.api_base = str(api_base or "").rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.model = str(model or "gemini-4-neon-xhigh").strip()
        self.reasoning_effort = str(reasoning_effort or "low").strip()
        self.min_yaw_delta_deg = max(8.0, float(min_yaw_delta_deg))
        self.min_pos_delta_m = max(0.15, float(min_pos_delta_m))
        self.min_interval_s = max(2.0, float(min_interval_s))
        self.visual_change_threshold = max(5.0, float(visual_change_threshold))
        self.unstick_cooldown_s = max(4.0, float(unstick_cooldown_s))
        self.timeout_s = max(5.0, float(timeout_s))
        self.floorplan_store = floorplan_store
        self.world_model = world_model
        self._on_spatial_update = on_spatial_update
        self._http = http_client
        self._owns_http = http_client is None

        self._lock = threading.Lock()
        self._inflight_bg = False
        self._inflight_unstick = False
        self._last_bg_ts: float = 0.0
        self._last_unstick_ts: float = 0.0
        self._last_sent_vp: ViewpointSample | None = None
        self._recent_vps: deque[ViewpointSample] = deque(maxlen=6)
        self._pending_task: asyncio.Task[Any] | None = None

        # Telemetry stats
        self._bg_calls: int = 0
        self._bg_errors: int = 0
        self._unstick_calls: int = 0
        self._unstick_errors: int = 0
        self._command_calls: int = 0
        self._inflight_command: bool = False
        self._last_command_plan: dict[str, Any] | None = None
        self._last_latency_ms: float = 0.0
        self._last_reasoning_tokens: int = 0
        self._last_scene_note: str = ""
        self._last_error: str = ""
        self._last_bg_result: dict[str, Any] | None = None
        self._last_unstick_result: dict[str, Any] | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=25)

    def _record_event(self, kind: str, detail: str, extra: dict[str, Any] | None = None) -> None:
        ev: dict[str, Any] = {"ts": round(time.time(), 2), "kind": kind, "detail": detail}
        if extra:
            ev.update(extra)
        with self._lock:
            self._events.append(ev)

    def should_trigger_for_viewpoint(
        self,
        *,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        ekf_initialized: bool,
        vis_sig: np.ndarray | None,
        vis_std: float,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Fast (<0.5 ms) gate deciding whether this camera frame points in a meaningfully new direction."""
        ts = time.monotonic() if now is None else float(now)
        if not self.enabled:
            return False, "disabled"
        if vis_std < 8.0:
            return False, "blank_or_dark_frame"
        budget_ok, budget_reason = self.budget.check(BACKGROUND)
        if not budget_ok:
            return False, f"budget_{budget_reason}"
        with self._lock:
            if self._inflight_bg or self._inflight_unstick:
                return False, "inflight"
            if self._last_bg_ts > 0.0 and (ts - self._last_bg_ts) < self.min_interval_s:
                return False, "cooldown"
            prev = self._last_sent_vp

        if prev is None:
            return True, "initial_viewpoint"

        # When EKF pose is known (or both have valid yaw), gate cleanly on heading & displacement!
        if ekf_initialized and prev.ekf_initialized:
            dyaw = _angle_diff_deg(yaw_deg, prev.yaw_deg)
            dpos = math.hypot(x_m - prev.x_m, y_m - prev.y_m)
            if dyaw >= self.min_yaw_delta_deg:
                return True, f"yaw_delta_{dyaw:.0f}deg"
            if dpos >= self.min_pos_delta_m:
                return True, f"pos_delta_{dpos:.2f}m"
            return False, "same_viewpoint"

        # Unlocalized fallback: check yaw if non-zero, OR visual scene difference (mean abs pixel diff)
        dyaw = _angle_diff_deg(yaw_deg, prev.yaw_deg)
        if dyaw >= self.min_yaw_delta_deg:
            return True, f"unloc_yaw_delta_{dyaw:.0f}deg"
        if vis_sig is not None and prev.vis_sig is not None:
            mad = float(np.mean(np.abs(vis_sig - prev.vis_sig)))
            if mad >= self.visual_change_threshold:
                return True, f"visual_shift_{mad:.1f}"
        return False, "same_viewpoint_unloc"

    def maybe_schedule_background_frame(
        self,
        *,
        jpeg_bytes: bytes,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        ekf_initialized: bool,
        room: str = "unknown",
        spawn_fn: Callable[[Awaitable[Any], str], Any] | None = None,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Non-blocking live-stream hook: schedules async Neon-low spatial update if viewpoint is novel."""
        if not self.enabled or not jpeg_bytes:
            return False, "disabled_or_empty"
        vis_sig, vis_std = _compute_visual_signature(jpeg_bytes)
        ok, reason = self.should_trigger_for_viewpoint(
            x_m=x_m,
            y_m=y_m,
            yaw_deg=yaw_deg,
            ekf_initialized=ekf_initialized,
            vis_sig=vis_sig,
            vis_std=vis_std,
            now=now,
        )
        if not ok:
            return False, reason

        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._inflight_bg or self._inflight_unstick:
                return False, "inflight"
            self._inflight_bg = True
            self._last_bg_ts = ts

        async def _runner() -> None:
            try:
                await self.analyze_viewpoint(
                    jpeg_bytes=jpeg_bytes,
                    x_m=x_m,
                    y_m=y_m,
                    yaw_deg=yaw_deg,
                    ekf_initialized=ekf_initialized,
                    room=room,
                    trigger_reason=reason,
                    vis_sig=vis_sig,
                    apply_to_map=True,
                    purpose=BACKGROUND,
                )
            finally:
                with self._lock:
                    self._inflight_bg = False

        if spawn_fn is not None:
            spawn_fn(_runner(), f"system2-spatial-{reason}")
        else:
            self._pending_task = asyncio.create_task(_runner(), name=f"system2-spatial-{reason}")
        return True, reason

    async def _ensure_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=6.0))
            self._owns_http = True
        return self._http

    async def close(self) -> None:
        if self._pending_task is not None and not self._pending_task.done():
            self._pending_task.cancel()
        if self._owns_http and self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    async def _call_neon_vision(
        self,
        *,
        prompt_text: str,
        images: list[tuple[str, bytes]],  # list of (mime, bytes)
        max_tokens: int = 900,
        timeout_s: float | None = None,
        purpose: str = BACKGROUND,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Call Gemini 4 Neon (low reasoning) via OpenAI-compatible multimodal chat/completions."""
        if not self.api_key or not self.api_base:
            return None, {"ok": False, "error": "system2_not_configured"}
        # Reserve a conservative token estimate up front; reconciled with real usage on success.
        est_tokens = int(max_tokens) + len(prompt_text) // 3 + 1600 * len(images)
        budget_ok, budget_reason, ticket = self.budget.reserve(purpose, est_tokens=est_tokens)
        if not budget_ok:
            err = f"system2_budget_{budget_reason}"
            with self._lock:
                self._last_error = err
            self._record_event("budget_skip", f"{purpose}: {budget_reason}")
            return None, {"ok": False, "error": err, "budget_refused": True, "latency_ms": 0.0}

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for mime, raw in images:
            b64 = base64.b64encode(raw).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        payload: dict[str, Any] = {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": int(max_tokens),
            "temperature": 0.1,
            "messages": [{"role": "user", "content": content}],
        }
        url = f"{self.api_base}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        t0 = time.monotonic()
        client = await self._ensure_http()
        req_timeout = httpx.Timeout(float(timeout_s), connect=8.0) if timeout_s is not None else None
        try:
            post_kwargs: dict[str, Any] = {"json": payload, "headers": headers}
            if req_timeout is not None:
                post_kwargs["timeout"] = req_timeout
            resp = await client.post(url, **post_kwargs)
            dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if resp.status_code != 200:
                err = f"http_{resp.status_code}: {resp.text[:220]}"
                wait_s = self.budget.record_quota_error(
                    ticket, status_code=resp.status_code, headers=resp.headers, body=resp.text
                )
                if wait_s is not None:
                    self._record_event("quota_backoff", f"upstream {resp.status_code}; pausing System-2 for {wait_s / 3600.0:.1f} h")
                with self._lock:
                    self._last_error = err
                return None, {"ok": False, "error": err, "latency_ms": dt_ms}
            data = resp.json()
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            raw_content = str(msg.get("content") or "")
            usage = data.get("usage") or {}
            r_toks = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            total_toks = int(usage.get("total_tokens") or 0) or (
                int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
            )
            self.budget.record_success(ticket, tokens=total_toks)
            parsed = _extract_json_object(raw_content)
            with self._lock:
                self._last_latency_ms = dt_ms
                self._last_reasoning_tokens = r_toks
                if parsed is not None:
                    self._last_error = ""
                else:
                    self._last_error = "json_parse_failed"
            return parsed, {
                "ok": parsed is not None,
                "latency_ms": dt_ms,
                "reasoning_tokens": r_toks,
                "usage": usage,
                "raw_preview": raw_content[:260],
            }
        except Exception as exc:
            dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            err = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._last_error = err
            return None, {"ok": False, "error": err, "latency_ms": dt_ms}

    def _build_floorplan_context_summary(
        self,
        fp_snap: dict[str, Any],
        cameras: list[dict[str, Any]],
    ) -> str:
        axis_deg = float(fp_snap.get("house_axis_deg") or 0.0)
        summary = {
            "cameras_uv": [
                {
                    "label": c.get("label"),
                    "ekf_initialized": bool(c.get("ekf_initialized", True)),
                    "u_m": round(_world_to_uv(float(c.get("x_m", 0.0)), float(c.get("y_m", 0.0)), axis_deg)[0], 2),
                    "v_m": round(_world_to_uv(float(c.get("x_m", 0.0)), float(c.get("y_m", 0.0)), axis_deg)[1], 2),
                    "heading": _heading_words(float(c.get("yaw_deg", 0.0)), axis_deg),
                    "heading_uv_deg": _heading_uv_deg(float(c.get("yaw_deg", 0.0)), axis_deg),
                    "room": c.get("room", "unknown"),
                }
                for c in cameras
            ],
            "current_windows": [
                {
                    "id": w.get("id"),
                    "label": w.get("label"),
                    "u_m": round(_world_to_uv(float(w.get("x_m", 0.0)), float(w.get("y_m", 0.0)), axis_deg)[0], 2),
                    "v_m": round(_world_to_uv(float(w.get("x_m", 0.0)), float(w.get("y_m", 0.0)), axis_deg)[1], 2),
                }
                for w in (fp_snap.get("windows") or [])[:10]
            ],
            "current_doors": [
                {
                    "id": d.get("id"),
                    "label": d.get("label"),
                    "state": d.get("state"),
                    "u_m": round(_world_to_uv(float(d.get("x_m", 0.0)), float(d.get("y_m", 0.0)), axis_deg)[0], 2),
                    "v_m": round(_world_to_uv(float(d.get("x_m", 0.0)), float(d.get("y_m", 0.0)), axis_deg)[1], 2),
                }
                for d in (fp_snap.get("doors") or [])[:12]
            ],
            "current_furniture": [
                {
                    "id": fn.get("id"),
                    "name": fn.get("name"),
                    "category": fn.get("category"),
                    "u_m": round(_world_to_uv(float(fn.get("x_m", 0.0)), float(fn.get("y_m", 0.0)), axis_deg)[0], 2),
                    "v_m": round(_world_to_uv(float(fn.get("x_m", 0.0)), float(fn.get("y_m", 0.0)), axis_deg)[1], 2),
                }
                for fn in (fp_snap.get("furniture") or [])[:16]
            ],
        }
        return json.dumps(summary, separators=(",", ":"))

    async def analyze_viewpoint(
        self,
        *,
        jpeg_bytes: bytes,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        ekf_initialized: bool,
        room: str = "unknown",
        trigger_reason: str = "manual",
        vis_sig: np.ndarray | None = None,
        apply_to_map: bool = True,
        purpose: str = "manual",
    ) -> dict[str, Any]:
        """Run one async System-2 spatial understanding pass on a novel camera viewpoint."""
        jpg_small = await asyncio.to_thread(_resize_jpeg_for_vlm, jpeg_bytes, max_width=640, quality=80)
        if vis_sig is None:
            vis_sig, _ = await asyncio.to_thread(_compute_visual_signature, jpg_small)

        fp_snap = self.floorplan_store.snapshot() if self.floorplan_store is not None else {}

        # Select up to 1 distinct recent viewpoint as cross-view context (keeps latency ~6-9s!)
        with self._lock:
            recent = list(self._recent_vps)
        ctx_vps: list[ViewpointSample] = []
        for rv in reversed(recent):
            if _angle_diff_deg(yaw_deg, rv.yaw_deg) >= 25.0 or math.hypot(x_m - rv.x_m, y_m - rv.y_m) >= 0.4:
                ctx_vps.append(rv)
                if len(ctx_vps) >= 1:
                    break

        cam_list: list[dict[str, Any]] = [
            {"label": "C1", "x_m": x_m, "y_m": y_m, "yaw_deg": yaw_deg, "ekf_initialized": ekf_initialized, "room": room}
        ]
        images: list[tuple[str, bytes]] = []
        for i, rv in enumerate(ctx_vps, start=2):
            cam_list.append(
                {
                    "label": f"C{i}",
                    "x_m": rv.x_m,
                    "y_m": rv.y_m,
                    "yaw_deg": rv.yaw_deg,
                    "ekf_initialized": rv.ekf_initialized,
                    "room": rv.room,
                }
            )

        map_png = await asyncio.to_thread(render_mini_camera_map_png, fp_snap, cameras=cam_list)
        images.append(("image/png", map_png))
        images.append(("image/jpeg", jpg_small))
        for rv in ctx_vps:
            images.append(("image/jpeg", rv.jpeg_small))

        ctx_json = self._build_floorplan_context_summary(fp_snap, cam_list)
        prompt = f"{BACKGROUND_SPATIAL_PROMPT}\n\nCurrent floorplan & camera context (UV meters):\n{ctx_json}"

        parsed, meta = await self._call_neon_vision(prompt_text=prompt, images=images, max_tokens=1100, purpose=purpose)

        vp = ViewpointSample(
            ts=time.monotonic(),
            x_m=float(x_m),
            y_m=float(y_m),
            yaw_deg=float(yaw_deg),
            ekf_initialized=bool(ekf_initialized),
            room=str(room or "unknown"),
            jpeg_small=jpg_small,
            vis_sig=vis_sig,
        )
        with self._lock:
            self._last_sent_vp = vp
            self._recent_vps.append(vp)
            if parsed is not None:
                self._bg_calls += 1
                self._last_scene_note = str(parsed.get("scene_note") or "")
                self._last_bg_result = {
                    "ts": round(time.time(), 2),
                    "trigger": trigger_reason,
                    "latency_ms": meta.get("latency_ms", 0.0),
                    "reasoning_tokens": meta.get("reasoning_tokens", 0),
                    "room": parsed.get("room"),
                    "scene_note": parsed.get("scene_note"),
                    "removals": parsed.get("audit_removals"),
                    "passages": parsed.get("verified_passages"),
                    "hazards": parsed.get("robot_hazards"),
                    "blind_spot_target": parsed.get("blind_spot_target"),
                }
            else:
                self._bg_errors += 1

        if parsed is None:
            self._record_event("spatial_error", f"{trigger_reason}: {meta.get('error', 'parse_failed')}")
            return {"ok": False, "trigger": trigger_reason, **meta}

        applied: dict[str, Any] = {}
        if apply_to_map and self.floorplan_store is not None and hasattr(self.floorplan_store, "apply_system2_update"):
            applied = self.floorplan_store.apply_system2_update(
                parsed,
                source_model=f"{self.model}:{self.reasoning_effort}",
                trigger_reason=trigger_reason,
            )

        self._record_event(
            "spatial_update",
            f"[{trigger_reason}] {parsed.get('room', '?')}: {str(parsed.get('scene_note') or '')[:110]}",
            {
                "latency_ms": meta.get("latency_ms", 0.0),
                "reasoning_tokens": meta.get("reasoning_tokens", 0),
                "pruned": applied.get("pruned_counts"),
            },
        )
        logger.info(
            "System-2 Neon (%s, %.0f ms, %d rtok) [%s]: %s | applied=%s",
            self.reasoning_effort,
            float(meta.get("latency_ms", 0.0)),
            int(meta.get("reasoning_tokens", 0)),
            trigger_reason,
            str(parsed.get("scene_note") or "")[:100],
            applied.get("pruned_counts") or {},
        )

        out = {
            "ok": True,
            "trigger": trigger_reason,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            **meta,
            "result": parsed,
            "applied": applied,
        }
        if self._on_spatial_update is not None:
            try:
                await self._on_spatial_update(out)
            except Exception as exc:
                logger.debug("System-2 spatial update callback failed: %s", exc)
        return out

    async def request_unstick_advice(
        self,
        *,
        jpeg_bytes: bytes,
        reason: str,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        ekf_initialized: bool,
        room: str = "unknown",
        stuck_context: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Escalate to System 2 (Neon · low) when System 1 is stuck or cannot localize/navigate."""
        if not self.enabled:
            return {"ok": False, "safe_to_execute": False, "reason": "system2_disabled"}
        if not jpeg_bytes:
            return {"ok": False, "safe_to_execute": False, "reason": "no_frame"}

        now = time.monotonic()
        with self._lock:
            if self._inflight_unstick:
                return {"ok": False, "safe_to_execute": False, "reason": "unstick_inflight"}
            if not force and self._last_unstick_ts > 0.0 and (now - self._last_unstick_ts) < self.unstick_cooldown_s:
                return {"ok": False, "safe_to_execute": False, "reason": "unstick_cooldown"}
            self._inflight_unstick = True
            self._last_unstick_ts = now

        try:
            jpg_small = await asyncio.to_thread(_resize_jpeg_for_vlm, jpeg_bytes, max_width=640, quality=80)
            fp_snap = self.floorplan_store.snapshot() if self.floorplan_store is not None else {}
            cam_list = [
                {
                    "label": "C1",
                    "x_m": x_m,
                    "y_m": y_m,
                    "yaw_deg": yaw_deg,
                    "ekf_initialized": ekf_initialized,
                    "room": room,
                }
            ]
            map_png = await asyncio.to_thread(render_mini_camera_map_png, fp_snap, cameras=cam_list)

            ctx = {
                "stuck_reason": reason,
                "ekf_initialized": ekf_initialized,
                "room": room,
                "pose": {
                    "x_m": round(x_m, 2),
                    "y_m": round(y_m, 2),
                    "heading": _heading_words(yaw_deg, float(fp_snap.get("house_axis_deg") or 0.0)),
                },
                "context": stuck_context or {},
            }
            prompt = f"{UNSTICK_PROMPT}\n\nLive stuck telemetry:\n{json.dumps(ctx, separators=(',', ':'))}"
            parsed, meta = await self._call_neon_vision(
                prompt_text=prompt,
                images=[("image/png", map_png), ("image/jpeg", jpg_small)],
                max_tokens=450,
                purpose="unstick",
            )

            if parsed is None:
                with self._lock:
                    self._unstick_errors += 1
                self._record_event("unstick_error", f"{reason}: {meta.get('error', 'parse_failed')}")
                return {"ok": False, "safe_to_execute": False, **meta}

            # Strictly clamp motion commands — System 1 always owns physical safety!
            action = str(parsed.get("action") or "turn_only").strip().lower()
            if action not in ("drive_over", "back_and_turn", "turn_and_walk", "turn_only", "go_elsewhere", "avoid_area", "wait_human"):
                action = "turn_only"
            # Missing motion values mean 0; anything present but not a finite number makes the advice non-executable
            # (float("nan") would otherwise clamp to the maximum).
            # Only an ABSENT key means 0; an explicit null is as malformed as a string.
            motion = {k: (_finite_num(parsed[k]) if k in parsed else 0.0) for k in ("backup_m", "turn_deg", "forward_m")}
            malformed_motion = any(v is None for v in motion.values())
            if malformed_motion:
                motion = {k: 0.0 for k in motion}
            backup_m = round(_clamp(motion["backup_m"], 0.0, 0.35), 2)
            # The model gives a magnitude; the sign comes from the side of the photo it says is clear.
            # (the System-2 model at low effort described "open floor on the left" and then emitted a right turn.)
            clear_side = str(parsed.get("clear_side") or "none").strip().lower()
            turn_mag = round(min(150.0, abs(motion["turn_deg"])), 1)
            forward_m = round(_clamp(motion["forward_m"], 0.0, 0.80), 2)
            if clear_side == "ahead":
                turn_deg = 0.0
            elif clear_side == "left":
                turn_deg = turn_mag
            elif clear_side == "right":
                turn_deg = -turn_mag
            else:  # no clear lane seen: rotate in place (CCW) but never drive forward afterwards
                clear_side = "none"
                turn_deg = turn_mag
                forward_m = 0.0
            safe_to_exec = parsed.get("safe_to_execute") is True and action != "wait_human" and not malformed_motion
            obstacle_h_cm = _finite_num(parsed.get("obstacle_height_cm"))
            # A drive-over skips the front-obstacle checks, so only accept fully consistent advice: straight ahead,
            # with a stated height within the ~7 cm raised-stance limit (8 cm allows for estimate error).
            # Otherwise there is no forward leg.
            drive_over = (
                action == "drive_over"
                and clear_side == "ahead"
                and obstacle_h_cm is not None
                and 0.0 <= obstacle_h_cm <= 8.0
            )
            if action == "drive_over" and not drive_over:
                forward_m = 0.0
            # Never drive toward a person/pet: no forward leg if the route is on their side, and no drive-over with
            # anyone ahead. Missing/unknown values count as "none" (the prompt still forbids driving at people).
            person_side = str(parsed.get("person_side") or "none").strip().lower()
            if person_side not in ("left", "right", "ahead"):
                person_side = "none"
            if person_side != "none" and (person_side == clear_side or (person_side == "ahead" and drive_over)):
                drive_over = False
                forward_m = 0.0
            if drive_over:  # the crossing starts from the judged pose: no reverse leg first
                backup_m = 0.0
            raise_body = parsed.get("raise_body") is True or (drive_over and obstacle_h_cm > 2.0)
            if action == "turn_only":
                backup_m = 0.0
                forward_m = 0.0
            elif action in ("avoid_area", "go_elsewhere"):  # go_elsewhere: turn away only; patrol picks another target
                forward_m = 0.0

            advice = {
                "ok": True,
                "ts": round(time.time(), 2),
                "trigger_reason": reason,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "latency_ms": meta.get("latency_ms", 0.0),
                "reasoning_tokens": meta.get("reasoning_tokens", 0),
                "diagnosis": str(parsed.get("diagnosis") or ""),
                "estimated_room": str(parsed.get("estimated_room") or "unknown"),
                "estimated_landmark": str(parsed.get("estimated_landmark") or ""),
                "action": action,
                "clear_side": clear_side,
                "drive_over": drive_over,
                "reroute": action == "go_elsewhere",
                "person_side": person_side,
                "raise_body": raise_body,
                "obstacle": str(parsed.get("obstacle") or ""),
                "obstacle_height_cm": None if obstacle_h_cm is None else round(obstacle_h_cm, 1),
                "backup_m": backup_m,
                "turn_deg": turn_deg,
                "forward_m": forward_m,
                "safe_to_execute": safe_to_exec,
                "reason": str(parsed.get("reason") or ""),
            }
            with self._lock:
                self._unstick_calls += 1
                self._last_unstick_result = advice

            self._record_event(
                "unstick_advice",
                f"[{reason}] {action} (back={backup_m}m turn={turn_deg:+.0f}° fwd={forward_m}m): {advice['diagnosis'][:95]}",
                {"latency_ms": meta.get("latency_ms", 0.0), "safe_to_execute": safe_to_exec},
            )
            logger.info(
                "System-2 Unstick (%.0f ms, %d rtok) [%s]: %s -> %s (back=%.2f turn=%+.0f° fwd=%.2f safe=%s)",
                float(meta.get("latency_ms", 0.0)),
                int(meta.get("reasoning_tokens", 0)),
                reason,
                advice["diagnosis"][:80],
                action,
                backup_m,
                turn_deg,
                forward_m,
                safe_to_exec,
            )
            return advice
        finally:
            with self._lock:
                self._inflight_unstick = False

    async def plan_direct_instruction(
        self,
        *,
        instruction: str,
        jpeg_bytes: bytes | None,
        x_m: float,
        y_m: float,
        yaw_deg: float,
        ekf_initialized: bool,
        posture: str = "FOLDED",
        room: str = "unknown",
        geofence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Use System 2 (Gemini 4 Neon · low) to plan robot control steps for a freeform user instruction."""
        if not self.enabled:
            return {"ok": False, "error": "system2_disabled"}
        text = str(instruction or "").strip()
        if not text:
            return {"ok": False, "error": "empty_instruction"}

        with self._lock:
            self._inflight_command = True
        try:
            fp_snap = self.floorplan_store.snapshot() if self.floorplan_store is not None else {}
            axis_deg = float(fp_snap.get("house_axis_deg") or 76.0)
            u_m, v_m = _world_to_uv(x_m, y_m, axis_deg)
            cam_list = [
                {
                    "label": "C1",
                    "x_m": x_m,
                    "y_m": y_m,
                    "yaw_deg": yaw_deg,
                    "ekf_initialized": ekf_initialized,
                    "room": room,
                }
            ]
            map_png = await asyncio.to_thread(render_mini_camera_map_png, fp_snap, cameras=cam_list)
            images: list[tuple[str, bytes]] = [("image/png", map_png)]
            if jpeg_bytes:
                jpg_small = await asyncio.to_thread(_resize_jpeg_for_vlm, jpeg_bytes, max_width=640, quality=80)
                images.append(("image/jpeg", jpg_small))

            geo = geofence or {}
            ctx: dict[str, Any] = {
                "user_instruction": text,
                "posture": posture,
                "ekf_initialized": ekf_initialized,
                "room": room,
                "pose_uv_m": {
                    "u_m": round(u_m, 2),
                    "v_m": round(v_m, 2),
                    "heading": _heading_words(yaw_deg, float(fp_snap.get("house_axis_deg") or 0.0)),
                },
                "known_landmarks_uv": {
                    "lounge_center": {"u_m": -0.2, "v_m": -0.1},
                    "grey_sofa_north": {"u_m": 0.0, "v_m": 0.75},
                    "east_play_wall": {"u_m": 2.4, "v_m": -0.3},
                    "dining_nook": {"u_m": 1.6, "v_m": 2.1},
                    "kitchen": {"u_m": 0.1, "v_m": 2.05},
                    "tv_cubby_sw": {"u_m": -0.9, "v_m": -1.5},
                },
            }
            if geo.get("enabled"):
                ctx["geofence_rule"] = (
                    f"HARD GEOFENCE ACTIVE ({geo.get('label')}): ONLY stay inside {geo.get('allowed_rooms')} "
                    f"with U >= {geo.get('min_u_m')}m. NEVER command Beni west of U={geo.get('min_u_m')}m or into hallway/bedrooms!"
                )
            prompt = f"{DIRECT_INSTRUCT_PROMPT}\n\nLive robot context:\n{json.dumps(ctx, separators=(',', ':'))}"
            parsed, meta = await self._call_neon_vision(
                prompt_text=prompt, images=images, max_tokens=700, timeout_s=45.0, purpose="command"
            )
            if parsed is None:
                self._record_event("command_error", f"LLM plan failed for '{text[:60]}': {meta.get('error')}")
                return {"ok": False, **meta}

            # Sanitize & safety-clamp every emitted step
            allowed_cmds = {"stand", "sit", "turn", "move", "go_to_uv", "scan_360", "start_patrol", "stop_patrol", "beep", "wait"}
            clean_steps: list[dict[str, Any]] = []
            for raw_st in (parsed.get("steps") or [])[:4]:
                if not isinstance(raw_st, dict):
                    continue
                cmd = str(raw_st.get("cmd") or "").strip().lower()
                if cmd not in allowed_cmds:
                    continue
                args = dict(raw_st.get("args") or {}) if isinstance(raw_st.get("args"), dict) else {}
                if cmd == "turn":
                    args["degrees"] = round(_clamp(float(args.get("degrees", 0.0)), -180.0, 180.0), 1)
                elif cmd == "move":
                    d = str(args.get("direction") or "forward").strip().lower()
                    args["direction"] = "backward" if d in ("back", "backward", "reverse") else "forward"
                    args["distance_m"] = round(_clamp(float(args.get("distance_m", 0.5)), 0.15, 1.10), 2)
                    args["high_clearance"] = args.get("high_clearance") is True
                elif cmd == "go_to_uv":
                    tu = float(args.get("u_m", 0.0))
                    tv = float(args.get("v_m", 0.0))
                    tx, ty = _uv_to_world(tu, tv, axis_deg)
                    args["u_m"] = round(tu, 2)
                    args["v_m"] = round(tv, 2)
                    args["x_m"] = round(tx, 2)
                    args["y_m"] = round(ty, 2)
                clean_steps.append({"cmd": cmd, "args": args})

            plan = {
                "ok": True,
                "ts": round(time.time(), 2),
                "instruction": text,
                "route": "system2_llm",
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "latency_ms": meta.get("latency_ms", 0.0),
                "reasoning_tokens": meta.get("reasoning_tokens", 0),
                "understood_goal": str(parsed.get("understood_goal") or text),
                "reasoning": str(parsed.get("reasoning") or ""),
                "spoken_reply": str(parsed.get("spoken_reply") or ""),
                "geofence_ok": bool(parsed.get("geofence_ok", True)),
                "steps": clean_steps,
            }
            with self._lock:
                self._command_calls += 1
                self._last_command_plan = plan
            self._record_event(
                "llm_command",
                f"Planned {len(clean_steps)} steps ({meta.get('latency_ms', 0):.0f}ms) for '{text[:60]}': {plan['spoken_reply'][:90]}",
            )
            return plan
        finally:
            with self._lock:
                self._inflight_command = False

    async def consolidate_saved_keyframes(
        self,
        *,
        capture_dir: Path | None = None,
        max_views: int = 8,
    ) -> dict[str, Any]:
        """Run a multi-view System-2 consolidation pass over saved pose-tagged keyframes."""
        if not self.enabled:
            return {"ok": False, "error": "system2_disabled"}
        cdir = Path(capture_dir) if capture_dir is not None else (
            self.floorplan_store.capture_dir if self.floorplan_store is not None else None
        )
        if cdir is None or not cdir.is_dir():
            return {"ok": False, "error": "capture_dir_missing"}

        # Select angularly diverse high-inlier keyframes
        records: list[dict[str, Any]] = []
        for jp in sorted(cdir.glob("*.json")):
            img_p = jp.with_suffix(".jpg")
            if not img_p.is_file():
                continue
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
                d["_jpg"] = img_p
                records.append(d)
            except Exception:
                continue
        if not records:
            return {"ok": False, "error": "no_keyframes_found"}

        # Bucket by 45-degree compass octant and pick highest-inlier frame per octant
        fp_snap = self.floorplan_store.snapshot() if self.floorplan_store is not None else {}
        axis_deg = float(fp_snap.get("house_axis_deg") or 0.0)
        by_octant: dict[int, dict[str, Any]] = {}
        for r in records:
            yaw = math.radians(float(r.get("yaw_deg", 0.0)))
            du, dv = _world_to_uv(math.cos(yaw), math.sin(yaw), axis_deg)
            bearing = (math.degrees(math.atan2(du, dv)) + 360.0) % 360.0
            octant = int(((bearing + 22.5) % 360.0) // 45.0)
            prev = by_octant.get(octant)
            if prev is None or int(r.get("inliers", 0)) > int(prev.get("inliers", 0)):
                by_octant[octant] = r

        chosen = [by_octant[k] for k in sorted(by_octant)][: max(1, int(max_views))]
        cam_list = []
        images: list[tuple[str, bytes]] = []
        for idx, r in enumerate(chosen, start=1):
            cam_list.append(
                {
                    "label": f"C{idx}",
                    "x_m": float(r.get("x_m", 0.0)),
                    "y_m": float(r.get("y_m", 0.0)),
                    "yaw_deg": float(r.get("yaw_deg", 0.0)),
                    "ekf_initialized": True,
                    "room": str(r.get("room") or "living room"),
                }
            )

        map_png = await asyncio.to_thread(render_mini_camera_map_png, fp_snap, cameras=cam_list, width=540, height=460)
        images.append(("image/png", map_png))
        for r in chosen:
            small = await asyncio.to_thread(_resize_jpeg_for_vlm, r["_jpg"].read_bytes(), max_width=448, quality=76)
            images.append(("image/jpeg", small))

        ctx_json = self._build_floorplan_context_summary(fp_snap, cam_list)
        prompt = (
            f"{BACKGROUND_SPATIAL_PROMPT}\n\n"
            f"Multi-view consolidation across {len(chosen)} pose-tagged keyframes (C1..C{len(chosen)}). "
            f"Be thorough in auditing ALL visible windows, doors, duplicate furniture, floor zones, and passages.\n\n"
            f"Current floorplan & camera context (UV meters):\n{ctx_json}"
        )

        parsed, meta = await self._call_neon_vision(
            prompt_text=prompt, images=images, max_tokens=1600, timeout_s=95.0, purpose="manual"
        )
        if parsed is None:
            return {"ok": False, **meta}

        applied = {}
        if self.floorplan_store is not None and hasattr(self.floorplan_store, "apply_system2_update"):
            applied = self.floorplan_store.apply_system2_update(
                parsed,
                source_model=f"{self.model}:{self.reasoning_effort}",
                trigger_reason=f"consolidate_{len(chosen)}_views",
            )
        with self._lock:
            self._bg_calls += 1
            self._last_scene_note = str(parsed.get("scene_note") or "")
            self._last_bg_result = {
                "ts": round(time.time(), 2),
                "trigger": f"consolidate_{len(chosen)}_views",
                "latency_ms": meta.get("latency_ms", 0.0),
                "reasoning_tokens": meta.get("reasoning_tokens", 0),
                "room": parsed.get("room"),
                "scene_note": parsed.get("scene_note"),
                "removals": parsed.get("audit_removals"),
                "passages": parsed.get("verified_passages"),
                "hazards": parsed.get("robot_hazards"),
                "blind_spot_target": parsed.get("blind_spot_target"),
            }
        self._record_event(
            "consolidation",
            f"Consolidated {len(chosen)} views ({meta.get('latency_ms', 0):.0f} ms): pruned={applied.get('pruned_counts')}",
        )
        out = {
            "ok": True,
            "views_used": len(chosen),
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            **meta,
            "result": parsed,
            "applied": applied,
        }
        if self._on_spatial_update is not None:
            try:
                await self._on_spatial_update(out)
            except Exception:
                pass
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            vp = self._last_sent_vp
            return {
                "enabled": self.enabled,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "api_base": self.api_base,
                "inflight_background": self._inflight_bg,
                "inflight_unstick": self._inflight_unstick,
                "inflight_command": self._inflight_command,
                "min_yaw_delta_deg": self.min_yaw_delta_deg,
                "min_pos_delta_m": self.min_pos_delta_m,
                "min_interval_s": self.min_interval_s,
                "background_calls": self._bg_calls,
                "background_errors": self._bg_errors,
                "unstick_calls": self._unstick_calls,
                "unstick_errors": self._unstick_errors,
                "command_calls": self._command_calls,
                "last_command_plan": self._last_command_plan,
                "last_latency_ms": self._last_latency_ms,
                "last_reasoning_tokens": self._last_reasoning_tokens,
                "last_scene_note": self._last_scene_note,
                "last_error": self._last_error,
                "last_viewpoint": (
                    {
                        "x_m": round(vp.x_m, 2),
                        "y_m": round(vp.y_m, 2),
                        "yaw_deg": round(vp.yaw_deg, 1),
                        "ekf_initialized": vp.ekf_initialized,
                        "room": vp.room,
                    }
                    if vp is not None
                    else None
                ),
                "last_spatial_result": self._last_bg_result,
                "last_unstick_result": self._last_unstick_result,
                "recent_events": list(self._events)[-10:],
                "budget": self.budget.snapshot(),
            }
