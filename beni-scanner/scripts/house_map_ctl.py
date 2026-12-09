#!/usr/bin/env python3
"""Whole-house mapping controller for Beni via beni-droid HTTP API (127.0.0.1:8485).

Captures multi-room 360-degree sweeps + continuous transit frames, tracks optical-flow + IMU
pose, computes Depth Anything V2 local wall rays, and saves labeled contact sheets for
vision-guided whole-house exploration & architectural floor plan generation.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_URL = "http://127.0.0.1:8485"
SCAN_ROOT = Path(os.environ.get("BENI_SCAN_ROOT", "") or Path(__file__).resolve().parents[1] / "scans" / "house-map-20261122")
_DEPTH_ONNX_GLOB = "~/.cache/huggingface/hub/models--onnx-community--depth-anything-v2-small/snapshots/*/onnx/model_quantized.onnx"
_DEPTH_SESS: Any = None
_DEPTH_INPUT_NAME: str | None = None
_DEPTH_INIT_TRIED = False


def _get_depth_session() -> tuple[Any, str | None]:
    global _DEPTH_SESS, _DEPTH_INPUT_NAME, _DEPTH_INIT_TRIED
    if _DEPTH_INIT_TRIED:
        return _DEPTH_SESS, _DEPTH_INPUT_NAME
    _DEPTH_INIT_TRIED = True
    try:
        import glob as _glob
        import os as _os
        import onnxruntime as ort

        matches = sorted(_glob.glob(_os.path.expanduser(_DEPTH_ONNX_GLOB)))
        if not matches:
            return None, None
        _DEPTH_SESS = ort.InferenceSession(matches[-1], providers=["CPUExecutionProvider"])
        _DEPTH_INPUT_NAME = _DEPTH_SESS.get_inputs()[0].name
    except Exception:
        _DEPTH_SESS = None
        _DEPTH_INPUT_NAME = None
    return _DEPTH_SESS, _DEPTH_INPUT_NAME


def assess_doorway_frame(jpg_bytes: bytes, use_depth: bool = True) -> dict[str, Any]:
    """Classify whether a doorway directly ahead is open, closed, or floor-obstructed.

    Used before stepping through portals so Beni detects doors people recently shut
    (or floor clutter like laundry piles) instead of pushing into them.
    """
    bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"state": "unknown", "passable": False, "confidence": 0.0, "reason": "decode_failed"}

    gray = cv2.cvtColor(cv2.resize(bgr, (320, 240)), cv2.COLOR_BGR2GRAY)
    center = gray[50:190, 96:224]
    floor = gray[175:235, 80:240]
    edges_c = cv2.Canny(center, 40, 110)

    std_c = float(center.std())
    lap_c = float(cv2.Laplacian(center, cv2.CV_64F).var())
    edge_density = float((edges_c > 0).mean())
    floor_mean = float(floor.mean())
    floor_std = float(floor.std())

    metrics: dict[str, Any] = {
        "center_std": round(std_c, 2),
        "center_laplacian": round(lap_c, 2),
        "center_edge_density": round(edge_density, 4),
        "floor_mean": round(floor_mean, 2),
        "floor_std": round(floor_std, 2),
    }

    # 1) Immediate close flat door panel right in front of the camera (e.g. door shut in front of Beni)
    if std_c < 9.0 and edge_density < 0.008:
        return {
            "state": "closed",
            "passable": False,
            "confidence": 0.96,
            "reason": "flat_close_door_surface",
            "metrics": metrics,
        }

    # 2) Low dark floor obstruction directly in corridor threshold (e.g. laundry pile / mat / object)
    if floor_mean < 45.0 and floor_std < 8.0 and lap_c < 35.0:
        return {
            "state": "obstructed",
            "passable": False,
            "confidence": 0.84,
            "reason": "floor_threshold_obstructed",
            "metrics": metrics,
        }

    # 3) Depth Anything V2 disparity check: open doorways have deeper (lower disparity) centers than jambs
    if use_depth:
        sess, inp_name = _get_depth_session()
        if sess is not None and inp_name is not None:
            rgb = cv2.cvtColor(cv2.resize(bgr, (518, 518)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]
            disp = sess.run(None, {inp_name: x})[0][0]
            c_patch = disp[150:390, 175:345]
            s_patch = np.concatenate([disp[150:390, :110].ravel(), disp[150:390, 408:].ravel()])
            f_patch = disp[390:500, 140:378]
            c_med = float(np.median(c_patch))
            s_med = float(np.median(s_patch))
            f_med = float(np.median(f_patch))
            c_over_s = c_med / max(1e-3, s_med)
            metrics.update({
                "depth_center_disp": round(c_med, 3),
                "depth_sides_disp": round(s_med, 3),
                "depth_floor_disp": round(f_med, 3),
                "depth_center_to_sides": round(c_over_s, 3),
            })
            if c_med >= 2.3 and c_over_s >= 0.85:
                return {
                    "state": "closed",
                    "passable": False,
                    "confidence": 0.88,
                    "reason": "coplanar_close_door_depth",
                    "metrics": metrics,
                }
            if c_med <= 1.9 and c_over_s <= 0.78:
                return {
                    "state": "open",
                    "passable": True,
                    "confidence": 0.90,
                    "reason": "open_depth_corridor",
                    "metrics": metrics,
                }

    return {
        "state": "open",
        "passable": True,
        "confidence": 0.65,
        "reason": "clear_texture_heuristic",
        "metrics": metrics,
    }


def record_door_observation(
    sess: dict[str, Any],
    door_id: str,
    state: str,
    connects: list[str] | None = None,
    note: str = "",
    frame: str = "",
    confidence: float = 0.9,
) -> dict[str, Any]:
    """Update dynamic door portal state in session.json, flagging state flips and revisit needs."""
    doors = sess.setdefault("doors", {})
    now = time.time()
    portal = doors.get(door_id)
    if portal is None:
        portal = {
            "door_id": door_id,
            "connects": connects or [],
            "state": state,
            "dynamic": False,
            "revisit_needed": state in ("closed", "obstructed"),
            "first_seen_ts": now,
            "last_seen_ts": now,
            "observations": [],
        }
        doors[door_id] = portal
    else:
        if connects and not portal.get("connects"):
            portal["connects"] = connects
        prev_state = portal.get("state")
        if prev_state and prev_state != "unknown" and state != "unknown" and prev_state != state:
            portal["dynamic"] = True
        portal["state"] = state
        portal["last_seen_ts"] = now
        if state in ("closed", "obstructed"):
            portal["revisit_needed"] = True

    portal["observations"].append({
        "ts": now,
        "state": state,
        "confidence": round(float(confidence), 2),
        "note": note,
        "frame": frame,
    })
    return portal


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 12.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def grab_frame(timeout: float = 5.0) -> bytes:
    with urllib.request.urlopen(f"{BASE_URL}/api/video.mjpg", timeout=timeout) as r:
        buf = b""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and len(buf) < 900_000:
            chunk = r.read(16384)
            if not chunk:
                break
            buf += chunk
            s = buf.find(b"\xff\xd8")
            if s != -1:
                e = buf.find(b"\xff\xd9", s + 2)
                if e != -1:
                    return buf[s : e + 2]
    raise RuntimeError("Timed out reading JPEG frame from /api/video.mjpg")


def get_telemetry() -> dict[str, Any]:
    st = _http_json("/api/state", timeout=5.0)
    t = st.get("telemetry") or {}
    return {
        "connected": bool(t.get("connected")),
        "physical": bool(t.get("physical")),
        "battery_soc": t.get("battery_soc"),
        "posture": t.get("posture"),
        "robot_state": t.get("robot_state"),
        "mission": t.get("mission"),
        "yaw_deg": float(t.get("yaw_deg") or 0.0),
        "pitch_deg": float(t.get("pitch_deg") or 0.0),
        "roll_deg": float(t.get("roll_deg") or 0.0),
        "pos_x_m": float(t.get("pos_x_m") or 0.0),
        "pos_y_m": float(t.get("pos_y_m") or 0.0),
        "rtt_ms": t.get("rtt_ms"),
        "video_fps": t.get("video_fps"),
        "obstacle_cm": t.get("obstacle_cm"),
        "targets": t.get("targets") or [],
        "pose": (st.get("world") or {}).get("pose") or {},
    }


def estimate_yaw_delta_deg(jpg_a: bytes, jpg_b: bytes, hfov_deg: float = 68.0) -> float:
    """Estimate horizontal camera yaw change (deg, +CW/right, -CCW/left) via robust median optical flow."""
    a = cv2.imdecode(np.frombuffer(jpg_a, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    b = cv2.imdecode(np.frombuffer(jpg_b, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return 0.0
    a = cv2.resize(a, (320, 240))
    b = cv2.resize(b, (320, 240))
    # Use upper/middle 70% of image (walls/doors/furniture, avoiding close floor carpet)
    roi_a = a[15:185, :]
    roi_b = b[15:185, :]
    pts = cv2.goodFeaturesToTrack(roi_a, maxCorners=120, qualityLevel=0.01, minDistance=8)
    if pts is None or len(pts) < 8:
        # Phase correlation fallback
        (dx, _dy), resp = cv2.phaseCorrelate(np.float32(roi_a), np.float32(roi_b))
        if resp < 0.05:
            return 0.0
        return float(-dx / 320.0 * hfov_deg)
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(roi_a, roi_b, pts, None, winSize=(21, 21), maxLevel=3)
    good = (status.ravel() == 1)
    if good.sum() < 6:
        return 0.0
    dxs = (nxt[good, 0, 0] - pts[good, 0, 0])
    # If camera turns RIGHT (+CW), scene pixels shift LEFT (dx < 0)
    med_dx = float(np.median(dxs))
    return float(-med_dx / 320.0 * hfov_deg)


def make_contact_sheet(images: list[tuple[str, bytes]], out_path: Path, cols: int = 4, cell_w: int = 360, cell_h: int = 270) -> None:
    if not images:
        return
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, jpg) in enumerate(images):
        r, c = divmod(idx, cols)
        im = Image.open(io.BytesIO(jpg)).convert("RGB").resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        sheet.paste(im, (c * cell_w, r * cell_h))
        # Label bar
        x0, y0 = c * cell_w, r * cell_h
        draw.rectangle([x0, y0, x0 + cell_w, y0 + 24], fill=(10, 14, 24))
        draw.text((x0 + 6, y0 + 5), label[:46], fill=(235, 245, 255))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(55, 70, 95), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=84)


def load_session() -> dict[str, Any]:
    SCAN_ROOT.mkdir(parents=True, exist_ok=True)
    p = SCAN_ROOT / "session.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "scan_id": SCAN_ROOT.name,
        "started_at": time.time(),
        "heading_deg": 0.0,  # 0 = initial facing direction (cupboards); +CW (right), -CCW (left)
        "x_m": 0.0,          # +X = initial forward, +Y = initial right
        "y_m": 0.0,
        "stations": [],
        "moves": [],
        "raw_frame_count": 0,
    }


def save_session(sess: dict[str, Any]) -> None:
    p = SCAN_ROOT / "session.json"
    p.write_text(json.dumps(sess, indent=2), encoding="utf-8")


def save_raw_frame(sess: dict[str, Any], jpg: bytes, tag: str, tel: dict[str, Any]) -> str:
    raw_dir = SCAN_ROOT / "raw_frames"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sess["raw_frame_count"] = int(sess.get("raw_frame_count", 0)) + 1
    idx = sess["raw_frame_count"]
    fname = f"frame_{idx:04d}_{tag}.jpg"
    (raw_dir / fname).write_bytes(jpg)
    meta_path = SCAN_ROOT / "raw_frames_meta.jsonl"
    rec = {
        "index": idx,
        "filename": fname,
        "tag": tag,
        "ts": time.time(),
        "x_m": round(float(sess["x_m"]), 3),
        "y_m": round(float(sess["y_m"]), 3),
        "heading_deg": round(float(sess["heading_deg"]) % 360.0, 1),
        "imu_yaw_deg": round(float(tel.get("yaw_deg") or 0.0), 1),
        "pitch_deg": round(float(tel.get("pitch_deg") or 0.0), 1),
        "roll_deg": round(float(tel.get("roll_deg") or 0.0), 1),
        "battery_soc": tel.get("battery_soc"),
        "rtt_ms": tel.get("rtt_ms"),
    }
    with meta_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return fname


def ensure_standing() -> dict[str, Any]:
    tel = get_telemetry()
    if tel.get("posture") == "BALANCING":
        return tel
    _http_json("/api/action", {"cmd": "stand", "args": {"force": True}, "beep_style": "affirmative", "subtitle": "Standing for map"}, timeout=10.0)
    for _ in range(16):
        time.sleep(0.35)
        tel = get_telemetry()
        if tel.get("posture") == "BALANCING":
            return tel
    return tel


def cmd_stand() -> None:
    tel = ensure_standing()
    print(json.dumps({"telemetry": tel}, indent=2))


def cmd_sit() -> None:
    res = _http_json("/api/action", {"cmd": "sit", "args": {}, "beep_style": "sleepy", "subtitle": "Resting"}, timeout=10.0)
    time.sleep(1.5)
    print(json.dumps({"action": res, "telemetry": get_telemetry()}, indent=2))


def cmd_sweep(station_id: str, steps: int, rx: float, turn_dur: float, height: float | None, room_hint: str) -> None:
    sess = load_session()
    st_dir = SCAN_ROOT / "stations" / station_id
    st_dir.mkdir(parents=True, exist_ok=True)
    frames_info: list[dict[str, Any]] = []
    sheet_items: list[tuple[str, bytes]] = []

    start_heading = float(sess["heading_deg"])
    cum_yaw = 0.0
    prev_jpg: bytes | None = None

    ensure_standing()
    for i in range(steps):
        if i > 0:
            tel_pre = get_telemetry()
            if tel_pre.get("posture") != "BALANCING":
                ensure_standing()
            jog_payload: dict[str, Any] = {"lx": rx, "ly": 0.0, "rx": 0.0, "duration_s": turn_dur}
            if height is not None:
                jog_payload["height"] = height
            res = _http_json("/api/drive/jog", jog_payload, timeout=10.0)
            if not res.get("ok"):
                print(f"WARN jog step {i} blocked: {res}", file=sys.stderr)
                break
            time.sleep(0.58)

        jpg = grab_frame()
        tel = get_telemetry()
        dyaw = 0.0
        if prev_jpg is not None:
            dyaw = estimate_yaw_delta_deg(prev_jpg, jpg)
            # If optical flow gets saturated on big turn, fallback to calibrated nominal ~30 deg/step
            if abs(dyaw) < 2.0 and abs(rx) > 0.3:
                dyaw = (360.0 / steps) * (1.0 if rx > 0 else -1.0)
        cum_yaw += dyaw
        sess["heading_deg"] = (start_heading + cum_yaw) % 360.0
        prev_jpg = jpg

        fname = f"s_{i:02d}_h{int(round(sess['heading_deg'])) % 360:03d}.jpg"
        (st_dir / fname).write_bytes(jpg)
        raw_name = save_raw_frame(sess, jpg, f"{station_id}_s{i:02d}", tel)
        frames_info.append({
            "step": i,
            "filename": fname,
            "raw_filename": raw_name,
            "heading_deg": round(sess["heading_deg"], 1),
            "dyaw_deg": round(dyaw, 1),
            "imu_yaw_deg": round(tel["yaw_deg"], 1),
            "pitch_deg": round(tel["pitch_deg"], 1),
            "roll_deg": round(tel["roll_deg"], 1),
            "rtt_ms": tel["rtt_ms"],
        })
        sheet_items.append((f"#{i:02d} hdg={sess['heading_deg']:.0f}° (d={dyaw:+.0f}°) bat={tel['battery_soc']}%", jpg))

        # Stop early if we've cleanly completed >= 355 deg rotation
        if i >= 8 and abs(cum_yaw) >= 355.0:
            break

    sheet_path = st_dir / "contact_sheet.jpg"
    make_contact_sheet(sheet_items, sheet_path, cols=4)

    station_rec = {
        "station_id": station_id,
        "room_hint": room_hint,
        "ts": time.time(),
        "x_m": round(float(sess["x_m"]), 3),
        "y_m": round(float(sess["y_m"]), 3),
        "start_heading_deg": round(start_heading, 1),
        "end_heading_deg": round(sess["heading_deg"], 1),
        "total_yaw_deg": round(cum_yaw, 1),
        "frame_count": len(frames_info),
        "contact_sheet": str(sheet_path),
        "frames": frames_info,
    }
    sess["stations"].append(station_rec)
    save_session(sess)
    print(json.dumps({
        "station_id": station_id,
        "x_m": station_rec["x_m"],
        "y_m": station_rec["y_m"],
        "total_yaw_deg": station_rec["total_yaw_deg"],
        "end_heading_deg": station_rec["end_heading_deg"],
        "frames": len(frames_info),
        "contact_sheet": str(sheet_path),
        "telemetry": get_telemetry(),
    }, indent=2))


def cmd_move(
    ly: float,
    lx: float,
    rx: float,
    dur: float,
    height: float | None,
    label: str,
    est_speed_mps: float,
    door_id: str | None = None,
    check_door: bool = False,
) -> None:
    sess = load_session()
    ensure_standing()
    jpg_before = grab_frame()
    tel_before = get_telemetry()
    raw_start = save_raw_frame(sess, jpg_before, f"mv_{label}_start", tel_before)

    # Dynamic door-state pre-transit gate: verify doorway is still open before stepping forward!
    if (check_door or door_id) and ly > 0.05:
        door_check = assess_doorway_frame(jpg_before, use_depth=True)
        if door_id:
            record_door_observation(
                sess,
                door_id=door_id,
                state=door_check["state"],
                note=f"pre-transit check before {label}: {door_check['reason']}",
                frame=raw_start,
                confidence=float(door_check.get("confidence", 0.8)),
            )
            save_session(sess)
        if not door_check.get("passable", True):
            print(json.dumps({
                "ok": False,
                "blocked_by_door": True,
                "door_id": door_id,
                "door_check": door_check,
                "x_m": round(sess["x_m"], 3),
                "y_m": round(sess["y_m"], 3),
                "heading_deg": round(sess["heading_deg"], 1),
                "telemetry": tel_before,
            }, indent=2))
            return

    # Background frame grabber during transit for dense COLMAP overlap!
    transit_jpgs: list[tuple[str, bytes]] = [(f"START hdg={sess['heading_deg']:.0f}°", jpg_before)]
    stop_ev = threading.Event()

    def _grab_loop() -> None:
        k = 0
        while not stop_ev.is_set():
            time.sleep(0.38)
            if stop_ev.is_set():
                break
            try:
                j = grab_frame(timeout=2.0)
                k += 1
                transit_jpgs.append((f"MID #{k}", j))
            except Exception:
                pass

    th = threading.Thread(target=_grab_loop, daemon=True)
    th.start()
    try:
        payload: dict[str, Any] = {"lx": lx, "ly": ly, "rx": rx, "duration_s": dur}
        if height is not None:
            payload["height"] = height
        res = _http_json("/api/drive/jog", payload, timeout=15.0)
    finally:
        stop_ev.set()
        th.join(timeout=2.0)

    time.sleep(0.55)
    jpg_after = grab_frame()
    tel_after = get_telemetry()
    dyaw = estimate_yaw_delta_deg(jpg_before, jpg_after)
    if abs(rx) > 0.25 and abs(dyaw) < 2.0:
        dyaw = rx * dur * 78.0
    sess["heading_deg"] = (float(sess["heading_deg"]) + dyaw) % 360.0

    # Estimate linear displacement along current heading
    hdg_rad = math.radians(float(sess["heading_deg"]))
    fwd_m = ly * est_speed_mps * dur if res.get("ok") else 0.0
    str_m = lx * (est_speed_mps * 0.65) * dur if res.get("ok") else 0.0
    dx = fwd_m * math.cos(hdg_rad) - str_m * math.sin(hdg_rad)
    dy = fwd_m * math.sin(hdg_rad) + str_m * math.cos(hdg_rad)
    sess["x_m"] = float(sess["x_m"]) + dx
    sess["y_m"] = float(sess["y_m"]) + dy

    for idx_t, (lbl_t, jb) in enumerate(transit_jpgs[1:], start=1):
        save_raw_frame(sess, jb, f"mv_{label}_m{idx_t}", tel_after)
    save_raw_frame(sess, jpg_after, f"mv_{label}_end", tel_after)
    transit_jpgs.append((f"END hdg={sess['heading_deg']:.0f}° ({sess['x_m']:.2f},{sess['y_m']:.2f})", jpg_after))

    mv_sheet = SCAN_ROOT / "moves" / f"{len(sess['moves'])+1:03d}_{label}.jpg"
    make_contact_sheet(transit_jpgs[-4:], mv_sheet, cols=min(4, max(2, len(transit_jpgs[-4:]))))

    sess["moves"].append({
        "index": len(sess["moves"]) + 1,
        "label": label,
        "ly": ly,
        "lx": lx,
        "rx": rx,
        "dur": dur,
        "ok": bool(res.get("ok")),
        "dyaw_deg": round(dyaw, 1),
        "dx_m": round(dx, 3),
        "dy_m": round(dy, 3),
        "x_m": round(sess["x_m"], 3),
        "y_m": round(sess["y_m"], 3),
        "heading_deg": round(sess["heading_deg"], 1),
        "sheet": str(mv_sheet),
    })
    save_session(sess)
    print(json.dumps({
        "ok": res.get("ok"),
        "x_m": round(sess["x_m"], 3),
        "y_m": round(sess["y_m"], 3),
        "heading_deg": round(sess["heading_deg"], 1),
        "dyaw_deg": round(dyaw, 1),
        "sheet": str(mv_sheet),
        "telemetry": tel_after,
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("stand")
    sub.add_parser("sit")
    sp = sub.add_parser("sweep")
    sp.add_argument("station_id")
    sp.add_argument("--steps", type=int, default=14)
    sp.add_argument("--rx", type=float, default=0.78)
    sp.add_argument("--turn-dur", type=float, default=0.44)
    sp.add_argument("--height", type=float, default=0.62)
    sp.add_argument("--room", default="")
    mp = sub.add_parser("move")
    mp.add_argument("--ly", type=float, default=0.0)
    mp.add_argument("--lx", type=float, default=0.0)
    mp.add_argument("--rx", type=float, default=0.0)
    mp.add_argument("--dur", type=float, default=0.9)
    mp.add_argument("--height", type=float, default=0.65)
    mp.add_argument("--label", default="step")
    mp.add_argument("--speed", type=float, default=0.42)
    mp.add_argument("--door", default=None, help="Portal ID to verify open before forward transit")
    mp.add_argument("--check-door", action="store_true", help="Visually verify doorway clearance before forward transit")
    cdp = sub.add_parser("check-door")
    cdp.add_argument("--image", default=None, help="Inspect an existing JPEG instead of live camera")
    cdp.add_argument("--door", default=None, help="Optional portal ID to log into session.json")
    cdp.add_argument("--connects", default="", help="Comma-separated room names connected by this door")
    cdp.add_argument("--note", default="")
    cdp.add_argument("--no-depth", action="store_true")
    sub.add_parser("doors")
    args = ap.parse_args()

    if args.cmd == "status":
        print(json.dumps({"telemetry": get_telemetry(), "session": load_session()}, indent=2))
    elif args.cmd == "stand":
        cmd_stand()
    elif args.cmd == "sit":
        cmd_sit()
    elif args.cmd == "sweep":
        cmd_sweep(args.station_id, args.steps, args.rx, args.turn_dur, args.height, args.room)
    elif args.cmd == "move":
        cmd_move(args.ly, args.lx, args.rx, args.dur, args.height, args.label, args.speed, door_id=args.door, check_door=args.check_door)
    elif args.cmd == "check-door":
        jpg = Path(args.image).read_bytes() if args.image else grab_frame()
        res = assess_doorway_frame(jpg, use_depth=not args.no_depth)
        if args.door:
            sess = load_session()
            connects = [c.strip() for c in args.connects.split(",") if c.strip()]
            portal = record_door_observation(
                sess,
                door_id=args.door,
                state=res["state"],
                connects=connects,
                note=args.note or res["reason"],
                frame=str(args.image or "live"),
                confidence=float(res.get("confidence", 0.8)),
            )
            save_session(sess)
            res["portal"] = portal
        print(json.dumps(res, indent=2))
    elif args.cmd == "doors":
        sess = load_session()
        doors = sess.get("doors") or {}
        revisit = [k for k, v in doors.items() if v.get("revisit_needed")]
        print(json.dumps({"doors": doors, "revisit_queue": revisit}, indent=2))


if __name__ == "__main__":
    main()
