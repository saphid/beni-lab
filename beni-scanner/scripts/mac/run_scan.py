import asyncio
import io
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from nebi_cockpit.schemas import ConnectionSwitchBody

from beni_scanner.robot_link import RobotLinkManager
from beni_scanner.scanner import RoomScannerEngine, ScanConfig

OUT_DIR = Path(os.environ.get("BENI_MAC_SCAN_DIR", "") or Path.home() / "beni-mac-scan") / "out"
SCANS_DIR = OUT_DIR / "scans"
SHOTS_DIR = OUT_DIR / "shots"
SCANS_DIR.mkdir(parents=True, exist_ok=True)
SHOTS_DIR.mkdir(parents=True, exist_ok=True)


def mean_diff(a_bytes: bytes | None, b_bytes: bytes | None) -> float | None:
    if not a_bytes or not b_bytes:
        return None
    ia = Image.open(io.BytesIO(a_bytes)).convert("RGB")
    ib = Image.open(io.BytesIO(b_bytes)).convert("RGB")
    if ia.size != ib.size:
        ib = ib.resize(ia.size)
    diff = ImageChops.difference(ia, ib)
    return round(sum(ImageStat.Stat(diff).mean) / 3.0, 2)


async def nudge(client, *, lx=0.0, ly=0.0, rx=0.0, ry=0.0, dur=1.0):
    end_t = asyncio.get_running_loop().time() + dur
    try:
        while asyncio.get_running_loop().time() < end_t and client.connected:
            client.motion.set_axes(lx=lx, ly=ly, rx=rx, ry=ry)
            await asyncio.sleep(0.05)
    finally:
        if client.connected:
            client.motion.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0)


async def wait_frame(link: RobotLinkManager, timeout: float = 8.0) -> bytes | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        jpg = link.video_hub.latest_jpeg
        if jpg and len(jpg) > 1000:
            return jpg
        await asyncio.sleep(0.15)
    return None


async def main() -> int:
    summary: dict = {
        "started_at": time.time(),
        "connected": False,
        "video_frames_received": False,
        "diffs": {},
        "moved": False,
        "scan_id": None,
        "errors": [],
    }
    link = RobotLinkManager(start_simulator=False)
    engine = RoomScannerEngine(link, SCANS_DIR)
    await link.startup()
    try:
        # 1. Connect via direct UCP (retries in case DHCP/ARP settles slowly)
        connected = False
        for attempt in range(1, 4):
            try:
                print(f"[scan] connect attempt {attempt} to 192.168.7.1 ...", flush=True)
                st = await link._connect_direct_ucp(
                    ConnectionSwitchBody(flow="softap", host="192.168.7.1", auto_reconnect=False)
                )
                connected = True
                summary["connected"] = True
                summary["connect_status"] = st.get("connection")
                print(f"[scan] connected on attempt {attempt}", flush=True)
                break
            except Exception as exc:
                msg = f"connect attempt {attempt} failed: {exc!r}"
                print(f"[scan] {msg}", flush=True)
                summary["errors"].append(msg)
                await asyncio.sleep(2.0)

        if not connected:
            return 1

        client = link.require_client()

        # 2. Wait for live video
        t0 = await wait_frame(link, timeout=8.0)
        if not t0:
            summary["errors"].append("No live H.265 video frame decoded within 8s")
            print("[scan] no video frame within 8s", flush=True)
            return 2

        summary["video_frames_received"] = True
        (SHOTS_DIR / "t0_before.jpg").write_bytes(t0)
        print(f"[scan] captured t0_before.jpg ({len(t0)} bytes)", flush=True)

        # 3. Test stand(force=True)
        print("[scan] testing stand(force=True) ...", flush=True)
        try:
            await client.motion.stand(force=True)
        except Exception as exc:
            summary["errors"].append(f"stand error: {exc!r}")
        await asyncio.sleep(3.5)
        t1 = link.video_hub.latest_jpeg
        if t1:
            (SHOTS_DIR / "t1_after_stand.jpg").write_bytes(t1)
        d_stand = mean_diff(t0, t1)
        summary["diffs"]["stand"] = d_stand
        print(f"[scan] diff after stand: {d_stand}", flush=True)

        # 4. Test gentle yaw turn
        print("[scan] testing yaw right (rx=0.55, 1.2s) ...", flush=True)
        await nudge(client, rx=0.55, dur=1.2)
        await asyncio.sleep(0.5)
        t2 = link.video_hub.latest_jpeg
        if t2:
            (SHOTS_DIR / "t2_after_yaw.jpg").write_bytes(t2)
        d_yaw = mean_diff(t1 or t0, t2)
        summary["diffs"]["yaw"] = d_yaw
        print(f"[scan] diff after yaw: {d_yaw}", flush=True)

        # 5. Test gentle gimbal pitch
        print("[scan] testing gimbal tilt (ry=0.80, 0.8s) ...", flush=True)
        await nudge(client, ry=0.80, dur=0.8)
        await asyncio.sleep(0.4)
        t3 = link.video_hub.latest_jpeg
        if t3:
            (SHOTS_DIR / "t3_after_tilt.jpg").write_bytes(t3)
        d_tilt = mean_diff(t2 or t1 or t0, t3)
        summary["diffs"]["tilt"] = d_tilt
        print(f"[scan] diff after tilt: {d_tilt}", flush=True)
        await nudge(client, ry=-0.80, dur=0.8)
        await asyncio.sleep(0.3)

        # Check video & robot telemetry stats
        try:
            st_now = link.status_dict()
            summary["video_stats"] = st_now.get("video")
            summary["robot_state"] = st_now.get("robot")
        except Exception:
            pass

        max_motion_diff = max([v for v in (d_stand, d_yaw, d_tilt) if v is not None] or [0.0])
        summary["moved"] = max_motion_diff >= 7.5
        print(f"[scan] max_motion_diff={max_motion_diff} -> moved={summary['moved']}", flush=True)

        # 6. Run real RoomScannerEngine capture
        if summary["moved"]:
            print("[scan] Beni moved! Starting 8-step 360 panorama scan ...", flush=True)
            manifest = await engine.start_scan(
                ScanConfig(
                    name="Living Room 360° Live Scan",
                    mode="panorama_360",
                    stations=1,
                    steps_per_360=8,
                    turn_speed=0.55,
                    settle_sec=0.35,
                    auto_stand=False,
                    sit_on_complete=False,
                )
            )
            summary["scan_id"] = manifest["scan_id"]
            deadline = time.monotonic() + 42.0
            while engine.running and time.monotonic() < deadline:
                await asyncio.sleep(0.5)
            if engine.running:
                print("[scan] time budget reached, stopping scan cleanly", flush=True)
                await engine.stop_scan()
            summary["scan_final"] = engine.active_state()
        else:
            print("[scan] Beni stayed seated (unpaired UCP Ch0 ignored). Saving live capture scan ...", flush=True)
            manifest = await engine.start_scan(
                ScanConfig(
                    name="Living Room Live View (Seated)",
                    mode="manual",
                    auto_stand=False,
                    sit_on_complete=False,
                )
            )
            summary["scan_id"] = manifest["scan_id"]
            await engine.capture_manual_frame(label="live_initial")
            await asyncio.sleep(0.5)
            await engine.stop_scan()
            summary["scan_final"] = engine.active_state()

        return 0
    finally:
        summary["finished_at"] = time.time()
        summary["elapsed_sec"] = round(summary["finished_at"] - summary["started_at"], 2)
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        try:
            await engine.shutdown()
        except Exception:
            pass
        try:
            await link.shutdown()
        except Exception:
            pass
        print("[scan] done, summary written", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
