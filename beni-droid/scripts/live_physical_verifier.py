#!/usr/bin/env python3
"""Persistent systemd worker that guarantees live physical verification when Beni turns on.

Survives small-person interruptions (pickups, kids standing in front, voice chats,
charging cable, Wi-Fi drops, and service restarts). Persists results atomically to
`data/live_verification_report.{json,md}` (surfaced at `GET /api/verification/live`)
and optionally POSTs a completion webhook (`BENI_VERIFIER_WEBHOOK_URL`) to wake the
agent thread automatically when verification finishes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("BENI_DATA_DIR", str(REPO_ROOT / "data")))
DROID_URL = os.environ.get("BENI_DROID_URL", "http://127.0.0.1:8485").rstrip("/")
WEBHOOK_URL = os.environ.get("BENI_VERIFIER_WEBHOOK_URL", "").strip()
WEBHOOK_TOKEN = os.environ.get("BENI_VERIFIER_WEBHOOK_TOKEN", "").strip()
OFFLINE_POLL_S = max(1.0, float(os.environ.get("BENI_VERIFIER_OFFLINE_POLL_S", "2.0")))
ONLINE_POLL_S = max(0.5, float(os.environ.get("BENI_VERIFIER_ONLINE_POLL_S", "1.0")))

from beni_droid.live_verifier import LivePhysicalVerifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s beni_live_verifier: %(message)s",
)
logger = logging.getLogger("beni_live_verifier")


async def _post_webhook(client: httpx.AsyncClient, report: dict[str, Any]) -> bool:
    if not WEBHOOK_URL:
        return False
    headers = {"Content-Type": "application/json"}
    if WEBHOOK_TOKEN:
        headers["Authorization"] = f"Bearer {WEBHOOK_TOKEN}"
    payload = {
        "event": "beni_live_verification_complete",
        "git_commit": report.get("git_commit"),
        "overall_status": report.get("overall_status"),
        "passed_count": report.get("passed_count"),
        "failed_count": report.get("failed_count"),
        "total_gates": report.get("total_gates"),
        "small_person_interruptions_count": report.get("small_person_interruptions_count"),
        "gates": {k: {"status": v.get("status"), "detail": v.get("detail")} for k, v in (report.get("gates") or {}).items()},
        "report_path": str(DATA_DIR / "live_verification_report.json"),
        "proof_fpv_path": str(DATA_DIR / "live_verify_fpv.jpg"),
    }
    try:
        r = await client.post(WEBHOOK_URL, json=payload, headers=headers, timeout=10.0)
        if 200 <= r.status_code < 300:
            logger.info("Notified wakeup webhook (%s) with status=%s", r.status_code, report.get("overall_status"))
            return True
        logger.warning("Wakeup webhook returned HTTP %s: %s", r.status_code, r.text[:200])
    except Exception as exc:
        logger.warning("Wakeup webhook failed: %s", exc)
    return False


async def run_worker(*, once: bool = False) -> int:
    verifier = LivePhysicalVerifier(DATA_DIR)
    verifier.save()
    logger.info(
        "Started beni-live-verifier (commit=%s status=%s droid=%s webhook=%s)",
        verifier.git_commit,
        verifier.overall_status,
        DROID_URL,
        "configured" if WEBHOOK_URL else "none",
    )

    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_ev.set)
        except NotImplementedError:
            pass

    last_save_ts = time.monotonic()
    last_status_sig = ""
    last_reset_marker = DATA_DIR / "live_verification_reset.flag"

    async with httpx.AsyncClient(timeout=httpx.Timeout(6.0, connect=2.0)) as client:
        while not stop_ev.is_set():
            # Honor external API reset signal (`POST /api/verification/reset`)
            if last_reset_marker.is_file():
                try:
                    last_reset_marker.unlink(missing_ok=True)
                except Exception:
                    pass
                logger.info("External verification reset flag detected — resetting all 6 gates")
                verifier.reset(reason="api_reset")
                last_status_sig = ""

            state: dict[str, Any] | None = None
            try:
                r = await client.get(f"{DROID_URL}/api/state")
                if r.status_code == 200:
                    state = r.json()
            except Exception as exc:
                logger.debug("beni-droid /api/state unreachable: %s", exc)

            sleep_s = OFFLINE_POLL_S
            if state is not None:
                tel = state.get("telemetry") or {}
                is_phys = bool(tel.get("connected") and tel.get("physical"))
                if is_phys:
                    sleep_s = ONLINE_POLL_S

                actions = verifier.process_tick(state)

                # Execute any requested live read-only probes
                sdk_resp: dict[str, Any] | None = None
                depth_resp: dict[str, Any] | None = None

                if actions.get("need_sdk_params"):
                    try:
                        rp = await client.get(f"{DROID_URL}/api/sdk/params", timeout=8.0)
                        if rp.status_code == 200:
                            sdk_resp = rp.json()
                    except Exception as exc:
                        logger.warning("GET /api/sdk/params failed: %s", exc)

                if actions.get("need_fpv_snapshot"):
                    try:
                        rf = await client.get(f"{DROID_URL}/api/frame.jpg", timeout=4.0)
                        if rf.status_code == 200 and rf.content.startswith(b"\xff\xd8"):
                            tmp = verifier.proof_fpv_path.with_suffix(".jpg.tmp")
                            tmp.write_bytes(rf.content)
                            os.replace(tmp, verifier.proof_fpv_path)
                    except Exception as exc:
                        logger.debug("GET /api/frame.jpg failed: %s", exc)

                if actions.get("need_depth_scan"):
                    try:
                        rd = await client.post(f"{DROID_URL}/api/depth/scan", timeout=6.0)
                        if rd.status_code == 200:
                            depth_resp = rd.json()
                    except Exception as exc:
                        logger.warning("POST /api/depth/scan failed: %s", exc)

                if sdk_resp is not None or depth_resp is not None:
                    actions2 = verifier.process_tick(
                        state,
                        sdk_params_resp=sdk_resp,
                        depth_scan_resp=depth_resp,
                    )
                    for k in ("request_gentle_turn", "should_notify", "should_notify_passive"):
                        if actions2.get(k):
                            actions[k] = True

                # Kid-safe gentle 20 deg steering check (ONLY when floor is 100% calm & kid-free!)
                if actions.get("request_gentle_turn"):
                    try:
                        logger.info("Floor clear & calm — requesting gentle 20 deg physical turn check")
                        await client.post(
                            f"{DROID_URL}/api/mind/instruct",
                            json={"text": "turn right 20"},
                            timeout=6.0,
                        )
                    except Exception as exc:
                        logger.warning("Gentle turn instruct failed: %s", exc)

                sig = json.dumps(
                    {
                        "overall": verifier.overall_status,
                        "gates": {k: v.status for k, v in verifier.gates.items()},
                        "int": len(verifier.small_person_interruptions),
                    },
                    sort_keys=True,
                )
                now_m = time.monotonic()
                if sig != last_status_sig or (now_m - last_save_ts) >= 10.0:
                    verifier.save()
                    last_save_ts = now_m
                    if sig != last_status_sig:
                        logger.info(
                            "Verification progress: overall=%s gates=%s interruptions=%d",
                            verifier.overall_status,
                            {k: v.status for k, v in verifier.gates.items()},
                            len(verifier.small_person_interruptions),
                        )
                        last_status_sig = sig

                if actions.get("should_notify") or actions.get("should_notify_passive"):
                    is_passive_only = bool(actions.get("should_notify_passive") and not actions.get("should_notify"))
                    snap = verifier.snapshot()
                    verifier.save()
                    if WEBHOOK_URL:
                        if await _post_webhook(client, snap):
                            verifier.mark_notified(passive_only=is_passive_only)
                    else:
                        verifier.mark_notified(passive_only=is_passive_only)

            if once:
                verifier.save()
                return 0
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=sleep_s)
            except asyncio.TimeoutError:
                pass

    verifier.save()
    logger.info("beni-live-verifier stopped cleanly")
    return 0


if __name__ == "__main__":
    once_flag = "--once" in sys.argv
    raise SystemExit(asyncio.run(run_worker(once=once_flag)))
