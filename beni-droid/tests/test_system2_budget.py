"""System-2 must never again spend the shared Gemini weekly quota in one patrol (27-28 Nov 2026 incident)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from beni_droid.system2_budget import System2CallBudget, _parse_duration_s
from beni_droid.system2_spatial import System2SpatialThinker


class FakeClock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _jpeg(seed: int = 3) -> bytes:
    arr = np.full((120, 160, 3), 60, dtype=np.uint8)
    arr[:60, (seed * 17) % 60 : (seed * 17) % 60 + 80] = 200
    arr[70:, 10:90] = 20
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_hourly_cap_and_background_share_keep_reserve_for_recovery() -> None:
    clock = FakeClock()
    b = System2CallBudget(max_calls_per_hour=10, max_calls_per_day=100, max_tokens_per_week=10**9, background_share=0.6, clock=clock)
    for _ in range(6):
        assert b.reserve("background")[0]
    ok, reason, _ = b.reserve("background")
    assert (ok, reason) == (False, "hourly_budget")
    # Stuck recovery and commands still have the reserved 40%.
    for _ in range(4):
        assert b.reserve("unstick")[0]
    assert b.reserve("command")[1] == "hourly_budget"
    clock.t += 3601
    assert b.reserve("background")[0]


def test_daily_and_weekly_token_caps() -> None:
    clock = FakeClock()
    b = System2CallBudget(max_calls_per_hour=1000, max_calls_per_day=5, max_tokens_per_week=20_000, background_share=1.0, clock=clock)
    for _ in range(3):
        ok, _, t = b.reserve("background")
        assert ok
        b.record_success(t, tokens=7_000)
    assert b.check("background") == (False, "weekly_token_budget")
    clock.t += 7 * 86400 + 1
    assert b.check("background") == (True, "ok")
    for _ in range(5):
        assert b.reserve("unstick")[0]
    assert b.check("unstick") == (False, "daily_budget")


def test_quota_429_blocks_until_reported_reset_and_survives_restart(tmp_path: Path) -> None:
    clock = FakeClock()
    state = tmp_path / "system2_budget.json"
    b = System2CallBudget(state_path=state, clock=clock)
    ok, _, t = b.reserve("background")
    wait = b.record_quota_error(t, status_code=429, headers={"Retry-After": "381141"}, body='{"error":{"code":"model_cooldown"}}')
    assert wait == 381141
    assert b.check("unstick") == (False, "quota_backoff")

    # A restart reloads the block and the counted calls.
    b2 = System2CallBudget(state_path=state, clock=clock)
    assert b2.check("manual") == (False, "quota_backoff")
    assert b2.snapshot()["calls_last_hour"] == 1
    clock.t += 381142
    assert b2.check("manual") == (True, "ok")


def test_quota_message_without_retry_after_and_unknown_429_backoff() -> None:
    assert _parse_duration_s("Individual quota reached. Resets in 105h53m34s.") == 105 * 3600 + 53 * 60 + 34
    assert _parse_duration_s("remaining=12m5s") == 725
    clock = FakeClock()
    b = System2CallBudget(min_backoff_s=900, clock=clock)
    body = '{"error":{"code":429,"message":"Individual quota reached. Resets in 2h0m0s.","status":"RESOURCE_EXHAUSTED"}}'
    assert b.record_quota_error(None, status_code=429, headers={}, body=body) == 7200
    b2 = System2CallBudget(min_backoff_s=900, clock=clock)
    assert b2.record_quota_error(None, status_code=429, headers={}, body="slow down") == 900
    assert b2.record_quota_error(None, status_code=429, headers={}, body="slow down") == 1800
    assert b2.record_quota_error(None, status_code=500, headers={}, body="boom") is None


def test_corrupt_state_file_fails_closed(tmp_path: Path) -> None:
    state = tmp_path / "system2_budget.json"
    state.write_text("{not json", encoding="utf-8")
    b = System2CallBudget(state_path=state, clock=FakeClock())
    assert b.check("unstick") == (False, "quota_backoff")


def test_thinker_stops_calling_after_upstream_quota_429(tmp_path: Path) -> None:
    hits: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(json.loads(request.content))
        return httpx.Response(
            429,
            headers={"Retry-After": "3600"},
            json={"error": {"code": "model_cooldown", "message": "All credentials for model gemini-4-neon-xhigh are cooling down"}},
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            s2 = System2SpatialThinker(
                enabled=True,
                api_base="https://model-hub.test/v1",
                api_key="k",
                http_client=client,
                budget=System2CallBudget(state_path=tmp_path / "b.json"),
            )
            jpg = _jpeg()
            r1 = await s2.request_unstick_advice(jpeg_bytes=jpg, reason="stuck", x_m=0, y_m=0, yaw_deg=0, ekf_initialized=False, force=True)
            assert r1["ok"] is False and len(hits) == 1
            r2 = await s2.request_unstick_advice(jpeg_bytes=jpg, reason="stuck", x_m=0, y_m=0, yaw_deg=0, ekf_initialized=False, force=True)
            assert r2["ok"] is False and r2.get("budget_refused") is True
            assert len(hits) == 1  # no second network call
            ok, reason = s2.should_trigger_for_viewpoint(
                x_m=0, y_m=0, yaw_deg=0, ekf_initialized=True, vis_sig=None, vis_std=40.0
            )
            assert (ok, reason) == (False, "budget_quota_backoff")
            snap = s2.snapshot()["budget"]
            assert snap["blocked_for_s"] > 3500 and snap["persistent"] is True

    asyncio.run(_run())


def test_patrol_cadence_cannot_exceed_budget(tmp_path: Path) -> None:
    """Replays the incident: a background trigger every 20 s for 2.6 h now makes at most 6 calls an hour."""
    clock = FakeClock()
    b = System2CallBudget(clock=clock)  # production defaults
    made = 0
    for _ in range(int(2.6 * 3600 / 20)):
        if b.reserve("background")[0]:
            made += 1
            b.record_success(None, tokens=0)
        clock.t += 20
    assert made <= 18  # was 399 calls on 27-28 Nov
from datetime import datetime, timezone
from email.utils import format_datetime


def test_reservation_counts_estimated_tokens_before_usage_is_known() -> None:
    clock = FakeClock()
    b = System2CallBudget(max_calls_per_hour=100, max_calls_per_day=100, max_tokens_per_week=10_000, background_share=1.0, clock=clock)
    ok, _, t1 = b.reserve("unstick", est_tokens=6_000)
    assert ok
    # A second in-flight call would overshoot the weekly cap -> refused before dispatch.
    assert b.reserve("unstick", est_tokens=6_000)[:2] == (False, "weekly_token_budget")
    b.record_success(t1, tokens=0)  # usage missing -> keep the estimate
    assert b.snapshot()["tokens_last_week"] == 6_000
    b.record_success(t1, tokens=2_500)
    assert b.snapshot()["tokens_last_week"] == 2_500


def test_long_and_http_date_retry_after_are_honoured() -> None:
    clock = FakeClock()
    b = System2CallBudget(clock=clock)
    assert b.record_quota_error(None, status_code=429, headers={"Retry-After": str(12 * 86400)}, body="") == 12 * 86400
    b2 = System2CallBudget(clock=clock)
    when = datetime.fromtimestamp(clock.t + 7200, tz=timezone.utc)
    assert abs(b2.record_quota_error(None, status_code=429, headers={"Retry-After": format_datetime(when, usegmt=True)}, body="") - 7200) < 2


def test_unwritable_state_refuses_the_call(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    b = System2CallBudget(state_path=blocker / "system2_budget.json", clock=FakeClock())
    assert b.reserve("unstick")[:2] == (False, "budget_state_unwritable")
    assert b.snapshot()["calls_last_hour"] == 0


def test_corrupt_state_blocks_a_full_day_and_keeps_the_file(tmp_path: Path) -> None:
    state = tmp_path / "system2_budget.json"
    state.write_text("{not json", encoding="utf-8")
    clock = FakeClock()
    b = System2CallBudget(state_path=state, clock=clock)
    assert (tmp_path / "system2_budget.json.corrupt").exists()
    clock.t += 3600
    assert b.check("unstick") == (False, "quota_backoff")
    clock.t += 86400
    assert b.check("unstick") == (True, "ok")


def test_corrupt_state_block_survives_a_restart(tmp_path: Path) -> None:
    state = tmp_path / "system2_budget.json"
    state.write_text("{not json", encoding="utf-8")
    clock = FakeClock()
    System2CallBudget(state_path=state, clock=clock)
    b2 = System2CallBudget(state_path=state, clock=clock)  # restart before any reservation
    assert b2.check("unstick") == (False, "quota_backoff")


def test_corrupt_state_still_blocks_if_installing_the_block_fails(tmp_path: Path, monkeypatch) -> None:
    state = tmp_path / "system2_budget.json"
    state.write_text("{not json", encoding="utf-8")
    clock = FakeClock()
    monkeypatch.setattr(System2CallBudget, "_save_locked", lambda self: False)
    System2CallBudget(state_path=state, clock=clock)
    monkeypatch.undo()
    assert state.exists() and (tmp_path / "system2_budget.json.corrupt").exists()
    assert System2CallBudget(state_path=state, clock=clock).check("unstick") == (False, "quota_backoff")
