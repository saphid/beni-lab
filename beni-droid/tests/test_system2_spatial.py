"""Tests for asynchronous System-2 Spatial Understanding & Stuck Recovery (Gemini 4 Neon · low)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from beni_droid.app import create_app
from beni_droid.config import DroidConfig
from beni_droid.floorplan_mapper import SemanticFloorplanStore
from beni_droid.patrol import AutoPatrolController
from beni_droid.system2_spatial import (
    System2SpatialThinker,
    _compute_visual_signature,
    render_mini_camera_map_png,
)
from beni_droid.world_model import RoomWorldModel


def _make_textured_jpeg(seed: int = 1, bright: int = 120) -> bytes:
    arr = np.full((120, 160, 3), max(20, bright - 60), dtype=np.uint8)
    # Large structural blocks so downscaled 16x12 scene signature has realistic room contrast
    shift = (seed * 17) % 60
    arr[:60, shift : shift + 80] = min(245, bright + 80)
    arr[70:, 10:90] = max(10, bright - 80)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_blank_jpeg(val: int = 12) -> bytes:
    arr = np.full((120, 160, 3), val, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _seed_noisy_floorplan(store: SemanticFloorplanStore) -> None:
    store._data["house_axis_deg"] = 76.0
    store._data["walls"] = [
        {"id": "wall_01", "x1_m": 2.16, "y1_m": -2.61, "x2_m": 3.52, "y2_m": 2.82, "length_m": 5.6, "yaw_deg": 76.0, "axis": "V", "kind": "exterior"},
        {"id": "wall_04", "x1_m": 1.64, "y1_m": 0.90, "x2_m": -0.90, "y2_m": 1.54, "length_m": 2.61, "yaw_deg": 166.0, "axis": "U", "kind": "interior"},
    ]
    store._data["windows"] = [
        {"id": "win_01", "label": "south window", "room": "living room", "x_m": 0.02, "y_m": -2.08, "wall_yaw_deg": 166.0, "width_m": 2.0, "observations": 20},
        {"id": "win_02", "label": "fake east window", "room": "living room", "x_m": 2.57, "y_m": -0.95, "wall_yaw_deg": 76.0, "width_m": 1.8, "observations": 7},
    ]
    store._data["doors"] = [
        {"id": "door_01", "label": "foyer threshold", "room": "living room", "x_m": -1.46, "y_m": -0.05, "wall_yaw_deg": 166.0, "width_m": 0.9, "state": "open", "connects": ["living room", "front entry"]},
        {"id": "door_03", "label": "fake pass-through", "room": "living room", "x_m": 0.61, "y_m": 1.16, "wall_yaw_deg": 166.0, "width_m": 0.9, "state": "closed", "connects": ["living room"]},
    ]
    store._data["furniture"] = [
        {"id": "furn_03", "name": "grey sofa", "category": "sofa", "room": "living room", "x_m": 0.2, "y_m": 0.8, "w_m": 1.4, "d_m": 0.6, "yaw_deg": 166.0, "observations": 30},
        {"id": "furn_07", "name": "grey sofa", "category": "sofa", "room": "living room", "x_m": -0.8, "y_m": 1.85, "w_m": 1.4, "d_m": 0.6, "yaw_deg": 166.0, "observations": 9},
    ]
    store._save_locked()


def test_novel_viewpoint_gating_and_coalescing() -> None:
    s2 = System2SpatialThinker(
        enabled=True,
        api_key="test-key",
        min_yaw_delta_deg=28.0,
        min_pos_delta_m=0.45,
        min_interval_s=10.0,
    )
    sig1, std1 = _compute_visual_signature(_make_textured_jpeg(seed=1, bright=120))
    sig_blank, std_blank = _compute_visual_signature(_make_blank_jpeg(10))

    # Rejects dark/blank frame
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.0, y_m=0.0, yaw_deg=0.0, ekf_initialized=True, vis_sig=sig_blank, vis_std=std_blank, now=100.0
    )
    assert not ok and reason == "blank_or_dark_frame"

    # Triggers on initial good frame
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.0, y_m=0.0, yaw_deg=10.0, ekf_initialized=True, vis_sig=sig1, vis_std=std1, now=100.0
    )
    assert ok and reason == "initial_viewpoint"

    # Pretend first viewpoint was sent at t=100
    from beni_droid.system2_spatial import ViewpointSample

    s2._last_bg_ts = 100.0
    s2._last_sent_vp = ViewpointSample(100.0, 0.0, 0.0, 10.0, True, "living room", b"", sig1)

    # Blocked during cooldown
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.0, y_m=0.0, yaw_deg=90.0, ekf_initialized=True, vis_sig=sig1, vis_std=std1, now=105.0
    )
    assert not ok and reason == "cooldown"

    # Same heading & position after cooldown -> skip!
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.1, y_m=0.1, yaw_deg=20.0, ekf_initialized=True, vis_sig=sig1, vis_std=std1, now=115.0
    )
    assert not ok and reason == "same_viewpoint"

    # Meaningfully different heading (>= 28 deg) -> trigger!
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.05, y_m=0.0, yaw_deg=45.0, ekf_initialized=True, vis_sig=sig1, vis_std=std1, now=115.0
    )
    assert ok and reason.startswith("yaw_delta_")

    # Same heading but moved >= 0.45 m -> trigger!
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.55, y_m=0.0, yaw_deg=12.0, ekf_initialized=True, vis_sig=sig1, vis_std=std1, now=115.0
    )
    assert ok and reason.startswith("pos_delta_")

    # Unlocalized visual shift triggers even if yaw stayed 0
    s2._last_sent_vp = ViewpointSample(100.0, 0.0, 0.0, 0.0, False, "unknown", b"", sig1)
    sig2, std2 = _compute_visual_signature(_make_textured_jpeg(seed=99, bright=195))
    ok, reason = s2.should_trigger_for_viewpoint(
        x_m=0.0, y_m=0.0, yaw_deg=0.0, ekf_initialized=False, vis_sig=sig2, vis_std=std2, now=120.0
    )
    assert ok and reason.startswith("visual_shift_")


def test_system2_analyze_and_unstick_with_mock_neon(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    _seed_noisy_floorplan(store)

    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        prompt_text = body["messages"][0]["content"][0]["text"]
        if "recovery advisor" in prompt_text.lower():
            reply = {
                "diagnosis": "Nose pressed against grey sofa arm; clear lane to the left",
                "clear_side": "left",
                "estimated_room": "living room",
                "estimated_landmark": "west end of grey sofa",
                "action": "back_and_turn",
                "backup_m": 2.5,  # intentionally excessive to verify safety clamping!
                "turn_deg": 240.0,  # clamped to 150.0!
                "forward_m": 3.0,  # clamped to 0.80!
                "safe_to_execute": True,
                "reason": "Open dark carpet corridor 90 deg left",
            }
        else:
            reply = {
                "room": "living room",
                "floor_under_robot": "grey_rug",
                "scene_note": "Solid east play wall with shelves; raised pass-through above single sofa.",
                "audit_removals": {
                    "windows": [{"id": "win_02", "reason": "Solid play wall"}],
                    "doors": [{"id": "door_03", "reason": "Raised kitchen pass-through above sofa"}],
                    "furniture": [{"id": "furn_07", "reason": "Duplicate ghost sofa behind wall"}],
                },
                "verified_passages": [
                    {"name": "Living to Dining open passage", "connects": ["living room", "dining nook"], "state": "open", "u_m": 1.9, "v_m": 1.27}
                ],
                "non_walkable_features": [
                    {"name": "Raised kitchen pass-through", "u_m": 0.0, "v_m": 1.27, "reason": "Above sofa"}
                ],
                "furniture_updates": [
                    {"name": "wall-mounted tv", "category": "tv", "room": "living room", "u_m": -1.0, "v_m": -1.7, "w_m": 1.1, "d_m": 0.2, "blocks_floor": False}
                ],
                "floor_zones": [
                    {"material": "cream_tile", "room": "front entry", "u_m": -1.8, "v_m": -0.4}
                ],
                "robot_hazards": [
                    {"hazard": "scattered toy blocks", "u_m": 0.5, "v_m": -0.5}
                ],
                "blind_spot_target": {"u_m": -2.5, "v_m": 1.0, "reason": "Main hallway unscanned"},
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 180, "completion_tokens_details": {"reasoning_tokens": 95}},
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            s2 = System2SpatialThinker(
                enabled=True,
                api_base="https://model-hub.test/v1",
                api_key="secret-test-key",
                model="gemini-4-neon-xhigh",
                reasoning_effort="low",
                floorplan_store=store,
                http_client=client,
            )
            jpg = _make_textured_jpeg(seed=7)
            res = await s2.analyze_viewpoint(
                jpeg_bytes=jpg, x_m=0.0, y_m=0.0, yaw_deg=76.0, ekf_initialized=True, room="living room", trigger_reason="yaw_delta_45deg"
            )
            assert res["ok"] is True
            assert res["applied"]["pruned_counts"] == {"windows": 1, "doors": 1, "furniture": 1}

            # Verify Neon low payload shape
            assert captured_requests[0]["model"] == "gemini-4-neon-xhigh"
            assert captured_requests[0]["reasoning_effort"] == "low"
            content_parts = captured_requests[0]["messages"][0]["content"]
            assert any(p.get("type") == "image_url" and "image/png" in p["image_url"]["url"] for p in content_parts)
            assert any(p.get("type") == "image_url" and "image/jpeg" in p["image_url"]["url"] for p in content_parts)

            # Verify floorplan pruned hallucinations while preserving 3D walls intact!
            snap = store.snapshot()
            assert len(snap["walls"]) == 2
            assert [w["id"] for w in snap["windows"]] == ["win_01"]
            assert [d["id"] for d in snap["doors"]] == ["door_01"]
            assert len(snap["system2_passages"]) == 1
            assert len(snap["non_walkable_features"]) == 1
            assert any(f.get("category") == "tv" and f.get("blocks_floor") is False for f in snap["furniture"])
            assert any(z.get("material") == "cream_tile" for z in snap["floor_zones"])
            assert len(snap["system2_hazards"]) == 1

            # Verify unstick escalation strictly clamps excessive LLM values!
            adv = await s2.request_unstick_advice(
                jpeg_bytes=jpg,
                reason="system1_reloc_stuck",
                x_m=0.0,
                y_m=0.0,
                yaw_deg=0.0,
                ekf_initialized=False,
                force=True,
            )
            assert adv["ok"] is True
            assert adv["safe_to_execute"] is True
            assert adv["backup_m"] == 0.35
            assert adv["turn_deg"] == 150.0
            assert adv["forward_m"] == 0.80

    asyncio.run(_run())


def test_patrol_escalates_to_system2_unstick_when_stuck(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, skip_startup_warmup=True)
    wm = RoomWorldModel(cfg)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True, patrol_interval_s=5.0, patrol_idle_min_s=5.0)
    patrol._patrol_anchors = [
        {"id": "P1", "x_m": 1.2, "y_m": 0.0, "room": "living room", "last_visited_ts": 0.0},
        {"id": "P2", "x_m": -1.2, "y_m": 0.0, "room": "living room", "last_visited_ts": 0.0},
    ]

    class FakeLink:
        connected = True
        is_physical = True

        def get_latest_jpeg(self) -> bytes:
            return _make_textured_jpeg(seed=3)

    class FakeExec:
        is_picked_up_or_tilted = False
        moves: list[dict[str, Any]]
        turns: list[float]

        def __init__(self) -> None:
            self.moves = []
            self.turns = []
            self._nav_status = "blocked"

        async def _drive_move(self, params: dict[str, Any], **_kw: Any) -> None:
            self.moves.append(params)

        async def _drive_turn(self, deg: float) -> None:
            self.turns.append(deg)

        def navigation_status(self) -> dict[str, Any]:
            return {"status": self._nav_status, "detail": "Blocked by clutter"}

        async def start_map_navigation(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "navigation": {"active": True}}

    async def _run() -> None:
        ex = FakeExec()
        link = FakeLink()
        tel = {"posture": "BALANCING", "battery_soc": 60, "targets": []}
        unstick_calls: list[str] = []
        reloc_calls = 0

        async def fake_reloc() -> None:
            nonlocal reloc_calls
            reloc_calls += 1

        async def fake_unstick(*, reason: str, stuck_context: dict[str, Any]) -> dict[str, Any]:
            unstick_calls.append(reason)
            return {
                "ok": True,
                "action": "back_and_turn",
                "backup_m": 0.25,
                "turn_deg": 95.0,
                "forward_m": 0.50,
                "safe_to_execute": True,
                "diagnosis": "Facing sofa side; open floor to left",
            }

        # 1st uninitialized attempt -> normal System-1 72° recovery turn
        r1 = await patrol.maybe_patrol_step(
            executor=ex, link=link, tel=tel, is_busy=False, idle_s=20.0,
            on_relocalize=fake_reloc, on_system2_unstick=fake_unstick, now=100.0,
        )
        assert r1["acted"] and r1["kind"] == "reloc_recovery_turn"
        assert unstick_calls == []

        # 2nd uninitialized attempt -> escalates to System-2 unstick!
        r2 = await patrol.maybe_patrol_step(
            executor=ex, link=link, tel=tel, is_busy=False, idle_s=20.0,
            on_relocalize=fake_reloc, on_system2_unstick=fake_unstick, now=120.0,
        )
        assert r2["acted"] and r2["kind"] == "system2_unstick"
        assert unstick_calls == ["system1_reloc_stuck"]
        assert any(m["direction"] == "backward" and m["distance_m"] == 0.25 for m in ex.moves)
        assert 95.0 in ex.turns
        assert any(m["direction"] == "forward" and m["distance_m"] == 0.50 for m in ex.moves)
        assert reloc_calls == 2

        # Now initialize EKF and simulate 2 consecutive blocked nav legs -> triggers System-2 unstick!
        wm.ekf.initialized = True
        patrol._last_target_id = "P1"
        r3 = await patrol.maybe_patrol_step(
            executor=ex, link=link, tel=tel, is_busy=False, idle_s=20.0,
            on_relocalize=fake_reloc, on_system2_unstick=fake_unstick, now=140.0,
        )
        assert r3["kind"] == "vloc_6dof_patrol"  # 1st block just cools down anchor & tries another
        patrol._pending_360_spin = False
        patrol._last_target_id = "P2"
        r4 = await patrol.maybe_patrol_step(
            executor=ex, link=link, tel=tel, is_busy=False, idle_s=20.0,
            on_relocalize=fake_reloc, on_system2_unstick=fake_unstick, now=160.0,
        )
        assert r4["acted"] and r4["kind"] == "system2_unstick"
        assert unstick_calls == ["system1_reloc_stuck", "system1_nav_blocked"]

    asyncio.run(_run())


def test_system2_rest_endpoints_and_mini_map_png(tmp_path: Path) -> None:
    store = SemanticFloorplanStore(tmp_path)
    _seed_noisy_floorplan(store)
    png = render_mini_camera_map_png(
        store.snapshot(),
        cameras=[{"label": "C1", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 76.0, "ekf_initialized": True}],
    )
    assert png.startswith(b"\x89PNG")

    cfg = DroidConfig(data_dir=tmp_path, skip_startup_warmup=True, system2_enabled=False)
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/api/system2/status")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["system2"]["model"] == "gemini-4-neon-xhigh"
        assert body["system2"]["reasoning_effort"] == "low"
        assert body["system2"]["enabled"] is False
        # Disabled -> 503 cleanly
        assert client.post("/api/system2/unstick", json={}).status_code == 503

        # Mind dashboard HTML + live geofence API + mind summary in /api/state
        m_page = client.get("/mind")
        assert m_page.status_code == 200
        assert "Beni Mind" in m_page.text

        g_resp = client.post(
            "/api/patrol/geofence",
            json={
                "enabled": True,
                "label": "Lounge & Kitchen only",
                "allowed_rooms": ["living room", "kitchen", "dining nook"],
                "min_u_m": -1.20,
            },
        )
        assert g_resp.status_code == 200
        assert g_resp.json()["geofence"]["enabled"] is True

        # The Mind minimap gets tag positions from the regular state response.
        tag = client.post("/api/aruco/tags", json={"id": 17, "x_m": 1.5, "y_m": -0.5})
        assert tag.status_code == 200
        st = client.get("/api/state").json()
        marker = st["localization"]["aruco"]["mapped_tags"]["17"]
        assert (marker["x_m"], marker["y_m"]) == (1.5, -0.5)
        assert "mind" in st
        assert st["mind"]["geofence"]["enabled"] is True
        assert "Lounge & Kitchen" in st["mind"]["goal"] or "Waiting" in st["mind"]["goal"]


def test_patrol_geofence_blocks_bedrooms_and_west_wing(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, skip_startup_warmup=True)
    wm = RoomWorldModel(cfg)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)
    patrol.set_geofence(
        enabled=True,
        label="Lounge & Kitchen only",
        allowed_rooms=["living room", "lounge", "kitchen", "dining nook"],
        min_u_m=-1.20,
        house_axis_deg=76.0,
    )
    patrol._patrol_anchors = [
        {"id": "H1", "x_m": -1.60, "y_m": 1.45, "room": "main hallway", "last_visited_ts": 0.0},
        {"id": "H3", "x_m": -3.45, "y_m": 1.55, "room": "bedroom 1", "last_visited_ts": 0.0},
        {"id": "P4_WEST", "x_m": -1.45, "y_m": 0.17, "room": "living room", "last_visited_ts": 0.0},  # U = -1.45 < -1.20!
        {"id": "K1", "x_m": 1.45, "y_m": 1.95, "room": "dining nook", "last_visited_ts": 0.0},
        {"id": "P5", "x_m": 1.19, "y_m": -0.14, "room": "living room", "last_visited_ts": 0.0},
    ]

    assert patrol.is_point_allowed(-1.60, 1.45, "main hallway")[0] is False
    assert patrol.is_point_allowed(-3.45, 1.55, "bedroom 1")[0] is False
    assert patrol.is_point_allowed(-1.45, 0.17, "living room")[0] is False  # west U boundary guard!
    assert patrol.is_point_allowed(1.45, 1.95, "dining nook")[0] is True
    assert patrol.is_point_allowed(0.10, 2.05, "kitchen")[0] is True

    # Selecting patrol anchors repeatedly must ONLY ever pick K1 or P5!
    picked = set()
    for i in range(6):
        a = patrol.select_next_patrol_anchor(0.0, 0.0, now=100.0 + i * 20.0)
        assert a is not None
        picked.add(a["id"])
    assert picked <= {"K1", "P5"}


def test_mind_quick_vs_system2_llm_instruction_routing(tmp_path: Path) -> None:
    cfg = DroidConfig(data_dir=tmp_path, skip_startup_warmup=True, system2_enabled=False)
    app = create_app(cfg)
    with TestClient(app) as client:
        # Enable quiet-hours geofence
        client.post(
            "/api/patrol/geofence",
            json={
                "enabled": True,
                "label": "Lounge & Kitchen only",
                "allowed_rooms": ["living room", "kitchen", "dining nook"],
                "min_u_m": -1.20,
            },
        )
        # 1. Quick System-1 command ("stop") -> instant S1 route!
        r_stop = client.post("/api/mind/instruct", json={"text": "stop"})
        assert r_stop.status_code == 200
        assert r_stop.json()["route"] == "system1_quick"
        assert r_stop.json()["system"] == "S1"

        # 2. Geofence blocks bedroom request instantly on S1!
        r_bed = client.post("/api/mind/instruct", json={"text": "go to bedroom 1"})
        assert r_bed.status_code == 200
        assert r_bed.json()["ok"] is False
        assert r_bed.json()["route"] == "system1_quick"
        assert "geofence" in r_bed.json()["reply"].lower()

        # 3. Non-predefined custom command -> routes to System-2 LLM!
        r_custom = client.post("/api/mind/instruct", json={"text": "check if there are toys near the play wall and drive around them"})
        assert r_custom.status_code == 200
        assert r_custom.json()["route"] == "system2_llm"
        assert r_custom.json()["system"] == "S2"
