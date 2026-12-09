"""Prompt fixes from the System-2 model eval (29 Nov 2026): clear_side turn sign, FPV-over-map rule, heading in words."""

from __future__ import annotations

import asyncio
import io
import json
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image

from beni_droid.system2_spatial import (
    BACKGROUND_SPATIAL_PROMPT,
    DIRECT_INSTRUCT_PROMPT,
    UNSTICK_PROMPT,
    System2SpatialThinker,
    _heading_uv_deg,
    _heading_words,
)


def _jpeg() -> bytes:
    arr = np.full((120, 160, 3), 90, dtype=np.uint8)
    arr[:60, 20:100] = 200
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def test_heading_words_match_map_arrow() -> None:
    # axis 90: world == UV. yaw 0 = +x = East.
    assert _heading_uv_deg(0.0, 90.0) == 0.0
    assert _heading_words(0.0, 90.0).startswith("faces East (+U)")
    assert _heading_words(90.0, 90.0).startswith("faces North (+V)")
    assert _heading_words(180.0, 90.0).startswith("faces West (-U)")
    # Production axis 76: world yaw 76 is house North.
    assert _heading_words(76.0, 76.0).startswith("faces North (+V)")
    assert _heading_words(-14.0, 76.0).startswith("faces East (+U)")


def test_prompts_carry_the_three_fixes() -> None:
    assert '"clear_side": "left|right|ahead|none"' in UNSTICK_PROMPT
    assert "MAGNITUDE only" in UNSTICK_PROMPT
    assert "FPV photo is ground truth for nearby obstacles" in DIRECT_INSTRUCT_PROMPT
    assert "cone in FRONT of its arrow" in BACKGROUND_SPATIAL_PROMPT


def _thinker(reply: dict[str, Any], seen: list[dict[str, Any]], client: httpx.AsyncClient) -> System2SpatialThinker:
    return System2SpatialThinker(enabled=True, api_base="https://model-hub.test/v1", api_key="k", http_client=client)


def _run_unstick(reply: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}], "usage": {"total_tokens": 10}})

    async def _go() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            s2 = _thinker(reply, seen, client)
            return await s2.request_unstick_advice(
                jpeg_bytes=_jpeg(), reason="stuck", x_m=0.0, y_m=0.0, yaw_deg=0.0, ekf_initialized=True, force=True
            )

    adv = asyncio.run(_go())
    return adv, seen[0]


BASE = {"diagnosis": "d", "estimated_room": "living room", "estimated_landmark": "sofa", "action": "back_and_turn",
        "backup_m": 0.25, "forward_m": 0.5, "safe_to_execute": True, "reason": "r"}


def test_turn_sign_comes_from_clear_side_not_the_model_sign() -> None:
    # The incident pattern: open floor on the left, but the model wrote a negative (right) turn.
    adv, _ = _run_unstick({**BASE, "clear_side": "left", "turn_deg": -60.0})
    assert adv["turn_deg"] == 60.0 and adv["clear_side"] == "left" and adv["forward_m"] == 0.5
    adv, _ = _run_unstick({**BASE, "clear_side": "right", "turn_deg": 75.0})
    assert adv["turn_deg"] == -75.0
    adv, _ = _run_unstick({**BASE, "clear_side": "right", "turn_deg": 400.0})
    assert adv["turn_deg"] == -150.0


def test_no_clear_side_never_drives_forward() -> None:
    for side in ("none", None, "behind"):
        reply = {**BASE, "turn_deg": 90.0}
        if side is not None:
            reply["clear_side"] = side
        adv, _ = _run_unstick(reply)
        assert adv["clear_side"] == "none" and adv["forward_m"] == 0.0 and adv["turn_deg"] == 90.0


def test_unstick_telemetry_states_heading_in_words() -> None:
    _, req = _run_unstick({**BASE, "clear_side": "left", "turn_deg": 45.0})
    text = req["messages"][0]["content"][0]["text"]
    telemetry = json.loads(text.split("Live stuck telemetry:\n", 1)[1])
    assert "yaw_deg" not in telemetry["pose"]
    assert telemetry["pose"]["heading"].startswith("faces ")


def test_floorplan_context_has_heading_words_and_no_raw_axis() -> None:
    s2 = System2SpatialThinker(enabled=False, api_base="", api_key="")
    ctx = json.loads(s2._build_floorplan_context_summary(
        {"house_axis_deg": 76.0, "windows": [], "doors": [], "furniture": []},
        [{"label": "C1", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 76.0, "room": "living room"}],
    ))
    assert "house_axis_deg" not in ctx
    cam = ctx["cameras_uv"][0]
    assert "yaw_deg" not in cam and cam["heading"].startswith("faces North (+V)") and cam["heading_uv_deg"] == 90.0


def test_get_past_prompt_describes_drive_over_and_raised_body() -> None:
    assert '"clear_side": "left|right|ahead|none"' in UNSTICK_PROMPT
    assert '"action": "drive_over|back_and_turn' in UNSTICK_PROMPT
    assert "GET PAST" in UNSTICK_PROMPT and "Clutter or a person in the way is never a reason to wait" in UNSTICK_PROMPT
    assert "go_elsewhere" in UNSTICK_PROMPT and "stay at least ~0.5 m away" in UNSTICK_PROMPT
    assert '"high_clearance": false' in DIRECT_INSTRUCT_PROMPT


def test_drive_over_ahead_goes_straight_raised() -> None:
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 40.0, "backup_m": 0.0,
                           "forward_m": 0.6, "obstacle": "small toy truck", "obstacle_height_cm": 6})
    assert adv["action"] == "drive_over" and adv["drive_over"] is True
    assert adv["turn_deg"] == 0.0 and adv["forward_m"] == 0.6 and adv["raise_body"] is True
    assert adv["obstacle"] == "small toy truck" and adv["safe_to_execute"] is True


def test_drive_over_flat_item_stays_low_and_too_tall_is_refused() -> None:
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "forward_m": 0.5, "obstacle_height_cm": 1})
    assert adv["drive_over"] is True and adv["raise_body"] is False and adv["forward_m"] == 0.5
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "forward_m": 0.5, "obstacle_height_cm": 30})
    assert adv["drive_over"] is False and adv["forward_m"] == 0.0


def test_unstick_validation_fails_closed() -> None:
    adv, _ = _run_unstick({**BASE, "clear_side": "left", "turn_deg": 45.0, "safe_to_execute": "false"})
    assert adv["safe_to_execute"] is False
    # drive_over must be straight ahead with a stated height; otherwise no forward leg and no bypass.
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "left", "turn_deg": 45.0, "forward_m": 0.6, "obstacle_height_cm": 3})
    assert adv["drive_over"] is False and adv["forward_m"] == 0.0
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "forward_m": 0.6})
    assert adv["drive_over"] is False and adv["forward_m"] == 0.0 and adv["obstacle_height_cm"] is None
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "forward_m": 0.6, "obstacle_height_cm": "5"})
    assert adv["drive_over"] is False and adv["forward_m"] == 0.0


def test_drive_over_is_keyword_only_and_stance_is_lowered_on_cancel(tmp_path) -> None:
    import inspect
    from types import SimpleNamespace

    from beni_droid.actions import DroidExecutor
    from beni_droid.config import DroidConfig

    param = inspect.signature(DroidExecutor._drive_move).parameters["drive_over"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY and param.default is False

    heights: list[float] = []
    motion = SimpleNamespace(neutral=lambda: None, set_axes=lambda **kw: heights.append(kw["height"]) if "height" in kw else None)
    tel = SimpleNamespace(robot_state=3, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0,
                          obstacle_cm=0.0, velocity_mps=0.0, battery_soc=90, tracking_active=False, session_odom_m=0.0,
                          robot_state_ts=time.monotonic())  # a distance move is only admitted with live telemetry
    link = SimpleNamespace(connected=True, is_physical=True, direct_ucp_plaintext=False, simulator=None,
                           client=SimpleNamespace(motion=motion, telemetry=tel), get_latest_jpeg=lambda: None)
    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", speaker_output="browser", skip_startup_warmup=True)
    ex = DroidExecutor(link, cfg)
    ex.config.visual_obstacle_guard = False

    async def _go() -> None:
        task = asyncio.create_task(ex._drive_move({"direction": "forward", "distance_m": 0.6, "high_clearance": True}))
        await asyncio.sleep(0.05)  # inside the raised-stance settle
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(_go())
    # MotionCore delivers the lowered height on its tick thread; give it a moment (racy under a loaded suite).
    deadline = time.monotonic() + 1.0
    while heights[-1] != 16 / 31 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert heights[0] == 0.94 and heights[-1] == 16 / 31


def test_malformed_motion_values_are_not_executable() -> None:
    for bad in (float("nan"), "0.5", True, float("inf")):
        adv, _ = _run_unstick({**BASE, "clear_side": "left", "turn_deg": 45.0, "forward_m": bad})
        assert adv["safe_to_execute"] is False
        assert adv["forward_m"] == 0.0 and adv["backup_m"] == 0.0 and adv["turn_deg"] == 0.0


def _patrol_drive_over(tmp_path, *, geofence: bool, ekf_ready: bool, launch_during_inference: bool, joystick_turn: bool = False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    import json as _json
    from types import SimpleNamespace

    from beni_droid.config import DroidConfig
    from beni_droid.patrol import AutoPatrolController
    from beni_droid.world_model import RoomWorldModel

    if geofence:
        (tmp_path / "patrol_geofence.json").write_text(
            _json.dumps({"enabled": True, "label": "test", "allowed_rooms": ["living room"], "min_u_m": -50.0}), encoding="utf-8"
        )
    wm = RoomWorldModel(DroidConfig(data_dir=tmp_path, skip_startup_warmup=True))
    if ekf_ready:
        wm.apply_6dof_pnp_localization(
            {"localized": True, "room": "living room", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0, "inliers": 90, "reproj_err_px": 1.2, "confidence": 0.9},
            force_pose=True,
        )
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)

    class Exec:
        is_picked_up_or_tilted = False
        _stop_gen = 0
        _launch_gen = 0

        def __init__(self) -> None:
            self.safety = SimpleNamespace(last_cmd_motion_ts=5.0)
            self.moves: list[tuple[dict, dict]] = []

        async def _drive_move(self, params: dict, **kw) -> None:
            self.moves.append((params, kw))

        async def _drive_turn(self, deg: float) -> None:
            pass

    ex = Exec()

    async def advice(**_kw) -> dict:
        if launch_during_inference:
            ex._launch_gen += 1  # e.g. a normal turn launched while System 2 was thinking
        if joystick_turn:
            ex.safety.last_cmd_motion_ts = 99.0  # joystick input stamps safety directly, bypassing _launch_gen
        return {"ok": True, "action": "drive_over", "drive_over": True, "raise_body": True, "safe_to_execute": True,
                "backup_m": 0.0, "turn_deg": 0.0, "forward_m": 0.6, "diagnosis": "toy truck"}

    tel = SimpleNamespace(yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0, session_odom_m=12.89, velocity_mps=0.0)  # LZ110: yaw/x/y stay 0
    link = SimpleNamespace(get_latest_jpeg=lambda: None, client=SimpleNamespace(telemetry=tel))
    asyncio.run(patrol._try_system2_unstick(on_system2_unstick=advice, executor=ex, link=link, on_relocalize=None,
                                            reason="stuck", stuck_context={}, ts=1000.0))
    return ex.moves


def test_patrol_drive_over_respects_geofence_and_fresh_view(tmp_path) -> None:
    moves = _patrol_drive_over(tmp_path / "a", geofence=False, ekf_ready=False, launch_during_inference=False)
    assert moves == [({"direction": "forward", "distance_m": 0.6, "speed": 0.38, "high_clearance": True}, {"drive_over": True})]
    # Active geofence + unknown pose: no forward leg at all.
    assert _patrol_drive_over(tmp_path / "b", geofence=True, ekf_ready=False, launch_during_inference=False) == []
    # Another motion launched during inference: still moves, but with the normal front checks.
    moves = _patrol_drive_over(tmp_path / "c", geofence=False, ekf_ready=False, launch_during_inference=True)
    assert moves and moves[0][1] == {"drive_over": False}
    moves = _patrol_drive_over(tmp_path / "d", geofence=False, ekf_ready=False, launch_during_inference=False, joystick_turn=True)
    assert moves and moves[0][1] == {"drive_over": False}


def test_explicit_null_motion_is_malformed_and_drive_over_never_reverses() -> None:
    adv, _ = _run_unstick({**BASE, "clear_side": "left", "turn_deg": None, "forward_m": 0.6})
    assert adv["safe_to_execute"] is False and adv["forward_m"] == 0.0
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "backup_m": 0.35,
                           "forward_m": 0.6, "obstacle_height_cm": 4})
    assert adv["drive_over"] is True and adv["backup_m"] == 0.0 and adv["forward_m"] == 0.6


def test_motion_fingerprint_detects_any_movement() -> None:
    from types import SimpleNamespace

    from beni_droid.system2_spatial import robot_motion_fingerprint, unmoved_since

    # Physical LZ110: telemetry yaw/x/y stay 0, so only commanded-motion time, odometry and speed are usable.
    tel = SimpleNamespace(yaw_deg=0.0, pos_x_m=0.0, pos_y_m=0.0, session_odom_m=12.89, velocity_mps=0.0)
    link = SimpleNamespace(client=SimpleNamespace(telemetry=tel))
    ex = SimpleNamespace(safety=SimpleNamespace(last_cmd_motion_ts=5.0))
    a = robot_motion_fingerprint(ex, link)
    assert unmoved_since(a, robot_motion_fingerprint(ex, link))
    ex.safety.last_cmd_motion_ts = 6.0  # joystick or executor motion commanded in between
    assert not unmoved_since(a, robot_motion_fingerprint(ex, link))
    ex.safety.last_cmd_motion_ts = 5.0
    tel.session_odom_m = 13.0  # wheels turned (pushed, or uncommanded drift)
    assert not unmoved_since(a, robot_motion_fingerprint(ex, link))
    tel.session_odom_m, tel.velocity_mps = 12.89, 0.3  # still rolling
    assert not unmoved_since(a, robot_motion_fingerprint(ex, link))
    assert not unmoved_since(None, a) and robot_motion_fingerprint(SimpleNamespace(), link) is None


def test_drive_over_capped_at_raised_stance_limit() -> None:
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "forward_m": 0.6, "obstacle_height_cm": 12})
    assert adv["drive_over"] is False and adv["forward_m"] == 0.0
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "turn_deg": 0.0, "forward_m": 0.6, "obstacle_height_cm": 7})
    assert adv["drive_over"] is True and adv["raise_body"] is True


def test_go_elsewhere_turns_away_without_driving_forward() -> None:
    adv, _ = _run_unstick({**BASE, "action": "go_elsewhere", "clear_side": "right", "turn_deg": 120.0, "backup_m": 0.2, "forward_m": 0.6})
    assert adv["action"] == "go_elsewhere" and adv["reroute"] is True and adv["safe_to_execute"] is True
    assert adv["forward_m"] == 0.0 and adv["turn_deg"] == -120.0 and adv["backup_m"] == 0.2


def test_patrol_go_elsewhere_cools_down_the_blocked_target(tmp_path) -> None:
    from types import SimpleNamespace

    from beni_droid.config import DroidConfig
    from beni_droid.patrol import AutoPatrolController
    from beni_droid.world_model import RoomWorldModel

    patrol = AutoPatrolController(RoomWorldModel(DroidConfig(data_dir=tmp_path, skip_startup_warmup=True)), data_dir=tmp_path, auto_patrol_enabled=True)
    moves: list = []
    turns: list = []

    class Exec:
        is_picked_up_or_tilted = False
        _stop_gen = 0
        _launch_gen = 0
        safety = SimpleNamespace(last_cmd_motion_ts=5.0)

        async def _drive_move(self, params, **kw):
            moves.append(params)

        async def _drive_turn(self, deg):
            turns.append(deg)

    async def advice(**_kw):
        return {"ok": True, "action": "go_elsewhere", "reroute": True, "safe_to_execute": True, "drive_over": False,
                "backup_m": 0.2, "turn_deg": -120.0, "forward_m": 0.0, "diagnosis": "child in the way"}

    link = SimpleNamespace(get_latest_jpeg=lambda: None, client=SimpleNamespace(telemetry=SimpleNamespace(session_odom_m=1.0, velocity_mps=0.0)))
    res = asyncio.run(patrol._try_system2_unstick(on_system2_unstick=advice, executor=Exec(), link=link, on_relocalize=None,
                                                  reason="stuck", stuck_context={"last_target_id": "K1"}, ts=1000.0))
    assert res["acted"] is True
    assert turns == [-120.0] and [m["direction"] for m in moves] == ["backward"]
    assert patrol._blocked_until["K1"] >= 1300.0


def test_never_drives_toward_the_person_side() -> None:
    adv, _ = _run_unstick({**BASE, "action": "back_and_turn", "clear_side": "right", "person_side": "right", "turn_deg": 90.0, "forward_m": 0.5})
    assert adv["forward_m"] == 0.0 and adv["person_side"] == "right"
    adv, _ = _run_unstick({**BASE, "action": "back_and_turn", "clear_side": "left", "person_side": "right", "turn_deg": 90.0, "forward_m": 0.5})
    assert adv["forward_m"] == 0.5 and adv["turn_deg"] == 90.0
    adv, _ = _run_unstick({**BASE, "action": "drive_over", "clear_side": "ahead", "person_side": "ahead", "turn_deg": 0.0,
                           "forward_m": 0.6, "obstacle_height_cm": 3})
    assert adv["drive_over"] is False and adv["forward_m"] == 0.0
