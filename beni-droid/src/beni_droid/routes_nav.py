"""Navigation, 3D metric map, auto-patrol, relocalization, posture, and media API routes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse

from beni_droid.camera_frame import DEPTH_MAX_FRAME_AGE_S, frame_age_s, latest_camera_frame
from beni_droid.stance_height import depth_camera_height_m, executor_stance_height
from beni_droid.system2_spatial import robot_motion_fingerprint, unmoved_since


def register_nav_and_media_routes(app: FastAPI, runtime: Any, *, static_dir: Any) -> None:
    """Register clean Frame-A 3D map, navigation, patrol, posture, and media routes."""

    @app.get("/floorplan")
    async def floorplan_page(token: str = "") -> FileResponse:
        page = static_dir / "floorplan.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="floorplan.html not found")
        resp = FileResponse(page)
        expected = getattr(getattr(runtime, "config", None), "api_token", "")
        if expected and token:
            import hmac

            if hmac.compare_digest(token, expected):
                resp.set_cookie("beni_token", expected, httponly=True, samesite="lax", path="/")
        return resp

    @app.get("/mind")
    async def mind_dashboard_page(token: str = "") -> FileResponse:
        """Unified live Beni Mind & Eyes dashboard (camera, goal, task, System 1 vs System 2)."""
        page = static_dir / "mind.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="mind.html not found")
        resp = FileResponse(page)
        expected = getattr(getattr(runtime, "config", None), "api_token", "")
        if expected and token:
            import hmac

            if hmac.compare_digest(token, expected):
                resp.set_cookie("beni_token", expected, httponly=True, samesite="lax", path="/")
        return resp

    @app.post("/api/patrol")
    async def api_patrol_toggle(body: dict[str, Any]) -> dict[str, Any]:
        """Toggle autonomous 6-DoF patrol cleanly from /mind or /."""
        enabled = bool(body.get("enabled", True))
        await runtime._handle_patrol_control("start" if enabled else "stop")
        await runtime._broadcast_json({"type": "mind_updated", "mind": runtime.mind_summary()})
        return {"ok": True, "auto_patrol_enabled": runtime.patrol.auto_patrol_enabled, "survey": runtime.patrol.snapshot()}

    @app.post("/api/patrol/geofence")
    async def api_patrol_geofence(body: dict[str, Any]) -> dict[str, Any]:
        """Enable/disable or update Beni's allowed-room & metric U-boundary patrol geofence."""
        enabled = bool(body.get("enabled", True))
        allowed_rooms = body.get("allowed_rooms")
        min_u_m = body.get("min_u_m")
        label = body.get("label")
        geo = runtime.patrol.set_geofence(
            enabled=enabled,
            allowed_rooms=list(allowed_rooms) if isinstance(allowed_rooms, list) else None,
            min_u_m=float(min_u_m) if min_u_m is not None else None,
            label=str(label) if label is not None else None,
        )
        await runtime._broadcast_json({"type": "world_updated", "survey": runtime.patrol.snapshot(), "mind": runtime.mind_summary()})
        return {"ok": True, "geofence": geo, "survey": runtime.patrol.snapshot()}

    @app.post("/api/mind/goal")
    async def api_mind_goal(body: dict[str, Any]) -> dict[str, Any]:
        """Trigger a predefined System-1 goal or task cleanly (auto-standing when needed)."""
        goal_id = str(body.get("goal_id") or "").strip()
        if not goal_id:
            raise HTTPException(status_code=400, detail="Provide goal_id")
        res = await runtime.dispatch_mind_goal(goal_id)
        await runtime._broadcast_json({"type": "mind_updated", "mind": runtime.mind_summary()})
        return {**res, "mind": runtime.mind_summary()}

    @app.post("/api/mind/instruct")
    async def api_mind_instruct(body: dict[str, Any]) -> dict[str, Any]:
        """Direct user instruction: fast System-1 quick actions, or System-2 Neon LLM planning for custom tasks."""
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Provide text")
        res = await runtime.dispatch_mind_instruction(text)
        await runtime._broadcast_json({"type": "mind_updated", "mind": runtime.mind_summary()})
        return {**res, "mind": runtime.mind_summary()}

    @app.post("/api/ddsd/config")
    async def api_ddsd_config(body: dict[str, Any]) -> dict[str, Any]:
        """Toggle or inspect wake-word-free multimodal addressee detection (DDSD)."""
        if "enabled" in body:
            runtime.config.wake_word_free_ddsd = bool(body["enabled"])
        await runtime._broadcast_json({"type": "mind_updated", "mind": runtime.mind_summary()})
        return {
            "ok": True,
            "wake_word_free_ddsd": bool(runtime.config.wake_word_free_ddsd),
            "gaze_available": bool(runtime.addressee_detector.gaze_estimator.available),
            "last": dict(runtime._last_ddsd),
        }

    @app.post("/api/depth/scan")
    async def api_depth_scan() -> dict[str, Any]:
        """Run an on-demand 2.5D metric depth traversability scan on Beni's latest live camera frame."""
        # The frame and the time it was made, as one pair: these exact bytes are what gets scanned. A frozen video
        # stream (or a decoded frame that failed to convert) keeps serving an old JPEG while telemetry (pose, stance)
        # stays live: never stamp that old view's free rays at the current pose.
        jpg, made_ts = latest_camera_frame(runtime.link) if runtime.link.connected else (None, None)
        if jpg is None or made_ts is None:
            return {
                "ok": False,
                "reason": "no_video_frame",
                "clutter_memory": runtime.executor.obstacle_memory.snapshot(),
            }
        age_s = frame_age_s(made_ts)
        if not age_s <= DEPTH_MAX_FRAME_AGE_S:
            return {
                "ok": False,
                "reason": "stale_video_frame",
                "frame_age_s": round(age_s, 3),
                "max_frame_age_s": DEPTH_MAX_FRAME_AGE_S,
                "clutter_memory": runtime.executor.obstacle_memory.snapshot(),
            }
        tel = runtime.link.telemetry_summary() if runtime.link.connected else {}
        cap_ekf = bool(runtime.world_model.ekf.initialized)
        cap_x = float(runtime.world_model.pose_x_m)
        cap_y = float(runtime.world_model.pose_y_m)
        cap_yaw = float(runtime.world_model.pose_yaw_deg)
        cap_ts = float(made_ts)
        body_p = float(tel.get("pitch_deg") or 0.0)
        cam_pitch = max(-10.0, min(25.0, body_p + 11.0))
        # Camera height from the stance MotionCore holds at capture time, as the navigator does: this scan's free
        # rays clear the navigator's shared obstacle memory, so it must not assume the default 0.24 m.
        stance_h, stance_src = executor_stance_height(runtime.executor)
        cam_h = depth_camera_height_m(stance_h)
        snap = await runtime.run_depth_traversability(jpeg_bytes=jpg, pitch_deg=cam_pitch, cam_height_m=cam_h)
        if snap.valid and cap_ekf:
            snap.ts = cap_ts
            runtime.executor.obstacle_memory.stamp_depth_frame(cap_x, cap_y, cap_yaw, snap, now=cap_ts)
        return {
            "ok": snap.valid,
            "depth": snap.to_summary(),
            "cam_height_m": round(cam_h, 3),
            "stance_height": {"height": round(stance_h, 3), "source": stance_src},
            "clutter_memory": runtime.executor.obstacle_memory.snapshot(),
        }

    @app.get("/api/map/3d")
    async def api_map_3d() -> dict[str, Any]:
        """Return metric 3D room point cloud (Frame A), 6-DoF EKF pose, live nav intent, and telemetry."""
        map_3d = await runtime.load_3d_room_map()
        return {
            "ok": True,
            "map_3d": map_3d,
            "localization": runtime.localization_summary(),
            "navigation": runtime.executor.navigation_status(),
            "patrol": runtime.patrol.snapshot(),
            "telemetry": runtime.link.telemetry_summary() if runtime.link.connected else {"connected": False},
        }

    @app.get("/api/localization")
    async def api_localization() -> dict[str, Any]:
        """Live 6-DoF EKF pose, wheel odometry, and auto-patrol flag."""
        return {
            "ok": True,
            "auto_patrol_enabled": runtime.patrol.auto_patrol_enabled,
            "localization": runtime.localization_summary(),
            "wheel_odom": {
                "session_odom_m": round(float(runtime.world_model.wheel_odom_m), 3),
                "pose_source": runtime.world_model.pose_source,
            },
            "navigation": runtime.executor.navigation_status(),
            "telemetry": runtime.link.telemetry_summary() if runtime.link.connected else {"connected": False},
        }

    @app.post("/api/reloc/now")
    async def api_reloc_now(force_pose: bool = False) -> dict[str, Any]:
        """Trigger an immediate 6-DoF PnP visual relocalization check (ArUco <3 ms first, then VLoc)."""
        res = await runtime.run_6dof_vloc(reason="manual_api", force_pose=force_pose)
        return {"ok": True, "result": res, "localization": runtime.localization_summary()}

    @app.get("/api/aruco/tags")
    async def api_aruco_tags() -> dict[str, Any]:
        """Return ArUco tag catalog, auto-mapped Frame-A poses, and live detection stats."""
        return {
            "ok": True,
            "aruco": runtime.aruco.snapshot(),
            "catalog": {str(k): v for k, v in sorted(runtime.aruco.catalog.items())},
        }

    @app.post("/api/aruco/tags")
    async def api_aruco_register_tag(body: dict[str, Any]) -> dict[str, Any]:
        """Manually register or override a wall-mounted ArUco tag's Frame-A pose."""
        if "id" not in body or "x_m" not in body or "y_m" not in body:
            raise HTTPException(status_code=400, detail="Provide id, x_m, y_m (optional: z_m, normal_yaw_deg, room, size_m)")
        entry = runtime.aruco.register_manual_tag(
            int(body["id"]),
            x_m=float(body["x_m"]),
            y_m=float(body["y_m"]),
            z_m=float(body.get("z_m", 0.20)),
            normal_yaw_deg=float(body.get("normal_yaw_deg", 0.0)),
            room=str(body.get("room", "")),
            size_m=float(body["size_m"]) if "size_m" in body and body["size_m"] is not None else None,
            role=str(body["role"]) if body.get("role") else None,
        )
        return {"ok": True, "tag": entry, "aruco": runtime.aruco.snapshot()}

    @app.get("/api/aruco/tags/{tag_id}/image.jpg")
    async def api_aruco_tag_image(tag_id: int) -> FileResponse:
        """Serve the annotated FPV visual-proof JPEG where Beni discovered this ArUco tag."""
        entry = runtime.aruco.mapped_tags.get(int(tag_id))
        cap = (entry or {}).get("capture_path") or ""
        if not cap:
            raise HTTPException(status_code=404, detail=f"No proof capture saved for ArUco tag {tag_id}")
        from pathlib import Path

        p = Path(cap)
        if not await asyncio.to_thread(p.is_file):
            raise HTTPException(status_code=404, detail=f"Capture file missing for ArUco tag {tag_id}")
        return FileResponse(p, media_type="image/jpeg")

    @app.delete("/api/aruco/tags/{tag_id}")
    async def api_aruco_delete_tag(tag_id: int) -> dict[str, Any]:
        """Forget one mapped tag so it re-maps cleanly after being relocated."""
        res = runtime.aruco.delete_tag(tag_id)
        return {**res, "aruco": runtime.aruco.snapshot()}

    @app.delete("/api/aruco/tags")
    async def api_aruco_clear_tags() -> dict[str, Any]:
        """Clear all mapped ArUco tag poses."""
        res = runtime.aruco.delete_tag(None)
        return {**res, "aruco": runtime.aruco.snapshot()}

    @app.get("/api/system2/status")
    async def api_system2_status() -> dict[str, Any]:
        """Return asynchronous System-2 spatial reasoning & stuck-recovery status."""
        return {"ok": True, "system2": runtime.system2.snapshot()}

    @app.post("/api/system2/analyze")
    async def api_system2_analyze(apply_to_map: bool = True) -> dict[str, Any]:
        """Run an immediate System-2 (Neon · low) spatial understanding pass on the current camera frame."""
        if not runtime.system2.enabled:
            raise HTTPException(status_code=503, detail="System-2 is disabled or missing CLIPROXY_API_KEY")
        jpg = runtime.link.get_latest_jpeg() if runtime.link.connected else None
        if not jpg:
            raise HTTPException(status_code=409, detail="No live robot camera frame available")
        res = await runtime.system2.analyze_viewpoint(
            jpeg_bytes=jpg,
            x_m=float(runtime.world_model.pose_x_m),
            y_m=float(runtime.world_model.pose_y_m),
            yaw_deg=float(runtime.world_model.pose_yaw_deg),
            ekf_initialized=bool(runtime.world_model.ekf.initialized),
            room=str(runtime.world_model.room_type or "unknown"),
            trigger_reason="manual_api",
            apply_to_map=apply_to_map,
        )
        return {**res, "system2": runtime.system2.snapshot()}

    @app.post("/api/system2/unstick")
    async def api_system2_unstick(body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Ask System 2 (Neon · low) how to unstick Beni right now (optional execute=true for clamped recovery)."""
        payload = body or {}
        if not runtime.system2.enabled:
            raise HTTPException(status_code=503, detail="System-2 is disabled or missing CLIPROXY_API_KEY")
        reason = str(payload.get("reason") or "manual_unstick")
        execute = bool(payload.get("execute", False))
        # Capture STOP generation BEFORE awaiting System 2 so STOP pressed during inference always wins!
        stop_gen_u = int(runtime.executor._stop_gen)
        launch_gen_u = int(getattr(runtime.executor, "_launch_gen", 0) or 0)
        pose_u = robot_motion_fingerprint(runtime.executor, runtime.link)
        advice = await runtime.run_system2_unstick(reason=reason, stuck_context={"source": "api"}, force=True)
        executed = False
        if (
            execute
            and advice.get("ok")
            and advice.get("safe_to_execute")
            and int(runtime.executor._stop_gen) == stop_gen_u
        ):
            tel = runtime.link.telemetry_summary() if runtime.link.connected else {}
            if (
                runtime.link.connected
                and str(tel.get("posture") or "").upper() == "BALANCING"
                and not runtime.executor.is_picked_up_or_tilted
            ):
                backup_m = float(advice.get("backup_m") or 0.0)
                turn_deg = float(advice.get("turn_deg") or 0.0)
                forward_m = float(advice.get("forward_m") or 0.0)
                # Drive-over is only valid for the view it was judged on (no other motion launched meanwhile).
                drive_over_ok = (
                    advice.get("drive_over") is True
                    and int(getattr(runtime.executor, "_launch_gen", 0) or 0) == launch_gen_u
                    and unmoved_since(pose_u, robot_motion_fingerprint(runtime.executor, runtime.link))  # catches joystick motion too
                )

                geo_refused = False

                async def _run_api_unstick() -> None:
                    nonlocal geo_refused
                    if backup_m >= 0.08 and int(runtime.executor._stop_gen) == stop_gen_u:
                        await runtime.executor._drive_move({"direction": "backward", "distance_m": backup_m, "speed": 0.36})
                    if abs(turn_deg) >= 10.0 and int(runtime.executor._stop_gen) == stop_gen_u:
                        await runtime.executor._drive_turn(turn_deg)
                    if forward_m >= 0.12 and int(runtime.executor._stop_gen) == stop_gen_u:
                        wm = runtime.world_model
                        if getattr(getattr(wm, "ekf", None), "initialized", False):
                            yr = math.radians(float(wm.pose_yaw_deg))  # pose already includes the turn above
                            ok_geo, _ = runtime.patrol.is_point_allowed(
                                float(wm.pose_x_m) + math.cos(yr) * forward_m,
                                float(wm.pose_y_m) + math.sin(yr) * forward_m,
                                room=str(getattr(wm, "room_type", "") or ""),
                            )
                            if not ok_geo:
                                geo_refused = True
                                return
                        elif (runtime.patrol.snapshot().get("geofence") or {}).get("enabled"):  # live fence state
                            geo_refused = True  # pose unknown: never walk forward blind under an active geofence
                            return
                        await runtime.executor._drive_move(
                            {"direction": "forward", "distance_m": forward_m, "speed": 0.38,
                             "high_clearance": advice.get("raise_body") is True},
                            drive_over=drive_over_ok,
                        )

                await runtime.executor.run_exclusive_motion("api:system2_unstick", _run_api_unstick)
                executed = int(runtime.executor._stop_gen) == stop_gen_u and not geo_refused
        return {"ok": bool(advice.get("ok")), "executed": executed, "advice": advice, "system2": runtime.system2.snapshot()}

    @app.post("/api/system2/consolidate")
    async def api_system2_consolidate(max_views: int = 8) -> dict[str, Any]:
        """Run a multi-view System-2 consolidation audit across saved pose-tagged keyframes."""
        if not runtime.system2.enabled:
            raise HTTPException(status_code=503, detail="System-2 is disabled or missing CLIPROXY_API_KEY")
        res = await runtime.system2.consolidate_saved_keyframes(max_views=max(1, min(10, int(max_views))))
        return {**res, "floorplan": runtime.floorplan_store.snapshot(), "system2": runtime.system2.snapshot()}

    @app.post("/api/navigate/to")
    async def api_navigate_to(body: dict[str, Any]) -> dict[str, Any]:
        """Tap-to-navigate in metric Frame A (`{x_m, y_m}`) or to a saved place (`{place}`)."""
        preview_only = bool(body.get("preview_only", False))
        auto_stand = bool(body.get("auto_stand", True))

        if "x_m" in body and "y_m" in body:
            import math

            try:
                tx = float(body["x_m"])
                ty = float(body["y_m"])
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="x_m and y_m must be finite numbers") from exc
            if not (math.isfinite(tx) and math.isfinite(ty)):
                raise HTTPException(status_code=400, detail="x_m and y_m must be finite numbers")
            rm_hint = str(body.get("room_id") or runtime.world_model.room_type or "living room")
            label = str(body.get("label") or f"{rm_hint.title()} ({tx:.2f}m, {ty:.2f}m)").strip()
        elif body.get("place"):
            name = str(body["place"]).strip().lower()
            spot = runtime.executor.places.get(name)
            if not spot:
                return {"ok": False, "error": f"Unknown saved place '{name}'"}
            tx, ty = float(spot["x"]), float(spot["y"])
            rm_hint = str(runtime.world_model.room_type or "living room")
            label = name.title()
        else:
            raise HTTPException(status_code=400, detail="Provide metric x_m/y_m or saved place")

        from beni_droid.floorplan_mapper import plan_floorplan_waypoints

        start_x = float(runtime.world_model.pose_x_m)
        start_y = float(runtime.world_model.pose_y_m)
        if getattr(runtime.link, "is_physical", False):
            lx, ly, _, _ = runtime.executor._live_pose()
            start_x, start_y = float(lx), float(ly)

        taught_routes = None
        taught_path = Path(runtime.config.data_dir) / "nav_routes.json"
        if taught_path.is_file():
            try:
                raw_tr = json.loads(taught_path.read_text(encoding="utf-8"))
                taught_routes = raw_tr.get("routes") if isinstance(raw_tr, dict) else (raw_tr if isinstance(raw_tr, list) else None)
            except Exception:
                taught_routes = None

        planned_wps = plan_floorplan_waypoints(
            start_x,
            start_y,
            tx,
            ty,
            runtime.floorplan_store.snapshot(),
            target_room=rm_hint,
            geofence_fn=runtime.patrol.is_point_allowed,
            taught_routes=taught_routes,
        )
        if not planned_wps:
            target = {"room_id": rm_hint, "x_m": round(tx, 3), "y_m": round(ty, 3), "direct": False, "metric_3d": True}
            return {
                "ok": False,
                "error": "No collision-free route found around walls/furniture/geofence",
                "target": target,
                "route": {"ok": False, "total_dist_m": 0.0, "waypoints": []},
            }
        total_path_m = 0.0
        px, py = start_x, start_y
        for wp in planned_wps:
            total_path_m += ((float(wp["x_m"]) - px) ** 2 + (float(wp["y_m"]) - py) ** 2) ** 0.5
            px, py = float(wp["x_m"]), float(wp["y_m"])
        target = {"room_id": rm_hint, "x_m": round(tx, 3), "y_m": round(ty, 3), "direct": len(planned_wps) <= 1, "metric_3d": True}
        route = {
            "ok": True,
            "total_dist_m": round(total_path_m, 2),
            "waypoints": planned_wps,
        }
        if preview_only:
            return {"ok": True, "preview": True, "target": target, "route": route}
        if not runtime.link.connected or runtime.link.client is None:
            return {"ok": False, "error": "Not connected to Beni", "target": target, "route": route}
        if getattr(runtime.link, "is_physical", False):
            _, _, _, is_vio = runtime.executor._live_pose()
            if not is_vio and not getattr(getattr(runtime.world_model, "ekf", None), "initialized", False):
                return {"ok": False, "error": "Waiting for first 6-DoF VLoc pose lock — tap Re-localize first!", "target": target, "route": route}

        now_m = time.monotonic()
        runtime._last_user_activity_ts = now_m
        runtime._last_explicit_drive_ts = now_m
        res = await runtime.executor.start_map_navigation(
            gx=tx,
            gy=ty,
            label=label,
            target_room=rm_hint,
            waypoints=route["waypoints"],
            auto_stand=auto_stand,
            on_relocalize=lambda: runtime.run_6dof_vloc(reason="realtime_nav_vloc", force_pose=False),
        )
        return {**res, "target": target, "route": route}

    @app.post("/api/navigate/cancel")
    async def api_navigate_cancel() -> dict[str, Any]:
        res = await runtime.executor.preempt_stop(estop=False, beep=False)
        return {"ok": True, "stop": res, "navigation": runtime.executor.navigation_status()}

    @app.post("/api/robot/posture")
    async def api_robot_posture(body: dict[str, Any]) -> dict[str, Any]:
        """Stand up or sit/fold Beni from the UI toolbar (MotionCore's stand/sit sequences; returns the real outcome)."""
        if not runtime.link.connected or runtime.link.client is None:
            return {"ok": False, "error": "Not connected to Beni"}
        action = str(body.get("action") or "").strip().lower()
        runtime._last_user_activity_ts = time.monotonic()
        if action in ("stand", "stand_up"):
            ok = await runtime.executor._ensure_standing(force=True)
            return {"ok": bool(ok), "action": "stand"}
        if action in ("sit", "fold", "sit_down"):
            if runtime.executor._check_live_tilt(runtime.link.client):
                return {"ok": False, "action": "sit", "error": runtime.executor._tilt_interlock_detail or "Tilted / picked up"}
            # One scoped manual lease taken before any await (no global STOP-then-reacquire): a STOP at any point
            # revokes it, so this sit can never fold after a later STOP. MotionCore's sequence: the real outcome.
            npc = getattr(runtime, "npc", None)
            if npc is not None:
                npc.goals.cancel_all("Toolbar sit")
            res = await runtime.executor.operator_sit(runtime.link.client, label="toolbar sit")
            return {**res, "action": "sit"}
        raise HTTPException(status_code=400, detail="action must be 'stand' or 'sit'")

    @app.get("/api/floorplan/semantic")
    async def api_floorplan_semantic() -> dict[str, Any]:
        """Return the persistent Frame-A architectural floor plan (walls, doors, floor zones, furniture, mission)."""
        return {
            "ok": True,
            "floorplan": runtime.floorplan_store.snapshot(),
        }

    @app.post("/api/floorplan/mission")
    async def api_floorplan_mission(body: dict[str, Any]) -> dict[str, Any]:
        """Arm, pause, reset, or re-extract walls for the next-boot House Floor Plan Mapping Mission."""
        if body.get("reextract_walls"):
            map_3d = await runtime.load_3d_room_map()
            if map_3d and map_3d.get("xyz_f32_b64"):
                await asyncio.to_thread(runtime.floorplan_store.seed_walls_from_3d_map, map_3d, force=True)
        if body.get("consolidate"):
            runtime.floorplan_store.consolidate_semantics(prune_noise=bool(body.get("prune_noise", True)))
        if "armed" in body or body.get("reset"):
            armed = bool(body.get("armed", True))
            reset = bool(body.get("reset", False))
            note = str(body.get("note") or "").strip()[:180]
            runtime.floorplan_store.arm_mission(armed=armed, reset=reset, note=note)
        snap = runtime.floorplan_store.snapshot()
        await runtime._broadcast_json({"type": "floorplan_semantic_updated", "floorplan": snap})
        return {"ok": True, "floorplan": snap}

    @app.get("/api/survey")
    async def api_survey_get() -> dict[str, Any]:
        """Live patrol + world model snapshot for `/floorplan` UI."""
        return {
            "ok": True,
            "survey": runtime.patrol.snapshot(),
            "world": runtime.world_model.snapshot(),
        }

    @app.post("/api/survey/config")
    async def api_survey_config(body: dict[str, Any]) -> dict[str, Any]:
        """Toggle 6-DoF auto-patrol or adjust patrol cadence live."""
        if "auto_patrol_enabled" in body:
            runtime.patrol.auto_patrol_enabled = bool(body["auto_patrol_enabled"])
        if "patrol_interval_s" in body:
            runtime.patrol.patrol_interval_s = max(5.0, float(body["patrol_interval_s"]))
        if "patrol_idle_min_s" in body:
            runtime.patrol.patrol_idle_min_s = max(5.0, float(body["patrol_idle_min_s"]))
        return {"ok": True, "survey": runtime.patrol.snapshot()}

    @app.post("/api/survey/run")
    async def api_survey_run(body: dict[str, Any] | None = None) -> dict[str, Any]:
        """On-demand VLM room scene scan (uses local MacBook Gemma-4; cloud strictly follows server config)."""
        jpg = runtime.link.get_latest_jpeg() if runtime.link.connected else None
        if not jpg:
            return {"ok": False, "error": "No live FPV frame available"}
        reason = str((body or {}).get("reason") or "manual_ui")
        allow_cloud = bool(runtime.config.allow_cloud_vlm_fallback)
        res = await runtime.world_model.analyze_scene(jpg, reason=reason, allow_cloud_fallback=allow_cloud)
        await runtime._broadcast_json({"type": "world_updated", "world": runtime.world_model.snapshot(), "survey": runtime.patrol.snapshot()})
        return {"ok": bool(res.get("ok")), "scan": res, "world": runtime.world_model.snapshot()}

    @app.get("/api/verification/live")
    async def api_verification_live() -> dict[str, Any]:
        """Return the persistent interrupt-resilient 6-gate physical verification report."""
        from beni_droid.live_verifier import LivePhysicalVerifier

        v = LivePhysicalVerifier(runtime.config.data_dir)
        return {"ok": True, "verification": v.snapshot(), "markdown": v.render_markdown()}

    @app.get("/api/verification/proof.jpg")
    async def api_verification_proof_jpg() -> Response:
        """Return the latest saved live physical verification FPV proof frame."""
        proof_path = runtime.config.data_dir / "live_verify_fpv.jpg"
        if not proof_path.is_file():
            raise HTTPException(status_code=404, detail="No live verification proof image yet")
        return Response(content=proof_path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/verification/reset")
    async def api_verification_reset() -> dict[str, Any]:
        """Reset all 6 physical verification gates and signal the persistent verifier worker."""
        from beni_droid.live_verifier import LivePhysicalVerifier

        v = LivePhysicalVerifier(runtime.config.data_dir)
        res = v.reset(reason="api_reset")
        with contextlib.suppress(Exception):
            (runtime.config.data_dir / "live_verification_reset.flag").write_text(str(time.time()), encoding="utf-8")
        return res

    @app.get("/api/frame.jpg")
    async def api_frame_jpg() -> Response:
        jpg = runtime.link.get_latest_jpeg() if runtime.link.connected else None
        if not jpg:
            raise HTTPException(status_code=503, detail="No live FPV frame available")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/video.mjpg")
    async def api_video_mjpg() -> StreamingResponse:
        async def _shutdown_aware_mjpeg():
            q = runtime.link.video_hub.subscribe_jpeg()
            try:
                while not runtime._shutdown_event.is_set():
                    try:
                        jpg = await asyncio.wait_for(q.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpg + b"\r\n"
            finally:
                runtime.link.video_hub.unsubscribe_jpeg(q)

        return StreamingResponse(_shutdown_aware_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")
