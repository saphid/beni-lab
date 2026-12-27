"""FastAPI + WebSocket Star Wars Droid Control Studio server for Beni."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from beni_droid.actions import DroidExecutor
from beni_droid.addressee_detector import AddresseeDetector, extract_speech_prosody
from beni_droid.aruco_localizer import ArucoLocalizer
from beni_droid.ble_onboarding import host_wifi_capabilities, scan_ble_robots
from beni_droid.brain import DroidAction, DroidBrain, DroidPlan
from beni_droid.config import DroidConfig
from beni_droid.depth_contract import CAM_HEIGHT_RANGE_M, DEPTH_CONTRACT_VERSION
from beni_droid.motion_core import prefer_motor_latency
from beni_droid.droid_voice import DROID_STYLES, DroidUtterance, get_droid_synth, register_droid_tts
from beni_droid.eye_lighting import EyeLightingController
from beni_droid.floorplan_mapper import HouseMappingMission, SemanticFloorplanStore
from beni_droid.household import KNOWN_VOICE_TIERS, require_roster_for_mode, synthetic_voice_identity
from beni_droid.local_planner import DepthTraversabilitySnapshot
from beni_droid.npc_brain import NpcDirector
from beni_droid.patrol import AutoPatrolController
from beni_droid.person_identity import PersonIdentityBinder
from beni_droid.robot_link import DroidRobotLink
from beni_droid.plant_service import register_plant_routes
from beni_droid.routes_nav import register_nav_and_media_routes
from beni_droid.sdk_protocol import (
    MANUAL_PARAM_SPECS,
    NAV_FLAG_NAMES,
    query_manual_params,
    set_tracking_human_height,
    set_tracking_uwb_follow,
    summarize_hms_alerts,
    update_manual_param,
)
from beni_droid.speaker_locator import SpeakerLocator
from beni_droid.system2_budget import System2CallBudget
from beni_droid.system2_spatial import System2SpatialThinker
from beni_droid.utterance_monitor import UtteranceHealthMonitor
from beni_droid.voice_gate import REFUSAL_REASON, STOP_COMMANDS, apply_voice_gate
from beni_droid.vad import StreamingVad, clean_speech_wav
from beni_droid.visual_reflex import ClearanceEstimate, analyze_clearance
from beni_droid.voice_identity import OwnerVoiceVerifier, owner_centroid_path
from beni_droid.world_model import RoomWorldModel

DEFAULT_BODY_HEIGHT = 16.0 / 31.0

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ConnectBody(BaseModel):
    flow: str = "simulator"
    host: str = ""
    ucp_port: int = 9007
    bind_interface: str = ""
    ble_address: str = ""


class CommandBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=400)


class DirectActionBody(BaseModel):
    cmd: str
    args: dict[str, Any] = Field(default_factory=dict)
    beep_style: str | None = None
    subtitle: str | None = None
    # Simulator-only test hooks (scripts/smoke --scenario follow): act as if this household member just spoke
    # `sim_transcript` (a spoken turn: it mints that turn's follow authorization through the same checks), and what a
    # face/appearance recognizer would report for a target ({"target_id", "person_id", "age_group"}).
    # Refused (403) unless the service is simulator-only and the link is positively not physical.
    sim_speaker: str | None = None
    sim_transcript: str | None = None
    sim_visual_identity: dict[str, Any] | None = None


class BeepBody(BaseModel):
    style: str = "affirmative"
    subtitle: str = ""


class MicToggleBody(BaseModel):
    enabled: bool


class PlaceBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)


class SettingsBody(BaseModel):
    engine: str | None = None
    stt_provider: str | None = None
    audio_cleanup_enabled: bool | None = None
    droid_persona: str | None = None
    speaker_output: str | None = None
    beep_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    eye_brightness: float | None = Field(default=None, ge=0.0, le=1.0)
    auto_eye_brightness: bool | None = None
    wake_word_enabled: bool | None = None
    idle_life_enabled: bool | None = None
    auto_hunt: bool | None = None
    auto_enable_robot_mic: bool | None = None
    allow_blind_plaintext_motion: bool | None = None
    visual_obstacle_guard: bool | None = None
    carpet_climb_assist: bool | None = None
    auto_patrol_enabled: bool | None = None
    vad_threshold_rms: float | None = Field(default=None, ge=0.004, le=0.15)
    vad_end_silence_ms: int | None = Field(default=None, ge=120, le=1000)


class EyesBody(BaseModel):
    brightness: float | None = Field(default=None, ge=0.0, le=1.0)
    auto: bool | None = None


class DriveJogBody(BaseModel):
    lx: float = Field(default=0.0, ge=-1.0, le=1.0)
    ly: float = Field(default=0.0, ge=-1.0, le=1.0)
    rx: float = Field(default=0.0, ge=-1.0, le=1.0)  # +rx = turn right, -rx = turn left (auto-scaled by yaw_sign)
    duration_s: float = Field(default=0.45, ge=0.1, le=2.5)
    height: float | None = Field(default=None, ge=0.05, le=0.98)


class ProvisionWifiBody(BaseModel):
    ssid: str = Field(..., min_length=1, max_length=64)
    password: str = ""


class BlePairWifiBody(BaseModel):
    ssid: str = Field(..., min_length=1, max_length=64)
    password: str = ""
    ble_address: str = ""
    use_simulator_ble: bool = False
    wait_for_button_sec: float = Field(default=35.0, ge=3.0, le=90.0)


class DroidRuntime:
    """Coordinates voice capture, hybrid AI brain, robot executor, and live WebSocket clients."""

    def __init__(self, config: DroidConfig) -> None:
        # Fail closed before anything starts: the live robot never runs on the bundled fictional roster.
        require_roster_for_mode(simulator_only=bool(getattr(config, "simulator_only", False)))
        self.config = config
        register_droid_tts()
        self.synth = get_droid_synth()
        self.brain = DroidBrain(config)
        self.robot_vad = StreamingVad(
            sample_rate=config.vad_sample_rate,
            threshold_rms=config.vad_threshold_rms,
            min_speech_ms=config.vad_min_speech_ms,
            end_silence_ms=config.vad_end_silence_ms,
            max_utterance_ms=config.vad_max_utterance_ms,
            pre_roll_ms=config.vad_pre_roll_ms,
            echo_guard_tail_ms=config.echo_guard_tail_ms,
        )
        self.link = DroidRobotLink(
            on_robot_pcm=self._on_robot_mic_pcm,
            on_reconnected=self._on_physical_reconnected,
            simulator_only=bool(getattr(config, "simulator_only", False)),
        )
        self.eye_lighting = EyeLightingController(self.link, config)
        self.voice_verifier = OwnerVoiceVerifier(
            centroid_path=owner_centroid_path(config.data_dir),
            data_dir=config.data_dir,
        )
        self.person_binder = PersonIdentityBinder(config.data_dir, voice_verifier=self.voice_verifier)
        self.addressee_detector = AddresseeDetector()
        self.person_binder._gaze_estimator = self.addressee_detector.gaze_estimator
        self._last_ddsd: dict[str, Any] = {}
        self._last_depth_snap: DepthTraversabilitySnapshot = DepthTraversabilitySnapshot()
        self._depth_backoff_until: dict[str, float] = {}
        self.npc = NpcDirector(config.data_dir)
        self.monitor = UtteranceHealthMonitor(config.data_dir)
        self._last_monitor_heal_ts: float = 0.0
        self._last_reloc_check_ts: float = 0.0
        self._reloc_pending_reason: str = "boot"
        self._reloc_inflight: bool = False
        self._vloc_http: httpx.AsyncClient | None = None
        self._vloc_backoff_until: dict[str, float] = {}
        self._vloc_map_cache: dict[str, Any] | None = None
        self.world_model = RoomWorldModel(
            config,
            person_binder=self.person_binder,
            npc_director=self.npc,
        )
        self.speaker_locator = SpeakerLocator(config, self.world_model, person_binder=self.person_binder)
        self.patrol = AutoPatrolController(
            self.world_model,
            data_dir=config.data_dir,
            auto_patrol_enabled=bool(config.auto_patrol_enabled),
        )
        self.patrol.runtime = self  # live manual-drive flag for STOP-safe recovery checks
        self.floorplan_store = SemanticFloorplanStore(config.data_dir)
        self.aruco = ArucoLocalizer(map_path=Path(config.data_dir) / "aruco_tags.json")
        self._last_aruco_ts: float = 0.0
        self._aruco_inflight: bool = False
        self.system2 = System2SpatialThinker(
            enabled=bool(config.system2_enabled),
            api_base=config.system2_api_base,
            api_key=config.system2_api_key,
            model=config.system2_model,
            reasoning_effort=config.system2_reasoning_effort,
            min_yaw_delta_deg=config.system2_min_yaw_delta_deg,
            min_pos_delta_m=config.system2_min_pos_delta_m,
            min_interval_s=config.system2_min_interval_s,
            budget=System2CallBudget(
                state_path=Path(config.data_dir) / "system2_budget.json",
                max_calls_per_hour=config.system2_max_calls_per_hour,
                max_calls_per_day=config.system2_max_calls_per_day,
                max_tokens_per_week=config.system2_max_tokens_per_week,
                background_share=config.system2_background_share,
            ),
            floorplan_store=self.floorplan_store,
            world_model=self.world_model,
            on_spatial_update=self._on_system2_spatial_update,
        )
        self.mapping_mission = HouseMappingMission(
            self.floorplan_store,
            self.world_model,
            self.patrol,
            config,
        )
        self._last_user_activity_ts: float = time.monotonic()
        self._last_explicit_drive_ts: float = 0.0
        self._last_addressed_activity_ts: float = time.monotonic()
        self._last_speech_ts: float = 0.0
        self._last_addressed_speech_ts: float = 0.0
        self._last_ambient_orient_ts: float = 0.0
        self._last_ear_perk_ts: float = 0.0
        self._last_voice_wakeup_suppress_ts: float = 0.0
        self._audio_lock = threading.Lock()
        self.executor = DroidExecutor(
            self.link,
            config,
            synth=self.synth,
            on_beep=self._broadcast_beep,
            on_event=self._on_executor_event,
            on_echo_guard=self._apply_echo_guard,
            eye_lighting=self.eye_lighting,
            world_model=self.world_model,
            speaker_locator=self.speaker_locator,
            npc_director=self.npc,
            person_binder=self.person_binder,
            on_relocalize=lambda: self.run_6dof_vloc(reason="realtime_nav_vloc", force_pose=False),
            on_patrol_control=self._handle_patrol_control,
            on_depth_scan=self.run_depth_traversability,
            geofence_fn=self.patrol.is_point_allowed,
            floorplan_provider=self.floorplan_store.snapshot,
            geofence_enabled_fn=lambda: bool((self.patrol._geofence or {}).get("enabled")),
        )
        self.executor.allow_blind_plaintext_motion = bool(config.allow_blind_plaintext_motion)

        self._ws_clients: set[WebSocket] = set()
        self._browser_vads: dict[int, StreamingVad] = {}
        self._log: deque[dict[str, Any]] = deque(maxlen=60)
        self._utterance_wavs: dict[int, bytes] = {}
        self._utterance_raw_wavs: dict[int, bytes] = {}
        self._utterance_order: deque[int] = deque(maxlen=25)
        self._turn_seq = int(time.time() * 1000)
        self._last_latency: dict[str, Any] = {}
        self._last_clearance: ClearanceEstimate = ClearanceEstimate()
        self._last_clearance_ts: float = 0.0
        self._last_processed_frame_id: int = -1
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._telemetry_task: asyncio.Task[None] | None = None
        self._hunt_task: asyncio.Task[None] | None = None
        self._world_task: asyncio.Task[None] | None = None
        self._shutdown_event = asyncio.Event()
        self._manual_drive_active: bool = False
        self._manual_drive_ts: float = 0.0
        self._manual_drive_cmd: tuple[float, float, float] = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
        self._last_robot_rms_push = 0.0
        self._last_mic_watchdog_ts = 0.0
        self._last_firmware_takeover_guard_ts = 0.0
        self._utterance_seq: int = 0
        self._last_executed_utterance_seq: int = 0
        self._guard_inflight: bool = False
        self._mic_watchdog_inflight: bool = False
        self._idle_tick_inflight: bool = False
        self._user_disconnected: bool = False
        self._disconnect_gen: int = 0
        self._user_mic_muted: bool = False
        self._mind_events: deque[dict[str, Any]] = deque(maxlen=25)
        self._active_user_goal: str = ""
        self._last_instruction_result: dict[str, Any] | None = None

    async def _handle_patrol_control(self, mode: str) -> dict[str, Any]:
        """Pause or resume patrol & floor-plan mapping while preserving exact checkpoint progress."""
        action = str(mode or "").strip().lower()
        if action == "stop":
            self.patrol.auto_patrol_enabled = False
            m = self.mapping_mission.pause()
            logger.info("Voice/operator paused patrol & mapping (checkpoint preserved)")
        else:
            self.patrol.auto_patrol_enabled = True
            m = self.mapping_mission.resume()
            # Reset addressed idle timer slightly so resumed patrol starts promptly (~5s)
            self._last_addressed_activity_ts = min(self._last_addressed_activity_ts, time.monotonic() - 4.0)
            self._last_user_activity_ts = min(self._last_user_activity_ts, time.monotonic() - 8.0)
            logger.info("Voice/operator resumed patrol & mapping from saved checkpoint")
        fp_snap = self.floorplan_store.snapshot()
        await self._broadcast_json(
            {
                "type": "world_updated",
                "world": self.world_model.snapshot(),
                "survey": self.patrol.snapshot(),
                "floorplan_semantic": fp_snap,
            }
        )
        await self._broadcast_json({"type": "floorplan_semantic_updated", "floorplan": fp_snap})
        return {"ok": True, "auto_patrol_enabled": self.patrol.auto_patrol_enabled, "mission": m}

    def invalidate_pending_utterances(self) -> None:
        """Immediately halt manual drive and supersede any in-flight STT/planning voice turns."""
        self._manual_drive_active = False
        self._manual_drive_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
        self._last_addressed_activity_ts = time.monotonic()
        self._utterance_seq += 1
        self._last_executed_utterance_seq = self._utterance_seq

    async def startup(self) -> None:
        prefer_motor_latency()  # the motor loop shares the GIL with perception/speech threads
        self._loop = asyncio.get_running_loop()
        if not self.config.skip_startup_warmup:
            self._spawn(self.brain.warmup(), "brain-warmup")
            if self.voice_verifier.available:
                self._spawn(asyncio.to_thread(self.voice_verifier._ensure_family_embedder), "voice-id-warmup")
        # Prefer physical Beni immediately if reachable right now!
        connected_physical = False
        if self.config.robot_host:
            try:
                await self.link.connect_robot(flow="lan_sta", host=self.config.robot_host)
                connected_physical = True
            except Exception as exc:
                logger.info("Configured robot_host %s unavailable on startup: %s", self.config.robot_host, exc)
        elif self.config.auto_hunt:
            found = await self.link.probe_physical_beni()
            if found is not None:
                try:
                    await self.link.connect_robot(
                        flow=found["flow"], host=found["host"], bind_interface=found["bind_interface"]
                    )
                    connected_physical = True
                except Exception as exc:
                    logger.info("Auto-hunt initial connect failed (%s): %s", found, exc)

        if connected_physical:
            await self._on_physical_connected()
        elif self.config.start_simulator:
            with contextlib.suppress(Exception):
                await self.link.connect_simulator()

        self._telemetry_task = asyncio.create_task(self._telemetry_loop(), name="droid-telemetry")
        self._hunt_task = asyncio.create_task(self._auto_hunt_loop(), name="droid-auto-hunt")
        self._world_task = asyncio.create_task(self._world_scan_loop(), name="droid-world-scan")
        # Seed geometric Frame-A walls from the existing 3D room point cloud if not yet extracted
        if not self.floorplan_store.snapshot().get("walls"):
            with contextlib.suppress(Exception):
                map_3d = await self.load_3d_room_map()
                if map_3d and map_3d.get("xyz_f32_b64"):
                    await asyncio.to_thread(self.floorplan_store.seed_walls_from_3d_map, map_3d)

    async def _publish_voice_wakeup(self, client: Any, enabled: bool) -> None:
        """Pause or resume Beni's built-in offline wake-word assistant with a future deadline_ns."""
        audio = getattr(client, "audio", None)
        if audio is None or not hasattr(audio, "set_voice_wakeup"):
            return
        bus = getattr(audio, "_bus", None)
        next_sid = getattr(audio, "_next_session_id", None)
        if bus is not None and callable(next_sid) and hasattr(bus, "publish"):
            sid = next_sid()
            # nebi's default set_voice_wakeup uses deadline_ns=time.time_ns() (already expired on arrival!),
            # and a short 30s deadline expires 30s after connect — letting built-in "Hi Nebi" wake-word re-enable!
            # Use a 24-hour deadline when suppressing (state=0) so onboard voice recognition stays paused.
            horizon_ns = 86_400_000_000_000 if not enabled else 30_000_000_000
            bus.publish(
                "/cmd/audio/voice_session_control",
                session_id=sid,
                control_seq=sid,
                state=1 if enabled else 0,
                deadline_ns=int(time.time_ns()) + horizon_ns,
            )
            return
        await audio.set_voice_wakeup(enabled)

    async def _assert_exclusive_control(self, *, set_manual_mission: bool = False, sync_clock: bool = False) -> None:
        """Suppress Beni's built-in offline wake-word & autonomous pet/ego modes so beni-droid owns the robot."""
        if not self.link.is_physical or self.link.client is None or self.link.direct_ucp_plaintext:
            return
        client = self.link.client
        # 0. Sync robot wall clock on attach/reconnect so voice_session_control timestamps align!
        if sync_clock:
            sys_ctrl = getattr(client, "system", None)
            if sys_ctrl is not None and hasattr(sys_ctrl, "sync_time"):
                try:
                    await sys_ctrl.sync_time(timeout=1.5)
                except Exception as exc:
                    logger.debug("sync_time skipped: %s", exc)
        # 1. Pause Beni's built-in offline wake-word assistant so it never fights beni-droid on "Hey Beni"!
        try:
            await self._publish_voice_wakeup(client, False)
            self._last_voice_wakeup_suppress_ts = time.monotonic()
        except Exception as exc:
            logger.warning("set_voice_wakeup(False) failed: %s", exc)
        # 2. Keep Scheduler in CAMERA/MANUAL (1/0) with official tight-radius landscape mode_params!
        if set_manual_mission:
            motion = getattr(client, "motion", None)
            if motion is not None and hasattr(motion, "set_mission"):
                from nebi.types import CameraSubMode, MissionId
                from beni_droid.sdk_protocol import apply_indoor_steering_profile, build_manual_mode_params

                try:
                    manual_params = build_manual_mode_params(
                        drive_mode=0,
                        speed_radius_priority=1,
                        control_orientation=2,
                    )
                    try:
                        res = await motion.set_mission(
                            MissionId.CAMERA,
                            int(CameraSubMode.MANUAL),
                            mode_params=manual_params,
                            timeout=1.5,
                        )
                    except TypeError:
                        res = await motion.set_mission(MissionId.CAMERA, int(CameraSubMode.MANUAL), timeout=1.5)
                    rc = res.get("result_code", 0) if isinstance(res, dict) else getattr(res, "result_code", 0)
                    if rc not in (0, None):
                        logger.warning("set_mission(CAMERA/MANUAL) rejected with result_code=%s", rc)
                except Exception as exc:
                    logger.warning("set_mission(CAMERA/MANUAL) failed: %s", exc)
            # 3. Apply calibrated indoor steering profile (1.1 m/s max, 125 deg/s, filter_param=0.14 vs laggy 0.025!)
            if sync_clock:
                try:
                    from beni_droid.sdk_protocol import apply_indoor_steering_profile

                    prof = await apply_indoor_steering_profile(client, timeout=1.2)
                    if prof.get("applied"):
                        logger.info("Applied indoor firmware steering profile: %s", prof["applied"])
                except Exception as exc:
                    logger.debug("apply_indoor_steering_profile skipped: %s", exc)

    async def _on_physical_reconnected(self) -> None:
        """Immediately restore steady BLUE eyes, exclusive control, and robot mic after an auto-reconnect."""
        if not self.link.is_physical:
            return
        logger.info("Physical Beni link recovered — restoring blue eyes, exclusive control & mic!")
        self.world_model.ekf.invalidate("reconnected")
        self._reloc_pending_reason = "reconnected"
        # Apply solid droid BLUE eyes FIRST before sync_time/set_mission RPCs so eyes never sit white for 3s!
        await self.eye_lighting.apply_idle_hold(force=True)
        await self._assert_exclusive_control(set_manual_mission=True, sync_clock=True)
        self._last_firmware_takeover_guard_ts = time.monotonic()
        await self.eye_lighting.apply_idle_hold(force=False)
        if self.config.auto_enable_robot_mic and not self._user_mic_muted and not self.link.direct_ucp_plaintext:
            try:
                await self.link.set_robot_mic_listening(
                    True, should_enable=lambda: bool(self.config.auto_enable_robot_mic and not self._user_mic_muted)
                )
            except Exception as exc:
                logger.warning("Mic restore on reconnect failed: %s", exc)

    async def _on_physical_connected(self) -> None:
        """Take exclusive control of Beni (disable built-in voice/ego), enable mic, set steady BLUE eyes."""
        self.world_model.ekf.invalidate("connected")
        # Turn Beni's eyes solid vivid droid BLUE immediately BEFORE sync_time/set_mission/mic awaits!
        if hasattr(self.link, "get_latest_jpeg"):
            self.eye_lighting.update_from_frame(self.link.get_latest_jpeg())
        await self.eye_lighting.apply_idle_hold(force=True)
        await self._assert_exclusive_control(set_manual_mission=True, sync_clock=True)
        self._last_firmware_takeover_guard_ts = time.monotonic()
        if self.config.auto_enable_robot_mic and not self._user_mic_muted and not self.link.direct_ucp_plaintext:
            try:
                await self.link.set_robot_mic_listening(
                    True, should_enable=lambda: bool(self.config.auto_enable_robot_mic and not self._user_mic_muted)
                )
            except Exception as exc:
                logger.warning("Initial robot mic enable failed: %s", exc)
        await self.eye_lighting.apply_idle_hold(force=False)
        await self.executor.emit_beep("happy", subtitle="Physical Beni online!", expression="")
        await self._broadcast_json({"type": "physical_attached", "connection": self.link.status()})
        self._reloc_pending_reason = "boot"

    async def _world_scan_loop(self) -> None:
        """Autonomous 6-DoF room patrol loop (zero background cloud VLM spam)."""
        try:
            await asyncio.sleep(3.0)
            while True:
                try:
                    if self.link.connected and self.link.is_physical:
                        now_p = time.monotonic()
                        tel = self.link.telemetry_summary()
                        is_busy = bool(self.executor.busy or self._manual_drive_active)
                        if not self.patrol.auto_patrol_enabled:
                            pass
                        elif self.mapping_mission.is_armed:
                            addressed_speech_s = (now_p - self._last_addressed_speech_ts) if self._last_addressed_speech_ts > 0.0 else 999.0
                            addressed_idle_s = now_p - self._last_addressed_activity_ts
                            map_res = await self.mapping_mission.maybe_step(
                                executor=self.executor,
                                link=self.link,
                                tel=tel,
                                is_busy=is_busy,
                                idle_s=addressed_idle_s,
                                recent_speech_s=addressed_speech_s,
                                safety_hold=self.executor.is_picked_up_or_tilted,
                                on_relocalize=lambda: self.run_6dof_vloc(reason="floorplan_mapping_vloc", force_pose=False),
                            )
                            if map_res.get("acted"):
                                await self._broadcast_json(
                                    {
                                        "type": "floorplan_semantic_updated",
                                        "floorplan": self.floorplan_store.snapshot(),
                                        "mapping": map_res,
                                    }
                                )
                        else:
                            addressed_speech_s = now_p - self._last_addressed_speech_ts if self._last_addressed_speech_ts > 0 else 999.0
                            addressed_idle_s = now_p - self._last_addressed_activity_ts
                            patrol_res = await self.patrol.maybe_patrol_step(
                                executor=self.executor,
                                link=self.link,
                                tel=tel,
                                is_busy=is_busy,
                                idle_s=addressed_idle_s,
                                recent_speech_s=addressed_speech_s,
                                safety_hold=self.executor.is_picked_up_or_tilted,
                                npc_director=self.npc,
                                floorplan_snap=self.floorplan_store.snapshot(),
                                on_relocalize=lambda: self.run_6dof_vloc(reason="realtime_nav_vloc", force_pose=False),
                                on_system2_unstick=self.run_system2_unstick if self.system2.enabled else None,
                            )
                            if patrol_res.get("acted"):
                                await self._broadcast_json(
                                    {
                                        "type": "world_updated",
                                        "world": self.world_model.snapshot(),
                                        "survey": self.patrol.snapshot(),
                                        "household_beliefs": self.npc.blackboard.all_person_beliefs(),
                                        "patrol": patrol_res,
                                    }
                                )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Auto-patrol loop error: %s", exc)
                await asyncio.sleep(1.5)
        except asyncio.CancelledError:
            pass

    async def _auto_hunt_loop(self) -> None:
        """Continuously watches for physical Beni on USB-C / SoftAP / LAN and auto-switches over."""
        try:
            while True:
                await asyncio.sleep(4.0)
                if self._user_disconnected or not self.config.auto_hunt or self.link.is_physical or self.link._lock.locked():
                    continue
                disc_gen = self._disconnect_gen
                found = await self.link.probe_physical_beni()
                if found is None or self._user_disconnected or self._disconnect_gen != disc_gen:
                    continue
                logger.info("Physical Beni detected via %s (%s) — auto-connecting!", found["flow"], found["host"])
                try:
                    await self.executor.preempt_stop(estop=False, beep=False)
                    if self._user_disconnected or self._disconnect_gen != disc_gen:
                        continue
                    await self.link.connect_robot(
                        flow=found["flow"], host=found["host"], bind_interface=found["bind_interface"]
                    )
                    if self._user_disconnected or self._disconnect_gen != disc_gen:
                        await self.link.disconnect()
                        continue
                    await self._on_physical_connected()
                except Exception as exc:
                    logger.debug("Auto-hunt attach attempt failed: %s", exc)
        except asyncio.CancelledError:
            pass

    async def shutdown(self) -> None:
        self._shutdown_event.set()
        for task in (self._hunt_task, self._telemetry_task, self._world_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        pending = list(self._bg_tasks)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._bg_tasks.clear()
        if getattr(self, "trackpad_hub", None) is not None:
            await self.trackpad_hub.shutdown()
        self.eye_lighting.close()
        # Re-enable Beni's built-in offline wake-word on graceful shutdown so stock Beni works if droid stops
        if self.link.is_physical and self.link.client is not None and not self.link.direct_ucp_plaintext:
            with contextlib.suppress(Exception):
                await self._publish_voice_wakeup(self.link.client, True)
                await asyncio.sleep(0.06)
        await self.executor.preempt_stop(estop=False, beep=False)
        await self.link.shutdown()
        self.executor.motion_core.close()
        self.npc.close()
        await self.brain.close()
        await self.world_model.close()
        await self.mapping_mission.close()
        await self.speaker_locator.close()
        await self.system2.close()
        if self._vloc_http is not None and not self._vloc_http.is_closed:
            await self._vloc_http.aclose()
            self._vloc_http = None

    def _spawn(self, coro: Any, name: str) -> None:
        if self._shutdown_event.is_set():
            if hasattr(coro, "close"):
                with contextlib.suppress(Exception):
                    coro.close()
            return
        task = asyncio.create_task(coro, name=name)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _apply_echo_guard(self, duration_s: float) -> None:
        with self._audio_lock:
            self.robot_vad.suppress_for(duration_s)
            for vad in list(self._browser_vads.values()):
                vad.suppress_for(duration_s)

    def _on_robot_mic_pcm(self, pcm48: bytes) -> None:
        """Called on every 20 ms 48 kHz PCM frame decoded from Beni's onboard microphone."""
        loop = self._loop
        if loop is None or self._shutdown_event.is_set() or loop.is_closed():
            return
        with self._audio_lock:
            evt = self.robot_vad.feed(pcm48, input_rate=48_000)
        now = time.monotonic()
        if self._shutdown_event.is_set() or loop.is_closed():
            return
        if evt.speech_started:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._spawn, self._on_speech_started("robot_mic"), "vad-start")
        if self._ws_clients and (now - self._last_robot_rms_push > 0.08):
            self._last_robot_rms_push = now
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._spawn,
                    self._broadcast_json(
                        {
                            "type": "audio_level",
                            "source": "robot_mic",
                            "rms": round(evt.rms, 4),
                            "speaking": evt.is_speech,
                            "echo_muted": evt.muted_by_echo_guard,
                        }
                    ),
                    "vad-rms",
                )
        if evt.utterance_wav is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._spawn,
                    self.process_audio_utterance(evt.utterance_wav, source="robot_mic", utterance_ms=evt.utterance_ms),
                    "robot-utterance",
                )

    async def _on_speech_started(self, source: str) -> None:
        """Sub-30ms UI ear-perk when sound starts — keep physical eyes rock-solid steady blue (no ambient flicker!)."""
        await self._broadcast_json({"type": "listening_perk", "source": source, "ts": time.time()})

    def _robot_context(self) -> dict[str, Any]:
        tel = self.link.telemetry_summary()
        return {
            "connected": tel.get("connected", False),
            "posture": tel.get("posture", "UNKNOWN"),
            "battery_pct": tel.get("battery_soc", 0),
            "obstacle_cm": tel.get("obstacle_cm", 0),
            "visual_clearance": self._last_clearance.to_dict(),
            "tracking": tel.get("tracking_active", False),
            "people_visible": sum(1 for tg in tel.get("targets", []) if tg.get("label") == "person"),
            "saved_places": sorted(self.executor.places.keys()),
            "beep_volume": self.config.beep_volume,
            "eye_lighting": self.eye_lighting.status(),
            "npc": self.npc.compact_prompt_context(),
            "world": self.world_model.summary_for_llm(),
        }

    def _next_turn_id(self) -> int:
        self._turn_seq += 1
        return self._turn_seq

    def _store_utterance_wav(
        self, turn_id: int, wav_bytes: bytes | None, raw_wav_bytes: bytes | None = None
    ) -> bool:
        if not wav_bytes:
            return False
        if len(self._utterance_order) >= self._utterance_order.maxlen:
            old = self._utterance_order.popleft()
            self._utterance_wavs.pop(old, None)
            self._utterance_raw_wavs.pop(old, None)
        self._utterance_order.append(turn_id)
        self._utterance_wavs[turn_id] = wav_bytes
        if raw_wav_bytes is not None:
            self._utterance_raw_wavs[turn_id] = raw_wav_bytes
        return True

    def _append_utterance_audit(self, record: dict[str, Any]) -> None:
        """Append a compact JSONL audit row for every utterance & outcome so forensics survive restarts."""
        try:
            audit_path = self.config.data_dir / "utterance_log.jsonl"
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.debug("Could not write utterance_log.jsonl: %s", exc)

    async def _on_executor_event(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "speaker_identified" and isinstance(payload.get("speaker"), dict):
            self.npc.blackboard.update_robot_state(
                x_m=self.world_model.pose_x_m,
                y_m=self.world_model.pose_y_m,
                yaw_deg=self.world_model.pose_yaw_deg,
            )
            self.npc.on_speaker_located(payload["speaker"])
        if payload.get("type") == "turn_outcome":
            tid = payload.get("turn_id")
            prev_active = self.npc.goals.active_goal
            active_tid = (prev_active.params or {}).get("turn_id") if prev_active is not None else None
            # Only let a turn_outcome finish the NPC goal it actually owns (prevents a cancelled prior task
            # from killing a newly pushed interrupt/quest goal!). A voice-gated turn's outcome never completes or
            # resumes any goal (its stop already cancelled them; its chirp owns none).
            gated_turn = tid is not None and any(e.get("id") == tid and e.get("voice_gated") for e in self._log)
            if prev_active is not None and not gated_turn and (active_tid is None or active_tid == tid):
                resumed = self.npc.on_turn_finished(
                    str(payload.get("status", "succeeded")),
                    str(payload.get("detail", "")),
                )
                if (
                    resumed is not None
                    and resumed.goal_id != prev_active.goal_id
                    and resumed.kind in ("follow_me", "find_person")
                    and str(payload.get("status", "")) == "succeeded"
                ):
                    self._spawn(self._resume_npc_goal(resumed), f"npc-resume:{resumed.kind}")
            for entry in self._log:
                if entry.get("id") == tid:
                    entry["status"] = payload.get("status", "succeeded")
                    entry["outcome_detail"] = payload.get("detail", "")
                    entry["steps"] = payload.get("steps", [])
                    self._append_utterance_audit(
                        {
                            "event": "outcome",
                            "ts": round(time.time(), 3),
                            "turn_id": tid,
                            "transcript": entry.get("transcript", ""),
                            "status": entry["status"],
                            "detail": entry["outcome_detail"],
                            "steps": entry["steps"],
                        }
                    )
                    logger.info(
                        "Turn #%s outcome [%s]: %r -> %s",
                        tid,
                        entry["status"],
                        entry.get("transcript", ""),
                        entry["outcome_detail"],
                    )
                    inc = self.monitor.validate_outcome(
                        turn_id=tid,
                        transcript=str(entry.get("transcript", "")),
                        status=str(entry["status"]),
                        detail=str(entry["outcome_detail"]),
                        steps=list(entry.get("steps") or []),
                        telemetry=self.link.telemetry_summary() if self.link.connected else {},
                        is_physical=self.link.is_physical,
                        picked_up=self.executor.is_picked_up_or_tilted,
                        safety_hold_detail=self.executor._tilt_interlock_detail,
                    )
                    if inc is not None:
                        alert = self.monitor.needs_escalation_alert()
                        if alert is not None:
                            await self._broadcast_json({"type": "monitor_alert", "alert": alert, "monitor": self.monitor.snapshot()})
                    await self._broadcast_json(
                        {"type": "turn_update", "turn": entry, "monitor": self.monitor.snapshot(), "settings": self.config.public_summary()}
                    )
                    break
        await self._broadcast_json(payload)

    async def _resume_npc_goal(self, goal: Any) -> None:
        """Re-execute a paused P1 NPC quest (preserving original args & binding a fresh turn_id)."""
        await asyncio.sleep(0.05)
        if self.npc.goals.active_goal is None or self.npc.goals.active_goal.goal_id != goal.goal_id:
            return
        if self.executor.busy or not self.link.connected:
            # Re-pause cleanly instead of leaving an unexecuted goal stuck RUNNING!
            goal.status = "PAUSED"
            self.npc.memory.save_goal(goal)
            return
        from beni_droid.brain import DroidAction, DroidPlan

        target_p = str(goal.target_person_id or goal.owner_person_id or "").strip().lower()
        if goal.kind == "follow_me":
            # Never a cached identity for follow: a resumed follow goal is bookkeeping only. Its plan runs under a new
            # turn id that no spoken request authorized, so follow_me refuses before any posture change or motion.
            pass
        elif target_p:
            self.executor.set_last_voice_identity(synthetic_voice_identity(target_p))
        else:
            self.executor.set_last_voice_identity(None)

        saved_acts = [
            DroidAction(str(a.get("cmd") or ""), dict(a.get("args") or {}))
            for a in (goal.params or {}).get("actions", [])
            if isinstance(a, dict) and a.get("cmd") == goal.kind
        ]
        if goal.kind == "follow_me":
            acts = saved_acts or [DroidAction("follow_me", {"mode": "trail"})]
            sub = "Say 'follow me' to start again"
        elif goal.kind == "find_person" and (saved_acts or target_p):
            acts = saved_acts or [DroidAction("find_person", {"person": target_p})]
            sub = f"Resuming search for {target_p.title()}!"
        else:
            return
        resume_tid = self._next_turn_id()
        goal.params["turn_id"] = resume_tid
        self.npc.memory.save_goal(goal)
        plan = DroidPlan(
            transcript=f"[NPC Resume] {goal.kind}",
            mood="affirmative",
            beep_style="affirmative",
            expression="",
            subtitle=sub,
            actions=acts,
            route="npc:resume",
        )
        await self._broadcast_json({"type": "npc_goal_resumed", "goal": goal.to_dict()})
        await self.executor.execute_plan(plan, turn_id=resume_tid)

    async def process_audio_utterance(
        self, wav_bytes: bytes, *, source: str, utterance_ms: int = 0, enforce_wake_word: bool = True
    ) -> dict[str, Any]:
        """Full voice pipeline: Audio Cleanup DSP -> High-Accuracy STT -> Hybrid Brain -> Action."""
        self._utterance_seq += 1
        my_seq = self._utterance_seq
        t0 = time.perf_counter()
        raw_wav = wav_bytes
        stt_wav = wav_bytes
        audio_stats: dict[str, Any] = {}
        if self.config.audio_cleanup_enabled and wav_bytes:
            noise_prof = self.robot_vad.noise_profile() if source == "robot_mic" else None
            stt_wav, audio_stats = clean_speech_wav(wav_bytes, noise_profile=noise_prof)

        # Run owner/family voiceprint verification on PRE-DSP raw audio in parallel with STT (hidden latency!)
        stt_res, vid_res = await asyncio.gather(
            self.brain.transcribe_detailed(stt_wav),
            self.voice_verifier.verify(raw_wav),
        )
        # Discard stale audio utterances if a newer utterance (e.g. fast "STOP!") already executed!
        if my_seq < self._last_executed_utterance_seq:
            return {"ok": False, "ignored": True, "reason": "stale_utterance_superseded"}
        voice_identity = vid_res.to_dict()
        transcript = stt_res.text
        stt_ms = stt_res.ms
        if not transcript:
            tid = self._next_turn_id()
            has_audio = self._store_utterance_wav(tid, stt_wav, raw_wav_bytes=raw_wav)
            reason = stt_res.rejected_reason or "no_speech"
            r_low = reason.lower()
            if (
                r_low.startswith("http_")
                or "unreachable" in r_low
                or "unavailable" in r_low
                or "timeout" in r_low
                or "error" in r_low
                or "connect" in r_low
            ):
                self.monitor.record_stt_error(
                    provider=str(stt_res.provider or "stt"),
                    reason=reason,
                    latency_ms=stt_ms,
                )
            entry = {
                "id": tid,
                "ts": time.time(),
                "source": source,
                "transcript": "(ambient noise / no speech)",
                "voice_identity": voice_identity,
                "mood": "neutral",
                "beep_style": "",
                "expression": "",
                "subtitle": "",
                "actions": [],
                "status": "ignored",
                "outcome_detail": f"Filtered by {stt_res.provider or 'STT'} ({reason})",
                "steps": [],
                "has_audio": has_audio,
                "has_raw_audio": bool(raw_wav),
                "audio_stats": audio_stats,
                "latency": {
                    "stt_ms": round(stt_ms, 1),
                    "voice_id_ms": round(vid_res.ms, 1),
                    "brain_ms": 0.0,
                    "synth_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "route": "filtered",
                    "stt_provider": stt_res.provider,
                    "source": source,
                    "utterance_ms": utterance_ms,
                },
            }
            self._log.appendleft(entry)
            await self._broadcast_json({"type": "droid_turn", "turn": entry})
            return {"ok": False, "ignored": True, "reason": reason, "stt_ms": round(stt_ms, 1), "voice_identity": voice_identity, "turn": entry}
        return await self.process_text_command(
            transcript,
            source=source,
            stt_ms=stt_ms,
            t_start=t0,
            enforce_wake_word=enforce_wake_word,
            utterance_ms=utterance_ms,
            wav_bytes=stt_wav,
            raw_wav_bytes=raw_wav,
            stt_provider=stt_res.provider,
            audio_stats=audio_stats,
            voice_identity=voice_identity,
            utterance_seq=my_seq,
        )

    async def process_text_command(
        self,
        text: str,
        *,
        source: str = "text",
        stt_ms: float = 0.0,
        t_start: float | None = None,
        enforce_wake_word: bool = False,
        utterance_ms: int = 0,
        wav_bytes: bytes | None = None,
        raw_wav_bytes: bytes | None = None,
        stt_provider: str = "",
        audio_stats: dict[str, Any] | None = None,
        voice_identity: dict[str, Any] | None = None,
        utterance_seq: int | None = None,
    ) -> dict[str, Any]:
        t0 = t_start if t_start is not None else time.perf_counter()
        tid = self._next_turn_id()
        has_audio = self._store_utterance_wav(tid, wav_bytes, raw_wav_bytes=raw_wav_bytes)
        # Do NOT overwrite executor._last_voice_identity before knowing if the turn is ignored!
        ctx = self._robot_context() if self.config.allow_cloud_llm_fallback else {}
        if voice_identity:
            ctx["voice_identity"] = voice_identity

        # Phase 2: Multimodal Wake-Word-Free Addressee Detection (DDSD: Speech-Aligned Gaze + Prosody + Speaker + Lexical)
        ddsd_dict: dict[str, Any] | None = None
        if enforce_wake_word and getattr(self.config, "wake_word_free_ddsd", False):
            during_jpg_ddsd, latest_jpg_ddsd = self.speaker_locator.get_speech_window_frames(
                utterance_ms=utterance_ms or 1200
            )
            live_jpg = during_jpg_ddsd or (
                self.link.get_latest_jpeg() if (self.link.connected and hasattr(self.link, "get_latest_jpeg")) else latest_jpg_ddsd
            )
            gaze_info = (
                await asyncio.to_thread(self.addressee_detector.gaze_estimator.summarize_frame_gaze, live_jpg)
                if live_jpg
                else {"face_detected": False, "facing_beni": False, "looking_at_beni": False}
            )
            prosody_info = extract_speech_prosody(raw_wav_bytes, audio_stats=audio_stats, utterance_ms=utterance_ms)
            # Estimate closest visible person distance from live telemetry or world people
            p_dists: list[float] = []
            if self.link.connected and self.link.client is not None and getattr(self.link.client, "telemetry", None) is not None:
                for tg in getattr(self.link.client.telemetry, "targets", None) or []:
                    if str(getattr(tg, "label", "")).lower() == "person" and float(getattr(tg, "distance_m", 0.0) or 0.0) > 0.0:
                        p_dists.append(float(tg.distance_m))
            person_dist_m = min(p_dists) if p_dists else None
            eng_age_s = (time.monotonic() - self._last_addressed_speech_ts) if self._last_addressed_speech_ts > 0.0 else 999.0
            ddsd_res = self.addressee_detector.evaluate(
                text,
                voice_identity=voice_identity,
                gaze=gaze_info,
                prosody=prosody_info,
                person_dist_m=person_dist_m,
                recent_engagement_age_s=eng_age_s,
            )
            ddsd_dict = ddsd_res.to_dict()
            self._last_ddsd = {
                **ddsd_dict,
                "transcript": text,
                "speaker": str((voice_identity or {}).get("speaker_name") or (voice_identity or {}).get("identity") or "unknown"),
                "ts": round(time.time(), 2),
            }

        plan = await self.brain.plan(
            text,
            robot_context=ctx,
            stt_ms=stt_ms,
            enforce_wake_word=enforce_wake_word,
            voice_identity=voice_identity,
            ddsd_score=ddsd_dict,
        )
        if utterance_seq is not None and utterance_seq < self._last_executed_utterance_seq:
            return {"ok": False, "ignored": True, "reason": "stale_utterance_superseded"}
        # THE voice-turn chokepoint (voice_gate.py): every planner source (reflex, LLM, replay memory, hybrid
        # fallback) has returned by now, and everything after (System-2 escalation, ambient orientation, auto-face,
        # NPC quests, dispatch) reads this plan. A turn holding ANY stop/cancel/negation word keeps only stop and
        # motion-free actions, and `plan.voice_gated` keeps it away from System-2 and from every speaker orientation.
        # Accepted cost: "sit down, no jump" / "turn left, not right" / "follow me, don't lose me" do nothing physical.
        apply_voice_gate(plan, text, where="voice_turn")

        is_voice_source = source in ("robot_mic", "browser_mic")
        now_m = time.monotonic()
        if is_voice_source and (plan.transcript or "").strip():
            # Real human speech nearby pauses casual patrol; only addressed speech pauses an armed mapping mission!
            self._last_speech_ts = now_m
            self._last_user_activity_ts = now_m
            if plan.addressed or not plan.ignored:
                self._last_addressed_speech_ts = now_m
                self._last_addressed_activity_ts = now_m

        # Cross-modal Voice -> Person -> Video binding on verified household voices
        # (never binds unverified stranger/TV voices!)
        video_match: dict[str, Any] | None = None
        if voice_identity and (plan.transcript or "").strip():
            vid_tier_m = str(voice_identity.get("tier") or "").strip().lower()
            vid_sid = str(voice_identity.get("speaker_id") or voice_identity.get("identity") or "").strip().lower()
            if vid_sid and vid_sid not in ("other", "unknown") and vid_tier_m in KNOWN_VOICE_TIERS:
                during_jpg, latest_jpg = self.speaker_locator.get_speech_window_frames(utterance_ms=utterance_ms or 1200)
                live_jpg = self.link.get_latest_jpeg() if (self.link.connected and hasattr(self.link, "get_latest_jpeg")) else latest_jpg
                onboard_tgs = (
                    list(self.link.client.telemetry.targets)
                    if (self.link.connected and self.link.client is not None and getattr(self.link.client, "telemetry", None) is not None)
                    else []
                )
                video_match = self.person_binder.bind_voice_to_video(
                    voice_identity=voice_identity,
                    world_people=self.world_model.people,
                    onboard_targets=onboard_tgs,
                    during_jpeg=during_jpg,
                    current_jpeg=live_jpg,
                    npc_director=self.npc,
                    world_model=self.world_model,
                    room=self.world_model.room_type,
                    pose=(self.world_model.pose_x_m, self.world_model.pose_y_m, self.world_model.pose_yaw_deg),
                    transcript=plan.transcript,
                )
                if video_match is not None:
                    await self._broadcast_json(
                        {
                            "type": "person_matched",
                            "match": video_match,
                            "people_profiles": self.person_binder.snapshot(),
                            "world": self.world_model.snapshot(),
                        }
                    )

        if plan.ignored:
            # Non-intrusive DDSD ear-perk: gently pulse Aqua eyes & arm listening window WITHOUT interrupting
            # active navigation/motion and rate-limited (12s) so room chatter never flickers eyes!
            if (
                plan.ignore_reason == "ddsd_ear_perk"
                and not self.executor.busy
                and not self.executor._nav_state.get("active")
                and (now_m - self._last_ear_perk_ts) >= 12.0
            ):
                self._last_ear_perk_ts = now_m
                if self.eye_lighting is not None:
                    with contextlib.suppress(Exception):
                        await self.eye_lighting.show_listening(hold_sec=4.0)
                self._record_mind_event(
                    "S1",
                    "ddsd_perk",
                    f"Ear-perk ({int(round(float((ddsd_dict or {}).get('probability', 0.0)) * 100))}%): {plan.transcript[:60]}",
                )
            # If the user explicitly addressed Beni (wake word or armed-listening refusal), emit an unmistakable
            # falling NO chirp + Red-Orange eye flash so they immediately know Beni heard them & isn't doing it!
            if plan.addressed and plan.ignore_reason not in ("empty", "stale_utterance_superseded", "ddsd_ear_perk"):
                with contextlib.suppress(Exception):
                    no_sub = (
                        "Say 'Hey Beni' for stunts!"
                        if plan.ignore_reason == "followup_stunt_requires_wake"
                        else "Bwomp — didn't catch that!"
                    )
                    await self.executor.emit_beep("negative", subtitle=no_sub, expression="no")
            # Calmly orient toward real conversation without thrashing motors on every 1-word background "Yeah."!
            vid_tier = str((voice_identity or {}).get("tier") or "").strip().lower()
            ambient_cooldown = 12.0 if self.link.is_physical else 2.8
            ambient_min_ms = 750 if self.link.is_physical else 320
            if (
                is_voice_source
                and not plan.voice_gated  # a safety refusal / stop never turns toward anyone
                and plan.ignore_reason not in ("empty", "stale_utterance_superseded")
                and (not self.link.is_physical or vid_tier in KNOWN_VOICE_TIERS)
                and (utterance_ms >= ambient_min_ms or (not self.link.is_physical and len((plan.transcript or "").split()) >= 2))
                and (now_m - self._last_ambient_orient_ts) >= ambient_cooldown
                and (self._last_explicit_drive_ts <= 0.0 or (now_m - self._last_explicit_drive_ts) >= 25.0)
                and not self.patrol.auto_patrol_enabled
            ):
                # On physical Beni, only turn toward VISIBLE speakers during ambient background chatter —
                # never spin blindly around the room when someone talks off-camera!
                allow_search = (not self.link.is_physical) and (
                    vid_tier in KNOWN_VOICE_TIERS or utterance_ms >= 600
                )
                if self.executor.start_social_orient(
                    voice_identity=voice_identity,
                    transcript=plan.transcript,
                    allow_search=allow_search,
                    reason="ambient_speech",
                ):
                    self._last_ambient_orient_ts = now_m
            reason_text = {
                "wake_word_not_heard": 'Ignored — wake word ("Beni") not heard',
                "llm_not_a_command": "Ignored — background chatter (not addressed to Beni)",
                REFUSAL_REASON: "Safety refusal — stop/negation word heard, no motion"
                + (f" (refused: {', '.join(plan.gate_dropped)})" if plan.gate_dropped else ""),
                "negated_stunt": "Safety refusal — negated stunt, no motion",
            }.get(plan.ignore_reason, f"Ignored ({plan.ignore_reason or 'filtered'})")
            entry = {
                "id": tid,
                "ts": time.time(),
                "source": source,
                "transcript": plan.transcript,
                "voice_identity": voice_identity,
                "video_match": video_match,
                "ddsd": ddsd_dict,
                "mood": "neutral",
                "beep_style": "",
                "expression": "",
                "subtitle": reason_text,
                "actions": [],
                "status": "ignored",
                "outcome_detail": reason_text,
                "voice_gated": plan.voice_gated,
                "gate_dropped": list(plan.gate_dropped),
                "steps": [],
                "has_audio": has_audio,
                "has_raw_audio": bool(raw_wav_bytes),
                "audio_stats": audio_stats or {},
                "latency": {
                    "stt_ms": round(plan.stt_ms, 1),
                    "brain_ms": round(plan.brain_ms, 1),
                    "synth_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "route": "wake-filtered" if plan.ignore_reason == "wake_word_not_heard" else plan.route,
                    "stt_provider": stt_provider,
                    "source": source,
                    "utterance_ms": utterance_ms,
                },
            }
            self._log.appendleft(entry)
            spk_lbl = str((voice_identity or {}).get("speaker_name") or (voice_identity or {}).get("identity") or "unknown")
            tier_lbl = str((voice_identity or {}).get("tier") or "")
            vcands = [
                (str(c.get("id") or ""), round(float(c.get("score") or 0.0), 3))
                for c in ((voice_identity or {}).get("family_candidates") or [])[:2]
            ]
            self._append_utterance_audit(
                {
                    "event": "utterance",
                    "ts": round(entry["ts"], 3),
                    "turn_id": tid,
                    "source": source,
                    "stt_provider": stt_provider,
                    "stt_ms": round(plan.stt_ms, 1),
                    "utterance_ms": utterance_ms,
                    "speaker": spk_lbl,
                    "tier": tier_lbl,
                    "voice_sim": round(float((voice_identity or {}).get("family_similarity") or 0.0), 3),
                    "voice_cands": vcands,
                    "transcript": plan.transcript,
                    "status": "ignored",
                    "ignore_reason": plan.ignore_reason or "",
                    "ddsd": ddsd_dict,
                    "actions": [],
                }
            )
            logger.info(
                "Utterance #%s [IGNORED:%s] %s(%s) via %s (%.0fms): %r",
                tid,
                plan.ignore_reason or "filtered",
                spk_lbl,
                tier_lbl,
                stt_provider,
                plan.stt_ms,
                plan.transcript,
            )
            inc = self.monitor.validate_utterance(
                turn_id=tid,
                transcript=plan.transcript,
                status="ignored",
                ignore_reason=plan.ignore_reason or "",
                speaker=spk_lbl,
                tier=tier_lbl,
                stt_ms=plan.stt_ms,
                stt_provider=stt_provider,
                telemetry=self.link.telemetry_summary() if self.link.connected else {},
                picked_up=self.executor.is_picked_up_or_tilted,
                safety_hold_detail=self.executor._tilt_interlock_detail,
            )
            if inc is not None:
                alert = self.monitor.needs_escalation_alert()
                if alert is not None:
                    await self._broadcast_json({"type": "monitor_alert", "alert": alert, "monitor": self.monitor.snapshot()})
            await self._broadcast_json({"type": "droid_turn", "turn": entry})
            return {"ok": True, "ignored": True, "plan": plan.to_dict(), "turn": entry}

        entry = {
            "id": tid,
            "ts": time.time(),
            "source": source,
            "transcript": plan.transcript,
            "voice_identity": voice_identity,
            "video_match": video_match,
            "mood": plan.mood,
            "beep_style": plan.beep_style,
            "expression": plan.expression,
            "subtitle": plan.subtitle,
            "actions": [a.to_dict() for a in plan.actions],
            "status": "running" if plan.actions else "succeeded",
            "outcome_detail": "Executing..." if plan.actions else "Beep response played",
            "voice_gated": plan.voice_gated,
            "gate_dropped": list(plan.gate_dropped),
            "steps": [],
            "has_audio": has_audio,
            "has_raw_audio": bool(raw_wav_bytes),
            "audio_stats": audio_stats or {},
            "latency": {},
        }
        self._log.appendleft(entry)
        if utterance_seq is not None:
            self._last_executed_utterance_seq = max(self._last_executed_utterance_seq, utterance_seq)
        else:
            self._utterance_seq += 1
            self._last_executed_utterance_seq = self._utterance_seq
        self.executor.set_last_voice_identity(voice_identity)
        # Follow-me: a one-use authorization for THIS turn only, minted only for an explicit first-person request from a
        # voice-identified household adult (follow_auth.py); every other accepted turn clears it. Whatever the reflex
        # parser or an LLM plans, follow_me refuses without it.
        from beni_droid.follow_auth import mint_follow_authorization

        follow_auth, _ = mint_follow_authorization(transcript=plan.transcript, voice_identity=voice_identity, turn_id=tid, source=source)
        self.executor.grant_follow_authorization(follow_auth)

        # Escalate non-predefined addressed voice/text fallbacks straight to System-2 Neon LLM
        # BEFORE committing an NPC fallback beep goal, keeping turn latency & broadcast shapes uniform!
        # Never for a voice-gated turn (stop/negation word): the secondary planner would replan the very words the gate
        # refused ("Beni, don't spin around" -> turn steps), so such a turn stays with its gated plan.
        if plan.route == "fallback" and not plan.voice_gated and self.system2.enabled and plan.transcript.strip():
            s2_voice_res = await self.dispatch_mind_instruction(plan.transcript)
            s2_plan = s2_voice_res.get("plan") or {}
            s2_reply = str(s2_voice_res.get("reply") or "On it!")
            s2_ok = bool(s2_voice_res.get("ok"))
            total_s2_ms = (time.perf_counter() - t0) * 1000.0
            entry["route"] = "system2_llm"
            entry["subtitle"] = s2_reply[:120]
            entry["status"] = "succeeded" if s2_ok else "blocked"
            entry["outcome_detail"] = f"System-2 Neon ({float(s2_plan.get('latency_ms', 0) or 0):.0f}ms): {s2_reply}"
            entry["latency"] = {
                "stt_ms": round(plan.stt_ms, 1),
                "brain_ms": round(float(s2_plan.get("latency_ms", 0) or 0), 1),
                "synth_ms": 0.0,
                "total_ms": round(total_s2_ms, 1),
                "route": "system2_llm",
                "stt_provider": stt_provider,
                "source": source,
                "utterance_ms": utterance_ms,
            }
            self._last_latency = entry["latency"]
            if s2_ok:
                s2_acts = [{"cmd": str(st.get("cmd") or ""), "args": dict(st.get("args") or {})} for st in (s2_plan.get("steps") or [])]
                entry["actions"] = s2_acts
                self.npc.on_voice_turn(plan.transcript, s2_acts, voice_identity=voice_identity, turn_id=tid)
            await self._broadcast_json({"type": "droid_turn", "turn": entry, "mind": self.mind_summary()})
            return {
                "ok": s2_ok,
                "blocked": bool(s2_voice_res.get("blocked", not s2_ok)),
                "ignored": False,
                "turn": entry,
                "system2": s2_voice_res,
            }

        # A voice-gated turn reaches the NPC goal stack only through its stop (which cancels every goal): its beep or
        # eye change must never push a short interrupt whose completion would RESUME a paused quest (find_person).
        npc_actions = ([a for a in entry["actions"] if a.get("cmd") in STOP_COMMANDS] if plan.voice_gated
                       else entry["actions"])
        self.npc.on_voice_turn(plan.transcript, npc_actions, voice_identity=voice_identity, turn_id=tid)

        # When addressed by voice, automatically turn to face the speaker unless the command already
        # specifies directional motion, stop/sit/flip, or its own speaker-locator workflow!
        _skip_auto_face = {
            "stop",
            "estop",
            "stop_patrol",
            "start_patrol",
            "sit",
            "dock",
            "undock",
            "flip",
            "move",
            "turn",
            "turn_around",
            "climb_reverse",
            "escape_stuck",
            "follow_me",
            "come_here",
            "go_to",
            "identify_speaker",
            "find_person",
            "where_is",
            "survey_room",
            "face_speaker",
        }
        plan_to_exec = plan
        auto_face_after_beep = False
        is_pure_wake_beep = bool(plan.actions) and all(a.cmd == "beep" for a in plan.actions)
        if (
            is_voice_source
            and self.link.connected
            and not plan.voice_gated  # a stop/negation turn never turns toward the speaker (voice_gate.py)
            and not any(a.cmd in _skip_auto_face for a in plan.actions)
            and not (is_pure_wake_beep and self.executor.busy)
        ):
            if plan.actions:
                from beni_droid.brain import DroidAction

                plan_to_exec = DroidPlan(
                    transcript=plan.transcript,
                    mood=plan.mood,
                    beep_style=plan.beep_style,
                    expression=plan.expression,
                    subtitle=plan.subtitle,
                    actions=[DroidAction("face_speaker", {"allow_search": True, "reason": "addressed"}), *plan.actions],
                    route=plan.route,
                    stt_ms=plan.stt_ms,
                    brain_ms=plan.brain_ms,
                )
            else:
                auto_face_after_beep = True

        spk_lbl = str((voice_identity or {}).get("speaker_name") or (voice_identity or {}).get("identity") or "unknown")
        tier_lbl = str((voice_identity or {}).get("tier") or "")
        # Register pre-execution baseline telemetry BEFORE execute_plan() so turn_outcome checks have baseline!
        self.monitor.validate_utterance(
            turn_id=tid,
            transcript=plan.transcript,
            status="accepted",
            actions=entry["actions"],
            speaker=spk_lbl,
            tier=tier_lbl,
            stt_ms=plan.stt_ms,
            stt_provider=stt_provider,
            telemetry=self.link.telemetry_summary() if self.link.connected else {},
            picked_up=self.executor.is_picked_up_or_tilted,
            safety_hold_detail=self.executor._tilt_interlock_detail,
        )

        exec_res = await self.executor.execute_plan(plan_to_exec, turn_id=tid, utterance_ms=utterance_ms)
        if plan.mood == "listening":
            # Re-anchor the 14s listening window & bright Aqua-Cyan eyes so the user gets full time after chirp/turn!
            self.brain.refresh_listening_window()
            if self.eye_lighting is not None:
                with contextlib.suppress(Exception):
                    await self.eye_lighting.show_listening(hold_sec=self.config.wake_listen_window_s)
        if auto_face_after_beep:
            self.executor.start_social_orient(
                voice_identity=voice_identity,
                transcript=plan.transcript,
                allow_search=True,
                reason="addressed",
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        synth_ms = float(exec_res.get("synth_ms", 0.0))

        latency = {
            "stt_ms": round(plan.stt_ms, 1),
            "brain_ms": round(plan.brain_ms, 1),
            "synth_ms": round(synth_ms, 1),
            "total_ms": round(total_ms, 1),
            "route": plan.route,
            "stt_provider": stt_provider,
            "source": source,
            "utterance_ms": utterance_ms,
        }
        self._last_latency = latency
        entry["latency"] = latency
        spk_lbl = str((voice_identity or {}).get("speaker_name") or (voice_identity or {}).get("identity") or "unknown")
        tier_lbl = str((voice_identity or {}).get("tier") or "")
        vcands = [
            (str(c.get("id") or ""), round(float(c.get("score") or 0.0), 3))
            for c in ((voice_identity or {}).get("family_candidates") or [])[:2]
        ]
        self._append_utterance_audit(
            {
                "event": "utterance",
                "ts": round(entry["ts"], 3),
                "turn_id": tid,
                "source": source,
                "stt_provider": stt_provider,
                "stt_ms": round(plan.stt_ms, 1),
                "brain_ms": round(plan.brain_ms, 1),
                "utterance_ms": utterance_ms,
                "speaker": spk_lbl,
                "tier": tier_lbl,
                "voice_sim": round(float((voice_identity or {}).get("family_similarity") or 0.0), 3),
                "voice_cands": vcands,
                "transcript": plan.transcript,
                "status": "accepted",
                "route": plan.route,
                "ddsd": ddsd_dict,
                "actions": entry["actions"],
            }
        )
        logger.info(
            "Utterance #%s [ACCEPTED:%s] %s(%s) via %s (%.0fms): %r -> %s",
            tid,
            plan.route,
            spk_lbl,
            tier_lbl,
            stt_provider,
            plan.stt_ms,
            plan.transcript,
            [a.get("cmd") for a in entry["actions"]],
        )
        await self._broadcast_json({"type": "droid_turn", "turn": entry, "monitor": self.monitor.snapshot(), "settings": self.config.public_summary()})
        return {"ok": True, "turn": entry}

    async def _broadcast_beep(self, utt: DroidUtterance, subtitle: str) -> None:
        payload: dict[str, Any] = {
            "type": "droid_beep",
            "style": utt.style,
            "persona": utt.persona,
            "duration_s": utt.duration_s,
            "synth_ms": utt.synth_ms,
            "color": list(utt.color),
            "expression": utt.expression,
            "subtitle": subtitle,
        }
        if self.config.speaker_output in ("browser", "both"):
            payload["wav_b64"] = utt.wav_base64()
        await self._broadcast_json(payload)

    async def _broadcast_json(self, msg: dict[str, Any]) -> None:
        if not self._ws_clients:
            return
        encoded = json.dumps(msg, separators=(",", ":"))
        dead: list[WebSocket] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_text(encoded)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    async def _on_system2_spatial_update(self, update: dict[str, Any]) -> None:
        """Broadcast asynchronous System-2 spatial updates and refreshed floorplan to live clients."""
        await self._broadcast_json(
            {
                "type": "system2_spatial_updated",
                "system2": self.system2.snapshot(),
                "update": {
                    "trigger": update.get("trigger"),
                    "latency_ms": update.get("latency_ms"),
                    "applied": update.get("applied"),
                },
            }
        )
        await self._broadcast_json(
            {
                "type": "floorplan_semantic_updated",
                "floorplan": self.floorplan_store.snapshot(),
            }
        )

    async def run_system2_unstick(
        self,
        *,
        reason: str = "system1_stuck",
        stuck_context: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Escalate to System 2 (Gemini 4 Neon · low) when System 1 is stuck or cannot localize."""
        jpg = self.link.get_latest_jpeg() if self.link.connected else None
        if not jpg:
            return {"ok": False, "safe_to_execute": False, "reason": "no_frame"}
        ctx = dict(stuck_context or {})
        ctx["visual_clearance"] = self._last_clearance.to_dict()
        ctx["navigation"] = self.executor.navigation_status()
        geo = self.patrol.snapshot().get("geofence") or {}
        if geo.get("enabled"):
            ctx["geofence_rule"] = (
                f"HARD GEOFENCE ACTIVE ({geo.get('label')}): ONLY stay inside {geo.get('allowed_rooms')} "
                f"with U >= {geo.get('min_u_m')}m. NEVER direct Beni west toward the main hallway or bedrooms!"
            )
        advice = await self.system2.request_unstick_advice(
            jpeg_bytes=jpg,
            reason=reason,
            x_m=float(self.world_model.pose_x_m),
            y_m=float(self.world_model.pose_y_m),
            yaw_deg=float(self.world_model.pose_yaw_deg),
            ekf_initialized=bool(self.world_model.ekf.initialized),
            room=str(self.world_model.room_type or "unknown"),
            stuck_context=ctx,
            force=force,
        )
        if advice.get("ok"):
            await self._broadcast_json(
                {
                    "type": "system2_unstick_advice",
                    "advice": advice,
                    "system2": self.system2.snapshot(),
                }
            )
        return advice

    def localization_summary(self) -> dict[str, Any]:
        """Return unified Frame-A (`right_handed_metric_z_up`) 6-DoF EKF localization summary."""
        summary = self.world_model.localization_summary()
        summary["aruco"] = self.aruco.snapshot()
        return summary

    async def run_aruco_localize(
        self,
        *,
        jpeg_bytes: bytes | None = None,
        reason: str = "aruco_stream",
        force_pose: bool = False,
        allow_automap: bool = True,
    ) -> dict[str, Any]:
        """Run fast (<3 ms) local CPU 6-DoF ArUco tag detection, EKF fusion, and zero-measure auto-mapping."""
        if not self.aruco.available:
            return {"ok": False, "localized": False, "reason": "aruco_unavailable"}
        jpg = jpeg_bytes or (self.link.get_latest_jpeg() if self.link.connected else None)
        if not jpg:
            return {"ok": False, "localized": False, "reason": "no_frame"}

        cap_ts = time.monotonic()
        pose_gen = int(getattr(self.world_model.ekf, "generation", 0))
        ekf_prior = self.world_model.ekf.snapshot()
        ekf_prior["pitch_deg"] = float(self.world_model.pose_pitch_deg)
        actively_turning = bool(
            getattr(self.executor.navigator, "is_pivoting", False)
            or abs(float(self.executor.active_cmd[1])) >= 0.25
        )
        nav_st = self.executor._nav_state or {}
        nav_active_or_recent = bool(
            nav_st.get("active")
            or (time.time() - float(nav_st.get("updated_ts") or 0.0)) < 10.0
        )
        # Never auto-map tags while folded, during/just after nav, or circularly from an ArUco-only pose!
        tel_posture = str(getattr(getattr(self.link.client, "telemetry", None), "posture", "") or "").upper() if self.link.client else ""
        pose_src = str(getattr(self.world_model, "pose_source", "") or "").lower()
        pnp_age_s = time.time() - float(getattr(self.world_model.ekf, "last_pnp_ts", 0.0) or 0.0)
        pnp_inliers = int(getattr(self.world_model.ekf, "last_pnp_inliers", 0) or 0)
        vloc_anchored = (
            pose_src not in ("aruco_6dof", "aruco_multi_6dof", "ekf_aruco_6dof")
            and pnp_age_s <= 15.0
            and pnp_inliers >= 35
        )
        can_automap = bool(
            allow_automap
            and not actively_turning
            and not nav_active_or_recent
            and (tel_posture in ("BALANCING", "") or not getattr(self.link, "is_physical", False))
            and vloc_anchored
        )

        aruco_res = await asyncio.to_thread(
            self.aruco.process_frame,
            jpg,
            ekf_prior=ekf_prior,
            room=self.world_model.room_type,
            allow_automap=can_automap,
            automap_source=f"automap_{reason}",
        )

        if aruco_res.get("automapped_ids"):
            logger.info(
                "ArUco auto-mapped tags %s in %s from %s (%.1f ms)",
                aruco_res["automapped_ids"],
                self.world_model.room_type,
                reason,
                float(aruco_res.get("latency_ms", 0.0)),
            )

        if not aruco_res.get("localized"):
            return aruco_res

        if int(getattr(self.world_model.ekf, "generation", 0)) != pose_gen:
            return {**aruco_res, "localized": False, "ekf": {"accepted": False, "reason": "stale_pose_generation"}}

        fix_age_s = time.monotonic() - cap_ts
        if not force_pose and fix_age_s > 0.12 and actively_turning:
            return {**aruco_res, "localized": False, "ekf": {"accepted": False, "reason": "stale_during_turn"}}

        nav_or_moving = bool(
            self.executor.busy
            or self.executor._nav_state.get("active")
            or reason in ("mid_nav_reloc", "realtime_nav_vloc", "post_pickup_recovery")
        )
        ekf_res = self.world_model.apply_aruco_localization(
            aruco_res,
            is_stationary=bool(self.world_model.is_stationary and not nav_or_moving),
            force_pose=force_pose,
        )
        if ekf_res.get("accepted"):
            self.npc.blackboard.update_robot_state(
                x_m=self.world_model.pose_x_m,
                y_m=self.world_model.pose_y_m,
                yaw_deg=self.world_model.pose_yaw_deg,
            )
            logger.info(
                "ArUco-6DoF (%s): tags=%s %s pose=(%.2f, %.2f, z=%.2f, yaw=%.1f°) err=%.2fpx [%s] in %.1f ms",
                reason,
                aruco_res.get("tag_ids"),
                self.world_model.room_type,
                self.world_model.pose_x_m,
                self.world_model.pose_y_m,
                self.world_model.pose_z_m,
                self.world_model.pose_yaw_deg,
                float(aruco_res.get("reproj_err_px", 0.0)),
                ekf_res.get("reason"),
                float(aruco_res.get("latency_ms", 0.0)),
            )
            await self._broadcast_json(
                {
                    "type": "reloc_updated",
                    "reason": reason,
                    "aruco": aruco_res,
                    "ekf": ekf_res,
                    "localization": self.localization_summary(),
                }
            )
        return {**aruco_res, "ekf": ekf_res}

    async def run_6dof_vloc(
        self,
        *,
        jpeg_bytes: bytes | None = None,
        reason: str = "periodic",
        force_pose: bool = False,
        aruco_force_pose: bool | None = None,
    ) -> dict[str, Any]:
        """Run fast local CPU 6-DoF ArUco localization first (<3 ms), then SOTA VLoc (`:8488`) + tag auto-mapping.

        `aruco_force_pose` (default: `force_pose`) forces only the ArUco tier, so automatic recovery can keep
        trusting tags while VLoc PnP goes through the EKF's first-anchor gate."""
        jpg = jpeg_bytes or (self.link.get_latest_jpeg() if self.link.connected else None)
        if not jpg:
            return {"ok": False, "localized": False, "reason": "no_frame"}

        # Tier 0 (<3 ms on a server CPU): If any mapped ArUco tag(s) give a valid 6-DoF fix, fuse immediately!
        aruco_seen_unknown = False
        if self.aruco.available:
            aruco_res = await self.run_aruco_localize(
                jpeg_bytes=jpg,
                reason=f"vloc_{reason}",
                force_pose=force_pose if aruco_force_pose is None else aruco_force_pose,
                allow_automap=True,
            )
            if aruco_res.get("localized") and (aruco_res.get("ekf") or {}).get("accepted"):
                self._last_reloc_check_ts = time.monotonic()
                return aruco_res
            aruco_seen_unknown = bool(aruco_res.get("unknown_ids"))

        if not getattr(self.config, "prefer_local_vloc", False) or not getattr(self.config, "local_vloc_urls", ()):
            return {"ok": False, "localized": False, "reason": "vloc_disabled"}

        if self._vloc_http is None or self._vloc_http.is_closed:
            self._vloc_http = httpx.AsyncClient(timeout=httpx.Timeout(3.5, connect=0.8))

        cap_ts = time.monotonic()
        pose_gen = int(getattr(self.world_model.ekf, "generation", 0))
        now_m = cap_ts
        vloc_res: dict[str, Any] | None = None
        for base_url in self.config.local_vloc_urls:
            base = str(base_url).rstrip("/")
            if now_m < self._vloc_backoff_until.get(base, 0.0):
                continue
            try:
                resp = await self._vloc_http.post(
                    f"{base}/v1/vloc/localize",
                    content=jpg,
                    headers={"Content-Type": "image/jpeg"},
                )
                if resp.status_code == 200:
                    vloc_res = resp.json()
                    break
                self._vloc_backoff_until[base] = time.monotonic() + 20.0
            except Exception as exc:
                self._vloc_backoff_until[base] = time.monotonic() + 20.0
                logger.debug("Local 6-DoF VLoc %s unreachable: %s", base, exc)

        self._last_reloc_check_ts = time.monotonic()
        if vloc_res is None:
            return {"ok": False, "localized": False, "reason": "vloc_unreachable"}

        if vloc_res.get("localized"):
            # Fence against pre-pickup / pre-disconnect images re-enabling EKF after an invalidation!
            if int(getattr(self.world_model.ekf, "generation", 0)) != pose_gen:
                logger.debug("Rejecting VLoc fix from stale pose generation (%d != %d)", pose_gen, self.world_model.ekf.generation)
                return {**vloc_res, "localized": False, "ekf": {"accepted": False, "reason": "stale_pose_generation"}}
            # Latency-compensated VLoc fusion: only drop fixes older than 0.80 s (never drop during turns!)
            fix_age_s = time.monotonic() - cap_ts
            if not force_pose and fix_age_s > 0.80:
                logger.info("Skipping expired VLoc fix (age=%.0fms > 800ms)", fix_age_s * 1000.0)
                return {**vloc_res, "localized": False, "ekf": {"accepted": False, "reason": "vloc_fix_too_old"}}
            nav_or_moving = bool(
                self.executor.busy
                or self.executor._nav_state.get("active")
                or reason in ("mid_nav_reloc", "realtime_nav_vloc", "post_pickup_recovery")
            )
            ekf_res = self.world_model.apply_6dof_pnp_localization(
                vloc_res,
                is_stationary=bool(self.world_model.is_stationary and not nav_or_moving),
                force_pose=force_pose,
                capture_ts_mono=cap_ts,
                frame_id=hashlib.blake2b(jpg, digest_size=8).hexdigest(),
            )
            if ekf_res.get("accepted"):
                self.npc.blackboard.update_robot_state(
                    x_m=self.world_model.pose_x_m,
                    y_m=self.world_model.pose_y_m,
                    yaw_deg=self.world_model.pose_yaw_deg,
                )
                logger.info(
                    "VLoc-6DoF (%s): %s pose=(%.2f, %.2f, z=%.2f, yaw=%.1f°) inliers=%d err=%.2fpx [%s] in %.0f ms",
                    reason,
                    self.world_model.room_type,
                    self.world_model.pose_x_m,
                    self.world_model.pose_y_m,
                    self.world_model.pose_z_m,
                    self.world_model.pose_yaw_deg,
                    int(vloc_res.get("inliers", 0)),
                    float(vloc_res.get("reproj_err_px", 0.0)),
                    ekf_res.get("reason"),
                    float(vloc_res.get("latency_ms", 0.0)),
                )
                await self._broadcast_json(
                    {
                        "type": "reloc_updated",
                        "reason": reason,
                        "vloc": vloc_res,
                        "ekf": ekf_res,
                        "localization": self.localization_summary(),
                    }
                )
                nav_st_v = self.executor._nav_state or {}
                nav_active_or_recent_v = bool(
                    nav_st_v.get("active")
                    or (time.time() - float(nav_st_v.get("updated_ts") or 0.0)) < 10.0
                )
                tel_posture_v = (
                    str(getattr(getattr(self.link.client, "telemetry", None), "posture", "") or "").upper()
                    if self.link.client
                    else ""
                )
                if (
                    aruco_seen_unknown
                    and self.aruco.available
                    and not nav_active_or_recent_v
                    and (tel_posture_v in ("BALANCING", "") or not getattr(self.link, "is_physical", False))
                    and int(vloc_res.get("inliers", 0) or 0) >= 35
                ):
                    ekf_snap = self.world_model.ekf.snapshot()
                    ekf_snap["pitch_deg"] = float(self.world_model.pose_pitch_deg)
                    am_res = await asyncio.to_thread(
                        self.aruco.process_frame,
                        jpg,
                        ekf_prior=ekf_snap,
                        room=self.world_model.room_type,
                        allow_automap=True,
                        automap_source="automap_vloc_6dof",
                    )
                    if am_res.get("automapped_ids"):
                        logger.info(
                            "ArUco auto-mapped tags %s in %s from VLoc-6DoF fix!",
                            am_res["automapped_ids"],
                            self.world_model.room_type,
                        )
            else:
                logger.info(
                    "VLoc-6DoF (%s) gated by EKF: %s (pnp=%.2f,%.2f yaw=%.1f° dyaw=%.1f° maha=%.1f inliers=%d)",
                    reason,
                    ekf_res.get("reason"),
                    float(vloc_res.get("x_m", 0.0)),
                    float(vloc_res.get("y_m", 0.0)),
                    float(vloc_res.get("yaw_deg", 0.0)),
                    float(ekf_res.get("jump_yaw_deg", 0.0) or 0.0),
                    float(ekf_res.get("maha_sq", 0.0) or 0.0),
                    int(vloc_res.get("inliers", 0)),
                )
            return {**vloc_res, "ekf": ekf_res}
        return vloc_res

    async def run_depth_traversability(
        self,
        jpeg_bytes: bytes | None = None,
        pitch_deg: float = 0.0,
        cam_height_m: float = 0.24,
    ) -> DepthTraversabilitySnapshot:
        """Query local LAN `Depth-Anything-V2-Metric-Indoor-Small` (~29 ms on MacBook MPS) for 2.5D clearance."""
        if not getattr(self.config, "prefer_local_vloc", False) or not getattr(self.config, "local_vloc_urls", ()):
            return DepthTraversabilitySnapshot(valid=False, source="disabled")
        jpg = jpeg_bytes or (self.link.get_latest_jpeg() if self.link.connected else None)
        if not jpg:
            return DepthTraversabilitySnapshot(valid=False, source="no_frame")
        if self._vloc_http is None or self._vloc_http.is_closed:
            self._vloc_http = httpx.AsyncClient(timeout=httpx.Timeout(2.5, connect=0.6))

        now_m = time.monotonic()
        for base_url in self.config.local_vloc_urls:
            base = str(base_url).rstrip("/")
            if now_m < self._depth_backoff_until.get(base, 0.0):
                continue
            try:
                resp = await self._vloc_http.post(
                    f"{base}/v1/depth/traversability",
                    params={
                        "pitch_deg": round(float(pitch_deg), 1),
                        "cam_height_m": round(max(CAM_HEIGHT_RANGE_M[0], min(CAM_HEIGHT_RANGE_M[1], float(cam_height_m))), 3),
                        "contract": DEPTH_CONTRACT_VERSION,
                    },
                    content=jpg,
                    headers={"Content-Type": "image/jpeg"},
                    timeout=0.9,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    # Fails closed: an incomplete, non-finite or wrong-contract reply is no scan (and backs off).
                    snap = DepthTraversabilitySnapshot.from_api_dict(data, now=time.monotonic())
                    if snap.valid:
                        self._last_depth_snap = snap
                        return snap
                    logger.debug("Local 2.5D depth %s reply not used: %s", base, snap.source)
                self._depth_backoff_until[base] = time.monotonic() + 15.0
            except Exception as exc:
                self._depth_backoff_until[base] = time.monotonic() + 15.0
                logger.debug("Local 2.5D depth %s unreachable: %s", base, exc)
        return DepthTraversabilitySnapshot(valid=False, source="unreachable")

    async def load_3d_room_map(self) -> dict[str, Any]:
        """Load the metric 3D room point cloud JSON from local disk cache or MacBook VLoc server."""
        if self._vloc_map_cache is not None:
            return self._vloc_map_cache
        local_path = self.config.data_dir / "vloc_3d_map" / "room_3d_map.json"
        if local_path.is_file():
            try:
                self._vloc_map_cache = json.loads(local_path.read_text(encoding="utf-8"))
                return self._vloc_map_cache
            except Exception as exc:
                logger.debug("Could not read local room_3d_map.json: %s", exc)
        if getattr(self.config, "local_vloc_urls", ()):
            if self._vloc_http is None or self._vloc_http.is_closed:
                self._vloc_http = httpx.AsyncClient(timeout=httpx.Timeout(4.0, connect=1.0))
            for base_url in self.config.local_vloc_urls:
                try:
                    resp = await self._vloc_http.get(f"{str(base_url).rstrip('/')}/v1/vloc/map")
                    if resp.status_code == 200:
                        self._vloc_map_cache = resp.json()
                        return self._vloc_map_cache
                except Exception:
                    continue
        return {"point_count": 0, "bounds_min_m": [-2.5, -2.5, 0.0], "bounds_max_m": [2.5, 2.5, 2.2], "xyz_f32_b64": "", "rgb_u8_b64": "", "cameras": []}

    async def _telemetry_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.15)
                now = time.monotonic()
                # Manual hold-to-drive deadman safety watchdog (350 ms)
                if self._manual_drive_active and (now - self._manual_drive_ts) > 0.35:
                    self._manual_drive_active = False
                    self._manual_drive_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
                    self.executor.active_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
                    self.executor.manual_release()  # MotionCore restores the operator height (default when none)
                tel = self.link.telemetry_summary()
                jpg = self.link.get_latest_jpeg() if self.link.connected else None
                frame_id = getattr(getattr(self.link, "video_hub", None), "frames_decoded", -1)
                is_new_frame = bool(jpg) and (frame_id < 0 or frame_id != self._last_processed_frame_id)
                if is_new_frame and jpg:
                    self._last_processed_frame_id = frame_id
                    self.speaker_locator.record_frame(jpg)
                    if now - self._last_clearance_ts >= 0.55:
                        self._last_clearance_ts = now
                        self._last_clearance = await asyncio.to_thread(analyze_clearance, jpg)
                if tel.get("connected"):
                    if self._manual_drive_active:
                        j_vx, j_wz, _ = self._manual_drive_cmd
                        j_moving = abs(j_vx) > 0.04 or abs(j_wz) > 0.04
                    else:
                        j_vx, j_wz, _ = self.executor.active_cmd
                        j_moving = self.executor.busy and (abs(j_vx) > 0.04 or abs(j_wz) > 0.04)
                    if self._manual_drive_active or self.executor.busy:
                        self._last_user_activity_ts = now
                    # P0 Hardware Safety Interlock (single source of truth in safety.py)
                    was_locked = self.executor.is_picked_up_or_tilted
                    now_locked = self.executor.update_safety_interlock(
                        float(tel.get("pitch_deg") or 0.0),
                        float(tel.get("roll_deg") or 0.0),
                        velocity_mps=float(tel.get("velocity_mps") or 0.0),
                        commanding_motion=j_moving,
                        posture=str(tel.get("posture") or ""),
                    )
                    if now_locked and not was_locked:
                        self._last_user_activity_ts = now
                        self.world_model.ekf.inflate_for_pickup()
                        self._spawn(self.executor.preempt_stop(estop=False, beep=False), "pickup-preempt")
                    elif was_locked and not now_locked:
                        self._last_user_activity_ts = now
                        self._reloc_pending_reason = "post_pickup_recovery"
                    self.world_model.update_pose_from_telemetry(
                        float(tel.get("pos_x_m", 0.0)),
                        float(tel.get("pos_y_m", 0.0)),
                        float(tel.get("yaw_deg", 0.0)),
                        session_odom_m=tel.get("session_odom_m"),
                        velocity_mps=float(tel.get("velocity_mps", 0.0) or 0.0),
                        cmd_vx=float(j_vx),
                        cmd_wz=float(j_wz),
                    )
                    if self.world_model.pose_confidence > 0.0 or self.world_model.pose_source == "vio":
                        self.executor.record_pose_sample(
                            room=self.world_model.room_type,
                            x_m=self.world_model.pose_x_m,
                            y_m=self.world_model.pose_y_m,
                            yaw_deg=self.world_model.pose_yaw_deg,
                        )
                    # Fast local CPU (<3 ms) ArUco 6-DoF localization (~3 Hz when idle/cruising; skip fast pivots!)
                    actively_pivoting = bool(
                        getattr(self.executor.navigator, "is_pivoting", False)
                        or abs(float(self.executor.active_cmd[1])) >= 0.30
                    )
                    if (
                        self.link.is_physical
                        and self.aruco.available
                        and is_new_frame
                        and jpg is not None
                        and not now_locked
                        and not actively_pivoting
                        and not self._aruco_inflight
                        and (now - self._last_aruco_ts) >= 0.35
                    ):
                        self._last_aruco_ts = now
                        self._aruco_inflight = True

                        async def _run_aruco(_jpg: bytes = jpg) -> None:
                            try:
                                await self.run_aruco_localize(
                                    jpeg_bytes=_jpg,
                                    reason="live_stream",
                                    force_pose=False,
                                    allow_automap=True,
                                )
                            finally:
                                self._aruco_inflight = False

                        self._spawn(_run_aruco(), "aruco-live")
                    # Calm asynchronous System-2 spatial understanding (Gemini 4 Neon · low):
                    # only fires when calm & idle (never competes with active motion/unstick/low-battery!)
                    bat_now = tel.get("battery_soc")
                    bat_ok_s2 = bat_now is None or int(bat_now) >= 15
                    if (
                        self.link.is_physical
                        and self.system2.enabled
                        and is_new_frame
                        and jpg is not None
                        and bat_ok_s2
                        and not self.executor.is_picked_up_or_tilted
                        and not self.executor.busy
                        and not self.executor._nav_state.get("active")
                        and not actively_pivoting
                    ):
                        self.system2.maybe_schedule_background_frame(
                            jpeg_bytes=jpg,
                            x_m=float(self.world_model.pose_x_m),
                            y_m=float(self.world_model.pose_y_m),
                            yaw_deg=float(self.world_model.pose_yaw_deg),
                            ekf_initialized=bool(self.world_model.ekf.initialized),
                            room=str(self.world_model.room_type or "unknown"),
                            spawn_fn=self._spawn,
                            now=now,
                        )
                    # Trigger 6-DoF PnP VLoc on physical Beni when pending, moving, or not yet initialized
                    if self.link.is_physical and jpg is not None and not now_locked and not self._reloc_inflight and not self.executor._nav_state.get("active"):
                        stationary_locked = bool(self.world_model.is_stationary and self.world_model.ekf.initialized)
                        vloc_cadence = 1.5 if j_moving else (45.0 if stationary_locked else 6.0)
                        need_reloc = bool(self._reloc_pending_reason) or (
                            self.world_model.pose_source != "vio"
                            and (now - self._last_reloc_check_ts) >= vloc_cadence
                        )
                        if need_reloc:
                            r_reason = self._reloc_pending_reason or "periodic_frozen_vio"
                            # Boot and post-pickup recovery still force ArUco tag fixes (unchanged), but never VLoc
                            # PnP: they run right after ekf.invalidate(), so the EKF's first-anchor gate (strong or
                            # confirmed fix) decides. Only an operator may force a VLoc pose.
                            r_force_aruco = r_reason in ("boot", "post_pickup_recovery")
                            self._reloc_pending_reason = ""
                            self._reloc_inflight = True

                            async def _run_reloc(
                                _jpg: bytes = jpg, _reason: str = r_reason, _force_aruco: bool = r_force_aruco
                            ) -> None:
                                try:
                                    await self.run_6dof_vloc(
                                        jpeg_bytes=_jpg, reason=_reason, force_pose=False, aruco_force_pose=_force_aruco
                                    )
                                finally:
                                    self._reloc_inflight = False

                            self._spawn(_run_reloc(), f"visual-reloc:{r_reason}")
                    self.world_model.sync_onboard_targets(
                        tel.get("targets") or [],
                        jpeg_bytes=jpg if is_new_frame else None,
                        npc_director=self.npc,
                    )
                    # Real-time POMDP Visibility-Frustum Negative-Observation Falsification
                    if jpg is not None and not now_locked:
                        self.npc.blackboard.update_robot_state(
                            x_m=self.world_model.pose_x_m,
                            y_m=self.world_model.pose_y_m,
                            yaw_deg=self.world_model.pose_yaw_deg,
                        )
                        now_obs = time.time()
                        vis_person_ids = {
                            str(p.get("known_identity") or p.get("person_id") or "").strip().lower()
                            for p in self.world_model.people
                            if (now_obs - float(p.get("last_seen_ts", 0.0))) <= 1.2
                            and str(p.get("known_identity") or p.get("person_id") or "").strip()
                            and not str(p.get("known_identity") or p.get("person_id") or "").startswith("person_")
                        }
                        obs_cm = float(tel.get("obstacle_cm") or 0.0)
                        min_obs_m = (obs_cm / 100.0) if obs_cm > 0 else 9.0
                        falsified_ids = self.npc.blackboard.observe_camera_frustum(
                            visible_person_ids=vis_person_ids,
                            robot_x_m=self.world_model.pose_x_m,
                            robot_y_m=self.world_model.pose_y_m,
                            robot_yaw_deg=self.world_model.pose_yaw_deg,
                            front_blocked=bool(self._last_clearance.blocked_front or not self._last_clearance.valid),
                            min_obstacle_m=min_obs_m,
                            required_streak=10,
                            confirm_grace_s=5.0,
                            now=now_obs,
                        )
                        if falsified_ids:
                            logger.info("Frustum falsified LKP -> UNKNOWN: %s", falsified_ids)
                            await self._broadcast_json(
                                {
                                    "type": "person_beliefs_updated",
                                    "falsified": falsified_ids,
                                    "household_beliefs": self.npc.blackboard.all_person_beliefs(now=now_obs),
                                }
                            )
                await self.eye_lighting.tick()
                # Keep built-in firmware voice wake-word paused & reclaim CAMERA/MANUAL if firmware drifts
                if (
                    self.link.is_physical
                    and not self.link.direct_ucp_plaintext
                    and not self._guard_inflight
                ):
                    mission_str = str(tel.get("mission") or "").upper()
                    unwanted_builtin = (
                        not self.executor.busy
                        and not self.executor._tracking_active
                        and not tel.get("tracking_active")
                        and not tel.get("docked")
                        and bool(mission_str)
                        and mission_str != "CAMERA/MANUAL"
                        and "DOCK" not in mission_str
                    )
                    periodic_voice_refresh = (
                        self._last_voice_wakeup_suppress_ts > 0.0
                        and (now - self._last_voice_wakeup_suppress_ts) >= 900.0
                    )
                    if (unwanted_builtin and (now - self._last_firmware_takeover_guard_ts) >= 2.5) or periodic_voice_refresh:
                        self._last_firmware_takeover_guard_ts = now
                        self._guard_inflight = True

                        async def _run_guard(_set_manual: bool = unwanted_builtin) -> None:
                            try:
                                await self._assert_exclusive_control(set_manual_mission=_set_manual)
                            finally:
                                self._guard_inflight = False

                        self._spawn(_run_guard(), "firmware-ownership-guard")
                # Ensure physical Beni's onboard mic stays listening (respecting explicit operator Mic Off!)
                if (
                    self.config.auto_enable_robot_mic
                    and not self._user_mic_muted
                    and self.link.is_physical
                    and not self.link.direct_ucp_plaintext
                    and not self.link.robot_mic_listening
                    and not self._mic_watchdog_inflight
                    and (now - self._last_mic_watchdog_ts) >= 6.0
                ):
                    self._last_mic_watchdog_ts = now
                    self._mic_watchdog_inflight = True

                    async def _run_mic_wd() -> None:
                        try:
                            if self._user_mic_muted or not self.config.auto_enable_robot_mic:
                                return
                            await self.link.set_robot_mic_listening(
                                True,
                                should_enable=lambda: bool(self.config.auto_enable_robot_mic and not self._user_mic_muted),
                            )
                        except Exception as exc:
                            logger.debug("Mic watchdog retry failed: %s", exc)
                        finally:
                            self._mic_watchdog_inflight = False

                    self._spawn(_run_mic_wd(), "robot-mic-watchdog")
                if (
                    self.config.idle_life_enabled
                    and self.link.connected
                    and not self._idle_tick_inflight
                    and not self.executor.busy
                    and not self.executor._nav_state.get("active")
                    and not self.patrol.auto_patrol_enabled
                    and (now - self._last_user_activity_ts) >= 22.0
                ):
                    self._idle_tick_inflight = True

                    async def _run_idle() -> None:
                        try:
                            await self.executor.idle_tick()
                        finally:
                            self._idle_tick_inflight = False

                    self._spawn(_run_idle(), "droid-idle-tick")
                if self._ws_clients:
                    await self._broadcast_json(
                        {
                            "type": "telemetry",
                            "connection": self.link.status(),
                            "telemetry": tel,
                            "calibration": self.executor.calibration_status(),
                            "eye_lighting": self.eye_lighting.status(),
                            "visual_clearance": self._last_clearance.to_dict(),
                            "conversation_window_s": round(self.brain.conversation_window_remaining_s, 1),
                            "listening_window_s": round(self.brain.listening_window_remaining_s, 1),
                            "active_action": self.executor.active_label,
                            "picked_up": self.executor.is_picked_up_or_tilted,
                            "safety_hold_detail": self.executor._tilt_interlock_detail,
                            "localization": self.localization_summary(),
                            "navigation": self.executor.navigation_status(),
                            "survey": self.patrol.snapshot(),
                        }
                    )
        except asyncio.CancelledError:
            pass

    def _record_mind_event(self, system: str, kind: str, text: str) -> None:
        self._mind_events.append({"ts": round(time.time(), 2), "system": system, "kind": kind, "text": text})

    def _match_quick_instruction(self, text: str) -> dict[str, Any] | None:
        """Fast (<1 ms) System-1 matcher for simple direct commands and predefined goals."""
        import re

        raw = str(text or "").strip()
        low = re.sub(r"\s+", " ", raw.lower()).strip(" .!?")
        if not low:
            return None

        # Geofence guard on explicit bedroom/hallway requests when quiet-hours geofence is active
        geo = self.patrol.snapshot().get("geofence") or {}
        if geo.get("enabled") and any(w in low for w in ("bedroom", "hallway", "bathroom", "corridor")):
            return {
                "kind": "geofence_blocked",
                "reply": f"Blocked by quiet-hours geofence ({geo.get('label')}). Unlock whole-house mode if you want Beni to go there.",
            }

        if low in ("stop", "halt", "freeze", "cancel", "stop everything", "stop moving"):
            return {"kind": "goal", "goal_id": "stop_all"}
        if low in ("stand", "stand up", "get up", "wake up", "balance"):
            return {"kind": "goal", "goal_id": "stand_up"}
        if low in ("sit", "sit down", "fold", "rest", "lay down", "lie down", "sleep"):
            return {"kind": "goal", "goal_id": "sit_rest"}
        if low in ("patrol", "start patrol", "start patrolling", "go patrol", "patrol lounge", "patrol kitchen", "patrol lounge and kitchen", "resume patrol"):
            return {"kind": "goal", "goal_id": "patrol_lounge_kitchen"}
        if low in ("pause patrol", "stop patrol", "stop patrolling"):
            return {"kind": "pause_patrol"}
        if low in ("go to kitchen", "goto kitchen", "kitchen", "go to the kitchen"):
            return {"kind": "goal", "goal_id": "goto_kitchen"}
        if low in ("go to dining", "go to dining nook", "dining", "dining nook", "go to the dining nook"):
            return {"kind": "goal", "goal_id": "goto_dining"}
        if low in ("go to lounge", "go to living room", "lounge", "living room", "come back to lounge", "return to lounge"):
            return {"kind": "goal", "goal_id": "goto_lounge"}
        if low in ("360", "spin around", "look around", "scan room", "scan 360", "look for tags", "tag sweep"):
            return {"kind": "goal", "goal_id": "scan_360_tags"}
        if low in ("relocalize", "localize", "where are you", "find pose"):
            return {"kind": "goal", "goal_id": "relocalize_now"}
        if low in ("beep", "say hi", "hello", "hi beni", "hi"):
            return {"kind": "quick_action", "cmd": "beep", "args": {"style": "happy"}, "reply": "Happy droid beep!"}
        if low in ("dance", "do a dance"):
            return {"kind": "quick_action", "cmd": "dance", "args": {}, "reply": "Doing a quick dance!"}
        if low in ("turn around", "flip around", "180"):
            return {"kind": "quick_turn", "degrees": 180.0, "reply": "Turning around 180°."}

        m_turn = re.fullmatch(r"(?:turn|rotate)\s+(left|right)(?:\s+(\d+(?:\.\d+)?)\s*(?:deg|degrees|°)?)?", low)
        if m_turn:
            sign = 1.0 if m_turn.group(1) == "left" else -1.0
            deg = min(180.0, max(10.0, float(m_turn.group(2) or 45.0)))
            return {"kind": "quick_turn", "degrees": sign * deg, "reply": f"Turning {m_turn.group(1)} {deg:.0f}°."}

        m_move = re.fullmatch(r"(?:move|walk|go|drive|step)?\s*(forward|ahead|back|backward|back up|reverse)(?:\s+(\d+(?:\.\d+)?)\s*(?:m|meters?|cm)?)?", low)
        if m_move:
            d_word = m_move.group(1)
            direction = "backward" if d_word in ("back", "backward", "back up", "reverse") else "forward"
            val = float(m_move.group(2) or 0.5)
            if "cm" in low and val > 5.0:
                val = val / 100.0
            dist = min(1.1, max(0.15, val))
            return {"kind": "quick_move", "direction": direction, "distance_m": dist, "reply": f"Moving {direction} {dist:.2f} m."}

        return None

    async def dispatch_mind_goal(self, goal_id: str) -> dict[str, Any]:
        """Execute a predefined System-1 goal or task cleanly (auto-standing when needed & honoring geofence)."""
        gid = str(goal_id or "").strip().lower()
        self._last_user_activity_ts = time.monotonic()

        if gid == "stop_all":
            self._active_user_goal = ""
            self.patrol.auto_patrol_enabled = False
            self.invalidate_pending_utterances()
            self.npc.goals.cancel_all("Mind stop")
            stop = await self.executor.preempt_stop(estop=False, beep=True)
            said = "Stopped" if stop.get("neutral_confirmed") else str(stop.get("detail") or "STOP requested, neutral not confirmed.").rstrip(".")
            self._record_mind_event("S1", "goal", f"{said}; patrol paused")
            res = {"ok": True, "route": "system1_quick", "system": "S1", "goal_id": gid, "reply": f"{said} and paused patrol.",
                   "neutral_confirmed": stop.get("neutral_confirmed")}
            self._last_instruction_result = res
            return res

        if gid == "stand_up":
            if not self.link.connected:
                return {"ok": False, "route": "system1_quick", "system": "S1", "reply": "Beni is not connected."}
            ok = await self.executor._ensure_standing(force=True)
            self._record_mind_event("S1", "posture", "Stood up to BALANCING" if ok else "Stand up failed")
            res = {"ok": bool(ok), "route": "system1_quick", "system": "S1", "goal_id": gid, "reply": "Standing up!" if ok else "Could not stand up."}
            self._last_instruction_result = res
            return res

        if gid == "sit_rest":
            self._active_user_goal = "Resting / Folded"
            self.patrol.auto_patrol_enabled = False
            if self.link.connected:
                await self.executor.preempt_stop(estop=False, beep=False)
                await self.executor._execute_one(DroidAction("sit", {}))
            self._record_mind_event("S1", "posture", "Paused patrol and folded to rest")
            res = {"ok": True, "route": "system1_quick", "system": "S1", "goal_id": gid, "reply": "Folding down to rest."}
            self._last_instruction_result = res
            return res

        if gid == "relocalize_now":
            r = await self.run_6dof_vloc(reason="mind_goal_reloc", force_pose=False)
            ekf_r = r.get("ekf") or {}
            self._record_mind_event("S1", "reloc", f"6-DoF relocalize: matched={r.get('localized') or r.get('matched')} ({r.get('source', 'vloc')})")
            if ekf_r.get("accepted"):
                reply = f"Relocalized ({r.get('room', self.world_model.room_type)})."
            elif ekf_r.get("reason") == "initial_anchor_awaiting_confirmation":
                reply = "Weak position fix; waiting for a confirming fix before using it."
            else:
                reply = f"Could not relocalize ({ekf_r.get('reason') or r.get('reason') or 'no fix'})."
            res = {"ok": True, "route": "system1_quick", "system": "S1", "goal_id": gid, "result": r, "reply": reply}
            self._last_instruction_result = res
            return res

        if gid == "s2_consolidate":
            if not self.system2.enabled:
                return {"ok": False, "route": "system2_llm", "system": "S2", "reply": "System-2 is disabled."}
            self._active_user_goal = "System-2 spatial audit (Gemini 4 Neon · low)"
            self._record_mind_event("S2", "audit", "Started System-2 spatial map audit (Gemini 4 Neon · low)")
            try:
                jpg = self.link.get_latest_jpeg() if self.link.connected else None
                if jpg:
                    r = await self.system2.analyze_viewpoint(
                        jpeg_bytes=jpg,
                        x_m=float(self.world_model.pose_x_m),
                        y_m=float(self.world_model.pose_y_m),
                        yaw_deg=float(self.world_model.pose_yaw_deg),
                        ekf_initialized=bool(self.world_model.ekf.initialized),
                        room=str(self.world_model.room_type or "unknown"),
                        trigger_reason="dashboard_goal",
                        apply_to_map=True,
                    )
                else:
                    r = await self.system2.consolidate_saved_keyframes(max_views=6)
            finally:
                self._active_user_goal = ""
            reply_txt = str((r.get("result") or {}).get("scene_note") or "System-2 map audit finished.")
            self._record_mind_event("S2", "audit_done", reply_txt[:100])
            res = {
                "ok": bool(r.get("ok")),
                "route": "system2_llm",
                "system": "S2",
                "goal_id": gid,
                "reply": reply_txt,
            }
            self._last_instruction_result = res
            return res

        if gid == "patrol_lounge_kitchen":
            self.patrol.set_geofence(
                enabled=True,
                label="Lounge & Kitchen only (other side of house asleep)",
                allowed_rooms=["living room", "lounge", "kitchen", "dining nook"],
                min_u_m=-1.20,
            )
            self._active_user_goal = ""
            self.patrol.auto_patrol_enabled = True
            self.patrol._last_patrol_ts = 0.0
            self._last_addressed_activity_ts = time.monotonic() - 30.0
            if self.link.connected:
                tel = self.link.telemetry_summary()
                if str(tel.get("posture") or "").upper() != "BALANCING":
                    await self.executor.run_exclusive_motion("goal:stand_for_patrol", lambda: self.executor._ensure_standing(force=True))
            self._record_mind_event("S1", "goal", "Started Lounge & Kitchen patrol (stood up + geofence enforced)")
            res = {"ok": True, "route": "system1_quick", "system": "S1", "goal_id": gid, "reply": "Standing up and starting Lounge & Kitchen patrol!"}
            self._last_instruction_result = res
            return res

        if gid == "scan_360_tags":
            if not self.link.connected:
                return {"ok": False, "route": "system1_quick", "system": "S1", "reply": "Beni is not connected."}
            self._active_user_goal = "360° ArUco & spatial room sweep"
            self._last_explicit_drive_ts = time.monotonic()
            stop_gen_360 = int(self.executor._stop_gen)

            async def _run_360() -> None:
                async def _body() -> None:
                    await self.executor._ensure_standing(force=True)
                    for step_i in range(4):
                        if self.executor._stop_gen != stop_gen_360 or self.executor.is_picked_up_or_tilted:
                            break
                        await self.executor._drive_turn(90.0)
                        await asyncio.sleep(0.55)
                        if self.executor._stop_gen != stop_gen_360:
                            break
                        await self.run_6dof_vloc(reason="mind_360_sweep", force_pose=False)
                        self._record_mind_event("S1", "scan", f"360° sweep heading {step_i + 1}/4 complete")

                try:
                    await self.executor.run_exclusive_motion("mind:scan_360", _body)
                except Exception as exc:
                    self._record_mind_event("S1", "scan_error", f"360° sweep stopped: {exc}")
                finally:
                    if self._active_user_goal == "360° ArUco & spatial room sweep":
                        self._active_user_goal = ""

            self._spawn(_run_360(), "mind-goal-360")
            self._record_mind_event("S1", "goal", "Started 360° ArUco & spatial look-around sweep")
            res = {"ok": True, "route": "system1_quick", "system": "S1", "goal_id": gid, "reply": "Running 360° ArUco & spatial sweep!"}
            self._last_instruction_result = res
            return res

        nav_presets = {
            "goto_kitchen": (0.10, 2.05, "kitchen", "Kitchen (K2)"),
            "goto_dining": (1.45, 1.95, "dining nook", "Dining Nook (K1)"),
            "goto_lounge": (-0.21, -0.07, "living room", "Lounge Center (P2)"),
        }
        if gid in nav_presets:
            gx, gy, groom, glabel = nav_presets[gid]
            ok_geo, geo_reason = self.patrol.is_point_allowed(gx, gy, groom)
            if not ok_geo:
                return {"ok": False, "route": "system1_quick", "system": "S1", "reply": f"Blocked by geofence ({geo_reason})."}
            if not self.link.connected:
                return {"ok": False, "route": "system1_quick", "system": "S1", "reply": "Beni is not connected."}
            self._active_user_goal = f"Navigate to {glabel}"
            self._last_explicit_drive_ts = time.monotonic()
            nav_res = await self.executor.start_map_navigation(
                gx=gx,
                gy=gy,
                label=glabel,
                target_room=groom,
                waypoints=[{"x_m": gx, "y_m": gy, "room_id": groom, "kind": "goal", "skill": "walk", "speed_scale": 0.58}],
                auto_stand=True,
                is_patrol=False,
                on_relocalize=lambda: self.run_6dof_vloc(reason="mind_goal_nav", force_pose=False),
            )
            self._record_mind_event("S1", "goal", f"Navigating to {glabel} ({gx:+.2f}, {gy:+.2f})")
            res = {"ok": bool(nav_res.get("ok")), "route": "system1_quick", "system": "S1", "goal_id": gid, "reply": f"Heading to {glabel}!", "navigation": nav_res}
            self._last_instruction_result = res
            return res

        return {"ok": False, "route": "system1_quick", "system": "S1", "reply": f"Unknown goal_id: {gid}"}

    async def dispatch_mind_instruction(self, text: str) -> dict[str, Any]:
        """Dual-process user command router: fast System-1 quick actions vs. System-2 Neon LLM planning."""
        clean_text = str(text or "").strip()
        if not clean_text:
            return {"ok": False, "route": "system1_quick", "system": "S1", "reply": "Enter an instruction for Beni."}
        self._last_user_activity_ts = time.monotonic()

        # 1. System-1 Fast Path (<5 ms) for simple commands & predefined goals
        quick = self._match_quick_instruction(clean_text)
        if quick is not None:
            kind = quick["kind"]
            if kind == "geofence_blocked":
                self._record_mind_event("S1", "geofence", f"Blocked '{clean_text}': {quick['reply']}")
                res = {"ok": False, "blocked": True, "route": "system1_quick", "system": "S1", "instruction": clean_text, "reply": quick["reply"]}
                self._last_instruction_result = res
                return res
            if kind == "goal":
                res = await self.dispatch_mind_goal(quick["goal_id"])
                res["instruction"] = clean_text
                self._last_instruction_result = res
                return res
            if kind == "pause_patrol":
                await self._handle_patrol_control("stop")
                self._record_mind_event("S1", "patrol", "Paused auto-patrol")
                res = {"ok": True, "route": "system1_quick", "system": "S1", "instruction": clean_text, "reply": "Patrol paused."}
                self._last_instruction_result = res
                return res
            if kind == "quick_action":
                plan = DroidPlan(
                    transcript=clean_text,
                    mood="happy",
                    beep_style="happy",
                    expression="happy",
                    subtitle=quick["reply"],
                    actions=[DroidAction(cmd=quick["cmd"], args=quick["args"])],
                    route="system1_quick",
                )
                await self.executor.execute_plan(plan)
                self._record_mind_event("S1", "quick", f"Quick action '{clean_text}' → {quick['cmd']}")
                res = {"ok": True, "route": "system1_quick", "system": "S1", "instruction": clean_text, "reply": quick["reply"]}
                self._last_instruction_result = res
                return res
            if kind == "quick_turn":
                self._last_explicit_drive_ts = time.monotonic()
                if self.link.connected:
                    deg_q = float(quick["degrees"])

                    async def _qt() -> None:
                        await self.executor._ensure_standing(force=True)
                        await self.executor._drive_turn(deg_q)

                    await self.executor.run_exclusive_motion("mind:quick_turn", _qt)
                self._record_mind_event("S1", "quick", f"Quick turn {quick['degrees']:+.0f}°")
                res = {"ok": True, "route": "system1_quick", "system": "S1", "instruction": clean_text, "reply": quick["reply"]}
                self._last_instruction_result = res
                return res
            if kind == "quick_move":
                self._last_explicit_drive_ts = time.monotonic()
                if self.link.connected:
                    dir_q = str(quick["direction"])
                    dist_q = float(quick["distance_m"])

                    async def _qm() -> None:
                        await self.executor._ensure_standing(force=True)
                        await self.executor._drive_move({"direction": dir_q, "distance_m": dist_q, "speed": 0.42})

                    await self.executor.run_exclusive_motion("mind:quick_move", _qm)
                self._record_mind_event("S1", "quick", f"Quick move {quick['direction']} {quick['distance_m']:.2f}m")
                res = {"ok": True, "route": "system1_quick", "system": "S1", "instruction": clean_text, "reply": quick["reply"]}
                self._last_instruction_result = res
                return res

        # 2. System-2 LLM Slow Path (Gemini 4 Neon · low) for custom / non-predefined instructions!
        if not self.system2.enabled:
            return {"ok": False, "route": "system2_llm", "system": "S2", "instruction": clean_text, "reply": "System-2 LLM is disabled or missing API key."}

        self._record_mind_event("S2", "llm_start", f"Planning custom instruction with Neon (low): '{clean_text}'")
        jpg = self.link.get_latest_jpeg() if self.link.connected else None
        tel = self.link.telemetry_summary() if self.link.connected else {}
        geo = self.patrol.snapshot().get("geofence") or {}
        stop_gen_s2 = int(self.executor._stop_gen)
        plan = await self.system2.plan_direct_instruction(
            instruction=clean_text,
            jpeg_bytes=jpg,
            x_m=float(self.world_model.pose_x_m),
            y_m=float(self.world_model.pose_y_m),
            yaw_deg=float(self.world_model.pose_yaw_deg),
            ekf_initialized=bool(self.world_model.ekf.initialized),
            posture=str(tel.get("posture") or "OFFLINE"),
            room=str(self.world_model.room_type or "unknown"),
            geofence=geo,
        )
        if not plan.get("ok"):
            res = {"ok": False, "route": "system2_llm", "system": "S2", "instruction": clean_text, "reply": f"System-2 planning failed: {plan.get('error', 'unknown')}"}
            self._last_instruction_result = res
            return res

        steps = list(plan.get("steps") or [])
        exec_steps = [st for st in steps if str(st.get("cmd") or "").lower() != "wait"]
        geofence_ok = bool(plan.get("geofence_ok", True))
        if not geofence_ok or not exec_steps:
            reply_ref = str(plan.get("spoken_reply") or "Blocked by safety/geofence policy.")
            self._record_mind_event("S2", "refused", f"Refused '{clean_text}': {reply_ref[:90]}")
            with contextlib.suppress(Exception):
                await self.executor.emit_beep("negative", subtitle=reply_ref[:80], expression="no")
            res = {
                "ok": False,
                "blocked": True,
                "route": "system2_llm",
                "system": "S2",
                "instruction": clean_text,
                "reply": reply_ref,
                "plan": plan,
            }
            self._last_instruction_result = res
            return res

        goal_label_s2 = str(plan.get("understood_goal") or clean_text)
        self._active_user_goal = goal_label_s2

        async def _execute_s2_steps() -> None:
            def _aborted() -> bool:
                return self.executor._stop_gen != stop_gen_s2 or self.executor.is_picked_up_or_tilted

            async def _run_step(st: dict[str, Any]) -> None:
                cmd = st.get("cmd")
                args = st.get("args") or {}
                if cmd == "stand" and self.link.connected:
                    await self.executor._ensure_standing(force=True)
                elif cmd == "sit" and self.link.connected:
                    await self.executor._execute_one(DroidAction("sit", {}))
                elif cmd == "beep":
                    await self.executor.emit_beep(str(args.get("style") or "affirmative"), subtitle=plan.get("spoken_reply") or "")
                elif cmd == "start_patrol":
                    self.patrol.auto_patrol_enabled = True
                    self.patrol._last_patrol_ts = 0.0
                elif cmd == "stop_patrol":
                    self.patrol.auto_patrol_enabled = False
                elif cmd == "turn" and self.link.connected:
                    self._last_explicit_drive_ts = time.monotonic()
                    await self.executor._ensure_standing(force=True)
                    await self.executor._drive_turn(float(args.get("degrees", 0.0)))
                elif cmd == "move" and self.link.connected:
                    self._last_explicit_drive_ts = time.monotonic()
                    await self.executor._ensure_standing(force=True)
                    dist_m = float(args.get("distance_m", 0.5))
                    direction = str(args.get("direction") or "forward")
                    if self.world_model.ekf.initialized:
                        import math

                        sign = 1.0 if direction == "forward" else -1.0
                        yr = math.radians(float(self.world_model.pose_yaw_deg))
                        px = float(self.world_model.pose_x_m) + math.cos(yr) * dist_m * sign
                        py = float(self.world_model.pose_y_m) + math.sin(yr) * dist_m * sign
                        ok_g, g_why = self.patrol.is_point_allowed(px, py)
                        if not ok_g:
                            self._record_mind_event("S1", "geofence", f"Clamped move step blocked by geofence ({g_why})")
                            return
                    await self.executor._drive_move(
                        {"direction": direction, "distance_m": dist_m, "speed": 0.40,
                         "high_clearance": args.get("high_clearance") is True}
                    )
                elif cmd == "scan_360" and self.link.connected:
                    await self.executor._ensure_standing(force=True)
                    for _ in range(4):
                        if _aborted():
                            break
                        await self.executor._drive_turn(90.0)
                        await asyncio.sleep(0.5)
                        if _aborted():
                            break
                        await self.run_6dof_vloc(reason="s2_scan360", force_pose=False)

            try:
                for idx, st in enumerate(exec_steps, start=1):
                    if _aborted():
                        self._record_mind_event("S1", "safety", "Aborted System-2 plan due to STOP or tilt/pickup hold")
                        break
                    cmd = st.get("cmd")
                    args = st.get("args") or {}
                    self._record_mind_event("S1", "exec_step", f"Step {idx}/{len(exec_steps)}: {cmd} {args}")
                    try:
                        if cmd == "go_to_uv" and self.link.connected:
                            tx, ty = float(args.get("x_m", 0.0)), float(args.get("y_m", 0.0))
                            troom = str(args.get("room") or "living room")
                            ok_g, g_why = self.patrol.is_point_allowed(tx, ty, troom)
                            if not ok_g:
                                self._record_mind_event("S1", "geofence", f"Blocked go_to_uv ({g_why})")
                                continue
                            self._last_explicit_drive_ts = time.monotonic()
                            nav_r = await self.executor.start_map_navigation(
                                gx=tx,
                                gy=ty,
                                label=str(args.get("label") or troom.title()),
                                target_room=troom,
                                waypoints=[{"x_m": tx, "y_m": ty, "room_id": troom, "kind": "s2_goal", "skill": "walk", "speed_scale": 0.55}],
                                auto_stand=True,
                                is_patrol=False,
                                on_relocalize=lambda: self.run_6dof_vloc(reason="s2_goal_nav", force_pose=False),
                            )
                            # Await completion of go_to_uv before running subsequent steps (no race!)
                            if nav_r.get("ok"):
                                nav_wait_end = time.monotonic() + 45.0
                                while self.executor.navigator.state.get("active") and time.monotonic() < nav_wait_end:
                                    if _aborted():
                                        break
                                    await asyncio.sleep(0.15)
                        else:
                            await self.executor.run_exclusive_motion(f"s2:{cmd}", lambda s=st: _run_step(s))
                    except Exception as exc:
                        self._record_mind_event("S1", "exec_error", f"Step {cmd} failed: {exc}")
            finally:
                if self._active_user_goal == goal_label_s2:
                    self._active_user_goal = ""

        if self.executor._stop_gen == stop_gen_s2:
            self._spawn(_execute_s2_steps(), "mind-s2-plan")

        res = {
            "ok": True,
            "route": "system2_llm",
            "system": "S2",
            "instruction": clean_text,
            "reply": plan.get("spoken_reply") or plan.get("understood_goal"),
            "plan": plan,
        }
        self._last_instruction_result = res
        return res

    def mind_summary(self) -> dict[str, Any]:
        """Structured live summary of Beni's goal, current task, active steps, and System 1 vs System 2 state."""
        conn = self.link.status()
        tel = self.link.telemetry_summary() if conn.get("connected") else {}
        nav = self.executor.navigation_status()
        pat = self.patrol.snapshot()
        s2 = self.system2.snapshot()
        geo = pat.get("geofence") or {}
        ekf_ok = bool(self.world_model.ekf.initialized)
        aruco_snap = self.aruco.snapshot()
        active_action = str(self.executor.active_label or "idle")
        posture = str(tel.get("posture") or "OFFLINE").upper()

        # 1. High-level Goal
        if not conn.get("connected"):
            goal = "Waiting for physical Beni to power on & attach"
        elif self._active_user_goal:
            goal = self._active_user_goal
        elif self.mapping_mission.is_armed:
            goal = "Autonomous 3D house floor-plan mapping mission"
        elif pat.get("auto_patrol_enabled"):
            if geo.get("enabled"):
                goal = f"Patrol & map {geo.get('label', 'allowed rooms')} (quiet-hours geofence active)"
            else:
                goal = "Autonomously patrol house, map ArUco tags & refine spatial understanding"
        else:
            goal = "Stand by for voice commands & observe the room"

        # 2. Current Task & Concrete Active Action
        s2_thinking = bool(s2.get("inflight_background") or s2.get("inflight_unstick") or s2.get("inflight_command"))
        s1_active = bool(nav.get("active") or (active_action and active_action != "idle"))
        last_pat_note = str(pat.get("last_patrol_note") or "")
        hold_reason = str(pat.get("last_hold_reason") or "")

        if not conn.get("connected"):
            current_task = "Offline / searching for Beni on SoftAP or LAN"
            doing_now = str(conn.get("stage_detail") or "Auto-hunt polling every 4s")
            active_system = "idle"
        elif self.executor.is_picked_up_or_tilted:
            current_task = "Safety interlock (picked up / tilted)"
            doing_now = str(self.executor._tilt_interlock_detail or "Holding motors neutral until level")
            active_system = "system1"
        elif s2.get("inflight_command"):
            current_task = "System-2 LLM Command Planning (Gemini 4 Neon · low)"
            doing_now = "Deciding safe robot control steps from live camera + map"
            active_system = "system2"
        elif s2.get("inflight_unstick"):
            current_task = "System-2 Unstick Recovery (Gemini 4 Neon · low)"
            doing_now = "Analyzing live camera + floor plan to pick a safe recovery maneuver"
            active_system = "system2"
        elif nav.get("active"):
            current_task = str(nav.get("label") or "Map navigation")
            phase = str(nav.get("phase") or "driving")
            dist = float(nav.get("dist_remaining_m") or 0.0)
            err = float(nav.get("err_deg") or 0.0)
            doing_now = f"{phase.title()} — {dist:.2f} m left (heading err {err:+.0f}°) · {nav.get('detail') or ''}".strip(" ·")
            active_system = "both" if s2_thinking else "system1"
        elif active_action != "idle":
            current_task = active_action
            doing_now = f"Executing {active_action}"
            active_system = "both" if s2_thinking else "system1"
        elif posture != "BALANCING":
            current_task = f"Posture: {posture} — click 'Patrol Lounge & Kitchen' or 'Stand Up' to move"
            doing_now = "Monitoring camera, ArUco tags & audio while folded"
            active_system = "system2" if s2_thinking else "idle"
        elif not ekf_ok:
            current_task = "Relocalizing 6-DoF pose (ArUco + VLoc)"
            doing_now = last_pat_note or "Scanning for known ArUco tags or visual landmarks"
            active_system = "both" if s2_thinking else "system1"
        else:
            current_task = last_pat_note or (
                f"Patrol holding: {hold_reason}" if hold_reason else "Idle patrol watch in " + str(self.world_model.room_type or "room").title()
            )
            doing_now = (
                "System-2 Neon (low) refining room map in background"
                if s2_thinking
                else (
                    f"Holding ({hold_reason})"
                    if hold_reason
                    else f"Localized in {str(self.world_model.room_type or 'unknown').title()} — awaiting next patrol stride"
                )
            )
            active_system = "system2" if s2_thinking else "system1"

        # 3. Unified chronological System 1 + System 2 thought trace
        trace: list[dict[str, Any]] = []
        for ev in list(self._mind_events)[-12:]:
            trace.append(dict(ev))
        for ev in (nav.get("events") or [])[-10:]:
            trace.append(
                {
                    "ts": float(ev.get("ts") or 0.0),
                    "system": "S1",
                    "kind": str(ev.get("phase") or "nav"),
                    "text": str(ev.get("text") or ""),
                }
            )
        for ev in (s2.get("recent_events") or [])[-10:]:
            trace.append(
                {
                    "ts": float(ev.get("ts") or 0.0),
                    "system": "S2",
                    "kind": str(ev.get("kind") or "spatial"),
                    "text": str(ev.get("detail") or ""),
                }
            )
        trace.sort(key=lambda item: item["ts"], reverse=True)

        return {
            "active_system": active_system,
            "s1_active": s1_active,
            "s2_thinking": s2_thinking,
            "goal": goal,
            "current_task": current_task,
            "doing_now": doing_now,
            "patrol_hold_reason": hold_reason,
            "last_instruction": self._last_instruction_result,
            "geofence": geo,
            "s1_summary": {
                "ekf_initialized": ekf_ok,
                "room": self.world_model.room_type,
                "pose_source": self.world_model.pose_source,
                "sigma_xy_m": round(float(self.world_model.ekf.sigma_xy_m), 3),
                "aruco_mapped_count": int(aruco_snap.get("mapped_count", 0)),
                "aruco_last_seen_ids": list(aruco_snap.get("last_seen_ids") or []),
                "front_risk": round(float(self._last_clearance.front_risk), 2),
                "blocked_front": bool(self._last_clearance.blocked_front),
                "depth": self._last_depth_snap.to_summary(),
                "gait": dict(nav.get("gait") or {}),
                "clutter_memory": self.executor.obstacle_memory.snapshot(),
            },
            "ddsd": {
                "enabled": bool(self.config.wake_word_free_ddsd),
                "gaze_available": bool(self.addressee_detector.gaze_estimator.available),
                "last": dict(self._last_ddsd),
            },
            "s2_summary": {
                "enabled": bool(s2.get("enabled")),
                "model": s2.get("model"),
                "reasoning_effort": s2.get("reasoning_effort"),
                "inflight": s2_thinking,
                "background_calls": int(s2.get("background_calls", 0)),
                "unstick_calls": int(s2.get("unstick_calls", 0)),
                "last_latency_ms": float(s2.get("last_latency_ms", 0.0)),
                "last_reasoning_tokens": int(s2.get("last_reasoning_tokens", 0)),
                "last_scene_note": str(s2.get("last_scene_note") or ""),
                "last_unstick": s2.get("last_unstick_result"),
            },
            "trace": trace[:16],
        }

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "connection": self.link.status(),
            "telemetry": self.link.telemetry_summary(),
            "calibration": self.executor.calibration_status(),
            "eye_lighting": self.eye_lighting.status(),
            "visual_clearance": self._last_clearance.to_dict(),
            "survey": self.patrol.snapshot(),
            "floorplan_semantic": self.floorplan_store.snapshot(),
            "system2": self.system2.snapshot(),
            "mind": self.mind_summary(),
            "world": self.world_model.snapshot(),
            "localization": self.localization_summary(),
            "navigation": self.executor.navigation_status(),
            "follow": self.executor.follow_status(),
            "motion": self.executor.motion_core.status(),
            "monitor": self.monitor.snapshot(),
            "household_beliefs": self.npc.blackboard.all_person_beliefs(),
            "voice_identity": self.voice_verifier.status(),
            "people_profiles": self.person_binder.snapshot(),
            "conversation_window_s": round(self.brain.conversation_window_remaining_s, 1),
            "listening_window_s": round(self.brain.listening_window_remaining_s, 1),
            "settings": self.config.public_summary(),
            "active_action": self.executor.active_label,
            "picked_up": self.executor.is_picked_up_or_tilted,
            "safety_hold_detail": self.executor._tilt_interlock_detail,
            "places": self.executor.places,
            "droid_styles": list(DROID_STYLES),
            "last_latency": self._last_latency,
            "log": list(self._log)[:30],
        }


def create_app(config: DroidConfig | None = None) -> FastAPI:
    cfg = config or DroidConfig.from_env()
    runtime = DroidRuntime(cfg)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title="Beni Droid", version="0.1.0", lifespan=lifespan)
    app.state.runtime = runtime

    def _token_authorized(auth_header: str, query_token: str, cookie_token: str = "") -> bool:
        expected = runtime.config.api_token
        if not expected:
            return True
        supplied = query_token or cookie_token or ""
        if not supplied and auth_header.lower().startswith("bearer "):
            supplied = auth_header[7:].strip()
        return bool(supplied) and hmac.compare_digest(supplied, expected)

    def _page_with_token_cookie(path: Path, query_token: str) -> FileResponse:
        resp = FileResponse(path)
        expected = runtime.config.api_token
        if expected and query_token and hmac.compare_digest(query_token, expected):
            resp.set_cookie("beni_token", expected, httponly=True, samesite="lax", path="/")
        return resp

    @app.middleware("http")
    async def api_token_middleware(request: Request, call_next: Any) -> Any:
        if runtime.config.api_token and request.url.path.startswith("/api/"):
            if not _token_authorized(
                request.headers.get("authorization", ""),
                request.query_params.get("token", ""),
                request.cookies.get("beni_token", ""),
            ):
                return JSONResponse({"detail": "Unauthorized: open page with ?token=<BENI_API_TOKEN> or set Authorization: Bearer"}, status_code=401)
        return await call_next(request)

    @app.get("/")
    async def index(token: str = "") -> FileResponse:
        return _page_with_token_cookie(STATIC_DIR / "mind.html", token)

    @app.get("/live")
    async def live_inspector(token: str = "") -> FileResponse:
        return _page_with_token_cookie(STATIC_DIR / "mind.html", token)

    register_nav_and_media_routes(app, runtime, static_dir=STATIC_DIR)
    register_plant_routes(app, runtime)

    @app.post("/api/survey/clutter/resolve")
    async def api_survey_clutter_resolve(body: dict[str, Any]) -> dict[str, Any]:
        cid = str(body.get("id") or body.get("key") or "").strip()
        ok = runtime.world_model.resolve_clutter(cid)
        return {"ok": ok, "id": cid, "world": runtime.world_model.snapshot()}

    @app.get("/api/utterance/{turn_id}.raw.wav")
    async def api_utterance_raw_wav(turn_id: int) -> Response:
        wav = runtime._utterance_raw_wavs.get(turn_id) or runtime._utterance_wavs.get(turn_id)
        if not wav:
            raise HTTPException(status_code=404, detail="Raw audio clip no longer in ring buffer")
        return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/api/utterance/{turn_id}.wav")
    async def api_utterance_wav(turn_id: int) -> Response:
        wav = runtime._utterance_wavs.get(turn_id)
        if not wav:
            raise HTTPException(status_code=404, detail="Audio clip no longer in ring buffer")
        return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/api/world")
    async def api_world() -> dict[str, Any]:
        return {"ok": True, "world": runtime.world_model.snapshot()}

    @app.get("/api/people")
    async def api_people() -> dict[str, Any]:
        return {
            "ok": True,
            "people_profiles": runtime.person_binder.snapshot(),
            "visible_people": list(runtime.world_model.people),
            "household_beliefs": runtime.npc.blackboard.all_person_beliefs(),
            "voice_identity": runtime.voice_verifier.status(),
        }

    @app.get("/api/world/people_beliefs")
    async def api_people_beliefs() -> dict[str, Any]:
        return {
            "ok": True,
            "household_beliefs": runtime.npc.blackboard.all_person_beliefs(),
            "needs_glance": runtime.npc.blackboard.persons_needing_glance(min_age_s=60.0),
        }

    @app.post("/api/people/{person_id}/verify")
    async def api_verify_person(person_id: str) -> dict[str, Any]:
        """Active Perception Quick Glance: look toward a person's LKP to re-confirm or mark UNKNOWN."""
        res = await runtime.executor.quick_verify_person(person_id)
        beliefs = runtime.npc.blackboard.all_person_beliefs()
        await runtime._broadcast_json({"type": "person_beliefs_updated", "check": res, "household_beliefs": beliefs})
        return {"ok": True, **res, "household_beliefs": beliefs}

    @app.get("/api/monitor")
    async def api_monitor() -> dict[str, Any]:
        return {"ok": True, "monitor": runtime.monitor.snapshot()}

    @app.get("/api/hms")
    async def api_hms(refresh: bool = False) -> dict[str, Any]:
        """Return official decoded HMS active faults (pass `?refresh=1` to query live snapshot from robot)."""
        if not runtime.link.connected or runtime.link.client is None:
            return {"ok": False, "error": "Not connected to Beni", "hms": summarize_hms_alerts([])}
        client = runtime.link.client
        if refresh and not runtime.link.direct_ucp_plaintext and hasattr(client.system, "query_active_faults"):
            with contextlib.suppress(Exception):
                await client.system.query_active_faults(timeout=2.0)
        return {"ok": True, "hms": summarize_hms_alerts(getattr(client.telemetry, "hms_alerts", None))}

    @app.get("/api/sdk/params")
    async def api_sdk_params_get() -> dict[str, Any]:
        """Query official Manual runtime parameters (`1, 2, 3, 16, 17, 18`) over Zenoh `/cmd/parameter/query_req`."""
        if not runtime.link.connected or runtime.link.client is None:
            return {"ok": False, "error": "Not connected to Beni", "specs": MANUAL_PARAM_SPECS, "params": {}}
        res = await query_manual_params(runtime.link.client)
        return {**res, "specs": MANUAL_PARAM_SPECS}

    @app.post("/api/sdk/params")
    async def api_sdk_params_set(body: dict[str, Any]) -> dict[str, Any]:
        """Update one or more official Manual runtime parameters (`mode_type=1`) with post-write confirmation."""
        if not runtime.link.connected or runtime.link.client is None:
            raise HTTPException(status_code=503, detail="Not connected to Beni")
        updates = body.get("params") if isinstance(body.get("params"), dict) else body
        results: list[dict[str, Any]] = []
        all_ok = True
        for k, v in updates.items():
            if k in ("confirm_readback",):
                continue
            r = await update_manual_param(
                runtime.link.client,
                k,
                float(v),
                confirm_readback=bool(body.get("confirm_readback", True)),
            )
            results.append(r)
            if not r.get("ok"):
                all_ok = False
        return {"ok": all_ok and bool(results), "results": results}

    @app.post("/api/sdk/tracking_params")
    async def api_sdk_tracking_params(body: dict[str, Any]) -> dict[str, Any]:
        """Update official tracking parameters (`height_m` -> param_id=1, `uwb_follow` -> param_id=2)."""
        if not runtime.link.connected or runtime.link.client is None:
            raise HTTPException(status_code=503, detail="Not connected to Beni")
        out: dict[str, Any] = {"ok": True}
        if "height_m" in body:
            r_h = await set_tracking_human_height(runtime.link.client, float(body["height_m"]))
            out["human_height"] = r_h
            if not r_h.get("ok"):
                out["ok"] = False
        if "uwb_follow" in body:
            r_u = await set_tracking_uwb_follow(runtime.link.client, bool(body["uwb_follow"]))
            out["uwb_follow"] = r_u
            if not r_u.get("ok"):
                out["ok"] = False
        return out

    @app.post("/api/sdk/nav_mode")
    async def api_sdk_nav_mode(body: dict[str, Any]) -> dict[str, Any]:
        """Set official firmware `nav_flag` in RcJoystick bits 56..57 (`off` | `obstacle_avoidance` | `auto_jump`)."""
        if not runtime.link.connected or runtime.link.client is None:
            raise HTTPException(status_code=503, detail="Not connected to Beni")
        mode = body.get("mode", "obstacle_avoidance")
        core = runtime.executor.motion_core
        lease, why = core.try_acquire("settings", bind_task=False, label="nav_mode")  # never overrides another owner
        if lease is None:
            raise HTTPException(status_code=409, detail=f"nav_mode refused: {why}")
        try:
            flag = core.set_nav_flag(mode, lease=lease)
        finally:
            core.release(lease)
        if flag is None:
            raise HTTPException(status_code=409, detail="nav_mode refused")
        runtime.executor._nav_flag = flag
        return {"ok": True, "nav_flag": flag, "mode": NAV_FLAG_NAMES.get(flag, "obstacle_avoidance")}

    @app.post("/api/people/bind")
    async def api_people_bind(body: dict[str, Any]) -> dict[str, Any]:
        pid = str(body.get("person_id") or "").strip().lower()
        target_id = body.get("target_id")
        bearing_x = body.get("bearing_x")
        appearance = str(body.get("appearance") or "").strip()
        jpg = runtime.link.get_latest_jpeg() if (runtime.link.connected and hasattr(runtime.link, "get_latest_jpeg")) else None
        res = runtime.person_binder.manual_bind(
            pid,
            world_people=runtime.world_model.people,
            jpeg_bytes=jpg,
            target_id=int(target_id) if target_id is not None else None,
            bearing_x=float(bearing_x) if bearing_x is not None else None,
            appearance=appearance,
            room=runtime.world_model.room_type,
            pose=(runtime.world_model.pose_x_m, runtime.world_model.pose_y_m, runtime.world_model.pose_yaw_deg),
            npc_director=runtime.npc,
        )
        if res.get("ok"):
            await runtime._broadcast_json(
                {
                    "type": "person_matched",
                    "match": res,
                    "people_profiles": runtime.person_binder.snapshot(),
                    "world": runtime.world_model.snapshot(),
                }
            )
        return {**res, "people_profiles": runtime.person_binder.snapshot(), "visible_people": list(runtime.world_model.people)}

    @app.get("/api/people/{person_id}/portrait.jpg")
    async def api_person_portrait(person_id: str) -> Response:
        path = runtime.person_binder.get_portrait_path(person_id)
        if path is None:
            raise HTTPException(status_code=404, detail="No saved portrait for this person yet")
        return Response(content=path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/npc")
    async def api_npc() -> dict[str, Any]:
        return {"ok": True, "npc": runtime.npc.snapshot()}

    @app.get("/api/npc/where/{person_id}")
    async def api_npc_where(person_id: str) -> dict[str, Any]:
        belief = runtime.npc.blackboard.where_is(person_id)
        return {"ok": belief is not None, "person_id": person_id, "belief": belief}

    @app.get("/api/world/floorplan.png")
    async def api_world_floorplan() -> FileResponse:
        fp = runtime.world_model.floorplan_path
        if fp is None or not fp.is_file():
            raise HTTPException(status_code=404, detail="No 3D room scan floorplan available")
        return FileResponse(fp, media_type="image/png")

    @app.post("/api/world/scan")
    async def api_world_scan() -> dict[str, Any]:
        jpg = runtime.link.get_latest_jpeg() if runtime.link.connected else None
        if not jpg:
            return {"ok": False, "reason": "no_camera_frame", "world": runtime.world_model.snapshot()}
        res = await runtime.world_model.analyze_scene(
            jpg,
            reason="manual_api",
            allow_cloud_fallback=bool(runtime.config.allow_cloud_vlm_fallback),
        )
        snap = runtime.world_model.snapshot()
        await runtime._broadcast_json({"type": "world_updated", "world": snap, "scan": res})
        return {"ok": bool(res.get("ok")), "scan": res, "world": snap}

    @app.post("/api/speaker/identify")
    async def api_speaker_identify() -> dict[str, Any]:
        match = await runtime.speaker_locator.locate_speaker(
            runtime.link,
            utterance_ms=1500,
            transcript="who is talking right now",
            turn_step_fn=None,
        )
        snap = runtime.world_model.snapshot()
        await runtime._broadcast_json({"type": "speaker_identified", "speaker": match.to_dict()})
        await runtime._broadcast_json({"type": "world_updated", "world": snap})
        return {"ok": match.found, "speaker": match.to_dict(), "world": snap}

    @app.post("/api/eyes")
    async def api_eyes(body: EyesBody) -> dict[str, Any]:
        st = runtime.eye_lighting.status()
        if body.auto is not None:
            st = await runtime.eye_lighting.set_auto(body.auto)
        if body.brightness is not None:
            st = await runtime.eye_lighting.set_manual_brightness(
                body.brightness,
                disable_auto=(body.auto is None or not body.auto),
            )
        summary = runtime.config.public_summary()
        await runtime._broadcast_json({"type": "eye_lighting_updated", "eye_lighting": st, "settings": summary})
        return {"ok": True, "eye_lighting": st, "settings": summary}

    @app.post("/api/drive/jog")
    async def api_drive_jog(body: DriveJogBody) -> dict[str, Any]:
        """Calibrated manual steering pulse with preemption, tilt interlock, deadman stop & yaw_sign correction."""
        entry_stop_gen = runtime.executor._stop_gen  # a STOP after this point refuses the jog (fenced at acquire)
        if not runtime.link.connected or runtime.link.client is None:
            return {"ok": False, "detail": "Not connected to Beni"}
        if runtime.executor._check_live_tilt(runtime.link.client):
            return {"ok": False, "reason": "tilt_interlock", "detail": runtime.executor._tilt_interlock_detail}
        args: dict[str, Any] = {
            "vx": body.ly,
            "vy": body.lx,
            "yaw": body.rx * runtime.executor.yaw_sign,
            "duration_s": body.duration_s,
        }
        plan = DroidPlan(
            transcript=f"[Drive] ly={body.ly:+.2f} lx={body.lx:+.2f} rx={body.rx:+.2f}",
            mood="affirmative",
            beep_style="listening",
            expression="cool",
            subtitle="Steering...",
            actions=[DroidAction("move", args)],
            route="drive-jog",
        )
        # A jog is manual drive: ONE atomic manual acquisition (priority preempts autonomy; no global STOP first),
        # fenced against the STOP generation seen at request entry. It runs under that lease (exempt from the people
        # rule only; tilt, STOP, geofence, deadman and the speed cap still apply), bound to this request.
        from beni_droid.motion_core import MANUAL_LINGER_S, set_ambient_lease

        core = runtime.executor.motion_core
        lease, why = core.try_acquire("manual", preempt=True, linger_s=MANUAL_LINGER_S, label="drive jog", stop_gen=entry_stop_gen)
        if lease is None:
            return {"ok": False, "reason": "motion_owner_busy", "detail": why}
        set_ambient_lease(lease)
        try:
            if body.height is not None:
                runtime.executor.motion_height(float(body.height))
            await runtime.executor._drive_move(args)
        finally:
            core.release(lease)
            set_ambient_lease(None)
        return {"ok": True, "plan": plan.to_dict(), "pose": runtime.world_model.snapshot()["pose"]}

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return runtime.snapshot_state()

    @app.get("/api/discover")
    async def api_discover() -> dict[str, Any]:
        return await runtime.link.discover()

    @app.post("/api/connect")
    async def api_connect(body: ConnectBody) -> dict[str, Any]:
        runtime._user_disconnected = False
        try:
            if body.flow == "simulator":
                await runtime.link.connect_simulator()
                await runtime.executor.emit_beep("happy", subtitle="Beni Simulator online!", expression="happy")
            else:
                await runtime.link.connect_robot(
                    flow=body.flow,
                    host=body.host,
                    ucp_port=body.ucp_port,
                    bind_interface=body.bind_interface,
                    ble_address=body.ble_address,
                )
                if runtime.link.is_physical:
                    await runtime._on_physical_connected()
                else:
                    await runtime.executor.emit_beep("happy", subtitle="Beni Droid online!", expression="")
            return {"ok": True, "connection": runtime.link.status()}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/disconnect")
    async def api_disconnect() -> dict[str, Any]:
        runtime._user_disconnected = True
        runtime._disconnect_gen += 1
        runtime.invalidate_pending_utterances()
        runtime.world_model.ekf.invalidate("disconnected")
        runtime.npc.goals.cancel_all("Disconnected")
        await runtime.executor.preempt_stop(estop=False, beep=False)
        st = await runtime.link.disconnect()
        return {"ok": True, "connection": st}

    @app.post("/api/command")
    async def api_command(body: CommandBody) -> dict[str, Any]:
        return await runtime.process_text_command(body.text, source="text", enforce_wake_word=False)

    @app.post("/api/action")
    async def api_action(body: DirectActionBody) -> dict[str, Any]:
        sim_turn: int | None = None
        if body.sim_speaker is not None or body.sim_transcript is not None or body.sim_visual_identity is not None:
            from beni_droid.follow_auth import SIM_SOURCE, mint_follow_authorization
            from beni_droid.household import canonical_person_id

            sim_ok = bool(runtime.config.simulator_only) and runtime.link.simulator is not None and runtime.link.is_physical is False
            if not sim_ok:
                raise HTTPException(status_code=403, detail="sim_* hooks are simulator-only")
            if body.sim_visual_identity is not None:
                vis = body.sim_visual_identity
                try:
                    vis_tid = int(vis.get("target_id"))
                except (TypeError, ValueError):
                    raise HTTPException(status_code=400, detail="sim_visual_identity needs an integer target_id") from None
                runtime.executor.set_sim_visual_identity(vis_tid, str(vis.get("person_id") or ""), str(vis.get("age_group") or "unknown"))
            if body.sim_speaker is not None:
                pid = canonical_person_id(body.sim_speaker)
                if pid is None:
                    raise HTTPException(status_code=403, detail="sim_speaker is a simulator-only hook for a household member id")
                vid = synthetic_voice_identity(pid)
                runtime.executor.set_last_voice_identity(vid)
                sim_turn = runtime._next_turn_id()
                auth, _ = mint_follow_authorization(transcript=body.sim_transcript or "follow me", voice_identity=vid,
                                                    turn_id=sim_turn, source=SIM_SOURCE)
                runtime.executor.grant_follow_authorization(auth)
        if body.cmd in ("move", "turn", "turn_around", "escape_stuck", "climb_reverse"):
            runtime._last_explicit_drive_ts = time.monotonic()
        plan = DroidPlan(
            transcript=f"[Deck] {body.cmd}",
            mood=body.beep_style or "affirmative",
            beep_style=body.beep_style or ("excited" if body.cmd in ("flip", "jump", "dance") else "affirmative"),
            expression="music_pulse" if body.cmd in ("flip", "dance") else "happy",
            subtitle=body.subtitle or body.cmd.replace("_", " ").title(),
            actions=[DroidAction(cmd=body.cmd, args=body.args)],
            route="deck",
        )
        res = await runtime.executor.execute_plan(plan, turn_id=sim_turn)
        return {"ok": True, "result": res, "plan": plan.to_dict()}

    @app.post("/api/stop")
    async def api_stop() -> dict[str, Any]:
        runtime.invalidate_pending_utterances()
        runtime.npc.goals.cancel_all("UI stop")
        return await runtime.executor.preempt_stop(estop=False, beep=True)

    @app.post("/api/estop")
    async def api_estop() -> dict[str, Any]:
        runtime.invalidate_pending_utterances()
        runtime.npc.goals.cancel_all("UI estop")
        return await runtime.executor.preempt_stop(estop=True, beep=True)

    @app.post("/api/beep")
    async def api_beep(body: BeepBody) -> dict[str, Any]:
        utt = await runtime.executor.emit_beep(body.style, subtitle=body.subtitle)
        return {
            "ok": True,
            "style": utt.style,
            "duration_s": utt.duration_s,
            "synth_ms": utt.synth_ms,
        }

    @app.post("/api/mic/robot")
    async def api_robot_mic(body: MicToggleBody) -> dict[str, Any]:
        runtime._user_mic_muted = not bool(body.enabled)
        res = await runtime.link.set_robot_mic_listening(body.enabled)
        if body.enabled and res.get("ok"):
            await runtime.executor.emit_beep("listening", subtitle="Robot ears active!", expression="cool")
        return res

    @app.get("/api/places")
    async def api_places() -> dict[str, Any]:
        return {"places": runtime.executor.places}

    @app.post("/api/places")
    async def api_save_place(body: PlaceBody) -> dict[str, Any]:
        res = runtime.executor.save_current_place(body.name)
        await runtime._broadcast_json({"type": "places_updated", "places": runtime.executor.places})
        return res

    @app.delete("/api/places/{name}")
    async def api_delete_place(name: str) -> dict[str, Any]:
        ok = runtime.executor.delete_place(name)
        await runtime._broadcast_json({"type": "places_updated", "places": runtime.executor.places})
        return {"ok": ok, "places": runtime.executor.places}

    @app.post("/api/settings")
    async def api_settings(body: SettingsBody) -> dict[str, Any]:
        if body.engine in ("hybrid", "reflex"):
            runtime.config.engine = body.engine
        if body.stt_provider in ("local_lan", "auto", "openai", "groq_v3", "groq_turbo", "local_parakeet", "local_whisper"):
            runtime.config.stt_provider = body.stt_provider
        if body.audio_cleanup_enabled is not None:
            runtime.config.audio_cleanup_enabled = body.audio_cleanup_enabled
        if body.droid_persona in ("astromech", "bd1", "chopper"):
            runtime.config.droid_persona = body.droid_persona
        if body.speaker_output in ("robot", "browser", "both"):
            runtime.config.speaker_output = body.speaker_output
        if body.beep_volume is not None:
            runtime.config.beep_volume = body.beep_volume
        if body.auto_eye_brightness is not None:
            await runtime.eye_lighting.set_auto(body.auto_eye_brightness)
        if body.eye_brightness is not None:
            await runtime.eye_lighting.set_manual_brightness(
                body.eye_brightness, disable_auto=(body.auto_eye_brightness is not True)
            )
        if body.wake_word_enabled is not None:
            runtime.config.wake_word_enabled = body.wake_word_enabled
        if body.idle_life_enabled is not None:
            runtime.config.idle_life_enabled = body.idle_life_enabled
        if body.auto_hunt is not None:
            runtime.config.auto_hunt = body.auto_hunt
        if body.auto_enable_robot_mic is not None:
            runtime.config.auto_enable_robot_mic = body.auto_enable_robot_mic
        if body.allow_blind_plaintext_motion is not None:
            runtime.config.allow_blind_plaintext_motion = body.allow_blind_plaintext_motion
            runtime.executor.allow_blind_plaintext_motion = body.allow_blind_plaintext_motion
        if body.visual_obstacle_guard is not None:
            runtime.config.visual_obstacle_guard = body.visual_obstacle_guard
        if body.carpet_climb_assist is not None:
            runtime.config.carpet_climb_assist = body.carpet_climb_assist
        if body.auto_patrol_enabled is not None:
            runtime.config.auto_patrol_enabled = body.auto_patrol_enabled
            runtime.patrol.auto_patrol_enabled = body.auto_patrol_enabled
        if body.vad_threshold_rms is not None:
            runtime.config.vad_threshold_rms = body.vad_threshold_rms
            runtime.robot_vad.threshold_rms = body.vad_threshold_rms
            for v in runtime._browser_vads.values():
                v.threshold_rms = body.vad_threshold_rms
        if body.vad_end_silence_ms is not None:
            runtime.config.vad_end_silence_ms = body.vad_end_silence_ms
            runtime.robot_vad.end_silence_ms = body.vad_end_silence_ms
            for v in runtime._browser_vads.values():
                v.end_silence_ms = body.vad_end_silence_ms
        summary = runtime.config.public_summary()
        eye_st = runtime.eye_lighting.status()
        await runtime._broadcast_json({"type": "settings_updated", "settings": summary, "eye_lighting": eye_st})
        return {"ok": True, "settings": summary, "eye_lighting": eye_st}

    @app.post("/api/provision-wifi")
    async def api_provision_wifi(body: ProvisionWifiBody) -> dict[str, Any]:
        try:
            res = await runtime.link.provision_home_wifi(body.ssid, body.password)
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/capabilities")
    async def api_capabilities() -> dict[str, Any]:
        return await asyncio.to_thread(host_wifi_capabilities)

    @app.post("/api/scanner/take-control")
    async def api_scanner_take_control() -> dict[str, Any]:
        runtime._user_disconnected = False
        await runtime.executor.preempt_stop(estop=False, beep=False)
        res = await runtime.link.take_control_from_scanner()
        if res.get("ok") and runtime.link.is_physical:
            await runtime._on_physical_connected()
        return res

    @app.post("/api/calibrate/yaw")
    async def api_calibrate_yaw() -> dict[str, Any]:
        return await runtime.executor.calibrate_yaw()

    @app.get("/api/ble/scan")
    async def api_ble_scan() -> dict[str, Any]:
        devices = await scan_ble_robots(timeout=4.0, simulator=runtime.link.simulator, mock_only=runtime.link.simulator_only)
        return {"ok": True, "devices": devices}

    @app.post("/api/ble/pair-wifi")
    async def api_ble_pair_wifi(body: BlePairWifiBody) -> dict[str, Any]:
        async def _on_stage(stage: str, detail: str = "", error: Any = None) -> None:
            await runtime._broadcast_json(
                {
                    "type": "onboarding_stage",
                    "stage": stage,
                    "detail": detail,
                    "error": str(error) if error else "",
                    "onboarding": runtime.link.onboarding.status(),
                }
            )

        try:
            res = await runtime.link.pair_ble_and_provision_wifi(
                ssid=body.ssid,
                password=body.password,
                ble_address=body.ble_address,
                use_simulator_ble=body.use_simulator_ble,
                wait_for_button_sec=body.wait_for_button_sec,
                on_stage=_on_stage,
            )
            if res.get("connected") and runtime.link.is_physical:
                await runtime._on_physical_connected()
            return res
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.websocket("/ws/droid")
    async def ws_droid(ws: WebSocket) -> None:
        if runtime.config.api_token and not _token_authorized(
            ws.headers.get("authorization", ""),
            ws.query_params.get("token", ""),
            ws.cookies.get("beni_token", ""),
        ):
            await ws.close(code=4401)
            return
        await ws.accept()
        runtime._ws_clients.add(ws)
        ws_id = id(ws)
        vad = StreamingVad(
            sample_rate=runtime.config.vad_sample_rate,
            threshold_rms=runtime.config.vad_threshold_rms,
            min_speech_ms=runtime.config.vad_min_speech_ms,
            end_silence_ms=runtime.config.vad_end_silence_ms,
            max_utterance_ms=runtime.config.vad_max_utterance_ms,
            pre_roll_ms=runtime.config.vad_pre_roll_ms,
            echo_guard_tail_ms=runtime.config.echo_guard_tail_ms,
        )
        with runtime._audio_lock:
            runtime._browser_vads[ws_id] = vad
        ptt_active = False
        ptt_buf = bytearray()

        try:
            await ws.send_text(json.dumps({"type": "hello", **runtime.snapshot_state()}))
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = msg["bytes"]
                    if ptt_active:
                        ptt_buf.extend(pcm)
                        continue
                    evt = vad.feed(pcm, input_rate=16_000)
                    if evt.speech_started:
                        await runtime._on_speech_started("browser_mic")
                    if evt.utterance_wav is not None:
                        runtime._spawn(
                            runtime.process_audio_utterance(
                                evt.utterance_wav,
                                source="browser_mic",
                                utterance_ms=evt.utterance_ms,
                                enforce_wake_word=True,
                            ),
                            "browser-utterance",
                        )
                elif msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        continue
                    mtype = data.get("type", "")
                    if mtype == "ptt_start":
                        ptt_active = True
                        ptt_buf.clear()
                        vad.reset_utterance()
                        await runtime._on_speech_started("ptt")
                    elif mtype == "ptt_end":
                        ptt_active = False
                        if len(ptt_buf) >= 3200:  # >= 100 ms of 16 kHz PCM16
                            from beni_droid.vad import pcm16_to_wav

                            wav = pcm16_to_wav(bytes(ptt_buf), 16_000)
                            ms = int(round((len(ptt_buf) / 2.0 / 16_000) * 1000))
                            ptt_buf.clear()
                            runtime._spawn(
                                runtime.process_audio_utterance(
                                    wav, source="ptt", utterance_ms=ms, enforce_wake_word=False
                                ),
                                "ptt-utterance",
                            )
                        else:
                            ptt_buf.clear()
                    elif mtype == "text_command":
                        text = str(data.get("text", "")).strip()
                        if text:
                            runtime._spawn(
                                runtime.process_text_command(text, source="text", enforce_wake_word=False),
                                "text-cmd",
                            )
                    elif mtype == "drive_axes":
                        if runtime.link.connected and runtime.link.client is not None:
                            if runtime.executor._check_live_tilt(runtime.link.client):
                                continue
                            if runtime.executor.busy:
                                await runtime.executor.preempt_stop(estop=False, beep=False)
                            lx_in = max(-1.0, min(1.0, float(data.get("lx", 0.0))))
                            ly_in = max(-1.0, min(1.0, float(data.get("ly", 0.0))))
                            rx_in = max(-1.0, min(1.0, float(data.get("rx", 0.0))))
                            yaw_in = rx_in if abs(rx_in) > 0.01 else lx_in
                            h = data.get("height")
                            explicit = h is not None  # the operator's height; the climb assist is a temporary floor
                            if h is None and ly_in < -0.15 and runtime.config.carpet_climb_assist:
                                h = 0.78
                            h_eff = max(0.05, min(0.98, float(h))) if h is not None else DEFAULT_BODY_HEIGHT
                            runtime.executor.manual_drive(
                                ly=ly_in,
                                turn=yaw_in * runtime.executor.yaw_sign,
                                height=h_eff if h is not None else None,
                                persist=explicit,
                                floor=h is not None and not explicit,
                            )
                            runtime._manual_drive_active = True
                            runtime._manual_drive_ts = time.monotonic()
                            runtime._manual_drive_cmd = (ly_in, yaw_in, h_eff)
                    elif mtype == "drive_stop":
                        runtime._manual_drive_active = False
                        runtime._manual_drive_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
                        runtime.executor.active_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
                        runtime.executor.manual_release()  # MotionCore restores the operator height (default when none)
                    elif mtype == "stop":
                        runtime.invalidate_pending_utterances()
                        runtime.npc.goals.cancel_all("WS stop")
                        await runtime.executor.preempt_stop(estop=False, beep=True)
                    elif mtype == "estop":
                        runtime.invalidate_pending_utterances()
                        runtime.npc.goals.cancel_all("WS estop")
                        await runtime.executor.preempt_stop(estop=True, beep=True)
        except WebSocketDisconnect:
            pass
        finally:
            runtime._ws_clients.discard(ws)
            if runtime._manual_drive_active:
                runtime._manual_drive_active = False
                runtime._manual_drive_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
                runtime.executor.active_cmd = (0.0, 0.0, DEFAULT_BODY_HEIGHT)
                with contextlib.suppress(Exception):
                    runtime.executor.manual_release()
            with runtime._audio_lock:
                runtime._browser_vads.pop(ws_id, None)

    from beni_droid.trackpad import register_trackpad_routes

    register_trackpad_routes(app, runtime)

    return app
