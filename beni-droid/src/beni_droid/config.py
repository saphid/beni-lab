"""Configuration and credential discovery for Beni Droid."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ENV_FILES = (
    Path.cwd() / ".env",
    Path.home() / ".hermes" / ".env",
    Path.home() / ".env",
)


def _load_dotenv_keys() -> dict[str, str]:
    """Read key=value pairs from existing dotenv files without overriding live env vars."""
    loaded: dict[str, str] = {}
    for path in DEFAULT_ENV_FILES:
        if not path.is_file():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and k not in loaded:
                    loaded[k] = v
        except OSError:
            continue
    return loaded


def get_secret(name: str, fallback_map: dict[str, str] | None = None) -> str:
    """Return environment variable value, falling back to dotenv files if unset."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    src = fallback_map if fallback_map is not None else _load_dotenv_keys()
    return src.get(name, "").strip()


def _env_speed_cap(name: str, default: float) -> float:
    """A MotionCore speed cap (m/s) from the environment. Unset, unparsable, non-finite or negative values use
    `default`; values are never raised above it, so the environment can only make Beni slower (e.g. a crawl-speed
    first bench session), never faster than the product decision."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    if not math.isfinite(v) or v < 0.0:
        return default
    return min(v, default)


@dataclass
class DroidConfig:
    """Runtime settings for the Beni Droid voice & control server."""

    # Server
    host: str = "0.0.0.0"
    port: int = 8485
    api_token: str = ""  # Optional BENI_API_TOKEN; when set, /api/* & /ws/* require Bearer token or ?token=
    start_simulator: bool = False
    # Hard sim-only mode: never probe for or connect to the physical robot (dev boot, smoke tests).
    simulator_only: bool = False
    robot_host: str = ""
    auto_hunt: bool = True
    auto_enable_robot_mic: bool = True
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2] / "data")

    # AI engines
    engine: str = "hybrid"  # "hybrid" (reflex + optional cloud LLM planner) | "reflex" (offline <1ms)
    allow_cloud_llm_fallback: bool = False  # Explicit opt-in only — never silently call Groq/OpenAI LLMs!
    groq_api_key: str = ""
    groq_stt_model: str = "whisper-large-v3"
    groq_llm_model: str = "qwen/qwen3.8-27b"
    openai_api_key: str = ""
    openai_stt_model: str = "gpt-transcribe"
    openai_vision_model: str = "gpt-5.4-mini"
    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-2.5-flash"
    stt_provider: str = "local_lan"  # "local_lan" (local MLX Parakeet ~95ms, then any fallback URLs; zero cloud STT!)
    # Local model servers (`BENI_LOCAL_*_URLS`, comma-separated, tried in order). Default: this host
    # (`beni_droid.local_stt_server` on :8486/:8487, `beni_droid.local_vloc_server` on :8488).
    local_stt_urls: tuple[str, ...] = ("http://127.0.0.1:8486",)
    local_stt_model: str = "parakeet"
    prefer_local_vlm: bool = False  # Enabled in from_env(); False in bare DroidConfig() unit tests
    allow_cloud_vlm_fallback: bool = False  # Explicit opt-in only — never silently burn OpenAI vision credits!
    local_vlm_urls: tuple[str, ...] = ("http://127.0.0.1:8487",)
    prefer_local_vloc: bool = False  # Enabled in from_env(); 6-DoF DINOv2+DISK+LightGlue+PnP VLoc server (:8488)
    local_vloc_urls: tuple[str, ...] = ("http://127.0.0.1:8488",)
    # System-2 asynchronous spatial understanding & stuck recovery (Gemini 4 Neon · low via Model Hub)
    # Enabled in from_env() when BENI_SYSTEM2_API_BASE and CLIPROXY_API_KEY / BENI_SYSTEM2_API_KEY are both set
    system2_enabled: bool = False
    system2_api_base: str = ""  # OpenAI-compatible endpoint (BENI_SYSTEM2_API_BASE); empty = System-2 off
    system2_api_key: str = ""
    system2_model: str = "gemini-4-neon-xhigh"
    system2_reasoning_effort: str = "low"
    system2_min_yaw_delta_deg: float = 45.0
    system2_min_pos_delta_m: float = 0.75
    system2_min_interval_s: float = 40.0
    # Shared Gemini weekly quota guard (~430 Neon calls/week total on the provider account; see system2_budget.py)
    system2_max_calls_per_hour: int = 10
    system2_max_calls_per_day: int = 32
    system2_max_tokens_per_week: int = 1_500_000
    system2_background_share: float = 0.6
    audio_cleanup_enabled: bool = False
    skip_startup_warmup: bool = False  # Set True in tests so TestClient exits instantaneously without background threads!

    # Voice & personality
    droid_persona: str = "astromech"
    speaker_output: str = "both"
    beep_volume: float = 0.30
    wake_word_enabled: bool = True
    wake_word_free_ddsd: bool = False  # Enabled in from_env(); multimodal wake-word-free DDSD for young children & family!
    wake_words: tuple[str, ...] = (
        "beni",
        "benny",
        "benni",
        "bennie",
        "bemi",
        "benin",
        "droid",
        "hey beni",
        "hey benny",
        "r2",
        "bb8",
    )
    active_conversation_window_s: float = 10.0
    wake_listen_window_s: float = 14.0
    idle_life_enabled: bool = True

    # Eye LED lighting & 6-DoF auto-patrol
    eye_brightness: float = 0.50
    auto_eye_brightness: bool = True
    auto_patrol_enabled: bool = False

    # VAD tuning (balanced real-room robotics defaults — 620 ms silence prevents mid-sentence cuts!)
    vad_sample_rate: int = 16000
    vad_threshold_rms: float = 0.026
    vad_min_speech_ms: int = 260
    vad_end_silence_ms: int = 620
    vad_max_utterance_ms: int = 5000
    vad_pre_roll_ms: int = 420
    echo_guard_tail_ms: int = 260

    # Motion safety & rug tuning
    obstacle_stop_cm: int = 38
    default_move_speed: float = 0.58
    default_turn_speed: float = 0.85
    allow_blind_plaintext_motion: bool = False
    visual_obstacle_guard: bool = True
    carpet_climb_assist: bool = True
    # MotionCore situational speed cap: clear path vs anyone detected within motion_people_near_m (unknown distance counts).
    motion_speed_cap_clear_mps: float = 0.60
    motion_speed_cap_people_mps: float = 0.30
    motion_people_near_m: float = 2.0
    # Per-tick navigation flight log (`data_dir/nav_logs/nav_<ts>.jsonl`): always on for the physical
    # robot; opt-in for the simulator so tests don't litter data dirs.
    flight_log_sim: bool = False
    # Stage-2 follow-me (MotionCore leased targets) on the PHYSICAL robot: off until its supervised hardware check
    # (BENI_FOLLOW_PHYSICAL=1). The simulator always runs it.
    follow_physical_enabled: bool = False

    def apply_offline_profile(self) -> DroidConfig:
        """Self-contained simulator profile: no robot, no LAN model hosts, no System-2/cloud calls."""
        self.start_simulator = True
        self.simulator_only = True
        self.auto_hunt = False
        self.robot_host = ""
        self.system2_enabled = False
        self.allow_cloud_llm_fallback = False
        self.allow_cloud_vlm_fallback = False
        self.prefer_local_vlm = False
        self.prefer_local_vloc = False
        self.stt_provider = "local_lan"  # with no URLs: a no-op that never reaches the network
        self.local_stt_urls = ()
        self.local_vlm_urls = ()
        self.local_vloc_urls = ()
        self.groq_api_key = ""
        self.openai_api_key = ""
        self.gemini_api_key = ""
        self.system2_api_key = ""
        self.flight_log_sim = True
        return self

    @classmethod
    def from_env(cls, **overrides: object) -> DroidConfig:
        dots = _load_dotenv_keys()
        cfg = cls(
            api_token=get_secret("BENI_API_TOKEN", dots),
            engine=os.environ.get("BENI_ENGINE", "hybrid"),
            allow_cloud_llm_fallback=os.environ.get("BENI_ALLOW_CLOUD_LLM_FALLBACK", "0").lower() in ("1", "true", "yes"),
            groq_api_key=get_secret("GROQ_API_KEY", dots),
            openai_api_key=get_secret("OPENAI_API_KEY", dots),
            gemini_api_key=get_secret("GEMINI_API_KEY", dots) or get_secret("GOOGLE_API_KEY", dots),
            groq_stt_model=os.environ.get("BENI_GROQ_STT_MODEL", "whisper-large-v3"),
            groq_llm_model=os.environ.get("BENI_GROQ_LLM_MODEL", "qwen/qwen3.8-27b"),
            openai_stt_model=os.environ.get("BENI_OPENAI_STT_MODEL", "gpt-transcribe"),
            openai_vision_model=os.environ.get("BENI_OPENAI_VISION_MODEL", "gpt-5.4-mini"),
            gemini_vision_model=os.environ.get("BENI_GEMINI_VISION_MODEL", "gemini-2.5-flash"),
            stt_provider=os.environ.get("BENI_STT_PROVIDER", "local_lan"),
            local_stt_urls=tuple(
                u.strip().rstrip("/")
                for u in os.environ.get(
                    "BENI_LOCAL_STT_URLS",
                    "http://127.0.0.1:8486",
                ).split(",")
                if u.strip()
            ),
            local_stt_model=os.environ.get("BENI_LOCAL_STT_MODEL", "parakeet"),
            prefer_local_vlm=os.environ.get("BENI_PREFER_LOCAL_VLM", "1").lower() not in ("0", "false", "no"),
            allow_cloud_vlm_fallback=os.environ.get("BENI_ALLOW_CLOUD_VLM_FALLBACK", "0").lower() in ("1", "true", "yes"),
            local_vlm_urls=tuple(
                u.strip().rstrip("/")
                for u in os.environ.get(
                    "BENI_LOCAL_VLM_URLS",
                    "http://127.0.0.1:8487",
                ).split(",")
                if u.strip()
            ),
            prefer_local_vloc=os.environ.get("BENI_PREFER_LOCAL_VLOC", "1").lower() not in ("0", "false", "no"),
            local_vloc_urls=tuple(
                u.strip().rstrip("/")
                for u in os.environ.get(
                    "BENI_LOCAL_VLOC_URLS",
                    "http://127.0.0.1:8488",
                ).split(",")
                if u.strip()
            ),
            system2_api_key=get_secret("BENI_SYSTEM2_API_KEY", dots) or get_secret("CLIPROXY_API_KEY", dots),
            system2_api_base=os.environ.get("BENI_SYSTEM2_API_BASE", "").strip().rstrip("/"),
            system2_model=os.environ.get("BENI_SYSTEM2_MODEL", "gemini-4-neon-xhigh"),
            system2_reasoning_effort=os.environ.get("BENI_SYSTEM2_REASONING_EFFORT", "low"),
            system2_min_yaw_delta_deg=float(os.environ.get("BENI_SYSTEM2_MIN_YAW_DELTA_DEG", "45.0")),
            system2_min_pos_delta_m=float(os.environ.get("BENI_SYSTEM2_MIN_POS_DELTA_M", "0.75")),
            system2_min_interval_s=float(os.environ.get("BENI_SYSTEM2_MIN_INTERVAL_S", "40.0")),
            system2_max_calls_per_hour=int(os.environ.get("BENI_SYSTEM2_MAX_CALLS_PER_HOUR", "10")),
            system2_max_calls_per_day=int(os.environ.get("BENI_SYSTEM2_MAX_CALLS_PER_DAY", "32")),
            system2_max_tokens_per_week=int(os.environ.get("BENI_SYSTEM2_MAX_TOKENS_PER_WEEK", "1500000")),
            system2_background_share=float(os.environ.get("BENI_SYSTEM2_BACKGROUND_SHARE", "0.6")),
            system2_enabled=(
                os.environ.get("BENI_SYSTEM2_ENABLED", "1").lower() not in ("0", "false", "no")
                and bool(os.environ.get("BENI_SYSTEM2_API_BASE", "").strip())
                and bool(get_secret("BENI_SYSTEM2_API_KEY", dots) or get_secret("CLIPROXY_API_KEY", dots))
            ),
            speaker_output=os.environ.get("BENI_SPEAKER_OUTPUT", "both"),
            wake_word_free_ddsd=os.environ.get("BENI_WAKE_WORD_FREE_DDSD", "1").lower() not in ("0", "false", "no"),
            auto_hunt=os.environ.get("BENI_AUTO_HUNT", "1").lower() not in ("0", "false", "no"),
            auto_patrol_enabled=os.environ.get("BENI_AUTO_PATROL", "1").lower() not in ("0", "false", "no"),
            flight_log_sim=os.environ.get("BENI_FLIGHT_LOG_SIM", "0").lower() in ("1", "true", "yes"),
            follow_physical_enabled=os.environ.get("BENI_FOLLOW_PHYSICAL", "0").lower() in ("1", "true", "yes"),
            motion_speed_cap_clear_mps=_env_speed_cap("BENI_MOTION_SPEED_CAP_CLEAR_MPS", 0.60),
            motion_speed_cap_people_mps=_env_speed_cap("BENI_MOTION_SPEED_CAP_PEOPLE_MPS", 0.30),
        )
        if os.environ.get("BENI_DATA_DIR", "").strip():
            cfg.data_dir = Path(os.environ["BENI_DATA_DIR"].strip()).expanduser()
        for k, v in overrides.items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        return cfg

    def public_summary(self) -> dict[str, object]:
        """Safe non-secret summary for the UI."""
        return {
            "engine": self.engine,
            "api_token_required": bool(self.api_token),
            "allow_cloud_llm_fallback": self.allow_cloud_llm_fallback,
            "groq_configured": bool(self.groq_api_key),
            "groq_stt_model": self.groq_stt_model,
            "groq_llm_model": self.groq_llm_model,
            "openai_configured": bool(self.openai_api_key),
            "openai_stt_model": self.openai_stt_model,
            "gemini_configured": bool(self.gemini_api_key),
            "gemini_vision_model": self.gemini_vision_model,
            "stt_provider": self.stt_provider,
            "local_stt_urls": list(self.local_stt_urls),
            "local_stt_model": self.local_stt_model,
            "prefer_local_vlm": self.prefer_local_vlm,
            "allow_cloud_vlm_fallback": self.allow_cloud_vlm_fallback,
            "local_vlm_urls": list(self.local_vlm_urls),
            "prefer_local_vloc": self.prefer_local_vloc,
            "local_vloc_urls": list(self.local_vloc_urls),
            "system2_enabled": self.system2_enabled,
            "system2_model": self.system2_model,
            "system2_reasoning_effort": self.system2_reasoning_effort,
            "system2_min_yaw_delta_deg": self.system2_min_yaw_delta_deg,
            "system2_min_pos_delta_m": self.system2_min_pos_delta_m,
            "system2_min_interval_s": self.system2_min_interval_s,
            "system2_max_calls_per_hour": self.system2_max_calls_per_hour,
            "system2_max_calls_per_day": self.system2_max_calls_per_day,
            "system2_max_tokens_per_week": self.system2_max_tokens_per_week,
            "system2_background_share": self.system2_background_share,
            "audio_cleanup_enabled": self.audio_cleanup_enabled,
            "droid_persona": self.droid_persona,
            "speaker_output": self.speaker_output,
            "beep_volume": self.beep_volume,
            "wake_word_enabled": self.wake_word_enabled,
            "wake_word_free_ddsd": self.wake_word_free_ddsd,
            "active_conversation_window_s": self.active_conversation_window_s,
            "idle_life_enabled": self.idle_life_enabled,
            "eye_brightness": self.eye_brightness,
            "auto_eye_brightness": self.auto_eye_brightness,
            "auto_patrol_enabled": self.auto_patrol_enabled,
            "auto_hunt": self.auto_hunt,
            "simulator_only": self.simulator_only,
            "auto_enable_robot_mic": self.auto_enable_robot_mic,
            "allow_blind_plaintext_motion": self.allow_blind_plaintext_motion,
            "visual_obstacle_guard": self.visual_obstacle_guard,
            "carpet_climb_assist": self.carpet_climb_assist,
            "vad_threshold_rms": self.vad_threshold_rms,
            "vad_end_silence_ms": self.vad_end_silence_ms,
            "obstacle_stop_cm": self.obstacle_stop_cm,
        }
