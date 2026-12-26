"""Stage-0 measurement tooling: gear probe frames, in-service guarded execution, and the offline analyzer."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import JoystickState, PostureCmd, RobotPostureState, SpeedGear

from beni_droid.config import DroidConfig
from beni_droid.plant_id import (
    HARD_MAX_SPEED_MPS,
    Jog,
    ListRecorder,
    PlantLimits,
    analyze_run,
    apply_gear_field,
    default_schedule,
    gear_probe_dry_frames,
    gear_probe_plan,
    read_gear_bits,
    run_gear_probe,
    run_sysid,
    validate_limits,
)
from beni_droid.motion_core import set_ambient_lease
from beni_droid.plant_service import PlantGuard, PlantWriter

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
QUIET = {"log": lambda _m: None}


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- gear frames -----------------------------------------------------------------------------------------------


def test_gear_fields_land_on_the_intended_bits() -> None:
    for field, other in (("bits54_55", "bits56_57"), ("bits56_57", "bits54_55")):
        for v in (0, 1, 2):
            js = JoystickState()
            apply_gear_field(js, field, v)
            bits = read_gear_bits(js.pack_wire())
            assert bits[field] == v
            assert bits[other] == read_gear_bits(JoystickState().pack_wire())[other]
    with pytest.raises(ValueError):
        apply_gear_field(JoystickState(), "bits54_55", 3)
    with pytest.raises(ValueError):
        apply_gear_field(JoystickState(), "bits60", 1)


def test_gear_probe_dry_frames_are_exact_and_neutral() -> None:
    frames = gear_probe_dry_frames()
    assert [(f["field"], f["value"]) for f in frames] == [(s.field, s.value) for s in gear_probe_plan(include_posture_transitions=True)]
    # Default nebi neutral word is 0x0102_0FBE_FA1F_43E8 (wire gear 1); bits56_57=1 must equal it.
    assert frames[1]["hex"] == "0x01020FBEFA1F43E8"
    assert frames[0]["hex"] == "0x00020FBEFA1F43E8"
    assert frames[5]["hex"] == "0x01820FBEFA1F43E8"  # bits54_55=2 (nebi PostureCmd.FOLD) with default gear
    for f in frames:
        assert f["sticks"] == {"ly": 0.0, "lx": 0.0, "rx": 0.0, "ry": 0.0}
        assert f["stand_up_fold_bit59"] == 0


# --- guarded execution on a real DroidExecutor with a fake robot -------------------------------------------------


class FakeTel:
    """Telemetry whose /status/robot/status timestamp stays fresh unless frozen."""

    def __init__(self, **over: Any) -> None:
        self.robot_state = int(RobotPostureState.BALANCING)
        self.pitch_deg = self.roll_deg = 0.0
        self.velocity_mps = 0.0
        self.session_odom_m = 0.0
        self.sport_mode = 2
        self.charging = False
        self.battery_soc = 80
        self.targets: list[Any] = []
        self.pos_x_m = self.pos_y_m = self.yaw_deg = 0.0
        self.frozen_at: float | None = None
        self.battery_at: float | None = None  # None = fresh report now; set to a past time for stale
        self.no_battery_report = False
        self.__dict__.update(over)

    @property
    def robot_state_ts(self) -> float:
        return self.frozen_at if self.frozen_at is not None else time.monotonic()

    @property
    def topic_ts(self) -> dict[str, float]:
        if self.no_battery_report:
            return {}
        return {"/status/pmu/osd_status": self.battery_at if self.battery_at is not None else time.monotonic()}


class FakeMotion:
    def __init__(self, tel: FakeTel, *, gain: float = 0.01, on_set: Any = None) -> None:
        self.tel = tel
        self.joystick = JoystickState()
        self.gain = gain
        self.on_set = on_set
        self.writes: list[dict[str, float]] = []
        self.stands = 0
        self._get_telemetry = lambda: tel  # like nebi's MotionController (enables the single-frame stand path)

    def set_axes(self, **kw: float) -> int:
        for k, v in kw.items():
            setattr(self.joystick, k, v)
        self.writes.append(dict(kw))
        self.tel.session_odom_m += abs(kw.get("ly", 0.0)) * self.gain
        if self.on_set is not None:
            self.on_set(self, kw)
        return len(self.writes)

    async def stand(self) -> int:
        self.stands += 1
        return 1

    def moving_writes(self) -> list[dict[str, float]]:
        """Writes with a nonzero axis. Body height is not motion: MotionCore puts its height (16/31 on a fresh
        connection) on the first frame of every connection."""
        return [w for w in self.writes if any(abs(v) > 1e-9 for k, v in w.items() if k != "height")]


def _wm(**over: Any) -> SimpleNamespace:
    wm = SimpleNamespace(ekf=SimpleNamespace(initialized=True), room_type="living room", pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0)
    wm.__dict__.update(over)
    return wm


def _own_bits(core: Any, conn_gen: int = 1) -> None:
    """Like robot_link on a physical connect: MotionCore's own gear/nav bits (bits 54-55 STANDARD, nav flag 1), which
    every physical plant frame carries and without which a physical plant lease is refused."""
    assert core.set_gear("standard", conn_gen=conn_gen) is not None and core.set_nav_flag(1, conn_gen=conn_gen) is not None


def _rig(tmp_path: Path, *, gain: float = 0.01, on_set: Any = None, geofence: Any = None, world_model: Any = None,
         busy_fn: Any = None, physical: bool = True, nebi_joystick: dict[str, float] | None = None,
         **tel_over: Any) -> tuple[Any, Any, PlantGuard]:
    from beni_droid.actions import DroidExecutor

    tel = FakeTel(**tel_over)
    client = SimpleNamespace(telemetry=tel, motion=FakeMotion(tel, gain=gain, on_set=on_set), host="fake")
    for k, v in (nebi_joystick or {}).items():  # values nebi retains from before MotionCore's first write
        setattr(client.motion.joystick, k, v)
    link = SimpleNamespace(connected=True, is_physical=physical, direct_ucp_plaintext=False, client=client, get_latest_jpeg=lambda: None,
                           connection_gen=1, active_flow="lan_sta" if physical else "simulator")
    ex = DroidExecutor(link, DroidConfig(data_dir=tmp_path, visual_obstacle_guard=False))
    guard = PlantGuard(ex, link, client, stop_gen=ex._stop_gen, connection_gen=1, world_model=world_model or _wm(),
                       geofence_fn=geofence, busy_fn=busy_fn)
    if physical:
        _own_bits(ex.motion_core)
    # Like PlantController._take_lease: frames go through MotionCore's unshaped mode under an exclusive plant lease.
    lease = ex.motion_core.acquire("plant", bind_task=False, speed_cap_mps=LIMITS.max_speed_mps)
    ex.plant_writer = PlantWriter(ex.motion_core, lease)
    set_ambient_lease(lease)  # an exclusive motion launched from this test task inherits the plant lease

    def _busy() -> str:
        if not lease.valid:
            return f"motion lease lost ({lease.why_invalid})"
        return busy_fn() if busy_fn is not None else ""

    guard.busy_fn = _busy
    return ex, client, guard


LIMITS = PlantLimits(max_stick=1.0, max_speed_mps=0.6)
SHORT = [Jog("ly_step", ly=0.5, duration_s=0.4, settle_s=0.1), Jog("pivot_lx", lx=0.6, duration_s=0.3, settle_s=0.05)]


def _drop_neutrals_after_motion(client: Any) -> None:
    """Make every neutral frame report 'not delivered' (seq 0) once a nonzero frame has gone out."""
    orig = client.motion.set_axes
    moved = {"v": False}

    def set_axes(**kw: float) -> int:
        seq = orig(**kw)
        if any(abs(v) > 0 for k, v in kw.items() if k != "height"):
            moved["v"] = True
            return seq
        return 0 if moved["v"] else seq

    client.motion.set_axes = set_axes


def test_dropped_neutral_requires_motion_even_when_height_is_set() -> None:
    client = SimpleNamespace(motion=FakeMotion(FakeTel()))
    _drop_neutrals_after_motion(client)
    assert client.motion.set_axes(height=16 / 31) > 0
    assert client.motion.set_axes(ly=0.0) > 0
    assert client.motion.set_axes(ly=0.4) > 0
    assert client.motion.set_axes(ly=0.0, height=16 / 31) == 0


async def _sysid(ex: Any, client: Any, guard: PlantGuard, sched: list[Jog] = SHORT, limits: PlantLimits = LIMITS,
                 *, drop_neutral_after_motion: bool = False) -> tuple[dict, ListRecorder]:
    if drop_neutral_after_motion:
        _drop_neutrals_after_motion(client)
    rec = ListRecorder()
    res = await run_sysid(ex.plant_writer, client, guard, sched, rec, limits=limits, tick_hz=50, **QUIET)
    return res, rec


def _ends_neutral(client: Any) -> bool:
    last = client.motion.writes[-1]
    return last == {"ly": 0.0, "lx": 0.0, "rx": 0.0, "ry": 0.0, "roll": 0.0}


@pytest.mark.asyncio
async def test_sysid_writes_only_through_motion_core_unshaped_mode_and_ends_neutral(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path)
    res, rec = await _sysid(ex, client, guard)
    assert res["ok"], res
    assert _ends_neutral(client)
    assert ex.last_sent_axes["delivered"] is True
    samples = [r for r in rec.lines if r["type"] == "sample" and r["phase"] == "jog"]
    assert samples and all(s["sent"]["delivered"] is True and s["tel_age_s"] is not None for s in samples)
    # Raw (unshaped) axes: lx pivot really went out on lx, ly unchanged by rug shaping.
    assert any(w["lx"] == 0.6 for w in client.motion.writes) and any(w["ly"] == 0.5 for w in client.motion.writes)


@pytest.mark.asyncio
async def test_sysid_frozen_telemetry_latches_abort_and_neutralizes(tmp_path: Path) -> None:
    """R1: the sender stays writable but /status/robot/status stops updating."""
    def freeze(m: FakeMotion, _kw: Any) -> None:
        if len(m.writes) == 3 and m.tel.frozen_at is None:
            m.tel.frozen_at = time.monotonic()

    ex, client, guard = _rig(tmp_path, on_set=freeze)
    res, rec = await _sysid(ex, client, guard)
    assert not res["ok"] and "telemetry stale" in res["abort"]
    assert _ends_neutral(client)
    freeze_idx = 3
    later_moving = [w for w in client.motion.writes[freeze_idx:] if any(abs(v) > 1e-9 for v in w.values())]
    # At most the ticks inside the 0.3 s freshness window may still move; then neutral and nothing more.
    assert len(later_moving) <= int(0.3 * 50) + 1
    assert guard.latched == res["abort"] and guard() == res["abort"]  # latched
    assert rec.lines[-1]["type"] == "abort"


@pytest.mark.asyncio
async def test_sysid_never_starts_on_stale_telemetry(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path, frozen_at=time.monotonic() - 5.0)
    res, _ = await _sysid(ex, client, guard)
    assert res["abort"].startswith("preflight") and "stale" in res["abort"]
    assert client.motion.moving_writes() == []


@pytest.mark.asyncio
async def test_sysid_honours_operator_stop_generation_mid_jog(tmp_path: Path) -> None:
    holder: dict[str, Any] = {}

    def stop_after(m: FakeMotion, _kw: Any) -> None:
        if len(m.writes) == 4:
            holder["ex"].bump_stop_gen()

    ex, client, guard = _rig(tmp_path, on_set=stop_after)
    holder["ex"] = ex
    res, _ = await _sysid(ex, client, guard)
    assert "STOP" in res["abort"]
    assert _ends_neutral(client)
    assert len(client.motion.moving_writes()) <= 4


@pytest.mark.asyncio
async def test_sysid_preempt_stop_cancels_exclusive_motion_and_neutralizes(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path)
    rec = ListRecorder()
    long = [Jog("ly_step", ly=0.4, duration_s=5.0, settle_s=0.1)]

    async def _fn() -> dict:
        return await run_sysid(ex.plant_writer, client, guard, long, rec, limits=LIMITS, tick_hz=50, **QUIET)

    task = asyncio.create_task(ex.run_exclusive_motion("plant:sysid", _fn))
    await asyncio.sleep(0.3)
    await ex.preempt_stop(estop=False, beep=False)
    res = await asyncio.wait_for(task, 5.0)
    # STOP revokes the plant lease and waits for a confirmed neutral before cancelling the task, so the run either
    # sees the STOP itself (clean abort) or is cancelled; both end neutral with an abort record.
    assert res.get("cancelled") is True or "STOP" in str(res.get("abort")), res
    assert _ends_neutral(client)
    assert any(r["type"] == "abort" and ("cancelled" in r["reason"] or "STOP" in r["reason"]) for r in rec.lines)


@pytest.mark.asyncio
async def test_sysid_refuses_and_aborts_for_people(tmp_path: Path) -> None:
    near = SimpleNamespace(label="person", distance_m=0.9)
    ex, client, guard = _rig(tmp_path, targets=[near])
    res, _ = await _sysid(ex, client, guard)
    assert "person within" in res["abort"] and client.motion.moving_writes() == []

    unknown = SimpleNamespace(label="person", distance_m=0.0)  # no distance estimate counts as close
    ex, client, guard = _rig(tmp_path, targets=[unknown])
    assert "person within" in (await _sysid(ex, client, guard))[0]["abort"]

    far = SimpleNamespace(label="person", distance_m=2.5, cx=0.01)  # -44 deg: outside the cone (cx 0.0 = unknown bearing)
    pet = SimpleNamespace(label="pet", distance_m=0.5)

    def walk_in(m: FakeMotion, _kw: Any) -> None:
        if len(m.writes) == 5:
            m.tel.targets = [far, SimpleNamespace(label="person", distance_m=1.2, cx=0.01)]

    ex, client, guard = _rig(tmp_path, on_set=walk_in, targets=[far, pet])
    res, _ = await _sysid(ex, client, guard)
    assert "person within" in res["abort"] and _ends_neutral(client)


@pytest.mark.asyncio
async def test_sysid_geofence_blocks_ly_jogs_but_not_pivots(tmp_path: Path) -> None:
    calls: list[tuple[float, float]] = []

    def fence(x: float, y: float, _room: str) -> tuple[bool, str]:
        calls.append((x, y))
        return (False, "outside living room") if x > 0.2 else (True, "")

    ex, client, guard = _rig(tmp_path, geofence=fence)
    res, _ = await _sysid(ex, client, guard)
    assert "geofence" in res["abort"]
    assert client.motion.moving_writes() == []  # refused before the first forward write
    assert calls and calls[-1][0] == pytest.approx(0.35)

    ex, client, guard = _rig(tmp_path, geofence=fence)
    res, _ = await _sysid(ex, client, guard, [Jog("pivot_rx", rx=0.6, duration_s=0.2, settle_s=0.05)])
    assert res["ok"], res


@pytest.mark.asyncio
async def test_sysid_aborts_on_tilt_interlock(tmp_path: Path) -> None:
    def tilt(m: FakeMotion, _kw: Any) -> None:
        if len(m.writes) > 3:
            m.tel.pitch_deg = 30.0

    ex, client, guard = _rig(tmp_path, on_set=tilt)
    res, _ = await _sysid(ex, client, guard)
    assert "tilt/pickup" in res["abort"] and _ends_neutral(client)


def test_limits_reject_nonfinite_and_out_of_policy() -> None:
    assert validate_limits() == PlantLimits(1.0, 0.6)
    for stick, speed in ((math.nan, 0.5), (math.inf, 0.5), (0.0, 0.5), (-0.2, 0.5), (1.2, 0.5),
                         (0.8, math.nan), (0.8, math.inf), (0.8, 0.0), (0.8, -1.0), (0.8, HARD_MAX_SPEED_MPS + 0.01), ("x", 0.5)):
        with pytest.raises(ValueError):
            validate_limits(stick, speed)
    assert validate_limits(0.5, 1.0).max_speed_mps == 1.0


@pytest.mark.asyncio
async def test_schedule_beyond_stick_limit_is_refused_before_motion(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path)
    res, _ = await _sysid(ex, client, guard, [Jog("ly_step", ly=0.9, duration_s=0.2)], PlantLimits(0.5, 0.6))
    assert "exceed the stick limit" in res["abort"] and client.motion.moving_writes() == []
    assert all(j.peak_stick <= 0.5 for j in default_schedule(max_stick=0.5))


@pytest.mark.asyncio
async def test_overspeed_aborts_whole_run_from_first_ticks(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path, gain=0.2)  # 0.2 m per 20 ms tick ~ 10 m/s
    res, rec = await _sysid(ex, client, guard)
    assert "overspeed" in res["abort"]
    assert len(client.motion.moving_writes()) <= 2  # tripped on the first odometry change, no blind window
    assert not any(r["type"] == "jog_start" and r["jog"] == 1 for r in rec.lines)
    assert _ends_neutral(client)

    def fast(m: FakeMotion, kw: Any) -> None:
        if any(abs(v) > 0 for k, v in kw.items() if k != "height"):
            m.tel.velocity_mps = 1.2  # velocity beyond cap + noise band while commanded

    ex, client, guard = _rig(tmp_path, gain=0.0, on_set=fast)
    res, _ = await _sysid(ex, client, guard)
    assert "overspeed: velocity" in res["abort"] and len(client.motion.moving_writes()) == 1

    ex, client, guard = _rig(tmp_path, gain=0.004)  # 1 cm odometer quanta at a legal speed must not trip
    assert (await _sysid(ex, client, guard))[0]["ok"]


@pytest.mark.asyncio
async def test_sysid_preflight_refuses_charging_folded_low_battery(tmp_path: Path) -> None:
    for over in ({"charging": True}, {"robot_state": int(RobotPostureState.FOLDED)}, {"battery_soc": 12}):
        ex, client, guard = _rig(tmp_path, **over)
        res, _ = await _sysid(ex, client, guard)
        assert res["abort"].startswith("preflight") and client.motion.moving_writes() == []


@pytest.mark.asyncio
async def test_gear_probe_guarded_restores_fields_and_aborts_on_stale_telemetry(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path, physical=False)  # the gear probe is simulator-only
    res = await run_gear_probe(ex.plant_writer, client, guard, hold_s=0.1, **QUIET)
    assert res["ok"], res
    assert len(res["steps"]) == 4  # FOLD (bits54_55=2) and bits56_57=2 only with include_posture_transitions
    assert client.motion.stands == 0  # the stand() step was removed: it measured nothing and could pulse bit 59
    assert client.motion.moving_writes() == []  # sticks never move
    assert client.motion.joystick.posture == PostureCmd.HOLD and client.motion.joystick.speed_gear == SpeedGear.DEFAULT

    def freeze_after_first_step(m: FakeMotion, _kw: Any) -> None:
        if read_gear_bits(m.joystick.pack_wire())["bits56_57"] == 0 and m.tel.frozen_at is None:  # first gear step went out
            m.tel.frozen_at = time.monotonic() - 1.0

    ex, client, guard = _rig(tmp_path, on_set=freeze_after_first_step, physical=False)
    res = await run_gear_probe(ex.plant_writer, client, guard, hold_s=0.1, **QUIET)
    assert not res["ok"] and "telemetry stale" in res["abort"]
    assert len(res["steps"]) == 1  # no second gear write after the freeze
    # The restore frame gets the same tick checks as a gear field: on stale telemetry MotionCore drops it and says so.
    assert any("gear probe field dropped: telemetry" in c for c in (ex.motion_core.last_sent or {}).get("clamps") or [])


# --- the API: dry run, refusals, and end-to-end on the offline simulator ----------------------------------------


def _offline_app(tmp_path: Path) -> Any:
    from beni_droid.app import create_app

    cfg = DroidConfig(data_dir=tmp_path, engine="reflex", auto_enable_robot_mic=False, skip_startup_warmup=True)
    cfg.apply_offline_profile()
    return create_app(cfg)


def _wait_done(client: Any, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get("/api/plant/status").json()
        if not st["running"]:
            return st
        time.sleep(0.1)
    raise AssertionError("plant measurement did not finish")


def _wait_sim(client: Any) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if (client.get("/api/state").json().get("telemetry") or {}).get("connected"):
            return
        time.sleep(0.1)
    raise AssertionError("simulator not connected")


def _start(client: Any, path: str, body: dict) -> dict:
    """POST an execute request, retrying while the simulator's first battery report is still pending."""
    deadline = time.monotonic() + 10
    while True:
        r = client.post(path, json=body)
        if r.status_code == 200 or "battery report" not in r.text or time.monotonic() > deadline:
            assert r.status_code == 200, r.text
            return r.json()
        time.sleep(0.2)


def test_plant_api_dry_runs_and_refusals(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    with TestClient(_offline_app(tmp_path)) as c:
        _wait_sim(c)
        dry = c.post("/api/plant/sysid", json={"surface": "rug"}).json()
        assert dry["dry_run"] and len(dry["schedule"]) == 38 and dry["limits"] == {"max_stick": 1.0, "max_speed_mps": 0.6}
        assert c.post("/api/plant/gear_probe", json={}).json()["dry_run"] is True
        assert c.post("/api/plant/sysid", json={"surface": "rug", "execute": "yes"}).json()["dry_run"] is True  # only literal true
        r = c.post("/api/plant/sysid", json={"surface": "rug", "execute": True})
        assert r.status_code == 409 and "not physical" in r.text
        assert c.post("/api/plant/gear_probe", json={"execute": True}).status_code == 409
        assert c.post("/api/plant/sysid", json={"surface": "rug", "max_speed_mps": 1.5}).status_code == 400
        assert c.post("/api/plant/sysid", json={"surface": "rug", "max_stick": "nan"}).status_code == 400
        assert c.post("/api/plant/sysid", json={"surface": ""}).status_code == 400
        assert c.get("/api/plant/runs/..%2Fsecrets.json").status_code in (400, 404)
        assert c.get("/api/plant/status").json()["running"] is False


def test_plant_api_runs_gear_probe_and_sysid_on_offline_simulator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    import beni_droid.motion_core as mc
    import beni_droid.plant_service as ps

    app = _offline_app(tmp_path)
    with TestClient(app) as c:
        _wait_sim(c)
        assert _start(c, "/api/plant/gear_probe", {"execute": True, "allow_simulator": True, "hold_s": 0.2})["started"]
        st = _wait_done(c)
        res = st["result"]
        assert res["ok"] and res["verdict"] == "measured" and res["clamped_steps"] == [], res
        by = {(s["field"], s["value"]): s for s in res["steps"]}
        for v in (0, 1, 2):  # nebi's simulator models sport_mode = wire bits56_57 + 1; bits 54-55 do nothing
            assert by[("bits56_57", v)]["sport_mode"]["last"] == v + 1
            assert by[("bits54_55", v)]["sport_mode"]["last"] == res["baseline"]["sport_mode"]["last"]
            for f in ("bits56_57", "bits54_55"):  # the word on the wire carried exactly the requested bits
                step = by[(f, v)]
                assert step["sent"]["last"][f] == v and step["frames_clamped"] == 0 and step["frames_sent"] >= 1, step

        body = {"execute": True, "allow_simulator": True, "surface": "sim", "kinds": ["ly_step"], "max_stick": 0.3, "max_speed_mps": 1.0}
        # The simulator scene has a person ~2.5 m straight ahead: the forward travel-cone veto must fire for real.
        _start(c, "/api/plant/sysid", body)
        st = _wait_done(c)
        assert "forward travel cone" in str(st["result"].get("abort")), st["result"]
        # With the veto stubbed out, the same request measures the plant end to end.
        # (Both copies of the rule: PlantGuard's and MotionCore's own clamp, which applies to every producer.)
        monkeypatch.setattr(ps, "people_in_travel_cone", lambda *_a, **_k: "")
        monkeypatch.setattr(mc, "people_in_travel_cone", lambda *_a, **_k: "")
        # ...and the 0.3 m/s people cap: once jog 0 brings the person within 2 m it caps jog 1 (stick 0.30 -> 0.15),
        # which now (correctly) makes the run "inconclusive: clamped by MotionCore" instead of ok.
        core = app.state.runtime.executor.motion_core
        monkeypatch.setattr(core, "people_speed_cap_mps", core.speed_cap_mps)
        started = _start(c, "/api/plant/sysid", body)
        st = _wait_done(c)
        ends = [ln for ln in c.get(f"/api/plant/runs/{started['run_log']}").text.splitlines() if '"jog_end"' in ln]
        assert st["result"]["ok"], (st["result"], ends)
        assert st["table"]["stick_to_speed"][0]["ly"] == 0.3 and st["table"]["stick_to_speed"][0]["speed_mps"] > 0.05
        log = c.get(f"/api/plant/runs/{started['run_log']}")
        assert log.status_code == 200 and b'"type":"header"' in log.content


def test_plant_api_stop_aborts_running_sysid(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    app = _offline_app(tmp_path)
    with TestClient(app) as c:
        _wait_sim(c)
        _start(c, "/api/plant/sysid", {"execute": True, "allow_simulator": True, "surface": "sim",
                                      "kinds": ["pivot_rx"], "max_stick": 0.6, "max_speed_mps": 1.0})
        time.sleep(0.6)
        assert c.get("/api/plant/status").json()["running"] is True
        assert c.post("/api/stop").status_code == 200
        st = _wait_done(c, timeout=5.0)
        assert st["result"].get("cancelled") or "STOP" in str(st["result"].get("abort"))
        ex = app.state.runtime.executor
        assert ex.last_sent_axes["ly"] == 0.0 and ex.last_sent_axes["rx"] == 0.0


def test_cli_dry_runs_never_connect(capsys: pytest.CaptureFixture[str]) -> None:
    gp = _load_script("gear_probe")
    assert gp.main([]) == 0
    assert "DRY RUN" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        gp.main(["--execute"])  # no --url
    sy = _load_script("sysid")
    assert sy.main(["run", "--surface", "rug"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "38 jogs" in out
    for bad in (["--execute"], ["--max-stick", "1.5"], ["--max-speed-mps", "1.5"], ["--max-speed-mps", "nan"], ["--kinds", "bogus"]):
        with pytest.raises(SystemExit):
            sy.main(["run", "--surface", "rug", *bad])


# --- offline analyzer against a synthetic log with a known plant -----------------------------------------------

LATENCY_S = 0.30


def _true_speed(ly: float) -> float:
    m = abs(ly)
    return 0.0 if m <= 0.55 else 0.5 * (m - 0.55) / 0.45  # deadband 0.55, 0.5 m/s at full stick


def _true_turn(kind: str, stick: float) -> float:
    m = abs(stick)
    if kind.endswith("_lx"):
        rate = 0.0 if m <= 0.5 else 60.0 * (m - 0.5) / 0.5  # lx: deadband 0.5, 60 dps at full
    else:
        rate = 110.0 * m  # rx: no deadband
    return math.copysign(rate, stick) if rate else 0.0


def synthetic_run(schedule: list[Jog], *, tick: float = 0.05, vloc_period: float = 0.4) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = [{"type": "header", "t": 0.0, "surface": "synthetic", "schedule": []}]
    t, odom, yaw = 100.0, 0.0, 10.0
    next_fix = t
    for idx, jog in enumerate(schedule):
        sent = {"ly": jog.ly, "lx": jog.lx, "rx": jog.rx}
        chan_val = jog.lx if jog.kind.endswith("_lx") else jog.rx
        speed = _true_speed(jog.ly)
        rate = _true_turn(jog.kind, chan_val) if jog.kind != "ly_step" else 0.0
        t0 = t
        lines.append({"type": "jog_start", "jog": idx, "t": t0, "spec": {"kind": jog.kind, "ly": jog.ly, "lx": jog.lx, "rx": jog.rx}, "sent": sent})
        while t - t0 < jog.duration_s:
            moving = (t - t0) >= LATENCY_S
            if moving:
                odom += speed * tick
                yaw += rate * tick
            lines.append({"type": "sample", "t": round(t, 4), "jog": idx, "phase": "jog", "sent": sent, "vel": speed if moving else 0.0,
                          "odom": round(odom, 5), "pitch": 0.0, "roll": 0.0, "sport_mode": 2})
            if t >= next_fix:
                lines.append({"type": "vloc", "t_cap": round(t, 4), "t_resp": round(t + 0.15, 4), "localized": True,
                              "x_m": 0.0, "y_m": 0.0, "yaw_deg": ((yaw + 180.0) % 360.0) - 180.0, "inliers": 120})
                next_fix += vloc_period
            t += tick
        lines.append({"type": "jog_end", "jog": idx, "t": round(t, 4), "overspeed": False, "aborted": False,
                      "settled": True, "neutral_delivered": True, "dispatches": max(1, round(jog.duration_s / tick)), "dispatches_bad": 0})
        t += jog.settle_s
        next_fix = max(next_fix, t)
    return lines


def test_analyzer_recovers_known_plant_from_synthetic_log() -> None:
    sched = default_schedule()
    table = analyze_run(synthetic_run(sched))
    assert table["surface"] == "synthetic"

    for row in table["stick_to_speed"]:
        assert row["speed_mps"] == pytest.approx(_true_speed(row["ly"]), abs=0.02), row
    resp_lat = [r["latency_s"] for r in table["stick_to_speed"] if _true_speed(r["ly"]) > 0]
    assert all(lat == pytest.approx(LATENCY_S, abs=0.06) for lat in resp_lat)
    assert table["latency_s"]["ly_step"]["median"] == pytest.approx(LATENCY_S, abs=0.06)
    db = table["deadband"]["ly"]
    assert db["lo"] == 0.5 and db["hi"] == 0.6
    fit = table["fit"]["ly"]
    assert fit["gain_per_stick"] == pytest.approx(0.5 / 0.45, rel=0.1)
    assert fit["zero_crossing_stick"] == pytest.approx(0.55, abs=0.05)

    for chan, kind in (("lx", "pivot_lx"), ("rx", "pivot_rx")):
        for row in table["stick_to_turn"][chan]:
            assert row["turn_dps"] == pytest.approx(_true_turn(kind, row[chan]), abs=4.0), (chan, row)
    assert table["deadband"]["pivot_lx"]["lo"] == 0.4 and table["deadband"]["pivot_lx"]["hi"] == 0.6
    assert table["deadband"]["pivot_rx"]["hi"] == 0.4 and table["deadband"]["pivot_rx"]["lo"] is None
    # Yaw wraps through +-180 during the rx pivots; unwrapping must keep the sign right.
    assert all((r["turn_dps"] or 0) * r["rx"] >= 0 for r in table["stick_to_turn"]["rx"])
    assert {r["channel"] for r in table["rolling"]} == {"lx", "rx"}


def test_analyzer_handles_aborted_and_empty_runs() -> None:
    lines = synthetic_run([Jog("ly_step", ly=0.8, duration_s=1.0, settle_s=0.5)])
    lines.append({"type": "abort", "t": 999.0, "reason": "STOP"})
    lines.insert(-2, {"type": "jog_start", "jog": 7, "t": 500.0, "spec": {"kind": "ly_step", "ly": 1.0, "lx": 0.0, "rx": 0.0}})
    table = analyze_run(lines)
    assert len(table["jogs"]) == 1  # unterminated jog 7 ignored
    assert table["events"][-1]["reason"] == "STOP"
    empty = analyze_run([])
    assert empty["stick_to_speed"] == [] and empty["deadband"]["ly"]["note"] == "no measurements"


# --- review round 2 regressions ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plant_writes_zero_all_five_axes_and_motion_cores_height(tmp_path: Path) -> None:
    """R2-2: nebi retains ry/roll between calls; every plant frame must clear them. The body height is MotionCore's
    (nebi's own 0.8 never counts): 16/31 on this fresh connection, written once, never changed by the run."""
    # nebi's retained values are there before MotionCore's first write (the rig's own gear/nav setup makes it).
    ex, client, guard = _rig(tmp_path, nebi_joystick={"ry": 0.7, "roll": -0.5, "height": 0.8})
    js = client.motion.joystick
    res, _ = await _sysid(ex, client, guard)
    assert res["ok"], res
    assert all(w["ry"] == 0.0 and w["roll"] == 0.0 for w in client.motion.writes)
    assert [w["height"] for w in client.motion.writes if "height" in w] == [pytest.approx(16 / 31)]
    assert js.ry == 0.0 and js.roll == 0.0 and js.height == pytest.approx(16 / 31)
    assert _ends_neutral(client)
    rec = ex.last_sent_axes
    assert rec["ry"] == 0.0 and rec["roll"] == 0.0 and rec["height"] == pytest.approx(16 / 31)


@pytest.mark.asyncio
async def test_guard_aborts_when_the_connection_is_replaced(tmp_path: Path) -> None:
    """R2-3: one pinned client + connection generation for the whole run; replacement aborts."""
    holder: dict[str, Any] = {}

    def swap(m: FakeMotion, _kw: Any) -> None:
        if len(m.writes) == 4:
            holder["link"].client = SimpleNamespace(telemetry=m.tel, motion=FakeMotion(m.tel))
            holder["link"].connection_gen += 1

    ex, client, guard = _rig(tmp_path, on_set=swap)
    holder["link"] = guard.link
    new_motion_holder = guard.link
    res, _ = await _sysid(ex, client, guard)
    assert "connection replaced" in res["abort"]
    # No motion ever reaches the new client (MotionCore follows the link, so the new connection gets one neutral).
    assert new_motion_holder.client.motion.moving_writes() == []
    assert _ends_neutral(client)

    ex, client, guard = _rig(tmp_path)
    guard.link.connection_gen += 1  # same object, reconnected under it
    assert "connection replaced" in guard()


@pytest.mark.asyncio
async def test_preflight_requires_an_observed_fresh_valid_battery_report(tmp_path: Path) -> None:
    """R2-5: nebi's default battery_soc=88 before any report must not admit a run."""
    cases = [({"no_battery_report": True}, "no battery report"),
             ({"battery_at": time.monotonic() - 60.0}, "battery report stale"),
             ({"battery_soc": 0}, "SOC invalid"),
             ({"battery_soc": None}, "SOC invalid"),
             ({"battery_soc": 29}, "29% < 30%")]
    for over, why in cases:
        ex, client, guard = _rig(tmp_path, **over)
        res, _ = await _sysid(ex, client, guard)
        assert why in res["abort"], (over, res)
        assert client.motion.moving_writes() == []


@pytest.mark.asyncio
async def test_geofence_needs_localized_pose_and_current_room(tmp_path: Path) -> None:
    """R2-6: no fallback pose, no launch-time room; pivots still allowed."""
    rooms: list[str] = []

    def fence(_x: float, _y: float, room: str) -> tuple[bool, str]:
        rooms.append(room)
        return True, ""

    for wm, why in ((_wm(ekf=SimpleNamespace(initialized=False)), "EKF not initialized"), (_wm(room_type=""), "room unknown")):
        ex, client, guard = _rig(tmp_path, geofence=fence, world_model=wm)
        res, _ = await _sysid(ex, client, guard)
        assert why in res["abort"] and client.motion.moving_writes() == []
        ex, client, guard = _rig(tmp_path, geofence=fence, world_model=wm)
        assert (await _sysid(ex, client, guard, [Jog("pivot_lx", lx=0.6, duration_s=0.1, settle_s=0.02)]))[0]["ok"]

    wm = _wm()

    def move_rooms(_m: FakeMotion, kw: Any) -> None:
        if kw.get("ly"):
            wm.room_type = "hallway"  # crossed into another room after the first forward frame

    ex, client, guard = _rig(tmp_path, geofence=fence, world_model=wm, on_set=move_rooms)
    rooms.clear()
    assert (await _sysid(ex, client, guard, [Jog("ly_step", ly=0.4, duration_s=0.15, settle_s=0.02)]))[0]["ok"]
    assert rooms[0] == "living room" and rooms[-1] == "hallway"  # the room at check time, not at launch


@pytest.mark.asyncio
async def test_person_exactly_at_hold_distance_holds(tmp_path: Path) -> None:
    from beni_droid.patrol import PERSON_HOLD_DISTANCE_M, close_person_distances

    at = SimpleNamespace(label="person", distance_m=PERSON_HOLD_DISTANCE_M)
    assert close_person_distances([at]) == [PERSON_HOLD_DISTANCE_M]
    ex, client, guard = _rig(tmp_path, targets=[at])
    assert "person within" in (await _sysid(ex, client, guard))[0]["abort"]


@pytest.mark.asyncio
async def test_sysid_persists_frames_and_excludes_dropped_or_aborted_jogs(tmp_path: Path) -> None:
    """R2-7: per-tick seq/frame recorded; jogs with dropped frames or aborts never calibrate the plant."""
    def drop_second_jog(m: FakeMotion, kw: Any) -> None:
        m.drop = kw.get("lx", 0.0) != 0.0

    ex, client, guard = _rig(tmp_path, on_set=drop_second_jog)
    orig = client.motion.set_axes

    def set_axes(**kw: float) -> int:
        seq = orig(**kw)
        return 0 if getattr(client.motion, "drop", False) else seq

    client.motion.set_axes = set_axes
    res, rec = await _sysid(ex, client, guard)
    # A jog frame that never left is no evidence: that jog, and so the run, is inconclusive (not aborted).
    assert res["ok"] is False and res["abort"] == "" and res["clamped_jogs"] == [1], res
    jog_samples = [r for r in rec.lines if r["type"] == "sample" and r["phase"] == "jog"]
    first = [s for s in jog_samples if s["jog"] == 0]
    assert all(isinstance(s["sent"]["seq"], int) and s["sent"]["frame_hex"].startswith("0x") and s["sent"]["delivered"] for s in first)
    assert any(s["sent"]["delivered"] is False for s in jog_samples if s["jog"] == 1)
    table = analyze_run(rec.lines)
    assert table["excluded_jogs"] == [1]
    assert table["stick_to_turn"]["lx"] == []  # the dropped pivot is not in the calibration table
    assert len(table["stick_to_speed"]) == 1

    lines = synthetic_run([Jog("ly_step", ly=0.8, duration_s=1.0, settle_s=0.2), Jog("ly_step", ly=0.9, duration_s=1.0, settle_s=0.2)])
    for r in lines:
        if r["type"] == "jog_end" and r["jog"] == 1:
            r["aborted"] = True
    t2 = analyze_run(lines)
    assert t2["excluded_jogs"] == [1] and [r["ly"] for r in t2["stick_to_speed"]] == [0.8]


def _fake_runtime(tmp_path: Path, *, token: str = "", physical: bool = True, own_bits: bool = True, **rt_over: Any) -> Any:
    from beni_droid.actions import DroidExecutor
    from beni_droid.plant_service import PlantController

    tel = FakeTel()
    client = SimpleNamespace(telemetry=tel, motion=FakeMotion(tel), host="fake")
    link = SimpleNamespace(connected=True, is_physical=physical, active_flow="lan_sta" if physical else "simulator", client=client,
                           direct_ucp_plaintext=False, connection_gen=3, get_latest_jpeg=lambda: None)
    cfg = DroidConfig(data_dir=tmp_path, api_token=token, visual_obstacle_guard=False)
    rt = SimpleNamespace(link=link, config=cfg, executor=DroidExecutor(link, cfg), world_model=_wm(),
                         patrol=SimpleNamespace(hold_reason="", is_point_allowed=lambda *a, **k: (True, ""), _geofence={}),
                         _manual_drive_active=False, _manual_drive_ts=0.0)
    rt.__dict__.update(rt_over)
    if physical and own_bits:
        _own_bits(rt.executor.motion_core, conn_gen=3)
    return PlantController(rt)


def test_physical_plant_needs_motion_cores_own_safe_bits(tmp_path: Path) -> None:
    """Review R1: a physical plant frame carries MotionCore's own bits 54-57, so without them (a plaintext connect
    skips the defaults) or with unsafe ones the run is refused, at admission and by MotionCore itself."""
    from beni_droid.motion_core import LeaseDenied

    ctl = _fake_runtime(tmp_path, own_bits=False)
    assert "holds no posture/speed_gear bits" in ctl.refusal({}, client_host="127.0.0.1")
    core = ctl.runtime.executor.motion_core
    with pytest.raises(LeaseDenied, match="holds no"):
        core.acquire("plant", bind_task=False)
    assert core.set_gear("standard", conn_gen=3) is not None and core.set_nav_flag("auto_jump", conn_gen=3) is not None
    assert "auto-jump" in ctl.refusal({}, client_host="127.0.0.1")
    with pytest.raises(LeaseDenied, match="auto-jump"):
        core.acquire("plant", bind_task=False)
    assert core.set_nav_flag(1, conn_gen=3) is not None and ctl.refusal({}, client_host="127.0.0.1") == ""
    plant = core.acquire("plant", bind_task=False)
    assert core.set_nav_flag("auto_jump", lease=plant) is None and core.set_gear("sport", lease=plant) is None  # fixed for the run
    core.release(plant)


def test_physical_plant_needs_token_or_loopback(tmp_path: Path) -> None:
    """Astra auth note: with no BENI_API_TOKEN, only loopback may start a physical plant run."""
    ctl = _fake_runtime(tmp_path)
    assert "BENI_API_TOKEN" in ctl.refusal({"execute": True}, client_host="10.0.0.50")
    assert ctl.refusal({"execute": True}, client_host="127.0.0.1") == ""
    assert ctl.refusal({"execute": True}, client_host="::1") == ""
    assert _fake_runtime(tmp_path, token="t0k").refusal({"execute": True}, client_host="10.0.0.50") == ""


def test_plant_admission_refuses_other_motion_owners(tmp_path: Path) -> None:
    """R2-1: manual drive (active or recent), tracking/follow, navigation or an executor task block admission.

    Ownership is MotionCore's lease now, not private flags: each producer takes its lease the way it does in the app.
    """
    ctl = _fake_runtime(tmp_path)
    ex = ctl.runtime.executor
    assert ex.manual_drive(ly=0.0, turn=0.0)
    assert "manual" in ctl.refusal({}, client_host="127.0.0.1")
    ex.manual_release()
    assert "manual drive within" in ctl.refusal({}, client_host="127.0.0.1")  # the 2 s linger after a release
    ctl = _fake_runtime(tmp_path)
    ctl.runtime.executor.motion_core.acquire("track", bind_task=False, label="tracking/follow")
    assert "tracking" in ctl.refusal({}, client_host="127.0.0.1")
    ctl = _fake_runtime(tmp_path)
    ctl.runtime.executor.motion_core.acquire("nav", bind_task=False, label="navigation")
    assert "nav" in ctl.refusal({}, client_host="127.0.0.1")


@pytest.mark.asyncio
async def test_plant_run_holds_patrol_and_aborts_if_manual_drive_starts(tmp_path: Path) -> None:
    from beni_droid.plant_service import wait_for_plant

    ctl = _fake_runtime(tmp_path)
    rt = ctl.runtime
    assert rt.executor.motion_core.wait_ticks(3, timeout=1.0)  # the connect defaults' idle write happens before the run
    rt.link.client.motion.writes.clear()
    seen: list[str] = []

    def manual_takeover(m: FakeMotion, _kw: Any) -> None:
        seen.append(rt.patrol.hold_reason)
        if len(m.writes) == 6:
            rt.executor.manual_drive(ly=0.0, turn=0.0)  # the operator grabs the joystick: manual preempts the plant lease

    rt.link.client.motion.on_set = manual_takeover
    assert ctl.refusal({}, client_host="127.0.0.1") == ""
    ctl.start_sysid(surface="rug", limits=PlantLimits(0.5, 0.6), kinds=["ly_step"], use_vloc=False)
    st = await wait_for_plant(ctl, timeout_s=10)
    assert "preempted by manual" in st["result"]["abort"]
    assert seen and all(h.startswith("plant measurement") for h in seen)
    assert rt.patrol.hold_reason == ""  # released afterwards
    assert rt.link.client.motion.writes[-1] == {"ly": 0.0, "lx": 0.0, "rx": 0.0, "ry": 0.0, "roll": 0.0}


@pytest.mark.asyncio
async def test_patrol_held_while_plant_runs_and_reloc_recovery_is_exclusive(tmp_path: Path) -> None:
    """R2-1: patrol recovery moves run under executor ownership; a held patrol never acts."""
    from beni_droid.patrol import AutoPatrolController

    wm = SimpleNamespace(ekf=SimpleNamespace(initialized=False), room_type="living room", pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)
    patrol.hold_reason = "plant measurement (sysid)"
    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: None)
    res = await patrol.maybe_patrol_step(executor=SimpleNamespace(), link=link, tel={"posture": "BALANCING", "battery_soc": 90},
                                         is_busy=False, idle_s=999.0)
    assert res["reason"] == "held"

    labels: list[str] = []
    owned: list[bool] = []

    class Exec:
        _stop_gen = 0
        is_picked_up_or_tilted = False
        in_exclusive = False

        async def run_exclusive_motion(self, label: str, fn: Any) -> Any:
            labels.append(label)
            self.in_exclusive = True
            try:
                return await fn()
            finally:
                self.in_exclusive = False

        async def _drive_turn(self, _deg: float) -> None:
            owned.append(self.in_exclusive)

        async def _drive_move(self, _spec: dict, **_k: Any) -> None:
            owned.append(self.in_exclusive)

    patrol.hold_reason = ""
    patrol._last_patrol_ts = 0.0
    res = await patrol.maybe_patrol_step(executor=Exec(), link=link, tel={"posture": "BALANCING", "battery_soc": 90},
                                         is_busy=False, idle_s=999.0)
    assert res.get("kind") == "reloc_recovery_turn", res
    assert labels == ["patrol:reloc_recovery"] and owned and all(owned)


# --- review round 3 regressions ----------------------------------------------------------------------------------


class _PatrolExec:
    """Minimal executor for patrol tests: records ownership launches and drive calls."""

    def __init__(self) -> None:
        self._stop_gen = 0
        self._launch_gen = 0
        self.is_picked_up_or_tilted = False
        self.busy = False
        self.launches: list[str] = []
        self.drives: list[str] = []

    async def run_exclusive_motion(self, label: str, fn: Any) -> Any:
        self.launches.append(label)
        return await fn()

    async def _drive_turn(self, deg: float) -> None:
        self.drives.append(f"turn {deg}")

    async def _drive_move(self, spec: dict, **_k: Any) -> None:
        self.drives.append(f"move {spec}")


async def _reloc_with_s2(tmp_path: Path, during_wait: Any, advice: dict) -> tuple[dict, _PatrolExec, Any]:
    from beni_droid.patrol import AutoPatrolController

    wm = SimpleNamespace(ekf=SimpleNamespace(initialized=False), room_type="living room", pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)
    patrol._reloc_recovery_attempts = 1  # next attempt escalates to System-2
    ex = _PatrolExec()
    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: None)

    async def s2(**_k: Any) -> dict:
        during_wait(ex, patrol)
        await asyncio.sleep(0)
        return advice

    res = await patrol.maybe_patrol_step(executor=ex, link=link, tel={"posture": "BALANCING", "battery_soc": 90},
                                         is_busy=False, idle_s=999.0, on_system2_unstick=s2)
    return res, ex, patrol


@pytest.mark.asyncio
async def test_reloc_fallback_never_moves_after_stop_hold_or_takeover_during_system2_wait(tmp_path: Path) -> None:
    """R3-1: STOP / plant hold / another owner during the System-2 await cancels the fallback turn."""
    def stop(ex: _PatrolExec, _p: Any) -> None:
        ex._stop_gen += 1

    def hold(_ex: _PatrolExec, p: Any) -> None:
        p.hold_reason = "plant measurement (sysid)"

    def takeover(ex: _PatrolExec, _p: Any) -> None:
        ex.busy = True

    for change in (stop, hold, takeover):
        res, ex, _ = await _reloc_with_s2(tmp_path, change, {"ok": False})
        assert res["acted"] is False, (change.__name__, res)
        assert ex.drives == [] and ex.launches == [], change.__name__  # never preempts the new owner either

    res, ex, _ = await _reloc_with_s2(tmp_path, lambda *_: None, {"ok": False})
    assert res["acted"] is True and ex.launches == ["patrol:reloc_recovery"] and ex.drives == ["turn 72.0"]

    ok_advice = {"ok": True, "safe_to_execute": True, "action": "turn_only", "turn_deg": 45, "backup_m": 0.0, "forward_m": 0.0}
    for change in (hold, takeover):
        res, ex, _ = await _reloc_with_s2(tmp_path, change, ok_advice)
        assert res["acted"] is False and ex.drives == [] and ex.launches == [], (change.__name__, res)


def test_robot_reported_tracking_blocks_admission(tmp_path: Path) -> None:
    """R3-2: the robot's own tracking/follow (telemetry), not just the executor flag."""
    ctl = _fake_runtime(tmp_path)
    ctl.runtime.link.client.telemetry.tracking_active = True
    assert "robot reports tracking" in ctl.refusal({}, client_host="127.0.0.1")


@pytest.mark.asyncio
async def test_robot_tracking_starting_mid_run_aborts(tmp_path: Path) -> None:
    from beni_droid.plant_service import motion_owner_busy, wait_for_plant

    ctl = _fake_runtime(tmp_path)
    rt = ctl.runtime

    def follow_starts(m: FakeMotion, _kw: Any) -> None:
        if len(m.writes) == 5:
            m.tel.tracking_active = True

    rt.link.client.motion.on_set = follow_starts
    assert motion_owner_busy(rt) == ""
    ctl.start_sysid(surface="rug", limits=PlantLimits(0.5, 0.6), kinds=["ly_step"], use_vloc=False)
    st = await wait_for_plant(ctl, timeout_s=10)
    assert "tracking" in st["result"]["abort"]


@pytest.mark.asyncio
async def test_physical_gear_probe_is_disabled(tmp_path: Path) -> None:
    """Bits 56-57 are the physical firmware's nav_flag, not a gear: the probe never runs on the physical robot, at the
    route, the controller and MotionCore. The dry run still lists every frame (and what it would encode there)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from beni_droid.plant_id import GEAR_PROBE_PHYSICAL_DISABLED, posture_transition_name
    from beni_droid.plant_service import register_plant_routes

    assert posture_transition_name("bits54_55", 2) == "FOLD"
    assert posture_transition_name("bits54_55", 1) == "" and posture_transition_name("bits56_57", 2) == ""
    assert ("bits54_55", 2) not in [(s.field, s.value) for s in gear_probe_plan()]
    frames = gear_probe_dry_frames()
    assert len(frames) == 6 and all(f["physical"] is False for f in frames)
    fold = [f for f in frames if f["field"] == "bits54_55" and f["value"] == 2][0]
    assert "PostureCmd.FOLD" in fold["note"]

    ctl = _fake_runtime(tmp_path)  # physical, loopback, otherwise admissible
    app = FastAPI()
    rt = ctl.runtime
    register_plant_routes(app, rt)
    with TestClient(app) as c:
        assert c.post("/api/plant/gear_probe", json={}).json()["dry_run"] is True
        r = c.post("/api/plant/gear_probe", json={"execute": True})
        assert r.status_code == 409 and r.json()["detail"] == GEAR_PROBE_PHYSICAL_DISABLED
    with pytest.raises(RuntimeError, match="gear probe disabled on the physical robot"):
        ctl.start_gear_probe(0.05)

    # Even if admission were bypassed: MotionCore refuses every gear field and restore tuple on the physical robot.
    ex, client, guard = _rig(tmp_path)
    res = await run_gear_probe(ex.plant_writer, client, guard, hold_s=0.05, **QUIET)
    assert res["ok"] is False and GEAR_PROBE_PHYSICAL_DISABLED in res["abort"], res
    lease = ex.plant_writer.lease
    for kw in ({"gear_field": ("bits56_57", 0)}, {"gear_field": ("bits54_55", 1)}, {"restore_gear": (PostureCmd.HOLD, SpeedGear.STANDARD)}):
        assert ex.motion_core.set_sticks(lease=lease, **kw) is False
        rec = await ex.motion_core.submit_sticks(lease=lease, **kw)
        assert rec["delivered"] is False and GEAR_PROBE_PHYSICAL_DISABLED in rec["error"]
    rec = await ex.motion_core.restore_gear((PostureCmd.HOLD, SpeedGear.SPORT), lease=lease)
    assert rec["delivered"] is False and GEAR_PROBE_PHYSICAL_DISABLED in rec["error"]
    assert ex.motion_core.gear_probe_refusal(lease, None) == GEAR_PROBE_PHYSICAL_DISABLED


@pytest.mark.asyncio
async def test_unknown_room_sentinels_refuse_fenced_translation(tmp_path: Path) -> None:
    """R3-4: patrol's fence skips its allowlist for 'unknown'; the guard must not call it with a sentinel."""
    called: list[str] = []

    def fence(_x: float, _y: float, room: str) -> tuple[bool, str]:
        called.append(room)
        return True, ""

    for room in ("unknown", "Unknown", "none", "?"):
        ex, client, guard = _rig(tmp_path, geofence=fence, world_model=_wm(room_type=room))
        res, _ = await _sysid(ex, client, guard)
        assert "room unknown" in res["abort"] and client.motion.moving_writes() == []
    assert called == []


def _person(cx: float | None, d: float) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, distance_m=d)


def test_travel_cone_vetoes_translation_toward_people() -> None:
    """R3-5: independent of the 1.40 m hold."""
    from beni_droid.plant_service import people_in_travel_cone

    ahead_2m = _person(0.5, 2.0)
    assert "forward travel cone" in people_in_travel_cone([ahead_2m], 0.5)
    assert people_in_travel_cone([_person(0.5, 3.5)], 0.5) == ""           # beyond 3 m
    assert people_in_travel_cone([_person(0.95, 2.0)], 0.5) == ""          # ~+40 deg: outside +-35
    assert "forward travel cone" in people_in_travel_cone([_person(0.85, 2.0)], 0.5)  # ~+31 deg
    assert "unknown bearing" in people_in_travel_cone([_person(None, 2.0)], 0.5)
    assert "forward travel cone" in people_in_travel_cone([_person(0.5, 0.0)], 0.5)   # unknown distance
    assert people_in_travel_cone([ahead_2m], -0.5) == ""                   # backing away from a seen person
    assert "no rear sensing" in people_in_travel_cone([_person(None, 2.0)], -0.5)
    assert people_in_travel_cone([SimpleNamespace(label="pet", cx=0.5, distance_m=1.0)], 0.5) == ""


@pytest.mark.asyncio
async def test_forward_jog_refused_toward_person_at_two_metres(tmp_path: Path) -> None:
    ex, client, guard = _rig(tmp_path, targets=[_person(0.5, 2.0)])
    res, _ = await _sysid(ex, client, guard)
    assert "forward travel cone" in res["abort"] and client.motion.moving_writes() == []
    ex, client, guard = _rig(tmp_path, targets=[_person(0.5, 2.0)])
    assert (await _sysid(ex, client, guard, [Jog("pivot_rx", rx=0.6, duration_s=0.1, settle_s=0.02)]))[0]["ok"]


def test_sdk_reconnect_advances_connection_generation(tmp_path: Path) -> None:
    """R3-6: auto-reconnect rebuilds the transport under the same client object."""
    from beni_droid.robot_link import DroidRobotLink

    link = DroidRobotLink(simulator_only=True)
    g0 = link.connection_gen
    link._on_stage("connected")
    assert link.connection_gen == g0
    link._on_stage("reconnecting")
    assert link.connection_gen == g0 + 1
    link._on_stage("reconnecting")  # same stage again: no double bump
    link._on_stage("connected")
    assert link.connection_gen == g0 + 1

    ex, client, guard = _rig(tmp_path)
    guard.link.connection_gen += 1  # what _on_stage does under a pinned run
    assert "connection replaced" in guard()


@pytest.mark.asyncio
async def test_jog_finalized_after_settle_and_excluded_on_settle_overspeed_or_dropped_neutral(tmp_path: Path) -> None:
    """R3-7."""
    def coast(m: FakeMotion, kw: Any) -> None:
        if not any(abs(v) > 0 for v in kw.values()) and len(m.writes) > 3:
            m.tel.session_odom_m += 0.5  # runaway while 'settling'

    ex, client, guard = _rig(tmp_path, on_set=coast)
    res, rec = await _sysid(ex, client, guard, [Jog("ly_step", ly=0.4, duration_s=0.15, settle_s=0.3)])
    assert "overspeed" in res["abort"]
    end = [r for r in rec.lines if r["type"] == "jog_end"][0]
    assert end["settled"] is False and end["aborted"] is True
    assert end["t_settled"] >= end["t"]
    assert analyze_run(rec.lines)["excluded_jogs"] == [0]

    ex, client, guard = _rig(tmp_path)
    res, rec = await _sysid(ex, client, guard, [Jog("ly_step", ly=0.4, duration_s=0.15, settle_s=0.05)], drop_neutral_after_motion=True)
    end = [r for r in rec.lines if r["type"] == "jog_end"][0]
    assert end["neutral_delivered"] is False
    assert analyze_run(rec.lines)["excluded_jogs"] == [0]


def test_battery_report_exactly_at_the_limit_is_stale() -> None:
    """R3-9."""
    from beni_droid.plant_id import BATTERY_MAX_AGE_S, sysid_preflight

    now = 1000.0
    tel = SimpleNamespace(robot_state=int(RobotPostureState.BALANCING), charging=False, battery_soc=80, pitch_deg=0.0, roll_deg=0.0,
                          topic_ts={"/status/pmu/osd_status": now - BATTERY_MAX_AGE_S})
    assert "stale" in sysid_preflight(tel, clock=lambda: now)
    tel.topic_ts = {"/status/pmu/osd_status": now - BATTERY_MAX_AGE_S + 0.01}
    assert sysid_preflight(tel, clock=lambda: now) == ""


# --- review round 4 regressions ----------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["not_ok", "exception"])
async def test_failed_system2_advice_after_stop_starts_no_new_navigation_leg(tmp_path: Path, failure: str) -> None:
    """R4-1: blocked-navigation recovery must not fall through to a new leg after a STOP during the wait."""
    from beni_droid.patrol import AutoPatrolController

    wm = SimpleNamespace(ekf=SimpleNamespace(initialized=True), room_type="living room", pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)
    patrol._last_target_id = "anchor_1"
    patrol._consecutive_blocks = 1  # this block escalates to System-2

    class Exec(_PatrolExec):
        def __init__(self) -> None:
            super().__init__()
            self.nav_launches: list[Any] = []

        def navigation_status(self) -> dict:
            return {"status": "blocked", "detail": "door"}

        async def start_map_navigation(self, **kw: Any) -> dict:
            self.nav_launches.append(kw)
            return {"ok": True}

    ex = Exec()
    link = SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: None)

    async def s2(**_k: Any) -> dict:
        ex._stop_gen += 1  # operator STOP while System-2 thinks
        if failure == "exception":
            raise RuntimeError("model hub timeout")
        return {"ok": False, "error": "budget"}

    res = await patrol.maybe_patrol_step(executor=ex, link=link, tel={"posture": "BALANCING", "battery_soc": 90},
                                         is_busy=False, idle_s=999.0, on_system2_unstick=s2)
    assert res["acted"] is False and res["reason"] == "stopped_during_system2_wait", res
    assert ex.nav_launches == [] and ex.drives == [] and ex.launches == []


@pytest.mark.asyncio
async def test_inherited_fold_or_sport_never_reaches_a_physical_plant_frame(tmp_path: Path) -> None:
    """R4-2 / review R1: nebi's joystick at FOLD + SPORT (bits 54-55 = 2, bits 56-57 = 2 = auto-jump) before the run.
    Every physical plant frame carries MotionCore's own bits (STANDARD, nav flag 1) instead; nothing is restored."""
    from beni_droid.plant_id import posture_is_safe

    assert not posture_is_safe(PostureCmd.FOLD) and posture_is_safe(PostureCmd.HOLD) and posture_is_safe(1)
    assert not posture_is_safe(None)

    ctl = _fake_runtime(tmp_path)
    ctl.runtime.link.client.motion.joystick.posture = PostureCmd.FOLD
    ctl.runtime.link.client.motion.joystick.speed_gear = SpeedGear.SPORT
    assert ctl.refusal({}, client_host="127.0.0.1") == ""  # nebi's joystick no longer matters: it never reaches the wire

    ex, client, guard = _rig(tmp_path)
    client.motion.joystick.posture = PostureCmd.FOLD
    client.motion.joystick.speed_gear = SpeedGear.SPORT
    sent: list[dict[str, int]] = []
    client.motion.on_set = lambda m, _kw: sent.append(read_gear_bits(m.joystick.pack_wire()))
    res, _ = await _sysid(ex, client, guard)
    assert res["ok"], res
    assert sent and all(b == {"bits54_55": 1, "bits56_57": 1} for b in sent), sent


@pytest.mark.asyncio
async def test_dropped_neutral_latches_abort_and_sends_no_further_motion(tmp_path: Path) -> None:
    """R4-3: once a neutral frame fails, no more nonzero frames; cleanup retries neutral; ok=False."""
    ex, client, guard = _rig(tmp_path)
    sched = [Jog("ly_step", ly=0.4, duration_s=0.15, settle_s=0.05), Jog("ly_step", ly=-0.4, duration_s=0.15, settle_s=0.05)]
    res, rec = await _sysid(ex, client, guard, sched, drop_neutral_after_motion=True)
    assert res["ok"] is False and "neutral frame not delivered" in res["abort"]
    # Body height is not motion (MotionCore puts 16/31 on the connection's first frame, during the rig's setup).
    writes = [{k: v for k, v in w.items() if k != "height"} for w in client.motion.writes]
    first_neutral_after_motion = next(i for i, w in enumerate(writes) if i > 0 and not any(writes[i].values())
                                      and any(any(x.values()) for x in writes[:i]))
    assert not any(any(abs(v) > 0 for v in w.values()) for w in writes[first_neutral_after_motion:])  # no reverse jog
    assert not any(w.get("ly", 0) < 0 for w in writes)
    assert sum(1 for w in writes[first_neutral_after_motion:] if not any(w.values())) >= 1 + 3  # jog neutral + 3 retries
    assert not any(r["type"] == "jog_start" and r["jog"] == 1 for r in rec.lines)


def test_analyzer_excludes_round3_format_logs_without_settle_proof() -> None:
    """R4-4: missing settled/neutral_delivered is not success; such logs stay readable but uncalibrated."""
    lines = synthetic_run([Jog("ly_step", ly=0.8, duration_s=1.0, settle_s=0.3), Jog("pivot_rx", rx=0.6, duration_s=1.0, settle_s=0.3)])
    for r in lines:
        if r["type"] == "jog_end":
            r.pop("settled")
            r.pop("neutral_delivered")
    lines.append({"type": "abort", "t": 999.0, "reason": "overspeed: odometry 0.6 m in 0.5 s"})
    table = analyze_run(lines)
    assert table["stick_to_speed"] == [] and table["stick_to_turn"]["rx"] == []
    assert table["excluded_jogs"] == [0, 1]
    assert all(j["verified"] is False and j["speed_mps"] is not None for j in table["jogs"][:1])  # still readable
    partial = synthetic_run([Jog("ly_step", ly=0.8, duration_s=1.0, settle_s=0.3)])
    for r in partial:
        if r["type"] == "jog_end":
            r["neutral_delivered"] = None
    assert analyze_run(partial)["excluded_jogs"] == [0]


def test_analyzer_calibrates_only_jogs_with_a_positive_clean_dispatch_audit() -> None:
    """Round-2 R3: a jog enters the plant table only with MotionCore's dispatch audit: a positive `dispatches` count and
    an explicit `dispatches_bad` of 0. Logs without them (older format, a writer without the audit) stay readable but
    are unverified and excluded."""
    sched = [Jog("ly_step", ly=0.8, duration_s=1.0, settle_s=0.3), Jog("pivot_rx", rx=0.6, duration_s=1.0, settle_s=0.3)]
    assert analyze_run(synthetic_run(sched))["excluded_jogs"] == []  # audited and clean: calibrates
    for label, edit in (("no audit fields", lambda r: (r.pop("dispatches"), r.pop("dispatches_bad"))),
                        ("no dispatches", lambda r: r.pop("dispatches")),
                        ("no bad count", lambda r: r.pop("dispatches_bad")),
                        ("bad count None", lambda r: r.update(dispatches_bad=None)),
                        ("zero dispatches", lambda r: r.update(dispatches=0)),
                        ("a bad dispatch", lambda r: r.update(dispatches_bad=1)),
                        ("bool count", lambda r: r.update(dispatches=True)),
                        ("float bad count", lambda r: r.update(dispatches_bad=0.0))):
        lines = synthetic_run(sched)
        for r in lines:
            if r["type"] == "jog_end":
                edit(r)
        table = analyze_run(lines)
        assert table["excluded_jogs"] == [0, 1], label
        assert table["stick_to_speed"] == [] and table["stick_to_turn"]["rx"] == [], label
        assert all(j["verified"] is False and j["audited"] is False for j in table["jogs"]), label
        assert table["jogs"][0]["speed_mps"] is not None, label  # still readable


# --- final round (Astra R5 + Fable) --------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["active", "recent"])
async def test_manual_drive_during_system2_wait_starts_no_nav_leg(tmp_path: Path, mode: str) -> None:
    """R5-1: manual drive takes over without touching executor.busy or the STOP generation."""
    from beni_droid.patrol import AutoPatrolController

    wm = SimpleNamespace(ekf=SimpleNamespace(initialized=True), room_type="living room", pose_x_m=0.0, pose_y_m=0.0, pose_yaw_deg=0.0)
    patrol = AutoPatrolController(wm, data_dir=tmp_path, auto_patrol_enabled=True)
    patrol.runtime = SimpleNamespace(_manual_drive_active=False, _manual_drive_ts=0.0)
    patrol._last_target_id = "anchor_1"
    patrol._consecutive_blocks = 1

    class Exec(_PatrolExec):
        def __init__(self) -> None:
            super().__init__()
            self.nav_launches: list[Any] = []

        def navigation_status(self) -> dict:
            return {"status": "blocked", "detail": "door"}

        async def start_map_navigation(self, **kw: Any) -> dict:
            self.nav_launches.append(kw)
            return {"ok": True}

    ex = Exec()

    async def s2(**_k: Any) -> dict:
        if mode == "active":
            patrol.runtime._manual_drive_active = True
        else:
            patrol.runtime._manual_drive_ts = time.monotonic()  # stick released just now
        return {"ok": False}

    res = await patrol.maybe_patrol_step(executor=ex, link=SimpleNamespace(connected=True, is_physical=True, get_latest_jpeg=lambda: None),
                                         tel={"posture": "BALANCING", "battery_soc": 90}, is_busy=False, idle_s=999.0, on_system2_unstick=s2)
    assert res["acted"] is False and res["reason"] == "stopped_during_system2_wait", res
    assert ex.nav_launches == [] and ex.drives == [] and ex.launches == []


@pytest.mark.asyncio
async def test_gear_probe_aborts_on_a_dropped_gear_frame(tmp_path: Path) -> None:
    """R5-2: a gear-step frame that isn't delivered latches the abort; no further steps; restore retried."""
    ex, client, guard = _rig(tmp_path, physical=False)  # the gear probe is simulator-only
    orig = client.motion.set_axes
    sent: list[dict[str, int]] = []  # gear bits of every write (the probe re-sends each step during its hold)
    dropped: dict[str, int | None] = {"at": None}

    def set_axes(**kw: float) -> int:
        bits = read_gear_bits(client.motion.joystick.pack_wire())
        seq = orig(**kw)
        sent.append(bits)
        stepped = any(b["bits56_57"] == 0 for b in sent[:-1])  # step 1 (bits56_57=0) went out before
        if dropped["at"] is None and stepped and bits["bits56_57"] == 1:
            dropped["at"] = len(sent) - 1  # step 2's first frame is dropped
            return 0
        return seq

    client.motion.set_axes = set_axes
    res = await run_gear_probe(ex.plant_writer, client, guard, hold_s=0.05, **QUIET)
    assert res["ok"] is False and "not delivered" in res["abort"]
    assert len(res["steps"]) == 2 and res["steps"][-1]["delivered"] is False
    assert dropped["at"] is not None and len(sent) == dropped["at"] + 2  # then exactly one delivered restore
    assert not any(b["bits56_57"] == 2 or b["bits54_55"] != 0 for b in sent)  # no step 3+ ever went out
    assert client.motion.stands == 0


@pytest.mark.asyncio
async def test_sysid_status_shows_run_log_and_header_records_manual_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R5-3 + Fable-5."""
    import json as _json

    import beni_droid.plant_service as ps
    from beni_droid.plant_service import wait_for_plant

    async def fake_query(_client: Any, *_a: Any, **_k: Any) -> dict:
        return {"ok": True, "params": {"max_speed_mps": {"param_id": 1, "value": 1.1, "unit": "m/s"}}}

    monkeypatch.setattr(ps, "query_manual_params", fake_query)
    ctl = _fake_runtime(tmp_path)
    name = ctl.start_sysid(surface="rug", limits=PlantLimits(0.3, 0.6), kinds=["ly_step"], use_vloc=False)
    assert ctl.state["run_log"] == name  # visible in /api/plant/status while running
    st = await wait_for_plant(ctl, timeout_s=15)
    assert st["run_log"] == name and st["result"]["ok"], st["result"]
    header = _json.loads((tmp_path / "plant_runs" / name).read_text().splitlines()[0])
    assert header["manual_params"]["max_speed_mps"]["value"] == 1.1
    assert st["table"]["source"]["manual_params"]["max_speed_mps"]["value"] == 1.1


def test_analyzer_settle_derived_turn_rate_when_vloc_blurs_during_the_pivot() -> None:
    """Fable-6: <2 in-jog fixes -> last fix before t0 and first after t1."""
    lines = synthetic_run([Jog("pivot_rx", rx=0.6, duration_s=1.0, settle_s=1.0)], vloc_period=0.4)
    t0 = next(r["t"] for r in lines if r["type"] == "jog_start")
    t1 = next(r["t"] for r in lines if r["type"] == "jog_end")
    for r in lines:
        if r["type"] == "jog_end":
            r["t_settled"] = t1 + 1.0
    yaw_before = next(r["yaw_deg"] for r in lines if r["type"] == "vloc" and r["t_cap"] <= t0)
    lines = [r for r in lines if not (r["type"] == "vloc" and t0 <= r["t_cap"] <= t1)]  # blurred: no in-jog fixes
    expected_dyaw = _true_turn("pivot_rx", 0.6) * (t1 - t0 - LATENCY_S)
    lines += [{"type": "vloc", "t_cap": t0 - 0.2, "t_resp": t0 - 0.1, "localized": True, "x_m": 0.0, "y_m": 0.0,
               "yaw_deg": yaw_before, "inliers": 90}]  # last fix before the command
    lines += [{"type": "vloc", "t_cap": t1 + 0.3, "t_resp": t1 + 0.4, "localized": True, "x_m": 0.0, "y_m": 0.0,
               "yaw_deg": yaw_before + expected_dyaw, "inliers": 90}]
    row = analyze_run(lines)["stick_to_turn"]["rx"][0]
    assert row["estimate"] == "settle_derived"
    assert row["turn_dps"] == pytest.approx(expected_dyaw / (t1 - t0), abs=1.0)
    full = analyze_run(synthetic_run([Jog("pivot_rx", rx=0.6, duration_s=1.0, settle_s=0.3)]))
    assert full["stick_to_turn"]["rx"][0]["estimate"] == "in_jog_fixes"


def test_plant_client_log_cursor_survives_server_side_truncation() -> None:
    """Fable-8: the server keeps a window of lines plus a running total; the client must not skip or repeat."""
    import httpx

    from beni_droid.plant_client import PlantClient

    polls = [
        {"running": True, "log": ["l0", "l1"], "log_total": 2},
        {"running": True, "log": ["l3", "l4", "l5"], "log_total": 6},  # l2 already truncated server-side
        {"running": False, "log": ["l4", "l5", "l6"], "log_total": 7},
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=polls.pop(0))

    pc = PlantClient("http://plant.test", transport=httpx.MockTransport(handler))
    seen: list[str] = []
    st = pc.wait(poll_s=0.0, on_log=seen.append)
    pc.close()
    assert seen == ["l0", "l1", "l3", "l4", "l5", "l6"] and st["running"] is False


def test_guard_fails_closed_without_generation_attributes(tmp_path: Path) -> None:
    """Fable-9: no getattr default that could fail open."""
    ex, client, guard = _rig(tmp_path)
    del guard.link.connection_gen
    with pytest.raises(AttributeError):
        guard()
