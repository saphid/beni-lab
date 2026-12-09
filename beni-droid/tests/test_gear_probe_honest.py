"""The gear probe and sysid may only report ok when the robot actually received what they asked for.

On 4 Dec 2026 the physical gear probe reported `{"ok": true}` with every step's frame logged as
0x01020FBEFA1F43E8 (bits54_55=0, bits56_57=1) and sport_mode 0 throughout. It logged nebi's own
`motion.joystick` (which MotionCore never writes) and only checked `delivered`, so a clamped or rewritten
word was indistinguishable from a measured one. These tests pin the fix:
  * every step compares the word MotionCore really sent (`frame_hex`) with the requested bits, and MotionCore audits
    every tick that dispatched the step between those sends (`plant_audit`);
  * a mismatch is `clamped` with MotionCore's clamp names and the result is "inconclusive: clamped by MotionCore";
  * the gear probe is disabled on the physical robot (bits 56-57 are the firmware nav_flag there), and every physical
    plant frame carries exactly MotionCore's own bits 54-57;
  * in the simulator MotionCore's gear-probe exemption is scoped (current exclusive plant lease, neutral sticks,
    BALANCING on fresh telemetry, deadman, dispatch fence), restore-only frames included;
  * the CLIs call a result without a verified verdict and wire evidence UNVERIFIED.
"""

from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import JoystickState, PostureCmd, RobotPostureState, SpeedGear

from beni_droid.motion_core import LeaseDenied, MotionCore
from beni_droid import plant_id
from beni_droid.plant_id import (
    INCONCLUSIVE_CLAMPED,
    GearProbeStep,
    Jog,
    ListRecorder,
    PlantLimits,
    analyze_run,
    check_sent_axes,
    check_sent_gear,
    gear_field_refusal,
    read_gear_bits,
    requested_gear_bits,
    run_gear_probe,
    run_sysid,
)
from beni_droid.plant_service import PlantWriter

QUIET = {"log": lambda _m: None}
# (getattr: the RED run on the pre-fix commit stays a behavioural failure, not an import error)
GEAR_PROBE_PHYSICAL_DISABLED = getattr(plant_id, "GEAR_PROBE_PHYSICAL_DISABLED", "gear probe disabled on the physical robot")
TODAY_WORD = "0x01020FBEFA1F43E8"  # what the 4 Dec 2026 physical run logged for every step
BALANCING = int(RobotPostureState.BALANCING)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _no_guard(**_kw: Any) -> str:
    return ""


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Audited:
    """A test writer with MotionCore's audit interface: every call is one clean dispatch (the per-response checks
    are what these tests exercise)."""

    def __init__(self, fn: Any) -> None:
        self.fn = fn
        self.calls = 0

    async def __call__(self, **kw: Any) -> dict[str, Any]:
        self.calls += 1
        return await self.fn(**kw)

    def audit_begin(self) -> None:
        self.calls = 0

    def audit(self) -> dict[str, Any]:
        return {"dispatches": self.calls, "bad": 0, "undelivered": 0, "clamps": []}


# --- 1. today's silent clamp, reproduced --------------------------------------------------------------------------


def _todays_robot() -> tuple[Any, Any]:
    """A writer whose every frame is delivered but carries the same word, and a sport_mode stuck at 0: exactly the
    live result. nebi's joystick is at its defaults (HOLD, STANDARD), as on the robot."""
    n = {"i": 0}

    async def writer(**_kw: Any) -> dict[str, Any]:
        n["i"] += 1
        return {"delivered": True, "seq": n["i"], "frame_hex": TODAY_WORD}

    client = SimpleNamespace(motion=SimpleNamespace(joystick=JoystickState()), telemetry=SimpleNamespace(sport_mode=0))
    return _Audited(writer), client


@pytest.mark.asyncio
async def test_todays_identical_frames_with_ok_true_are_now_inconclusive() -> None:
    writer, client = _todays_robot()
    res = await run_gear_probe(writer, client, _no_guard, hold_s=0.05, **QUIET)
    # Before the fix this returned {"ok": True, "abort": ""}.
    assert res["ok"] is False
    assert res["abort"] == "" and res["inconclusive"] is True
    assert res["verdict"].startswith(INCONCLUSIVE_CLAMPED)
    # The only steps whose request happens to equal that word are bits56_57=1 and bits54_55=0 (= the base).
    assert res["clamped_steps"] == ["bits56_57=0", "bits54_55=1"]
    by = {(s["field"], s["value"]): s for s in res["steps"]}
    assert ("bits56_57", 2) not in by
    s = by[("bits56_57", 0)]
    assert s["clamped"] and s["requested"] == {"bits54_55": 0, "bits56_57": 0}
    assert s["sent"]["last"] == {"hex": TODAY_WORD, "bits54_55": 0, "bits56_57": 1}
    assert s["mismatch"] == ["bits56_57 sent 1, requested 0"]
    assert s["clamps"] == ["unattributed rewrite (MotionCore gave no clamp name)"]
    assert not by[("bits56_57", 1)]["clamped"] and not by[("bits54_55", 0)]["clamped"]


@pytest.mark.asyncio
async def test_a_record_without_the_sent_word_never_counts_as_measured() -> None:
    async def writer(**_kw: Any) -> dict[str, Any]:
        return {"delivered": True, "seq": 1}  # delivered, but what went out is unknown

    client = SimpleNamespace(motion=SimpleNamespace(joystick=JoystickState()), telemetry=SimpleNamespace(sport_mode=0))
    res = await run_gear_probe(_Audited(writer), client, _no_guard, hold_s=0.05, **QUIET)
    assert res["ok"] is False and res["inconclusive"]
    assert "baseline" in res["clamped_steps"] and len(res["clamped_steps"]) == 5  # baseline + the 4 default steps
    assert "sent frame unknown" in res["steps"][0]["mismatch"][0]


@pytest.mark.asyncio
async def test_a_writer_without_motion_cores_dispatch_audit_never_counts_as_measured() -> None:
    """Review R3: per-response checks alone cannot see the ticks between two sends."""
    word = f"0x{JoystickState().pack_wire():016X}"

    async def writer(**_kw: Any) -> dict[str, Any]:
        return {"delivered": True, "seq": 1, "frame_hex": word}

    client = SimpleNamespace(motion=SimpleNamespace(joystick=JoystickState()), telemetry=SimpleNamespace(sport_mode=0))
    res = await run_gear_probe(writer, client, _no_guard, hold_s=0.05, **QUIET)
    assert res["ok"] is False and res["inconclusive"] and "baseline" in res["clamped_steps"]
    assert "no per-dispatch audit from MotionCore" in res["baseline"]["mismatch"]


def test_check_sent_gear_names_motion_core_clamps_and_rejects_moving_sticks() -> None:
    req = {"bits54_55": 1, "bits56_57": 1}
    word = JoystickState(posture=PostureCmd.HOLD).pack_wire()
    chk = check_sent_gear({"frame_hex": f"0x{word:016X}", "gear_clamps": ["bits 54-55 held at HOLD: robot folded (stand/fold latch 1)"],
                           "gated": "stall"}, req)
    assert not chk["match"] and chk["mismatch"] == ["bits54_55 sent 0, requested 1"]
    assert chk["clamps"] == ["bits 54-55 held at HOLD: robot folded (stand/fold latch 1)", "send gate: stall"]
    moving = JoystickState(ly=0.3, posture=PostureCmd.STAND).pack_wire()
    assert check_sent_gear({"frame_hex": f"0x{moving:016X}"}, req)["mismatch"] == ["sticks not neutral (ly)"]
    exact = JoystickState(posture=PostureCmd.STAND).pack_wire()
    assert check_sent_gear({"frame_hex": f"0x{exact:016X}", "clamps": ["deadman"]}, req)["match"]  # bits are what was asked


@pytest.mark.parametrize(("axis", "value"), [("roll", 0.806), ("ry", 0.1), ("ly", 0.0015), ("rx", -0.001)])
def test_check_sent_gear_compares_all_five_encoded_axes_exactly(axis: str, value: float) -> None:
    """Review R5: a word with roll 0.806 (or one stick count off neutral) used to pass as neutral."""
    req = {"bits54_55": 1, "bits56_57": 1}
    word = JoystickState(posture=PostureCmd.STAND, **{axis: value}).pack_wire()
    assert word != JoystickState(posture=PostureCmd.STAND).pack_wire()
    chk = check_sent_gear({"frame_hex": f"0x{word:016X}"}, req)
    assert not chk["match"] and chk["mismatch"] == [f"sticks not neutral ({axis})"]


def test_cli_surfaces_clamped_steps_and_the_inconclusive_verdict(capsys: pytest.CaptureFixture[str]) -> None:
    gp = _load_script("gear_probe")
    writer, client = _todays_robot()
    res = asyncio.run(run_gear_probe(writer, client, _no_guard, hold_s=0.05, **QUIET))
    assert gp.print_result(res) == 1
    out = capsys.readouterr().out
    assert "NOT OK" in out and INCONCLUSIVE_CLAMPED in out
    assert out.count("CLAMPED") == 2 and "bits56_57 sent 1, requested 0" in out and TODAY_WORD in out


# --- 2. the real transport: MotionCore owner mode over nebi's UcpClient ------------------------------------------------


class _Link:
    def __init__(self, physical: bool) -> None:
        self.client: Any = None
        self.connected = True
        self.is_physical = physical
        self.connection_gen = 1


class _Tel:
    """Telemetry for owner-mode rigs: BALANCING, fresh, a battery report, no people."""

    def __init__(self) -> None:
        self.targets: list[Any] = []
        self.robot_state = BALANCING
        self.charging = False
        self.battery_soc = 80
        self.pitch_deg = self.roll_deg = 0.0
        self.velocity_mps = 0.0
        self.session_odom_m = 0.0
        self.sport_mode = 1

    @property
    def robot_state_ts(self) -> float:
        return time.monotonic()

    @property
    def topic_ts(self) -> dict[str, float]:
        return {"/status/pmu/osd_status": time.monotonic()}


def _owner_core(*, physical: bool, defaults: bool = True, **kw: Any) -> tuple[MotionCore, _Link, Any, _Tel, dict[str, Any]]:
    from fake_ucp import attach

    state: dict[str, Any] = {"stop": 0, "tilt": False, "tel_problem": ""}
    link = _Link(physical)
    core = MotionCore(link, targets=list, stop_gen=lambda: state["stop"], is_physical=lambda: physical,
                      tilt_locked=lambda: state["tilt"], telemetry_problem=lambda: state["tel_problem"], **kw)
    core.start()
    tel = _Tel()
    link.client, wire = attach(core, telemetry=tel)
    if physical and defaults:  # like robot_link on a physical connect: STANDARD on 54-55, nav flag 1 on 56-57
        assert core.set_gear("standard", conn_gen=1) == 1 and core.set_nav_flag(1, conn_gen=1) == 1
    # A new connection sends nothing but neutral until one is delivered (the send gate); a long-standing robot
    # connection is past that.
    deadline = time.monotonic() + 2.0
    while not core.neutral_confirmed() or core._stall_neutral:
        assert time.monotonic() < deadline, "no delivered neutral on the rig connection"
        core.wait_ticks(1, timeout=0.2)
    return core, link, wire, tel, state


def _sim_core(**kw: Any) -> tuple[MotionCore, _Link, Any, _Tel, dict[str, Any]]:
    return _owner_core(physical=False, **kw)


def _close(core: MotionCore) -> None:
    from fake_ucp import close_robots

    core.close()
    close_robots()


OWN_BITS = {"bits54_55": 1, "bits56_57": 1}  # MotionCore's own bits after the physical connect defaults


def _wire_bits(wire: Any) -> dict[str, int]:
    with wire.lock:
        return read_gear_bits(wire.words[-1][1])


def _words_since(wire: Any, t0: float) -> list[int]:
    with wire.lock:
        return [w for t, w, _ in wire.words if t >= t0]


async def _plain_bits(core: MotionCore, lease: Any) -> dict[str, int]:
    """Bits 54-57 of a plain neutral plant frame (what MotionCore sends without any probe field)."""
    rec = await core.submit_sticks(lease=lease)
    assert rec["delivered"], rec
    return read_gear_bits(int(rec["frame_hex"], 16))


@pytest.mark.asyncio
async def test_sim_probe_records_the_wire_word_not_nebis_joystick() -> None:
    core, link, wire, _tel, _ = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        base = await _plain_bits(core, lease)
        orig = (link.client.motion.joystick.posture, link.client.motion.joystick.speed_gear)
        t0 = time.monotonic()
        res = await run_gear_probe(PlantWriter(core, lease), link.client, _no_guard, hold_s=0.15, **QUIET)
        core.release(lease)
        assert res["ok"] and res["verdict"] == "measured", res
        assert [(s["field"], s["value"]) for s in res["steps"]] == [("bits56_57", 0), ("bits56_57", 1),
                                                                    ("bits54_55", 0), ("bits54_55", 1)]
        for s in [res["baseline"], *res["steps"]]:
            assert s["frames_clamped"] == 0 and s["frames_sent"] >= 2  # re-sent inside the deadman for the whole hold
            assert s["dispatches"] >= s["frames_sent"] and s["dispatches_bad"] == 0  # every tick audited, all clean
        for s in res["steps"]:
            assert s["sent"]["last"][s["field"]] == s["value"]
            assert {k: v for k, v in s["sent"]["last"].items() if k != "hex"} == requested_gear_bits(orig, GearProbeStep(s["field"], s["value"]))
        sent_words = set(_words_since(wire, t0))
        assert {int(s["sent"]["last"]["hex"], 16) for s in res["steps"]} <= sent_words  # what the probe reports is what the receiver got
        assert all(JoystickState.unpack_wire(w).ly == 0.0 for w in sent_words)
        assert core.wait_ticks(3, timeout=1.0)
        assert _wire_bits(wire) == base  # back to MotionCore's own bits
        assert (link.client.motion.joystick.posture, link.client.motion.joystick.speed_gear) == orig  # nebi's joystick never written
        assert _load_script("gear_probe").verify_result(res) == ("measured", [])
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_sim_probe_on_a_folded_latch_is_clamped_with_the_latch_reason() -> None:
    """If MotionCore holds bits 54-55 at HOLD (stand/fold latch 1), the STAND step cannot be measured: say so."""
    core, link, _wire, _tel, _ = _sim_core()
    try:
        ep = link.client.ucp
        loop = core.motor_loop()
        loop.call_soon_threadsafe(setattr, ep, "wire_latch", 1)
        assert core.wait_ticks(3, timeout=1.0)
        lease = core.acquire("plant", bind_task=False)
        res = await run_gear_probe(PlantWriter(core, lease), link.client, _no_guard, hold_s=0.1, **QUIET)
        core.release(lease)
        assert res["ok"] is False and res["inconclusive"] and res["clamped_steps"] == ["bits54_55=1"], res
        step = res["steps"][-1]
        assert step["mismatch"][0] == "bits54_55 sent 0, requested 1"
        assert step["clamps"][0] == "bits 54-55 held at HOLD: robot folded (stand/fold latch 1)"
    finally:
        _close(core)


# --- 3. the physical robot: no gear probe, and MotionCore's own bits 54-57 on every plant frame -------------------------


def test_gear_field_policy_values() -> None:
    for field in ("bits56_57", "bits54_55"):
        for v in (0, 1, 2):
            assert gear_field_refusal(field, v, physical=True) == GEAR_PROBE_PHYSICAL_DISABLED
            assert gear_field_refusal(field, v, physical=True, allow_posture_transition=True) == GEAR_PROBE_PHYSICAL_DISABLED
    for v in (0, 1):
        assert gear_field_refusal("bits56_57", v, physical=False) == "" and gear_field_refusal("bits54_55", v, physical=False) == ""
    assert "FOLD" in gear_field_refusal("bits54_55", 2, physical=False)
    assert "auto_jump" in gear_field_refusal("bits56_57", 2, physical=False)
    assert gear_field_refusal("bits54_55", 2, physical=False, allow_posture_transition=True) == ""  # simulator only
    assert gear_field_refusal("bits56_57", 3, physical=False) and gear_field_refusal("bits60", 1, physical=False)
    assert requested_gear_bits((PostureCmd.FOLD, SpeedGear.STANDARD)) == {"bits54_55": 0, "bits56_57": 1}  # made safe
    assert requested_gear_bits((PostureCmd.HOLD, SpeedGear.STANDARD), GearProbeStep("bits56_57", 2)) == {"bits54_55": 0, "bits56_57": 2}


@pytest.mark.asyncio
async def test_physical_robot_refuses_every_gear_field_and_restore_tuple() -> None:
    core, link, wire, _tel, _ = _owner_core(physical=True)
    try:
        t0 = time.monotonic()
        plant = core.acquire("plant", bind_task=False)
        for kw in ({"gear_field": ("bits56_57", 0)}, {"gear_field": ("bits56_57", 1)}, {"gear_field": ("bits54_55", 1)},
                   {"restore_gear": (PostureCmd.HOLD, SpeedGear.SPORT)}, {"restore_gear": (PostureCmd.HOLD, SpeedGear.STANDARD)}):
            rec = await core.submit_sticks(lease=plant, **kw)
            assert rec["delivered"] is False and GEAR_PROBE_PHYSICAL_DISABLED in rec["error"], (kw, rec)
            assert core.set_sticks(lease=plant, **kw) is False
        rec = await core.restore_gear((PostureCmd.HOLD, SpeedGear.SPORT), lease=plant)
        assert rec["delivered"] is False and GEAR_PROBE_PHYSICAL_DISABLED in rec["error"]
        res = await run_gear_probe(PlantWriter(core, plant), link.client, _no_guard, hold_s=0.05, **QUIET)
        assert res["ok"] is False and GEAR_PROBE_PHYSICAL_DISABLED in res["abort"]
        core.release(plant)
        assert core.wait_ticks(3, timeout=1.0)
        assert all(read_gear_bits(w) == OWN_BITS for w in _words_since(wire, t0))
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_physical_plant_frames_carry_only_motion_cores_own_bits_with_nebi_at_sport() -> None:
    """Review R1: nebi's joystick at SPORT (bits 56-57 = 2 = the firmware's auto-jump nav flag) and FOLD before the
    run. A sysid run, its neutrals and cleanup, the old baseline-restore request and a stall (send gate) during the
    lease all go out with MotionCore's own bits 54-57, never nebi's, never auto-jump, never FOLD."""
    core, link, wire, tel, _ = _owner_core(physical=True)
    try:
        ep = link.client.ucp
        ep.post_level_word(JoystickState(posture=PostureCmd.FOLD, speed_gear=SpeedGear.SPORT).pack_wire())
        deadline = time.monotonic() + 1.0
        while read_gear_bits(ep.level_word) != {"bits54_55": 2, "bits56_57": 2}:  # nebi's level word in force
            assert time.monotonic() < deadline
            core.wait_ticks(1, timeout=0.2)
        t0 = time.monotonic()
        plant = core.acquire("plant", bind_task=False)
        writer = PlantWriter(core, plant)
        # The old gear probe's baseline restore of nebi's saved (HOLD, SPORT): refused outright now.
        assert (await writer(restore_gear=(PostureCmd.HOLD, SpeedGear.SPORT)))["delivered"] is False
        res = await run_sysid(writer, link.client, _no_guard, [Jog("pivot_lx", lx=0.4, duration_s=0.15, settle_s=0.02)],
                              ListRecorder(), limits=PlantLimits(1.0, 0.6), tick_hz=50, **QUIET)
        assert res["ok"] and res["verdict"] == "measured", res
        # A stall (no delivered send for a while: the send gate revokes and substitutes neutral): still MotionCore's bits.
        wire.down = True
        await asyncio.sleep(0.15)
        wire.down = False
        await asyncio.sleep(0.1)
        core.release(plant)
        words = _words_since(wire, t0)
        assert any(JoystickState.unpack_wire(w).lx > 0.3 for w in words)  # the jog really went out
        assert words and all(read_gear_bits(w) == OWN_BITS for w in words), {hex(w) for w in words if read_gear_bits(w) != OWN_BITS}
    finally:
        _close(core)


@pytest.mark.asyncio
@pytest.mark.parametrize("own", ["none", "auto_jump"])
async def test_physical_plant_lease_needs_safe_own_bits(own: str) -> None:
    """A plaintext connect skips the connect defaults: then nebi's level bits would fill 54-57. No plant run."""
    core, _link, _wire, _tel, _ = _owner_core(physical=True, defaults=own != "none")
    try:
        if own == "auto_jump":
            assert core.set_nav_flag("auto_jump", conn_gen=1) == 2
        with pytest.raises(LeaseDenied, match="holds no" if own == "none" else "auto-jump"):
            core.acquire("plant", bind_task=False)
        assert core.plant_bits_problem()
    finally:
        _close(core)


# --- 4. the simulator gear probe's exemption, enforced by MotionCore ---------------------------------------------------


@pytest.mark.asyncio
async def test_gear_fields_are_refused_outside_the_neutral_exclusive_plant_lease() -> None:
    core, _link, wire, _tel, _ = _sim_core()
    try:
        nav = core.acquire("nav", bind_task=False)
        rec = await core.submit_sticks(lease=nav, gear_field=("bits56_57", 0))
        assert rec["delivered"] is False and "plant gear probe's alone" in rec["error"]
        assert core.set_sticks(lease=nav, restore_gear=(PostureCmd.HOLD, SpeedGear.SPORT)) is False
        core.release(nav)
        core._linger_until = 0.0
        plant = core.acquire("plant", bind_task=False)
        rec = await core.submit_sticks(lease=plant, ly=0.2, gear_field=("bits56_57", 0))
        assert rec["delivered"] is False and "neutral sticks only" in rec["error"]
        assert core.set_sticks(lease=plant, turn=0.5, gear_field=("bits56_57", 0)) is False
        rec = await core.submit_sticks(lease=plant, gear_field=("bits54_55", 2))
        assert rec["delivered"] is False and "FOLD" in rec["error"]
        rec = await core.submit_sticks(lease=plant, gear_field=("bits56_57", 3))
        assert rec["delivered"] is False
        assert core.wait_ticks(3, timeout=1.0)
        with wire.lock:
            words = [w for _, w, _ in wire.words]
        assert all(read_gear_bits(w)["bits56_57"] != 2 and read_gear_bits(w)["bits54_55"] != 2 for w in words)
        assert all(JoystickState.unpack_wire(w).ly == 0.0 for w in words)
        core.release(plant)
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_restore_gear_needs_the_current_plant_lease_and_gets_the_tick_guard_and_fence() -> None:
    """Review R2: a restore-only frame is a gear-probe frame. Refused on a released lease (it used to be queued for
    the next neutral whenever nobody held motion), dropped by the tick guard, and fenced at dispatch."""
    core, link, wire, tel, _ = _sim_core()
    try:
        sport = (PostureCmd.HOLD, SpeedGear.SOFT)  # bits56_57=0: a restore the policy allows without the opt-in
        plant = core.acquire("plant", bind_task=False)
        base = await _plain_bits(core, plant)
        core.release(plant)
        t0 = time.monotonic()
        rec = await core.restore_gear(sport, lease=plant)  # released: nobody holds motion now
        assert rec["delivered"] is False and "plant lease" in rec["error"], rec
        assert core.wait_ticks(3, timeout=1.0)
        assert all(read_gear_bits(w) == base for w in _words_since(wire, t0))

        plant = core.acquire("plant", bind_task=False)
        rec = await core.restore_gear(sport, lease=plant)  # the current plant lease: it goes out
        assert rec["delivered"] and read_gear_bits(int(rec["frame_hex"], 16))["bits56_57"] == 0
        tel.robot_state = BALANCING + 1  # tick guard: robot not BALANCING
        rec = await core.restore_gear(sport, lease=plant)
        assert rec["delivered"] and read_gear_bits(int(rec["frame_hex"], 16)) == base
        assert any("gear probe field dropped: robot not BALANCING" in c for c in rec.get("clamps") or []), rec
        tel.robot_state = BALANCING

        real = link.client
        start = core._seq

        def replace_connection_at_dispatch(c: MotionCore) -> None:
            if c._cmd is not None and c._cmd.restore_gear is not None and c._cmd.seq > start:  # the next restore only
                c._pre_dispatch = None
                link.client = SimpleNamespace(motion=None)  # the connection changes between compute and send

        core._pre_dispatch = replace_connection_at_dispatch
        rec = await core.restore_gear(sport, lease=plant)
        link.client = real
        assert any(c.startswith("fence: ") for c in rec.get("clamps") or []), rec  # (the endpoint went with the connection)
        assert read_gear_bits(int(rec["frame_hex"], 16)) == base and not plant.valid
    finally:
        _close(core)


async def _submit_ok(core: MotionCore, lease: Any, field: str = "bits56_57", value: int = 0) -> dict[str, Any]:
    rec = await core.submit_sticks(lease=lease, gear_field=(field, value))
    assert rec["delivered"], rec
    return rec


@pytest.mark.asyncio
async def test_gear_field_is_dropped_on_the_deadman() -> None:
    core, _link, wire, _tel, _ = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        base = await _plain_bits(core, lease)
        rec = await _submit_ok(core, lease)
        assert read_gear_bits(int(rec["frame_hex"], 16)) == {**base, "bits56_57": 0}
        await asyncio.sleep(core.deadman_s + 0.15)  # the probe stopped re-sending
        assert _wire_bits(wire) == base
        assert any("gear probe field dropped: deadman" in c for c in core.last_sent.get("clamps") or [])
        assert lease.valid  # the lease survives; only the exempt field is gone
        core.release(lease)
    finally:
        _close(core)


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["not_balancing", "no_robot_state", "stale_telemetry"])
async def test_gear_field_needs_a_balancing_robot_on_fresh_telemetry(why: str) -> None:
    core, _link, wire, tel, state = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        base = await _plain_bits(core, lease)
        await _submit_ok(core, lease)
        assert _wire_bits(wire)["bits56_57"] == 0
        if why == "not_balancing":
            tel.robot_state = BALANCING + 1
        elif why == "no_robot_state":
            del tel.robot_state
        else:
            state["tel_problem"] = "telemetry stale (0.80s)"
        rec = await core.submit_sticks(lease=lease, gear_field=("bits56_57", 0))
        assert rec["delivered"] and read_gear_bits(int(rec["frame_hex"], 16)) == base
        reason = "telemetry: telemetry stale" if why == "stale_telemetry" else "robot not BALANCING"
        assert any(f"gear probe field dropped: {reason}" in c for c in rec.get("clamps") or []), rec
        chk = check_sent_gear(rec, {**base, "bits56_57": 0})
        assert not chk["match"] and any(reason in c for c in chk["clamps"])
        core.release(lease)
    finally:
        _close(core)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["stop", "tilt", "release"])
async def test_stop_tilt_and_release_end_the_gear_field_at_once(how: str) -> None:
    core, _link, wire, _tel, state = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        base = await _plain_bits(core, lease)
        await _submit_ok(core, lease)
        if how == "stop":
            state["stop"] += 1
        elif how == "tilt":
            state["tilt"] = True
        else:
            core.release(lease)
        assert core.wait_ticks(3, timeout=1.0)
        assert _wire_bits(wire) == base
        assert not lease.valid
        rec = await core.submit_sticks(lease=lease, gear_field=("bits56_57", 0))
        assert rec["delivered"] is False
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_the_probe_reports_a_mid_run_robot_state_change_as_clamped_not_measured() -> None:
    """MotionCore drops the field the moment the robot stops BALANCING; the probe must not report that step's
    sport_mode as a measurement (here the guard is permissive, so only the per-frame check can catch it)."""
    core, link, _wire, tel, _ = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        base = await _plain_bits(core, lease)
        writer = PlantWriter(core, lease)

        class Flaky:
            async def __call__(self, **kw: Any) -> dict[str, Any]:
                if kw.get("gear") == ("bits56_57", 0):
                    tel.robot_state = BALANCING + 1
                elif kw.get("gear") is not None:
                    tel.robot_state = BALANCING
                return await writer(**kw)

            audit_begin = getattr(writer, "audit_begin", None)  # (getattr: a behavioural RED run before the fix)
            audit = getattr(writer, "audit", None)

        res = await run_gear_probe(Flaky(), link.client, _no_guard, hold_s=0.1, **QUIET)
        core.release(lease)
        assert res["ok"] is False and res["clamped_steps"] == ["bits56_57=0"], res
        step = [s for s in res["steps"] if s["field"] == "bits56_57" and s["value"] == 0][0]
        assert any("robot not BALANCING" in c for c in step["clamps"])
        assert step["sent"]["last"] == {"hex": step["sent"]["last"]["hex"], **base}  # MotionCore's own bits went out
    finally:
        _close(core)


# --- 5. a single bad tick BETWEEN two sends (review R3) ------------------------------------------------------------------


def _once_on_a_redispatch(pred: Any, act: Any, undo: Any) -> Any:
    """A pre-dispatch hook that, exactly once, on a tick re-dispatching an already-sent command that matches `pred`
    (never the tick a writer is waiting on), runs `act`; the next tick runs `undo`."""
    st = {"armed": True, "undo": False}

    def hook(c: MotionCore) -> None:
        if st["undo"]:
            st["undo"] = False
            undo()
            c._pre_dispatch = None
            return
        cmd = c._cmd
        if st["armed"] and cmd is not None and cmd.seq <= c._processed_seq and pred(cmd):
            st["armed"] = False
            st["undo"] = True
            act()

    return hook


@pytest.mark.asyncio
async def test_one_intervening_rewritten_tick_makes_the_gear_step_inconclusive() -> None:
    core, link, _wire, _tel, _ = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        writer = PlantWriter(core, lease)
        replies: list[dict[str, Any]] = []

        class Recording:
            async def __call__(self, **kw: Any) -> dict[str, Any]:
                rec = await writer(**kw)
                replies.append({"kw": kw, "rec": rec})
                return rec

            audit_begin = getattr(writer, "audit_begin", None)  # (getattr: a behavioural RED run before the fix)
            audit = getattr(writer, "audit", None)

        ep = link.client.ucp

        def latch_edge() -> None:  # on the motor thread, between compute and compose: this very tick's word
            ep.latch_edge_ticks = 1  # MotionCore's latch rule holds bits 54-55 at HOLD for one tick

        core._pre_dispatch = _once_on_a_redispatch(lambda cmd: cmd.gear_field == ("bits54_55", 1), latch_edge, lambda: None)
        res = await run_gear_probe(Recording(), link.client, _no_guard, hold_s=0.3, **QUIET)
        core.release(lease)
        assert core._pre_dispatch is None, "the bad tick never happened"
        step = [s for s in res["steps"] if s["field"] == "bits54_55" and s["value"] == 1][0]
        # Every send the probe itself made for that step came back clean: only the audit saw the bad tick.
        assert step["frames_clamped"] == 0
        assert all(check_sent_gear(r["rec"], step["requested"])["match"] for r in replies if r["kw"].get("gear") == ("bits54_55", 1))
        assert step["clamped"] and step["dispatches_bad"] == 1 and step["dispatches"] > step["frames_sent"], step
        assert any("stand/fold latch edge" in c for c in step["clamps"]), step
        assert res["ok"] is False and res["clamped_steps"] == ["bits54_55=1"], res
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_one_intervening_undelivered_tick_makes_the_sysid_jog_inconclusive() -> None:
    core, link, wire, _tel, _ = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        writer = PlantWriter(core, lease)

        def down() -> None:
            wire.down = True

        def up() -> None:
            wire.down = False

        core._pre_dispatch = _once_on_a_redispatch(lambda cmd: abs(cmd.rx) > 0.1, down, up)
        rec = ListRecorder()
        res = await run_sysid(writer, link.client, _no_guard, [Jog("pivot_rx", rx=0.4, duration_s=0.4, settle_s=0.02)], rec,
                              limits=PlantLimits(1.0, 0.6), tick_hz=5, **QUIET)  # one send per 200 ms: ~10 ticks between
        core.release(lease)
        assert core._pre_dispatch is None, "the bad tick never happened"
        jog_frames = [r for r in rec.lines if r["type"] == "sample" and r["phase"] == "jog"]
        assert jog_frames and all(r["sent"]["delivered"] for r in jog_frames)  # every send the jog made was delivered
        assert res["ok"] is False and res["abort"] == "" and res["clamped_jogs"] == [0], res
        end = [r for r in rec.lines if r["type"] == "jog_end"][0]
        assert end["dispatches_bad"] == 1 and any("undelivered" in c for c in end["clamps"]), end
        assert analyze_run(rec.lines)["excluded_jogs"] == [0]
        assert res["jogs"] == [{"jog": 0, "dispatches": end["dispatches"], "dispatches_bad": 1, "clamped": True}]
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_a_clean_sim_sysid_jog_is_measured_with_its_dispatch_audit() -> None:
    core, link, _wire, _tel, _ = _sim_core()
    try:
        lease = core.acquire("plant", bind_task=False)
        res = await run_sysid(PlantWriter(core, lease), link.client, _no_guard, [Jog("pivot_rx", rx=0.4, duration_s=0.3, settle_s=0.02)],
                              ListRecorder(), limits=PlantLimits(1.0, 0.6), tick_hz=10, **QUIET)
        core.release(lease)
        assert res["ok"] and res["verdict"] == "measured", res
        assert res["jogs"][0]["dispatches"] >= 3 and res["jogs"][0]["dispatches_bad"] == 0
        assert _load_script("sysid").verify_result(res) == ("measured", [])
    finally:
        _close(core)


# --- 6. sysid: the same honesty for every jog frame -------------------------------------------------------------------------


def _sysid_writer(mode: str) -> Any:
    async def writer(**kw: Any) -> dict[str, Any]:
        ly = float(kw.get("ly", 0.0))
        rec: dict[str, Any] = {"delivered": True, "seq": 1, "ly": ly, "lx": 0.0, "rx": 0.0, "ry": 0.0, "roll": 0.0}
        if ly and mode == "capped":
            rec.update(ly=0.25, clamps=["speed cap 0.30 m/s (stick 0.50 -> 0.25)"])
        elif ly and mode == "silent":
            rec["ly"] = 0.0  # rewritten with no clamp name
        elif ly and mode == "gated":
            rec["gated"] = "stall: no delivered send for 140 ms"
        elif ly and mode == "dropped":
            rec.update(delivered=False, error="UCP endpoint not ready")  # review R4: no problem used to be reported
        elif ly and mode == "unconfirmed":
            rec["delivered"] = None
        elif ly and mode == "roll":
            rec["roll"] = 0.806
        return rec

    return _Audited(writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["capped", "silent", "gated", "dropped", "unconfirmed", "roll"])
async def test_sysid_with_clamped_frames_is_inconclusive_and_excluded(mode: str) -> None:
    rec = ListRecorder()
    sched = [Jog("ly_step", ly=0.5, duration_s=0.12, settle_s=0.02)]
    res = await run_sysid(_sysid_writer(mode), SimpleNamespace(telemetry=_Tel()), _no_guard, sched, rec,
                          limits=PlantLimits(1.0, 0.6), tick_hz=50, **QUIET)
    assert res["ok"] is False and res["abort"] == "" and res["inconclusive"] and res["clamped_jogs"] == [0], res
    assert res["verdict"].startswith(INCONCLUSIVE_CLAMPED)
    end = [r for r in rec.lines if r["type"] == "jog_end"][0]
    assert end["clamped_frames"] >= 1 and end["clamps"]
    assert analyze_run(rec.lines)["excluded_jogs"] == [0]


@pytest.mark.asyncio
async def test_sysid_with_exact_frames_is_measured() -> None:
    rec = ListRecorder()
    sched = [Jog("ly_step", ly=0.5, duration_s=0.12, settle_s=0.02)]
    res = await run_sysid(_sysid_writer("exact"), SimpleNamespace(telemetry=_Tel()), _no_guard, sched, rec,
                          limits=PlantLimits(1.0, 0.6), tick_hz=50, **QUIET)
    assert res["ok"] and res["verdict"] == "measured" and res["clamped_jogs"] == []


def test_check_sent_axes() -> None:
    exact = {"delivered": True, "ly": 0.5, "lx": 0.0, "rx": 0.0, "ry": 0.0, "roll": 0.0}
    assert check_sent_axes(exact, {"ly": 0.5, "lx": 0.0, "rx": 0.0}) == []
    assert check_sent_axes({"delivered": True, "ly": 0.5}, {"ly": 0.5}) == [f"{k} not reported by the transport" for k in ("lx", "rx", "ry", "roll")]
    # Review R4: a frame that did not (provably) leave is no measurement evidence.
    assert check_sent_axes({**exact, "delivered": False, "error": "no endpoint"}, {"ly": 0.5}) == ["frame not delivered (no endpoint)"]
    assert check_sent_axes({**exact, "delivered": None}, {"ly": 0.5}) == ["frame not delivered (delivery not confirmed)"]
    assert check_sent_axes({}, {"ly": 0.5}) == ["no transport record"]
    word = JoystickState(ly=0.5, roll=0.806).pack_wire()  # the wire word wins over the reported floats
    assert check_sent_axes({**exact, "frame_hex": f"0x{word:016X}"}, {"ly": 0.5}) == ["roll sent +0.806, requested +0.000"]


def test_auto_jump_nav_flag_is_never_probed_by_default() -> None:
    """bits 56-57 = 2 is the physical firmware's auto-jump nav flag (sdk_protocol); the simulator probes it only on
    request, and the physical robot is never probed at all."""
    from beni_droid.plant_id import gear_probe_plan, physical_hazard_name
    from beni_droid.sdk_protocol import NAV_FLAG_AUTO_JUMP

    assert physical_hazard_name("bits56_57", NAV_FLAG_AUTO_JUMP) == "nav_flag auto_jump"
    assert gear_field_refusal("bits56_57", NAV_FLAG_AUTO_JUMP, physical=True) == GEAR_PROBE_PHYSICAL_DISABLED
    assert gear_field_refusal("bits56_57", NAV_FLAG_AUTO_JUMP, physical=False, allow_posture_transition=True) == ""
    steps = {(s.field, s.value) for s in gear_probe_plan()}
    assert ("bits56_57", NAV_FLAG_AUTO_JUMP) not in steps and ("bits56_57", 0) in steps and ("bits56_57", 1) in steps
    assert ("bits56_57", NAV_FLAG_AUTO_JUMP) in {(s.field, s.value) for s in gear_probe_plan(include_posture_transitions=True)}


# --- 7. the CLIs: an unverified ok is not "OK — measured" (review R6) -----------------------------------------------------


class _FakePlantClient:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result

    def post(self, _path: str, _body: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "started": True}

    def wait(self, on_log: Any = None) -> dict[str, Any]:
        return {"running": False, "result": self.result}

    def fetch_run(self, _name: str) -> bytes:
        return b""

    def close(self) -> None:
        pass


@pytest.mark.parametrize("result", [{"ok": True, "abort": ""},  # what an older service returns
                                    {"ok": True, "abort": "", "verdict": "measured", "baseline": {}, "steps": []},
                                    {"ok": True, "abort": "", "verdict": "measured", "baseline": {"frames_sent": 3, "clamped": False},
                                     "steps": [{"field": "bits56_57", "value": 0, "clamped": False, "frames_sent": 3}]}])
def test_gear_probe_cli_calls_an_ok_without_wire_evidence_unverified(result: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    gp = _load_script("gear_probe")
    monkeypatch.setattr(gp.PlantClient, "from_args", staticmethod(lambda *_a: _FakePlantClient(result)))
    assert gp.main(["--execute", "--url", "http://127.0.0.1:8495", "--allow-simulator"]) == gp.EXIT_UNVERIFIED
    out = capsys.readouterr().out
    assert "UNVERIFIED" in out and "OK — measured" not in out


@pytest.mark.parametrize("result", [{"ok": True, "abort": "", "jogs_run": 2},  # what an older service returns
                                    {"ok": True, "abort": "", "verdict": "measured", "jogs_run": 2, "clamped_jogs": []},
                                    {"ok": True, "abort": "", "verdict": "measured", "jogs_run": 1, "clamped_jogs": [],
                                     "jogs": [{"jog": 0, "dispatches": 0, "dispatches_bad": 0, "clamped": False}]}])
def test_sysid_cli_calls_an_ok_without_wire_evidence_unverified(result: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    sy = _load_script("sysid")
    monkeypatch.setattr(sy.PlantClient, "from_args", staticmethod(lambda *_a: _FakePlantClient(result)))
    assert sy.main(["run", "--surface", "sim", "--execute", "--url", "http://127.0.0.1:8495", "--allow-simulator", "--no-vloc"]) == sy.EXIT_UNVERIFIED
    out = capsys.readouterr().out
    assert "UNVERIFIED" in out and "OK — measured" not in out


def test_clis_pass_a_verified_measurement() -> None:
    gp, sy = _load_script("gear_probe"), _load_script("sysid")
    step = {"sent": {"last": {"hex": "0x1"}}, "frames_sent": 3, "dispatches": 7, "dispatches_bad": 0, "clamped": False}
    assert gp.verify_result({"ok": True, "verdict": "measured", "baseline": step, "steps": [{"field": "bits56_57", "value": 0, **step}]}) \
        == ("measured", [])
    assert gp.verify_result({"ok": False, "verdict": "aborted: STOP"})[0] == "not ok"
    jogs = [{"jog": 0, "dispatches": 9, "dispatches_bad": 0, "clamped": False}]
    assert sy.verify_result({"ok": True, "verdict": "measured", "jogs_run": 1, "jogs": jogs}) == ("measured", [])
    assert sy.verify_result({"ok": False, "verdict": f"{INCONCLUSIVE_CLAMPED} (jogs [0])"})[0] == "not ok"


# --- 8. round 2: echoes under the plant lease (R1) and the stand/fold latch vs the plant pin (R2) ---------------------


PLANT_ECHO_PENDING = "is not yet MotionCore's own neutral plant word"  # (literal: a behavioural RED run before the fix)
PIN_LATCH_HOLD = "plant pin: bits 54-55 held at HOLD by the stand/fold latch"


def _on_motor(core: MotionCore, fn: Any) -> Any:
    """Run `fn()` on the motor loop, where ticks AND nebi's echoes (ACK/heartbeat) run: atomic with both."""
    import concurrent.futures

    fut: concurrent.futures.Future[Any] = concurrent.futures.Future()

    def _run() -> None:
        try:
            fut.set_result(fn())
        except BaseException as exc:  # re-raised in the caller
            fut.set_exception(exc)

    core.motor_loop().call_soon_threadsafe(_run)
    return fut.result(2.0)


def _tick_sns(core: MotionCore, ep: Any) -> set[int]:
    """Record the channel-0 sn of every word a MotionCore tick delivered (everything else on channel 0 is an echo)."""
    sns: set[int] = set()
    orig = ep.send_word

    def _send(word: int) -> bool:
        ok = orig(word)
        if ok and ep.last_sent_sn is not None:
            sns.add(int(ep.last_sent_sn))
        return ok

    ep.send_word = _send
    return sns


def _in_window(sn: int, lo: int, hi: int) -> bool:
    return ((sn - lo) & 0xFFFF) < ((hi - lo) & 0xFFFF)


@pytest.mark.asyncio
async def test_receiver_gets_only_motion_cores_own_bits_under_the_physical_plant_lease_ticks_and_echoes() -> None:
    """Review round 2 R1: nebi's ACKs/heartbeats echo the session word last put on the wire. MotionCore switched the nav
    flag 2 -> 1 and granted the plant lease at once; an ACK before the next tick still carried nav flag 2 under the
    lease. Now the lease is admitted only once the echo word already is MotionCore's own neutral pinned word, so no
    word the RECEIVER gets under the lease (ticks and echoes, told apart by sn) carries anything else."""
    core, link, wire, _tel, _ = _owner_core(physical=True)
    try:
        ep, robot = link.client.ucp, wire.robot
        sess = ep.inner.session
        assert core.set_nav_flag(2, conn_gen=1) is not None  # (no plant lease may start on it: auto-jump)
        assert core.wait_ticks(3, timeout=1.0)
        assert read_gear_bits(sess.joystick_word)["bits56_57"] == 2  # the word nebi echoes now
        tick_sns = _tick_sns(core, ep)
        robot.flood(500.0)  # the robot's reliable video: an ACK echo from the client for every segment

        def grant(switch: bool) -> tuple[Any, int, str]:
            # Atomic on the motor loop (no tick, no echo in between): [nav flag back to 1,] the plant lease, and at
            # once an ACK echo, before any tick could refresh the session word.
            if switch:
                assert core.set_nav_flag(1, conn_gen=1) is not None
            lease, why = core.try_acquire("plant", bind_task=False)
            sn0 = int(sess.unrel_sn)  # the first channel-0 sn sent from here on
            sess.send_ack_only()
            return lease, sn0, why

        lease, sn0, first_why = _on_motor(core, lambda: grant(True))
        deadline = time.monotonic() + 1.0
        while lease is None:  # what `acquire_plant` does: retry once a tick has put MotionCore's own word out
            assert time.monotonic() < deadline and PLANT_ECHO_PENDING in first_why, first_why
            await asyncio.sleep(core.period)
            lease, sn0, _why = _on_motor(core, lambda: grant(False))
        res = await run_sysid(PlantWriter(core, lease), link.client, _no_guard, [Jog("pivot_lx", lx=0.4, duration_s=0.3, settle_s=0.05)],
                              ListRecorder(), limits=PlantLimits(1.0, 0.6), tick_hz=10, **QUIET)
        sn1 = _on_motor(core, lambda: (core.release(lease), int(sess.unrel_sn))[1])
        assert robot.wait_for(lambda: any(((a.sn - sn1) & 0xFFFF) < 0x8000 for a in robot.snapshot()), 1.0)
        robot.stop_flood()
        under = [a for a in robot.snapshot() if _in_window(a.sn, sn0, sn1)]
        echoes = [a for a in under if a.sn not in tick_sns]
        ticks = [a for a in under if a.sn in tick_sns]
        bad = [(a.sn, "echo" if a.sn not in tick_sns else "tick", hex(a.word), read_gear_bits(a.word)) for a in under
               if read_gear_bits(a.word) != OWN_BITS]
        assert not bad, bad  # no nav flag 2, no FOLD, nothing but MotionCore's own bits 54-57, ticks and echoes alike
        assert echoes and ticks, (len(echoes), len(ticks))
        assert any(abs(a.state.lx) > 0.3 for a in ticks)  # the jog really went out
        assert res["ok"] and res["verdict"] == "measured", res
        assert PLANT_ECHO_PENDING in first_why, first_why  # refused while the echo word still carried nav flag 2
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_acquire_plant_waits_boundedly_for_motion_cores_own_echo_word() -> None:
    """R1: the plant lease waits (bounded) for one tick to put MotionCore's own neutral word on the endpoint; if no tick
    can (link down), it is refused after the bound, never granted on the stale word."""
    core, link, wire, _tel, _ = _owner_core(physical=True)
    try:
        sess = link.client.ucp.inner.session
        assert core.set_nav_flag(2, conn_gen=1) is not None
        assert core.wait_ticks(3, timeout=1.0)
        with core._lock:  # no tick in between: the echo word still carries nav flag 2
            assert core.set_nav_flag(1, conn_gen=1) is not None
            with pytest.raises(LeaseDenied, match=PLANT_ECHO_PENDING):
                core.acquire("plant", bind_task=False)
        lease = await core.acquire_plant(bind_task=False)
        assert core.lease_valid(lease) and read_gear_bits(sess.joystick_word) == OWN_BITS
        core.release(lease)
        # Link down: no tick reaches the session word, so the wait ends in a refusal.
        assert core.set_nav_flag(2, conn_gen=1) is not None
        assert core.wait_ticks(3, timeout=1.0)
        wire.down = True
        with core._lock:
            assert core.set_nav_flag(1, conn_gen=1) is not None
        t0 = time.monotonic()
        with pytest.raises(LeaseDenied, match=PLANT_ECHO_PENDING):
            await core.acquire_plant(bind_task=False, settle_s=0.1)
        assert time.monotonic() - t0 < 0.5
    finally:
        _close(core)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["latch", "edge"])
async def test_physical_plant_lease_is_refused_while_the_latch_holds_bits_54_55(how: str) -> None:
    """Review round 2 R2: with the fold latch set (or a latch edge in progress) MotionCore must send HOLD on bits 54-55,
    so a plant frame can never carry its own STANDARD: the rig used to send (0, 1) and report "measured". The latch's
    HOLD stays mandatory; the physical plant lease is refused instead, even with telemetry BALANCING."""
    core, link, wire, tel, _ = _owner_core(physical=True)
    try:
        ep = link.client.ucp
        assert tel.robot_state == BALANCING
        _on_motor(core, lambda: setattr(ep, "wire_latch", 1) if how == "latch" else setattr(ep, "latch_edge_ticks", 10_000))
        assert core.wait_ticks(3, timeout=1.0)
        assert read_gear_bits(wire.words[-1][1])["bits54_55"] == 0  # the latch rule: HOLD
        assert "stand the robot first" in core.plant_bits_problem()  # what the plant service's refusal reports
        with pytest.raises(LeaseDenied, match="bits 54-55 are held at HOLD"):
            core.acquire("plant", bind_task=False)
        with pytest.raises(LeaseDenied, match="bits 54-55 are held at HOLD"):
            await core.acquire_plant(bind_task=False)
        assert core.lease_valid(core.acquire("manual", bind_task=False))  # nothing else is affected
    finally:
        _close(core)


@pytest.mark.asyncio
async def test_a_mid_run_latch_hold_is_a_bad_dispatch_and_ends_the_physical_plant_lease() -> None:
    """R2: if the latch starts holding bits 54-55 at HOLD during a jog, the HOLD still goes out (mandatory and safe), but
    that dispatch is audited bad, the plant lease ends, and the jog is never measured or calibrated."""
    core, link, wire, _tel, _ = _owner_core(physical=True)
    try:
        ep = link.client.ucp
        lease = core.acquire("plant", bind_task=False)

        def latch_edge() -> None:  # on the motor thread, between compute and compose: this very tick's word
            ep.latch_edge_ticks = 1

        core._pre_dispatch = _once_on_a_redispatch(lambda cmd: abs(cmd.lx) > 0.1, latch_edge, lambda: None)
        t0 = time.monotonic()
        rec = ListRecorder()
        res = await run_sysid(PlantWriter(core, lease), link.client, _no_guard, [Jog("pivot_lx", lx=0.4, duration_s=0.4, settle_s=0.02)],
                              rec, limits=PlantLimits(1.0, 0.6), tick_hz=5, **QUIET)
        core._pre_dispatch = None
        assert any(read_gear_bits(w)["bits54_55"] == 0 for w in _words_since(wire, t0))  # the latch's HOLD went out
        assert PIN_LATCH_HOLD in (lease.revoked or ""), lease.revoked
        assert res["ok"] is False and res["verdict"] != "measured", res
        end = [r for r in rec.lines if r["type"] == "jog_end"][0]
        assert end["dispatches_bad"] >= 1 and any(PIN_LATCH_HOLD in c for c in end["clamps"]), end
        assert analyze_run(rec.lines)["excluded_jogs"] == [0]
        assert _load_script("sysid").verify_result(res)[0] != "measured"
    finally:
        _close(core)
