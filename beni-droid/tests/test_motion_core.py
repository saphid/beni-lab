"""MotionCore unit tests: plant inverse, deadman, slew, leases, safety clamps, unshaped mode, the tick thread."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from beni_droid import motion_core as mc
from beni_droid.motion_core import (
    ACCEL_MPS2,
    DECEL_MPS2,
    Curve,
    Lease,
    LeaseDenied,
    MotionCore,
    PlantTable,
    SurfacePlant,
    people_translation_veto,
)


class RecordingSink:
    def __init__(self) -> None:
        self.writes: list[tuple[float, mc.Frame]] = []
        self.lock = threading.Lock()

    def write(self, frame: mc.Frame, **_kw: Any) -> dict[str, Any]:
        with self.lock:
            self.writes.append((time.monotonic(), frame))
        return {"t": frame.t, "ly": frame.ly, "lx": frame.lx, "rx": frame.rx, "delivered": True, "seq": frame.seq}

    def frames(self) -> list[mc.Frame]:
        with self.lock:
            return [f for _, f in self.writes]


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class _GeoProxy:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    def __call__(self, x: float, y: float, room: str) -> tuple[bool, str]:
        return self.state["geo"](x, y, room)


def _core(**kw: Any) -> tuple[MotionCore, RecordingSink, dict[str, Any]]:
    state: dict[str, Any] = {"tilt": False, "stop": 0, "conn": 0, "physical": True, "targets": [], "surface": ("hardwood", 0),
                             "geo_on": False, "pose": (0.0, 0.0, 0.0, True, "lounge"), "geo": lambda x, y, room: (True, "")}
    sink = RecordingSink()
    defaults: dict[str, Any] = dict(
        link=SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=True),
        sink=sink,
        tilt_locked=lambda: state["tilt"],
        stop_gen=lambda: state["stop"],
        conn_gen=lambda: state["conn"],
        is_physical=lambda: state["physical"],
        targets=lambda: state["targets"],
        surface=lambda: state["surface"],
        geofence_enabled=lambda: state["geo_on"],
        pose=lambda: state["pose"],
        geofence=_GeoProxy(state),
    )
    defaults.update(kw)
    core = MotionCore(**defaults)
    return core, sink, state


def _own_bits(core: MotionCore, conn_gen: int = 0) -> None:
    """Like robot_link on a physical connect: MotionCore's own gear/nav bits (a physical plant lease needs them)."""
    assert core.set_gear("standard", conn_gen=conn_gen) is not None and core.set_nav_flag(1, conn_gen=conn_gen) is not None


def _person(cx: float | None, d: float) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, distance_m=d)


# ---------------------------------------------------------------------------
# Plant inverse
# ---------------------------------------------------------------------------


def test_curve_deadband_gain_interpolation() -> None:
    c = Curve.from_pairs([(0.3, 0.0), (0.5, 0.03), (0.6, 0.04), (0.8, 0.15), (1.0, 0.25)], responsive=0.03)
    assert c.deadband == 0.3
    assert c.forward(0.2) == 0.0 and c.forward(0.3) == 0.0
    assert c.forward(0.7) == pytest.approx(0.095)  # midway between 0.6 -> 0.04 and 0.8 -> 0.15
    s, sat = c.inverse(0.20)
    assert s == pytest.approx(0.9) and not sat
    for v in (0.04, 0.1, 0.15, 0.22):
        assert c.forward(c.inverse(v)[0]) == pytest.approx(v)
    # Dead-zone compensation: a creep the plant cannot do snaps up to the smallest measured response or to 0.
    assert c.inverse(0.02)[0] == pytest.approx(0.5)
    assert c.inverse(0.01)[0] == 0.0
    # Saturation beyond the table
    assert c.inverse(0.4) == (1.0, True)


def test_curve_without_dead_zone_is_linear_from_zero() -> None:
    sim = PlantTable.load(None).surfaces["sim"]
    assert sim.forward.deadband == 0.0 and sim.forward.min_response == 0.0
    assert sim.ly_for(0.4)[0] == pytest.approx(0.2)  # 2 m/s per unit stick
    assert sim.ly_for(0.01)[0] == pytest.approx(0.005)  # no dead-zone snap without a dead zone
    assert sim.turn_mag_for(45.0, rolling=False)[0] == pytest.approx(0.5)


def test_curve_enforces_monotone_and_handles_noise() -> None:
    c = Curve.from_pairs([(0.4, 0.2), (0.6, 0.15), (0.8, 0.3), (0.8, 0.5), (0.8, 0.31)])
    stick = [p[0] for p in c.points]
    resp = [p[1] for p in c.points]
    assert stick == sorted(stick) and resp == sorted(resp)
    assert c.forward(0.8) == pytest.approx(0.31)  # median of repeated measurements


def test_rug_plant_matches_measurements() -> None:
    rug = PlantTable.load(None).surfaces["rug"]
    assert rug.provisional
    assert rug.forward.forward(0.5) == pytest.approx(0.03)
    assert rug.forward.forward(1.0) == pytest.approx(0.25)
    assert rug.pivot.forward(0.8) == pytest.approx(9.0)
    # A 20 deg/s pivot needs a big stick on the rug, but a rolling turn bites far harder.
    piv, _ = rug.turn_mag_for(20.0, rolling=False)
    roll, _ = rug.turn_mag_for(20.0, rolling=True)
    assert 0.85 < piv < 1.0
    assert roll == pytest.approx(20.0 / 60.0)
    # 3 deg/s is below plant_id's 5 deg/s "responsive" bar: 0.6 is still dead zone, 0.8 (9 deg/s) the first live stick.
    assert rug.pivot.deadband == pytest.approx(0.6)
    assert rug.pivot.inverse(3.0)[0] == 0.0
    assert rug.pivot.inverse(6.0)[0] == pytest.approx(0.8)


def test_surface_plant_from_analyzer_table() -> None:
    from beni_droid.plant_id import analyze_run

    lines: list[dict[str, Any]] = [{"type": "header", "surface": "tile"}]
    jog = 0
    t = 0.0
    for stick, speed in ((0.3, 0.0), (0.5, 0.2), (1.0, 0.6)):
        lines.append({"type": "jog_start", "jog": jog, "t": t, "spec": {"kind": "ly_step", "ly": stick, "lx": 0.0, "rx": 0.0},
                      "sent": {"ly": stick, "lx": 0.0, "rx": 0.0}})
        for i in range(30):
            ts = t + i * 0.05
            lines.append({"type": "sample", "t": ts, "phase": "jog", "odom": speed * i * 0.05, "vel": speed, "sent": {"delivered": True}})
        lines.append({"type": "jog_end", "jog": jog, "t": t + 1.5, "settled": True, "neutral_delivered": True,
                      "dispatches": 30, "dispatches_bad": 0})
        jog += 1
        t += 5.0
    table = analyze_run(lines)
    plant = SurfacePlant.from_table("tile", table, provisional=False)
    assert not plant.provisional
    assert plant.forward.forward(1.0) == pytest.approx(0.6, abs=0.01)
    assert plant.ly_for(0.4)[0] == pytest.approx(0.75, abs=0.02)
    pt = PlantTable.from_dict(table)
    assert pt.select("tile").name == "tile"


def test_plant_table_load_override_and_select(tmp_path: Any) -> None:
    base = PlantTable.load(tmp_path)
    assert base.provisional and set(base.surfaces) >= {"rug", "hard", "sim"}
    assert base.select("grey sculpted rug").name == "rug"
    assert base.select("cream tiles").name == "hard"
    assert base.select("cream tiles", gait_tier=1).name == "rug"
    assert base.select("anything", simulator=True).name == "sim"
    measured = {"surface": "rug", "stick_to_speed": [{"ly": 0.4, "speed_mps": 0.0}, {"ly": 0.6, "speed_mps": 0.1}, {"ly": 1.0, "speed_mps": 0.3}],
                "stick_to_turn": {"lx": [{"lx": 0.5, "turn_dps": 0.0}, {"lx": 1.0, "turn_dps": 40.0}]}}
    (tmp_path / "plant_table.json").write_text(json.dumps(measured))
    pt = PlantTable.load(tmp_path)
    assert pt.surfaces["rug"].forward.forward(1.0) == pytest.approx(0.3)
    assert not pt.surfaces["rug"].provisional and pt.surfaces["hard"].provisional
    (tmp_path / "plant_table.json").write_text("{not json")
    assert PlantTable.load(tmp_path).surfaces["rug"].provisional  # broken file: defaults, no crash


def test_target_maps_through_plant_inverse_and_channels() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    st["surface"] = ("rug", 0)
    lease = core.acquire("nav", bind_task=False)
    for _ in range(40):
        clk.t += 0.02
        assert core.set_target(0.0, 30.0, lease=lease)  # pivot left at the rug table's max
        f = core.step()
    assert f.ly == 0.0 and f.rx == 0.0  # physical: steering on lx
    assert f.lx == pytest.approx(-1.0)  # +omega (left) = negative turn stick with yaw_sign 1
    st["physical"] = False
    clk.t += 0.02
    f = core.step()
    assert f.lx == 0.0 and f.rx == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Deadman and slew (deterministic, fake clock)
# ---------------------------------------------------------------------------


def test_slew_limits_acceleration_and_deceleration() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    st["surface"] = ("hard", 0)
    lease = core.acquire("nav", bind_task=False)
    core.set_target(0.4, 0.0, lease=lease)
    vs = []
    for _ in range(30):
        clk.t += 0.02
        core.set_target(0.4, 0.0, lease=lease)
        vs.append(core.step().v_cmd)
    steps = [b - a for a, b in zip(vs, vs[1:], strict=False)]
    assert max(steps) <= ACCEL_MPS2 * 0.02 + 1e-9
    assert vs[-1] == pytest.approx(0.4)
    core.set_target(0.0, 0.0, lease=lease)
    clk.t += 0.02
    v1 = core.step().v_cmd
    assert 0.4 - v1 == pytest.approx(DECEL_MPS2 * 0.02)


def test_deadman_ramps_target_to_neutral() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    lease = core.acquire("nav", bind_task=False)
    for _ in range(40):
        clk.t += 0.02
        core.set_target(0.3, 20.0, lease=lease)
        core.step()
    assert core.last_frame.v_cmd == pytest.approx(0.3)
    clk.t += 0.25
    assert core.step().v_cmd == pytest.approx(0.3)  # still fresh (< 300 ms)
    clk.t += 0.06
    f = core.step()
    assert "deadman" in f.clamps and f.v_cmd < 0.3  # ramping down, not a cliff
    for _ in range(30):
        clk.t += 0.02
        f = core.step()
    assert f.is_neutral and f.v_cmd == 0.0 and f.omega_cmd == 0.0
    assert lease.valid  # the deadman stops motion; it does not revoke the lease


def test_deadman_drops_raw_sticks_immediately() -> None:
    clk = Clock()
    core, _, _ = _core(clock=clk)
    lease = core.acquire("drive", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5, turn=0.3)
    clk.t += 0.02
    assert core.step().ly == 0.5
    clk.t += 0.31
    f = core.step()
    assert f.is_neutral and "deadman" in f.clamps


# ---------------------------------------------------------------------------
# Leases
# ---------------------------------------------------------------------------


def test_lease_acquire_preempt_revoke_rules() -> None:
    core, _, st = _core()
    nav = core.acquire("nav", bind_task=False)
    with pytest.raises(LeaseDenied, match="nav owns motion"):
        core.acquire("drive", bind_task=False)
    with pytest.raises(LeaseDenied, match="exclusive"):
        core.acquire("plant", bind_task=False)
    drive = core.acquire("drive", bind_task=False, preempt=True)  # explicit autonomy handover
    assert not nav.valid and "preempted by drive" in nav.revoked and drive.valid
    manual = core.acquire("manual", bind_task=False)  # manual drive preempts autonomy
    assert not drive.valid and manual.valid
    assert not core.set_target(0.2, 0.0, lease=drive)  # a stale lease can no longer command
    with pytest.raises(LeaseDenied):
        core.acquire("nav", bind_task=False, preempt=True)  # autonomy can never preempt manual
    core.release(manual)
    _own_bits(core)
    plant = core.acquire("plant", bind_task=False)
    with pytest.raises(LeaseDenied, match="plant owns motion"):
        core.acquire("nav", bind_task=False, preempt=True)  # nor an exclusive plant run
    manual2 = core.acquire("manual", bind_task=False)
    assert not plant.valid and manual2.valid
    st["stop"] += 1  # STOP: every lease taken before it is dead
    assert not manual2.valid and "STOP" in manual2.why_invalid
    fresh = core.acquire("nav", bind_task=False)
    st["conn"] += 1  # reconnect
    assert not fresh.valid and "connection" in fresh.why_invalid
    lease = core.acquire("nav", bind_task=False)
    st["tilt"] = True
    assert not lease.valid
    with pytest.raises(LeaseDenied, match="tilt"):
        core.acquire("manual", bind_task=False)


def test_revoke_all_and_manual_linger() -> None:
    core, _, _ = _core()
    manual = core.acquire("manual", bind_task=False, linger_s=2.0)
    core.revoke_all("STOP")
    assert not manual.valid and manual.revoked == "STOP"
    # After manual drive ends, EVERY lower-priority owner waits out the 2 s linger (enforced centrally, R4)...
    for owner in ("patrol", "drive", "nav", "plant"):
        with pytest.raises(LeaseDenied, match="manual drive within"):
            core.acquire(owner, bind_task=False, preempt=True)
    assert "manual drive within" in core.owner_reason()
    assert "manual drive within" in core.arbitration_refusal("drive")
    # ...the operator can take it straight back...
    again = core.acquire("manual", bind_task=False, linger_s=2.0)
    core.release(again)
    # ...and once the linger has passed, autonomy may acquire again.
    core._linger_until = time.monotonic() - 0.01
    assert core.acquire("drive", bind_task=False).valid


@pytest.mark.asyncio
async def test_task_bound_lease_ends_with_its_task() -> None:
    core, _, _ = _core()
    box: dict[str, Lease] = {}

    async def _owner() -> None:
        box["lease"] = core.acquire("drive")

    await asyncio.create_task(_owner())
    assert not box["lease"].valid and "task finished" in box["lease"].why_invalid
    assert core.acquire("nav", bind_task=False).valid  # a finished task never blocks the next producer
    core.close()


@pytest.mark.asyncio
async def test_scope_nests_and_releases() -> None:
    core, _, _ = _core()
    with core.scope("drive") as outer:
        with core.scope("drive") as inner:
            assert inner is outer
            core.set_sticks(lease=inner, ly=0.4)
        assert outer.valid  # nested exit only holds neutral
        assert core._cmd is not None and core._cmd.ly == 0.0
    assert not outer.valid
    assert mc.ambient_lease() is None
    core.close()


# ---------------------------------------------------------------------------
# Safety clamps
# ---------------------------------------------------------------------------


def test_tilt_clamp_neutralizes_and_revokes() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    lease = core.acquire("manual", bind_task=False)
    core.set_sticks(lease=lease, ly=0.6, turn=0.5)
    clk.t += 0.02
    assert not core.step().is_neutral
    st["tilt"] = True
    clk.t += 0.02
    f = core.step()
    assert f.is_neutral and "tilt/pickup interlock" in f.clamps
    st["tilt"] = False
    assert not lease.valid and not core.set_sticks(lease=lease, ly=0.6)


def test_stop_generation_clamp() -> None:
    clk = Clock()
    core, sink, st = _core(clock=clk)
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.6)
    st["stop"] += 1  # someone bumped _stop_gen without calling revoke_all
    clk.t += 0.02
    f = core.step()
    # the motor loop's own tick may have applied the clamp first: either way the frame is neutral, the reason logged
    assert f.is_neutral and any("STOP" in c for fr in sink.frames() for c in fr.clamps) and not lease.valid


def test_speed_cap_on_targets_and_raw_sticks() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk, speed_cap_mps=0.3)
    st["surface"] = ("hard", 0)
    lease = core.acquire("nav", bind_task=False)
    for _ in range(60):
        clk.t += 0.02
        core.set_target(0.9, 0.0, lease=lease)
        f = core.step()
    assert f.v_cmd == pytest.approx(0.3) and any("speed cap" in c for c in f.clamps)
    hard = core.plant.surfaces["hard"]
    assert hard.forward.forward(abs(f.ly)) <= 0.3 + 1e-6
    core.set_sticks(lease=lease, ly=1.0)
    clk.t += 0.02
    f = core.step()
    assert hard.forward.forward(f.ly) == pytest.approx(0.3, abs=1e-6) and any("speed cap" in c for c in f.clamps)
    # A plant lease may raise its own cap, but never above the hard maximum.
    core.release(lease)
    _own_bits(core)
    plant = core.acquire("plant", bind_task=False, speed_cap_mps=5.0)
    assert plant.speed_cap_mps == mc.HARD_MAX_SPEED_MPS


def test_people_rule_is_strict_and_unified() -> None:
    ahead = _person(0.5, 2.0)
    assert "travel cone" in people_translation_veto([ahead], +1)
    assert people_translation_veto([ahead], -1) == ""  # backing away from a seen person
    assert "within 1.40" in people_translation_veto([_person(0.95, 1.2)], -1)  # close: blocks both ways
    assert "within 1.40" in people_translation_veto([_person(0.95, 0.0)], +1)  # unknown distance counts as close
    assert people_translation_veto([_person(0.95, 2.0)], +1) == ""  # ~40 deg off-axis, not close
    assert "no rear sensing" in people_translation_veto([_person(None, 2.5)], -1)
    assert people_translation_veto([{"label": "pet", "cx": 0.5, "distance_m": 0.5}], +1) == ""
    assert people_translation_veto([ahead], 0) == ""  # turning in place is never vetoed


def test_people_clamp_blocks_translation_not_rotation() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    st["targets"] = [_person(0.5, 2.0)]
    lease = core.acquire("nav", bind_task=False)
    for _ in range(20):
        clk.t += 0.02
        core.set_target(0.3, 25.0, lease=lease)
        f = core.step()
    assert f.ly == 0.0 and f.v_cmd == 0.0 and f.lx != 0.0
    assert any(c.startswith("people:") for c in f.clamps)
    core.set_sticks(lease=lease, ly=0.6, turn=0.4)
    clk.t += 0.02
    f = core.step()
    assert f.ly == 0.0 and f.lx == pytest.approx(0.4)
    core.set_sticks(lease=lease, ly=-0.6)  # backing away is allowed, at the people-near speed cap
    clk.t += 0.02
    f = core.step()
    assert f.ly < -0.3 and core.plant.surfaces["hard"].forward.forward(abs(f.ly)) == pytest.approx(mc.PEOPLE_SPEED_CAP_MPS)


def test_geofence_clamp_projection_and_fail_closed() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    st["geo_on"] = True
    seen: list[tuple[float, float, str]] = []

    def geo(x: float, y: float, room: str) -> tuple[bool, str]:
        seen.append((x, y, room))
        return (x < 0.2, "outside the fence")

    st["geo"] = geo
    lease = core.acquire("nav", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    clk.t += 0.02
    f = core.step()
    assert f.ly == 0.0 and "geofence: outside the fence" in f.clamps
    assert seen[-1] == pytest.approx((0.35, 0.0, "lounge"))  # projected 0.35 m along the heading
    core.set_sticks(lease=lease, ly=-0.5)
    clk.t += 0.02
    assert core.step().ly == -0.5  # backward stays inside
    st["pose"] = (0.0, 0.0, 0.0, False, "lounge")
    core.set_sticks(lease=lease, ly=-0.5)
    clk.t += 0.02
    assert "no localized pose" in " ".join(core.step().clamps)
    st["pose"] = (0.0, 0.0, 0.0, True, "unknown")
    core.set_sticks(lease=lease, ly=-0.5)
    clk.t += 0.02
    assert core.step().ly == 0.0
    st["geo_on"] = False  # disabled: no fail-closed on an unknown pose (the check itself allows when disabled)
    st["pose"] = (0.0, 0.0, 0.0, False, "")
    core.set_sticks(lease=lease, ly=0.5)
    clk.t += 0.02
    assert core.step().ly == 0.5


# ---------------------------------------------------------------------------
# Unshaped (plant) mode
# ---------------------------------------------------------------------------


def test_unshaped_mode_is_raw_but_leased_and_clamped() -> None:
    clk = Clock()
    core, _, st = _core(clock=clk)
    st["surface"] = ("rug", 0)
    _own_bits(core)
    plant = core.acquire("plant", bind_task=False, speed_cap_mps=0.6)
    core.set_sticks(lease=plant, ly=0.7, lx=0.0, rx=0.0)
    clk.t += 0.02
    f = core.step()
    assert f.ly == pytest.approx(0.7)  # no plant inverse, no slew, no dead-zone lift
    assert f.force_safe_posture
    core.set_sticks(lease=plant, ly=0.0, lx=0.6)
    clk.t += 0.02
    f = core.step()
    assert (f.ly, f.lx, f.rx) == (0.0, pytest.approx(0.6), 0.0)
    st["targets"] = [_person(0.5, 1.0)]
    core.set_sticks(lease=plant, ly=0.7)
    clk.t += 0.02
    assert core.step().ly == 0.0  # the people rule still applies
    other = Lease(owner="plant", priority=2, exclusive=True, stop_gen=0, conn_gen=0, task=None, core=core)
    assert not core.set_sticks(lease=other, ly=0.5)  # a lease the core did not grant is refused


@pytest.mark.asyncio
async def test_submit_sticks_waits_for_the_written_frame() -> None:
    core, sink, _ = _core()
    _own_bits(core)
    lease = core.acquire("plant", bind_task=False)
    rec = await core.submit_sticks(lease=lease, ly=0.3)
    assert rec["delivered"] is True and rec["ly"] == pytest.approx(0.3)
    assert sink.frames()[-1].ly == pytest.approx(0.3)
    core.release(lease)
    rec = await core.submit_sticks(lease=lease, ly=0.3)
    assert rec["delivered"] is False and "lease" in rec["error"]
    core.close()


# ---------------------------------------------------------------------------
# The thread: timing, blocked event loop, STOP latency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_thread_keeps_ticking_and_deadman_fires_while_loop_is_blocked() -> None:
    core, sink, _ = _core()
    lease = core.acquire("manual", bind_task=False)
    core.set_sticks(lease=lease, ly=0.5)
    await asyncio.sleep(0.2)
    t_cmd = time.monotonic()
    core.set_sticks(lease=lease, ly=0.5)
    time.sleep(1.0)  # noqa: ASYNC251 -- deliberately block the asyncio loop for a full second
    writes = [(t, f) for t, f in sink.writes if t >= t_cmd]
    assert writes, "the thread wrote nothing while the loop was blocked"
    stats = core.stats.summary()
    assert stats["ticks"] >= 50
    in_block = [t for t, _ in writes]
    gaps = [b - a for a, b in zip(in_block, in_block[1:], strict=False)]
    nonzero = [t for t, f in writes if not f.is_neutral]
    first_neutral = next(t for t, f in writes if f.is_neutral)
    assert first_neutral - t_cmd == pytest.approx(mc.DEADMAN_S, abs=0.06), "deadman did not fire on time"
    assert max(nonzero) < first_neutral
    assert gaps and max(gaps[: len(nonzero)]) < 0.05  # 50 Hz refresh continued during the block
    assert stats["p50_ms"] == pytest.approx(20.0, abs=3.0)
    core.close()


@pytest.mark.asyncio
async def test_stop_reaches_neutral_within_100ms() -> None:
    core, sink, _ = _core()
    lease = core.acquire("nav", bind_task=False)
    for _ in range(10):
        core.set_target(0.3, 0.0, lease=lease)
        await asyncio.sleep(0.02)
    assert not sink.frames()[-1].is_neutral
    t0 = time.monotonic()
    core.revoke_all("STOP")
    deadline = t0 + 0.2
    while time.monotonic() < deadline:
        hits = [t for t, f in sink.writes if t >= t0 and f.is_neutral]
        if hits:
            break
        await asyncio.sleep(0.002)
    assert hits and hits[0] - t0 < 0.1
    core.close()


def test_status_reports_tick_timing_and_lease() -> None:
    core, _, _ = _core()
    lease = core.acquire("nav", bind_task=False, label="navigation")
    core.set_target(0.1, 0.0, lease=lease)
    time.sleep(0.3)
    st = core.status()
    assert st["running"] and st["lease"]["owner"] == "nav"
    assert st["tick"]["ticks"] >= 10 and st["tick"]["p99_ms"] is not None and st["tick"]["max_ms"] >= st["tick"]["p50_ms"]
    assert st["plant_provisional"] is True
    assert set(st["frame"]) >= {"target", "stick", "lease", "clamps"}
    core.close()
    assert not core.running


def test_flight_log_fields_shape() -> None:
    f = mc.Frame(t=1.0, ly=0.5, lx=-0.2, target_v=0.3, target_omega=10.0, lease="nav", clamps=("speed cap 0.40 m/s",))
    out = f.log_fields()
    assert out["stick"] == {"ly": 0.5, "turn": -0.2} and out["lease"] == "nav" and out["clamps"] == ["speed cap 0.40 m/s"]
    assert math.isclose(out["target"]["v"], 0.3)
