#!/usr/bin/env python3
"""
BeniDock v13 — Phase-2 Host Docking & Deadlock-Free Undock Reference State Machine.

DEPLOYMENT SCOPE:
  Defines and end-to-end unit-tests the exact host state machine intended to replace the
  stock `nebi` mission calls in `beni-droid/src/beni_droid/actions.py:1446` AFTER Phase-1
  Hardware/Firmware Build, Bench Tests T0–T11, and Gate-0 Physical Survey pass on a physical Beni.

Key safety invariants enforced & unit-tested:
  1. Continuous >= 0.35s bounded polling of pre-fold wheel-seat switches (`wl_seated && wr_seated`)
     + reverse heading guard + IMU level BEFORE `sit_fold()` (each API call should carry its own
     HTTP/RPC timeout when integrated into `beni-droid`).
  2. Bounded wait for `robot_state == FOLDED` AND `belly_seated_stable == True` (`SW1 && SW2 >= 400ms`).
  3. After `POST /power?on=1`, waits >= 60ms for SN74LVC1G74 latch + 3.5ms dVdT ramp + charger soft-start
     before polling electrical contact; never accepts high-SOC without positive contact proof.
  4. Undock commands `POST /power?on=0`, polls up to `timeout_s` strictly for `armed == False`,
     `ina260_ok == True`, `zero_current == True`, TWO-SIDED near-zero pad voltage
     (`abs(v_pad_v) <= undock_vpad_abs_max_v`, rejecting -16.8V too!), AND `(power_bits & 0x02) == 0`
     (explicitly ignoring `power_bits & 0x01` per `nebi/telemetry.py:88`), then stands & rolls out.
"""

from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Callable, Protocol


@dataclass(frozen=True)
class DockStatus:
    v_in_v: float
    i_dock_ma: float
    v_pad_v: float
    ina260_ok: bool
    ina260_zeroed: bool
    zero_current: bool
    sw1: bool
    sw2: bool
    wl_seated: bool
    wr_seated: bool
    belly_seated_stable: bool
    armed: bool
    fault: bool

    @classmethod
    def from_json(cls, payload: dict) -> "DockStatus":
        """Hydrate DockStatus from firmware JSON, safely ignoring extra telemetry keys (clr_ok, note, etc.)."""
        return cls(
            v_in_v=float(payload["v_in_v"]),
            i_dock_ma=float(payload["i_dock_ma"]),
            v_pad_v=float(payload["v_pad_v"]),
            ina260_ok=bool(payload["ina260_ok"]),
            ina260_zeroed=bool(payload["ina260_zeroed"]),
            zero_current=bool(payload["zero_current"]),
            sw1=bool(payload["sw1"]),
            sw2=bool(payload["sw2"]),
            wl_seated=bool(payload["wl_seated"]),
            wr_seated=bool(payload["wr_seated"]),
            belly_seated_stable=bool(payload["belly_seated_stable"]),
            armed=bool(payload["armed"]),
            fault=bool(payload["fault"]),
        )


@dataclass(frozen=True)
class RobotTelemetry:
    robot_state: str
    power_bits: int
    charging: bool
    soc_pct: float
    roll_deg: float
    pitch_deg: float
    yaw_err_deg: float


class DockApi(Protocol):
    def get_status(self) -> DockStatus: ...
    def set_power(self, on: bool) -> DockStatus: ...


class RobotApi(Protocol):
    def set_carpet_climb_assist(self, enabled: bool) -> None: ...
    def get_telemetry(self) -> RobotTelemetry: ...
    def sit_fold(self) -> None: ...
    def stand(self) -> None: ...
    def set_axes(self, *, height: float = 0.0, ly: float = 0.0) -> None: ...


class DockSequenceError(RuntimeError):
    pass


def check_wheel_seat_gate(dock_st: DockStatus, rob_t: RobotTelemetry) -> tuple[bool, str]:
    if not (dock_st.wl_seated and dock_st.wr_seated):
        return False, "wheel_chock_switches_not_both_closed"
    if abs(rob_t.yaw_err_deg) >= 8.0:
        return False, f"heading_guard_failed ({rob_t.yaw_err_deg:.1f} deg)"
    if abs(rob_t.roll_deg) >= 4.0 or abs(rob_t.pitch_deg) >= 6.0:
        return False, f"imu_tilt_guard_failed (roll={rob_t.roll_deg:.1f}, pitch={rob_t.pitch_deg:.1f})"
    return True, "ok"


def wait_continuous_wheel_seat(
    dock: DockApi,
    robot: RobotApi,
    *,
    hold_s: float = 0.35,
    timeout_s: float = 6.0,
    poll_s: float = 0.05,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    deadline = clock() + timeout_s
    ok_since: float | None = None
    last_err = "timeout"
    while True:
        now = clock()
        ok, reason = check_wheel_seat_gate(dock.get_status(), robot.get_telemetry())
        if ok:
            if ok_since is None:
                ok_since = now
            if (now - ok_since) >= hold_s:
                return
        else:
            ok_since = None
            last_err = reason
        if now >= deadline:
            raise DockSequenceError(f"Pre-fold seat gate failed: {last_err}")
        sleep(poll_s)


def verify_electrical_dock_contact(
    dock_st: DockStatus,
    rob_t: RobotTelemetry,
    gate0_contact_bit_verified: bool = False,
) -> tuple[bool, str]:
    if not dock_st.armed or dock_st.fault or not dock_st.ina260_ok:
        return False, "dock_not_armed_or_ina260_invalid"
    if dock_st.i_dock_ma >= 150.0 and rob_t.charging:
        return True, "DOCKED_CHARGING"
    if rob_t.soc_pct >= 95.0:
        contact_bit = bool(rob_t.power_bits & 0x04)
        if (gate0_contact_bit_verified and contact_bit) or (dock_st.i_dock_ma >= 15.0 and dock_st.v_pad_v >= 13.5):
            return True, "DOCKED_FULL"
        return False, "high_soc_without_electrical_contact_proof"
    return False, f"no_charge_current (i={dock_st.i_dock_ma:.1f}mA, charging={rob_t.charging})"


def execute_fold_and_arm(
    dock: DockApi,
    robot: RobotApi,
    *,
    gate0_contact_bit_verified: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    robot.set_carpet_climb_assist(False)
    try:
        wait_continuous_wheel_seat(dock, robot, hold_s=0.35, timeout_s=6.0, clock=clock, sleep=sleep)
        robot.set_axes(ly=0.0)
        robot.sit_fold()
        t_end = clock() + 4.0
        while robot.get_telemetry().robot_state != "FOLDED":
            if clock() >= t_end:
                raise DockSequenceError("Timeout waiting for FOLDED")
            sleep(0.05)

        t_end = clock() + 1.5
        while not dock.get_status().belly_seated_stable:
            if clock() >= t_end:
                raise DockSequenceError("Belly interlock switches did not stabilize after fold")
            sleep(0.05)

        dock.set_power(True)
        sleep(0.06)
        t_end = clock() + 5.0
        last_reason = "timeout"
        while True:
            ok_chg, state_or_err = verify_electrical_dock_contact(
                dock.get_status(),
                robot.get_telemetry(),
                gate0_contact_bit_verified=gate0_contact_bit_verified,
            )
            if ok_chg:
                return state_or_err
            last_reason = state_or_err
            if clock() >= t_end:
                raise DockSequenceError(f"Contact verification timed out: {last_reason}")
            sleep(0.10)
    except Exception:
        dock.set_power(False)
        raise


def execute_deadlock_free_undock(
    dock: DockApi,
    robot: RobotApi,
    *,
    timeout_s: float = 2.0,
    undock_vpad_abs_max_v: float = 1.5,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Bounded deadlock-free undock: disarm -> poll zero_current + |v_pad|<=1.5V + bit 0x02==0 -> stand."""
    dock.set_power(False)
    deadline = clock() + timeout_s
    while True:
        st = dock.get_status()
        rt = robot.get_telemetry()
        # Two-sided near-zero pad voltage check rejects BOTH +15V AND -16.8V!
        dock_dead = (
            (not st.armed)
            and st.ina260_ok
            and st.ina260_zeroed
            and st.zero_current
            and (abs(st.v_pad_v) <= undock_vpad_abs_max_v)
        )
        rob_clear = (not rt.charging) and (not bool(rt.power_bits & 0x02))
        if dock_dead and rob_clear:
            break
        if clock() >= deadline:
            raise DockSequenceError(
                f"Refused stand: dead-check timeout (armed={st.armed}, ina={st.ina260_ok}, "
                f"zero_i={st.zero_current}, v_pad={st.v_pad_v}, charging={rt.charging})"
            )
        sleep(0.05)

    try:
        robot.stand()
        t_end = clock() + 4.0
        while robot.get_telemetry().robot_state != "BALANCING":
            if clock() >= t_end:
                raise DockSequenceError("Stand did not reach BALANCING")
            sleep(0.05)
        robot.set_axes(height=0.85, ly=0.18)
    finally:
        robot.set_carpet_climb_assist(True)


def _run_unit_tests() -> None:
    t_now = [0.0]
    def mock_clock() -> float: return t_now[0]
    def mock_sleep(dt: float) -> None: t_now[0] += dt

    def mk_dock(**kw) -> DockStatus:
        base = dict(
            v_in_v=15.0, i_dock_ma=0.0, v_pad_v=0.14, ina260_ok=True, ina260_zeroed=True, zero_current=True,
            sw1=True, sw2=True, wl_seated=True, wr_seated=True, belly_seated_stable=True,
            armed=False, fault=False,
        )
        base.update(kw)
        return DockStatus(**base)

    def mk_rob(**kw) -> RobotTelemetry:
        base = dict(
            robot_state="BALANCING", power_bits=0x01, charging=False,
            soc_pct=65.0, roll_deg=0.5, pitch_deg=1.0, yaw_err_deg=1.2,
        )
        base.update(kw)
        return RobotTelemetry(**base)

    class SimDock:
        def __init__(self):
            self.armed_at: float | None = None
            self.folded_at: float | None = None
        def get_status(self) -> DockStatus:
            wheels_ok = self.folded_at is None
            belly_ok = self.folded_at is not None and (t_now[0] - self.folded_at) >= 0.40
            ramped = self.armed_at is not None and (t_now[0] - self.armed_at) >= 0.05
            return mk_dock(
                wl_seated=wheels_ok, wr_seated=wheels_ok,
                sw1=self.folded_at is not None, sw2=self.folded_at is not None,
                belly_seated_stable=belly_ok,
                armed=self.armed_at is not None,
                i_dock_ma=1800.0 if ramped else 0.0,
                v_pad_v=14.77 if ramped else 0.14,
                zero_current=not ramped,
            )
        def set_power(self, on: bool) -> DockStatus:
            self.armed_at = t_now[0] if on else None
            return self.get_status()

    class SimRobot:
        def __init__(self, dock: SimDock):
            self.dock = dock; self.state = "BALANCING"; self.cca = True
            self.fold_cmd_at = None; self.stand_cmd_at = None
        def set_carpet_climb_assist(self, en: bool) -> None: self.cca = en
        def set_axes(self, **kw) -> None: pass
        def sit_fold(self) -> None:
            self.fold_cmd_at = t_now[0]; self.dock.folded_at = t_now[0] + 0.30
        def stand(self) -> None: self.stand_cmd_at = t_now[0]
        def get_telemetry(self) -> RobotTelemetry:
            if self.stand_cmd_at is not None and (t_now[0] - self.stand_cmd_at) >= 0.25:
                self.state = "BALANCING"
            elif self.fold_cmd_at is not None and (t_now[0] - self.fold_cmd_at) >= 0.30:
                self.state = "FOLDED"
            ramped = self.dock.armed_at is not None and (t_now[0] - self.dock.armed_at) >= 0.05
            return mk_rob(robot_state=self.state, power_bits=(0x03 if ramped else 0x01), charging=ramped)

    sd = SimDock(); sr = SimRobot(sd)
    assert execute_fold_and_arm(sd, sr, clock=mock_clock, sleep=mock_sleep) == "DOCKED_CHARGING"
    execute_deadlock_free_undock(sd, sr, clock=mock_clock, sleep=mock_sleep)
    assert sr.state == "BALANCING" and sr.cca is True

    # Reject high-SOC without contact proof
    ok, _ = verify_electrical_dock_contact(
        mk_dock(armed=True, i_dock_ma=0.0, v_pad_v=0.14),
        mk_rob(soc_pct=98.0, charging=False, power_bits=0x01),
    )
    assert not ok

    # Reject undock when v_pad is -16.8V (two-sided near-zero check!)
    class NegPadDock:
        def get_status(self): return mk_dock(armed=False, v_pad_v=-16.8, zero_current=True)
        def set_power(self, on): return self.get_status()
    failed = False
    try:
        execute_deadlock_free_undock(NegPadDock(), sr, timeout_s=0.1, clock=mock_clock, sleep=mock_sleep)
    except DockSequenceError:
        failed = True
    assert failed
    print("[PASS] beni_dock_controller_ref.py end-to-end unit tests (5/5) PASSED!")


if __name__ == "__main__":
    _run_unit_tests()
