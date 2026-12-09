"""Gear probe / sysid review round 3: restore policy, strict CLI evidence, explicit audit counts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nebi.types import PostureCmd, SpeedGear

from beni_droid.plant_id import audit_window_problems, restore_gear_refusal

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_r3_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- R1: a simulator restore is checked like an explicit gear field -----------------------------------------


def test_restore_of_auto_jump_or_fold_needs_the_simulator_opt_in() -> None:
    assert "auto_jump" in restore_gear_refusal((PostureCmd.HOLD, SpeedGear.SPORT))
    assert "FOLD" in restore_gear_refusal((PostureCmd.FOLD, SpeedGear.STANDARD))
    assert restore_gear_refusal((PostureCmd.HOLD, SpeedGear.SPORT), allow_posture_transition=True) == ""
    assert restore_gear_refusal((PostureCmd.HOLD, SpeedGear.STANDARD)) == ""
    assert restore_gear_refusal(("not", "a pair", "at all")) != ""


def test_motion_core_refuses_a_restore_the_explicit_field_policy_would_refuse() -> None:
    from beni_droid.motion_core import MotionCore

    core = SimpleNamespace(_physical=lambda: False, lease_problem=lambda lease: "")
    lease = SimpleNamespace(owner="plant", exclusive=True)
    refusal = MotionCore.gear_probe_refusal
    assert "auto_jump" in refusal(core, lease, None, restore_gear=(PostureCmd.HOLD, SpeedGear.SPORT))
    assert refusal(core, lease, None, restore_gear=(PostureCmd.HOLD, SpeedGear.SPORT), allow_posture_transition=True) == ""
    # Both supplied: an allowed field does not let an unsafe restore through.
    assert "auto_jump" in refusal(core, lease, ("bits56_57", 1), restore_gear=(PostureCmd.HOLD, SpeedGear.SPORT))
    assert refusal(core, lease, ("bits56_57", 1), restore_gear=(PostureCmd.HOLD, SpeedGear.STANDARD)) == ""


# --- R2: CLIs accept only real integer counts and a real 64-bit wire word -------------------------------------


def _sysid_res(**jog: Any) -> dict[str, Any]:
    j = {"jog": 0, "dispatches": 10, "dispatches_bad": 0, "clamped": False, **jog}
    return {"ok": True, "verdict": "measured", "jogs": [j], "jogs_run": 1}


@pytest.mark.parametrize("jog", [{"dispatches": True, "dispatches_bad": False}, {"dispatches": 3.0}, {"dispatches_bad": False},
                                 {"dispatches_bad": None}])
def test_sysid_cli_rejects_non_integer_audit_counts(jog: dict[str, Any]) -> None:
    status, _why = _load("sysid").verify_result(_sysid_res(**jog))
    assert status == "unverified"


def test_sysid_cli_still_passes_a_clean_integer_audit() -> None:
    assert _load("sysid").verify_result(_sysid_res())[0] == "measured"


def _gear_step(**over: Any) -> dict[str, Any]:
    s = {"field": "bits56_57", "value": 1, "sent": {"last": {"hex": "0x01020FBEFA1F43E8"}}, "frames_sent": 5,
         "dispatches": 5, "dispatches_bad": 0, "clamped": False}
    s.update(over)
    return s


@pytest.mark.parametrize("over", [
    {"sent": {"last": {"hex": "not a wire word"}}},
    {"sent": {"last": {"hex": "0x1" + "0" * 16}}},  # 65 bits
    {"sent": {"last": {"hex": "01020FBEFA1F43E8"}}},  # no 0x prefix
    {"dispatches": True, "dispatches_bad": False},
    {"frames_sent": True},
])
def test_gear_cli_rejects_malformed_wire_evidence(over: dict[str, Any]) -> None:
    res = {"ok": True, "verdict": "measured", "baseline": _gear_step(), "steps": [_gear_step(**over)]}
    status, _why = _load("gear_probe").verify_result(res)
    assert status == "unverified"


def test_gear_cli_still_passes_clean_evidence() -> None:
    res = {"ok": True, "verdict": "measured", "baseline": _gear_step(), "steps": [_gear_step()]}
    assert _load("gear_probe").verify_result(res)[0] == "measured"


# --- R3: the service-side audit window needs explicit integer counts -----------------------------------------


@pytest.mark.parametrize("win", [{"dispatches": 1}, {"dispatches": 1, "bad": None}, {"dispatches": 1, "bad": False},
                                 {"dispatches": True, "bad": 0}, {"dispatches": 2.0, "bad": 0}])
def test_audit_window_without_explicit_integer_counts_is_no_evidence(win: dict[str, Any]) -> None:
    _w, why = audit_window_problems(SimpleNamespace(audit=lambda: win))
    assert why


def test_clean_audit_window_is_evidence() -> None:
    _w, why = audit_window_problems(SimpleNamespace(audit=lambda: {"dispatches": 3, "bad": 0}))
    assert why == []
