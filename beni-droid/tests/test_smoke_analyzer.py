"""The smoke flight-log analyzer must pass a good sim log and flag broken ones."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("smoke_sim", Path(__file__).resolve().parents[1] / "scripts" / "smoke_sim.py")
assert _SPEC is not None and _SPEC.loader is not None
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)


GOAL = (0.8, 0.0)


def _rec(i: int, **over: object) -> dict:
    r = {"v": 2, "el": i * 0.05, "x": i * 0.06, "y": 0.0, "odom": i * 0.07, "vel": 0.5, "sport_mode": 2,
         "sent": {"ly": 0.2, "lx": 0.0, "rx": 0.0}, "target": {"v": 0.4, "omega": 0.0}, "stick": {"ly": 0.2, "turn": 0.0},
         "lease": "nav", "clamps": []}
    r.update(over)
    return r


def _analyze(recs: list[dict]) -> dict:
    return smoke.analyze_flight_log(recs, goal=GOAL)


def test_good_log_passes() -> None:
    out = _analyze([_rec(i) for i in range(10)])
    assert out["fails"] == []
    assert out["ticks"] == 10


def test_broken_logs_fail() -> None:
    assert _analyze([_rec(0)])["fails"]
    lx_used = [_rec(i, sent={"ly": 0.9, "lx": 0.4, "rx": 0.0}) for i in range(10)]
    assert any("lx" in f for f in _analyze(lx_used)["fails"])
    stuck = [_rec(i, x=0.0, odom=0.0) for i in range(10)]
    assert len(_analyze(stuck)["fails"]) == 2
    lagging_pose = [_rec(i, x=i * 0.02) for i in range(10)]  # pose lags odometry: still a pass
    assert _analyze(lagging_pose)["fails"] == []
    v1 = [_rec(i, v=1) for i in range(10)]
    assert any("v2" in f for f in _analyze(v1)["fails"])
    no_target = [_rec(i, target={"v": 0.0, "omega": 0.0}) for i in range(10)]
    assert any("never commanded" in f for f in _analyze(no_target)["fails"])
    no_core_fields = [{k: v for k, v in _rec(i).items() if k != "lease"} for i in range(10)]
    assert any("MotionCore fields" in f for f in _analyze(no_core_fields)["fails"])
    wrong_way = [_rec(i, x=-i * 0.06) for i in range(10)]  # moved, but away from the goal
    assert any("progress toward the goal" in f for f in _analyze(wrong_way)["fails"])


def _sim_state(**over: object) -> dict:
    st = {
        "telemetry": {"connected": True, "physical": False, "mode": "simulator", "host": "127.0.0.1"},
        "connection": {"physical": False, "flow": "simulator", "host": "127.0.0.1"},
        "settings": {"simulator_only": True},
    }
    for path, val in over.items():
        sect, key = path.split("__")
        st[sect][key] = val
    return st


def test_smoke_moves_only_a_positively_identified_simulator() -> None:
    assert smoke.simulator_identity_problems(_sim_state()) == []
    for bad in (
        {"telemetry__physical": True},
        {"telemetry__physical": None},          # missing/unknown is not "non-physical"
        {"connection__flow": "lan_sta"},
        {"telemetry__mode": "softap"},
        {"settings__simulator_only": False},
        {"telemetry__host": "192.168.7.1"},
        {"telemetry__connected": False},
    ):
        assert smoke.simulator_identity_problems(_sim_state(**bad)), bad
    assert smoke.simulator_identity_problems({})
