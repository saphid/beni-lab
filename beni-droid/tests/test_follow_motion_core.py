"""Follow-me in MotionCore: the follow lease is exempt from the TRAVEL CONE only, only for its one target, only for
`source="follow"` commands, only while that target is fresh, present, the same identity (and of known bearing). The
1.4 m all-round hold counts everyone, the followed person included; reverse is never exempt."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from beni_droid import motion_core as mc
from beni_droid.motion_core import FOLLOW_SOURCE, FOLLOW_SPEED_CAP_MPS, MotionCore


def _person(cx: float | None, d: float | None, tid: int = 1, **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(label="person", cx=cx, cy=0.5, distance_m=d, target_id=tid, width=0.3, height=0.5, **kw)


class RecordingSink:
    def __init__(self) -> None:
        self.frames: list[Any] = []

    def write(self, frame: Any, **_kw: Any) -> dict[str, Any]:
        self.frames.append(frame)
        return {"t": frame.t, "delivered": True, "seq": frame.seq}


def _core(**kw: Any) -> tuple[MotionCore, dict[str, Any]]:
    st: dict[str, Any] = {"targets": [], "age": 0.05, "stale": "", "physical": True, "geo_on": False}
    defaults: dict[str, Any] = dict(
        link=SimpleNamespace(connected=True, client=None, connection_gen=0, is_physical=True),
        sink=RecordingSink(),
        targets=lambda: st["targets"],
        targets_age=lambda: st["age"],
        telemetry_problem=lambda: st["stale"],
        is_physical=lambda: st["physical"],
        geofence_enabled=lambda: st["geo_on"],
    )
    defaults.update(kw)
    return MotionCore(**defaults), st


def _follow_lease(core: MotionCore, tid: int = 1, identity: str | None = "sam") -> Any:
    lease = core.acquire("follow", bind_task=False)
    lease.follow_target, lease.follow_identity = tid, identity
    return lease


def _ly(core: MotionCore, lease: Any, *, ly: float = 0.3, source: str = FOLLOW_SOURCE, turn: float = 0.0) -> Any:
    core.set_sticks(lease=lease, ly=ly, turn=turn, source=source)
    return core.step()


# ---------------------------------------------------------------------------
# exempt only from the cone, only for its target, only for source="follow"
# ---------------------------------------------------------------------------


def test_followed_person_in_the_cone_beyond_the_hold_is_exempt_for_follow_commands_only() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.5)]  # straight ahead, inside the 3 m cone, beyond 1.4 m
    assert _ly(core, lease).ly > 0.0
    assert core.follow_check and core.follow_check["verdict"] == "ok" and core.follow_check["distance_m"] == 2.5
    assert _ly(core, lease, source="drive").ly == 0.0  # same lease, not a follow command: strict rule
    assert _ly(core, lease, source="come_here").ly == 0.0  # nor come-here's exemption
    lease.follow_target = None
    assert _ly(core, lease).ly == 0.0  # no bound target: strict rule
    core.close()


def test_strict_rule_without_the_exemption_vetoes_the_same_scene() -> None:
    """Negative control: the scene above is a travel-cone veto for every other autonomous producer."""
    assert mc.people_translation_veto([_person(0.5, 2.5)], 1.0)
    core, st = _core()
    nav = core.acquire("nav", bind_task=False)
    st["targets"] = [_person(0.5, 2.5)]
    assert _ly(core, nav, source="nav").ly == 0.0
    core.close()


def test_anyone_else_in_the_cone_vetoes() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.5), _person(0.55, 2.9, tid=2)]  # another person in the cone
    f = _ly(core, lease)
    assert f.ly == 0.0 and any("travel cone" in c for c in f.clamps)
    st["targets"] = [_person(0.5, 2.5), _person(0.6, None, tid=3)]  # another person of unknown distance
    assert _ly(core, lease).ly == 0.0
    st["targets"] = [_person(0.5, 2.5), _person(None, 2.6, tid=4)]  # another person of unknown bearing
    assert _ly(core, lease).ly == 0.0
    st["targets"] = [_person(0.5, 2.5), _person(0.02, 2.6, tid=5)]  # someone well outside the cone, beyond 1.4 m
    assert _ly(core, lease).ly > 0.0
    core.close()


@pytest.mark.parametrize("d", [1.4, 1.0, 0.6, None, 0.0, float("nan")])
def test_the_followed_person_inside_the_hold_or_at_unknown_distance_stops_translation(d: float | None) -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, d)]
    f = _ly(core, lease)
    assert f.ly == 0.0 and any("within 1.40 m" in c for c in f.clamps)
    core.close()


def test_anyone_else_inside_the_hold_stops_translation_even_outside_the_cone() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.5), _person(0.02, 1.2, tid=2)]
    assert _ly(core, lease).ly == 0.0
    core.close()


def test_followed_person_of_unknown_bearing_gets_no_cone_relief() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(None, 2.5)]
    assert _ly(core, lease).ly == 0.0
    core.close()


def test_reverse_is_never_exempt() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.5)]
    f = _ly(core, lease, ly=-0.3)
    assert f.ly == 0.0 and any("reverse" in c for c in f.clamps)
    core.set_target(-0.2, 0.0, lease=lease, source=FOLLOW_SOURCE)
    for _ in range(10):
        assert core.step().ly == 0.0
    core.close()


# ---------------------------------------------------------------------------
# stale / missing / changed identity: the WHOLE frame is neutral (turn included)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["stale", "inf_age", "missing", "other_id_only", "identity", "duplicate", "unreadable"])
def test_stale_missing_or_changed_target_makes_the_whole_frame_neutral(case: str) -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.5)]
    assert _ly(core, lease, turn=0.4).ly > 0.0
    if case == "stale":
        st["age"] = 0.51
    elif case == "inf_age":
        st["age"] = float("inf")
    elif case == "missing":
        st["targets"] = []
    elif case == "other_id_only":
        st["targets"] = [_person(0.5, 2.5, tid=2)]  # never rebinds to whoever is in front now
    elif case == "identity":
        st["targets"] = [_person(0.5, 2.5, known_identity="kit")]
    elif case == "duplicate":
        st["targets"] = [_person(0.5, 2.5), _person(0.2, 2.7)]
    elif case == "unreadable":
        core._targets = lambda: (_ for _ in ()).throw(RuntimeError("telemetry gone"))
    f = _ly(core, lease, turn=0.4)
    assert f.is_neutral, (case, f)
    assert any(c.startswith("follow:") for c in f.clamps), f.clamps
    core.close()


def test_a_lease_carrying_both_follow_and_approach_targets_is_refused() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    lease.approach_target = 1
    st["targets"] = [_person(0.5, 2.5)]
    for source in (FOLLOW_SOURCE, "come_here", "drive"):
        f = _ly(core, lease, turn=0.4, source=source)
        assert f.is_neutral and any("both" in c for c in f.clamps), (source, f.clamps)
    core.close()


def test_follow_commands_are_capped_at_the_follow_speed() -> None:
    core, st = _core(speed_cap_mps=1.0, people_speed_cap_mps=1.0)
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.9)]
    core.set_target(0.9, 0.0, lease=lease, source=FOLLOW_SOURCE)
    f = core.step()
    assert any(c.startswith(f"speed cap {FOLLOW_SPEED_CAP_MPS:.2f}") for c in f.clamps), f.clamps
    for _ in range(60):
        core.set_target(0.9, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert 0.0 < f.v_cmd <= FOLLOW_SPEED_CAP_MPS + 1e-9
    core.close()


def test_the_live_speed_cap_still_wins_over_the_follow_cap() -> None:
    core, st = _core(speed_cap_mps=0.15, people_speed_cap_mps=0.15)
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.9)]
    for _ in range(60):
        core.set_target(0.3, 0.0, lease=lease, source=FOLLOW_SOURCE)
        f = core.step()
    assert 0.0 < f.v_cmd <= 0.15 + 1e-9
    core.close()


def test_geofence_still_applies_to_follow() -> None:
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 2.5)]
    st["geo_on"] = True  # enabled with no pose/check available: fails closed
    f = _ly(core, lease)
    assert f.ly == 0.0 and any("geofence" in c for c in f.clamps)
    core.close()


def test_negative_control_without_the_hold_on_the_followed_person_a_close_follow_would_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the all-round hold from `_follow_veto` (count only OTHER people): the followed person at 1.0 m no longer
    stops translation, so the hold assertions above are what keep it."""
    src = inspect.getsource(MotionCore._follow_veto)
    assert "close_person_distances(targets, unknown_is_close=True)" in src
    real = mc.close_person_distances

    def _others_only(targets: Any, **kw: Any) -> list[float]:
        return real([t for t in targets if mc.target_id_of(t) != 1], **kw)

    monkeypatch.setattr(mc, "close_person_distances", _others_only)
    core, st = _core()
    lease = _follow_lease(core)
    st["targets"] = [_person(0.5, 1.0)]
    assert _ly(core, lease).ly > 0.0  # the hold check removed: it would drive at the followed person
    core.close()


def test_come_here_problem_is_the_shared_helper_with_the_same_messages() -> None:
    core, st = _core()
    lease = core.acquire("come_here", bind_task=False)
    lease.approach_target, lease.approach_identity = 1, "sam"
    st["age"] = 0.8
    assert core._approach_problem(lease, [_person(0.5, 1.0)]) == "target observation stale (0.80 s > 0.5 s)"
    st["age"] = 0.1
    assert core._approach_problem(lease, []) == "target 1 not in view"
    assert core._approach_problem(lease, [_person(0.5, 1.0, known_identity="kit")]) == "target identity changed ('kit' is not 'sam')"
    assert core._approach_problem(lease, [_person(0.5, 1.0, known_identity="sam")]) == ""
    core.close()
