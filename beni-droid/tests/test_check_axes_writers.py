"""The single-writer rule: only motion_core.py may write the joystick."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "check_axes_writers", Path(__file__).resolve().parents[1] / "scripts" / "check_axes_writers.py"
)
assert _SPEC is not None and _SPEC.loader is not None
caw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(caw)


def test_flags_calls_references_and_joystick_field_writes() -> None:
    src = """
def f(client, ex):
    ex.apply_drive_axes(client, ly=0.3)
    client.motion.set_axes(ly=0.2)
    client.motion.neutral()
    cb = client.motion.send_joystick_once        # a bare reference hides a later call
    client.motion.joystick.lx = 0.5
    client.motion.joystick.ly, client.motion.joystick.rx = 0.0, 0.0
    client.motion.joystick.height = 0.5           # every joystick field counts, not only the axes
    client.motion.joystick.posture += 1
    joy = getattr(client.motion, "joystick", None)
    joy.speed_gear = 2
    setattr(joy, "roll", 0.3)
    ex.plant_raw_write(client)
    client.motion.stand()                         # high-level nebi call: fine
    core.set_target(0.2, 0.0, lease=lease)        # MotionCore commands: fine
    frame.is_neutral                              # unrelated attribute: fine
"""
    kinds = [k for _, k in caw.find_violations(src)]
    assert kinds.count(".set_axes") == 1 and kinds.count(".neutral") == 1 and kinds.count(".send_joystick_once") == 1
    assert kinds.count(".apply_drive_axes") == 1 and kinds.count(".plant_raw_write") == 1
    assert sorted(k for k in kinds if k.startswith("joystick.")) == [
        "joystick.height=", "joystick.lx=", "joystick.ly=", "joystick.posture=", "joystick.rx=", "joystick.speed_gear=",
    ]
    assert "setattr(joystick, ...)" in kinds
    assert len(kinds) == 12


def test_repository_obeys_the_rule() -> None:
    assert caw.scan() == []


def test_motion_core_is_the_only_exempt_file(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "beni_droid"
    pkg.mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (pkg / "motion_core.py").write_text("def w(m):\n    m.set_axes(ly=1.0)\n    m.joystick.ly = 0.0\n")
    (pkg / "rogue.py").write_text("def w(m):\n    m.neutral()\n")
    (tmp_path / "scripts" / "tool.py").write_text("def w(m):\n    m.joystick.rx = 1.0\n")
    found = caw.scan(tmp_path)
    assert sorted((f, w) for f, _, w in found) == [("scripts/tool.py", "joystick.rx="), ("src/beni_droid/rogue.py", ".neutral")]


def test_wire_senders_are_flagged_outside_the_motor_owner(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "beni_droid"
    pkg.mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (pkg / "motor_link.py").write_text("def w(s):\n    s.send_joystick_word(1)\n    s._send_datagram(b'')\n")
    (pkg / "rogue.py").write_text("def w(c):\n    c.ucp.session.send_joystick_word(1)\n    c.ucp.session.send_ack_only()\n    c.ucp._send_raw(b'')\n")
    found = caw.scan(tmp_path)
    assert sorted(w for f, _, w in found if f == "src/beni_droid/rogue.py") == ["._send_raw", ".send_ack_only", ".send_joystick_word"]
    assert not [f for f, _, _ in found if f.endswith("motor_link.py")]
