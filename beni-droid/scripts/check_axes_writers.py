#!/usr/bin/env python3
"""Single-writer rule: only `src/beni_droid/motion_core.py` (and its motor-loop UCP endpoint,
`src/beni_droid/motor_link.py`) may touch the robot's joystick or the UCP wire.

Everywhere else (src/beni_droid and scripts) it is an error to:
  * call, or merely reference, `.set_axes`, `.neutral`, `.send_joystick_once` (nebi's stick writers), or the
    retired `.apply_drive_axes` / `.plant_raw_write` (a bare reference hides a later call, e.g. `cb = m.neutral`),
    or the UCP wire senders (`.send_joystick_word`, `.send_word`, `.send_heartbeat_probe`, `.send_ack_only`,
    `._send_datagram`, `._send_raw`)
  * assign to any field of a joystick: `<x>.joystick.<field> = ...`, `getattr(<x>, "joystick").<field> = ...`,
    or through a local alias (`joy = motion.joystick; joy.ly = ...`), including augmented and tuple assignment
  * call `setattr(<joystick>, ...)` on such an expression

Motion producers command MotionCore instead (`set_target`, `set_sticks`, `hold`, `set_height`, `set_gear`...).

Usage:
  check_axes_writers.py          # exit 1 and list every violation
  check_axes_writers.py --list   # same listing, exit 0
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src/beni_droid", "scripts")
ALLOWED = frozenset({"src/beni_droid/motion_core.py", "src/beni_droid/motor_link.py"})
WRITER_NAMES = frozenset({"set_axes", "neutral", "send_joystick_once", "apply_drive_axes", "plant_raw_write", "send_joystick_word",
                          "send_word", "send_heartbeat_probe", "send_ack_only", "_send_datagram", "_send_raw"})


def _is_joystick_expr(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "joystick"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
        arg = node.args[1]
        return isinstance(arg, ast.Constant) and arg.value == "joystick"
    return False


def _aliases(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_joystick_expr(node.value):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and _is_joystick_expr(node.value) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _joystickish(node: ast.AST, aliases: set[str]) -> bool:
    return _is_joystick_expr(node) or (isinstance(node, ast.Name) and node.id in aliases)


def _targets(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.Assign):
        out: list[ast.AST] = []
        for t in node.targets:
            out.extend(t.elts if isinstance(t, ast.Tuple | ast.List) else [t])
        return out
    if isinstance(node, ast.AugAssign | ast.AnnAssign):
        return [node.target]
    return []


def find_violations(source: str) -> list[tuple[int, str]]:
    """(line, description) for every forbidden write/reference in `source`."""
    tree = ast.parse(source)
    aliases = _aliases(tree)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in WRITER_NAMES:
            out.append((node.lineno, f".{node.attr}"))
        for t in _targets(node):
            if isinstance(t, ast.Attribute) and _joystickish(t.value, aliases):
                out.append((t.lineno, f"joystick.{t.attr}="))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr" and node.args
                and _joystickish(node.args[0], aliases)):
            out.append((node.lineno, "setattr(joystick, ...)"))
    return sorted(set(out))


def scan(root: Path = ROOT) -> list[tuple[str, int, str]]:
    found: list[tuple[str, int, str]] = []
    for d in SCAN_DIRS:
        for path in sorted((root / d).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel in ALLOWED:
                continue
            for line, what in find_violations(path.read_text(encoding="utf-8")):
                found.append((rel, line, what))
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list violations and exit 0")
    args = ap.parse_args(argv)
    found = scan()
    for rel, line, what in found:
        print(f"{rel}:{line}: {what}")
    if not found:
        print("axes-writers: OK (only motion_core.py + motor_link.py write the joystick or the UCP wire)")
        return 0
    print(f"axes-writers: {len(found)} joystick write(s) outside motion_core.py — route them through MotionCore", file=sys.stderr)
    return 0 if args.list else 1


if __name__ == "__main__":
    sys.exit(main())
