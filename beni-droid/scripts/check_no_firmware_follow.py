#!/usr/bin/env python3
"""No firmware follow: follow-me translates only as leased MotionCore targets (`follow_runner.py`).

Firmware follow/tracking drives the robot itself, outside MotionCore's people rule, deadman and speed cap. Everywhere
in src/beni_droid and scripts it is an error to:
  * reference any `<x>.tracking.<attr>` other than `unlock_target` (which only ends firmware tracking), e.g.
    `client.tracking.lock_target(...)`, `client.tracking.set_follow_mode(...)`
  * reference the tracking starters `lock_target`, `lock_point` or `set_follow_mode` on anything (aliases included)
  * reference nebi's firmware follow camera missions: `CameraSubMode.FOLLOW_*` / `CameraSubMode.SPOTLIGHT`, or the names
    FOLLOW_TRAIL, FOLLOW_PARALLEL, FOLLOW_LEAD, FOLLOW_ORBIT anywhere (attribute, name or import)
  * call `.set_mission(MissionId.CAMERA, <sub mode>)` with any sub mode other than `CameraSubMode.MANUAL`
  * call `build_follow_mode_params` (the firmware follow mission parameters; defined in sdk_protocol.py)
(beni-droid's own `FOLLOW_SOURCE`, `FOLLOW_STANDOFF_M`... are MotionCore/policy constants, not firmware missions.)

Usage:
  check_no_firmware_follow.py          # exit 1 and list every violation
  check_no_firmware_follow.py --list   # same listing, exit 0
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src/beni_droid", "scripts")
TRACKING_ALLOWED = frozenset({"unlock_target"})
STARTERS = frozenset({"lock_target", "lock_point", "set_follow_mode"})
BUILDERS = frozenset({"build_follow_mode_params"})
FIRMWARE_FOLLOW = frozenset({"FOLLOW_TRAIL", "FOLLOW_PARALLEL", "FOLLOW_LEAD", "FOLLOW_ORBIT"})


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int" and node.args:
        return _dotted(node.args[0])
    return ""


def _camera_submode_problem(node: ast.Call) -> str:
    """`.set_mission(MissionId.CAMERA, sub)` with a sub mode other than CameraSubMode.MANUAL."""
    if not (isinstance(node.func, ast.Attribute) and node.func.attr == "set_mission" and node.args):
        return ""
    if not _dotted(node.args[0]).endswith("MissionId.CAMERA"):
        return ""
    sub = node.args[1] if len(node.args) > 1 else next((k.value for k in node.keywords if k.arg in ("sub_mode", "sub")), None)
    return "" if sub is not None and _dotted(sub).endswith("CameraSubMode.MANUAL") else "set_mission(MissionId.CAMERA, <not MANUAL>)"


def _is_tracking(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "tracking"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
        arg = node.args[1]
        return isinstance(arg, ast.Constant) and arg.value == "tracking"
    return False


def find_violations(source: str) -> list[tuple[int, str]]:
    """(line, description) for every firmware follow/tracking reference in `source`."""
    tree = ast.parse(source)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if _is_tracking(node.value) and node.attr not in TRACKING_ALLOWED:
                out.append((node.lineno, f".tracking.{node.attr}"))
            elif node.attr in STARTERS:
                out.append((node.lineno, f".{node.attr}"))
            if node.attr in FIRMWARE_FOLLOW or (_dotted(node.value).endswith("CameraSubMode")
                                                 and (node.attr.startswith("FOLLOW_") or node.attr == "SPOTLIGHT")):
                out.append((node.lineno, f".{node.attr}"))
        elif isinstance(node, ast.Name) and (node.id in FIRMWARE_FOLLOW or node.id in STARTERS):
            out.append((node.lineno, node.id))
        elif isinstance(node, ast.alias) and node.name in FIRMWARE_FOLLOW | STARTERS | BUILDERS:
            out.append((getattr(node, "lineno", 0), f"import {node.name}"))
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if name in BUILDERS:
                out.append((node.lineno, f"{name}()"))
            why = _camera_submode_problem(node)
            if why:
                out.append((node.lineno, why))
    return sorted(set(out))


def scan(root: Path = ROOT) -> list[tuple[str, int, str]]:
    found: list[tuple[str, int, str]] = []
    for d in SCAN_DIRS:
        for path in sorted((root / d).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel == "scripts/check_no_firmware_follow.py":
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
        print("no-firmware-follow: OK (no firmware follow/tracking starts; follow runs as leased MotionCore targets)")
        return 0
    print(f"no-firmware-follow: {len(found)} firmware follow/tracking reference(s) — follow must go through MotionCore", file=sys.stderr)
    return 0 if args.list else 1


if __name__ == "__main__":
    sys.exit(main())
