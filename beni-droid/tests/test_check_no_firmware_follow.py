"""scripts/check_no_firmware_follow.py: firmware follow/tracking starts fail the gate; the repo is clean."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_no_firmware_follow.py"
_SPEC = importlib.util.spec_from_file_location("check_no_firmware_follow", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
chk = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chk)


def _found(src: str) -> list[str]:
    return [what for _line, what in chk.find_violations(src)]


def test_firmware_follow_starts_are_violations() -> None:
    assert _found("await client.tracking.lock_target(3)")
    assert _found("await client.tracking.set_follow_mode(mode=1)")
    assert _found("tr = client.tracking\nawait tr.set_follow_mode(1)")  # an alias still names the starter
    assert _found("await getattr(client, 'tracking').switch_target_type(1)")
    assert _found("x = CameraSubMode.FOLLOW_TRAIL")
    assert _found("from nebi.types import FOLLOW_ORBIT")
    assert _found("p = build_follow_mode_params(distance_m=2.0)")
    assert _found("await m.set_mission(MissionId.CAMERA, int(CameraSubMode.SPOTLIGHT))")
    assert _found("await m.set_mission(MissionId.CAMERA, 1)")


def test_the_retired_firmware_follow_map_would_fail() -> None:
    old = 'FOLLOW_MAP = {"trail": CameraSubMode.FOLLOW_TRAIL, "orbit": CameraSubMode.FOLLOW_ORBIT}'
    assert len(_found(old)) == 2


def test_allowed_forms() -> None:
    assert not _found("await client.tracking.unlock_target(timeout=1.5)")  # only ends firmware tracking
    assert not _found("from beni_droid.motion_core import FOLLOW_SOURCE\nx = FOLLOW_SOURCE")  # MotionCore's own names
    assert not _found("await m.set_mission(MissionId.CAMERA, int(CameraSubMode.MANUAL), timeout=1.5)")
    assert not _found("client.telemetry.tracking_active")


def test_repo_is_clean() -> None:
    assert chk.scan() == []
