"""Bench support: the env may lower MotionCore's speed caps (crawl-speed first floor session) but never raise them."""

from __future__ import annotations

import pytest

from beni_droid.config import DroidConfig, _env_speed_cap


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 0.60), ("", 0.60), ("0.15", 0.15), ("0", 0.0), ("0.9", 0.60), ("nan", 0.60), ("inf", 0.60), ("-1", 0.60), ("fast", 0.60)],
)
def test_env_speed_cap_only_lowers(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: float) -> None:
    if raw is None:
        monkeypatch.delenv("BENI_TEST_CAP", raising=False)
    else:
        monkeypatch.setenv("BENI_TEST_CAP", raw)
    assert _env_speed_cap("BENI_TEST_CAP", 0.60) == expected


def test_from_env_reads_both_caps(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("BENI_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BENI_MOTION_SPEED_CAP_CLEAR_MPS", "0.15")
    monkeypatch.setenv("BENI_MOTION_SPEED_CAP_PEOPLE_MPS", "0.1")
    cfg = DroidConfig.from_env()
    assert cfg.motion_speed_cap_clear_mps == 0.15
    assert cfg.motion_speed_cap_people_mps == 0.1


def test_zero_cap_reaches_motion_core_as_zero() -> None:
    from beni_droid.actions import _cfg_or

    class C:
        motion_speed_cap_clear_mps = 0.0

    assert _cfg_or(C(), "motion_speed_cap_clear_mps", 0.60) == 0.0
    assert _cfg_or(object(), "motion_speed_cap_clear_mps", 0.60) == 0.60
