import math

import pytest

from beni_droid.grid_review import GridReview


def test_age_range_and_reset():
    r = GridReview()
    for t in range(25):
        row = r.add("a", t, (0.025, 0.025, 0), [(20, 0), (21, 0), (20, 0)] if t == 0 else [], [])
    assert row["seen"] == 1 and row["active"] == 0
    with pytest.raises(ValueError):
        r.add("a", 24, (0, 0, 0), [], [])
    assert r.add("a", 29, (0, 0, 0), [], [])["seen"] == 0
    assert r.add("b", 0, (0, 0, 0), [], [])["segment"] == 3


def test_distinct_viewpoints():
    r = GridReview()
    for i in range(3):
        assert r.add("a", i, (0.6, 0, i), [(0, 0)], [])["multiview"] == 0
    assert r.add("a", 3, (0, 0.6, 0), [(0, 0)], [])["multiview"] == 1


@pytest.mark.parametrize(("gap", "rotates", "expected"), [(0, True, True), (5, True, False), (0, False, False)])
def test_circuit(gap, rotates, expected):
    r = GridReview()
    for i in range(41):
        h = math.tau * i / 40
        x, y = math.cos(h), math.sin(h)
        cells = [(round(x * 20) + j, round(y * 20) + 6) for j in range(-10, 10)]
        row = r.add("a", i + (gap if i >= 20 else 0), (x, y, h if rotates else 0), cells, cells)
    assert row["circuit"] is expected
    assert row["revisit"] is (not gap)
