"""No clock repair can fix a different, unmodified loss."""

from math import nextafter

import pytest

from lab.portable_gpu import dream_utility_bounds as bounds


def test_repair_calculates_exact_stricter_target_across_orders_in_opposite_directions():
    a, b = "mixed.ttft_p95_ms", "mixed.output_tps"
    rows = [{a: [20, 18, 17], b: [30, 32, 31]}, {a: [25, 21, 23], b: [52, 50, 55]}]
    assert bounds.gaps(rows, [a, b]) == {a: 1 / 18, b: 5 / 50}
    rows[0][a][1] = nextafter(17.0, 18.0)
    assert bounds.gaps(rows, [a, b])[a] > 0
    with pytest.raises(ValueError, match="orders"):
        bounds.gaps(rows[:1], [a, b])


def test_repair_sets_do_not_mix_two_candidates_or_treat_tied_costs_as_a_loss():
    rows = [{"x": [1, 1, 1]}] * 2
    assert bounds.gaps(rows, ["x"]) == {}
    panels = [[{"x": 0.2, "y": 0.3}, {"x": 0.1, "z": 0.2}], [{}]]
    d = bounds.bound(panels, ["x", "y", "z"])
    assert d["minimum"][0]["n"] == 2
    assert len(d["minimum"][0]["settings"]) == 2
    results = {tuple(t["metrics"]): t["panels"] for t in d["options"]}
    assert results[()] == results[("x",)] == results[("y", "z")] == 1
    assert results[("x", "z")] == results[("x", "y")] == 2


def test_invalid_or_incomplete_panels_cannot_turn_into_a_repair():
    with pytest.raises(ValueError, match="bad clock"):
        bounds.gaps([{"x": [0, 1, 1]}] * 2, ["x"])
    with pytest.raises(ValueError, match="repair space"):
        bounds.bound([[]], ["x"])
    with pytest.raises(ValueError, match="repair space"):
        bounds.bound([[{"y": 0.1}]], ["x"])
