"""Protect interval bounds and prevent future timing leakage into AA forecasts."""

from fractions import Fraction as F
from itertools import product

import pytest

from lab.portable_gpu import dream_drift217 as drift
from lab.portable_gpu import dream_drift218 as wave
from lab.portable_gpu import dream_drift219 as model


def test_brackets_match_all_enumerated_one_nanosecond_cpu_schedules():
    # Keep only CPU paths hitting all four observations in their brackets.
    brackets = [[1, 1, 2], [5, 4, 6], [7, 6, 8], [11, 8, 12]]
    feasible = []
    for steps in product((0, 1), repeat=11):
        cpu = [1]
        for dx in steps:
            cpu.append(cpu[-1] + dx)
        if all(c in cpu[a - 1 : b] for a, c, b in brackets):
            feasible.append([cpu[4] - cpu[1], cpu[10] - cpu[7]])
    assert feasible
    assert drift.charges(brackets) == [
        [min(xs), max(xs)] for xs in zip(*feasible, strict=True)
    ]


def test_two_locally_plausible_windows_can_conflict_on_the_same_thread():
    a = [[1, 1, 2], [10, 8, 10]]
    b = [[11, 11, 11], [18, 16, 19]]
    assert drift.charges(a) and drift.charges(b)
    with pytest.raises(ValueError, match="unresolved"):
        drift.charges(a + b)


def row(left, right):
    width = max(left, right) + 20
    spans = [(1, left + 21), (1, right + 21)]
    return {
        "outer": width + 2,
        "parts": drift.workers.partition(*spans),
        "windows": spans,
        "cpu": [[left, left], [right, right]],
        "before": 1,
        "after": 1,
    }


@pytest.mark.parametrize(
    "a,b,kind,excluded",
    [
        ((10, 20), (11, 22), "both", False),
        ((10, 20), (12, 22), "both", True),
        ((10, 20), (9, 20), "neither", True),
        ((10, 20), (22, 18), "one", True),
        ((10, 10), (10, 10), "neither", False),
    ],
)
def test_shared_change_and_cpu_path_switch(a, b, kind, excluded):
    result = drift.change(row(*a), row(*b))
    assert result["rising"] == kind and result["scale_excluded"] == excluded
    assert result["aligned"] == [max(b) - max(a)] * 2
    assert sum(result["parts"].values()) == max(b) - max(a)


def test_overlapping_clock_limits_are_not_zero_or_one_sided_effects():
    a, b = row(10, 20), row(10, 21)
    a["cpu"][0] = [9, 11]
    assert drift.change(a, b)["rising"] == "unknown"
    b["parts"]["both"] += 1
    with pytest.raises(ValueError, match="partition"):
        drift.change(a, b)


@pytest.mark.parametrize("stage", ["fit", "check", "direct-left", "00", "other"])
def test_only_admitted_stages_can_reach_any_calculation(stage):
    with pytest.raises(ValueError, match="excluded phase"):
        drift.series({}, stage)


def test_foreign_cpu_stream_is_not_a_valid_replay():
    with pytest.raises(ValueError, match="foreign archive"):
        drift.series({"direct-left.txt": b"Q 1\n"}, "left")


@pytest.mark.parametrize(
    "times",
    [(0, 1, 2, 3), (10, 12, 105, 501), (2**61, 2**61 + 1, 2**61 + 9, 2**61 + 19)],
)
def test_two_time_coordinates_remove_their_own_quadratic_trend(times):
    weights = wave.weights(times)
    vals = [1 + 2 * x + 3 * x * x for x in times]
    assert wave.contrast([(v, v) for v in vals], weights) == [0, 0]
    assert wave.contrast([(1, 1), (3, 3), (1, 1), (3, 3)], weights) == [2, 2]
    assert wave.pattern([(1, 1), (3, 3), (1, 1), (3, 3)], times)["alternation"] == 1


def test_disjoint_and_ambiguous_adjacent_wave_bounds():
    w = wave.weights([1, 2, 3, 4])
    assert w == [F(-1, 4), F(3, 4), F(-3, 4), F(1, 4)]
    xs = [(3, 4), (1, 2), (4, 5), (2, 3)]
    result = wave.contrast(xs, w)
    exact = [sum(x * y for x, y in zip(p, w, strict=True)) for p in product(*xs)]
    assert result == [min(exact), max(exact)]
    xs[0] = (1, 3)
    assert wave.pattern(xs, [1, 3, 6, 7])["alternation"] == 0
    with pytest.raises(ValueError):
        wave.weights([0, 5, 5, 8])


def work(n, reverse):
    def control(i):
        t = (n + 100) * (i + 1)
        return {
            "mode": "A",
            "outer": n + i,
            "begin": t,
            "windows": [(t + 1, t + n - 2), (t + 3, t + n - 2 - i)],
            "cpu": [[n - 4, n - 4], [n - 5 - i, n - 5 - i]],
        }

    controls = [control(i) for i in range(4)]
    other = [{"mode": "B"}, {"mode": "B"}]
    rows = other + controls if reverse else controls[:2] + other + controls[2:]
    return {
        "n": n,
        "rows": rows,
        "arm": "B",
        "case": 0,
        "slot": 0,
        "order": int(reverse),
    }


def test_only_four_uninterrupted_controls_support_alternation():
    assert "consistent" in wave.control(work(52, True))
    assert "consistent" not in wave.control(work(52, False))


@pytest.mark.parametrize("reverse", [False, True])
def test_changing_future_target_or_treatment_cannot_change_forecast(reverse):
    trained = model.training([work(52, False), work(110, True)])
    block = work(298, reverse)
    first = model.evaluate_one(trained, block)
    assert first["forecast_ns"]["warm"] == 300
    assert first["forecast_ns"]["last_score"] == 299
    for v in block["rows"]:
        if v["mode"] == "B":
            v["outer"] = 10**10
    block["rows"][-1] = {"mode": "A", "outer": 10**8}
    second = model.evaluate_one(trained, block)
    assert (
        first["prior"] == second["prior"]
        and first["forecast_ns"] == second["forecast_ns"]
    )
    assert first["errors_ppb"] != second["errors_ppb"]
    with pytest.raises(ValueError, match="boundary"):
        model.prefix(298, block["rows"])


def test_correlated_inputs_and_constant_columns():
    assert model.solve([(0, 1), (0, 1)], [40, 80]) == ["60", "0", "0"]
    with pytest.raises(ValueError, match="prefix"):
        model.Prefix(1, (1, 1, True), (0, 0, 0)).features(True)


def panel():
    rows = []
    for i, slot, arm, order in product(range(18, 27), (0, 1), "BP", (0, 1)):
        loss = {k: 100 for k in model.METHODS}
        loss["ridge"] = 0 if i == 18 else 110
        rows.append(
            {
                "case": i,
                "slot": slot,
                "arm": arm,
                "order": order,
                "n": (110, 52, 298)[(i - 18) // 3],
                "errors_ppb": loss,
            }
        )
    return rows


def test_single_case_advantage_and_duplicate_orders_do_not_pass():
    rows = panel()
    check = model.report(rows, "right")
    assert check["macro_ppb"]["ridge"] < check["macro_ppb"]["warm"]
    assert check["omit_one_ppb"]["18"]["ridge"] == 110
    assert not check["strict_advantage"]
    for bad in (rows[:-1], rows + [rows[0]], rows[1:] + [rows[1]]):
        with pytest.raises(ValueError, match="incomplete"):
            model.report(bad, "right")
    with pytest.raises(ValueError, match="calibration leak"):
        model.report(rows, "left")


def test_case_weighting_and_symmetric_loss():
    rows = panel()
    small = rows[0]
    large = [r for r in rows if r["case"] == 19]
    assert model.aggregate([small, *large])["ridge"] == F(110, 2)
    assert model.error(100, 300) == model.error(300, 100) == model.UNITS
