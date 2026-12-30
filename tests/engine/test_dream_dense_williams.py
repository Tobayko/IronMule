"""Regressions for an unbalanced screen, the integer IR and costly search leakage."""

import math
from dataclasses import replace

import pytest

from lab.portable_gpu import dream_dense_ir as ir
from lab.portable_gpu import dream_dense_learning as learning
from lab.portable_gpu import dream_dense_study as study
from lab.portable_gpu import dream_dense_verify as verify
from lab.portable_gpu import dream_dense_williams as corrected
from lab.portable_gpu import dream_dense_worker as pilot


def test_reconstruct_original_failure_before_any_native_call():
    rows = [pilot.schedule("timed", i, j, 8)[1::6] for i in range(6) for j in range(4)]
    counts = verify.census(rows)
    assert sum(v != 3 for block in counts for v in block) == 32
    with pytest.raises(ValueError, match="imbalanced schedule"):
        verify.balanced(rows, 340)
    with pytest.raises(ValueError, match="imbalanced schedule"):
        verify.balanced(rows, 342)


def test_independent_reconstruction_and_no_equal_slot_loophole():
    corrected.guard()
    roster = []
    for case in range(6):
        for layer in range(4):
            seq = corrected.schedule("timed", case, layer, 8)
            row = seq[1::6]
            assert seq == verify.order(case, layer, 8, 342)
            assert seq == [v for k in row for v in (0, k, 0, k, 0, 0)]
            roster.append(row)
    assert verify.balanced(roster, 342) == [[3] * 8 for _ in range(8)]
    cyclic = [[1 + (k + j) % 8 for j in range(8)] for k in range(24)]
    with pytest.raises(ValueError, match="neighbour"):
        verify.balanced(cyclic, 342)
    roster[0], roster[9] = roster[9], roster[0]
    with pytest.raises(ValueError, match="square"):
        verify.balanced(roster, 342)


def test_compiler_accepts_only_bounded_numeric_ir_and_distinct_programs():
    options = ir.universe()
    assert (
        len({p.name for p in options})
        == len({ir.emit(p) for p in options})
        == len(options)
        > 8
    )
    for p in options:
        assert p.registers <= 32
        assert p.accumulators >= 6
        assert 4096 % (2 * p.pairs) == 0
        assert all(
            ((n + p.columns - 1) // p.columns) * p.columns <= 329 for n in range(2, 321)
        )
    for edit in (
        {"pairs": True},
        {"pairs": "1;untrusted"},
        {"interleave": 1},
        {"columns": 11},
        {"pairs": 4, "columns": 8},
        {"preload": None},
    ):
        with pytest.raises(ValueError):
            replace(options[0], **edit)
    with pytest.raises(ValueError):
        ir.emit(object())


def test_overlapped_worker_time_is_a_union_and_a_strict_veto_on_different_bits():
    pair = [
        [1, 4, 5, 21, 3, 7, 1, 4096, 1024, 0, 24576, 0, 0],
        [2, 3, 4, 22, 4, 9, 1, 4096, 1024, 0, 24576, 0, 0],
    ]
    assert verify.workers(pair, 0, 23, 6, 1) == [21, 9, 17, 2]
    for field in (6, 7, 8, 9, 10, 11, 12):
        changed = pair[1].copy()
        changed[field] += 1
        with pytest.raises(ValueError):
            verify.workers([pair[0], changed], 0, 23, 6, 1)
    for variant in (10, 11, 12, 16):
        # A tie with the faster second control always fails, even below the mean.
        result = study.row([(0, 20, 19), (1, variant, 7), (0, 10, 10)])
        assert not result["won"] and result["saved"] <= 0


def options():
    return {
        i: p
        for i, p in enumerate(
            (v for v in ir.universe() if v.preload and v.accumulators == 12), 1
        )
    }


def test_recursive_ridge_reproduces_closed_form_for_repeated_mixed_feedback():
    model = learning.Response()
    program = options()[1]
    samples = [
        learning.Result(0.12, 0.06, True, 100),
        learning.Result(-0.14, -0.25, False, 290),
    ]
    for y in samples:
        model.add(program, 52, y)
    # For two equal feature vectors, apply the exact rank-one inverse.
    x = learning.features(program, 52)
    norm = math.fsum(t * t for t in x)
    expected = norm / (1 + len(samples) * norm)
    means, variance, _ = model.moments(program, 52)
    assert variance == pytest.approx(expected, abs=1e-12)
    assert means == pytest.approx(
        [expected * v for v in (-0.02, -0.19, 1, 390 / learning.quantum(52))], abs=1e-12
    )
    assert model.count == 2


def test_do_not_leak_a_sibling_or_buy_an_over_budget_observation():
    arms = options()
    sample = learning.Result(-0.05, -0.08, False, 1)
    with pytest.raises(ValueError, match="leak"):
        learning.trajectory(
            "posterior", arms, 0, {(2, 1): sample}, lambda *args: sample
        )
    cap = learning.LIMIT * learning.quantum(110)
    with pytest.raises(ValueError, match="overspend"):
        learning.trajectory(
            "no_prior", arms, 0, {}, lambda *args: replace(sample, elapsed=cap + 1)
        )
    seen = []

    def timeout(k, left):
        seen.append((k, left))

    outcome = learning.trajectory("posterior", arms, 0, {}, timeout)
    assert len(seen) == 1 and seen[0][1] == outcome["spent"] == cap
    assert outcome["first"] is None and outcome["actions"][0]["timed_out"]
    assert "saving" not in outcome["actions"][0]


def test_common_cap_exhaustive_random_and_no_advantage_when_informationally_tied():
    arms = options()
    assert len(arms) == 8
    table = {
        (i, k): learning.Result(0.2, 0.01, True, 900) for i in range(6) for k in arms
    }
    results, _, admit = learning.evaluate(table, arms)
    assert not admit and results["random"]["trajectories"] == 6 * 336
    for method, stats in results.items():
        assert (
            stats["regret"] == 0 and stats["hit_rate"] == 1 and stats["timeouts"] == 0
        )
        assert stats["mean_actions"] == (1 if method == "fixed" else 3)
        assert stats["mean_trials_if_hit"] == 1 and stats["mean_ns_if_hit"] == 900
        assert stats["cost_ns_per_hit"] == (900 if method == "fixed" else 2700)


def test_research_admission_requires_the_preregistered_cross_case_margin():
    from lab.portable_gpu.dream_dense_route import rank

    def trace(medians):
        return {
            "overall": {
                "n": 48,
                "passed": sum(8 if m > 0 else 7 for m in medians),
                "saved": {"median": 0.2},
            },
            "cases": [
                {
                    "n": 8,
                    "passed": 8 if m > 0 else 7,
                    "saved": {"minimum": m, "median": m},
                }
                for m in medians
            ],
        }

    traces = {str(i): trace([0.039999, 0.2, 0, 0, 0, 0]) for i in range(1, 9)}
    assert rank(traces)[0] is None
    traces["7"] = trace([0.04, 0, 0, 0, 0, 0])
    assert rank(traces)[0] == 7
    traces["4"] = trace([0, 0.04, 0.05, 0, 0, 0])
    assert rank(traces)[0] == 4
    traces["8"] = trace([0.04, 0.01, 0.01, 0.01, 0.01, 0.01])
    assert rank(traces)[0] == 8
    traces["8"]["cases"][0]["passed"] = 7
    with pytest.raises(ValueError):
        rank(traces)
