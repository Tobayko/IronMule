"""An elapsed model must not turn overlapping work into extra time saved."""

import random
from collections import Counter
from fractions import Fraction
from itertools import permutations, product

import pytest

from ironmule.critical_path import Span, Step, Timeline, amdahl, occupancy


def test_elapsed_partition_matches_discrete_oracle_for_nested_intervals():
    rng = random.Random(69866)
    for count in range(32):
        rows = []
        for _ in range(count):
            start = rng.randrange(32)
            rows.append(
                Span(
                    rng.choice(("prefill", "decode", "queue")),
                    rng.choice(("cpu", "gpu", "wait")),
                    start,
                    rng.randrange(start + 1, 33),
                )
            )
        info = occupancy(32, rows)
        grid = [[s for s in rows if s.start <= t < s.stop] for t in range(32)]
        families = [{x.family for x in cell} for cell in grid]
        assert info["union_ns"] == sum(bool(cell) for cell in grid)
        assert info["work_ns"] == sum(map(len, grid))
        assert info["duplicate_ns"] == sum(max(0, len(v) - 1) for v in grid)
        assert info["concurrent_ns"] == sum(len(v) > 1 for v in grid)
        assert info["parallel_families_ns"] == sum(len(v) > 1 for v in families)
        assert info["domain_partitions_ns"] == Counter(
            "+".join(sorted({x.domain for x in v})) for v in grid if v
        )
        for family, record in info["families"].items():
            assert record["covered_ns"] == sum(family in v for v in families)
            assert record["exclusive_ns"] == sum({family} == v for v in families)
        assert info["idle_ns"] is None and info["critical_path_ns"] is None
        assert occupancy(32, reversed(rows)) == info


def test_path_switch_respects_resource_order_and_unexplained_release_gaps():
    rows = (
        Step("tokenize", Span("tokenization", "cpu", 1, 3)),
        Step("cpu", Span("plan", "cpu", 3, 11), ("tokenize",)),
        Step("prefill", Span("mmq", "gpu", 3, 9), ("tokenize",), "s"),
        Step("decode", Span("mmq", "gpu", 9, 13), stream="s"),
        Step("join", Span("sample", "cpu", 14, 16), ("cpu", "decode")),
    )
    for inputs in permutations(rows):
        clock = Timeline(17, inputs)
        assert clock.critical() == {
            "wall_ns": 17,
            "path": ["tokenize", "prefill", "decode", "join"],
            "work_ns": {"tokenization": 2, "mmq": 10, "sample": 2},
            "accounted_ns": 14,
            "unattributed_ns": 3,
            "extent": "declared_dependencies",
        }
        gain = clock.opportunity("mmq")
        assert gain["removable_ns"] == 2
        assert gain["double_speed"]["projected_ns"] == 15
        assert gain["independent_serial"]["projected_ns"] == 12
        assert clock.opportunity("plan")["removable_ns"] == 0
        for a, b in product((0, 1, 2), repeat=2):
            trial = clock.project(
                {"mmq": Fraction(a, 2), "plan": Fraction(b, 2)}, overhead_ns=1
            )
            assert trial["projected_ns"] == 8 + max(5 * a, 4 * b)
            assert trial["measured_gain"] is None


def test_bad_clocks_dependencies_and_false_stream_concurrency_refused():
    with pytest.raises(ValueError):
        Span("bad", "cpu", False, 3)
    a = Step("a", Span("same", "cpu", 1, 3), stream="x")
    for broken in (
        a,
        Step("b", Span("y", "cpu", 2, 4), stream="x"),
        Step("b", Span("y", "gpu", 2, 5), ("a",)),
        Step("b", Span("y", "cpu", 3, 4), ("unknown",)),
    ):
        with pytest.raises(ValueError):
            Timeline(5, (a, broken))
    with pytest.raises(ValueError):
        occupancy(2, [a.span])
    with pytest.raises(ValueError):
        amdahl(3, 4)
    full = Timeline(3, (Step("k", Span("mmq", "gpu", 0, 3)),))
    assert full.opportunity("mmq")["elimination"]["speedup"] is None
    with pytest.raises(ValueError):
        full.project({"unknown": Fraction(0)})
    assert amdahl(1000, 300, Fraction(1, 2))["speedup"] == pytest.approx(1 / 0.85)
