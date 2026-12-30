"""Prove the two-stage schedule search against a separate prefix enumeration."""

from collections import Counter
from functools import lru_cache

import pytest

from ironmule import fragment_schedule as dag
from lab.portable_gpu import dream_fragments469 as gen
from lab.portable_gpu import dream_fragments469_host as host


def _histogram(weights):
    # Independent forward propagation. Keep counts at every peak and area,
    # including non-optimal prefixes that a suffix-only criterion may miss.
    definitions = {node.name: node for node in dag.GRAPH}

    @lru_cache(None)
    def advance(done):
        if len(done) == 15:
            return Counter({(0, 0): 1})
        available = [
            item
            for name, item in definitions.items()
            if name not in done
            and set(item.consumes) <= done
            and dag.BARRIERS.get(name, None) in done | {None}
        ]
        used = {
            key
            for name, node in definitions.items()
            if name not in done
            for key in node.consumes
            if key in done
        }
        live = sum(definitions[k].words for k in used)
        charge = sum(
            definitions[k].words
            * ({"c": weights.matrix, "g": weights.converted}.get(k[0], 1))
            for k in used
        )
        counts = Counter()
        for choice in available:
            for (p, a), v in advance(done | {choice.name}).items():
                counts[(max(p, live + choice.words + choice.scratch), a + charge)] += v
        return counts

    return advance(frozenset())


def test_cost_and_ties_include_even_expensive_nonoptimal_prefixes():
    for factor in ((1, 1), (4, 4), (5, 5), (5, 3), (6, 3), (2, 30)):
        w = dag.Weights(*factor)
        hist = _histogram(w)
        schedule, peak, area, total, ties, states = dag.solve(w)
        assert min(hist) == (peak, area) == dag.assess(schedule, w)[:2]
        assert hist[(peak, area)] == ties and sum(hist.values()) == total == 846000
        assert peak == 24 < dag.assess(dag.BASELINE, w)[0] == 28 and states == 185
    assert dag.solve(dag.Weights(4, 4))[0] != dag.solve(dag.Weights(5, 3))[0]


def test_topology_preserves_floating_order_even_when_input_words_are_all_present():
    w = dag.Weights(4, 4)
    for first, later in (
        ("x", "a0"),
        ("r0", "c00"),
        ("g0", "u00"),
        ("c11", "u11"),
        ("u00", "u10"),
    ):
        path = list(dag.BASELINE)
        # Hold all other dependency edges fixed for the last order check.
        path.remove(first)
        path.insert(path.index(later) + 1, first)
        with pytest.raises(ValueError):
            dag.assess(tuple(path), w)
    with pytest.raises(ValueError):
        dag.assess(("x",) + dag.BASELINE[1:-1] + ("x",), w)
    for value in (0, -1, True, 33, 1.0):
        with pytest.raises(ValueError):
            dag.Weights(value, 1)
    with pytest.raises(ValueError):
        dag.from_pressure({"region_peak": 80, "first_peak_producers": {"Dot": 45}})


def test_period_uses_absolute_indices_for_columns_and_register_residue_for_scales():
    assert dag.window() == 2
    table = host.language()
    for window in (False, True):
        (start, stop), dictionary = table[int(window)]
        assert stop.count("}") == 1 + int(window)
        assert start.count("for (int") == 1 + int(window)
        for i in range(4):
            for h in range(2):
                g = 2 * i + h
                index = 2 * (i % 2) + h if window else g & 3
                assert index == g % 4
                s = dictionary[f"g{h}"]
                assert f"g=2*pair+{h};" in s and s.count("kept433[") == 2
                assert (
                    s.count(f"kept433[2*local469+{h}]" if window else "kept433[g & 3]")
                    == 2
                )
                for p in (0, 1):
                    assert f"B.x[0]=right469_{p}[{2 * h}]" in dictionary[f"c{h}{p}"]
                    u = dictionary[f"u{h}{p}"]
                    assert (
                        f"g=2*pair+{h};" in u
                        and f"288*{p};" in u
                        and u.count(f"sum[{4 * p}+l]") == 2
                    )


def test_cpu_grouping_never_aliases_another_parent_or_numerical_path():
    assert len(gen.CPU) == 12 and len(gen.ARMS) == 20
    assert len(set(map(gen.symbol, gen.ARMS))) == 20
    for k in gen.ARMS:
        other = gen.cpu_control(k)
        assert other in gen.CPU and gen.ancestor(k) == gen.ancestor(other)
        assert gen.flags(k)[1:] == gen.flags(other)[1:]
        assert gen.path(k).local.width == 16
        if k != other:
            assert gen.flags(k)[0] and not gen.flags(other)[0]
    for s in ("j16x4", "bj8x4", "bj16x1", "wj16p4;", "wj16p4\n", "", None):
        with pytest.raises(ValueError):
            gen.ancestor(s)
