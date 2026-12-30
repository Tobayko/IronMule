"""Exact random baseline, causal query isolation, cost boundaries and aliases."""

from fractions import Fraction
from itertools import permutations

import pytest

from ironmule import trial_cube as cube
from lab.portable_gpu import dream_interaction667_panel as plan
from lab.portable_gpu import dream_interaction667_search as policy


def observations(hits=(), ns=500_000_000):
    return tuple(
        policy.Observation(
            tuple(v + (i % 3) for v in plan.LIMITS), str(i) * 64, ns, i in hits
        )
        for i in range(8)
    )


def fixed(rows):
    prior = tuple(
        cube.Cube(str(i) * 64, plan.DOMAIN, tuple(p.values for p in rows))
        for i in range(6)
    )
    models, oneless, j, _ = plan.train(prior)
    return policy.Decision("f" * 64, (4, 2, 1, 7, 3, 6, 5, 0), j), models, oneless


def test_random_expectation_and_ranks_match_direct_enumeration():
    """Includes all misses, cutoff ranks, hit at zero and the no-hit regime."""
    for pool in ((), (7,), (2, 6, 1), (3, 0)):
        rows = observations(pool)
        decision, models, _ = fixed(observations())
        result = policy.race(policy.BUDGETS["slots"], decision, models, rows, pool, 51)
        metrics = result["metrics"]["uniform"]
        orders = [(0, *t) for t in permutations(range(1, 8), 4)]
        winners = [next((j for j in o if j in pool), None) for o in orders]
        lost = sum(pool.index(j) if j is not None else len(pool) for j in winners)
        assert metrics["regret"] == Fraction(lost, 840)
        for i in range(1, 6):
            assert metrics["prefix"][i - 1] == Fraction(
                sum(bool(set(o[:i]) & set(pool)) for o in orders), 840
            )
        assert metrics["hits"] == metrics["prefix"][-1]
        assert metrics["area"] == sum(metrics["prefix"])
        if pool == (7,):
            assert metrics["hits"] == Fraction(4, 7)
            assert metrics["first_position"] == Fraction(7, 2)
            assert metrics["cost_per_hit"] > metrics["first_ns"]
        elif not pool:
            assert (
                metrics["total_ns"] == 2_500_000_051 and metrics["cost_per_hit"] is None
            )
            assert metrics["regret"] == 0 and metrics["first_position"] is None
        else:
            assert metrics["first_ns"] is not None


def test_exact_reserve_and_aliases_do_not_mint_time_or_hits():
    """Spending one more ns than the remaining reserve must block the next read."""
    for ns, expected in ((1_000_000_000, 3), (1_000_000_001, 2)):
        rows = observations((), ns)
        calls = []

        def ask(seen, calls=calls):
            calls.append(len(seen))
            return len(seen)

        out = policy.play(policy.BUDGETS["time"], rows.__getitem__, ask)
        assert calls == list(range(expected)) and out["ns"] == expected * ns
    rows = list(observations((), 1_000_000_000))
    rows[1] = policy.Observation(rows[0].values, rows[0].image, rows[0].ns, True)
    result = policy.play(policy.BUDGETS["time"], rows.__getitem__, len)
    assert result["attempts"] == 4 and result["hit"] is None and result["distinct"] == 3
    rows[1] = policy.Observation(rows[0].values, rows[0].image, rows[0].ns - 1, True)
    with pytest.raises(ValueError):
        policy.play(policy.BUDGETS["time"], rows.__getitem__, len)
    for invalid in (False, 0, 2_000_000_001):
        with pytest.raises(ValueError):
            policy.Observation(rows[0].values, rows[0].image, invalid, False)


def test_decisions_precede_their_labels_and_do_not_see_untouched_cells():
    """Only alter observations that would be acquired after the tested choice."""
    rows = observations()
    decision, models, oneless = fixed(rows)
    baseline = policy.race(policy.BUDGETS["slots"], decision, models, rows, (), 300)
    forecast = policy.forecast(
        cube.Cube(decision.identity, plan.DOMAIN, tuple(r.values for r in rows)),
        models,
        oneless,
    )
    for name in policy.RULES:
        order = tuple(i for i, _, _ in baseline["paths"][name]["path"])
        if name in policy.LEARNERS:
            assert order[:4] == cube.OBSERVED and order[4] == forecast["choices"][name]
        for position in range(len(order)):
            prefix = order[:position]
            other = tuple(
                r
                if i in prefix
                else policy.Observation(
                    tuple(v + 211 for v in r.values), r.image, 1, True
                )
                for i, r in enumerate(rows)
            )
            chosen = policy.play(
                policy.BUDGETS["slots"],
                other.__getitem__,
                lambda seen, m=name: decision.choose(m, seen, models.get(m)),
            )
            assert (
                chosen["hit"] == order[position] and chosen["attempts"] == position + 1
            )
    assert forecast["strict"] is False
    with pytest.raises(ValueError):
        decision.choose("6", ((0, rows[0].values), (1, rows[1].values)), models["6"])
    with pytest.raises(ValueError):
        policy.play(policy.BUDGETS["slots"], rows.__getitem__, lambda _: 0)
