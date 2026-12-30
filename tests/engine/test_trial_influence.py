"""Independent finite-order oracle, malformed interventions and decision scope."""

from itertools import permutations
from statistics import mean

import pytest

from ironmule._experience_store import sha
from ironmule.trial_influence import contrast, target


def test_exact_order_integral_and_nonadditive_residual():
    authors = ("a", "b", "c", "d", "e")
    # Two interventions help in isolation but interfere. A negative main
    # effect is a valid observation, never a reason to clip a loss to zero.
    values = {
        k: 11 + 4 * (k & 1) + 2 * ((k >> 1) & 1) - 7 * ((k & 3) == 3) - ((k >> 4) & 1)
        for k in range(32)
    }
    proof = contrast(authors, values)
    oracle = {a: [] for a in authors}
    for path in permutations(range(5)):
        k = 0
        for bit in path:
            prev = values[k]
            k |= 1 << bit
            oracle[authors[bit]].append(values[k] - prev)
    for name in authors:
        assert mean(oracle[name]) == pytest.approx(proof["effects"][name]["mean"])
    assert [row for row in proof["interactions"] if row[2]] == [["a", "b", -7.0]]
    assert proof["change"] == -2 and not proof["hardware_cause"]
    for bad in [
        values | {5: float("inf")},
        values | {0: False},
        values | {32: 0},
        {k: v for k, v in values.items() if k != 27},
    ]:
        with pytest.raises(ValueError):
            contrast(authors, bad)


def test_wrong_parent_unrelated_failure_or_already_clean_never_grants_a_repair():
    stable, bad = sha(b"latest"), sha(b"stale")
    a, b, c, d, e, f = [sha(q.encode()) for q in "abcdef"]
    options = (
        (bad, a, ("carry",), 45),
        (stable, b, ("carry", "lead"), 35),
        (stable, c, ("carry",), 4),
        (stable, d, (), 17),
        (stable, e, ("carry",), 1),
        (stable, f, ("carry",), -1),
    )
    assert target(stable, "carry", options) == (c, e)
    assert target(stable, "lead", options) == ()
    assert target(stable, "carry", options[:2]) == ()
    with pytest.raises(ValueError):
        target(stable, "carry", (*options, options[2]))
    with pytest.raises(ValueError):
        target(stable, "carry", ((stable, c, ("carry", "carry"), 9),))
