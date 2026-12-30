"""Matched study ablations of an offline decision, with no speed interpretation.

Compute exact Shapley values and pair interactions from a complete power
set. Average over orders of *studies*. A study can contain correlated rows.
The resulting attribution describes this algorithm and these observations.
It does not identify a hardware cause or an independent replication.
"""

from itertools import combinations
from math import comb, fsum, isfinite

from .trial_history import digest, integer, require


def contrast(factors, values):
    """Larger values are better. The empty set and all subsets are mandatory."""
    require(
        type(factors) is tuple
        and 1 <= len(factors) <= 12
        and all(type(f) is str and 0 < len(f) <= 64 for f in factors)
        and len(set(factors)) == len(factors)
    )
    n = len(factors)
    require(
        type(values) is dict
        and set(values) == set(range(1 << n))
        and all(
            type(k) is int and type(q) in (float, int) and abs(q) <= 1e9 and isfinite(q)
            for k, q in values.items()
        )
    )
    full = (1 << n) - 1

    def marginal(i):
        bit = 1 << i
        parts = [
            (values[k | bit] - values[k], k.bit_count())
            for k in range(full + 1)
            if not k & bit
        ]
        mean = fsum(change / (n * comb(n - 1, size)) for change, size in parts)
        return {
            "alone": values[bit] - values[0],
            "last": values[full] - values[full ^ bit],
            "mean": mean,
            "improved": sum(x > 0 for x, _ in parts),
            "hurt": sum(x < 0 for x, _ in parts),
            "unchanged": sum(x == 0 for x, _ in parts),
        }

    def interaction(i, j):
        a, b = 1 << i, 1 << j
        return fsum(
            (values[k | a | b] + values[k] - values[k | a] - values[k | b])
            / ((n - 1) * comb(n - 2, k.bit_count()))
            for k in range(full + 1)
            if not k & (a | b)
        )

    main = {f: marginal(i) for i, f in enumerate(factors)}
    pairs = [
        [factors[i], factors[j], interaction(i, j)]
        for i, j in combinations(range(n), 2)
    ]
    change = values[full] - values[0]
    require(
        abs(fsum(v["mean"] for v in main.values()) - change)
        <= 1e-12 * max(1, max(map(abs, values.values())))
    )
    return {
        "without": values[0],
        "with": values[full],
        "change": change,
        "effects": main,
        "interactions": pairs,
        "hardware_cause": False,
    }


def target(parent, intervention, options):
    """Prefer a direct single-veto intervention, or abstain.

    Each option contains the proposed parent, its unique identity, a set
    of original vetoes and a signed structural utility absent those vetoes.
    A recommendation is only a counterexperiment. Keep control selection
    separate from the independent judgement of the resulting code.
    """
    require(
        digest(parent)
        and type(intervention) is str
        and 0 < len(intervention) <= 128
        and type(options) is tuple
        and 1 <= len(options) <= 64
    )
    seen = set()
    candidates = []
    for basis, arm, vetoes, potential in options:
        require(
            digest(basis)
            and digest(arm)
            and arm not in seen
            and type(vetoes) is tuple
            and all(type(k) is str and 0 < len(k) <= 128 for k in vetoes)
            and tuple(sorted(set(vetoes))) == vetoes
            and integer(potential, -(2**31), 2**31 - 1)
        )
        seen.add(arm)
        if basis == parent and vetoes == (intervention,) and potential > 0:
            candidates.append((-potential, arm))
    return tuple(arm for _, arm in sorted(candidates))
