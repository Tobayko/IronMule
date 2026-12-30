"""Evaluate a *fixed* packed-weight cache from recorded MoE histograms.

The unit is aligned 32-byte regions touched by Q4_K weight instructions.
A physical copy comprises an up and a gate plane. Counts assume the
paired J8 reader, contiguous compact packets and the same expert routing.
This module can neither pack a model nor authorize a live layout change.
"""

from fractions import Fraction

from . import expert_profile, expert_tiles
from ._experience_store import encode, sha
from .expert_sector_layout import FLOOR, PLANE
from .trial_history import require

PAIR_BYTES = 2 * PLANE
COLD = 2 * PAIR_BYTES // 32
# One active owner reads each weight row once, paired half-owners
# handle two panels. Header requests are duplicated for the latter.
SINGLE = (45056, 2 * (FLOOR[0][0] + FLOOR[1][0]))
DOUBLE = (53248, 2 * (2 * FLOOR[0][0] + FLOOR[1][0]))
EXPERTS = expert_tiles.N_EXPERTS
GOAL = "aligned_weight_regions_32B"
SCHEMA = "ironmule.packed-expert-advice/1"


def charge(count):
    """Original and ideal packed counts for one layer/expert in one graph."""
    require(type(count) is int and 0 <= count <= 256)
    pairs, singles = divmod((count + 7) // 8, 2)
    return tuple(singles * x + pairs * y for x, y in zip(SINGLE, DOUBLE, strict=True))


def _vectors(blob, expected):
    source, jobs = expert_profile._read(blob, expected)
    graphs = []
    seen = set()
    keys = set()
    layers = 0
    check = False
    for role, ref, repetition, layer, width, counts in jobs:
        require(width == 8 and repetition == 0 and counts not in seen)
        seen.add(counts)
        if not layer:
            if graphs:
                if not layers:
                    layers = len(graphs[-1][2])
                require(len(graphs[-1][2]) == layers)
            require(ref not in keys and (not check or role == "check"))
            keys.add(ref)
            check = role == "check"
            graphs.append((role, ref, []))
        require(len(graphs[-1][2]) == layer and graphs[-1][1] == ref)
        graphs[-1][2].append(counts)
    require(check and layers and len(graphs[-1][2]) == layers)
    train = []
    tests = []
    for role, ref, rows in graphs:
        counts = tuple(x for row in rows for x in row)
        require(len(counts) == layers * EXPERTS)
        (train if role == "discovery" else tests).append((ref, counts))
    require(len(train) >= 2 and tests)
    return source, tuple(train), tuple(tests)


def _rank(scores, k):
    return tuple(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


def _benefits(row):
    return tuple(a - b for a, b in map(charge, row))


def _sum(rows):
    return tuple(map(sum, zip(*rows, strict=True)))


def _select(train, k):
    # No check digest, cardinality, cost or response reaches the ranking.
    cols = [x for _, x in train]
    n = len(cols[0])
    require(type(k) is int and 0 < k <= n)
    values = [_benefits(row) for row in cols]
    prior = _sum(values)
    last = _sum(values[len(train) // 2 :])
    ranked = {
        "sector": _rank(prior, k),
        "assignments": _rank(_sum(cols), k),
        "accesses": _rank(_sum([[int(v > 0) for v in x] for x in cols]), k),
        "recent": _rank(last, k),
        "grid": tuple(i * n // k for i in range(k)),
    }
    require(
        all(
            len(set(picks)) == k and min(picks) >= 0 and max(picks) < n
            for picks in ranked.values()
        )
    )
    return {
        "training": sha(encode(train)),
        "capacity": k,
        "objective": GOAL,
        "choices": ranked,
        "per_graph_forecast": [sum(prior[i] for i in ranked["sector"]), len(train)],
    }


def _ratio(x):
    return [x.numerator, x.denominator]


def _outcome(k, values, totals, bound, picks):
    # The first graph at which the *expectation* exceeds cost is not
    # the expected stopping time of a random search.
    factor = Fraction(k, len(totals)) if picks is None else Fraction(1)
    ids = range(len(totals)) if picks is None else picks
    first = None
    prefix = Fraction()
    for graph, row in enumerate(values, 1):
        prefix += sum(row[i] for i in ids) * factor
        if first is None and prefix > k * COLD:
            first = graph
    require(prefix == sum(totals[i] for i in ids) * factor <= bound)
    different = [totals[i] - COLD for i in ids]
    return {
        "warm_regions": _ratio(prefix),
        "cold_net_regions": _ratio(prefix - k * COLD),
        "first_positive_balance_graph": first,
        "loss_to_hindsight": _ratio(bound - prefix),
        "positive_pairs": _ratio(sum(x > 0 for x in different) * factor),
        "zero_pairs": _ratio(sum(x == 0 for x in different) * factor),
        "negative_pairs": _ratio(sum(x < 0 for x in different) * factor),
    }


def report(blob: bytes, expected: str, k: int):
    """Retrospective transfer with identical capacity, no routing changes."""
    source, train, tests = _vectors(blob, expected)
    plan = _select(train, k)
    values = [_benefits(row) for _, row in tests]
    totals = _sum(values)
    optimum = _rank(totals, k)
    high = sum(totals[i] for i in optimum)
    results = {
        name: _outcome(k, values, totals, high, ids)
        for name, ids in (
            plan["choices"] | {"uniform_mean": None, "hindsight_bound": optimum}
        ).items()
    }
    reference = sum(charge(v)[0] for _, row in tests for v in row)
    scores = {name: Fraction(*out["cold_net_regions"]) for name, out in results.items()}
    direct = scores.pop("sector")
    scores.pop("hindsight_bound")
    forecast = Fraction(*plan["per_graph_forecast"]) * len(tests)
    actual = direct + k * COLD
    require(0 <= actual <= high <= sum(totals) <= reference)
    return {
        "schema": SCHEMA,
        "objective": GOAL,
        "source": source,
        "input_sha256": expected,
        "plan": plan,
        "plan_sha256": sha(encode(plan)),
        "rows_per_graph": len(totals) // EXPERTS,
        "training_graphs": len(train),
        "check_graphs": len(tests),
        "check_order": sha(encode(tests)),
        "capacity_bytes": k * PAIR_BYTES,
        "full_copy_bytes": len(totals) * PAIR_BYTES,
        "ideal_conversion_regions": k * COLD,
        "original_regions": reference,
        "full_copy_warm_regions": sum(totals),
        "full_copy_cold_net_regions": sum(totals) - len(totals) * COLD,
        "expected_warm_regions": _ratio(forecast),
        "actual_minus_expected": _ratio(actual - forecast),
        "uniform_prefix": "crossing_of_mean",
        "methods": results,
        "next": "test_on_unseen_data" if direct > max(0, *scores.values()) else "pause",
        "inferred_time": None,
        "modelled_only": True,
        "device_execution": False,
        "service_qualification": False,
        "launch_authorized": False,
        "adopt": False,
        "g2": False,
    }
