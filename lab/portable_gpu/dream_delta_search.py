"""Finite replay on isolated CPU kernel timings, never a deployment decision.

Indices 0..6 mean original, tiles 1/4/8/16/32/64. Each policy buys the
original then up to three distinct forward probes. Grid spans both ends;
local tries 8 and 4, then 1 if 4 won, else 16. Dream exploits two lowest
per-shape mean cost ratios to original (unseen prior 1), then explores a
least-observed tile. Frozen repeats its initial path. Only completed Dream
forward observations enter memory, after all four shapes in a round.

Smallest forward time wins, ties by index including original. Hidden reverse
times score that irrevocable choice only. Random averages all 20 unordered
triples, or all 120 ordered paths with the common CPU cap of four original
times. A timeout consumes the remainder without a result. The cap applies
to forward search only. Regret compares with the reverse minimum among tiles
affordable individually after control, including original. Full regret also
counts unaffordable tiles. Divide additive totals by cases for exact means
conditional on this table. No statistical generalization or serving approval.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from statistics import mean

SHAPES = ("26x1", "26x2", "55x1", "55x2")
PREFERENCE = (1, 3, 5, 2, 4, 6)


def _paths(method, history, capped):
    if method == "random":
        return (permutations if capped else combinations)(range(1, 7), 3)
    if method == "grid":
        return [(1, 4, 6)]
    if method == "local":
        return [(3, 2, None)]
    if method == "frozen":
        return [PREFERENCE[:3]]
    best = sorted(PREFERENCE, key=lambda k: mean(history[k]) if history[k] else 1)[:2]
    explore = min(
        (k for k in PREFERENCE if k not in best), key=lambda k: len(history[k])
    )
    return [best + [explore]]


def _buy(path, forward, cap):
    spent = forward[0]
    seen = {0: spent}
    for k in path:
        if k is None:
            k = 1 if seen[2] < seen[3] else 4
        if cap is not None and spent + forward[k] > cap:
            spent = cap
            break
        seen[k] = forward[k]
        spent += forward[k]
    chosen = min(seen, key=lambda k: (seen[k], k))
    return seen, chosen, spent


def _replay(table, method, capped):
    history = {s: {k: [] for k in PREFERENCE} for s in SHAPES}
    curve, choices = [], []
    total = Counter()
    for r in range(3):
        scores = Counter()
        opened = {}
        decisions = {}
        for shape in SHAPES:
            forward, reverse = table[shape][r]
            cap = 4 * forward[0] if capped else None
            for path in _paths(method, history[shape], capped):
                seen, chosen, spent = _buy(path, forward, cap)
                if method != "random":
                    decisions[shape] = {
                        "opened": list(seen),
                        "choice": chosen,
                        "spent_ns": spent,
                    }
                    opened[shape] = seen
                oracle = min(
                    reverse[k]
                    for k in range(7)
                    if not k or cap is None or forward[0] + forward[k] <= cap
                )
                scores.update(
                    cases=1,
                    spent_ns=spent,
                    completed=len(seen) - 1,
                    timeouts=int(len(seen) < 4),
                    original=int(chosen == 0),
                    hits=int(reverse[chosen] == oracle),
                    regret_ns=reverse[chosen] - oracle,
                    full_regret_ns=reverse[chosen] - min(reverse),
                )
        if method == "dream":
            for s, seen in opened.items():
                for k, ns in seen.items():
                    if k:
                        history[s][k].append(Fraction(ns, seen[0]))
        if decisions:
            choices.append(decisions)
        curve.append(dict(scores))
        total.update(scores)
    return {"curve": curve, "totals": dict(total), "choices": choices}


def compare(table):
    if not (
        type(table) is dict
        and table.keys() == set(SHAPES)
        and all(
            type(rounds) is list
            and len(rounds) == 3
            and all(
                type(pair) is list
                and len(pair) == 2
                and all(
                    type(v) is list
                    and len(v) == 7
                    and all(type(n) is int and n > 0 for n in v)
                    for v in pair
                )
                for pair in rounds
            )
            for rounds in table.values()
        )
    ):
        raise ValueError("invalid isolated CPU timing panel")
    return {
        mode: {
            method: _replay(table, method, mode == "cpu")
            for method in ("dream", "frozen", "grid", "local", "random")
        }
        for mode in ("trials", "cpu")
    }
