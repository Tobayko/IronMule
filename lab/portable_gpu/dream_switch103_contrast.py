"""Non-overlap of mirrored ranges and optimistic ceilings for load switching."""

from functools import reduce
from itertools import combinations, permutations, product
from operator import and_

from .dream_match import need

GROUPS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11, 12))
ARMS = range(6)
WAVES = range(13)
CLOCKS = range(2)
NAMES = ("two", "four", "eight", "sixteen", "mixed", "delayed")


def intervals(block, group):
    cells = tuple(product(group, CLOCKS))

    def vector(v):
        return [v[w][k] for w, k in cells]

    controls = list(map(min, vector(block["open"]), vector(block["close"])))
    pairs = [
        tuple(zip(vector(x), vector(y), strict=True))
        for x, y in zip(block["first"], block["reverse"], strict=True)
    ]
    sweep = separated = allowed = 0
    for a, row in enumerate(pairs):
        if all(max(v) <= cap for v, cap in zip(row, controls, strict=True)):
            allowed |= 1 << a
        for b, other in enumerate(pairs):
            both = tuple(zip(row, other, strict=True))
            if all(x < u and y < v for (x, y), (u, v) in both):
                sweep |= 1 << (6 * a + b)
            if all(max(own) < min(peer) for own, peer in both):
                separated |= 1 << (6 * a + b)
    need(not separated & ~sweep, "interval violation")
    return sweep, separated, allowed


def reversals(masks):
    result = []
    for i, card in enumerate(masks):
        for j, groups in enumerate(card):
            for g, h in combinations(ARMS, 2):
                for a, b in permutations(ARMS, 2):
                    if (
                        (a // 2 == b // 2 or a % 2 == b % 2)
                        and groups[g] & (1 << (6 * a + b))
                        and groups[h] & (1 << (6 * b + a))
                    ):
                        result.append([i, j, g, h, a, b])
    return result


def compare(cards):
    out = {k: [] for k in ("sweep", "separated", "admissible")}
    for card in cards:
        per_card = [
            list(zip(*(intervals(block, g) for g in GROUPS), strict=True))
            for block in card
        ]
        for k, batches in zip(out, zip(*per_card, strict=True), strict=True):
            out[k].append(list(map(list, batches)))
    return {**out, "crossings": reversals(out["separated"])}


def recurrence(crossings):
    keys = {}
    for c, b, *rest in crossings:
        group = keys.setdefault(tuple(rest), {})
        group.setdefault(c, set()).add(b)
    rows = []
    for key, cards in sorted(keys.items()):
        complete = [c for c, v in cards.items() if v == {0, 1, 2}]
        rows.append(
            {"test": list(key), "devices": sorted(cards), "three_blocks": complete}
        )
    return rows


def blocking_clocks(block):
    """Where no action meets a particular clock on both sweeps and controls."""

    def loss(a, w, k):
        peak = max(block[s][a][w][k] for s in ("first", "reverse"))
        floor = min(block[s][w][k] for s in ("open", "close"))
        return peak / floor

    worst = [[max(loss(a, w, k) for k in CLOCKS) for a in ARMS] for w in WAVES]
    return {
        "by_wave": [min(x) <= 1 for x in worst],
        "impossible": [
            [w, k]
            for w, k in product(WAVES, CLOCKS)
            if all(loss(a, w, k) > 1 for a in ARMS)
        ],
        "best_worst_ratio": [
            min(max(worst[w][a] for w in group) for a in ARMS) for group in GROUPS
        ],
    }


def summary(cards, raw):
    bound = [[blocking_clocks(b) for b in card] for card in cards]
    masks = raw["admissible"]
    failures = [b for card in bound for b in card]
    for guards, block in zip((b for c in masks for b in c), failures, strict=True):
        need(
            list(map(bool, guards)) == [x <= 1 for x in block["best_worst_ratio"]],
            "different direct ceilings",
        )
    return {
        "sweep_events": len(reversals(raw["sweep"])),
        "separated_events": len(raw["crossings"]),
        "sweep_recurrence": recurrence(reversals(raw["sweep"])),
        "separated_recurrence": recurrence(raw["crossings"]),
        "bounds": bound,
        "viable_by_group": [
            sum(bool(block[g]) for card in masks for block in card) for g in ARMS
        ],
        "any_single_plan": sum(bool(reduce(and_, b)) for c in masks for b in c),
        "any_context_map": sum(all(b) for c in masks for b in c),
        "any_wave_map": sum(all(b["by_wave"]) for b in failures),
        "no_action_per_clock": [
            [sum([w, k] in b["impossible"] for b in failures) for k in CLOCKS]
            for w in WAVES
        ],
        "simultaneous_mix_and_four": sum(bool(b[1] and b[4]) for c in masks for b in c),
        "contexts": list(NAMES),
        "actual_switch_observed": False,
        "causal_proof": False,
    }
