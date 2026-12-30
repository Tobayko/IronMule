"""Price every queried plan once and nominate only from its opened window."""

from decimal import Decimal
from itertools import permutations
from statistics import fmean

from ironmule import context_learning as learn

from .dream_match import need
from .dream_switch103_contrast import GROUPS

GRID = tuple(range(6))
RANDOM = tuple((0, *x) for x in permutations(GRID[1:]))
COORD = (0, 2, 4, 1, 3, 5)
CAPS = ("count", "clock", "full")
METHODS = ("dream", "constant", "no_rank", "no_order", "grid", "coordinate", "random")


def ratios(waves, reference):
    return [
        max(waves[w][k] / reference[w][k] for w in group for k in (0, 1))
        for group in GROUPS
    ]


def forward(block):
    """Expose the forward surface only to a budget-enforcing replay."""
    return [
        ([*ratios(probe, block["open"])], sum(Decimal(str(x[1])) for x in probe))
        for probe in block["first"]
    ]


def truth(block):
    base = [
        [min(x, y) for x, y in zip(a, b, strict=True)]
        for a, b in zip(block["open"], block["close"], strict=True)
    ]
    return [
        list(map(max, ratios(x, base), ratios(y, base)))
        for x, y in zip(block["first"], block["reverse"], strict=True)
    ]


def acquire(tape, order, cap, *, coordinate=False):
    need(
        cap in CAPS
        and len(tape) == 6
        and tuple(sorted(order)) == GRID
        and order[0] == 0
        and all(type(i) is int for i in order)
        and (not coordinate or tuple(order) == COORD),
        "invalid acquisition",
    )
    queue = list(order)
    opened = {}
    charged = Decimal(0)
    limit = tape[0][1] * 4
    stop = None
    while queue and not (cap == "count" and len(opened) == 4):
        a = queue.pop(0)
        duration = tape[a][1]
        need(
            type(duration) is Decimal and duration.is_finite() and duration > 0,
            "invalid duration",
        )
        if cap == "clock" and charged + duration > limit:
            stop = a
            charged = limit
            break
        charged += duration
        opened[a] = tape[a][0]
        if coordinate and len(opened) == 3:
            winner = min(opened, key=lambda i: (fmean(opened[i]), i))
            queue.remove(winner + 1)
            queue.insert(0, winner + 1)
    need(0 in opened and stop not in opened, "missing anchor")
    return opened, stop, str(charged)


def train(cards, cap):
    need(
        len(cards) == 4 and cap in CAPS,
        "unexpected number of training devices or budget",
    )
    return learn.cross_fit(
        [[forward(b) for b in c] for c in cards],
        [[truth(b) for b in c] for c in cards],
        lambda tape, order: acquire(tape, order, cap)[0],
    )


def nominate(tape, model, method, cap, order=None):
    need(method in METHODS, "unexpected policy")
    if method == "random":
        need(order in RANDOM, "unpriced permutation")
    else:
        need(order is None, "unsolicited order")
        order = (
            COORD
            if method == "coordinate"
            else model["order"]
            if method in ("dream", "constant", "no_rank")
            else GRID
        )
    ranking = (
        model["rule"]
        if method in ("dream", "no_order")
        else "constant"
        if method == "constant"
        else "local"
    )
    opened, stop, charged = acquire(tape, order, cap, coordinate=method == "coordinate")
    picks = learn.nominate(model, opened, ranking)
    local = [opened[a][g] for g, a in enumerate(picks)]
    prior = [model["prior"][a][g] for g, a in enumerate(picks)]
    prediction = (
        local
        if ranking == "local"
        else [(x + y) / 2 for x, y in zip(prior, local, strict=True)]
        if ranking == "blend"
        else prior
    )
    return {
        "opened": list(opened),
        "censored": stop,
        "charged_ms": charged,
        "picks": picks,
        "forecast": local,
        "prediction": prediction,
    }


def plan(tape, model, cap):
    return {
        m: [
            nominate(tape, model, m, cap, order)
            for order in (RANDOM if m == "random" else [None])
        ]
        for m in METHODS
    }


def judge(proposal, costs):
    picks, seen = proposal["picks"], proposal["opened"]
    need(
        len(seen) == len(set(seen))
        and seen[0] == 0
        and set(seen) <= set(GRID)
        and proposal["censored"] not in seen
        and set(picks) <= set(seen),
        "unobserved choice",
    )
    gaps = learn.regret(costs, picks)
    selected = [costs[a][g] for g, a in enumerate(picks)]
    missed = [min(costs[a][g] for a in seen) - min(x[g] for x in costs) for g in GRID]
    wrong = [y - x for x, y in zip(missed, gaps, strict=True)]
    need(min(wrong) >= -1e-14, "negative ranking loss")
    return {
        "regret": fmean(gaps),
        "mae": fmean(
            abs(x - y) for x, y in zip(selected, proposal["prediction"], strict=True)
        ),
        "missed": fmean(missed),
        "misrank": fmean(wrong),
        "passed": int(max(selected) <= 1),
        "groups_passed": sum(x <= 1 for x in selected),
        "opened": len(seen),
        "charged_ms": float(proposal["charged_ms"]),
        "varied": int(len(set(picks)) > 1),
        "false_clear": sum(
            x <= 1 < y for x, y in zip(proposal["forecast"], selected, strict=True)
        ),
        "mixed": gaps[4],
        "four": gaps[1],
        "delayed": gaps[5],
    }


def average(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def evaluate(cards, model, cap):
    need(len(cards) == 4 and all(len(c) == 3 for c in cards), "evaluation split")
    # Freeze all choices before evaluating against either reverse or closing rows.
    locked = [[plan(forward(b), model, cap) for b in c] for c in cards]
    results = []
    for c, device in enumerate(locked):
        rows = []
        for i, program in enumerate(device):
            labels = truth(cards[c][i])
            scores = {
                m: average([judge(v, labels) for v in group])
                for m, group in program.items()
            }
            rows.append(
                {
                    "choices": {m: p[0] for m, p in program.items() if m != "random"},
                    "scores": scores,
                }
            )
        results.append(
            {
                "blocks": rows,
                "scores": {m: average([r["scores"][m] for r in rows]) for m in METHODS},
            }
        )
    totals = {m: average([r["scores"][m] for r in results]) for m in METHODS}
    success = [
        all(
            c["scores"]["dream"]["regret"] < c["scores"][m]["regret"]
            for m in ("constant", "grid", "coordinate", "random")
        )
        and c["scores"]["dream"]["passed"] == 1
        for c in results
    ]
    return {"cards": results, "mean": totals, "strict_device_checks": success}
