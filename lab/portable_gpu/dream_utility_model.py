"""Fit coverage and ranking separately using incumbent-relative paired risk.

A single shared slope and six shrunk offsets predict the downside still hidden
after opening one candidate. Whole-card cross-fitting learns how much of that
correction to trust. No order, host, price or HTTP result enters the features.
"""

from decimal import Decimal, localcontext
from math import log
from statistics import fmean

import numpy as np

from . import dream_clock as clock
from . import dream_learning as old

ALL = old.ALL
need = old.require
BUDGETS = ("count", "clock")


def gap(row, control):
    return max(log(x / y) for x, y in zip(row, control, strict=True))


def truth(block):
    reference = list(map(min, zip(block["open"], block["close"], strict=True)))
    return [
        max(gap(x, reference), gap(y, reference))
        for x, y in zip(block["first"], block["reverse"], strict=True)
    ]


def _pairs(cards):
    return [[[b["first"], b["reverse"]] for b in card] for card in cards]


def validate(cards):
    old.mirror._prepare(_pairs(cards), set())
    for card in cards:
        for b in card:
            need(
                set(b) == {"open", "close", "first", "reverse", "ms"}
                and len(b["ms"]) == 6
                and all(
                    type(t) is str
                    and 0 < len(t) < 48
                    and t.count(".") <= 1
                    and t.replace(".", "").isascii()
                    and t.replace(".", "").isdigit()
                    and 0 < Decimal(t) < 13_000_000
                    for t in b["ms"]
                ),
                "probe cost",
            )
            old._values({0: b["open"], 1: b["close"]})


def _portfolio(train):
    # Greedy marginal reduction of the best obtainable loss. No outcome of
    # a held device is needed to choose the next action, even for ties.
    costs = [truth(b) for c in train for b in c]
    order = [0]
    while len(order) < len(ALL):

        def risk(i):
            return fmean(min(row[j] for j in (*order, i)) for row in costs), i

        order.append(min((i for i in ALL if i not in order), key=risk))
    return order


def _points(cards):
    for card in cards:
        for b in card:
            for i, y in enumerate(truth(b)):
                x = gap(b["first"][i], b["open"])
                yield i, x, y - x


def _fit(cards):
    actions, x, y = zip(*_points(cards), strict=True)
    center = fmean(x)
    scale = max(float(np.std(x)), 1e-8)
    design = np.column_stack((np.eye(6)[list(actions)], (np.array(x) - center) / scale))
    beta = np.linalg.solve(design.T @ design + np.eye(7), design.T @ np.array(y))
    return {"center": center, "scale": scale, "beta": beta.tolist()}


def _downside(fit, i, x):
    beta = fit["beta"]
    return max(0.0, beta[i] + beta[-1] * (x - fit["center"]) / fit["scale"])


def train(cards):
    need(len(cards) == 4, "fixed training split")
    validate(cards)
    folds = []
    for j, c in enumerate(cards):
        model = _fit(cards[:j] + cards[j + 1 :])
        predicted = [(_downside(model, i, x), y) for i, x, y in _points([c])]
        folds.append(
            {
                "signal": fmean(d * y for d, y in predicted),
                "power": fmean(d * d for d, _ in predicted),
            }
        )
    # Squared-error optimal convex weight on unseen cards during training.
    power = fmean(f["power"] for f in folds)
    weight = min(1.0, fmean(f["signal"] for f in folds) / power) if power else 0.0
    return {
        "fit": _fit(cards),
        "order": _portfolio(cards),
        "weight": weight,
        "folds": folds,
        "prior": old.fit(_pairs(cards)),
    }


def _next(policy, model, opened):
    n = len(opened)
    if policy == "prior":
        return old.next_test(model["prior"], opened)
    if policy == "coordinate":
        return old._coordinate(opened, n + 1)[n]
    return policy[n]


def acquire(policy, model, first, ms, budget):
    """Stop without inspecting a censored observation or looking ahead at costs."""
    need(budget in BUDGETS, "budget")
    opened = {}
    with localcontext() as ctx:
        ctx.prec = 100
        remaining = 4 * Decimal(ms[0]) if budget == "clock" else 4
        while remaining > 0 and len(opened) < 6:
            i = _next(policy, model, opened)
            need(
                type(i) is int and i in ALL and i not in opened and (opened or i == 0),
                "repeated or invalid action",
            )
            charge = Decimal(ms[i]) if budget == "clock" else 1
            need(charge > 0, "invalid cost")
            if charge > remaining:
                return opened, i
            remaining -= charge
            opened[i] = first[i]
    return opened, None


def nominate(model, opened, control, ranker):
    """Commit a single opened choice and its forecast before validation."""
    need(ranker in ("raw", "meta", "prior"), "unknown ranker")
    raw = {i: gap(x, control) for i, x in opened.items()}
    prediction = {
        i: x + model["weight"] * _downside(model["fit"], i, x) for i, x in raw.items()
    }
    if ranker == "prior":
        pick = old.forecast(model["prior"], opened)["choice"]
    else:
        rank = prediction if ranker == "meta" else raw
        pick = min(rank, key=lambda i: (rank[i], i))
    return {
        "seen": list(opened),
        "pick": pick,
        "raw": raw[pick],
        "forecast": prediction[pick],
    }


def commit(model, first, control, ms, budget):
    decisions = {
        k: []
        for k in (
            "full",
            "raw_portfolio",
            "grid",
            "grid_meta",
            "coordinate",
            "prior",
            "random",
            "random_meta",
        )
    }

    def add(policy, methods):
        opened, stop = acquire(policy, model, first, ms, budget)
        for key, ranker in methods.items():
            decisions[key].append(
                dict(nominate(model, opened, control, ranker), censored=stop)
            )

    add(model["order"], {"full": "meta", "raw_portfolio": "raw"})
    add(ALL, {"grid": "raw", "grid_meta": "meta"})
    add("coordinate", {"coordinate": "raw"})
    add("prior", {"prior": "prior"})
    for order in clock.PERMUTATIONS:
        add((0, *order), {"random": "raw", "random_meta": "meta"})
    return decisions
