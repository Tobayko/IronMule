"""Offline context selection on matched wave screens. Produces no live plan.

Each observed action returns every group. The budget counts the whole probe
once, even if a different diagnostic choice is made for each group.
"""

from math import isfinite
from statistics import fmean

RANKERS = ("constant", "local", "history", "blend")


def require(ok):
    if not ok:
        raise ValueError("invalid matched context study")


def _block(values):
    require(type(values) in (tuple, list) and len(values) >= 2)
    require(
        all(
            type(row) in (tuple, list)
            and len(row) >= 2
            and all(type(x) in (int, float) and isfinite(x) and x > 0 for x in row)
            for row in values
        )
    )
    require(len({len(x) for x in values}) == 1)
    return len(values), len(values[0])


def fit(losses):
    """Learn a group prior and an order covering unmet training needs.

    Input is card x block x action x group. Card votes have equal weight.
    The second distinct action covers the best constant if it isn't the
    mandatory anchor. Further choices maximize marginal coverage.
    """
    require(len(losses) >= 2 and all(card for card in losses))
    shape = _block(losses[0][0])
    require(all(_block(block) == shape for card in losses for block in card))
    actions, groups = map(range, shape)

    def across(fn):
        return fmean(fmean(fn(block) for block in card) for card in losses)

    prior = [[across(lambda b, a=a, g=g: b[a][g]) for g in groups] for a in actions]
    constant = min(actions, key=lambda a: fmean(prior[a]))
    order = list(dict.fromkeys((0, constant)))
    while len(order) < len(actions):

        def risk(action):
            return across(
                lambda b: fmean(min(b[i][g] for i in [*order, action]) for g in groups)
            )

        order.append(min((a for a in actions if a not in order), key=risk))
    return {"prior": prior, "constant": constant, "order": order}


def nominate(model, opened, ranking):
    """Only revealed forward observations enter. No reverse data or selection rights."""
    require(ranking in RANKERS and type(opened) is dict and 0 in opened)
    prior = model["prior"]
    actions, groups = _block(prior)
    require(
        all(
            type(a) is int
            and 0 <= a < actions
            and type(row) in (list, tuple)
            and len(row) == groups
            and all(type(x) in (int, float) and isfinite(x) and x > 0 for x in row)
            for a, row in opened.items()
        )
    )
    if ranking == "constant":
        choice = min(opened, key=lambda a: (fmean(prior[a]), a))
        return [choice] * groups

    def cost(a, g):
        if ranking == "local":
            return opened[a][g]
        if ranking == "history":
            return prior[a][g]
        return 0.5 * (prior[a][g] + opened[a][g])

    return [min(opened, key=lambda a, g=g: (cost(a, g), a)) for g in range(groups)]


def regret(costs, picks):
    actions, groups = _block(costs)
    require(
        len(picks) == groups and all(type(a) is int and 0 <= a < actions for a in picks)
    )
    return [costs[a][g] - min(x[g] for x in costs) for g, a in enumerate(picks)]


def cross_fit(cards, labels, reveal):
    """Hold out entire cards. The reveal function sees only a forward tape."""
    require(
        len(cards) == len(labels) >= 3
        and all(len(x) == len(y) > 0 for x, y in zip(cards, labels, strict=True))
    )
    folds = []
    for i, held in enumerate(cards):
        model = fit([panel for j, panel in enumerate(labels) if j != i])
        decisions = [reveal(probe, tuple(model["order"])) for probe in held]
        by_rule = {}
        for rule in RANKERS:
            proposed = [nominate(model, opened, rule) for opened in decisions]
            by_rule[rule] = fmean(
                fmean(regret(row, picks))
                for row, picks in zip(labels[i], proposed, strict=True)
            )
        folds.append(by_rule)
    score = {k: fmean(f[k] for f in folds) for k in RANKERS}
    return {
        **fit(labels),
        "validation": folds,
        "scores": score,
        "rule": min(RANKERS, key=score.get),
        "adopt": False,
        "rank_change": False,
    }
