"""Factorial replay of within-panel feedback without modifying a live selector.

The menu and read callback are separate. A frozen forecast can still update
relative prediction weights or the novelty term. Toggling these independently
allows direct comparisons on exactly the same supplied outcomes.
"""

from itertools import combinations
from math import fsum

from . import trial_portfolio as portfolio
from ._experience_store import encode, sha
from .trial_forecast import Proposal, Result, distance, mix
from .trial_history import require

AXES = ("history", "fit", "calibration", "exploration")
HISTORY, FIT, CALIBRATION, EXPLORATION = (1, 2, 4, 8)


def _select(model, losses, menu, seen, factors):
    estimates = {}
    weights = portfolio.weights(losses)
    for i, proposal in enumerate(menu):
        if i in seen:
            continue
        forecasts = model.predict(proposal)
        trial = mix(weights, forecasts)
        bonus = 0.0
        if factors & EXPLORATION and len(seen) in (1, 3):
            mass = fsum(1 / (1 + distance(proposal, menu[j])) for j in seen)
            bonus = 0.1 * (1.0 / (1 + mass))
        estimates[i] = (trial.score(bonus), trial, forecasts)
    index = min(estimates, key=lambda i: (-estimates[i][0], i))
    scores = [[i, v[0]] for i, v in estimates.items()]
    return index, scores, estimates[index][1:]


def episode(history, menu, factors, purchase):
    """Intervene on one finite offline inspection order, never its outcomes."""
    require(
        type(factors) is int
        and factors in range(16)
        and type(menu) is tuple
        and 1 <= len(menu) <= 12
        and all(type(p) is Proposal for p in menu)
        and len({p.source for p in menu}) == len(menu)
        and type(history) is portfolio.Portfolio
        and callable(purchase)
    )
    model = history.model.branch()
    losses = history.losses
    require(all(p.source not in model.sources for p in menu))
    initial = sha(encode([factors, history.state, [p.wire() for p in menu]]))
    chain = initial
    seen = {}
    images = set()
    steps = []
    while len(seen) < len(menu):
        index, scores, (predicted, views) = _select(model, losses, menu, seen, factors)
        proposal = menu[index]
        require(index not in seen)
        ticket = sha(encode([chain, index, proposal.source, scores, predicted.wire()]))
        item = purchase(index, ticket)
        require(
            type(item) is Result
            and item.domain == model.domain
            and encode(item.proposal.wire()) == encode(proposal.wire())
            and item.image not in history.model.images
            and item.image not in images
        )
        target = item.targets(model.cap_ns)
        require(len(target) == len(model.center))
        error = predicted.errors(target)
        if factors & CALIBRATION:
            losses = portfolio._advance(losses, portfolio._errors(views, target))
        if factors & FIT:
            model.observe(item)
        chain = sha(encode([ticket, item.wire(), error, model.commitment, losses]))
        steps.append((ticket, chain, error["loss"], error["brier"]))
        images.add(item.image)
        seen[index] = len(seen)
    return {"order": list(seen), "initial": initial, "receipt": chain, "steps": steps}


def contrasts(values):
    """All matched differences of all orders, indexed by intervened factors.

    Differences remain paired. Counts across choices within a panel are
    dependent and do not increase the number of independent studies.
    """
    require(
        type(values) is tuple
        and len(values) == 16
        and all(type(v) is int for v in values)
    )
    effects = {}
    for width in range(1, len(AXES) + 1):
        for group in combinations(range(len(AXES)), width):
            mask = sum(1 << j for j in group)
            differences = []
            for base in range(16):
                if base & mask:
                    continue
                total = sum(
                    (-1) ** (width - step.bit_count()) * values[base | step]
                    for step in range(16)
                    if step & mask == step
                )
                differences.append(total)
            effects["+".join(AXES[i] for i in group)] = differences
    return effects
