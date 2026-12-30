"""Choose between frozen estimators by errors or by actual action loss.

All observations belonging to a physical request pair receive one combined
vote. Validation panels are left out intact. The outputs are laboratory
recommendations only.
"""

from fractions import Fraction
from statistics import mean


def require(condition):
    if not condition:
        raise ValueError("invalid decision training panel")


def choice(predictions):
    require(
        type(predictions) in (tuple, list)
        and len(predictions) >= 2
        and all(type(x) is Fraction and 0 <= x <= 1 for x in predictions)
    )
    return max(range(len(predictions)), key=predictions.__getitem__)


def loss(values, estimates):
    best = choice(values)
    chosen = choice(estimates)
    require(len(values) == len(estimates))
    return {
        "error": mean(abs(y - p) for y, p in zip(values, estimates, strict=True)),
        "regret": values[best] - values[chosen],
    }


def select(panels, estimators):
    """Use the same held groups to compare both objectives, without test feedback.

    Each row is (unique input id, physical group id, context, measured rewards).
    The estimator receives training rows and a held context without its rewards.
    """
    require(len(panels) >= 2 and len(estimators) >= 2)
    seen = set()
    assigned = set()
    width = None
    for panel in panels:
        require(panel)
        groups = set()
        for key, group, _, values in panel:
            require(
                type(key) is str
                and key
                and key not in seen
                and type(group) is str
                and group
                and group not in assigned
            )
            seen.add(key)
            groups.add(group)
            choice(values)
            width = width or len(values)
            require(width == len(values))
        assigned.update(groups)
    scores = {}
    for name, predict in estimators.items():
        folds = []
        for i, held in enumerate(panels):
            train = tuple(r for j, p in enumerate(panels) if i != j for r in p)
            groups = {}
            for _, group, context, rewards in held:
                prediction = predict(train, context)
                groups.setdefault(group, []).append(loss(rewards, prediction))
            folds.append(
                {
                    metric: mean(
                        mean(v[metric] for v in group) for group in groups.values()
                    )
                    for metric in ("error", "regret")
                }
            )
        scores[name] = {
            metric: mean(x[metric] for x in folds) for metric in ("error", "regret")
        }
    selected = {
        k: min(scores, key=lambda method: scores[method][k])
        for k in ("error", "regret")
    }
    return {
        "scores": {m: {k: str(s) for k, s in row.items()} for m, row in scores.items()},
        "selected": selected,
        "panels": len(panels),
        "groups": len(assigned),
        "observations": width * len(seen),
        "adopt": False,
        "rank_change": False,
    }
