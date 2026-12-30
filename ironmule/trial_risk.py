"""Advisory probability forecasts on paired CPU measurements.

No thresholds or planner state are used. The four classes describe
measurements versus controls, never a cause or a permission. Each fit
holds an entire task group out for its own training forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, log
from statistics import mean

from ._experience_store import encode, sha
from .trial_evidence import Panel
from .trial_history import Conditions, digest, integer, require

CLASSES = ("faster", "between", "slower", "tie")
PREDICTORS = (
    "pooled",
    "reference",
    "by_order",
    "by_program",
    "by_program_and_order",
    "nearby",
)
METHODS = (*PREDICTORS, "mixture")
LIMIT = 1024


def position(a, b, aa):
    require(all(integer(x, 1, 2**63 - 1) for x in (a, b, aa)))
    if b in (a, aa):
        return 3
    if b < min(a, aa):
        return 0
    return 2 if b > max(a, aa) else 1


@dataclass(frozen=True)
class Target:
    """Observable inputs only. No timing fields are part of a target."""

    task: Conditions
    programs: tuple[str, ...]
    references: tuple[str, ...]

    def __post_init__(self):
        require(type(self.task) is Conditions)
        for group, lo, hi in ((self.programs, 2, 8), (self.references, 1, 4)):
            require(
                type(group) is tuple
                and lo <= len(group) <= hi
                and all(digest(x) for x in group)
                and len(group) == len(set(group))
            )
        require(set(self.programs).isdisjoint(self.references))

    def orders(self):
        for program in self.programs:
            for ref in self.references:
                for order in (0, 1):
                    yield self.task, program, ref, order


def _observations(training):
    for panel in training:
        target = Target(panel.task, panel.programs, panel.controls)
        outcomes = []
        for response in panel.responses:
            for pair in response.pairs:
                a, b, aa, y, x, xx = pair.operator_ns
                outcomes.extend((position(a, b, aa), position(x, y, xx)))
        yield from zip(target.orders(), outcomes, strict=True)


def _votes(train, target):
    task, program, reference, order = target
    counts = [[0.5] * 4 for _ in PREDICTORS]
    for (other, arm, ref, at), label in train:
        if other.group == task.group:
            continue
        counts[0][label] += 1
        if reference != ref:
            continue
        counts[1][label] += 1
        if order == at:
            counts[2][label] += 1
        if arm != program:
            continue
        counts[3][label] += 1
        if order == at:
            counts[4][label] += 1
        distance = fsum(
            (x - y) ** 2 for x, y in zip(task.load, other.load, strict=True)
        )
        counts[5][label] += 1 / (1 + distance) ** 2
    return [[x / fsum(row) for x in row] for row in counts]


def _combine(weights, votes):
    return [
        fsum(a * b for a, b in zip(weights, col, strict=True))
        for col in zip(*votes, strict=True)
    ]


def _fit(train):
    """Fixed 32 conditional-gradient steps on held-out Brier loss.

    Each predictor's own label and its entire width group are excluded
    before fitting the weights. The first direction breaks equal scores.
    """
    votes = [_votes(train, key) for key, _ in train]
    n = len(PREDICTORS)
    w = [1.0] + [0.0] * (n - 1)
    for _ in range(32):
        rows = [_combine(w, options) for options in votes]
        residuals = [
            [x - float(j == truth) for j, x in enumerate(row)]
            for row, (_, truth) in zip(rows, train, strict=True)
        ]

        def loss_gradient(i, errors=residuals):
            return fsum(
                res[j] * opts[i][j]
                for res, opts in zip(errors, votes, strict=True)
                for j in range(4)
            )

        pick = min(range(n), key=loss_gradient)
        change = [
            [b - a for a, b in zip(row, options[pick], strict=True)]
            for row, options in zip(rows, votes, strict=True)
        ]
        denom = fsum(x * x for d in change for x in d)
        if denom == 0:
            break
        scalar = -fsum(
            x * y
            for d, r in zip(change, residuals, strict=True)
            for x, y in zip(d, r, strict=True)
        )
        ratio = max(0.0, min(1.0, scalar / denom))
        if ratio == 0:
            break
        w = [
            (1 - ratio) * value + ratio * float(i == pick) for i, value in enumerate(w)
        ]
    require(abs(fsum(w) - 1) < 1e-12 and min(w) >= 0)
    return w


def _identifier(key):
    task, program, reference, order = key
    return sha(
        encode(
            [
                task.sample,
                task.group,
                task.load,
                task.unit_ns,
                program,
                reference,
                order,
            ]
        )
    )


def freeze(training, targets, *, hardware, design):
    require(digest(hardware) and digest(design))
    require(
        type(training) is tuple
        and 2 <= len(training) <= 64
        and all(type(v) is Panel for v in training)
    )
    require(
        type(targets) is tuple
        and 1 <= len(targets) <= 64
        and all(type(x) is Target for x in targets)
    )
    require(len({x.task.group for x in training}) >= 2)
    require(
        not {x.task.group for x in training}.intersection(y.task.group for y in targets)
    )
    require(
        len({x.task.sample for x in (*training, *targets)})
        == len(training) + len(targets)
    )
    require(all(x.programs == training[0].programs for x in (*training, *targets)))
    require(len({len(x.task.load) for x in (*training, *targets)}) == 1)
    train = list(_observations(training))
    future = [row for target in targets for row in target.orders()]
    require(len(train) <= LIMIT and len(future) <= LIMIT)
    weights = _fit(train)
    rows = []
    for key in future:
        votes = _votes(train, key)
        rows.append(
            {
                "target": _identifier(key),
                "probabilities": dict(
                    zip(METHODS, [*votes, _combine(weights, votes)], strict=True)
                ),
            }
        )
    return {
        "hardware": hardware,
        "design": design,
        "forecasts": rows,
        "trained": len(train),
        "classes": list(CLASSES),
        "fit": sha(encode([[_identifier(key), v] for key, v in train])),
        "weights": dict(zip(PREDICTORS, weights, strict=True)),
        "activation_allowed": False,
    }


def losses(plan, observed):
    """Pair every observed position with an already sealed prediction."""
    exposures = list(_observations(observed))
    require(0 < len(exposures) == len(plan["forecasts"]) <= LIMIT)
    results = []
    for (key, value), row in zip(exposures, plan["forecasts"], strict=True):
        require(
            row["target"] == _identifier(key)
            and set(row["probabilities"]) == set(METHODS)
        )
        errors = {}
        for name, probs in row["probabilities"].items():
            require(
                type(probs) is list
                and len(probs) == 4
                and all(type(x) is float and 0 < x < 1 for x in probs)
                and abs(fsum(probs) - 1) < 1e-12
            )
            signed = [prob - float(value == i) for i, prob in enumerate(probs)]
            errors[name] = {
                "brier": fsum(v * v for v in signed),
                "log_loss": -log(probs[value]),
                "signed": signed,
            }
        results.append(
            {
                "sample": key[0].sample,
                "group": key[0].group,
                "target": row["target"],
                "observed": CLASSES[value],
                "scores": errors,
            }
        )
    return results


def assess(rows):
    """Macro-average the groups, so repeated widths cannot dominate."""
    groups = sorted({x["group"] for x in rows})
    require(bool(groups))

    def macro(fn):
        return mean(mean(fn(r) for r in rows if r["group"] == g) for g in groups)

    summaries = {}
    for k in METHODS:

        def score(item, key=k):
            return item["scores"][key]

        summaries[k] = {
            "brier": macro(lambda x: score(x)["brier"]),
            "log_loss": macro(lambda x: score(x)["log_loss"]),
            "bias": {
                c: macro(lambda x, j=i: score(x)["signed"][j])
                for i, c in enumerate(CLASSES)
            },
        }
    model = summaries["mixture"]
    return {
        "groups": len(groups),
        "n": len(rows),
        "counts": {k: sum(r["observed"] == k for r in rows) for k in CLASSES},
        "metrics": summaries,
        "beats": {
            k: model["brier"] < summaries[k]["brier"]
            and model["log_loss"] <= summaries[k]["log_loss"]
            for k in PREDICTORS
        },
    }
