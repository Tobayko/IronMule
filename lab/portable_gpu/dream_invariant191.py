"""Partial evaluation of the archived diagnostic policy, never of the watcher."""

from dataclasses import dataclass
from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_priority191 as policy
from .dream_match import need


def ratios(model, prefix, anchor):
    """Bound each weight divided by one fixed positive reference weight.

    For u=10*distance to a response and d=10*distance between predictions,
    1+(u+d)^2 <= (1+u^2)*(1+d+d^2) because 2u <= 1+u^2.
    Triangle inequality gives the same bound in either direction. L1
    dominates L2, so the certificate uses rational quantities throughout.
    """
    if len(prefix) < 2:
        return (Fraction(1),) * len(model)

    def restrict(row):
        scale = sum(row[i] for i in prefix)
        return tuple(row[i] / scale for i in prefix)

    reference = restrict(model[anchor])
    result = []
    for row in model:
        distance = 10 * sum(
            abs(x - y) for x, y in zip(reference, restrict(row), strict=True)
        )
        result.append(1 + distance + distance**2)
    return tuple(result)


def margin(model, candidate, rival, bounds):
    total = Fraction()
    for row, limit in zip(model, bounds, strict=True):
        delta = row[candidate] - row[rival]
        total += delta / limit if delta > 0 else delta * limit
    return total


@dataclass(frozen=True)
class Decision:
    """Retain the immutable mixture and its proven prefix together."""

    model: tuple
    prefix: tuple
    proof: tuple

    def observe(self, lookup):
        seen = {}
        for i in range(policy.BUDGET):
            if i < len(self.prefix):
                point = self.prefix[i]
            else:
                point = policy.select(policy.forecast(self.model, seen), seen)
            value = lookup(point)
            need(type(value) is int and value > 0, "invalid observation")
            seen[point] = value
        return list(seen)


def compile_policy(model):
    need(
        type(model) is tuple
        and 0 < len(model) <= 16
        and all(
            type(row) is tuple
            and len(row) == policy.N
            and all(type(x) is Fraction and x > 0 for x in row)
            and sum(row) == 1
            for row in model
        ),
        "untrusted model",
    )
    prefix = []
    proofs = []
    mean = policy.forecast(model, {})
    while len(prefix) < policy.BUDGET:
        choice = policy.select(mean, prefix)
        others = [j for j in range(policy.N) if j not in prefix and j != choice]
        for anchor in range(len(model)):
            bounds = ratios(model, prefix, anchor)
            floor = min(margin(model, choice, rival, bounds) for rival in others)
            if floor > 0:
                proofs.append((anchor, len(others), floor.numerator, floor.denominator))
                prefix.append(choice)
                break
        else:
            break
    return Decision(model, tuple(prefix), tuple(proofs))


def assess(rows, search):
    model = policy.fit(rows)
    decision = compile_policy(model)
    digest = sha(encode([[[x.numerator, x.denominator] for x in row] for row in model]))
    need(search["model"] == digest, "stale forecast")
    by_key = {(r["label"], r["index"]): r for r in rows}
    checked = set()
    for key, group in search["experiments"].items():
        role = key[:2]
        for item in group["orders"]:
            case = item["label"], item["index"]
            need(
                case in by_key
                and (case, role) not in checked
                and not (role == "q4" and case in policy.FIT),
                "unbound decision",
            )
            checked.add((case, role))
            times = by_key[case]["roles"][role]
            seen = []

            def lookup(i, series=times, log=seen):
                log.append(i)
                return series[i][2]

            order = decision.observe(lookup)
            need(
                order == seen == item["order"]["adaptive"] and len(set(order)) == 4,
                "incorrect prefix",
            )
    need(len(checked) == 146, "missing vectors")
    return {
        "model": digest,
        "prefix": list(decision.prefix),
        "proof": [list(x) for x in decision.proof],
        "checked": len(checked),
        "lookups": len(checked) * policy.BUDGET,
        "online_forecasts_avoided": len(checked) * len(decision.prefix),
        "compile_mean_evaluations": 1,
        "performance_claim": False,
        "activation": False,
    }
