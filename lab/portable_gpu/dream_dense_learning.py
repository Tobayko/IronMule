"""Replay a small CPU response model without granting any service privileges."""

import itertools
import math
from dataclasses import dataclass
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_dense_ir as ir
from . import dream_dense_study as study
from .dream_match import need

FAMILY = (55, 26, 55, 26, 38, 149)
WIDTHS = (110, 52, 55, 26, 76, 298)
METHODS = ("posterior", "no_prior", "fixed", "grid", "coordinate", "random")
LIMIT = 3


def quantum(width):
    need(type(width) is int and 2 <= width <= 320, "unknown or unbounded width")
    return 120_000_000 + 20_000_000 * width


def features(p, width):
    """No clock or label is available to this function."""
    need(type(p) is ir.Program and 2 <= width <= 320, "unknown candidate")
    ratio = (width - 100) / (width + 100)
    geometry = p.pairs - 3
    layout = 1 if p.interleave else -1
    sign = 1 if p.offset_weights else -1
    factors = [
        1,
        geometry,
        layout,
        sign,
        geometry * layout,
        geometry * sign,
        layout * sign,
        geometry * layout * sign,
    ]
    overhead = (-width % p.columns) / width
    pressure = p.footprint() / 32768 - 1
    return [
        *factors,
        *(ratio * v for v in factors),
        pressure,
        pressure * ratio,
        overhead * 5,
        overhead * layout * 5,
        overhead * sign * 5,
        p.accumulators / 12 - 1,
        int(p.interleave and not p.preload),
    ]


@dataclass(frozen=True)
class Result:
    saving: float
    worst: float
    success: bool
    elapsed: int

    def __post_init__(self):
        need(
            type(self.success) is bool
            and type(self.elapsed) is int
            and self.elapsed > 0
            and math.isfinite(self.saving)
            and math.isfinite(self.worst)
            and self.worst <= self.saving < 1
            and self.success == (self.worst > 0),
            "invalid response label",
        )


class Response:
    """Online multi-output ridge regression with a shared uncertainty matrix."""

    def __init__(self):
        n = 23
        self.count = 0
        self.precision_inverse = [[float(i == j) for j in range(n)] for i in range(n)]
        self.weights = [[0.0] * n for _ in range(4)]

    @staticmethod
    def _dot(a, b):
        return math.fsum(x * y for x, y in zip(a, b, strict=True))

    def moments(self, program, width):
        x = features(program, width)
        z = [self._dot(row, x) for row in self.precision_inverse]
        variance = self._dot(x, z)
        need(0 <= variance < 1e6, "invalid posterior covariance")
        return [self._dot(w, x) for w in self.weights], variance, z

    def add(self, program, width, observation):
        need(type(observation) is Result and self.count < 256, "unbounded history")
        means, variance, z = self.moments(program, width)
        labels = (
            observation.saving,
            observation.worst,
            float(observation.success),
            observation.elapsed / quantum(width),
        )
        gains = [v / (1 + variance) for v in z]
        for j, w in enumerate(self.weights):
            error = labels[j] - means[j]
            self.weights[j] = [
                old + gain * error for old, gain in zip(w, gains, strict=True)
            ]
        for j, row in enumerate(self.precision_inverse):
            self.precision_inverse[j] = [
                a - z[j] * b for a, b in zip(row, gains, strict=True)
            ]
        self.count += 1

    def predict(self, program, width):
        means, variance, _ = self.moments(program, width)
        value, minimum, hit, cost = means
        probability = min(1.0, max(0.0, hit))
        cost = max(0.0, cost)
        uncertainty = math.sqrt(variance)
        # A weak prior penalizes extrapolation, regressions and expensive trials.
        utility = (
            value
            + 0.35 * min(0.0, minimum)
            + 0.03 * probability
            - 0.04 * uncertainty
            - 0.01 * cost
        )
        return {
            "saving": value,
            "worst": minimum,
            "probability": probability,
            "uncertainty": uncertainty,
            "expected_cost_fraction": cost,
            "score": utility,
        }

    def state(self):
        return {
            "count": self.count,
            "weights": self.weights,
            "inverse": self.precision_inverse,
        }


def matrix(scores):
    """Each action buys all four real operands in both orders."""
    table = {}
    for arm, item in scores["traces"].items():
        for i, block in enumerate(item["cases"]):
            need(block["n"] == 8 and (i, int(arm)) not in table, "incomplete purchase")
            table[i, int(arm)] = Result(
                block["saved"]["median"],
                block["saved"]["minimum"],
                block["passed"] == 8,
                sum(block["total"]),
            )
    need(
        set(table) == set(itertools.product(range(6), range(1, 9))), "missing decisions"
    )
    return table


def train(samples, options):
    model = Response()
    aggregate = {}
    for (i, k), value in sorted(samples.items()):
        model.add(options[k], WIDTHS[i], value)
        aggregate.setdefault(k, []).append(value)

    def score(arm):
        values = aggregate[arm]
        return (
            sum(v.success for v in values),
            median(v.saving for v in values),
            -sum(v.elapsed for v in values),
            -arm,
        )

    fixed = max(aggregate, key=score) if aggregate else None
    return model, fixed


def choose(method, options, width, seen, model, fixed, random_order):
    remaining = sorted(set(options) - set(seen))
    if method == "grid":
        return remaining[0], None
    if method == "random":
        return random_order[len(seen)], None
    if method == "coordinate":
        if not seen:
            return remaining[0], None
        best = max(seen, key=lambda k: (seen[k].success, seen[k].saving, -k))
        return min(remaining, key=lambda k: ((k - 1) ^ (best - 1)).bit_count()), None
    if method == "fixed":
        return fixed, None
    need(method in ("posterior", "no_prior"), "unknown search")
    predictions = {k: model.predict(options[k], width) for k in remaining}
    selected = max(remaining, key=lambda k: (predictions[k]["score"], -k))
    return selected, predictions[selected]


def trajectory(method, options, i, history, observe, permutation=()):
    """The only way to see the held-out outcome is to spend an action."""
    need(all(FAMILY[k] != FAMILY[i] for k, _ in history), "held-out family leak")
    model, fixed = train(history if method in ("posterior", "fixed") else {}, options)
    width = WIDTHS[i]
    budget = LIMIT * quantum(width)
    left = budget
    seen = {}
    actions = []
    first = None
    for _ in range(1 if method == "fixed" else LIMIT):
        k, forecast = choose(method, options, width, seen, model, fixed, permutation)
        need(k in options and k not in seen and left > 0, "invalid or repeated action")
        response = observe(k, left)
        entry = {"program": k, "forecast": forecast}
        actions.append(entry)
        if response is None:
            entry["timed_out"] = True
            left = 0
            break
        need(type(response) is Result and response.elapsed <= left, "clock overspend")
        left -= response.elapsed
        entry.update(
            elapsed=response.elapsed, success=response.success, saving=response.saving
        )
        if forecast is not None:
            entry.update(
                error=response.saving - forecast["saving"],
                brier=(float(response.success) - forecast["probability"]) ** 2,
            )
            model.add(options[k], width, response)
        seen[k] = response
        if response.success and first is None:
            first = [len(actions), budget - left]
        if not left:
            break
    return {
        "actions": actions,
        "spent": budget - left,
        "cap": budget,
        "first": first,
        "best": max([0.0, *(v.saving for v in seen.values())]),
    }


def evaluate(table, options):
    totals = {}
    routes = {}
    for method in METHODS:
        records = []
        for i in range(6):
            expected = max([0.0, *(table[i, k].saving for k in options)])
            history = {k: v for k, v in table.items() if FAMILY[k[0]] != FAMILY[i]}

            def buy(k, remaining, i=i):
                obs = table[i, k]
                return obs if obs.elapsed <= remaining else None

            orders = (
                itertools.permutations(sorted(options), LIMIT)
                if method == "random"
                else [()]
            )
            for perm in orders:
                route = trajectory(method, options, i, history, buy, perm)
                route.update(case=i, regret=expected - route["best"])
                records.append(route)
        n = len(records)
        need(n == 6 * (336 if method == "random" else 1), "unequal fold coverage")
        wins = [r["first"] for r in records if r["first"]]
        errors = [a for r in records for a in r["actions"] if "error" in a]
        cost = sum(r["spent"] for r in records)
        totals[method] = {
            "trajectories": n,
            "hit_rate": len(wins) / n,
            "mean_actions": sum(len(r["actions"]) for r in records) / n,
            "mean_trials_if_hit": sum(w[0] for w in wins) / len(wins) if wins else None,
            "mean_ns_if_hit": sum(w[1] for w in wins) / len(wins) if wins else None,
            "censored_ns": sum(
                r["first"][1] if r["first"] else r["cap"] for r in records
            )
            / n,
            "cost_ns_per_hit": cost / len(wins) if wins else None,
            "regret": sum(r["regret"] for r in records) / n,
            "forecast_mae": sum(abs(a["error"]) for a in errors) / len(errors)
            if errors
            else None,
            "signed_error": sum(a["error"] for a in errors) / len(errors)
            if errors
            else None,
            "brier": sum(a["brier"] for a in errors) / len(errors) if errors else None,
            "timeouts": sum(
                any(a.get("timed_out") for a in r["actions"]) for r in records
            ),
        }
        routes[method] = (
            records if method != "random" else {"sha256": sha(encode(records))}
        )
    chosen = totals["posterior"]
    ahead = all(
        chosen["regret"] < v["regret"]
        and chosen["hit_rate"] >= v["hit_rate"]
        and chosen["censored_ns"] <= v["censored_ns"]
        for k, v in totals.items()
        if k != "posterior"
    )
    return totals, routes, ahead


def lesson(raw, scores):
    program = study.archive.load(raw, "programs340")
    options = {i: ir.Program(**p) for i, p in enumerate(program["programs"], 1)}
    table = matrix(scores)
    totals, paths, ahead = evaluate(table, options)
    model, fixed = train(table, options)
    return (
        {
            "mode": "offline_counterfactual_shared_cpu_samples",
            "families": list(FAMILY),
            "budget": LIMIT,
            "methods": totals,
            "learned_rule_clears_comparison": ahead,
            "next": "require_new_prospective_test"
            if ahead
            else "reject_learned_ranking",
            "fixed_after_training": fixed,
            "evaluations": len(table),
            "learner_state": sha(encode(model.state())),
            "hypotheses": sha(raw["hypotheses341.md"]),
            "paths": sha(encode(paths)),
            "training_labels": "isolated_real_cpu_matrix_only",
            "production_update": False,
            "service_qualification": None,
            "gpu_transfer": None,
            "usd": 0,
        },
        paths,
        model,
    )
