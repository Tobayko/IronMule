"""Fixed-budget, forward-only comparison of response-conditioned purchases.

Train only on the first eight widths. Freeze every first decision, both
simple references and the training-only ordered portfolio before the second
set of prompts can be measured. Validation feedback belongs to one task only.
"""

import itertools
import json
from dataclasses import dataclass

from ironmule._experience_store import encode, sha
from ironmule.trial_coverage import Coverage
from ironmule.trial_history import Conditions, History
from ironmule.trial_policy import Policy

from . import dream_colpair_study as study
from . import dream_sparse_learning as old
from . import dream_vocab_learn as reference
from .dream_match import need

audit = study.audit
same = audit.same
ARMS = study.ARMS
TRAIN = tuple(range(8))
VALID = tuple(range(8, 16))
ADAPT = ("ridge", "load", "conditioned", "information", "one", "plan", "coverage")
HISTORY = (*reference.HISTORY, "coverage")
BASES = ("fixed", "portfolio", "best_sequence", "grid", "coordinate", "random", "cold")
METHODS = (*ADAPT, *BASES)
CAP = 3


@dataclass(frozen=True)
class Load:
    case: int
    kind: int

    def __post_init__(self):
        need(
            type(self.case) is int
            and self.case in (*TRAIN, *VALID)
            and type(self.kind) is int
            and self.kind in (0, 1),
            "unknown task",
        )

    @property
    def n(self):
        return audit.WIDTHS[self.case]

    @property
    def unit_ns(self):
        # Prior allowance for four 2048x8192 matrices scaled by total elements.
        return (
            old.prior.prior.quantum(audit.WIDTHS[self.case])
            * audit.SHAPES[self.kind][2]
            // 8
        )

    @property
    def task(self):
        width = audit.WIDTHS[self.case]
        k, m, _ = audit.SHAPES[self.kind]
        activation = ((width + 1) // 2) * k * 136
        return Conditions(
            sha(encode(["cross", width, k, m])),
            sha(encode(["cross", width])),
            (
                1.0,
                1.0 if k == 128 else -1.0,
                (width - 100) / (width + 100),
                (activation - 524288) / (activation + 524288),
            ),
            self.unit_ns,
        )

    def features(self, arm, loaded):
        need(loaded is True and arm in ARMS and type(arm) is int, "unknown feature")
        a, b, c = (1 if (arm - 1) & bit else -1 for bit in (4, 2, 1))
        factors = (1, a, b, c, a * b, b * c, a * c, a * b * c)
        return tuple(v * f for v in self.task.load for f in factors)


def labels_for(table, cell):
    return {a: table[(*cell, a)] for a in ARMS}


def seed(table, hardware, design, indices=TRAIN):
    need(
        len(indices) == len(set(indices))
        and set(indices) <= set(TRAIN)
        and set(table) == set(itertools.product(indices, range(2), ARMS)),
        "training and validation intersect",
    )
    fit = Policy(32)
    rows = []
    for i, k in itertools.product(indices, range(2)):
        load = Load(i, k)
        labels = labels_for(table, (i, k))
        for a, label in labels.items():
            fit.observe(
                old.identity((i, k), a), load.features(a, True), label, load.unit_ns
            )
        rows.append((load.task, tuple(labels.values())))
    bank = History(hardware, design, tuple(rows))
    return bank, fit


def buy_path(method, load, bank, buy, hardware, design, limit):
    need(
        method in HISTORY,
        "unregistered method",
    )
    clock = remaining = load.unit_ns * limit
    if method != "coverage":
        return reference.buy_path(method, load, bank, buy, hardware, design, limit)
    search = Coverage(
        bank,
        load.task,
        hardware=hardware,
        design=design,
        attempts=limit,
        allowance_ns=clock,
    )
    actions = []
    best = strict = 0.0
    first = None
    for step in range(limit):
        result = search.choose(remaining_ns=remaining, attempts_left=limit - step)
        if result is None:
            break
        arm, forecast = result
        need(arm not in [v["arm"] for v in actions], "duplicate trial")
        action = {"arm": arm, "forecast": forecast, "remaining": remaining}
        actions.append(action)
        value = buy(arm, remaining)
        search.feedback(arm, value)
        if value is None:
            action["timeout"] = True
            remaining = 0
            break
        remaining -= value.elapsed
        action.update(
            elapsed=value.elapsed,
            saving=value.saving,
            worst=value.worst,
            success=value.success,
            error=value.saving - forecast["saving"],
            worst_error=value.worst - forecast["worst"],
            cost_error=value.elapsed / load.unit_ns
            - forecast["expected_cost_fraction"],
            brier=(float(value.success) - forecast["probability"]) ** 2,
            incoherent=forecast["worst"] > forecast["saving"],
            target_gain=max(0.0, value.reward - strict),
        )
        best = max(best, value.saving)
        strict = max(strict, value.reward)
        if value.success and first is None:
            first = [step + 1, clock - remaining]
        if not remaining:
            break
    return {
        "actions": actions,
        "cap": clock,
        "spent": clock - remaining,
        "first": first,
        "best": best,
        "strict": strict,
        "stop_reason": search.stop_reason,
    }


def path(method, limit, models, cell, labels, hardware, design, order=()):
    need(
        method in METHODS and limit in (1, 3) and tuple(sorted(labels)) == ARMS,
        "bad purchase",
    )
    load = Load(*cell)
    bank, fit = models
    if method in HISTORY:

        def buy(a, remaining):
            v = labels[a]
            return v if v.elapsed <= remaining else None

        result = buy_path(method, load, bank, buy, hardware, design, limit)
        result["regret"] = (
            max([0.0, *(t.saving for t in labels.values())]) - result["best"]
        )
        result["strict_regret"] = (
            max(t.reward for t in labels.values()) - result["strict"]
        )
        return result
    key = {"ridge": "exploit", "best_sequence": "random"}.get(method, method)
    return old.evaluate(key, limit, (fit, None, bank.anchor), cell, load, labels, order)


def loss(score):
    return (
        score["strict_regret"],
        -score["hit_rate"],
        score["censored_ns"],
        score["spent_ns"],
    )


def selection(training, hardware, design):
    """Use one entire width as an inner fold, including both matrix shapes."""
    inner = {name: [] for name in ADAPT}
    for drop in TRAIN:
        indices = tuple(i for i in TRAIN if i != drop)
        samples = {key: v for key, v in training.items() if key[0] != drop}
        models = seed(samples, hardware, design, indices)
        for k in range(2):
            cell = (drop, k)
            for name in ADAPT:
                inner[name].append(
                    path(
                        name,
                        CAP,
                        models,
                        cell,
                        labels_for(training, cell),
                        hardware,
                        design,
                    )
                )
    scores = {name: old.aggregate(rows) for name, rows in inner.items()}
    choice = min(ADAPT, key=lambda name: (loss(scores[name]), ADAPT.index(name)))
    return {"validation": scores, "choice": choice}


def fixed_sequence(table, limit):
    """One ordered prefix selected by exhaustive search on training only."""
    need(
        set(table) == set(itertools.product(TRAIN, range(2), ARMS)),
        "invalid sequence reference",
    )

    def score(order):
        paths = []
        for i, k in itertools.product(TRAIN, range(2)):
            x = Load(i, k)
            labels = labels_for(table, (i, k))
            paths.append(old.evaluate("random", limit, None, (i, k), x, labels, order))
        return loss(old.aggregate(paths)), order

    return min(score(order) for order in itertools.permutations(ARMS, limit))[1]


def first(method, models, cell, hardware, design, order):
    """Stop before purchasing a response. Does not read the validation set."""
    load = Load(*cell)
    bank, fit = models

    def no_label(arm, remaining):
        return None

    if method in HISTORY:
        p = buy_path(method, load, bank, no_label, hardware, design, CAP)
    else:
        key = {"ridge": "exploit", "best_sequence": "random"}.get(method, method)
        p = old.run(key, CAP, (fit, None, bank.anchor), cell, load, no_label, order)
    if not p["actions"]:
        return None
    return {k: v for k, v in p["actions"][0].items() if k != "timeout"}


def freeze(scores, hardware, design):
    need(
        scores["held_out"] is False and tuple(scores["cases"]) == TRAIN,
        "unexpected holdout",
    )
    table = study.response(scores)
    bank, fit = seed(table, hardware, design)
    models = (bank, fit)
    state = {"bank": json.loads(bank.dump()), "ridge": fit.state()}
    choice = selection(table, hardware, design)
    order = fixed_sequence(table, CAP)
    frozen = []
    for i, k in itertools.product(VALID, range(2)):
        frozen.append(
            {
                "case": i,
                "kind": k,
                "cap_ns": CAP * Load(i, k).unit_ns,
                "first": {
                    method: first(method, models, (i, k), hardware, design, order)
                    for method in METHODS
                    if method != "random"
                },
            }
        )
    return {
        "hardware": hardware,
        "design": design,
        "labels": len(table),
        "training": sha(encode(scores)),
        "model": sha(encode(state)),
        "history": sha(bank.dump()),
        "fixed": bank.anchor,
        "sequence": list(order),
        "choice": choice,
        "initial": frozen,
        "nominated": [
            v["discovery"]["arm"] for _, v in sorted(scores["shapes"].items())
        ],
        "maximum_proposals": CAP,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, state


def replay(training, forward, plan, state):
    """The caller supplies the pinned training result and pre-measurement state."""
    hardware, design = plan["hardware"], plan["design"]
    expected, decoded = freeze(training, hardware, design)
    same(plan, expected)
    same(state, decoded)
    bank = History.restore(
        encode(state["bank"]),
        expected=plan["history"],
        hardware=hardware,
        design=design,
    )
    fit = seed(study.response(training), hardware, design)[1]
    models = (bank, fit)
    need(
        forward["held_out"] is True
        and tuple(forward["cases"]) == VALID
        and not set(TRAIN).intersection(VALID)
        and len(set(audit.WIDTHS)) == len(audit.WIDTHS),
        "unknown validation split",
    )
    table = study.response(forward)
    orders = tuple(itertools.permutations(ARMS, CAP))
    paths = {}
    traces = []
    changed = {name: 0 for name in (*ADAPT, "meta")}
    for item in plan["initial"]:
        cell = item["case"], item["kind"]
        need(cell not in paths, "duplicate task")
        labels = labels_for(table, cell)
        result = {}
        for method in METHODS:
            sequences = orders if method == "random" else (tuple(plan["sequence"]),)
            series = [
                path(method, CAP, models, cell, labels, hardware, design, q)
                for q in sequences
            ]
            if method != "random":
                paid = series[0]["actions"]
                same(
                    {key: paid[0][key] for key in ("arm", "remaining", "forecast")}
                    if paid
                    else None,
                    item["first"][method],
                )
            else:
                need(len(series) == 336, "incomplete random baseline")
            result[method] = series
        result["meta"] = result[plan["choice"]["choice"]]
        for name in changed:
            changed[name] += int(
                [a["arm"] for a in result[name][0]["actions"]]
                != [a["arm"] for a in result["portfolio"][0]["actions"]]
            )
        paths[cell] = result
        traces.append({"case": cell[0], "kind": cell[1], "methods": result})
    need(
        set(paths) == set(itertools.product(VALID, range(2))),
        "missing forward decisions",
    )

    def results(cells):
        stats = {
            name: old.aggregate([p for c in cells for p in paths[c][name]])
            for name in (*METHODS, "meta")
        }
        winner = stats["meta"]
        return {
            "stats": stats,
            "ahead": {
                k: winner["strict_regret"] < stats[k]["strict_regret"]
                and winner["hit_rate"] >= stats[k]["hit_rate"]
                and winner["censored_ns"] <= stats[k]["censored_ns"]
                for k in BASES
            },
        }

    pooled = results(sorted(paths))
    omitted = {
        str(audit.WIDTHS[i]): results([c for c in paths if c[0] != i]) for i in VALID
    }
    shapes = {str(k): results([c for c in paths if c[1] == k]) for k in range(2)}
    advantage = all(
        all(x["ahead"].values()) for x in [pooled, *omitted.values(), *shapes.values()]
    )

    # Only an isolated forward confirmation of the frozen nominee may justify
    # a separate engine study. Never switch to a better validation arm.
    # The new planning method needs a direct win over the existing learned
    # references as well as over every simple reference to merit follow-up.
    def ahead(group):
        a = group["stats"]["coverage"]
        return {
            key: a["strict_regret"] < b["strict_regret"]
            and a["hit_rate"] >= b["hit_rate"]
            and a["censored_ns"] <= b["censored_ns"]
            for key, b in group["stats"].items()
            if key not in ("coverage", "meta")
        }

    coverage = {
        key: ahead(group)
        for key, group in [
            ("pooled", pooled),
            ("first", shapes["0"]),
            ("second", shapes["1"]),
            *omitted.items(),
        ]
    }
    eligible = []
    vetoes = []
    for k, a in enumerate(plan["nominated"]):
        failures = [i for i in VALID if a is None or not table[i, k, a].success]
        eligible.append(None if failures else a)
        vetoes.append(failures)
    return {
        "labels": len(table),
        "pooled": pooled,
        "coverage": coverage,
        "replicate_coverage": all(all(v.values()) for v in coverage.values()),
        "without_width": omitted,
        "per_shape": shapes,
        "different_from_portfolio": changed,
        "policy": plan["choice"]["choice"],
        "advantage": advantage,
        "decision": "require_fresh_replication" if advantage else "reject_and_pause",
        "nominees": plan["nominated"],
        "vetoed_cases": vetoes,
        "separate_engine_screen": eligible,
        "acquisition_ns": forward["acquisition_ns"],
        "evidence": sha(encode(traces)),
        "adopt": False,
        "g2": False,
        "training_from_holdout": False,
        "usd": 0,
    }, traces
