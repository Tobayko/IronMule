"""Nested, device-disjoint forecast check on realized menus of rejected candidates."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, isfinite, log
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_credit_memory as memory

study, p, need = memory.study, memory.p, memory.need
http = study.http
PLAN = "0a101881a79d0fb9f1c7e844211c9ecb7e2843ebf2cda9705b7769ed933d1429"
ORACLE = "bb7bf47ca233a190c923c56d5c595d295a2af0a0c79db0822a53be65a55954a9"
LESSON = "a70ed18a509a2fc78dc8f05ac7f53da74998854abdf755fef4154b553aac7bfb"
METHODS = ("no_parent", "wins", "all")
LOADS = (*http.archive.LOADS, "mixed")
KEYS = tuple(f"{w}.{m}" for w in LOADS for m in http.archive.METRICS)
SCALE = 0.05


def commit(db, folder, *, restore=False):
    for name, pin in (("race-plan.md", PLAN), ("race_oracle.py", ORACLE)):
        study.prior.memory.proof.pinned(folder, name, pin)
    lesson = p.plan.record(db, "credit_lesson")
    need(lesson and sha(encode(lesson["payload"])) == LESSON, "missing timing lesson")
    fixed = {
        "plan": PLAN,
        "oracle": ORACLE,
        "source": http.HISTORY,
        "parents": http.archive.origin.DIGEST,
        "expected": "beat_all",
        "retrospective": True,
        **p.plan.DENY,
    }
    action = p.plan.save if restore else p.claim
    return action(
        db,
        "credit_race_claim",
        p.scope("credit_race", "credit_memory", "noise_http", "parent_replay"),
        fixed,
        [lesson["id"]],
    )


def features(values):
    """Signed adverse log ratio. Return observed order only, no trial identifiers."""
    losses = {}
    gap = 0.0
    for key in KEYS:
        triple = values[key]
        need(
            len(triple) == 3
            and all(type(v) in (float, int) and isfinite(v) and v > 0 for v in triple),
            "invalid race clocks",
        )
        a, b, aa = map(log, triple)
        losses[key] = max(a, aa) - b if key.endswith(".output_tps") else b - min(a, aa)
        gap = max(gap, abs(a - aa))

    def worst(*loads):
        return max(v for k, v in losses.items() if k.split(".")[0] in loads)

    return (
        max(losses.values()),
        worst("2"),
        worst("4"),
        worst("8", "16", "aggregate"),
        worst("mixed"),
        gap,
    )


def parent_values(r):
    values = {
        "mixed." + m: [r["mixed"][a][m] for a in ("A", "B", "AA")]
        for m in http.archive.METRICS
    }
    for load in http.archive.LOADS:
        for m in http.archive.METRICS:
            values[load + "." + m] = [
                r["performance"][load][m][a] for a in ("A", "candidate", "AA")
            ]
    return values


def inputs():
    history = http.history()
    parents = http.archive.origin.load()
    http.archive.origin.parent.analyze(parents)
    http.validate(history, http.inputs(), parents)
    older = []
    for item in parents:
        one, two = item["rounds"]
        if "output_tps" in one["mixed"]["A"]:
            older.append(
                (
                    item["device"],
                    item["watcher"],
                    features(parent_values(one)),
                    features(parent_values(two))[0],
                )
            )
    need(
        Counter(r[1] for r in older) == {"passed": 17, "veto": 3},
        "incomplete parent pool",
    )
    groups = {}
    for cohort, studies in history.items():
        groups[cohort] = []
        for s in studies:
            if len(s["attempts"]) == 1:
                continue
            need(len(s["attempts"]) == 3, "wrong menu")
            trials = []
            for a in s["attempts"]:
                one, two = a["rounds"]
                need(
                    one["mixed_tps_gated"] and two["mixed_tps_gated"],
                    "wrong capacity contract",
                )
                trials.append(
                    (
                        s["device"],
                        "search",
                        features(one["values"]),
                        features(two["values"])[0],
                    )
                )
            groups[cohort].append((s["bundle"], trials))
    need(len(groups["main"]) == 17 and len(groups["separate"]) == 1, "wrong cohort")
    return older, groups


def design(x, parent, spread):
    return [1.0, *(v / SCALE for v in (x if spread else x[:-1])), float(parent)]


def solve(rows, mode, spread=True):
    """Ridge on a small standardized design. One weight per device per source."""
    selected = [
        (d, t != "search", x, y)
        for d, t, x, y in rows
        if t == "search" or mode == "all" or (mode == "wins" and t == "passed")
    ]
    counts = Counter((d, parent) for d, parent, _, _ in selected)
    width = len(design(selected[0][2], False, spread))
    matrix = [[float(i == j and i > 0) for j in range(width + 1)] for i in range(width)]
    for d, parent, x, y in selected:
        v = design(x, parent, spread)
        for i, z in enumerate(v):
            weight = z / counts[d, parent]
            for j, t in enumerate([*v, y]):
                matrix[i][j] += weight * t
    # Positive definite normal equations with a free intercept.
    for i, line in enumerate(matrix):
        pivot = line[i]
        need(isfinite(pivot) and pivot > 0, "invalid fit")
        line[:] = [v / pivot for v in line]
        for j, other in enumerate(matrix):
            if j != i:
                other[:] = [a - other[i] * b for a, b in zip(other, line, strict=True)]
    return [line[-1] for line in matrix]


def predict(weights, x, spread=True):
    return fsum(v * b for v, b in zip(design(x, False, spread), weights, strict=True))


def train(rows, held):
    safe = [r for r in rows if r[0] != held]
    cards = sorted({d for d, t, _, _ in safe if t == "search"})
    need(len(cards) >= 2, "insufficient independent devices")
    errors = {mode: [] for mode in METHODS}
    for card in cards:
        training = [r for r in safe if r[0] != card]
        valid = [(x, y) for d, t, x, y in safe if d == card and t == "search"]
        for mode in METHODS:
            weights = solve(training, mode)
            errors[mode].append(fmean(abs(y - predict(weights, x)) for x, y in valid))
    mae = {k: fmean(v) for k, v in errors.items()}
    chosen = min(METHODS, key=mae.get)
    models = {mode: solve(safe, mode) for mode in METHODS}
    models["no_spread"] = solve(safe, chosen, False)
    return dict(
        models=models,
        chosen=chosen,
        inner=mae,
        training=sha(encode(safe)),
        parent_counts=dict(Counter(t for _, t, _, _ in safe)),
    )


def nominate(fit, first):
    need(
        len(first) == 3
        and all(len(x) == 6 and all(isfinite(v) for v in x) for x in first),
        "incomplete first sweep",
    )
    forecasts = {
        name: [predict(weights, x, name != "no_spread") for x in first]
        for name, weights in fit["models"].items()
    }
    forecasts["dream"] = forecasts[fit["chosen"]]
    forecasts["halving"] = [x[0] for x in first]
    paired = {
        k: [max(x[0], y) for x, y in zip(first, v, strict=True)]
        for k, v in forecasts.items()
    }
    orders = {k: sorted(range(3), key=v.__getitem__) for k, v in paired.items()}
    orders["grid"] = [0, 1, 2]
    return {"forecasts": forecasts, "orders": orders, "fit": fit}


def score(menu, first, second):
    losses = [max(x[0], y) for x, y in zip(first, second, strict=True)]

    def regret(indices):
        return min(losses[i] for i in indices) - min(losses)

    costs = {k: [regret(seq[:n]) for n in (1, 2)] for k, seq in menu["orders"].items()}
    costs["random"] = [fmean(map(regret, combinations(range(3), n))) for n in (1, 2)]
    errors = {
        k: fmean(abs(u - v) for u, v in zip(second, ys, strict=True))
        for k, ys in menu["forecasts"].items()
    }
    return {**menu, "next": second, "losses": losses, "regret": costs, "mae": errors}


def aggregate(by_card):
    first = next(iter(by_card.values()))[0]

    def mean(get):
        return fmean(fmean(get(b) for b in rows) for rows in by_card.values())

    costs = {
        k: [mean(lambda b, k=k, j=j: b["regret"][k][j]) for j in range(2)]
        for k in first["regret"]
    }
    errors = {k: mean(lambda b, k=k: b["mae"][k]) for k in first["mae"]}
    better = all(
        costs["dream"][j] < costs[k][j]
        for j in range(2)
        for k in ("grid", "random", "halving")
    )
    return {
        "cards": len(by_card),
        "regret": costs,
        "mae": errors,
        "passed": better and errors["dream"] < errors["halving"],
        "chosen": dict(
            Counter(blocks[0]["fit"]["chosen"] for blocks in by_card.values())
        ),
    }


def run():
    parents, groups = inputs()
    rows = parents + [trial for _, trials in groups["main"] for trial in trials]
    report, results = {}, {}
    fits = {}
    for cohort, blocks in groups.items():
        by_card = defaultdict(list)
        report[cohort] = []
        for bundle, trials in blocks:
            card = trials[0][0]
            if card not in fits:
                fits[card] = train(rows, card)
            first = [t[2] for t in trials]
            menu = nominate(fits[card], first)
            block = {"bundle": bundle, **score(menu, first, [t[3] for t in trials])}
            by_card[card].append(block)
            report[cohort].append(block)
        results[cohort] = aggregate(by_card)
    need(results["main"]["cards"] == 16 and len(fits) == 17, "incomplete device split")
    return report, {
        "cohorts": results,
        "beat_all": all(s["passed"] for s in results.values()),
        "causal_proof": False,
        "retire": True,
        "retrospective": True,
        **p.plan.DENY,
    }
