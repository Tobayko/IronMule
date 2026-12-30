"""How much did buying more training widths change the decisions?

These are overlapping prefix replays of a fixed operator experiment. A
calibration prefix is never extended with validation outcomes. All choices
and predictions can be sealed before opening the validation set.
"""

from itertools import product
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_slab_learn as contest
from .dream_match import need

ORDER = (0, 7, 3, 4, 1, 6, 2, 5)
COUNTS = (2, 4, 6, 8)
METHODS = ("conditioned", "load", "ridge", "portfolio", "fixed")
CELLS = tuple(product(contest.VALID, range(2)))
same = contest.same


def prefix(offset, size):
    need(
        type(offset) is int
        and 0 <= offset < len(ORDER)
        and type(size) is int
        and size in COUNTS,
        "unknown prefix",
    )
    return tuple(sorted((ORDER[offset:] + ORDER[:offset])[:size]))


def catalogue():
    return sorted(
        {prefix(j, size) for j, size in product(range(8), COUNTS)},
        key=lambda ids: (len(ids), ids),
    )


def train(table, indices, hardware, design):
    need(
        indices in catalogue()
        and set(table) == set(product(contest.TRAIN, range(2), contest.ARMS)),
        "missing or leaked training outcome",
    )
    samples = {k: v for k, v in table.items() if k[0] in indices}
    models = contest.seed(samples, hardware, design, indices)
    bank, fit = models
    cost = sum(v.elapsed for v in samples.values())
    plan = {
        "training": list(indices),
        "size": len(samples),
        "acquisition_ns": cost,
        "bank": sha(bank.dump()),
        "model": sha(encode(fit.state())),
        "first": [
            {
                "case": i,
                "kind": k,
                "cap_ns": contest.Load(i, k).unit_ns * contest.CAP,
                "actions": {
                    m: contest.first(m, models, (i, k), hardware, design, ())
                    for m in METHODS
                },
            }
            for i, k in CELLS
        ],
    }
    return models, plan


def freeze(training, hardware, design):
    need(
        training["held_out"] is False and tuple(training["cases"]) == contest.TRAIN,
        "invalid calibration set",
    )
    table = contest.study.response(training)
    groups = [train(table, indices, hardware, design)[1] for indices in catalogue()]
    need(
        len(groups) == 25
        and groups[-1]["acquisition_ns"] == training["acquisition_ns"],
        "partial or unpaid training history",
    )
    return {
        "training": sha(encode(training)),
        "hardware": hardware,
        "design": design,
        "sets": groups,
        "rotations": list(ORDER),
        "adopt": False,
        "training_from_holdout": False,
    }


def measure(models, plan, target, hardware, design):
    records = []
    for cell, key in zip(CELLS, plan["first"], strict=True):
        same([key["case"], key["kind"]], list(cell))
        answers = contest.labels_for(target, cell)
        result = {}
        for m in METHODS:
            p = contest.path(m, contest.CAP, models, cell, answers, hardware, design)
            first = p["actions"][0]
            same(
                {z: first[z] for z in ("arm", "remaining", "forecast")},
                key["actions"][m],
            )
            need(
                p["cap"] == key["cap_ns"]
                and 0 < p["spent"] <= p["cap"]
                and 0
                < len(p["actions"])
                == len({v["arm"] for v in p["actions"]})
                <= contest.CAP,
                "changed evaluation budget",
            )
            result[m] = p
        records.append({"case": cell[0], "kind": cell[1], "methods": result})
    return records


def stats(records, method):
    need(
        method in METHODS and tuple((r["case"], r["kind"]) for r in records) == CELLS,
        "incomplete validation",
    )
    pairs = {(r["case"], r["kind"]): r["methods"][method] for r in records}
    report = contest.old.aggregate(list(pairs.values()))
    by_shape = [
        contest.old.aggregate([pairs[i, k] for i in contest.VALID]) for k in range(2)
    ]
    largest = max(
        mean(pairs[i, k]["strict_regret"] for k in range(2)) for i in contest.VALID
    )
    return report | {"shape": by_shape, "worst_width_regret": largest}


def compare(a, b):
    # Positive regret delta means the additional training data hurt.
    return {
        "delta_regret": b["strict_regret"] - a["strict_regret"],
        "delta_censored_ns": b["censored_ns"] - a["censored_ns"],
        "delta_hit_rate": b["hit_rate"] - a["hit_rate"],
        "better": (
            b["strict_regret"] < a["strict_regret"]
            and b["hit_rate"] >= a["hit_rate"]
            and b["censored_ns"] <= a["censored_ns"]
            and all(
                y["strict_regret"] <= x["strict_regret"]
                and y["hit_rate"] >= x["hit_rate"]
                for x, y in zip(a["shape"], b["shape"], strict=True)
            )
        ),
    }


def summarize(runs, method):
    metrics = (
        "strict_regret",
        "censored_ns",
        "hit_rate",
        "spent_ns",
        "worst_width_regret",
    )
    roots = {key: stats(data["traces"], method) for key, data in runs.items()}
    last = None
    summaries = []
    for size in COUNTS:
        ids = [prefix(j, size) for j in range(8)]
        selected = [roots[key] for key in ids]
        contrasts = (
            []
            if last is None
            else [compare(a, b) for a, b in zip(last, selected, strict=True)]
        )
        summaries.append(
            {
                "widths": size,
                "labels": 16 * size,
                "average_training_ns": mean(runs[key]["acquisition_ns"] for key in ids),
                "average": {k: mean(r[k] for r in selected) for k in metrics},
                "worst_width_regret": max(r["worst_width_regret"] for r in selected),
                "rotations": contrasts,
                "consistent": all(t["better"] for t in contrasts)
                if contrasts
                else None,
            }
        )
        last = selected
    return summaries


def replay(training, forward, plan, baseline):
    need(
        forward["held_out"] is True
        and tuple(forward["cases"]) == contest.VALID
        and plan["training"] == sha(encode(training))
        and training["held_out"] is False
        and tuple(training["cases"]) == contest.TRAIN,
        "wrong training or evaluation partition",
    )
    hardware, design = plan["hardware"], plan["design"]
    data, target = map(contest.study.response, (training, forward))
    runs = {}
    rebuilt = []
    for ids, item in zip(catalogue(), plan["sets"], strict=True):
        models, frozen = train(data, ids, hardware, design)
        same(item, frozen)
        rebuilt.append(frozen)
        traces = measure(models, frozen, target, hardware, design)
        runs[ids] = {
            "training": list(ids),
            "acquisition_ns": frozen["acquisition_ns"],
            "traces": traces,
        }
    same(
        plan,
        {
            "training": sha(encode(training)),
            "hardware": hardware,
            "design": design,
            "sets": rebuilt,
            "rotations": list(ORDER),
            "adopt": False,
            "training_from_holdout": False,
        },
    )
    # The full set must exactly reproduce all primary search metrics.
    full = runs[contest.TRAIN]["traces"]
    for m in METHODS:
        same(
            contest.old.aggregate([r["methods"][m] for r in full]),
            baseline["pooled"]["stats"][m],
        )
    records = list(runs.values())
    return {
        "calibration": sha(encode(plan)),
        "validation": sha(encode(forward)),
        "primary": sha(encode(baseline)),
        "paths": sha(encode(records)),
        "unique_sets": len(records),
        "tasks": len(CELLS),
        "methods": {m: summarize(runs, m) for m in METHODS},
        "training_from_holdout": False,
        "independent_rotations": False,
        "adopt": False,
        "g2": False,
        "new_measurements": 0,
        "usd": 0,
    }, records
