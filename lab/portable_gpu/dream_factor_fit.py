"""Estimate worst per-request loss, keeping entire groups together for calibration."""

from itertools import product
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_factor_worker as worker

plan, need = worker.plan, worker.need
CANDIDATES = "PDB"
WEIGHTS = (0, 0.25, 0.5, 0.75, 1)
LOADS = ("16", "7")


def compare(a, b):
    need(
        a["jobs"].keys() == b["jobs"].keys()
        and len(a["jobs"]) == 16
        and a["tokens"] == b["tokens"] == 80,
        "different population",
    )
    errors = {
        k: {m: row[m] / b["jobs"][k][m] - 1 for m in ("first", "end")}
        for k, row in a["jobs"].items()
    }
    # Counts are identical. Inverse rate ratio equals terminal time ratio.
    cost = a["latest_end"] / b["latest_end"] - 1
    worst = max(cost, *(v for row in errors.values() for v in row.values()))
    return {
        "errors": errors,
        "inverse_tps": cost,
        "worst": worst,
        "no_loss": worst <= 0,
    }


def block(records, spec, serial):
    panel, lead, order = spec
    roles = {
        arm: worker.review(w, (panel, lead, arm), serial, records[0]["wave"])
        for w, arm in zip(records, order, strict=True)
    }
    comparisons = {
        arm + ref: compare(roles[arm], roles[ref])
        for arm, ref in product(CANDIDATES, "AX")
    }
    losses = {
        arm: max(comparisons[arm + b]["worst"] for b in "AX") for arm in CANDIDATES
    }
    return {
        "panel": panel,
        "lead": str(lead),
        "order": order,
        "roles": roles,
        "comparisons": comparisons,
        "loss": losses,
        "placebo": {a + b: compare(roles[a], roles[b]) for a, b in ("AX", "XA")},
    }


def estimate(rows, w):
    need(w in WEIGHTS and all(r["panel"] in (0, 1) for r in rows), "foreign panel")
    return {
        load: {
            arm: (1 - w) * fmean(r["loss"][arm] for r in rows)
            + w * fmean(r["loss"][arm] for r in rows if r["lead"] == load)
            for arm in CANDIDATES
        }
        for load in LOADS
    }


def error(pred, r):
    return fmean(abs(pred[r["lead"]][a] - r["loss"][a]) for a in CANDIDATES)


def order(scores):
    return "".join(sorted(CANDIDATES, key=scores.__getitem__))


def fit(rows):
    need(
        [(r["panel"], r["lead"], r["order"]) for r in rows]
        == [(n, str(k), o) for n, k, o in plan.SCHEDULE[:4]],
        "mixed training set",
    )
    errors = []
    for weight in WEIGHTS:
        fold = []
        for i in range(2):
            pred = estimate([r for r in rows if r["panel"] != i], weight)
            fold.append(fmean(error(pred, r) for r in rows if r["panel"] == i))
        errors.append(fold)
    w = WEIGHTS[min(range(len(WEIGHTS)), key=lambda i: fmean(errors[i]))]
    models = {
        k: estimate(rows, x) for k, x in (("dream", w), ("pooled", 0), ("load", 1))
    }
    choices = {
        k: {lead: order(v) for lead, v in model.items()} for k, model in models.items()
    }
    return {
        "training": sha(encode(rows)),
        "cv": errors,
        "weight": w,
        "predictions": models,
        "orders": choices,
        **plan.p.plan.DENY,
    }
