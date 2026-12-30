"""Post-first-token diagnostic. Held devices never enter fitting or method selection."""

from collections import defaultdict
from statistics import fmean, median

from . import dream_slack as study

METHODS = ("unchanged", "carry", "median_end", "median_residual")
FALLBACK = "unchanged"


def groups(blocks):
    samples = defaultdict(lambda: defaultdict(list))
    for b in blocks:
        for w in b["waves"]:
            for j in w["jobs"]:
                for ref, delta in j["delta"].items():
                    scale = delta["reference_ms"]
                    samples[(b["order"], j["kind"], ref)][b["board"]].append(
                        (delta["first_ms"] / scale, delta["end_ms"] / scale)
                    )
    return samples


def fit(train):
    if len(train) < 3:
        return None
    return (
        median(median(y for x, y in jobs) for jobs in train.values()),
        median(median(y - x for x, y in jobs) for jobs in train.values()),
    )


def forecast(x, model):
    # The two fixed baselines have no fit. Both data-based methods
    # explicitly fall back to unchanged on an unsupported shape.
    return {
        "unchanged": 0.0,
        "carry": x,
        "median_end": model[0] if model else 0.0,
        "median_residual": x + model[1] if model else 0.0,
    }


def without(group, device):
    return {d: v for d, v in group.items() if d != device}


def loss(model, jobs):
    return {m: fmean(abs(forecast(x, model)[m] - y) for x, y in jobs) for m in METHODS}


def choose(train):
    # Refit on training boards only. Every inner score gets one vote.
    if len(train) < 4:
        return FALLBACK
    errors = [loss(fit(without(train, d)), jobs) for d, jobs in train.items()]
    return min(METHODS, key=lambda m: fmean(e[m] for e in errors))


def fold(group, held):
    study.need(held in group, "missing held device")
    train = without(group, held)
    model = fit(train)
    method = choose(train)
    return {
        "model": model,
        "method": method,
        "boards": len(train),
        "held": held,
        "count": len(group[held]),
        "error": loss(model, group[held]),
    }


def evaluate(blocks):
    rows = []
    for (order, kind, ref), group in sorted(groups(blocks).items()):
        for held in sorted(group):
            rows.append(
                {"order": order, "kind": kind, "control": ref, **fold(group, held)}
            )
    scores = {}
    for k in sorted({r["kind"] for r in rows}):
        boards = defaultdict(list)
        for r in rows:
            if r["kind"] == k:
                boards[r["held"]].append(r)
        all_rows = [r for rr in boards.values() for r in rr]

        def vote(method, boards=boards):
            return fmean(
                fmean(
                    v["error"][v["method"] if method == "nested" else method]
                    for v in group
                )
                for group in boards.values()
            )

        scores[k] = {
            "boards": len(boards),
            "folds": len(all_rows),
            "supported_folds": sum(v["model"] is not None for v in all_rows),
            "choices": {m: sum(r["method"] == m for r in all_rows) for m in METHODS},
            "mae_fraction": {m: vote(m) for m in (*METHODS, "nested")},
        }
    return {"scores": scores, "folds": rows}
