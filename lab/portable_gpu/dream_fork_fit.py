"""One width-dependent forecast for selector cost, no held adaptation."""

from itertools import permutations
from math import log
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_fork_plan as plan

need = plan.need
METHODS = "SMV"
ORDERS = tuple("".join(p) for p in permutations(METHODS))
SCHEDULE = ("AMVDX", "XDVMA", "XMVDA", "ADVMX")


def target(samples):
    ratios = {k: [] for k in METHODS}
    for seq, (order, times) in zip(ORDERS, samples, strict=True):
        need(
            order == seq
            and type(times) is list
            and len(times) == 3
            and all(type(v) is int and v > 0 for v in times),
            "incomplete selector ablation",
        )
        for k, t in zip(seq, times, strict=True):
            ratios[k].append(log(t / times[seq.index("S")]))
    return {k: median(v) for k, v in ratios.items()}


def fit(records):
    need(
        [(r["panel"], r["lead"]) for r in records] == list(plan.TRAIN)
        and all(r["arm"] == "Q" for r in records),
        "training boundary",
    )
    widths = {}
    for r in records:
        for n, method, _, _, samples in r["events"]:
            if method != "P":
                need(method == "S", "changed shadow producer")
                widths.setdefault(str(n), []).append(target(samples))
    need(widths, "empty training")

    def estimate(items):
        return {k: median(x[k] for x in items) for k in METHODS}

    scores = {w: estimate(rows) for w, rows in widths.items() if len(rows) >= 2}
    pooled = estimate([x for rows in widths.values() for x in rows])
    return {
        "training": sha(encode(records)),
        "counts": {k: len(v) for k, v in widths.items()},
        "ratios": scores,
        "policy": {k: min(METHODS, key=row.get) for k, row in scores.items()},
        "pooled": pooled,
        "fixed": min(METHODS, key=pooled.get),
        **plan.p.plan.DENY,
    }


def choose(arm, n, fit):
    if arm in ("A", "X", "Q"):
        return "S"
    if arm in ("M", "V"):
        return arm
    need(arm == "D" and fit is not None, "missing forecast")
    return fit["policy"].get(str(n), "S")
