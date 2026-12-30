"""Frozen out-of-sample forecasts for timing diagnostics, never qualification."""

from fractions import Fraction as F
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_stream169 as test
from . import dream_stream170 as gate
from .dream_match import need


def metric(t, k):
    return [t[k], t[k]] if k == "wall" else t[k]


def ratio(groups):
    a, b, c = groups
    if None in groups:
        return None
    need(all(0 < x <= y for x, y in groups), "invalid denominator")
    return [F(2 * b[i], a[1 - i] + c[1 - i]) for i in (0, 1)]


def deviation(a, b):
    if a is None or b is None:
        return None
    need(all(0 < x <= y for x, y in (a, b)), "invalid distance")
    vals = [F(2 * abs(x - y), x + y) for x in a for y in b]
    overlap = max(a[0], b[0]) <= min(a[1], b[1])
    return [F(0) if overlap else min(vals), max(vals)]


def difference(a, b):
    if a is None or b is None:
        return None
    return [a[0] - b[1], a[1] - b[0]]


def loss(pred, obs):
    if pred is None or obs is None:
        return None
    low, high = difference(pred, obs)
    return [max(0, low, -high), max(-low, high)]


def add(spans):
    if any(v is None for v in spans):
        return None
    return [sum(col) for col in zip(*spans, strict=True)]


def exact(span):
    return [str(x) for x in span] if span is not None else None


def assess(trio):
    a, b, c = trio
    spread = abs(a["wall"] - c["wall"])
    deltas = {
        k: [difference(metric(b, k), metric(t, k)) for t in (a, c)]
        for k in ("wall", "aligned", "observed", "unexplained")
    }
    aligned = deltas["aligned"]
    w = [b["wall"] - a["wall"], b["wall"] - c["wall"]]
    sign = 0
    if None not in aligned:
        if max(w) < -spread and all(x[1] < 0 for x in aligned):
            sign = -1
        elif min(w) > spread and all(x[0] > 0 for x in aligned):
            sign = 1
    return {
        "trials": [t["trial"] for t in trio],
        "control_spread_ns": spread,
        "deltas": deltas,
        "faster_both": max(w) < 0,
        "strict_direction": sign,
        "ratio": exact(ratio([t["aligned"] for t in trio])),
    }


def variability(pair):
    results = {}
    for metric_name in ("wall", "aligned"):
        changes = [
            deviation(metric(x, metric_name), metric(y, metric_name))
            for x, y in zip(*pair, strict=True)
        ]
        direction = 0
        if None not in changes:
            a, b, c = changes
            if b[1] < min(a[0], c[0]):
                direction = -1
            if b[0] > max(a[1], c[1]):
                direction = 1
        results[metric_name] = {
            "change": [exact(x) for x in changes],
            "direction": direction,
        }
    return results


def parse(raw, stage):
    need(stage in ("fit", "blind"), "preflight cannot train")
    rows = gate.parse(raw, stage)
    iterator = iter(rows)
    groups = []
    for i, (seed, n, d) in enumerate(test.CASES[stage]):
        blocks = list(test.triples(i, d))
        for j in range(0, len(blocks), 2):
            pair = {}
            for arm, order, seq in blocks[j : j + 2]:
                series = [next(iterator) for _ in range(6)]
                need(
                    all(t["seed"] == seed for t in series)
                    and "".join(t["arm"] for t in series[1::2]) == seq,
                    "shifted trial",
                )
                a, b, c = series[1::2]
                pair[order] = [b, a, c] if order else [a, b, c]
            ordered = [pair[k] for k in (0, 1)]
            values = [assess(t) for t in ordered]
            one, two = (x["strict_direction"] for x in values)
            groups.append(
                {
                    "seed": seed,
                    "n": n,
                    "contrast": arm,
                    "orders": values,
                    "strict_direction": one if one == two else 0,
                    "variation": variability(ordered),
                }
            )
    need(next(iterator, None) is None, "unconsumed trial")
    return rows, groups


def observed(x):
    return list(map(F, x)) if x is not None else None


def predict(values):
    need(len(values) == 8, "incomplete training")
    if None in values:
        return None
    return [median(list(col)) for col in zip(*values, strict=True)]


def fit(raw):
    _, groups = parse(raw, "fit")
    rules = {
        k: exact(
            predict(
                [
                    observed(x["ratio"])
                    for g in groups
                    if g["contrast"] == k
                    for x in g["orders"]
                ]
            )
        )
        for k in "BHD"
    }
    rules["X"] = rules["B"]
    return {
        "training": sha(raw),
        "blind_plan": sha(test.schedule("blind")),
        "estimates": rules,
        "null": ["1", "1"],
    }


def score(groups, forecast):
    records = []
    for g in groups:
        for i, v in enumerate(g["orders"]):
            obs = observed(v["ratio"])
            records.append(
                {
                    "seed": g["seed"],
                    "order": i,
                    "forecast": loss(forecast, obs),
                    "null": loss([F(1)] * 2, obs),
                }
            )
    need(len(records) == 8, "incomplete evaluation")
    pred, base = [add([t[k] for t in records]) for k in ("forecast", "null")]
    direction = 0
    if pred is not None and base is not None:
        if pred[1] < base[0]:
            direction = -1
        if pred[0] > base[1]:
            direction = 1
    return {
        "prediction_error_sum": exact(pred),
        "null_error_sum": exact(base),
        "lower_error": direction == -1,
        "higher_error": direction == 1,
        "records": [
            {**t, "forecast": exact(t["forecast"]), "null": exact(t["null"])}
            for t in records
        ],
    }


def totals(groups):
    need(len(groups) == 4, "expected four cases")
    return {
        "faster_both": sum(t["faster_both"] for g in groups for t in g["orders"]),
        "strict_orders": sum(
            t["strict_direction"] == -1 for g in groups for t in g["orders"]
        ),
        "strict_pairs": sum(g["strict_direction"] == -1 for g in groups),
        "reverse_pairs": sum(g["strict_direction"] == 1 for g in groups),
        "lower_variation": {
            k: sum(g["variation"][k]["direction"] == -1 for g in groups)
            for k in ("wall", "aligned")
        },
        "higher_variation": {
            k: sum(g["variation"][k]["direction"] == 1 for g in groups)
            for k in ("wall", "aligned")
        },
    }


def audit(train, blind, forecast):
    need(encode(fit(train)) == encode(forecast), "changed forecast")
    series = {}
    scores = {}
    for name, data, labels in (("fit", train, "BHD"), ("blind", blind, "BHDX")):
        rows, groups = parse(data, name)
        summary = {}
        for label in labels:
            split = [g for g in groups if g["contrast"] == label]
            summary[label] = totals(split)
            if name == "blind":
                scores[label] = score(split, observed(forecast["estimates"][label]))
        series[name] = {
            "groups": groups,
            "summary": summary,
            "rows": rows,
            "unknown_clock_count": sum(t["aligned"] is None for t in rows),
        }
    return {
        "series": series,
        "scores": scores,
        "forecast": forecast,
        "next": "pause",
        "training_labels": 0,
        "authorization": False,
        "adoption": False,
        "gpu_effect": None,
        "cause_confirmed": False,
    }
