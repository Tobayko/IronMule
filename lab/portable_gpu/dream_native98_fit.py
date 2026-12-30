"""Meta-select a pooling rule on entire training panels. No held adaptation."""

from math import log
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_native98_worker as worker

plan, need = worker.plan, worker.need
ARMS = "BCLS"
TRAIN = ("ABCLSX", "XLCBSA", "ASBCLX", "XSLCBA")
HELD = ("ACSLBX", "XBLCSA", "ASCLBX", "XBLSCA")
RULES = ((0, 1), (0.5, 1), (1, 1), (0, 0.5), (0.5, 0.5), (1, 0.5))


def target(block):
    times = {}
    for r in block:
        jobs = r["wave"]["jobs"].values()
        times[r["arm"]] = (
            max(j["worker"][0][0] for j in jobs),
            max(j["terminal"] for j in jobs),
        )
    return {
        k: max(
            log(v / min(x, y))
            for v, x, y in zip(times[k], times["A"], times["X"], strict=True)
        )
        for k in ARMS
    }


def forecast(samples, lead, rule):
    local, scale = rule
    return {
        k: scale
        * (
            (1 - local) * fmean(v[k] for _, v in samples)
            + local * fmean(v[k] for l, v in samples if l == lead)
        )
        for k in ARMS
    }


def fit(blocks):
    need(
        len(blocks) == 4
        and all(
            [(r["panel"], r["lead"], r["arm"]) for r in block]
            == [(*spec, k) for k in order]
            for block, spec, order in zip(blocks, plan.TRAIN, TRAIN, strict=True)
        ),
        "training identity",
    )
    samples = [(b[0]["lead"], target(b)) for b in blocks]
    cv = []
    for rule in RULES:
        errors = []
        for start in (0, 2):
            other = samples[2 - start : 4 - start]
            for l, y in samples[start : start + 2]:
                prediction = forecast(other, l, rule)
                errors.extend(abs(y[k] - prediction[k]) for k in ARMS)
        cv.append(fmean(errors))
    rule = RULES[cv.index(min(cv))]

    def pick(values):
        return min(values, key=values.get)

    pooled = forecast(samples, 7, (0, 1))
    first = forecast(samples[:2], 7, (0, 1))
    finalists = sorted(ARMS, key=first.get)[:2]
    second = forecast(samples[2:], 7, (0, 1))
    predictions = {str(l): forecast(samples, l, rule) for l in (7, 16)}
    return {
        "training": sha(encode(blocks)),
        "cv": cv,
        "rule": list(rule),
        "predictions": predictions,
        "policies": {
            str(l): {
                "dream": pick(predictions[str(l)]),
                "pooled": pick(pooled),
                "by_load": pick(forecast(samples, l, (1, 1))),
                "promotion": min(finalists, key=second.get),
            }
            for l in (7, 16)
        },
        **plan.p.plan.DENY,
    }
