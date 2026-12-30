"""Diagnostic-only fault selection. Every acceptance still requires all six checks."""

from fractions import Fraction
from itertools import combinations
from math import log, sqrt

import numpy as np

from ironmule._experience_store import sha

from . import dream_dispatch_trace as trace
from .dream_match import need

PAIRS = tuple(combinations(range(6), 2))


def train(clean):
    base = trace.decode(clean)
    for i, channel in enumerate(trace.CHANNELS):
        a = base.copy()
        a[0, 0, 0, 0, trace.GROUPS[i][0]] ^= 1
        yield channel, a.tobytes()
    for label in (
        "missing",
        "phantom",
        "stale",
        "ignored_rotation",
        "row_swap",
        "forced_wide",
    ):
        a = base.copy()
        if label == "missing":
            a[0, 0, 0, 0] = 0
        if label == "phantom":
            a[0, 1, 1, 0] = base[0, 0, 1, 0]
        if label == "stale":
            a[1, 5] = base[1, 0]
        if label == "ignored_rotation":
            a[1, 3, :, :, 3:] = base[1, 2, :, :, 3:]
        if label == "row_swap":
            a[2, 2, :2] = base[2, 2, 1::-1]
        if label == "forced_wide":
            w = a[..., 3]
            w[w == 8] = 16
        yield label, a.tobytes()


def outcomes(clean, mutations):
    prior = trace.decode(clean)
    result = []
    hist = np.sort(prior[..., 3].reshape(3, 6, -1), axis=2)
    seen = {sha(clean)}
    for label, raw in mutations:
        need(
            len(result) < 12
            and type(label) is str
            and 0 < len(label) <= 100
            and type(raw) is bytes
            and sha(raw) not in seen,
            "fault count or duplicate",
        )
        seen.add(sha(raw))
        bits = trace.compare(raw, prior)
        alt = np.sort(trace.decode(raw)[..., 3].reshape(3, 6, -1), axis=2)
        result.append(
            {
                "label": label,
                "receipt": sha(raw),
                "detected": list(bits),
                "histogram": not np.array_equal(hist, alt),
            }
        )
    need(
        len(result) == len({r["label"] for r in result}) == 12,
        "missing or duplicate fault",
    )
    return result


def matrix(rows):
    need(
        len(rows) == 12
        and all(
            len(r["detected"]) == 6 and all(type(b) is bool for b in r["detected"])
            for r in rows
        ),
        "invalid faults",
    )
    return [r["detected"] for r in rows]


def fit(rows):
    data = matrix(rows)
    hits = [sum(col) for col in zip(*data, strict=True)]
    return {
        "dream": [str(Fraction(k + 1, len(data) + 2)) for k in hits],
        "pooled": [str(Fraction(1 + sum(hits), 2 + 6 * len(data)))] * 6,
        "half": ["1/2"] * 6,
    }


def choose(history, prior=()):
    need(
        len(history) < 12 and len(prior) in (0, 6) and all(0 <= q <= 1 for q in prior),
        "budget or prior",
    )
    n = [2 if prior else 0] * 6
    total = [2 * q for q in prior] if prior else [0] * 6
    for pair, bits in history:
        need(
            tuple(pair) in PAIRS
            and all(type(i) is int for i in pair)
            and len(bits) == 2
            and all(type(x) is bool for x in bits),
            "unobserved reward",
        )
        for i, b in zip(pair, bits, strict=True):
            n[i] += 1
            total[i] += b

    def score(i):
        if not n[i]:
            return float("inf")
        return float(total[i] / n[i]) + sqrt(2 * log(1 + sum(n)) / n[i])

    return tuple(sorted(sorted(range(6), key=score, reverse=True)[:2]))


def reveal(history, method, prior, read):
    need(method in ("dream", "cold", "grid") and len(history) < 12, "unsupported query")
    pair = (
        PAIRS[len(history)]
        if method == "grid"
        else choose(history, prior if method == "dream" else ())
    )
    return pair, tuple(read(i) for i in pair)


def score(rows, forecast):
    data = matrix(rows)
    losses = {}
    for k in ("dream", "pooled", "half"):
        qs = [Fraction(x) for x in forecast[k]]
        need(len(qs) == 6 and all(0 <= q <= 1 for q in qs), "probability")
        losses[k] = [
            sum((q - bit) ** 2 for q, bit in zip(qs, r, strict=True)) / 6 for r in data
        ]
    errors = {k: sum(v) / 12 for k, v in losses.items()}
    failed = [
        i
        for i in range(12)
        if losses["dream"][i] >= min(losses[k][i] for k in ("pooled", "half"))
    ]
    benefits = errors["dream"] < min(errors["pooled"], errors["half"])
    expectation = Fraction(
        sum(r[a] or r[b] for r in data for a, b in PAIRS), len(PAIRS)
    )
    visits = {}
    catches = {}
    prior = list(map(Fraction, forecast["dream"]))
    for method in ("dream", "cold", "grid"):
        history = []
        for r in data:
            history.append(reveal(history, method, prior, r.__getitem__))
        visits[method] = [[list(pair), list(bits)] for pair, bits in history]
        catches[method] = sum(any(bits) for _, bits in history)
    beats = catches["dream"] > max(catches["cold"], catches["grid"], expectation)
    full = sum(any(r) for r in data)
    histogram = sum(r["histogram"] for r in rows)
    return {
        "faults": rows,
        "mean_brier": {k: str(v) for k, v in errors.items()},
        "prediction_exceptions": failed,
        "visits": visits,
        "queries": 24,
        "caught": catches,
        "random_expected": str(expectation),
        "all_channels": full,
        "width_histogram": histogram,
        "diagnosis_supported": full == 12 and histogram < 12,
        "prior_supported": full == 12 and benefits and beats,
        "new_device_data": False,
        "timing_eligible": False,
    }
