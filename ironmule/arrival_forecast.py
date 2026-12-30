"""Learn the cost of a cold call from an independent local history.

One workload family receives one vote. Learned costs are advisory and
cannot change the order or shape of an inference call.
"""

from fractions import Fraction
from statistics import mean, median

from ._experience_store import encode, sha
from .trial_history import digest, integer, require

METHODS = ("duration", "row_cost", "closest", "affine", "split")
OPTIONS = (*METHODS, "selected")
CAP = 512


def _features(prefill, rows, slots):
    require(
        type(prefill) is bool
        and integer(rows, 1, 4096)
        and integer(slots, 1, 16)
        and (
            1 <= slots <= 2 and rows >= slots and rows % slots == 0
            if prefill
            else rows == slots
        )
    )


def _fit(samples):
    xs = sorted({x for x, _, _ in samples})
    rates = [Fraction(y, x) for x, _, y in samples]
    medians = {k: median([y for x, _, y in samples if x == k]) for k in xs}
    slopes = [
        Fraction(medians[y] - medians[x]) / (y - x)
        for i, x in enumerate(xs)
        for y in xs[i + 1 :]
    ]
    slope = max(0, median(slopes) if slopes else median(rates))
    offset = max(0, median([y - slope * x for x, _, y in samples]))
    if slope == offset == 0:
        slope = median(rates)
    return {
        "duration": round(median([y for _, _, y in samples])),
        "row_cost": float(median(rates)),
        "closest": [[x, round(medians[x])] for x in xs],
        "affine": [float(offset), float(slope)],
    }


def _predict(fitted, method, rows, slots):
    base = fitted["common"]
    if method == "duration":
        return base["duration"]
    if method == "row_cost":
        return max(1, round(base["row_cost"] * rows))
    if method == "closest":
        return min(base["closest"], key=lambda pair: (abs(pair[0] - rows), pair[0]))[1]
    require(method in ("affine", "split"))
    group = fitted.get(str(slots), base) if method == "split" else base
    a, b = group["affine"]
    return max(1, round(a + b * rows))


def _model(arms):
    require(bool(arms))
    result = {"common": _fit(arms)}
    for k in sorted({s for _, s, _ in arms}):
        rows = [x for x in arms if x[1] == k]
        if len({x for x, _, _ in rows}) >= 3:
            result[str(k)] = _fit(rows)
    return result


def _select(samples):
    groups = sorted({k for k, _ in samples})
    require(len(groups) >= 3)
    losses = {method: [] for method in METHODS}
    for held in groups:
        train = _model([v for k, v in samples if k != held])
        tests = [v for k, v in samples if k == held]
        for method in METHODS:
            losses[method].append(
                mean(abs(_predict(train, method, x, t) - y) / y for x, t, y in tests)
            )
    means = {k: mean(values) for k, values in losses.items()}
    return {
        "selected": min(METHODS, key=means.get),
        "error": means,
        "fit": _model([v for _, v in samples]),
        "groups": len(groups),
        "samples": len(samples),
    }


def fit(history, hardware, engine):
    require(
        digest(hardware)
        and digest(engine)
        and type(history) is list
        and 6 <= len(history) <= CAP
    )
    seen = set()
    bank = {True: [], False: []}
    for row in history:
        require(type(row) is list and len(row) == 6)
        identifier, group, prefill, rows, slots, ns = row
        require(
            digest(identifier)
            and digest(group)
            and identifier not in seen
            and integer(ns, 1, 10**11)
        )
        _features(prefill, rows, slots)
        seen.add(identifier)
        bank[prefill].append((group, (rows, slots, ns)))
    return {
        "input": sha(encode(history)),
        "hardware": hardware,
        "engine": engine,
        "prefill": _select(bank[True]),
        "decode": _select(bank[False]),
    }


def estimate(model, hardware, engine, prefill, rows, slots):
    require(
        digest(hardware)
        and hardware == model["hardware"]
        and digest(engine)
        and engine == model["engine"]
    )
    _features(prefill, rows, slots)
    file = model["prefill" if prefill else "decode"]
    out = {m: _predict(file["fit"], m, rows, slots) for m in METHODS}
    out["selected"] = out[file["selected"]]
    require(all(integer(x, 1, 10**13) for x in out.values()))
    return out
