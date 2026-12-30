"""One offline next-control forecast. No timing correction, retry or veto."""

from dataclasses import dataclass
from fractions import Fraction as F
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_drift217 as drift
from .dream_match import need

METHODS = ("ridge", "no_skew", "last_score", "warm", "fixed", "proportional")
EVAL = drift.STAGES[1:]
UNITS = 10**9


@dataclass(frozen=True)
class Prefix:
    """Only times already visible immediately before the final control."""

    n: int
    duration: tuple
    skew: tuple

    def features(self, full):
        need(
            type(self.n) is int
            and 0 < self.n <= 4096
            and type(self.duration) is type(self.skew) is tuple
            and len(self.duration) == len(self.skew) == 3
            and type(full) is bool
            and all(
                type(d) is type(s) is int and 0 <= s < d < 2**63
                for d, s in zip(self.duration, self.skew, strict=True)
            ),
            "prefix contract",
        )
        values = self.duration + (self.skew if full else ())
        return (self.n, *(round(F(x, self.n)) for x in values))


def prefix(n, observed):
    need(len(observed) == 5, "forecast boundary")
    anchors = [r for r in observed if r["mode"] == "A"]
    need(
        len(anchors) == 3
        and observed[-1] is anchors[-1]
        and "".join("A" if r["mode"] == "A" else "X" for r in observed)
        in ("AAXXA", "XXAAA"),
        "missing earlier control",
    )

    def skew(r):
        first, second = r["windows"]
        return abs(first[1] - first[0] - second[1] + second[0])

    value = Prefix(
        n, tuple(r["outer"] for r in anchors), tuple(skew(r) for r in anchors)
    )
    value.features(True)
    return value


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def solve(x, y):
    """Exact centered ridge. Penalize scaled features and leave the intercept free."""
    count = len(y)
    need(count == len(x) and count > 1, "calibration size")
    columns = list(zip(*x, strict=True))
    center = [F(sum(col), count) for col in columns]
    means = F(sum(y), count)
    centered = [[v - c for v in col] for col, c in zip(columns, center, strict=True)]
    matrix = []
    for i, c in enumerate(centered):
        row = [dot(c, d) for d in centered]
        row[i] += row[i] / 8 if row[i] else 1
        matrix.append([*row, dot(c, y)])
    for i, row in enumerate(matrix):
        pivot = row[i]
        need(pivot > 0, "invalid ridge system")
        row[:] = [v / pivot for v in row]
        for j, other in enumerate(matrix):
            if j != i:
                k = other[i]
                other[:] = [a - k * b for a, b in zip(other, row, strict=True)]
    beta = [row[-1] for row in matrix]
    return [str(means - dot(center, beta)), *map(str, beta)]


def training(blocks):
    features = []
    values = []
    for block in blocks:
        rows = block["rows"]
        p = prefix(block["n"], rows[:5])
        need(len(rows) == 6 and rows[5]["mode"] == "A", "missing target")
        features.append(p)
        values.append(rows[5]["outer"])
    y = [round(F(v, f.n)) for f, v in zip(features, values, strict=True)]
    return {
        "ridge": solve([p.features(True) for p in features], y),
        "no_skew": solve([p.features(False) for p in features], y),
        "fixed": str(median(F(v, p.n) for p, v in zip(features, values, strict=True))),
        "proportional": str(
            median(F(v, p.duration[2]) for p, v in zip(features, values, strict=True))
        ),
    }


def fit(raw):
    blocks = drift.series(raw, "left")
    need(
        len(blocks) == 72 and len({b["case"] for b in blocks}) == 9, "calibration scope"
    )
    return {
        "train": "01",
        "digest": drift.prior.PINS["direct-left.txt"],
        "triples": len(blocks),
        "model": training(blocks),
        "labels_for_service": 0,
    }


def predict(model, p):
    need(type(p) is Prefix, "unexpected feature source")

    def linear(name, full):
        vec = [1, *p.features(full)]
        return round(dot(vec, map(F, model[name])) * p.n)

    result = {
        "ridge": linear("ridge", True),
        "no_skew": linear("no_skew", False),
        "last_score": p.duration[1],
        "warm": p.duration[2],
        "fixed": round(F(model["fixed"]) * p.n),
        "proportional": round(F(model["proportional"]) * p.duration[2]),
    }
    need(min(result.values()) > 0, "invalid forecast")
    return result


def error(a, b):
    need(type(a) is type(b) is int and min(a, b) > 0, "invalid time")
    return round(F(2 * UNITS * abs(a - b), a + b))


def evaluate_one(model, block):
    rows = block["rows"]
    p = prefix(block["n"], rows[:5])
    forecast = predict(model, p)
    seal = sha(encode([list(p.features(True)), forecast]))
    need(len(rows) == 6 and rows[5]["mode"] == "A", "unexpected target")
    actual = rows[5]["outer"]
    return {
        **{k: block[k] for k in ("case", "slot", "arm", "n", "order")},
        "prior": seal,
        "forecast_ns": forecast,
        "actual_ns": actual,
        "errors_ppb": {k: error(v, actual) for k, v in forecast.items()},
    }


def aggregate(rows):
    ids = sorted({r["case"] for r in rows})
    need(ids, "empty report")
    scores = {}
    for i in ids:
        case = [r for r in rows if r["case"] == i]
        scores[i] = {
            k: F(sum(r["errors_ppb"][k] for r in case), len(case)) for k in METHODS
        }
    return {k: sum(scores[i][k] for i in ids) / len(ids) for k in METHODS}


def report(rows, stage):
    need(stage in EVAL, "calibration leak")
    spec = drift.historical.test
    if stage == "transfer":
        wanted = {
            (seed, 0, a, j, n)
            for i, (seed, n, d) in enumerate(spec.CASES["blind"])
            for a, j, _ in spec.triples(i, d)
        }
    else:
        start = 18 if stage == "right" else 27
        wanted = {
            (i, slot, a, j, (110, 52, 298)[(i - start) // 3])
            for i in range(start, start + 9)
            for slot in (0, 1)
            for a in ("B", "P")
            for j in (0, 1)
        }
    actual = {(r["case"], r["slot"], r["arm"], r["order"], r["n"]) for r in rows}
    need(actual == wanted and len(rows) == len(actual), "incomplete or duplicated case")
    ids = sorted({t["case"] for t in rows})
    base = aggregate(rows)
    reduced = [aggregate([t for t in rows if t["case"] != i]) for i in ids]

    def compact(scores):
        return {k: round(v) for k, v in scores.items()}

    def group(key):
        return {
            str(x): compact(aggregate([r for r in rows if r[key] == x]))
            for x in sorted({r[key] for r in rows})
        }

    worst = {k: min(r[k] - r["ridge"] for r in [base, *reduced]) for k in METHODS[1:]}
    return {
        "rows": len(rows),
        "cases": len(ids),
        "macro_ppb": compact(base),
        "order_ppb": group("order"),
        "shape_ppb": group("n"),
        "omit_one_ppb": {
            str(i): compact(scores) for i, scores in zip(ids, reduced, strict=True)
        },
        "worst_margin_ppb": compact(worst),
        "strict_advantage": min(worst.values()) > 0,
    }


def audit(raw, model):
    need(encode(fit(raw)) == encode(model), "stale or foreign model")
    records = {
        s: [evaluate_one(model["model"], b) for b in drift.series(raw, s)] for s in EVAL
    }
    reports = {s: report(v, s) for s, v in records.items()}
    return {
        "records": records,
        "reports": reports,
        "retain_forecaster": all(v["strict_advantage"] for v in reports.values()),
        "predictions": sum(map(len, records.values())),
        "affects_qualification": False,
    }
