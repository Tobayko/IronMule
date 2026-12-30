"""A local numerical, group-validated CPU decision model for a sealed matrix.

No timing from a held group is accepted by fit(). The label store and serving
context are external trust anchors, never inferred from a model's own fields.
"""

from fractions import Fraction
from itertools import chain

from ironmule._experience_store import encode, sha

from . import dream_vertical301 as measurements
from .dream_match import need

M = measurements
data, design = M.data, M.design
PPM = M.PPM
META = ("gain", "success", "score", "cost_ns")
POLICIES = ("random", "grid", "coordinate", "fixed", "cold", "partial", "dream")
ARMS = range(8)
MIX = (0, 1, 2)
EVALUATE = (*data.SEEN, *data.NEW)


def groups(row):
    fields = row["tag"].split("-")
    if fields[0] in ("equal", "mixed"):
        return "pair-" + fields[1]
    if fields[0] == "blind":
        return "existing-" + fields[1]
    return "synthetic-" + fields[0]


def context(row):
    """Fixed point features available before executing any new code."""
    n = row["tokens"]
    hist = row["live"]
    need(
        type(n) is int
        and 2 <= n <= 256
        and type(hist) is list
        and len(hist) == 8
        and all(type(v) is int and v >= 0 for v in hist)
        and sum(hist) == row["tiles"]
        and sum(j * v for j, v in enumerate(hist, 1)) == 8 * n
        and 0 < row["experts"] <= min(256, row["tiles"])
        and 0 < row["max"] <= n,
        "invalid routing",
    )
    raw = [
        (n, 256),
        (row["experts"], 256),
        (row["max"], n),
        (sum(hist), 8 * n),
        (row["pairs"], sum(hist)),
        (sum(len(design.cover(j, 4)) * v for j, v in enumerate(hist, 1)), 8 * n),
        *((v, sum(hist)) for v in hist),
    ]
    return [round(Fraction(a * 1024, b)) for a, b in raw]


def features(book):
    need(sha(encode(book) + b"\n") == design.MANIFEST, "changed workload cohort")
    return [context(r) for r in book["panels"]]


def numeric(row):
    need(len(row["arms"]) == len(ARMS), "missing targets")
    return list(
        chain.from_iterable(
            (arm["weak_ppm"], PPM * int(arm["strict"]), arm["score"], arm["cost_ns"])
            for arm in row["arms"]
        )
    )


def solve(x, y):
    """Centered ridge via fraction-free elimination; exact decisions across BLAS versions."""
    n = len(x)
    size = len(x[0])
    outputs = len(y[0])
    m = size + outputs
    sx = list(map(sum, zip(*x, strict=True)))
    sy = list(map(sum, zip(*y, strict=True)))
    samples = [a + b for a, b in zip(x, y, strict=True)]
    cols = list(zip(*samples, strict=True))
    sums = sx + sy
    # SSE in feature units + 1/4 times squared coefficients, unpenalized bias.
    a = [
        [
            n * sum(p * q for p, q in zip(cols[i], cols[j], strict=True))
            - sx[i] * sums[j]
            + (n * (1024**2 // 4) if i == j else 0)
            for j in range(m)
        ]
        for i in range(size)
    ]
    divisor = 1
    for i in range(size):
        pivot = a[i][i]
        need(pivot > 0, "invalid ridge system")
        for j in range(size):
            if j == i:
                continue
            factor = a[j][i]
            for k in range(i + 1, m):
                v = a[j][k] * pivot - factor * a[i][k]
                q, r = divmod(v, divisor)
                need(r == 0, "non-exact elimination")
                a[j][k] = q
            a[j][i] = 0
        divisor = pivot
    return {
        "n": n,
        "sx": sx,
        "sy": sy,
        "den": str(divisor),
        "weights": [[str(t) for t in row[size:]] for row in a],
    }


def predict(fit, x, mix):
    need(type(mix) is int and mix in MIX, "bad mixture")
    n = fit["n"]
    diff = [n * v - s for v, s in zip(x, fit["sx"], strict=True)]
    scale = int(fit["den"])
    correction = [0] * len(fit["sy"])
    if mix:
        for d, row in zip(diff, fit["weights"], strict=True):
            for j, w in enumerate(row):
                correction[j] += d * int(w)
    result = []
    for j, total in enumerate(fit["sy"]):
        val = round(Fraction(2 * scale * total + mix * correction[j], 2 * scale * n))
        if j % 4 in (1, 2):
            val = min(PPM, max(0, val))
        elif j % 4 == 3:
            val = max(1, val)
        result.append(val)
    return [
        dict(zip(META, result[i : i + 4], strict=True))
        for i in range(0, len(result), 4)
    ]


def pick(forecast):
    # The first decision optimizes expected strict reward. Deterministic tie break.
    return max(ARMS, key=lambda j: (forecast[j]["score"], -j))


def fit(training, book, ids):
    need(
        ids in (M.TRAIN, M.SMALL)
        and tuple(item["panel"] for item in training) == ids
        and not set(ids).intersection(EVALUATE),
        "training leakage",
    )
    x = features(book)
    y = {i: numeric(row) for i, row in zip(ids, training, strict=True)}
    group = {i: groups(book["panels"][i]) for i in ids}
    folds = sorted(set(group.values()))

    def train(subset):
        return solve([x[i] for i in subset], [y[i] for i in subset])

    losses = [[0] * len(folds) for _ in MIX]
    errors = [[] for _ in MIX]
    for g, held in enumerate(folds):
        regression = train([i for i in ids if group[i] != held])
        for i in ids:
            if group[i] != held:
                continue
            truth = y[i]
            optimum = max(truth[2::4])
            for mix in MIX:
                guesses = predict(regression, x[i], mix)
                choice = pick(guesses)
                losses[mix][g] += optimum - truth[4 * choice + 2]
                errors[mix].append(
                    [abs(v["score"] - truth[4 * j + 2]) for j, v in enumerate(guesses)]
                )
    selected = min(MIX, key=lambda k: (sum(losses[k]), k))
    residuals = errors[selected]
    need(len(residuals) == len(ids), "incomplete group checks")
    uncertainty = [
        round(Fraction(sum(v), len(v))) for v in zip(*residuals, strict=True)
    ]
    return {
        "mix_halves": selected,
        "folds": folds,
        "group_regrets": losses,
        "regression": train(ids),
        "uncertainty": uncertainty,
        "ids": list(ids),
        "training": sha(encode(training)),
        "governor": "lab_only",
        "scope": M.verify.PLAN,
        "gate": M.PRELEARN,
        "permit": False,
    }


def decision(model, x):
    forecast = predict(model["regression"], x, model["mix_halves"])
    uncertainty = model["uncertainty"]
    choice = pick(forecast)
    options = [j for j in ARMS if j != choice]

    def rank(j, won):
        if won:
            score = forecast[j]["score"] + uncertainty[j] // 2
        else:
            # Seek an ablation whose numerical prediction remains credible
            # while moving away from failed dimensions of the first program.
            score = (
                forecast[j]["score"]
                - uncertainty[j] // 4
                + 20_000 * ((choice ^ j).bit_count() - 1)
            )
        return (score, forecast[j]["success"], -forecast[j]["cost_ns"], -j)

    return {
        "first": choice,
        "on_win": max(options, key=lambda j: rank(j, True)),
        "on_veto": max(options, key=lambda j: rank(j, False)),
        "forecast": forecast,
    }


def freeze(training, book):
    need(tuple(row["panel"] for row in training) == M.TRAIN, "wrong fitting records")
    x = features(book)
    models = {
        "partial": fit(
            [row for row in training if row["panel"] in M.SMALL], book, M.SMALL
        ),
        "dream": fit(training, book, M.TRAIN),
    }
    constant = pick(predict(models["dream"]["regression"], x[0], 0))
    forecasts = []
    for i in EVALUATE:
        first = 7 if x[i][5] < 1024 else 6
        forecasts.append(
            {
                "panel": i,
                "features": x[i],
                "fixed": [constant],
                "grid": [0, 1],
                "coordinate": {"first": 5, "on_win": 7, "on_veto": 1},
                "cold": [first, first ^ 1],
                **{name: decision(model, x[i]) for name, model in models.items()},
            }
        )
    return {
        "models": models,
        "cases": forecasts,
        "random": "all_56_ordered_distinct",
        "cap_ns": M.CAP,
        "attempts": 2,
        "scope": M.verify.PLAN,
        "prelearn": M.PRELEARN,
        "permit": False,
    }
