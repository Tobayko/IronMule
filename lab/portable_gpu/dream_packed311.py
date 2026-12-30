"""Train only on the synthetic part of a sealed, resource-bounded CPU study.

Predict continuous gain and individual veto risk separately. A contextual
score must beat a simpler anchor on held-out training families before the
advisory learner may even prefer it. The serving path has no entry point.
"""

from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_packed310 as M
from . import dream_vertical302 as ridge
from .dream_match import need

PPM = M.PPM
CODES = M.CODES
KEYS = ("cold", "fixed", "ridge", "local")
METRICS = ("gain", "success", "score", "cost_ns")


def context(row):
    """Routing-only features before the first dot; no ID, name or speed."""
    n = row["tokens"]
    hist = row["frequency"]
    slots = row["slots"]
    experts = row["experts"]
    need(
        type(n) is int
        and 2 <= n <= 128
        and slots == 8 * n
        and all(
            type(k) is int and type(num) is int and 1 <= k <= n and 1 <= num <= 256
            for k, num in hist
        )
        and [k for k, _ in hist] == sorted({k for k, _ in hist})
        and sum(k * num for k, num in hist) == slots
        and sum(num for _, num in hist) == experts
        and experts <= 256,
        "malformed profile",
    )
    packets = [
        q for k, num in hist for q in M.gen.baseline.groups(k, 3) for _ in range(num)
    ]
    need(sum(packets) == slots, "grouping drift")
    return [
        round(Fraction(1024 * a, b))
        for a, b in (
            (n, 128),
            (experts, 256),
            (experts, slots),
            (len(packets), slots),
            (max(k for k, _ in hist), n),
            *((packets.count(j), len(packets)) for j in range(1, 4)),
        )
    ]


def targets(row):
    need(
        len(row["arms"]) == 7
        and [arm["arm"] for arm in row["arms"]] == list(M.ACTIONS),
        "different code",
    )
    return [
        [v["weak_ppm"], PPM * int(v["strict"]), v["score"], v["cost_ns"]]
        for v in row["arms"]
    ]


def average(numbers):
    need(bool(numbers), "empty target")
    return round(Fraction(sum(numbers), len(numbers)))


def dose(ids, x, y):
    # Old direct-score fit kept for an out-of-sample comparison, never deployed.
    linear = ridge.solve(
        [x[k] for k in ids], [[v for arm in y[k] for v in arm] for k in ids]
    )
    scores = [average([y[k][j][2] for k in ids]) for j in range(7)]
    constant = max(CODES, key=lambda j: (scores[j - 1], -j.bit_count(), -j))
    return {
        "ids": list(ids),
        "fit": linear,
        "fixed": constant,
        "constant_scores": scores,
    }


def posterior(model, x, y, test):
    """Nearest six routes, shrunk toward the training distribution.

    Use a pooled six-case prior for signed means and ten-case prior for
    sparse Bernoulli outcomes. A loss contributes its *actual* signed gain
    to the time model and zero to the strict decision target.
    """
    ids = model["ids"]
    need(6 <= len(ids) <= 36, "small cohort")

    def distance(k):
        return sum(abs(a - b) for a, b in zip(test, x[k], strict=True))

    nearby = sorted(ids, key=lambda k: (distance(k), k))[:6]
    estimates = []
    for j in range(7):
        a, b = [
            list(zip(*(y[k][j] for k in subset), strict=True))
            for subset in (ids, nearby)
        ]
        prior = Fraction(sum(a[1]) + PPM, len(ids) + 2)
        success = round((sum(b[1]) + 10 * prior) / 16)
        gain = round((Fraction(sum(a[0]), len(ids)) + Fraction(sum(b[0]), 6)) / 2)
        # A posterior outlier remains a veto. Only the numerical estimate is pooled.
        cost = round((Fraction(sum(a[3]), len(ids)) + 2 * Fraction(sum(b[3]), 6)) / 3)
        instability = average([abs(v - gain) for v in b[0]])
        estimates.append(
            {
                "gain": gain,
                "success": success,
                "cost_ns": cost,
                "score": round(Fraction(max(0, gain) * success, PPM)),
                "uncertainty_ppm": instability,
            }
        )
    return estimates, nearby


def predict(model, x, y, test):
    local, nearby = posterior(model, x, y, test)
    old = ridge.predict(model["fit"], test, 2)

    def pick(values):
        return max(CODES, key=lambda j: (values[j - 1]["score"], -j.bit_count(), -j))

    choices = {
        "cold": 7,
        "fixed": model["fixed"],
        "ridge": pick(old),
        "local": pick(local),
    }
    return {"choices": choices, "local": local, "ridge": old, "neighbor_ids": nearby}


def response(model, y, first, success):
    """Choose one complementary experiment without seeing the test case."""
    need(
        type(first) is int and first in CODES and type(success) is bool,
        "impossible first outcome",
    )
    ids = model["ids"]
    hits = [k for k in ids if bool(y[k][first - 1][1]) == success]

    def rank(code):
        def credit(k):
            return max(0, y[k][code - 1][2] - y[k][first - 1][2])

        pooled = Fraction(sum(credit(k) for k in ids), len(ids))
        conditional = (sum(credit(k) for k in hits) + 6 * pooled) / (6 + len(hits))
        return (
            conditional,
            (first ^ code).bit_count(),
            -sum(y[k][code - 1][3] for k in ids),
            -code.bit_count(),
            -code,
        )

    return max((j for j in CODES if j != first), key=rank)


def train(ids, x, y, tags):
    need(
        ids in (M.SMALL, M.CV)
        and set(ids) == set(x) == set(y) == set(tags)
        and set(tags.values()) == set(M.data.NAMES),
        "training contamination",
    )
    folds = []
    totals = {
        k: {"loss": 0, "hits": 0, "abs_error_ppm": 0, "brier_ppm": 0} for k in KEYS
    }
    for group in M.data.NAMES:
        fit = dose([i for i in ids if tags[i] != group], x, y)
        for i in ids:
            if tags[i] != group:
                continue
            optimum = max([v[2] for v in y[i] if v[3] <= M.CPUBUDGET] + [0])
            result = predict(fit, x, y, x[i])
            report = {}
            for key, j in result["choices"].items():
                true = y[i][j - 1]
                earned = true[2] if true[3] <= M.CPUBUDGET else 0
                error = {"loss": optimum - earned, "hits": int(earned > 0)}
                if key in ("local", "ridge"):
                    guess = result[key][j - 1]
                    error.update(
                        abs_error_ppm=abs(guess["gain"] - true[0]),
                        brier_ppm=(guess["success"] - true[1]) ** 2 // PPM,
                    )
                for k, v in error.items():
                    totals[key][k] += v
                report[key] = [j, optimum - earned]
            folds.append([group, i, report])
    need(len(folds) == len(ids), "incomplete out-of-family prediction")
    anchor = min(
        ("cold", "fixed"), key=lambda k: (totals[k]["loss"], -totals[k]["hits"])
    )
    contextual = (
        totals["local"]["loss"] < totals[anchor]["loss"]
        and totals["local"]["hits"] >= totals[anchor]["hits"]
    )
    # Avoid representing nonexistent probability estimates as good calibration.
    for key in ("cold", "fixed"):
        for k in ("abs_error_ppm", "brier_ppm"):
            totals[key][k] = None
    return {
        **dose(ids, x, y),
        "out_of_family": folds,
        "totals": totals,
        "anchor": anchor,
        "contextual": contextual,
        "first_policy": "local" if contextual else anchor,
        "hits": sum(int(a[2] > 0 and a[3] <= M.CPUBUDGET) for i in ids for a in y[i]),
        "responses": [
            [response({"ids": ids}, y, j, won) for won in (False, True)] for j in CODES
        ],
        "targets": sha(encode([[i, x[i], y[i]] for i in ids])),
        "chip_and_software": M.verify.PLAN,
        "permit": False,
    }


def propose(model, x, y, test):
    guesses = predict(model, x, y, test)
    first = guesses["choices"][model["first_policy"]]
    return {
        **guesses,
        "policy": model["first_policy"],
        "first": first,
        "after": model["responses"][first - 1],
    }


def freeze(book, training):
    need(
        sha(encode(book) + b"\n") == M.gen.BOOK
        and tuple(row["panel"] for row in training) == M.CV,
        "unrecognized split or device",
    )
    models = {}
    forecasts = [{"index": i} for i in M.HELD]
    for name, ids in (("partial", M.SMALL), ("full", M.CV)):
        x = {k: context(book["inputs"][k]) for k in ids}
        y = {row["panel"]: targets(row) for row in training if row["panel"] in ids}
        tags = {k: book["inputs"][k]["case"][0] for k in ids}
        fit = train(ids, x, y, tags)
        models[name] = fit
        for row in forecasts:
            row[name] = propose(fit, x, y, context(book["inputs"][row["index"]]))
    return {
        "policy": M.SEAL,
        "environment": M.verify.PLAN,
        "models": models,
        "forecasts": forecasts,
        "limit_ns": M.CPUBUDGET,
        "max_attempts": 2,
        "permit": False,
    }
