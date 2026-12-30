"""Post-hoc sensitivity of the failed prior. Never replace the sealed score."""

from collections import Counter
from fractions import Fraction

from . import dream_dispatch_plan as plan
from .dream_match import need

learn = plan.learn
METHODS = ("cold", "pooled", "dream", "frozen", "joint")
CONTRASTS = (
    ("pooled", "cold"),
    ("dream", "pooled"),
    ("dream", "cold"),
    ("dream", "frozen"),
    ("joint", "frozen"),
)


def coverage(data, pair):
    i, j = pair
    return sum(r[i] or r[j] for r in data)


def inspect(training, rows):
    """Offer the same information to each online policy at every step."""
    prior = learn.fit(training)
    data = learn.matrix(training)
    values = learn.matrix(rows)
    frozen = learn.choose([], list(map(Fraction, prior["dream"])))
    joint = max(learn.PAIRS, key=lambda pair: coverage(data, pair))
    result = {}
    for method in METHODS:
        history = []
        for row in values:
            if method in ("frozen", "joint"):
                pair = frozen if method == "frozen" else joint
            else:
                pseudo = prior.get(method, ())
                pair = learn.choose(history, list(map(Fraction, pseudo)))
            history.append((pair, [row[i] for i in pair]))
        hits = [any(bits) for _, bits in history]
        result[method] = {
            "hits": sum(hits),
            "overlap": sum(all(v) for _, v in history),
            "misses": [i for i, hit in enumerate(hits) if not hit],
            "pairs": [list(pair) for pair, _ in history],
        }
    return result, {
        k: {
            "pair": list(pair),
            "training": coverage(data, pair),
            "holdout": coverage(values, pair),
        }
        for k, pair in (("marginal", frozen), ("joint", joint))
    }


def rotations(values):
    for i in range(len(values)):
        yield values[i:] + values[:i]


def reorder(rows, priority):
    return [{"detected": [r["detected"][j] for j in priority]} for r in rows]


def sensitivity(training, report):
    rows = report["faults"]
    need(report == learn.score(rows, learn.fit(training)), "different trial")
    original, controls = inspect(training, rows)
    for k in ("dream", "cold"):
        need(
            original[k]["pairs"] == [x[0] for x in report["visits"][k]]
            and original[k]["hits"] == report["caught"][k],
            "different selection",
        )
    scores = []
    for priority in rotations(list(range(6))):
        base = reorder(training, priority)
        for group in (rows, rows[::-1]):
            for seq in rotations(group):
                scenario, _ = inspect(base, reorder(seq, priority))
                scores.append({k: scenario[k]["hits"] for k in METHODS})
    need(len(scores) == 144, "missing orders")
    results = {}
    for a, b in CONTRASTS:
        diffs = [v[a] - v[b] for v in scores]
        results[a + "_vs_" + b] = {
            "wins": sum(x > 0 for x in diffs),
            "ties": diffs.count(0),
            "losses": sum(x < 0 for x in diffs),
            "delta": diffs[0],
            "worst": min(diffs),
            "best": max(diffs),
        }
    return {
        "post_hoc": True,
        "new_trials": 0,
        "original": original,
        "fixed_pairs": controls,
        "contrasts": results,
        "histograms": {
            k: sorted([list(x) for x in Counter(v[k] for v in scores).items()])
            for k in METHODS
        },
        "scenarios": len(scores),
        "timing_eligible": False,
        **plan.p.plan.DENY,
    }
