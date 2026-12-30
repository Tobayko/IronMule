"""Equal-label diagnostic replay, independent of any deployment or time budget."""

from fractions import Fraction
from math import comb
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_bridge_forecast as frozen
from .dream_match import need

PROTOCOL = "94cd7b34c77947d5079d13b700c0c37260e3e99a292b5a342427c3f50111efc3"
N = 40
K = 4
POLICIES = ("paired", "ordinal", "meta", "q4", "top_k", "grid", "local", "random")


def order(scores):
    need(len(scores) == N, "rank shape")
    return sorted(range(N), key=lambda i: (-scores[i], i))[:K]


def train(rows):
    # Compare priors using only the two folds of the source seed.
    losses = {"paired": 0, "ordinal": 0}
    for train, test in (rows, rows[::-1]):
        _, columns = frozen.model.predict(train, test["q4"], test["select"])
        for method in losses:
            y = test["q5"]
            losses[method] += max(y) - max(y[i] for i in order(columns[method]))
    return min(losses, key=losses.get), losses


def propose(source, q4, topk):
    method, losses = train(source)
    cols = frozen.prior.ensemble(source, (q4, topk))
    plans = {
        k: order(v)
        for k, v in (
            ("paired", cols["paired"]),
            ("ordinal", cols["ordinal"]),
            ("q4", q4),
            ("top_k", topk),
        )
    }
    plans["meta"] = plans[method]
    return {"plans": plans, "source_regret_ns": losses, "selection": method}


def local(start, read):
    seen = {}

    def buy(i):
        need(i not in seen and len(seen) < K, "duplicated or unpaid probe")
        seen[i] = read(i)

    buy(start)
    for i in sorted(((start - 1) % N, (start + 1) % N)):
        buy(i)
    best = min(seen, key=lambda i: (-seen[i], i))

    def distance(i):
        return min((best - i) % N, (i - best) % N), i

    buy(min(set(range(N)) - set(seen), key=distance))
    return list(seen)


def random_gap(y, k):
    # Exactly C(j,k-1) subsets have sorted index j as their greatest index,
    # even with ties. No resampling or best-of-seed selection.
    values = sorted(y)
    n = len(values)
    need(1 <= k <= n, "random search budget")
    gaps = [(values[-1] - v, comb(j, k - 1)) for j, v in enumerate(values)]
    return (
        Fraction(sum(g * w for g, w in gaps), comb(n, k)),
        Fraction(sum(w for g, w in gaps if not g), comb(n, k)),
    )


def score(y, paths, k):
    need(
        all(len(set(p)) == len(p) == K and min(p) >= 0 and max(p) < N for p in paths),
        "budget drift",
    )
    gaps = [max(y) - max(y[i] for i in path[:k]) for path in paths]
    return Fraction(sum(gaps), len(gaps)), Fraction(gaps.count(0), len(gaps))


def curves(y, plans):
    paths = {k: [v] for k, v in plans.items()}
    paths["grid"] = [list(range(i, N, N // K)) for i in range(N // K)]
    paths["local"] = [local(i, y.__getitem__) for i in range(N)]
    return {
        k: [
            random_gap(y, b) if k == "random" else score(y, paths[k], b)
            for b in range(1, K + 1)
        ]
        for k in POLICIES
    }


def summarize(records):
    values = {
        name: [
            tuple(mean(r[name][b][i] for r in records) for i in (0, 1))
            for b in range(K)
        ]
        for name in POLICIES
    }
    a, h = values["meta"][-1]
    failed = [
        name
        for name in POLICIES
        if name != "meta" and (a >= values[name][-1][0] or h < values[name][-1][1])
    ]
    return {
        "failed_against": failed,
        "cases": len(records),
        "curves": {
            k: [{"gap_ns": float(g), "hit": float(h)} for g, h in v]
            for k, v in values.items()
        },
    }


def evaluate(path, report):
    samples = frozen.model.table(path)
    blob = frozen.gpu.archive.generation_bundle._read(path.absolute(), 4 << 20)
    need(sha(blob) == frozen.gpu.archive.CAPTURE, "archive changed")
    data, _ = frozen.inventory(blob, samples["44021"][0]["signature"])
    decisions = []
    summary = {}
    for name, cases in report["groups"].items():
        results = []
        for case in cases:
            left, right = tuple(case["base"]), tuple(case["target"])
            observed = frozen.model.rows(data[left], data[right])
            source = case["source_seed"]
            need(
                sha(encode(observed)) == case["observation"]
                and left[0] == right[0] != source,
                "leakage",
            )
            proposal = propose(samples[str(source)], observed["q4"], observed["select"])
            y = observed["q5"]
            results.append(curves(y, proposal["plans"]))
            decisions.append(
                {
                    "observation": case["observation"],
                    "group": name,
                    "seed": source,
                    **proposal,
                    "q5_delta_ns": y,
                }
            )
        summary[name] = summarize(results)
    need(
        [summary[k]["cases"] for k in ("staggered", "same_batch", "sensitivity")]
        == [2, 1, 8]
        and len(decisions) == 11,
        "missing contrast",
    )
    return {
        "protocol": PROTOCOL,
        "positions": N,
        "label_budget": K,
        "groups": summary,
        "decisions": decisions,
        "retire_meta": any(r["failed_against"] for r in summary.values()),
        "retrospective": True,
        "paid_search": False,
        "service_change": False,
    }
