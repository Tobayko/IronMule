"""Audit the code path separately from a predictor of the number of active blocks."""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_down101_probe as host
from .dream_match import need

study = host.study
p = study.p
HELD = {
    "plan.json": "66a183c24c58eec9c01089c6d4ee6710509d6fbb482d78455503d783bb60869c",
    "reader.json": "a5640cd22c8592905cc8fbb03c49b2387ff22dc4bcd48271d5b499ec3da481f0",
    "stock.json": "e2718d099cb4144fb8ba9ed34116668b21b2db712afadf2c16c8c8bd7ed4ecb4",
    "host.json": "b83105d7b245fcc305ba5c8e7101558a295e5f6a381e6dc6a4f7db7a500d0119",
}


def score(fit, held):
    need(len(held) == 10 and fit["rule"] in study.RULES, "incomplete test or selection")
    forecasts = fit["forecasts"]
    mae = {
        k: fmean(
            abs(a - b)
            for (_, _, v), pred in zip(held, forecasts[k], strict=True)
            for a, b in zip(v, pred, strict=True)
        )
        for k in study.RULES
    }
    methods = {}
    for m in ("dream", *study.RULES, "grid", "uniform"):
        decisions = []
        errors = []
        best = []
        for i, (_, _, v) in enumerate(held):
            if m == "uniform":
                indices = [0, 1, 2]
            elif m == "grid":
                indices = [i % 3]
            else:
                pred = forecasts[fit["rule"] if m == "dream" else m][i]
                indices = [max(range(3), key=pred.__getitem__)]
            decisions.append(indices)
            errors.append(fmean(max(v) - v[k] for k in indices))
            best.append(fmean(v[k] == max(v) for k in indices))
        methods[m] = {
            "picks": decisions,
            "mean_gap": fmean(errors),
            "optimal": sum(best),
        }
    return {
        "rule": fit["rule"],
        "mae": mae,
        "selection": methods,
        "queries": 40,
        "distinct_pairs": 8,
        "gpu_time_compared": False,
        "service_result": False,
    }


def audit(blobs):
    need(
        {k: sha(v) for k, v in blobs.items()} == {**study.PINS, **HELD},
        "mismatched study files",
    )
    parse = study.proof.training_history._json
    fixed = parse(blobs["plan.json"])
    train = study.examples(blobs["train-reader.json"], blobs["train-stock.json"])
    need(
        encode(study.fit(train)) == encode(fixed["fit"])
        and fixed["pins"] == study.PINS
        and fixed["prior"] == study.PARENT
        and fixed["calls_per_rule"] == 40
        and all(fixed[k] is False for k in p.plan.DENY),
        "changed forecast",
    )
    held = study.examples(blobs["reader.json"], blobs["stock.json"])
    rows = host.records(blobs)
    receipt = parse(blobs["host.json"])
    host.verify(receipt["report"].encode(), rows)
    need(
        receipt["receipt"] == sha(receipt["report"].encode())
        and receipt["payload"] == sha(b"".join(x[0] for x in rows))
        and encode(receipt["rows"]) == encode([x[1] for x in rows])
        and not {x[1]["routes"] for x in rows[:30]}
        & {x[1]["routes"] for x in rows[30:]},
        "mismatched or reused routes",
    )
    totals = {}
    for name, batch in (("train", rows[:30]), ("held", rows[30:])):
        totals[name] = {
            str(n): [
                sum(x[1][k] for x in batch if x[1]["n"] == n)
                for k in ("active_blocks", "blocks")
            ]
            for n in study.cuda.TARGETS
        }
    return {
        "totals": totals,
        "scores": score(fixed["fit"], held),
        "abi_only": True,
        "gpu_measured": False,
        **p.plan.DENY,
    }
