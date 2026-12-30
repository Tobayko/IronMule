"""Estimate terminal shifts conditioned on an observed wave checkpoint.

All clocks share a monotonic origin. A request that has already finished
is explicitly excluded from the still-live diagnostic. No production policy
can use this retrospective comparison to choose an arm.
"""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_barrier_setup as setup

need = setup.need


def shifts(left, right):
    need(
        left["panel"] == right["panel"]
        and left["lead"] == right["lead"]
        and left["clients"].keys() == right["clients"].keys()
        and len(left["clients"]) == 16,
        "wrong contrast",
    )
    a, b = (max(j["first"] for j in w["jobs"].values()) for w in (left, right))
    rows = []
    for k, x in left["clients"].items():
        y = right["clients"][k]
        need(x["prompt"] == y["prompt"] and x["prompt"] in (55, 26), "width change")
        # Each candidate checkpoint must precede its own completion in both
        # runs. This also applies to the visible-output and zero comparators.
        rows.append(
            {
                "width": x["prompt"],
                "live": x["done"] > a and y["done"] > b,
                "observed": x["done"] - y["done"],
                "common": a - b,
                "own": x["first"] - y["first"],
            }
        )
    return rows


def index(block, spec):
    panel, lead, order = spec
    need(
        [(w["panel"], w["lead"], w["arm"]) for w in block]
        == [(panel, lead, k) for k in order],
        "changed block",
    )
    return {w["arm"]: w for w in block}


def fit(training):
    need(len(training) == 2, "training blocks")
    terms = []
    for block, spec in zip(training, setup.SCHEDULE[:2], strict=True):
        arms = index(block, spec)
        for k in "AX":
            rows = shifts(arms["F"], arms[k])
            terms.append(
                [
                    fmean(r["observed"] * r["common"] for r in rows),
                    fmean(r["common"] ** 2 for r in rows),
                ]
            )
    signal, power = map(fmean, zip(*terms, strict=True))
    weight = max(0.0, min(1.0, signal / power)) if power else 0.0
    return {
        "weight": weight,
        "terms": terms,
        "training": sha(encode(training)),
        "test_blocks": 2,
        "conditional_only": True,
        **setup.p.plan.DENY,
    }


def predict(common, own, weight):
    need(type(weight) in (float, int) and 0 <= weight <= 1, "invalid shrinkage")
    return {"learned": weight * common, "zero": 0, "own": own, "common": common}


def compare(rows, weight, width, live):
    selected = [r for r in rows if r["width"] == width and (not live or r["live"])]
    if not selected:
        return {"n": 0, "win": False, "mae_ns": None}
    errors = [
        {
            k: abs(x - r["observed"])
            for k, x in predict(r["common"], r["own"], weight).items()
        }
        for r in selected
    ]
    means = {k: fmean(r[k] for r in errors) for k in errors[0]}
    means["uniform"] = fmean(means[k] for k in ("zero", "own", "common"))
    return {
        "n": len(selected),
        "win": means["learned"] < min(means["zero"], means["own"]),
        "mae_ns": means,
    }


def review(blocks, model):
    need(
        len(blocks) == 4 and encode(model) == encode(fit(blocks[:2])),
        "fit or panel drift",
    )
    rows = []
    for block, spec in zip(blocks[2:], setup.SCHEDULE[2:], strict=True):
        arms = index(block, spec)
        for kind, pairs in (("full", ("FA", "FX")), ("placebo", ("AX",))):
            samples = [shifts(arms[i], arms[j]) for i, j in pairs]
            for width in (26, 55):
                for live in (False, True):
                    stats = [compare(s, model["weight"], width, live) for s in samples]
                    complete = all(t["n"] for t in stats)
                    avg = (
                        {
                            k: fmean(t["mae_ns"][k] for t in stats)
                            for k in stats[0]["mae_ns"]
                        }
                        if complete
                        else None
                    )
                    rows.append(
                        {
                            "lead": spec[1],
                            "width": width,
                            "live": live,
                            "kind": kind,
                            "n": [t["n"] for t in stats],
                            "mae_ns": avg,
                            "both": all(t["win"] for t in stats),
                        }
                    )
    return {
        "scores": rows,
        "survives": all(r["both"] for r in rows if r["kind"] == "full"),
        "placebo_also": all(r["both"] for r in rows if r["kind"] == "placebo"),
        "pre_run_forecast": False,
        **setup.p.plan.DENY,
    }
