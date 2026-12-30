"""One-way scoring of archived recommendations with diagnostic counterexperiments."""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_utility_inputs as inputs
from . import dream_utility_model as model

need = model.need
BASES = ("grid", "coordinate", "random", "prior")


def score(proposals, loss):
    best = min(loss)
    rows = []
    for p in proposals:
        seen, pick = p["seen"], p["pick"]
        need(
            seen
            and seen[0] == 0
            and len(set(seen)) == len(seen)
            and set(seen) <= set(model.ALL)
            and pick in seen
            and p["censored"] not in seen,
            "unpaid recommendation",
        )
        floor = min(loss[i] for i in seen)
        y = loss[pick]
        rows.append(
            {
                "regret": y - best,
                "coverage": floor - best,
                "rank": y - floor,
                "count": len(seen),
                "safe": int(y <= 0),
                "completed_best": int(floor == best),
                "mae": abs(y - p["forecast"]),
                "raw_mae": abs(y - p["raw"]),
            }
        )
    return mean(rows)


def mean(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def diagnose(p, b, loss):
    """Two oracle interventions explain regret, never available at acquisition."""
    best = min(model.ALL, key=lambda i: (loss[i], i))
    inside = min(p["seen"], key=lambda i: (loss[i], i))
    pick = p["pick"]
    first = b["first"][pick]
    repeat = b["reverse"][pick]
    ratios = [
        max(x, y) / min(a, c)
        for x, y, a, c in zip(first, repeat, b["open"], b["close"], strict=True)
    ]
    k = ratios.index(max(ratios))
    return {
        **p,
        "actual": loss[pick],
        "best_opened": inside,
        "best_all": best,
        "bottleneck": model.old.METRICS[k],
        "repeat_higher": repeat[k] > first[k],
        "closing_control_stronger": b["close"][k] < b["open"][k],
        "would_pass_opening_only": p["raw"] <= 0,
        "false_clear": p["raw"] <= 0 < loss[pick],
        "any_nonregression": min(loss) <= 0,
        "nonregressing": sum(x <= 0 for x in loss),
        "coverage_error": loss[inside] > loss[best],
        "ranking_error": loss[pick] > loss[inside],
    }


def review(fit, held, budget):
    # All nominations, including those for the final transfer, are made before
    # passing any second sweep or closing control into the scoring functions.
    plans = [model.commit(fit, b["first"], b["open"], b["ms"], budget) for b in held]
    rows = {k: [] for k in plans[0]}
    explanations = []
    for block, plans_for_block in zip(held, plans, strict=True):
        loss = model.truth(block)
        for key, proposals in plans_for_block.items():
            need(
                len(proposals) == (120 if key.startswith("random") else 1),
                "policy count",
            )
            rows[key].append(score(proposals, loss))
        explanations.append(diagnose(plans_for_block["full"][0], block, loss))
    devices = {
        k: [mean(r[i : i + 3]) for i in range(0, 12, 3)] for k, r in rows.items()
    }
    avg = {k: mean(r) for k, r in rows.items()}
    tests = {
        k: [
            f["regret"] < c["regret"]
            for f, c in zip(devices["full"], devices[k], strict=True)
        ]
        for k in BASES
    }
    checks = {
        "each_device": all(all(v) for v in tests.values()),
        "acquisition": avg["full"]["coverage"] < avg["grid_meta"]["coverage"],
        "ranking": avg["full"]["rank"] < avg["raw_portfolio"]["rank"],
        "forecast": avg["full"]["mae"] < avg["full"]["raw_mae"],
    }
    return {
        "commitment": sha(encode(plans)),
        "blocks": rows,
        "devices": devices,
        "average": avg,
        "first_three": {k: mean(r[:3]) for k, r in devices.items()},
        "last": {k: r[-1] for k, r in devices.items()},
        "strictly_better": tests,
        "checks": checks,
        "diagnoses": explanations,
    }


def service(details, plans):
    # This never imputes a service result to a direct observation.
    evidence = inputs.http
    groups = {r["bundle"]: r for r in evidence.history()["main"]}
    pins = evidence.inputs()["main"]
    selected = [groups[pins["mixed-" + name]] for name in inputs.ORDER]
    need(len({r["device"] for r in selected}) == 8, "device overlap")
    trials = [a for r in selected for a in r["attempts"]]
    need(
        len(trials) == len(details) == 24
        and [x["trial"] for x in details] == [t["trial"] for t in trials]
        and all(t["status"] == "veto" for t in trials),
        "trial identity",
    )
    counts = {k: 0 for k in evidence.margin.METRICS}
    for t in trials[12:]:
        periods = t["rounds"]
        need(
            tuple(p["order"] for p in periods) == evidence.margin.ORDERS
            and all(p["mixed_tps_gated"] for p in periods),
            "control order",
        )
        for k in counts:

            def worse(values, metric=k):
                left, candidate, right = values
                return (
                    candidate < max(left, right)
                    if metric.endswith("output_tps")
                    else candidate > min(left, right)
                )

            counts[k] += any(worse(p["values"][k]) for p in periods)
    return {
        "earlier_vetoes": 12,
        "held_vetoes": 12,
        "any_order_regression": counts,
        "settings_match_only": {
            k: sum(
                row["pick"] in d["identical_settings"]
                for row, d in zip(r["diagnoses"], details[12:], strict=True)
            )
            for k, r in plans.items()
        },
        "http_forecast_authorized": False,
        "qualifies": False,
    }


def evaluate(data):
    cards = data["cards"]
    need(len(cards) == 8, "device count")
    model.validate(cards)
    fit = model.train(cards[:4])
    held = [b for card in cards[4:] for b in card]
    results = {b: review(fit, held, b) for b in model.BUDGETS}
    allowed = all(all(row["checks"].values()) for row in results.values())
    return {
        "model": fit,
        "budgets": results,
        "historical_http": service(data["http"], results),
        "diagnostic_followup_only": allowed,
        "serving_authorized": False,
        "g2": False,
        "causal_proof": False,
        "performance_evidence": False,
    }
