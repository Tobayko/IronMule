"""One-way transfer with a fixed budget. No model selection or serving."""

from itertools import combinations
from math import exp, isfinite, log
from statistics import fmean

from . import dream_wave as plan

need = plan.need
ARM = "FRSU"
METRICS = ("first55", "last55", "first", "last", "elapsed")
PROTOCOL = "9cceed3295c4ba01a29d66c37f9de1559fdfc9ca3ce935555156d29203e3c6df"


def costs(blocks):
    need(
        sorted(x["direction"] for x in blocks) == [0, 1]
        and len({x["seed"] for x in blocks}) == 1,
        "two orders",
    )
    out = {}
    for b in blocks:
        r = b["arms"]
        need(set(r) == set("AFRPDUSX"), "configuration coverage")
        ref = {k: min(r["A"][k], r["X"][k]) for k in METRICS}
        out[str(b["direction"])] = {
            a: max(r[a][k] / ref[k] for k in METRICS) if r[a]["same_tokens"] else None
            for a in ARM
        }
    return out


def worst(scores):
    return {
        a: max(row[a] for row in scores.values())
        if all(row[a] is not None for row in scores.values())
        else None
        for a in ARM
    }


def train(source):
    """Two orthogonal binary factors. Estimate on source only, in log cost."""
    need(
        set(source) == set(ARM)
        and all(t is None or t > 0 and isfinite(t) for t in source.values()),
        "source",
    )
    pairs = {"grid": "FU", "coordinate_31": "FR", "coordinate_26": "FS", "flat": "FR"}
    pred = {"flat": dict.fromkeys(ARM, 0.0)}
    if None not in source.values():
        logs = {a: log(source[a]) for a in ARM}
        contrast = (logs["F"] - logs["R"] - logs["S"] + logs["U"]) / 4
        for model, factor in (("transfer", 0.5), ("additive", 1), ("saturated", 0)):
            y = {a: logs[a] - factor * contrast * (1 if a in "FU" else -1) for a in ARM}
            pred[model] = y
            pairs[model] = "".join(sorted(ARM, key=y.get)[:2])
    return {"pairs": pairs, "forecasts": pred, "abstain": len(pred) == 1}


def score(frozen, target):
    y = worst(target)
    options = [v for v in y.values() if v is not None]
    oracle = min(options) if options else None

    def regret(pair):
        need(len(set(pair)) == len(pair) == 2 and set(pair) <= set(ARM), "budget")
        valid = [y[a] for a in pair if y[a] is not None]
        return min(valid) / oracle - 1 if valid else None

    draws = [regret(p) for p in combinations(ARM, 2)]
    regrets = {k: regret(v) for k, v in frozen["pairs"].items()}
    regrets["random"] = fmean(draws) if None not in draws else None
    errors = {}
    for direction, row in {**target, "worst": y}.items():
        if None in row.values():
            continue
        errors[direction] = {
            name: {
                "mae": fmean(abs(log(row[a]) - values[a]) for a in ARM),
                "wrong_sign": sum((row[a] > 1) != (exp(values[a]) > 1) for a in ARM),
            }
            for name, values in frozen["forecasts"].items()
        }
    return {
        "oracle": oracle,
        "cost": y,
        "regret": regrets,
        "random_draws": draws,
        "comparable": not frozen["abstain"] and None not in regrets.values(),
        "forecast_errors": errors,
    }


def replay(blocks):
    need(len(blocks) == 4 and all(b["load"] == "all_16" for b in blocks), "study scope")
    source, target = plan.SEEDS
    seen = costs([r for r in blocks if r["seed"] == source])
    baseline = worst(seen)
    frozen = train(baseline)
    unseen = costs([r for r in blocks if r["seed"] == target])
    result = score(frozen, unseen)
    flips = [
        a
        for a in ARM
        if None not in (baseline[a], result["cost"][a])
        and (baseline[a] > 1) != (result["cost"][a] > 1)
    ]
    return {
        "protocol": PROTOCOL,
        "source": source,
        "target": target,
        "train_slots": 8,
        "target_slots": 4,
        "common_control_slots": 8,
        "slot_seconds": 30,
        "source_costs": seen,
        "target_costs": unseen,
        "frozen": frozen,
        "evaluation": result,
        "sign_flips": flips,
        "independent_target_devices": 0,
        "rank_change": False,
        **plan.DENY,
    }
