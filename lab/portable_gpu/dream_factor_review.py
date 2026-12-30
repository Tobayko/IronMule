"""Audit the sealed factorial trial. No ranking or launch permission is produced."""

from itertools import combinations
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_factor_capture as capture

plan, need, model = capture.plan, capture.need, capture.model
METHODS = ("dream", "pooled", "load", "grid", "coordinate", "random")


def contrasts(values):
    base = (values["A"] + values["X"]) / 2
    p, d, b = (values[k] for k in model.CANDIDATES)
    return {
        "prompt_at_two": p - base,
        "prompt_at_one": b - d,
        "decode_at_two": d - base,
        "decode_at_one": b - p,
        "interaction": b - p - d + base,
        "control_gap": values["A"] - values["X"],
        "both": b - base,
    }


def effects(roles):
    fields = {
        "total_ns": lambda r: r["elapsed"],
        "first_ns": lambda r: r["latest_first"],
        "end_ns": lambda r: r["latest_end"],
        "tps": lambda r: r["tps"],
        "native_ns": lambda r: sum(r["times"].values()),
        "prompt_ns": lambda r: r["times"]["prefill"],
        "mixed_ns": lambda r: r["times"]["mixed"],
        "decode_ns": lambda r: r["times"]["decode"],
    }
    return {
        name: contrasts({arm: f(r) for arm, r in roles.items()})
        for name, f in fields.items()
    }


def race(row, pairs):
    losses = row["loss"]
    best = min(losses.values())
    trials = []
    for pair in pairs:
        need(
            len(pair) == len(set(pair)) == 2 and set(pair) <= losses.keys(),
            "unequal candidate budget",
        )
        loss = min(losses[k] for k in pair)
        seconds = sum(row["roles"][k]["elapsed"] for k in pair) / 1e9
        need(
            all(0 < row["roles"][k]["elapsed"] <= plan.CAP for k in pair),
            "probe timeout",
        )
        trials.append(
            {
                "pair": pair,
                "best": loss,
                "regret": loss - best,
                "seconds": seconds,
                "no_loss": int(loss <= 0),
            }
        )
    return {
        "trials": trials,
        **{k: fmean(s[k] for s in trials) for k in ("regret", "seconds", "no_loss")},
    }


def compete(row, learned):
    lead = row["lead"]
    choices = {k: [v[lead][:2]] for k, v in learned["orders"].items()}
    # A two-step coordinate walk. It can observe only its first probe P.
    choices.update(
        grid=["PD"],
        coordinate=["PB" if row["loss"]["P"] < 0 else "PD"],
        random=["".join(z) for z in combinations(model.CANDIDATES, 2)],
    )
    need(set(choices) == set(METHODS), "missing comparator")
    comparison = {k: race(row, v) for k, v in choices.items()}
    mae = {k: model.error(pred, row) for k, pred in learned["predictions"].items()}
    mae["zero"] = fmean(abs(x) for x in row["loss"].values())
    return {
        "panel": row["panel"],
        "lead": lead,
        "mae": mae,
        "better_prediction": mae["dream"] < min(mae["zero"], mae["pooled"]),
        "search": comparison,
    }


def verdict(rows, fit):
    need(
        len(rows) == 8 and encode(model.fit(rows[:4])) == encode(fit),
        "changed precommitment",
    )
    for r, (panel, lead, order) in zip(rows, plan.SCHEDULE, strict=True):
        need(
            (r["panel"], r["lead"], r["order"]) == (panel, str(lead), order),
            "changed panel",
        )
    held = [compete(row, fit) for row in rows[4:]]
    aggregate = {
        k: {
            m: fmean(h["search"][k][m] for h in held)
            for m in ("regret", "seconds", "no_loss")
        }
        for k in METHODS
    }
    predictive = all(r["better_prediction"] for r in held)
    selection = all(
        aggregate["dream"]["regret"] < aggregate[k]["regret"]
        for k in METHODS
        if k != "dream"
    )
    return {
        "held": held,
        "average": aggregate,
        "mae": {
            k: fmean(row["mae"][k] for row in held)
            for k in ("dream", "zero", "pooled", "load")
        },
        "per_method_probes": 8,
        "probe_cap_ns": plan.CAP,
        "prediction_pass": predictive,
        "selection_pass": selection,
        "retire": not (predictive and selection),
        "all_held_no_loss": [
            a for a in model.CANDIDATES if all(r["loss"][a] <= 0 for r in rows[4:])
        ],
        "selection_prior": None,
        **plan.p.plan.DENY,
    }


def assess(data, serial):
    plan.verify(serial)
    need(
        encode({k: v for k, v in data.items() if k not in ("fit", "blocks")})
        == encode({"scope": sha(encode(capture.mandate())), **plan.p.plan.DENY}),
        "mandate or permissions",
    )
    rows = [
        model.block(raw, spec, serial)
        for raw, spec in zip(data["blocks"], plan.SCHEDULE, strict=True)
    ]
    decision = verdict(rows, data["fit"])
    return {
        "answers": sum(len(r["jobs"]) for row in rows for r in row["roles"].values()),
        "calls": sum(r["calls"] for row in rows for r in row["roles"].values()),
        "tokens": sum(r["tokens"] for row in rows for r in row["roles"].values()),
        "rows": rows,
        "effects": [effects(r["roles"]) for r in rows],
        "decision": decision,
        "source": sha(encode(data)),
        "http": False,
        "gpu": False,
        **plan.p.plan.DENY,
    }
