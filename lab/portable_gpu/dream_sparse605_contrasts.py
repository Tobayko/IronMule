"""Matched interventions with a separate forecast ledger.

Never use a shorter loop, smaller binary or lower pressure as a surrogate
for issued work. An absent observation remains absent for both members
of the comparison. The four contrasts on one factor share endpoints.
"""

from ironmule import expert_warp_packets as warp
from ironmule import trial_influence as influence
from ironmule._experience_store import encode, sha

from .dream_match import need

AXES = ("one_to_two_accumulators", "scatter_metadata", "one_to_two_banks")


def table(values):
    need(
        type(values) is dict
        and set(values) == set(range(8))
        and all(
            type(k) is int
            and (v is None or (type(v) is int and abs(v) <= 1_000_000_000))
            for k, v in values.items()
        ),
        "unpaired observations",
    )
    contrasts = {}
    for i, axis in enumerate(AXES):
        rows = []
        for k in range(8):
            bit = 1 << i
            if k & bit:
                continue
            left = values[k]
            right = values[k | bit]
            diff = None if left is None or right is None else right - left
            rows.append([k, k | bit, left, right, diff])
        contrasts[axis] = rows
    present = all(x is not None for x in values.values())
    # Only for a complete cube, orient all metrics as costs.
    effect = (
        influence.contrast(AXES, {k: -v for k, v in values.items()})
        if present
        else None
    )
    return {
        "changes": contrasts,
        "cost_reduction": effect,
        "complete": present,
        "independent_replications": 0,
    }


def preflight(study):
    need(
        set(study) == {str(i) for i in range(8)}
        and all(
            v["fully_checked"] is v["service"] is v["eligible"] is False
            for v in study.values()
        ),
        "not an offline screen",
    )
    metrics = {
        "registers": lambda v: v["registers"],
        "binary_sites": lambda v: sum(v["all_ops"].values()),
    }

    def inherited(v, name, key):
        row = v["inherited"].get(name)
        if not row:
            return None
        if key == "sites":
            return row["sites"]
        return -row["timing"]["lead"] if row["timing"] is not None else None

    for name in ("single", "pair"):
        for key in ("sites", "negative_lead"):
            metrics[name + "_" + key] = lambda v, k=key, n=name: inherited(v, n, k)
    return {
        field: table({k: fn(study[str(k)]) for k in range(8)})
        for field, fn in metrics.items()
    }


def evaluate(plan, study, observations):
    """Report support, contradictions, ties and unresolved pairs per width.

    Only populate observations from a completed and separately verified
    instruction replay. None indicates that work has not been measured.
    """
    need(
        set(plan["preference"])
        == set(plan["variants"])
        == set(study)
        == set("01234567")
        and len(plan["preference"]) == 8
        and plan["target"] == "original.primary",
        "changed ordering",
    )
    forecasts = {item["factor"]: item["direction"] for item in plan["tests"]}
    need(
        forecasts == dict(zip(AXES, ("higher", "higher", "lower"), strict=True))
        and len(plan["tests"]) == 3
        and all(item["metric"] == "issued" for item in plan["tests"]),
        "changed prediction",
    )
    need(
        type(observations) is dict and set(observations) == set(study),
        "unaccounted candidates",
    )
    for p in warp.programs():
        a = observations[p.key]
        need(
            plan["variants"][p.key]["arms"] == p.wire()
            and (
                a is None
                or (
                    type(a) is dict
                    and set(a) == {"1", "2"}
                    and all(type(n) is int and 0 < n <= 100000000 for n in a.values())
                )
            ),
            "unknown width result",
        )
    summary = {}
    for width in ("1", "2"):
        values = {
            i: row[width] if row else None
            for i in range(8)
            for row in [observations[str(i)]]
        }
        effects = table(values)
        report = {}
        for name, rows in effects["changes"].items():
            counts = {"support": 0, "contradiction": 0, "tie": 0, "missing": 0}
            for a, b, _, _, delta in rows:
                if delta is None:
                    counts["missing"] += 1
                    continue
                need(
                    study[str(a)]["code"] != study[str(b)]["code"] or delta == 0,
                    "inconsistent duplicate image",
                )
                if not delta:
                    counts["tie"] += 1
                else:
                    counts[
                        "support"
                        if (delta > 0) == (forecasts[name] == "higher")
                        else "contradiction"
                    ] += 1
            report[name] = counts
        summary[width] = {"issued": effects, "directions": report}
    return {
        "forecast": sha(encode(plan)),
        "physical": preflight(study),
        "work": summary,
        "unobserved": sum(x is None for x in observations.values()),
        "service": False,
        "grant": False,
        "device": False,
        "training_labels": 0,
    }
