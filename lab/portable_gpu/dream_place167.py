"""Blind direction check across virtual CPU placements. All units nanoseconds."""

from . import dream_charge165 as charge
from . import dream_place166 as zone
from .dream_match import need


def row(g):
    r = {k: v for k, v in g.items() if k != "data"}
    r.update(zone.trace.detail(g)["wall"])
    prof = charge.profile(g)[0] if all(g["feasible"]) else None
    r["aligned"] = prof["aligned_starts"]["path"] if prof else None
    r["worker_ns"] = prof["worker_ns"] if prof else None
    return r


def compare(triple):
    a, b, c = triple
    need(
        a["cores"] == c["cores"]
        and a["cores"][0] == b["cores"][0]
        and a["cores"][1] != b["cores"][1],
        "invalid placement contrast",
    )
    controls = (a, c)
    differences = {
        k: [b[k] - v[k] for v in controls]
        for k in ("wall", "bind_ns", "prepare", "sync", "evaluate", "post", "other")
    }
    for i in range(2):
        need(
            sum(
                differences[k][i]
                for k in ("prepare", "sync", "evaluate", "post", "other")
            )
            == differences["wall"][i],
            "wall overlap",
        )
    gap = abs(a["wall"] - c["wall"])
    differences["aligned"] = [
        charge.difference(b["aligned"], x["aligned"])
        if b["aligned"] and x["aligned"]
        else None
        for x in controls
    ]
    return {
        "tickets": [r["ticket"] for r in triple],
        "delta": differences,
        "spread": gap,
        "both": max(differences["wall"]) < 0,
        "beyond_spread": max(differences["wall"]) < -gap,
    }


def sign(x):
    return int(x > 0) - int(x < 0)


def fit(calibration):
    """Negative means the cross-group placement is faster. Exact ties abstain."""
    need(
        len(calibration) == 16
        and {t["seed"] for t in calibration} == {x[0] for x in zone.CASES[:2]},
        "wrong split",
    )
    votes = [[] for _ in range(4)]
    for t in calibration:
        votes[t["lead"]].extend(sign(x) for x in t["primary"]["delta"]["wall"])
    need(all(len(v) == 8 for v in votes), "incomplete calibration")
    ml = [v[0] if len(set(v)) == 1 else 0 for v in votes]
    fixed = sign(sum(map(sum, votes)))
    return {"per_lead": ml, "pooled": [fixed] * 4, "guest": [-1] * 4}


def forecast(trials):
    expected = [
        (seed, lead, direction)
        for i, (seed, _, _) in enumerate(zone.CASES)
        for lead, direction, _ in zone.blocks(i)
    ]
    need(
        [(t["seed"], t["lead"], t["order"]) for t in trials] == expected,
        "reordered or incomplete study",
    )
    rules = fit(trials[:16])
    scores = {}
    for name, pred in rules.items():
        covered = correct = both = abstain = 0
        regret = 0
        for t in trials[16:]:
            p = pred[t["lead"]]
            if not p:
                abstain += 2
                continue
            delta = t["primary"]["delta"]["wall"]
            covered += 2
            correct += sum(sign(v) == p for v in delta)
            both += int(all(sign(v) == p for v in delta))
            # Descriptive paired regret vs faster observed member. Never a deployable estimate.
            regret += sum(max(0, -v * p) for v in delta)
        scores[name] = {
            "prediction": pred,
            "covered": covered,
            "abstentions": abstain,
            "correct": correct,
            "both_correct": both,
            "paired_regret_ns": regret if covered else None,
        }
    return scores


def totals(groups):
    n = len(groups)
    primary = [t["primary"] for t in groups]
    flat = [v for p in primary for v in p["delta"]["wall"]]
    aligned = [v for p in primary for v in p["delta"]["aligned"]]
    return {
        "orders": n,
        "faster": sum(x < 0 for x in flat),
        "both": sum(t["both"] for t in primary),
        "beyond_spread": sum(t["beyond_spread"] for t in primary),
        "prime_both": sum(t["prime"]["both"] for t in groups),
        "charge_known": sum(v is not None for v in aligned),
        "charge_faster": sum(v is not None and v[1] < 0 for v in aligned),
        "charge_slower": sum(v is not None and v[0] > 0 for v in aligned),
        "range": [min(flat), max(flat)],
        "robust": all(x["beyond_spread"] for x in primary),
    }


def audit(raw):
    rows = [row(g) for g in zone.parse(raw, "run")]
    need(len(rows) == 192, "incomplete panel")
    comparisons = []
    for i, (seed, n, count) in enumerate(zone.CASES):
        for j, (lead, direction, letters) in enumerate(zone.blocks(i)):
            base = i * 48 + j * 6
            idx = (0, 1, 2) if direction == zone.ORDERS[0] else (1, 0, 2)
            result = {
                "seed": seed,
                "width": n,
                "experts": count,
                "lead": lead,
                "order": direction,
            }
            for offset, stage in enumerate(("prime", "primary")):
                triple = [rows[base + k * 2 + offset] for k in idx]
                need(
                    all(t["seed"] == seed and t["cores"][0] == lead for t in triple),
                    "foreign placement",
                )
                result[stage] = compare(triple)
            comparisons.append(result)
    overall = totals(comparisons)
    placements = [totals([x for x in comparisons if x["lead"] == i]) for i in range(4)]
    return {
        "rows": rows,
        "comparisons": comparisons,
        "all": overall,
        "leads": placements,
        "forecast": forecast(comparisons),
        "unknown_clocks": sum(not all(t["feasible"]) for t in rows),
        "hypothesis_supported": overall["robust"],
        "cause_confirmed": False,
        "training_labels": 0,
        "adoption": False,
        "next": "pause",
        "device_transfer": False,
    }
