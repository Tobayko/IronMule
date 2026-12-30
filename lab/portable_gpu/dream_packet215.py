"""Frozen offline forecast, paired ablation and strict timing diagnostics only."""

from fractions import Fraction as F
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_packet214 as gate
from . import dream_stream171 as checks
from .dream_match import need

ARMS = ("B", "P")
PHASES = ("left", "right", "blind")


def compare(group):
    case = group["case"]
    n = group["n"]
    share = F(group["packets"] * 4, 8 * n)
    need(0 < share < 1 and len(group["rows"]) == 24, "invalid comparison")
    result = []
    for i, (arm, order, seq) in enumerate(gate.plan.triples(case)):
        block = group["rows"][6 * i : 6 * i + 6]
        need(
            "".join(t["arm"] for t in block) == "".join(t * 2 for t in seq),
            "missing warmup",
        )
        a, b, c = block[1::2]
        if order:
            a, b = b, a
        triple = [a, b, c]
        status = checks.assess(triple)
        x, y, z = times = [v["parallel"] for v in triple]
        ratio = F(2 * y, x + z)
        result.append(
            {
                "case": case,
                "slot": group["slot"],
                "n": n,
                "arm": arm,
                "order": order,
                "parallel_ns": times,
                "worker_wall_ns": [v["wall"] for v in triple],
                "share": str(share),
                "ratio": str(ratio),
                "both": y < min(x, z),
                "strict": status["strict_direction"] == -1
                and y + abs(x - z) < min(x, z),
                "sensitive": status["strict_direction"] == 1
                and y - abs(x - z) > max(x, z),
                "checks": status,
            }
        )
    return result


def measurements(raw, stage, ranks, proof):
    need(stage in PHASES, "technical or excluded calibration")
    groups = gate.parse(raw, stage, ranks, proof, direct=True)
    return [x for g in groups for x in compare(g)]


def fit(raw, ranks, proof):
    rows = measurements(raw, "left", ranks, proof)
    result = {"training": sha(raw), "rows": sha(encode(rows)), "stage": "left"}
    for arm in ARMS:
        observations = [(F(t["ratio"]), F(t["share"])) for t in rows if t["arm"] == arm]
        need(len(observations) == 36, "missing calibration")
        result[arm] = {
            "constant": str(median(y for y, _ in observations)),
            "coefficient": str(median((y - 1) / x for y, x in observations)),
        }
    return result


def score(rows, model):
    need(len(rows) > 0, "no measurements")
    pairs = {}
    for t in rows:
        key = (t["case"] // 2, t["slot"], t["order"])
        arm = t["arm"]
        need(arm in ARMS and arm not in pairs.setdefault(key, {}), "duplicate ablation")
        pairs[key][arm] = t
    need(all(set(v) == set(ARMS) for v in pairs.values()), "missing ablation")
    cases = sorted({k[0] for k in pairs})
    need(
        set(pairs)
        == {(k, slot, order) for k in cases for slot in (0, 1) for order in (0, 1)},
        "missing slot or order",
    )
    result = {}
    for arm in ARMS:
        subset = [v[arm] for v in pairs.values()]
        ratios = [F(r["ratio"]) for r in subset]
        predictions = {
            "unity": [F(1)] * len(subset),
            "constant": [F(model[arm]["constant"])] * len(subset),
            "exposure": [
                1 + F(model[arm]["coefficient"]) * F(r["share"]) for r in subset
            ],
        }
        loss = {
            k: sum(abs(pred - actual) for pred, actual in zip(v, ratios, strict=True))
            / len(ratios)
            for k, v in predictions.items()
        }

        def robust(field, arm=arm):
            return sum(
                all(
                    pairs[k, slot, order][arm][field]
                    for slot in (0, 1)
                    for order in (0, 1)
                )
                for k in cases
            )

        result[arm] = {
            "triples": len(subset),
            "cases": len(cases),
            "both": sum(t["both"] for t in subset),
            "strict": sum(t["strict"] for t in subset),
            "robust": robust("strict"),
            "robust_slower": robust("sensitive"),
            "missing_cpu": sum(t["checks"]["ratio"] is None for t in subset),
            "median_ns": [
                median(v) for v in zip(*(t["parallel_ns"] for t in subset), strict=True)
            ],
            "sum_ns": [
                sum(v) for v in zip(*(t["parallel_ns"] for t in subset), strict=True)
            ],
            "median_ratio": float(median(ratios)),
            "min_ratio": float(min(ratios)),
            "max_ratio": float(max(ratios)),
            "mae": {k: float(v) for k, v in loss.items()},
            "beats_both": loss["exposure"] < min(loss["constant"], loss["unity"]),
        }
    result["paired_B_below_P"] = sum(
        F(t["B"]["ratio"]) < F(t["P"]["ratio"]) for t in pairs.values()
    )
    result["paired_B_above_P"] = sum(
        F(t["B"]["ratio"]) > F(t["P"]["ratio"]) for t in pairs.values()
    )
    return result


def evaluate(raw, model, ranks, proof):
    need(
        encode(fit(raw["left"], ranks, proof)) == encode(model)
        and set(raw) == set(PHASES),
        "foreign calibration",
    )
    rows = {s: measurements(raw[s], s, ranks, proof) for s in PHASES}
    all_rows = [t for subset in rows.values() for t in subset]
    summary = {s: score(items, model) for s, items in rows.items()}
    by_n = {
        str(n): score([t for t in all_rows if t["n"] == n], model)
        for n in (110, 52, 298)
    }
    held = [*rows["right"], *rows["blind"]]
    return {
        "series": rows,
        "summary": summary,
        "by_n": by_n,
        "held": score(held, model),
        "predictor_better": {
            a: all(summary[s][a]["beats_both"] for s in ("right", "blind"))
            for a in ARMS
        },
        "comparisons": len(all_rows),
        "computed_values": sum(t["n"] * 8 * 512 * 6 for t in all_rows),
        "offline_only": True,
        "qualifies": False,
        "training_labels": 0,
    }


def reasons(series):
    """Post-hoc descriptive breakdown. Never changes the frozen strict criterion."""
    need(set(series) == set(PHASES), "missing phase")
    held = [*series["right"], *series["blind"]]
    result = {}
    for n in (110, 52, 298):
        group = [t for t in held if t["n"] == n and t["arm"] == "B"]
        need(len(group) == 24, "missing held measurements")
        counts = {
            "strict": 0,
            "spread_or_cpu": 0,
            "outer_regression_with_cpu": 0,
            "outer_regression_ambiguous": 0,
            "outer_regression_despite_cpu": 0,
        }
        for t in group:
            a, b, c = t["parallel_ns"]
            slots = [i for i, v in enumerate((a, c)) if b >= v]
            gaps = [t["checks"]["deltas"]["aligned"][i] for i in slots]
            if not slots:
                category = "strict" if t["strict"] else "spread_or_cpu"
            elif any(g is not None and g[0] > 0 for g in gaps):
                category = "outer_regression_with_cpu"
            elif all(g is not None and g[1] < 0 for g in gaps):
                category = "outer_regression_despite_cpu"
            else:
                category = "outer_regression_ambiguous"
            counts[category] += 1
        windows = [F(t["ratio"]) for t in group]
        result[str(n)] = {
            "reasons": counts,
            "median_ratio": float(median(windows)),
            "median_ns": [
                median(v) for v in zip(*(t["parallel_ns"] for t in group), strict=True)
            ],
            "sum_ns": [
                sum(v) for v in zip(*(t["parallel_ns"] for t in group), strict=True)
            ],
            "range": [float(min(windows)), float(max(windows))],
            "passed_a": sum(t["parallel_ns"][1] < t["parallel_ns"][0] for t in group),
            "passed_aa": sum(t["parallel_ns"][1] < t["parallel_ns"][2] for t in group),
            "per_order": [
                sum(t["strict"] and t["order"] == order for t in group)
                for order in (0, 1)
            ],
        }
    return result
