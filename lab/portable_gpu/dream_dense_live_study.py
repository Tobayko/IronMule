"""Evaluate a frozen cold-engine crossover without dropping a single control."""

from collections import defaultdict
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_dense_live_archive as archive
from . import dream_serving331 as paired
from .dream_match import need

live = archive.live
same = archive.same

VIEWS = {
    "all": tuple(range(16)),
    "55": (0, 6, 14),
    "26": (1,),
    "55_26": (2, 11),
    "149": (5,),
    "four": (8,),
    "eight": (9,),
    "sixteen": (10,),
    "novel16": (15,),
    "original_family": (0, 1, 2, 5, 8, 9, 10, 11),
    "fresh_language": (3, 4, 6, 7, 12, 13, 14, 15),
    "new_lengths": (3, 4, 7, 12, 13, 15),
}


def metrics(item):
    n = item["n"]
    ns = item["ns"]
    data = {
        **ns,
        "cpu": item["cpu"],
        "outer": item["outer"],
        "decode": item["decode"],
        "checks": item["checks"],
    }
    for name, prefix in (("ttft", "first"), ("latency", "finish")):
        values = [ns[prefix + str(j)] for j in range(n)]
        data[name + "_p95"] = paired.quantile(values)
        data[name + "_median"] = median(values)
        need(data[prefix] == max(values), "maximum mismatch")
    if item["projections"]:
        dense = item["clocks"]["dense"]
        data["dense"] = dense
        data["other"] = ns["wall"] - dense
        data["prefill_other"] = ns["prefill"] - dense
        data["thread"] = item["clocks"]["thread"]
    return data


def comparison(i, cycle, control, direction, rows, prediction):
    n = len(live.CASES[i])
    need(len(rows) == 3 and all(x["n"] == n for x in rows), "unmatched set")
    b = rows[1]
    counts = [r["projections"] for r in rows]
    amount = 4 * (len(live.check.layout(live.CASES[i])[1]) - 1)
    same(counts, [amount] * 3 if control == "shadow" else [0, amount, 0])
    columns = [metrics(v) for v in rows]
    same(sorted(columns[0]), sorted(columns[2]))
    values = {k: [col[k] for col in columns] for k in sorted(columns[0])}
    need(
        all(value > 0 for row in values.values() for value in row), "non-positive time"
    )
    savings = {k: 1 - y / min(x, z) for k, (x, y, z) in values.items()}
    ordered = [{k: 1 - v[1] / v[j] for k, v in values.items()} for j in (0, 2)]
    spread = {k: abs(x - z) / min(x, z) for k, (x, _, z) in values.items()}
    slots = [f"{label}{seq}" for seq in range(n) for label in ("first", "finish")]
    misses = [k for k in (*paired.METRICS, *slots) if savings[k] <= 0]
    savings["min_slot"] = min(savings[k] for k in slots)
    result = {
        "case": i,
        "cycle": cycle,
        "control": control,
        "direction": direction,
        "elapsed": values,
        "vs_controls": ordered,
        "saving": savings,
        "spread": spread,
        "outputs": 2 * n,
        "output_tps": [2_000_000_000 * n / v for v in values["wall"]],
        "violations": misses,
        "candidate_clock": b["clocks"],
        "forecast_error": savings["wall"] - prediction
        if control == "off" and i in VIEWS["55"]
        else None,
    }
    if control == "shadow":
        # Always subtract the same observed control when decomposing. Do not
        # pretend that the fastest controls of two distinct components add.
        j = 0 if values["wall"][0] <= values["wall"][2] else 2
        differences = {
            k: values[k][j] - values[k][1]
            for k in (
                "wall",
                "dense",
                "other",
                "prefill_other",
                "decode",
                "checks",
                "outer",
            )
        }
        need(
            differences["wall"] == differences["dense"] + differences["other"]
            and differences["other"]
            == sum(
                differences[k] for k in ("prefill_other", "decode", "checks", "outer")
            ),
            "missing time",
        )
        result["delta_ns"] = differences
        result["baseline_index"] = j
        result["clocks"] = [v["clocks"] for v in rows]
    return result


def gather(waves, prediction):
    out = []
    for panel in waves:
        case = panel["case"]
        cycle = panel["cycle"]
        schedule = live.schedule("timed", case, cycle)
        rows = panel["records"]
        for pos in (0, 6):
            control = "off" if schedule[pos] == -2 else "shadow"
            for direction, order in enumerate(((0, 1, 2), (4, 3, 5))):
                records = [rows[pos + k] for k in order]
                out.append(
                    comparison(case, cycle, control, direction, records, prediction)
                )
    keys = {(v["case"], v["cycle"], v["control"], v["direction"]) for v in out}
    need(len(out) == len(keys) == 192, "missing comparison")
    return out


def aggregate(records):
    pairs = defaultdict(list)
    by_case = defaultdict(list)
    misses = defaultdict(int)
    for r in records:
        ok = not r["violations"]
        pairs[r["case"], r["cycle"]].append(ok)
        by_case[r["case"]].append(ok)
        for k in r["violations"]:
            misses[k] += 1
    need(
        all(len(v) == 2 for v in pairs.values())
        and all(len(v) == 6 for v in by_case.values()),
        "unpaired cycles",
    )
    fields = [*paired.METRICS, "min_slot", "cpu", "decode", "checks", "outer"]
    if "delta_ns" in records[0]:
        fields.extend(("dense", "other", "prefill_other", "thread"))
    dist = paired.dist
    observed = {k: dist([r["saving"][k] for r in records]) for k in fields}
    times = {
        k: [median(r["elapsed"][k][j] for r in records) for j in range(3)]
        for k in fields
        if k != "min_slot"
    }
    return {
        "n": len(records),
        "passed": sum(not r["violations"] for r in records),
        "passed_by_order": [
            sum(not r["violations"] for r in records if r["direction"] == k)
            for k in (0, 1)
        ],
        "pairs": sum(all(v) for v in pairs.values()),
        "cases": sum(all(v) for v in by_case.values()),
        "median_ns": times,
        "savings": observed,
        "misses": dict(misses),
        "conservative_wall_tps_gain": dist(
            [r["output_tps"][1] / max(r["output_tps"][::2]) - 1 for r in records]
        ),
        "median_tps": [median(r["output_tps"][j] for r in records) for j in range(3)],
        "median_control_spread": {
            k: median(r["spread"][k] for r in records) for k in paired.METRICS
        },
        "wall_faster": sum(r["saving"]["wall"] > 0 for r in records),
        "first_faster": sum(r["saving"]["first"] > 0 for r in records),
        "above_spread": sum(r["saving"]["wall"] > r["spread"]["wall"] for r in records),
        "total_delta_ns": {
            k: sum(r["delta_ns"][k] for r in records)
            for k in records[0].get("delta_ns", {})
        },
    }


def score(raw):
    q, values, usage = archive.evidence(raw, True)
    plan = archive.load(raw, "plan345")
    rows = gather(values, plan["prediction"])
    views = {
        group: {
            name: aggregate(
                [v for v in rows if v["control"] == name and v["case"] in cases]
            )
            for name in ("off", "shadow")
        }
        for group, cases in VIEWS.items()
    }
    full = views["all"]
    need(full["off"]["n"] == full["shadow"]["n"] == 96, "partial crossover")
    actual = views["55"]["off"]["savings"]["wall"]["median"]
    count = sum(v["outputs"] * 3 for v in rows)
    need(
        count == 3 * 12 * 2 * 68 and len(rows) * 3 == plan["service_windows"],
        "dropped tokens",
    )
    usage.update(
        service_windows=len(rows) * 3,
        output_tokens=count,
        checked_logits=count * 248320,
        measured_wall_ns=sum(sum(r["elapsed"]["wall"]) for r in rows),
        measured_cpu_ns=sum(sum(r["elapsed"]["cpu"]) for r in rows),
        candidate_projections=sum(
            4 * (len(live.check.layout(live.CASES[r["case"]])[1]) - 1) for r in rows
        ),
    )
    return {
        "protocol": archive.PLAN,
        "preflight": q,
        "resource": usage,
        "views": views,
        "series": sha(encode(rows)),
        "primary_55_expected": plan["prediction"],
        "primary_55_actual": actual,
        "error": actual - plan["prediction"],
        "passes_four_blocks": all(v["passed"] == v["n"] for v in full.values()),
        "claim": "isolated_four_blocks_cold_ggml_cpu",
        "conditional_search_only": True,
        "production_update": False,
        "gpu_transfer": None,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, rows
