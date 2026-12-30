"""Whole-engine labels, operator counterfactuals and strict failure attribution."""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_deadline_pressure as pressure
from . import dream_equal428_study as transfer
from . import dream_joint_tail_risk as failure
from .dream_match import need

audit = transfer.audit
prior = audit.prior
same = audit.same
STATS = prior.paired.METRICS
VIEWS = {
    "all": tuple(range(16)),
    "55": (0, 6, 14),
    "26": (1,),
    "55_26": (2, 11),
    "novel": (3, 4, 12, 13),
    "149": (5,),
    "distinct": (7,),
    "four": (8,),
    "eight": (9,),
    "sixteen": (10,),
    "novel16": (15,),
}


def _layer(record, metrics):
    """The union of the two workers can be charged only once per call."""
    trial = record["trial"]
    wave = trial["wave"]
    start, stop = wave["run"]
    calls = wave["calls"]
    e = metrics["first_layer"]
    totals = 0
    workers = 0
    cursor = start
    spans = []
    for j, item in enumerate(trial["dense"]):
        ledger = item["ledger"]
        pair = [ledger[0], ledger[4]]
        a, b = audit.live.interval(pair, 3)
        cost = sum(x[5] - x[4] for x in pair)
        left, right = calls[j]["window"][:2]
        need(cursor <= left <= a < b <= right <= stop, "nonsequential projection")
        spans.append((a, b))
        cursor = right
        totals += b - a
        workers += cost
        if e:
            same(
                [a, b, b - a, cost],
                [e[j][k] for k in ("left", "right", "elapsed_ns", "cpu_ns")],
            )
    decode = calls[-1]["window"]
    need(
        cursor <= max(wave["first"]) <= decode[0] < decode[1] <= min(wave["finish"]),
        "out-of-order completion",
    )
    eligible = [(a, b) for j, (a, b) in enumerate(spans) if e and e[j]["path"] == 1]
    direct = sum(b - a for a, b in eligible)
    cpu = sum(z["cpu_ns"] for z in e if z["path"] == 1)
    first = []
    for time in wave["first"]:
        need(
            start < time < stop and not any(a < time < b for a, b in spans),
            "incomplete first token",
        )
        first.append(sum(b - a for a, b in eligible if b <= time))
    need(
        0
        <= direct
        <= totals
        <= metrics["clocks"].get("dense", 0)
        < metrics["ns"]["prefill"]
        and max(first) == direct
        and 0 <= cpu <= workers <= metrics["clocks"].get("dense_thread", 0)
        and record["span"][1] - record["span"][0] == metrics["instrumented_ns"],
        "double attribution",
    )
    return {
        "span_ns": totals,
        "cpu_ns": workers,
        "operated_ns": direct,
        "operated_cpu_ns": cpu,
        "first_ns": first,
        "actual": len(eligible),
        "total": len(spans),
        "rows_removed": sum(k["width"] - k["unique"] for k in e if k["path"] == 1),
        "tiles_removed": sum(k["before"] - k["tiles"] for k in e if k["path"] == 1),
    }


def _floors(values, entry, failed):
    scope = {
        "by_first_ns": entry["first_ns"],
        "remaining_prefill_ns": entry["operated_ns"],
        "decode_ns": 0,
    }

    def blockers(loss):
        return pressure.deficits(values, scope, loss, 0)

    same(blockers(0), sorted(failed))
    floor = pressure.crossing(blockers)
    untouched = blockers(pressure.UNIT)
    need((floor is None) == bool(untouched), "inconsistent floor")
    cpu = values["cpu"]
    outside = values["instrumented_ns"]
    return {
        "full_removal_blockers": untouched,
        "required_ppm": floor,
        "cpu_unreachable": cpu[1] - entry["operated_cpu_ns"] >= min(cpu[::2]),
        "outer_unreachable": outside[1] - entry["operated_ns"] >= min(outside[::2]),
        "no_execution": entry["actual"] == 0,
    }


def compare(i, cycle, position, base, direction, samples):
    same([m for m, _, _ in samples], [base, "bundle", base])
    outputs = 2 * len(audit.CASES[i])
    rows = [v for _, v, _ in samples]
    exposed = [v for _, _, v in samples]
    collect = [
        prior.previous.metrics(x | {"projections": 0})
        | {"instrumented_ns": x["instrumented_ns"]}
        for x in rows
    ]
    same([sorted(t) for t in collect], [sorted(collect[0])] * 3)
    values = {k: [t[k] for t in collect] for k in sorted(collect[0])}
    need(min(v for k in values for v in values[k]) > 0, "invalid clock")
    slots = [
        f"{label}{seq}" for seq in range(outputs // 2) for label in ("first", "finish")
    ]
    fields = [*STATS, *slots]
    lost = [k for k in fields if values[k][1] >= min(values[k][::2])]
    extra = [
        k for k in ("cpu", "instrumented_ns") if values[k][1] >= min(values[k][::2])
    ]
    if not exposed[1]["actual"]:
        extra.append("no_work_removed")
    savings = {k: 1 - y / min(x, z) for k, (x, y, z) in values.items()}
    savings["min_slot"] = min(savings[k] for k in slots)
    ordered = [{k: 1 - v[1] / v[j] for k, v in values.items()} for j in (0, 2)]
    parts = [prior.partition(row) for row in rows]
    layers = [v["span_ns"] for v in exposed]
    for v, z in zip(parts, layers, strict=True):
        v["dense"] -= z
        v["initial"] = z
        need(min(v.values()) >= 0, "double count")
    for j in (0, 1, 2):
        same(sum(parts[j].values()), values["wall"][j])
    if base in ("both", "sham"):
        need(min(layers) > 0, "absent reference")
        savings["initial"] = 1 - layers[1] / min(layers[::2])
    return {
        "case": i,
        "cycle": cycle,
        "slot": position,
        "control": base,
        "direction": direction,
        "elapsed": values,
        "outputs": outputs,
        "output_tps": [outputs * 1e9 / v for v in values["wall"]],
        "saving": savings,
        "vs_controls": ordered,
        "spread": {k: abs(x - z) / min(x, z) for k, (x, y, z) in values.items()},
        "violations": lost,
        "additional_vetoes": extra,
        "loss_positions": {k: failure.classify(values[k]) for k in lost},
        "performance": not lost,
        "accepted": not lost and not extra,
        "partitions": parts,
        "eligibility": exposed,
        "floor": _floors(values, exposed[1], lost),
    }


def gather(raw, waves):
    paths = iter(waves)
    trials = []
    for index in range(transfer.COUNT):
        doc = transfer.unpack(raw[f"wave428-timed-{index}.z"])
        block, part = divmod(index, 6)
        cycle, half = divmod(block, 2)
        for group, i in zip(doc["panels"], audit.PARTS[part], strict=True):
            for j in range(3):
                sample = []
                for pos in range(6):
                    record = group["records"][6 * j + pos]
                    a, b, c, d, mode, metrics = next(paths)
                    same(
                        [a, b, c, d, mode],
                        [i, cycle, j + half * 3, pos, record["trial"]["arm"]],
                    )
                    sample.append((mode, metrics, _layer(record, metrics)))
                ref = sample[0][0]
                trials.append(compare(i, cycle, c, ref, 0, sample[:3]))
                trials.append(
                    compare(i, cycle, c, ref, 1, [sample[4], sample[3], sample[5]])
                )
    need(next(paths, None) is None and len(trials) == 576, "partial balance")
    expected = {
        (i, k, control, d)
        for i in range(16)
        for k in range(3)
        for control in audit.CONTROLS
        for d in (0, 1)
    }
    need(
        {(t["case"], t["cycle"], t["control"], t["direction"]) for t in trials}
        == expected,
        "lost treatment",
    )
    return trials


def _view(rows):
    need(rows and len(rows) % 6 == 0, "missing group")
    labels = [*STATS, "min_slot", "cpu", "instrumented_ns"]
    if "initial" in rows[0]["saving"]:
        labels += ["initial"]
    passed = sum(v["performance"] for v in rows)
    accepted = sum(v["accepted"] for v in rows)
    return {
        "n": len(rows),
        "strict_time": passed,
        "strict_all": accepted,
        "both_orders_time": sum(
            a["performance"] and b["performance"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ),
        "both_orders_all": sum(
            a["accepted"] and b["accepted"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ),
        "metric_wins": {k: sum(v["saving"][k] > 0 for v in rows) for k in labels},
        "median": {k: median(v["saving"][k] for v in rows) for k in labels},
        "worst": {k: min(v["saving"][k] for v in rows) for k in labels},
        "median_wall_ms": [
            median(r["elapsed"]["wall"][k] for r in rows) / 1e6 for k in range(3)
        ],
        "median_first_ms": [
            median(r["elapsed"]["first"][k] for r in rows) / 1e6 for k in range(3)
        ],
        "median_tps": [median(r["output_tps"][k] for r in rows) for k in range(3)],
        "all_wall_tps": [
            sum(r["outputs"] for r in rows)
            * 1e9
            / sum(r["elapsed"]["wall"][k] for r in rows)
            for k in range(3)
        ],
        "losses": dict(Counter(k for v in rows for k in v["violations"])),
        "additional": dict(Counter(k for v in rows for k in v["additional_vetoes"])),
        "unchanged_other_work": {
            "time_still_fails": sum(
                bool(v["floor"]["full_removal_blockers"]) for v in rows
            ),
            "cpu_still_fails": sum(v["floor"]["cpu_unreachable"] for v in rows),
            "outer_still_fails": sum(v["floor"]["outer_unreachable"] for v in rows),
            "no_execution": sum(v["floor"]["no_execution"] for v in rows),
        },
    }


def score(raw):
    gate, cells, bill = transfer.replay(raw, timed=True)
    records = gather(raw, cells)
    views = {
        group: {
            base: _view(
                [x for x in records if x["case"] in cases and x["control"] == base]
            )
            for base in audit.CONTROLS
        }
        for group, cases in VIEWS.items()
    }
    for value in views["all"].values():
        same(value["n"], 96)
    forecast = transfer.load(raw, "forecast428")
    actual = views["55"]["both"]["median"]["wall"]
    report = {
        "scope": "cpu_cold_four_blocks_from_token_ids",
        "plan": transfer.PLAN,
        "verified": gate["answers"],
        "records": sha(encode(records)),
        "timed_waves": len(cells),
        "pairs": len(records),
        "views": views,
        "resources": bill,
        "forecast": {
            **forecast,
            "measured": actual,
            "error": actual - forecast["predicted"],
        },
        "research_passed": all(x["accepted"] for x in records),
        "wall_ns": sum(v["elapsed"]["wall"][j] for v in records for j in range(3)),
        "outputs": sum(v["outputs"] * 3 for v in records),
        "adopt": False,
        "production_updates": 0,
        "g2": False,
        "hardware_transfer": False,
        "usd": 0,
    }
    return report, records
