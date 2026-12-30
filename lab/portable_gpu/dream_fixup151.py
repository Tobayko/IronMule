"""Reconcile source-level Stream-K partitions with recorded dense launch triples.

A grid is not a tensor identity. Keep all compatible shapes in a bucket.
Wall times below are costs of the full archived kernels only.
"""

import json
from collections import Counter, defaultdict
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_coverage134 as cov
from . import dream_fixup149 as f
from .dream_match import need

CONVERTER = "void quantize_mmq_q8_1<(mmq_q8_1_ds_layout)0, false>("
COUNTS = ("calls", "convert_ns", "matrix_ns", "fix_ns")


def key(grid, j, fallback, padding):
    return f"{grid}/{j}/{int(fallback)}/{padding}"


def replay(native):
    """Match the exact reducer, destination tile and ordered sources for each x."""
    expected = bytearray()
    shapes = {}
    controls = []
    for args in f.schedules():
        n, k, m, j, grid = args
        row = f.ownership(*args)
        expected.extend((" ".join(map(str, args)) + "\n").encode())
        for sink, tile, sources in row.pop("routes"):
            expected.extend(
                (" ".join(map(str, [sink, tile, *sources])) + "\n").encode()
            )
        expected.extend(
            (f"-1 {row['read_elements']} {row['written_elements']}\n").encode()
        )
        if n not in f.cost.WIDTHS or (k, m) not in f.cases():
            controls.append({"args": list(args), **row})
            continue
        count = f.cases()[k, m]
        tag = key(grid, j, m % 128 != 0, (k + 511) // 512)
        dest = shapes.setdefault(str(n), {})
        dest[f"{k}x{m}"] = {"tag": tag, "count": count, **row}
    need(native == expected, "incorrect consumer routes or element counts")
    need(
        len(controls) == 6
        and [r["split"] for r in controls[:2]] == [0, 0]
        and all(r["split"] > 0 for r in controls[2:]),
        "missing branch control",
    )
    budgets = {}
    for n, rows in shapes.items():
        total = Counter()
        tags = Counter()
        need(len(rows) == 6, "missing projection")
        for name, r in rows.items():
            tags[r["tag"]] += r["count"]
            for field, value in r.items():
                if field not in ("tag", "count"):
                    total[field] += value * r["count"]
            total["empty"] += r["count"] * int(r["split"] == 0)
            total["possible_outputs"] += int(n) * r["count"] * int(name.split("x")[1])
        need(
            tags.total() == 307
            and total["writing"] <= total["reducing"] <= total["ctas"]
            and total["written_elements"] <= total["possible_outputs"]
            and total["contributing_elements"] <= total["read_elements"],
            "invalid footprint",
        )
        budgets[n] = {"predicted": dict(tags), "work": dict(total), "shapes": rows}
    return {"by_width": budgets, "synthetic": controls, "witness": sha(native)}


def triples(batch, symbols, prior, expected):
    prev = f.cost.account(batch, symbols)
    n = prev["width"]
    events = batch["events"]
    costs = defaultdict(Counter)
    for i, (_, duration, idx) in enumerate(events):
        name, grid, _ = symbols[idx]
        if not name.startswith("void mul_mat_q<(ggml_type)8,"):
            continue
        need(i > 0 and i + 1 < len(events), "incomplete dense triple")
        match = f.cost.SYMBOL.match(name)
        need(match and match[5] == ", false, false", "unverified fusion")
        conv, launch, block = symbols[events[i - 1][2]]
        need(
            conv.startswith(CONVERTER)
            and block == [128, 1, 1]
            and launch == [n, launch[1], 1]
            and type(launch[1]) is int,
            "foreign converter",
        )
        tag = key(grid[0], int(match[3]), match[4] == "true", launch[1])
        costs[tag].update(
            calls=1,
            convert_ns=events[i - 1][1],
            matrix_ns=duration,
            fix_ns=events[i + 1][1],
        )
    need({k: v["calls"] for k, v in costs.items()} == expected, "shape census")
    need(
        prior["prompt"] == n
        and prev["span"] == sum(prior["ns"].values())
        and prev["clocks"]["dense"]
        == prior["ns"]["q8"]
        == sum(v["matrix_ns"] for v in costs.values())
        and prev["clocks"]["fixup"]
        == prior["ns"]["fix8"]
        == sum(v["fix_ns"] for v in costs.values())
        and sum(v["convert_ns"] for v in costs.values()) <= prev["clocks"]["convert"],
        "clock reconciliation",
    )
    return {
        "width": n,
        "span_ns": prev["span"],
        "times": {k: dict(v) for k, v in costs.items()},
    }


def summarize(rows, geometry):
    totals = Counter()
    groups = defaultdict(Counter)
    for row in rows:
        totals.update({"span_ns": row["span_ns"]})
        for tag, counts in row["times"].items():
            need(
                set(counts) == set(COUNTS)
                and all(type(v) is int and v > 0 for v in counts.values()),
                "invalid costs",
            )
            groups[tag].update(counts)
            totals.update(counts)
    need(
        rows
        and totals["calls"] == 307 * len(rows)
        and sum(totals[k] for k in COUNTS[1:]) <= totals["span_ns"],
        "double count",
    )
    return {
        "windows": len(rows),
        "recorded": dict(totals),
        "classes": {
            key: {
                "compatible": [
                    name for name, r in geometry["shapes"].items() if r["tag"] == key
                ],
                **counts,
            }
            for key, counts in groups.items()
        },
    }


def reduce_rows(rows, geometry):
    need(
        Counter(r["width"] for r in rows) == f.cost.WIDTHS
        and len({(r["label"], r["marker"]) for r in rows}) == len(rows),
        "unbalanced windows",
    )
    report = {}
    for n, plan in geometry["by_width"].items():
        selected = [r for r in rows if r["width"] == int(n)]
        need(
            all(
                {k: v["calls"] for k, v in r["times"].items()} == plan["predicted"]
                for r in selected
            ),
            "grid drift",
        )
        report[n] = summarize(selected, plan)
    pair = [r for r in rows if r["width"] == 110]
    seeds = {
        str(s): summarize(
            [r for r in pair if r["label"].startswith(f"{s}-")],
            geometry["by_width"]["110"],
        )
        for s in f.cost.prior.SEEDS
    }
    need(all(r["windows"] == 6 for r in seeds.values()), "missing seed")
    return {"widths": report, "pair_by_seed": seeds}


def audit(raw, reference, prior, geometry):
    need(sha(raw) == cov.PROFILE == prior["profile"], "unknown archive")
    waves = cov.routes._reference(reference)["waves"]
    check = {(r["label"], r["marker"]): r for r in prior["rows"]}
    need(len(check) == len(prior["rows"]) == 152, "incomplete comparison")
    rows = []
    with ZipFile(BytesIO(raw)) as z:
        for label, ref in sorted(waves.items()):
            data = json.loads(z.read(label + ".json"))
            for ordinal, (shape, batch) in enumerate(
                zip(cov.trace.calls(ref), data["batches"], strict=True)
            ):
                prev = check.pop((label, ordinal))
                need(all(batch[k] == v for k, v in shape.items()), "changed input")
                if batch["decode"]:
                    continue
                plan = geometry["by_width"][str(batch["prompt"])]
                row = triples(batch, data["symbols"], prev, plan["predicted"])
                rows.append({"label": label, "marker": ordinal, **row})
    need(not check, "missing marker")
    return {
        "rows": rows,
        **reduce_rows(rows, geometry),
        "geometry": geometry,
        "profile": sha(raw),
        "reference": sha(reference),
        "previous": sha(encode(prior)),
        "attribution": "conditional_on_stock_graph_and_adjacency",
        "device_counters": False,
        "service_transfer": None,
        "gain": None,
        "next": "pause",
        "training_labels": 0,
        **f.cost.prior.device.parent.p.plan.DENY,
    }


def proportionality(rows, geometry):
    """Retrospective checks. Never pass these predictions to a service gate."""
    from fractions import Fraction

    seeds = sorted(str(s) for s in f.cost.prior.SEEDS)
    need(len(seeds) == 2, "missing comparison seed")
    results = {}
    for train, test in (seeds, seeds[::-1]):
        source = [
            r for r in rows if r["label"].startswith(train + "-") and r["width"] != 110
        ]
        target = [
            r for r in rows if r["label"].startswith(test + "-") and r["width"] == 110
        ]
        need(len(source) == 32 and len(target) == 6, "prediction coverage")
        scores = {}
        for feature in ("calls", "read_elements"):

            def units(r, feature=feature):
                if feature == "calls":
                    return sum(v["calls"] for v in r["times"].values())
                return geometry["by_width"][str(r["width"])]["work"][feature]

            def ns(r):
                return sum(v["fix_ns"] for v in r["times"].values())

            rate = Fraction(sum(map(ns, source)), sum(map(units, source)))
            calibration = [Fraction(ns(r), units(r)) for r in source]
            observed = [Fraction(ns(r), units(r)) for r in target]
            residual = [rate * units(r) - ns(r) for r in target]
            scores[feature] = {
                "prediction_ns": round(rate * sum(map(units, target))),
                "actual_ns": sum(map(ns, target)),
                "signed_error_ns": round(sum(residual)),
                "absolute_error_ns": [round(abs(t)) for t in residual],
                "disjoint": max(observed) < min(calibration)
                or min(observed) > max(calibration),
            }
        results[test] = {"calibration_seed": train, "costs": scores}
    return results
