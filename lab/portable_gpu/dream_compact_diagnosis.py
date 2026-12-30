"""Trace both orders, explain losses cautiously and check counterexperiments.

Only the independently replayed speed gate can nominate a program. All
comparisons here are descriptive, including those on failed programs.
"""

from collections import Counter
from itertools import product
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.trial_attribution import CATEGORIES, Lane, comparison

from . import dream_colpair_work as budget
from . import dream_compact_archive as arch
from . import dream_compact_study as study
from .dream_match import need

audit = arch.audit
same = arch.same
ORDER = ((0, 1, 2), (4, 3, 5))
SPLITS = {455: tuple(range(8)), 457: tuple(range(8, 16))}


def _comparison(calls, times, n, arm, kind):
    receipts = []
    cpu_windows = []
    spans = []
    for row, a in zip(calls, (0, arm, 0), strict=True):
        x, y, u, v = row[:4]
        body = audit.workers(row[4:], x, y, n, a, kind)
        receipts.append([*body, y - x, v - u])
        lanes = tuple(Lane(*r[:6]) for r in row[4:])
        spans.append((x, y, lanes))
        release = max(t.arrived for t in lanes)
        cpu_windows.append(
            tuple(
                budget.cost.Window(
                    release, t.prepared, t.end, y, t.cpu_before, t.cpu_after
                )
                for t in lanes
            )
        )
    same(study.prior.triple(receipts), times)
    split = comparison(*spans)
    work = budget.interval(times["elapsed"], cpu_windows)
    same(
        [work["basis"], work["delta_ns"]],
        [split["control"], split["measured_delta_ns"]],
    )
    if work["category"] == "inconsistent_clocks":
        same(split["body_charge_delta_bounds_ns"], None)
    else:
        same(
            [work["work_2ns"], work["delta_work_2ns"]],
            [split["body_charge_bounds_ns"], split["body_charge_delta_bounds_ns"]],
        )
    return {"clock": split, "bounds": work, "performance": times}


def samples(raw, version):
    need(type(version) is int and version in SPLITS, "invalid sample split")
    panels = {}
    for chunk in arch.RANGES[version]:
        data = audit.unpack(raw[f"wave{version}-timed-{chunk}.z"])
        same([data["index"], data["stage"]], [chunk, "timed"])
        same([x["case"] for x in data["panels"]], audit.SPLIT[chunk])
        for x in data["panels"]:
            panels[x["case"]] = x["probes"]
    same(sorted(panels), SPLITS[version])
    table = {}
    series = audit.unpack(raw[f"series{version}.z"])
    need(len(series) == 448, "wrong layer count")
    for record in series:
        i, k, j, a, slot = (
            record[key] for key in ("case", "kind", "layer", "program", "slot")
        )
        n = audit.WIDTHS[i]
        order = audit.schedule("timed", i, k, j)
        same([n, order[slot * 6 + 1]], [record["width"], a])
        timed = panels[i][k][j]["records"]
        same([x[4][6] for x in timed], order)
        segment = timed[slot * 6 : slot * 6 + 6]
        for d, indices in enumerate(ORDER):
            key = i, k, j, a, d
            need(key not in table, "duplicate crossover")
            table[key] = _comparison(
                [segment[x] for x in indices], record["directions"][d], n, a, k
            )
    expected = {
        (i, k, j, a, d)
        for k, (_, _, count) in enumerate(audit.SHAPES)
        for i, j, a, d in product(SPLITS[version], range(count), study.ARMS, range(2))
    }
    need(set(table) == expected, "missing evidence")
    return table


def _summarize(rows):
    left = [x["clock"] for x in rows]
    metrics = [x["performance"] for x in rows]
    lost = [x for x in left if x["measured_delta_ns"] >= 0]
    bins = Counter(x["bounds"]["category"] for x in rows)
    need(len(rows) - len(lost) == sum(x["won"] for x in metrics), "wrong nomination")
    wall = {key: sum(x["candidate"]["wall"][key] for x in left) for key in CATEGORIES}
    measured = sum(x["candidate"]["measured_ns"] for x in left)
    same(sum(wall.values()), measured)
    return {
        "n": len(rows),
        "vetoes": len(lost),
        "worker_bounds": dict(bins),
        "slower_than_both": sum(
            t["elapsed"][1] >= max(t["elapsed"][0::2]) for t in metrics
        ),
        "within_control_spread": sum(
            abs(x["measured_delta_ns"]) <= abs(t["elapsed"][0] - t["elapsed"][2])
            for x, t in zip(left, metrics, strict=True)
        ),
        "lost_with_less_thread_cpu": sum(x["charged_delta_ns"] < 0 for x in lost),
        "setup_alone_insufficient_fixed_starts": sum(
            x["setup_alone_insufficient_fixed_starts"] for x in lost
        ),
        "saved": median(x["saved"] for x in metrics),
        "saved_cpu": median(x["worker_saved"] for x in metrics),
        "wall": wall,
        "measured_ns": measured,
        "outer_ns": [sum(x["candidate"]["outer_ns"][i] for x in left) for i in (0, 1)],
        "acquisition_ns": sum(x["candidate"]["acquisition_ns"] for x in left),
        "charged_ns": sum(x["candidate"]["charged_ns"] for x in left),
        "candidate_delta_by_phase": {
            key: sum(x["wall_delta_ns"][key] for x in left) for key in CATEGORIES
        },
        "free_preparation_fixed_start_saving_ns": sum(
            x["candidate"]["free_preparation_fixed_start_saving_ns"] for x in left
        ),
    }


def _comparison_sign(left, right):
    """Require a gain over every bracketing control choice and in raw ns."""
    a, b, c = left["performance"]["elapsed"]
    u, v, w = right["performance"]["elapsed"]
    better = v < b and v * max(a, c) < b * min(u, w)
    worse = v > b and v * min(a, c) > b * max(u, w)
    return int(better) - int(worse)


def edges(rows, shape, cases):
    """Remove/add one change, matching all other factors within each block."""
    count = audit.SHAPES[shape][2]
    graph = {}
    for factor, bit in zip(
        ("stage_weights", "cache_offset", "wide"), (4, 2, 1), strict=True
    ):
        matched = []
        for a in study.ARMS:
            if (a - 1) & bit:
                continue
            b = a + bit
            variant = audit.PROGRAMS[a - 1] | {factor: True}
            same(variant, audit.PROGRAMS[b - 1])
            signs = []
            wall = []
            worker = []
            for i, j in product(cases, range(count)):
                signs_here = []
                for order in range(2):
                    x = rows[i, shape, j, a, order]
                    y = rows[i, shape, j, b, order]
                    signs_here.append(_comparison_sign(x, y))
                    wall.append(y["performance"]["saved"] - x["performance"]["saved"])
                    worker.append(
                        y["performance"]["worker_saved"]
                        - x["performance"]["worker_saved"]
                    )
                signs.append(signs_here[0] if signs_here[0] == signs_here[1] else 0)
            matched.append(
                {
                    "from": a,
                    "to": b,
                    "both_better": signs.count(1),
                    "both_worse": signs.count(-1),
                    "unclear": signs.count(0),
                    "median_saved_delta": median(wall),
                    "median_worker_saved_delta": median(worker),
                }
            )
        graph[factor] = matched
    return graph


def analyze(raw, version, nominees):
    rows = samples(raw, version)
    cases = SPLITS[version]
    summary = arch.load(raw, f"attest{version}")
    by_shape = []
    for k, (_, _, count) in enumerate(audit.SHAPES):
        programs = []
        nominated = nominees[k]
        for a in study.ARMS:
            grouped = {
                i: [rows[i, k, j, a, d] for j, d in product(range(count), range(2))]
                for i in cases
            }
            total = _summarize([v for group in grouped.values() for v in group])
            scores = summary["shapes"][str(k)]["programs"][str(a)]
            checked = scores["all"]
            same(
                [
                    total["n"] - total["vetoes"],
                    total["saved"],
                    total["measured_ns"],
                    total["charged_ns"],
                ],
                [
                    checked["passed"],
                    checked["saved"]["median"],
                    checked["total"][1],
                    checked["cpu"][1],
                ],
            )
            fails = [
                i for i in cases if not study.robust(scores["cases"][str(i)], count)
            ]
            details = [
                {"width": audit.WIDTHS[i], "failed": i in fails, **_summarize(v)}
                for i, v in grouped.items()
            ]
            programs.append(
                {"arm": a, "total": total, "cases": details, "vetoed_cases": fails}
            )
        observations = []
        for (i, shape, j, a, d), v in rows.items():
            if k != shape or a != nominated or v["performance"]["won"]:
                continue
            observations.append(
                {
                    "width": audit.WIDTHS[i],
                    "shape": shape,
                    "layer": j,
                    "program": a,
                    "order": d,
                    "ns": v["performance"]["elapsed"],
                    "cpu": v["performance"]["cpu"],
                    "bounds": v["bounds"],
                    "timeline": v["clock"],
                }
            )
        by_shape.append(
            {
                "programs": programs,
                "nominee": nominated,
                "matched": edges(rows, k, cases),
                "losses": observations,
            }
        )
    return {
        "version": version,
        "shapes": by_shape,
        "row_receipt": sha(encode([[list(k), v] for k, v in sorted(rows.items())])),
        "clocks": 3 * len(rows),
        "orders": len(rows),
        "cause_confirmed": False,
        "adopt": False,
    }
