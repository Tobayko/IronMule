"""A paired arithmetic screen with fixed cold widths and an untouched validation set."""

from collections import defaultdict
from itertools import combinations
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.trial_policy import Trial

from . import dream_dense_study as dense
from . import dream_slab_verify as audit
from .dream_match import need

same = audit.same
ARMS = tuple(range(1, 9))
FLOOR = 0.04


def triple(row):
    measures = dense.row(row)
    for r in row:
        need(
            len(r) == 8
            and all(type(v) is int and v >= 0 for v in r)
            and 0 < r[1] <= r[6]
            and 0 < r[2] <= r[7]
            and 0 < r[3] + r[4] <= r[1],
            "invalid audited intervals",
        )
    return measures | {
        "dual_ns": [v[3] for v in row],
        "single_ns": [v[4] for v in row],
        "overhead_ns": [v[1] - v[3] - v[4] for v in row],
        "carry": [v[5] for v in row],
        "call_ns": [v[6] for v in row],
        "call_cpu_ns": [v[7] for v in row],
    }


def cells(values, forward):
    rows = []
    ids = list(range(8, 16) if forward else range(8))
    need(type(forward) is bool and sorted(values) == ids, "unregistered width set")
    for i in ids:
        audit.panel.vector(values[i], 2)
        for k, (_, _, count) in enumerate(audit.SHAPES):
            audit.panel.vector(values[i][k], count)
            for layer, seq in enumerate(values[i][k]):
                same([v[0] for v in seq], audit.schedule("timed", i, k, layer))
                for slot in range(8):
                    a, b, aa, other, control, second = seq[slot * 6 : slot * 6 + 6]
                    rows.append(
                        {
                            "case": i,
                            "width": audit.WIDTHS[i],
                            "kind": k,
                            "layer": layer,
                            "program": b[0],
                            "slot": slot,
                            "directions": [
                                triple([a, b, aa]),
                                triple([control, other, second]),
                            ],
                        }
                    )
    need(len(rows) == 448, "wrong layer coverage")
    return rows


def contrasts(rows):
    """The sign is always added operation minus its matched absence in saving."""
    groups = defaultdict(dict)
    for row in rows:
        for i, v in enumerate(row["directions"]):
            key = row["case"], row["layer"], i
            a = row["program"]
            need(a not in groups[key], "duplicate matched pair")
            groups[key][a] = v["saved"]
    labels = ("four_pairs", "narrow_activation", "continued")
    effects = {}
    for size in (1, 2, 3):
        for factors in combinations(range(3), size):
            samples = defaultdict(list)
            for (case, _, _), values in groups.items():
                need(tuple(sorted(values)) == ARMS, "missing intervention")

                def contrast_sign(a, factors=factors):
                    return (-1) ** sum(not ((a - 1) & (4 >> j)) for j in factors)

                samples[case].append(
                    sum(contrast_sign(a) * values[a] for a in ARMS) / 2 ** (3 - size)
                )
            medians = [median(samples[i]) for i in sorted(samples)]
            need(len(medians) == 8, "wrong bandwidth panel")
            effects["_and_".join(labels[i] for i in factors)] = {
                "by_case": medians,
                "median": median(medians),
                "positive": sum(v > 0 for v in medians),
            }
    return effects


def summary(samples):
    result = dense.aggregate(samples)
    data = [d for r in samples for d in r["directions"]]
    result.update(
        acquisition_ns=sum(sum(d["call_ns"]) for d in data),
        acquisition_cpu_ns=sum(sum(d["call_cpu_ns"]) for d in data),
        actual_continuations=sum(sum(d["carry"]) for d in data),
        partition={
            k: [sum(d[k][i] for d in data) for i in range(3)]
            for k in ("single_ns", "dual_ns", "overhead_ns")
        },
    )
    same(
        [sum(v[i] for v in result["partition"].values()) for i in range(3)],
        result["total"],
    )
    return result


def robust(summary, count):
    summary_min = summary["saved"]["minimum"]
    saving = summary["saved"]["median"]
    need(
        summary["n"] == 2 * count
        and (summary_min > 0) == (summary["passed"] == 2 * count)
        and summary_min <= saving < 1
        and 0 < sum(summary["total"]) <= summary["acquisition_ns"],
        "invalid acquisition",
    )
    return summary_min > 0 and saving >= FLOOR


def response(scores):
    """Buy all layers of one projection and both crossover directions."""
    table = {}
    for k, (_, _, count) in enumerate(audit.SHAPES):
        for i in scores["cases"]:
            for a in ARMS:
                item = scores["shapes"][str(k)]["programs"][str(a)]["cases"][str(i)]
                table[i, k, a] = Trial(
                    item["saved"]["median"],
                    item["saved"]["minimum"],
                    robust(item, count),
                    item["acquisition_ns"],
                )
    need(
        len(table) == 128
        and sum(t.elapsed for t in table.values()) == scores["acquisition_ns"],
        "incomplete purchases",
    )
    return table


def rank(programs, count):
    """A research nomination needs every layer, both orders and each width."""
    eligible = []
    vetoes = {}
    for a in ARMS:
        item = programs[str(a)]
        vetoes[str(a)] = [
            int(i) for i, g in item["cases"].items() if not robust(g, count)
        ]
        need(
            len(item["cases"]) == 8 and item["all"]["n"] == 16 * count,
            "invalid coverage",
        )
        if not vetoes[str(a)]:
            eligible.append(
                (
                    min(v["saved"]["median"] for v in item["cases"].values()),
                    item["all"]["saved"]["median"],
                    -item["all"]["acquisition_ns"],
                    -a,
                )
            )
    return {"arm": -max(eligible)[-1] if eligible else None, "vetoed_cases": vetoes}


def screen(values, *, forward):
    records = cells(values, forward)
    shapes = {}
    ns = cpu = acquisition = acquisition_cpu = 0
    for k, (depth, m, count) in enumerate(audit.SHAPES):
        rows = [r for r in records if r["kind"] == k]
        arms = {}
        for a in ARMS:
            samples = [r for r in rows if r["program"] == a]
            total = summary(samples)
            arms[str(a)] = {
                "all": total,
                "cases": {
                    str(i): summary([r for r in samples if r["case"] == i])
                    for i in sorted(values)
                },
            }
            ns += sum(total["total"])
            cpu += sum(total["cpu"])
            acquisition += total["acquisition_ns"]
            acquisition_cpu += total["acquisition_cpu_ns"]
            need(
                (total["actual_continuations"] > 0)
                == audit.PROGRAMS[a - 1]["continued"],
                "inconsistent execution",
            )
        shapes[str(k)] = {
            "input": depth * 32,
            "output": m,
            "calls": count,
            "programs": arms,
            "contrasts": contrasts(rows),
            "discovery": None if forward else rank(arms, count),
        }
    need(0 < ns <= acquisition and 0 < cpu <= acquisition_cpu, "incomplete clocks")
    return {
        "cases": sorted(values),
        "shapes": shapes,
        "series": sha(encode(records)),
        "measured_ns": ns,
        "measured_cpu_ns": cpu,
        "windows": len(records) * 6,
        "acquisition_ns": acquisition,
        "acquisition_cpu_ns": acquisition_cpu,
        "scope": "two_cpu_q8_projections_only",
        "held_out": forward,
        "adopt": False,
        "cause_confirmed": False,
        "g2": False,
        "usd": 0,
    }, records
