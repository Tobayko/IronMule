"""Score observed matrix clocks and matched computation changes, without adoption."""

import itertools
from collections import defaultdict
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_census338 as census
from . import dream_dense_archive as archive
from .dream_match import need

same = archive.same
stats = census.distribution


def row(triple):
    """The called program's elapsed time includes the barrier and all packing."""
    a, b, aa = triple
    need(a[0] == aa[0] == 0 and b[0] > 0, "arm order")
    faster = min(a[1], aa[1])
    spread = abs(a[1] - aa[1])
    return {
        "elapsed": [a[1], b[1], aa[1]],
        "cpu": [a[2], b[2], aa[2]],
        "saved": 1 - b[1] / faster,
        "worker_saved": 1 - b[2] / min(a[2], aa[2]),
        "drift": spread / faster,
        "won": b[1] < faster,
        "exceeds_spread": faster - b[1] > spread,
    }


def observations(values, programs):
    """Keep the original ordering and the two distinct clocks for every comparison."""
    series = []
    for case in range(6):
        group = values[case]
        need(len(group) == 4, "operator count")
        for layer, raw in enumerate(group):
            need(len(raw) == len(programs) * 6, "per-arm coverage")
            done = set()
            for offset in range(0, len(raw), 6):
                a, b, aa, other, control, second = raw[offset : offset + 6]
                arm = b[0]
                need(
                    0 < arm <= len(programs) and arm == other[0] and arm not in done,
                    "wrong paired arm",
                )
                done.add(arm)
                series.append(
                    {
                        "case": case,
                        "layer": layer,
                        "slot": offset // 6,
                        "program": arm,
                        "width": sum(archive.panel.CASES[case]),
                        "directions": [row([a, b, aa]), row([control, other, second])],
                    }
                )
    return series


def aggregate(samples):
    pairs = [s["directions"] for s in samples]
    triples = [d for pair in pairs for d in pair]
    return {
        "n": len(triples),
        "passed": sum(v["won"] for v in triples),
        "above_spread": sum(v["exceeds_spread"] for v in triples),
        "both": sum(all(d["won"] for d in p) for p in pairs),
        "saved": stats(v["saved"] for v in triples),
        "drift": stats(v["drift"] for v in triples),
        "worker_saved": stats(v["worker_saved"] for v in triples),
        "each_order": [stats(p[i]["saved"] for p in pairs) for i in range(2)],
        "total": [sum(v["elapsed"][i] for v in triples) for i in range(3)],
        "cpu": [sum(v["cpu"][i] for v in triples) for i in range(3)],
    }


def contrasts(programs, rows):
    """Full factorial contrast with identical operands, layer and direction."""
    assignment = {}
    for i, program in enumerate(programs, 1):
        key = (
            int(program["pairs"] == 4),
            int(program["interleave"]),
            int(program["offset_weights"]),
        )
        need(
            program["pairs"] * program["columns"] == 12 and program["preload"],
            "unmatched geometry",
        )
        need(key not in assignment, "duplicate intervention")
        assignment[key] = i
    need(len(assignment) == 8, "incomplete factorial")
    groups = defaultdict(dict)
    for record in rows:
        for i, v in enumerate(record["directions"]):
            context = (record["case"], record["layer"], i)
            arm = record["program"]
            need(arm not in groups[context], "duplicate contrast observation")
            groups[context][arm] = v["saved"]
    result = {}
    labels = ("geometry", "interleave", "offset_weights")
    for degree in (1, 2, 3):
        for subset in itertools.combinations(range(3), degree):
            values = defaultdict(list)
            for (case, _, _), cost in groups.items():
                effect = sum(
                    (-1) ** sum(1 - key[i] for i in subset) * cost[arm]
                    for key, arm in assignment.items()
                ) / (2 ** (3 - degree))
                values[case].append(effect)
            medians = [median(values[i]) for i in range(6)]
            label = "_and_".join(labels[i] for i in subset)
            result[label] = {
                "case_medians": medians,
                "median": median(medians),
                "positive_cases": sum(v > 0 for v in medians),
            }
    return result


def score(raw):
    q, values, usage = archive.evidence(raw, True)
    programs = archive.load(raw, "programs340")["programs"]
    series = observations(values, programs)
    results = {}
    for k in range(1, len(programs) + 1):
        selected = [s for s in series if s["program"] == k]
        results[str(k)] = {
            "overall": aggregate(selected),
            "cases": [
                aggregate(s for s in selected if s["case"] == case) for case in range(6)
            ],
        }
    need(
        len(series) == 192
        and sum(sum(v["overall"]["total"]) for v in results.values()) > 0,
        "invalid set",
    )
    passing = [
        int(k)
        for k, v in results.items()
        if v["overall"]["passed"] == v["overall"]["n"] == 48
    ]
    usage.update(
        measured_wall_ns=sum(sum(r["overall"]["total"]) for r in results.values()),
        measured_cpu_ns=sum(sum(r["overall"]["cpu"]) for r in results.values()),
        windows=6 * len(series),
        outputs_tested=48 * q["checked"]["real_outputs_per_program"],
    )
    return {
        "protocol": archive.PLAN,
        "checked": q["checked"],
        "ordered_results": sha(encode(series)),
        "traces": results,
        "contrasts": contrasts(programs, series),
        "eligible_isolated_only": passing,
        "resource": usage,
        "no_training_on_future_service": True,
        "cpu_matrix_only": True,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, series
