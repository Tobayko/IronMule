"""What the measured expert intervals could cover, holding other work fixed."""

from collections import Counter, defaultdict
from statistics import median

from . import dream_serving331 as t
from . import dream_serving331_check as c
from . import dream_serving332 as archive
from .dream_match import need

POLICY = "bead2f1b28c3f53b1266f5bc1a9a6b002736ba05c96ffce767b7923f6ec90b9c"
SCENARIOS = ("all_free", "all_twice", "pair_free", "pair_twice")


def opportunities(row, sizes, profile, pair_only):
    """Credit only whole calls finished by a given slot, in delivery order."""
    before = [None] * len(sizes)
    total = 0
    order = row["order"]
    for call, info in zip(row["calls"][:-1], profile["ops"], strict=True):
        targets = [order[i] for i in call["slots"]]
        need(
            call["prefill"]
            and sum(sizes[i] for i in targets) == info[0] == call["rows"]
            and 0 < info[2] < info[1]
            and call["marks"][2] - call["marks"][1] == info[1],
            "wrong operation linkage",
        )
        if not pair_only or [sizes[i] for i in targets] == [55, 55]:
            total += info[2]
        for i in targets:
            need(
                before[i] is None and row["first"][i] >= call["marks"][-1],
                "wrong first slot",
            )
            before[i] = total
    need(
        None not in before
        and total <= profile["matrix"]
        and (pair_only or total == profile["matrix"]),
        "missing deadline coverage",
    )
    return before, total


def bounds(row, sizes, profile, scenario):
    need(scenario in SCENARIOS, "undeclared scenario")
    prefix, total = opportunities(row, sizes, profile, scenario.startswith("pair"))
    factor = 0.5 if scenario.endswith("twice") else 1
    clocks = profile["ns"]
    relative = {
        f"first{i}": clocks[f"first{i}"] - prefix[i] * factor for i in range(len(sizes))
    }
    for i in range(len(sizes)):
        relative[f"finish{i}"] = clocks[f"finish{i}"] - total * factor
    relative.update(
        {
            "first": max(relative[f"first{i}"] for i in range(len(sizes))),
            "finish": clocks["finish"] - total * factor,
            "wall": clocks["wall"] - total * factor,
            "prefill": clocks["prefill"] - total * factor,
        }
    )
    need(
        min(relative.values()) > 0
        and relative["finish"] >= relative["first"]
        and all(
            relative[f"finish{i}"] >= relative[f"first{i}"] for i in range(len(sizes))
        ),
        "impossible counterfactual",
    )
    return {**profile, "ns": relative}


def contribution(doc, ref, traces, triples):
    index = doc["index"]
    cycle = index // 4
    metrics = c.panel(doc, "timed", index, ref, traces)
    results = []
    for group in doc["groups"]:
        k = (group["seed"] - 33001) // 2
        sizes = group["sizes"]
        runs = metrics[k]
        modes = c.schedule("timed", k, cycle)
        for offset in (0, 6):
            parent = {5: "GGML", 2: "M"}[modes[offset]]
            for direction, order in enumerate(((0, 1, 2), (4, 3, 5))):
                trip = triples[(k, cycle, parent, direction)]
                a, b, aa = [runs[offset + j] for j in order]
                row = group["records"][offset + order[1]]
                need(row["mode"] == 3, "wrong candidate")
                remaining = {}
                for scenario in SCENARIOS:
                    hypothetical = bounds(row, sizes, b, scenario)
                    estimates = t.observations(hypothetical, len(sizes))
                    residual = [
                        m
                        for m in trip["misses"]
                        if estimates[m] >= min(trip["values"][m][::2])
                    ]
                    remaining[scenario] = residual
                need(
                    all(
                        set(remaining["all_free"]) <= set(remaining[k])
                        for k in SCENARIOS
                    )
                    and set(remaining["pair_free"]) <= set(remaining["pair_twice"]),
                    "nonmonotone coverage",
                )
                clock = t.observations(b, len(sizes))
                c.same(clock, {m: v[1] for m, v in trip["values"].items()})
                share = 0
                if sorted(sizes) == [26, 55]:
                    long = sizes.index(55)
                    short = sizes.index(26)
                    need(
                        row["calls"][0]["slots"] == [row["order"].index(long)],
                        "other admission",
                    )
                    share = b["ops"][0][1] / clock[f"first{short}"]
                results.append(
                    {
                        "index": [k, cycle, parent, direction],
                        "group": trip["family"],
                        "observed_misses": trip["misses"],
                        "remaining": remaining,
                        "covered_fraction": b["matrix"] / clock["prefill"],
                        "long_before_short": share,
                        "phase_ns": {p: b["phases"][p] for p in c.PARTS},
                        "control_floor_ns": {
                            m: min(v[0], v[2]) for m, v in trip["values"].items()
                        },
                        "a_wall": a["ns"]["wall"],
                        "aa_wall": aa["ns"]["wall"],
                    }
                )
    return results


def describe(rows):
    need(rows, "empty envelope")
    failures = [r for r in rows if r["observed_misses"]]
    remaining = {k: sum(bool(r["remaining"][k]) for r in failures) for k in SCENARIOS}
    phase_ns = Counter()
    for r in rows:
        phase_ns.update(r["phase_ns"])
    total = sum(phase_ns.values())
    need(total > 0, "empty interval")
    return {
        "n": len(rows),
        "observed_misses": len(failures),
        "still_blocked": remaining,
        "prefill_matrix_share": t.dist([r["covered_fraction"] for r in rows]),
        "wall_weighted_partition": {k: v / total for k, v in sorted(phase_ns.items())},
        "largest_measured_bucket": phase_ns.most_common(1)[0][0],
        "all_free_blockers": dict(
            sorted(
                Counter(m for r in failures for m in r["remaining"]["all_free"]).items()
            )
        ),
    }


def diagnose(raw):
    need(archive.sha(raw["pre334.md"]) == POLICY, "unknown secondary analysis")
    score, triples, panels, resource = archive.analyze(raw)
    indexed = {(r["case"], r["cycle"], r["parent"], r["direction"]): r for r in triples}
    need(len(indexed) == len(triples) == 240, "duplicate comparisons")
    traces = c.correctness(panels["stock"], panels["checked"], panels["exact"])[1]
    result = []
    for i, doc in enumerate(panels["timed"]):
        result.extend(contribution(doc, panels["stock"][i % 4], traces, indexed))
    need(
        {tuple(row["index"]) for row in result} == set(indexed) and len(result) == 240,
        "missing case",
    )
    grouped = {}
    for parent in ("GGML", "M"):
        selected = [r for r in result if r["index"][2] == parent]
        grouped[parent] = {
            k: describe([r for r in selected if k in ("all", r["group"])])
            for k in ("all", *t.GROUPS)
        }
        for family, entry in grouped[parent].items():
            e = score["summary"][parent][family]
            need(entry["observed_misses"] == e["directions"] - e["strict"], "lost veto")
        long = [r for r in selected if r["group"] == "equal55"]
        groups = defaultdict(list)
        for r in selected:
            groups[r["index"][0]].append(r)
        need(
            len(long) == 24
            and len(groups) == 20
            and all(len(g) == 6 for g in groups.values()),
            "cycles",
        )
        slots = [
            r["long_before_short"] for r in selected if r["group"] == "unequal55_26"
        ]
        need(len(slots) == 24 and all(0 < x < 1 for x in slots), "critical path")
        grouped[parent]["checks"] = {
            "long_before_short_share": t.dist(slots),
            "equal55_signed_error": t.dist(
                [indexed[tuple(r["index"])]["error"] for r in long]
            ),
            "strict_all_cycles": sorted(
                k for k, g in groups.items() if not any(r["observed_misses"] for r in g)
            ),
        }
    durations = {}
    for parent in ("GGML", "M"):
        for family in t.GROUPS:
            rows = [
                r["values"]
                for r in triples
                if r["parent"] == parent and r["family"] == family
            ]
            durations.setdefault(parent, {})[family] = {
                metric: [median(row[metric][i] for row in rows) for i in range(3)]
                for metric in (
                    "first",
                    "finish",
                    "wall",
                    "prefill",
                    "matrix",
                    "worker",
                    "cpu",
                )
            }
    return {
        "scope": "observed_cpu_waves_only",
        "fixed_residual_assumption": True,
        "resource": resource,
        "eligible": False,
        "observed": score["contrasts"],
        "details": archive.sha(archive.encode(result)),
        "grouped": grouped,
        "median_ns_a_b_aa": durations,
        **t.DENY,
    }, result
