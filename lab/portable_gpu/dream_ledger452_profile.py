"""Fixed-path bottleneck selection under a frozen counterbalanced observer.

Survey cost is compared inside the exact same library. Never infer the
cost of removing the hooks, a production recommendation, or GPU behavior.
"""

from collections import Counter, defaultdict
from statistics import median

from ironmule import native_exposure as exposure
from ironmule._experience_store import encode, sha

from . import dream_ledger451_study as study
from .dream_match import need

same = study.same
ARMS = ("both", "bundle")
PAIR = (0, 8, 13)
SETS = {"pooled": (study.DISCOVERY, study.HOLDOUT), "55_pair": (PAIR[:2], PAIR[2:])}
DIRECTIONS = ((0, 1, 2), (4, 3, 5))


def _costs(row):
    x = row["clock"]
    out = {**x, "cpu": row["cpu"], **row["partition"]}
    for kind in ("first", "finish"):
        values = sorted(x[f"{kind}{i}"] for i in range(len(study.CASES[row["case"]])))
        n = len(values)
        out[f"{kind}_median_x2"] = values[n // 2] + values[(n - 1) // 2]
        out[f"{kind}_p95"] = values[(95 * n - 1) // 100]
        same(values[-1], x[kind])
    need(all(type(v) is int and v > 0 for v in out.values()), "unknown clock")
    return out


def _triple(case, cycle, arm, direction, rows):
    """Match measured costs individually to both controls and their spread."""
    a, b, c = rows
    need(not a["graph"] and b["graph"] and not c["graph"], "observer sequence")
    costs = [_costs(x) for x in rows]
    for x in costs[1:]:
        same(sorted(x), sorted(costs[0]))
    values = {k: [r[k] for r in costs] for k in costs[0]}
    return {
        "case": case,
        "cycle": cycle,
        "arm": arm,
        "direction": direction,
        "values": values,
        "change_vs_a": {k: y / x - 1 for k, (x, y, _) in values.items()},
        "change_vs_aa": {k: y / z - 1 for k, (_, y, z) in values.items()},
        "change_vs_best": {k: y / min(x, z) - 1 for k, (x, y, z) in values.items()},
        "control_spread": {
            k: abs(x - z) / min(x, z) for k, (x, _, z) in values.items()
        },
    }


def pairs(samples):
    need(len(samples) == 384, "incomplete timed panel")
    cursor = 0
    pos = 0
    out = []
    for _, index in study.TIMED:
        cycle, part = divmod(index, 6)
        for i in study.PARTS[part]:
            block = samples[pos : pos + 12]
            for j, (row, (mode, on)) in enumerate(
                zip(block, study.order("timed", i, cycle), strict=True)
            ):
                same(
                    [row[k] for k in ("case", "arm", "cycle", "position")],
                    [i, mode, cycle, j],
                )
                need(
                    bool(row["graph"]) == on and cursor < row["start"] < row["end"],
                    "invalid timed sequence",
                )
                cursor = row["end"]
            pos += 12
            for offset in (0, 6):
                arm = block[offset]["arm"]
                for d, order in enumerate(DIRECTIONS):
                    out.append(
                        _triple(i, cycle, arm, d, [block[offset + j] for j in order])
                    )
    return out


def wave(row):
    """No slot credited for another call completed after its own first token."""
    clocks = row["clock"]
    n = len(study.CASES[row["case"]])
    windows = []
    for c, g in zip(row["calls"], row["graph"], strict=True):
        same(
            [c[k] for k in ("rows", "slots", "prefill", "leave", "wall")],
            [g[k] for k in ("rows", "slots", "prefill", "completed", "elapsed")],
        )
        if c["prefill"]:
            spans = g["detail_ns"]["other"]
            net = tuple(
                sorted(
                    (k, x)
                    for k, x in spans.items()
                    if k not in ("barriers", "uncovered")
                )
            )
            windows.append(
                exposure.Region(
                    c["enter"],
                    c["leave"],
                    tuple(c["slots"]),
                    g["families_ns"]["other"],
                    net,
                )
            )
    return exposure.Wave(
        clocks["wall"],
        tuple(clocks[f"first{i}"] for i in range(n)),
        tuple(clocks[f"finish{i}"] for i in range(n)),
        tuple(windows),
    )


def _panel(samples, ids, arm=None):
    rows = [
        row
        for row in samples
        if row["case"] in ids and (arm is None or row["arm"] == arm) and row["graph"]
    ]
    groups = Counter((x["case"], x["arm"], x["cycle"]) for x in rows)
    need(
        groups
        == Counter(
            {
                (i, a, c): 2
                for i in ids
                for a in ((arm,) if arm else ARMS)
                for c in range(2)
            }
        ),
        "missing observer coverage",
    )
    return tuple(wave(row) for row in rows)


def select(discovery):
    """The selection function has no argument for held-out measurements."""
    need(
        len(discovery) == 24 * len(study.DISCOVERY)
        and all(x["case"] in study.DISCOVERY for x in discovery),
        "holdout contamination",
    )
    results = {}
    for name, (ids, _) in SETS.items():
        subset = _panel(discovery, ids)
        summary = exposure.rank(subset)
        pick = summary["candidate"]
        need(pick is not None, "no addressable work")
        results[name] = {
            "selection": list(ids),
            "ranking": summary,
            "targets": {
                a: exposure.conditional(_panel(discovery, ids, a), pick) for a in ARMS
            },
        }
    return {
        "protocol": study.PLAN,
        "discovery": sha(encode(discovery)),
        "views": results,
        "adopt": False,
        "g2": False,
        "launch": False,
    }


def challenge(samples, frozen):
    verified = select([x for x in samples if x["case"] in study.DISCOVERY])
    same(verified, frozen)
    cases = [x for x in samples if x["case"] in study.HOLDOUT]
    need(len(cases) == 24 * len(study.HOLDOUT), "missing holdout")
    result = {}
    for name, (_, ids) in SETS.items():
        prior = frozen["views"][name]
        pick = prior["ranking"]["candidate"]
        costs = {a: exposure.conditional(_panel(cases, ids, a), pick) for a in ARMS}
        passed = all(
            v["rank"] is not None and v["rank"] <= 3 and v["observed_ns"] > 0
            for v in costs.values()
        )
        result[name] = {
            "family": pick,
            "holdout": list(ids),
            "observed": costs,
            "ranking": exposure.rank(_panel(cases, ids)),
            "share_error": {
                a: costs[a]["share"] - prior["targets"][a]["share"] for a in ARMS
            },
            "further_isolation_only": passed,
            "causal": False,
            "qualified": False,
        }
    return result


def _robust(observations):
    values = sorted(observations)
    n = len(values)
    need(n > 0, "empty distribution")
    return {
        "n": n,
        "min": values[0],
        "median": median(values),
        "p95": values[(95 * n - 1) // 100],
        "max": values[-1],
    }


def perturbation(paired):
    """Report each direction, per case, and raw dispersion across all observations."""
    metrics = (
        "wall",
        "first",
        "first_median_x2",
        "first_p95",
        "finish",
        "finish_median_x2",
        "finish_p95",
        "cpu",
        "native_prompt",
        "native_decode",
        "checks",
        "outer",
    )

    def reduce(cells):
        return {
            k: {
                key: _robust(x[key][k] for x in cells)
                for key in (
                    "change_vs_a",
                    "change_vs_aa",
                    "change_vs_best",
                    "control_spread",
                )
            }
            for k in metrics
        }

    by_case = []
    for case in range(len(study.CASES)):
        for mode in ARMS:
            block = [x for x in paired if x["case"] == case and x["arm"] == mode]
            need(len(block) == 4, "missing orders")
            by_case.append({"case": case, "arm": mode, "observations": reduce(block)})
    return {
        "all": reduce(paired),
        "case": by_case,
        "order": [reduce([x for x in paired if x["direction"] == d]) for d in range(2)],
        "separate_library_cost": None,
    }


def aggregate(rows):
    """Three separate partitions of a common measured prefill and decode clock."""
    spans = Counter()
    call_cpu = Counter()
    graph = defaultdict(Counter)
    details = defaultdict(Counter)
    counts = Counter()
    for row in rows:
        spans.update(row["partition"])
        counts.update(
            waves=1,
            tokens=2 * len(study.CASES[row["case"]]),
            engine_wall_ns=row["clock"]["wall"],
            process_cpu_ns=row["cpu"],
        )
        for c, g in zip(row["calls"], row["graph"], strict=True):
            tag = "prompt" if c["prefill"] else "decode"
            call_cpu[tag] += c["caller_cpu"]
            counts[tag + "_graphs"] += 1
            counts[tag + "_barriers"] += g["barrier_calls"]
            for key in ("wall_ns", "cpu_ns", "families_ns"):
                graph[tag + "_" + key].update(g[key])
            for key in (
                "both_or_one_barrier_ns",
                "barrier_without_observed_work_ns",
                "barrier_lane_ns",
                "first_graph_ns",
                "after_join_ns",
            ):
                graph[tag + "_diagnostic"][key] += g[key]
            for key, v in g["detail_ns"].items():
                details[tag + "_" + key].update(v)
    same(sum(spans.values()), counts["engine_wall_ns"])
    for tag in ("prompt", "decode"):
        native = spans["native_" + tag]
        for k in ("_wall_ns", "_families_ns"):
            same(sum(graph[tag + k].values()), native)
        for key, x in graph[tag + "_families_ns"].items():
            same(sum(details[tag + "_" + key].values()), x)
    need(
        sum(call_cpu.values()) <= counts["process_cpu_ns"]
        and sum(sum(graph[t + "_cpu_ns"].values()) for t in ("prompt", "decode"))
        <= counts["process_cpu_ns"],
        "CPU mismatch",
    )
    return {
        "counts": dict(counts),
        "engine_ns": dict(spans),
        "caller_cpu_ns": dict(call_cpu),
        "graph": {k: dict(x) for k, x in graph.items()},
        "detail": {k: dict(x) for k, x in details.items()},
    }


def reduce_all(samples, frozen):
    comparisons = pairs(samples)
    observed = [row for row in samples if row["graph"]]
    by_case = []
    for i, shape in enumerate(study.CASES):
        for arm in ARMS:
            rows = [row for row in observed if row["case"] == i and row["arm"] == arm]
            by_case.append(
                {
                    "case": i,
                    "lengths": list(shape),
                    "arm": arm,
                    "evidence": aggregate(rows),
                }
            )
    return {
        "selected": sha(encode(frozen)),
        "comparisons": sha(encode(comparisons)),
        "trials": len(comparisons),
        "holdout": challenge(samples, frozen),
        "timing": perturbation(comparisons),
        "case": by_case,
        "total": aggregate(observed),
        "groups": {
            k: aggregate([row for row in observed if row["case"] in ids])
            for k, ids in {
                "pairs": PAIR,
                "unequal": (1, 10, 12),
                "four": (3, 14),
                "eight": (4,),
                "sixteen": (5, 15),
                "crossing": (7, 9),
                "long": (6,),
            }.items()
        },
        "g2": False,
        "adopt": False,
        "launch": False,
        "measured_speedup": None,
    }
