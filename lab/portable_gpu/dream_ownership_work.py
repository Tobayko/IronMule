"""Compare fixed and demand-driven work at identical arithmetic and grain."""

from itertools import pairwise, product
from statistics import mean, median

from ironmule._experience_store import encode, sha

from . import dream_colpair_work as prior
from . import dream_ownership_archive as archive
from . import dream_ownership_study as study
from .dream_match import need

audit = archive.audit
same = audit.same
SPLITS = {388: tuple(range(8)), 390: tuple(range(8, 16))}
indices = prior.indices
interval = prior.interval
cost = prior.cost
CELLS = tuple(product(range(2), (1, 3, 5, 7), range(2)))
METRICS = ("margin_change", "cpu_saving_change", "shorter_tail_ns")


def sweep(lanes):
    """Wall is the union. Neither the tail nor charged CPU is added again."""
    need(
        len(lanes) == 2
        and all(
            len(w) == 4
            and all(type(t) is int and t >= 0 for t in w)
            and w[0] <= w[1] <= w[2] < w[3]
            for w in lanes
        )
        and max(w[0] for w in lanes) <= min(w[1] for w in lanes),
        "invalid lane timing",
    )
    events = sorted({t for w in lanes for t in w})
    first = min(w[1] for w in lanes)
    totals = {
        k: 0
        for k in (
            "entrance",
            "gap",
            "pack",
            "pack_pack",
            "pack_body",
            "body",
            "body_body",
        )
    }
    for a, b in pairwise(events):
        p = sum(w[1] <= a < w[2] for w in lanes)
        w = sum(w[2] <= a < w[3] for w in lanes)
        name = (
            "_".join(["pack"] * p + ["body"] * w)
            if p + w
            else "entrance"
            if a < first
            else "gap"
        )
        totals[name] += b - a
    need(
        sum(totals.values()) == events[-1] - events[0]
        and all(x >= 0 for x in totals.values()),
        "double-counted wall",
    )
    return totals


def trace(pair, reference, arm, m):
    """Per-lane CPU brackets cover the worker interval, not client time."""
    elapsed = max(w[3] for w in pair) - min(w[0] for w in pair)
    spans = sweep([w[:4] for w in pair])
    need(sum(spans.values()) == elapsed, "incorrect union")
    stride = 64 if (arm - 1) & 2 else 16
    chunks = m // stride
    counter = sum(1 << j for j in range(0, chunks, 2))
    moved = (audit._mask(pair[0][15:]) ^ counter).bit_count() * stride
    skew = abs(pair[0][7] - pair[1][7])
    need(
        0 <= skew <= 2 * moved and moved <= m and (arm % 2 == 0 or not moved),
        "impossible transfers",
    )
    early, late = sorted(pair, key=lambda v: v[3])
    tail = late[3] - early[3]
    gap = max(0, late[3] - late[1] - (late[5] - late[4]))
    possible = min(gap, tail)
    return {
        "partition_ns": spans,
        "tail_ns": tail,
        "imbalance_rows": skew,
        "rows_moved": moved,
        "rows": m,
        "worker_gap_lower_ns": gap,
        "losing_with_long_gap": elapsed >= reference and elapsed - possible < reference,
        "critical_cpu_ns": late[5] - late[4],
    }


def _windows(record):
    lanes = record[4:]
    arrived = max(r[0] for r in lanes)
    return tuple(cost.Window(arrived, t[2], t[3], record[1], t[4], t[5]) for t in lanes)


def samples(raw, version):
    need(type(version) is int and version in SPLITS, "unknown split")
    groups = {}
    for chunk in archive.RANGES[version]:
        data = audit.unpack(raw[f"wave{version}-timed-{chunk}.z"])
        same([data["index"], data["stage"]], [chunk, "timed"])
        same([p["case"] for p in data["panels"]], audit.SPLIT[chunk])
        for p in data["panels"]:
            groups[p["case"]] = p["probes"]
    same(sorted(groups), list(SPLITS[version]))
    series = audit.unpack(raw[f"series{version}.z"])
    need(len(series) == 448, "missing physical comparison")
    result = {}
    for entry in series:
        i, k, j, slot, a = (
            entry[v] for v in ("case", "kind", "layer", "slot", "program")
        )
        n = audit.WIDTHS[i]
        order = audit.schedule("timed", i, k, j)
        same([n, order[6 * slot + 1]], [entry["width"], a])
        records = groups[i][k][j]["records"]
        same([r[4][6] for r in records], order)
        calls = records[6 * slot : 6 * slot + 6]
        for d, offsets in enumerate(((0, 1, 2), (4, 3, 5))):
            key = (i, k, j, a, d)
            need(key not in result, "duplicate observation")
            times = entry["directions"][d]
            triple = [calls[p] for p in offsets]
            actual = []
            windows = []
            for row, arm in zip(triple, (0, a, 0), strict=True):
                x, y, u, v = row[:4]
                body = audit.workers(row[4:], x, y, n, arm, k)
                actual.append([*body, y - x, v - u])
                windows.append(_windows(row))
            same(study.prior.triple(actual), times)
            t = times["elapsed"]
            cpu = times["cpu"]
            rec = interval(t, windows)
            result[key] = {
                "elapsed": t,
                "cpu": cpu,
                "wall_saved": times["saved"],
                "cpu_saved": times["worker_saved"],
                "winner": times["won"],
                "low": 1 - t[1] / min(t[0], t[2]),
                "high": 1 - t[1] / max(t[0], t[2]),
                "bounds": rec,
                "trace": trace(triple[1][4:], min(t[0], t[2]), a, audit.SHAPES[k][1]),
            }
            need(
                result[key]["low"] == times["saved"]
                and (rec["delta_ns"] < 0) == times["won"],
                "changed decision",
            )
    need(
        set(result) == {(i, *key) for i in SPLITS[version] for key in indices()},
        "incomplete observations",
    )
    return result


def group(rows, kind, arm, direction):
    result = []
    need((kind, arm, direction) in CELLS, "unknown cell")
    for (i, k, j, a, d), fixed in sorted(rows.items()):
        if (k, a, d) != (kind, arm, direction):
            continue
        pull = rows[i, k, j, a + 1, d]
        lhs, rhs = fixed["trace"], pull["trace"]
        need(
            lhs["rows_moved"] == 0 and lhs["rows"] == rhs["rows"],
            "mismatched assignment",
        )
        result.append(
            {
                "key": [i, k, j, a, d],
                "margin_change": pull["wall_saved"] - fixed["wall_saved"],
                "cpu_saving_change": pull["cpu_saved"] - fixed["cpu_saved"],
                "shorter_tail_ns": lhs["tail_ns"] - rhs["tail_ns"],
                "lower_wall_ns": fixed["elapsed"][1] - pull["elapsed"][1],
                "lower_charge_ns": fixed["cpu"][1] - pull["cpu"][1],
                "minimum_change": pull["low"] - fixed["high"],
                "maximum_change": pull["high"] - fixed["low"],
                "rows_moved": rhs["rows_moved"],
                "uneven": rhs["imbalance_rows"] > 0,
                "restored": pull["winner"] and not fixed["winner"],
                "lost": fixed["winner"] and not pull["winner"],
            }
        )
    need(len(result) == 8 * audit.SHAPES[kind][-1], "incomplete matched edges")
    return result


def pooled(edges):
    need(edges, "empty intervention")
    result = {
        name: median(e[name] for e in edges)
        for name in (*METRICS, "lower_wall_ns", "lower_charge_ns", "rows_moved")
    }
    return {
        "n": len(edges),
        "medians": result,
        "improved": sum(e["margin_change"] > 0 for e in edges),
        "robust_better": sum(e["minimum_change"] > 0 for e in edges),
        "robust_worse": sum(e["maximum_change"] < 0 for e in edges),
        "moved": sum(e["rows_moved"] > 0 for e in edges),
        **{v: sum(e[v] for e in edges) for v in ("restored", "lost", "uneven")},
    }


def forecast(training):
    need({k[0] for k in training} == set(SPLITS[388]), "forecast leakage")
    return {
        "adopt": False,
        "training_from_holdout": False,
        "cells": [
            {"key": list(cell), "forecast": pooled(group(training, *cell))["medians"]}
            for cell in CELLS
        ],
    }


def evaluate(raw, plan):
    sets = {}
    receipt = {}
    for version in SPLITS:
        rows = samples(raw, version)
        all_edges = []
        cells = []
        for cell in CELLS:
            cases = group(rows, *cell)
            all_edges.extend(cases)
            cells.append({"key": list(cell), "summary": pooled(cases)})
        need(
            len(all_edges) == 448 == len({tuple(v["key"]) for v in all_edges}),
            "incomplete ablation",
        )
        phases = []
        for is_pull in (False, True):
            subset = [r for k, r in rows.items() if (k[3] % 2 == 0) == is_pull]
            timings = [r["trace"]["partition_ns"] for r in subset]
            wall = {n: sum(t[n] for t in timings) for n in timings[0]}
            need(
                sum(wall.values()) == sum(r["elapsed"][1] for r in subset),
                "incorrect time total",
            )
            phases.append(
                {
                    "pull": is_pull,
                    "wall": wall,
                    "tail_ns": median(t["trace"]["tail_ns"] for t in subset),
                    "critical_gap_losses": sum(
                        v["trace"]["losing_with_long_gap"] for v in subset
                    ),
                    "audit": prior._summary(subset),
                }
            )
        sets[str(version)] = {
            "groups": cells,
            "pooled": pooled(all_edges),
            "policies": phases,
        }
        receipt[str(version)] = {
            "samples": [[list(k), v] for k, v in sorted(rows.items())],
            "pairs": all_edges,
        }
        if version == 388:
            same(plan, forecast(rows))
    by_key = {tuple(v["key"]): v["forecast"] for v in plan["cells"]}
    accuracy = {}
    for name in METRICS:
        pairs = []
        for r in receipt["390"]["pairs"]:
            _, k, _, a, d = r["key"]
            pairs.append((by_key[k, a, d][name], r[name]))
        accuracy[name] = {
            "observations": len(pairs),
            "correct_sign": sum(
                (a > 0) == (b > 0) and (a < 0) == (b < 0) for a, b in pairs
            ),
            "harmful_positive": sum(a > 0 and b < 0 for a, b in pairs),
            "mae": mean(abs(a - b) for a, b in pairs),
            "zero_mae": mean(abs(b) for _, b in pairs),
        }
    positive = sum(
        v["summary"]["medians"]["margin_change"] > 0
        for p in sets.values()
        for v in p["groups"]
    )
    return {
        "screens": sets,
        "paired_effects": 896,
        "positive_groups": positive,
        "required": 32,
        "repeated_positive": positive == 32,
        "forecast": accuracy,
        "evidence": sha(encode(receipt)),
        "scope": "local_operator_only",
        "cause_confirmed": False,
        "adopt": False,
        "hardware_limit": False,
        "g2": False,
        "training_from_holdout": False,
        "usd": 0,
    }, receipt
