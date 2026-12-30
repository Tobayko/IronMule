"""Separate changes in two-worker CPU charges from changes in wall time.

Bracketing is deliberately generous. Intervals describe this trace under
a bounded per-thread clock rate. A residual may include synchronization,
unequal partitions, interference or other work. It is not a causal label.
"""

from itertools import product
from statistics import mean, median

from ironmule._experience_store import encode, sha

from . import dream_colpair_archive as archive
from . import dream_colpair_study as study
from . import dream_worker_cost as cost
from .dream_match import need

audit = archive.audit
same = audit.same
SPLITS = {378: tuple(range(8)), 380: tuple(range(8, 16))}
AXES = ("favor_activation", "alternate", "unsigned_weight")


def indices():
    return (
        (k, j, a, d)
        for k, (_, _, count) in enumerate(audit.SHAPES)
        for j, a, d in product(range(count), study.ARMS, range(2))
    )


def _windows(record, n, arm, kind):
    start, end = record[:2]
    lanes = record[4:]
    audit.workers(lanes, start, end, n, arm, kind)
    arrived = max(r[0] for r in lanes)
    return tuple(cost.Window(arrived, t[2], t[3], end, t[4], t[5]) for t in lanes)


def interval(t, windows):
    """Report doubled ns, retaining half-ns bounds and adding no overlap."""
    need(
        len(t) == len(windows) == 3 and all(len(w) == 2 for w in windows),
        "missing triple",
    )
    use = 0 if t[0] <= t[2] else 2
    delta = t[1] - t[use]
    bounds = [[w.bounds() for w in pair] for pair in windows]
    if any(None in pair for pair in bounds):
        return {"category": "inconsistent_clocks", "delta_ns": delta, "basis": use}
    charges = [[sum(bound[i] for bound in pair) for i in (0, 1)] for pair in bounds]
    need(
        all(0 <= a <= b <= 2 * wall for (a, b), wall in zip(charges, t, strict=True)),
        "excess CPU charge",
    )
    diff = [charges[1][0] - charges[use][1], charges[1][1] - charges[use][0]]
    rest = [2 * delta - diff[1], 2 * delta - diff[0]]
    assignment = cost.feasibility(windows[1], (t[0], t[2]))
    required = assignment["balanced"]["necessary_charge_cut_ns"]
    if delta < 0:
        need(required == 0, "winning bound contradiction")
        category = "won"
    elif required:
        category = "body_charge_blocks"
    elif diff[1] < 0:
        category = "lower_body_charge_lost"
    else:
        category = "unresolved"
    return {
        "category": category,
        "basis": use,
        "delta_ns": delta,
        "work_2ns": charges,
        "delta_work_2ns": diff,
        "delta_residual_2ns": rest,
        "required_charge_cut_ns": required,
        "assigned_cut_ns": assignment["assigned"]["necessary_charge_cut_ns"],
    }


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
                windows.append(_windows(row, n, arm, k))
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


def _series(table):
    return [[list(key), table[key]] for key in sorted(table)]


def forecast(training):
    need(
        set(training) == {(i, *key) for i in SPLITS[378] for key in indices()},
        "validation contamination",
    )
    widths = audit.WIDTHS
    train = SPLITS[378]
    estimates = []
    for i in SPLITS[380]:
        n = widths[i]
        x = max((j for j in train if widths[j] <= n), default=train[0])
        y = min((j for j in train if widths[j] >= n), default=train[-1])
        p = 0 if x == y else (n - widths[x]) / (widths[y] - widths[x])
        need(0 <= p <= 1, "bad interpolation")
        for key in indices():
            entry = {"key": [i, *key], "anchors": [widths[x], widths[y]]}
            for field in ("wall_saved", "cpu_saved"):
                left, right = training[(x, *key)][field], training[(y, *key)][field]
                entry[field] = [
                    left + (right - left) * p,
                    median(training[(j, *key)][field] for j in train),
                ]
            estimates.append(entry)
    return {
        "series": sha(encode(_series(training))),
        "predictions": estimates,
        "training_from_holdout": False,
        "adopt": False,
    }


def _label(savings):
    return min(savings) > 0 and median(savings) >= study.FLOOR


def _errors(items):
    labels = {}
    for row in items:
        i, k, _, a, _ = row["key"]
        labels.setdefault((i, k, a), []).append(row["wall_saved"])
    need(
        all(len(v) == audit.SHAPES[k][2] * 2 for (_, k, _), v in labels.items()),
        "truncated layer",
    )
    false_positives = false_negatives = 0
    for series in labels.values():
        reference = _label([v[0] for v in series])
        forecasted = _label([v[1] for v in series])
        false_positives += int(forecasted and not reference)
        false_negatives += int(reference and not forecasted)
    return {
        "n": len(items),
        "tasks": len(labels),
        "wall_mae": mean(abs(r["wall_saved"][0] - r["wall_saved"][1]) for r in items),
        "cpu_mae": mean(abs(r["cpu_saved"][0] - r["cpu_saved"][1]) for r in items),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _score(plan, actual):
    def compare(rows, index):
        pairs = []
        for row in rows:
            key = tuple(row["key"])
            pairs.append(
                {
                    "key": row["key"],
                    **{
                        k: [actual[key][k], row[k][index]]
                        for k in ("wall_saved", "cpu_saved")
                    },
                }
            )
        return _errors(pairs)

    results = {}
    for drop in (None, *SPLITS[380]):
        rows = [r for r in plan["predictions"] if r["key"][0] != drop]
        results["all" if drop is None else str(audit.WIDTHS[drop])] = {
            "interpolate": compare(rows, 0),
            "pooled": compare(rows, 1),
        }
    return results


def _summary(items):
    buckets = (
        "won",
        "body_charge_blocks",
        "lower_body_charge_lost",
        "unresolved",
        "inconsistent_clocks",
    )
    counts = {k: sum(r["bounds"]["category"] == k for r in items) for k in buckets}
    need(sum(counts.values()) == len(items), "lost classification")
    return dict(
        n=len(items),
        **counts,
        wall_saving=median(v["wall_saved"] for v in items),
        cpu_saving=median(v["cpu_saved"] for v in items),
        losses=sum(not x["winner"] for x in items),
        worse_than_both=sum(
            t["elapsed"][1] >= max(t["elapsed"][0], t["elapsed"][2]) for t in items
        ),
        assigned_blocks=sum(r["bounds"].get("assigned_cut_ns", 0) > 0 for r in items),
    )


def _flips(rows, ids):
    """Match observations on each edge of the full 3-factor cube."""
    result = {}
    details = []
    for k, (_, _, count) in enumerate(audit.SHAPES):
        stats = {}
        for factor, bit in zip(AXES, (4, 2, 1), strict=True):
            groups = []
            for arm in study.ARMS:
                if (arm - 1) & bit:
                    continue
                other = arm + bit
                difference = [
                    name
                    for name in AXES
                    if audit.PROGRAMS[arm - 1][name] != audit.PROGRAMS[other - 1][name]
                ]
                same(difference, [factor])
                per = []
                for i, j in product(ids, range(count)):
                    values = []
                    for d in (0, 1):
                        left, right = rows[i, k, j, arm, d], rows[i, k, j, other, d]
                        values.append(
                            [
                                right["low"] - left["high"],
                                right["high"] - left["low"],
                                right["wall_saved"] - left["wall_saved"],
                                right["cpu_saved"] - left["cpu_saved"],
                                left["elapsed"][1] - right["elapsed"][1],
                            ]
                        )
                    improves = all(t[0] > 0 and t[4] > 0 for t in values)
                    worsens = all(t[1] < 0 and t[4] < 0 for t in values)
                    sign = int(improves) - int(worsens)
                    details.append([i, k, j, arm, other, sign, values])
                    per.append([sign, values])
                changes = [x for _, values in per for x in values]
                groups.append(
                    {
                        "programs": [arm, other],
                        "contexts": len(per),
                        "favorable": sum(sign > 0 for sign, _ in per),
                        "unfavorable": sum(sign < 0 for sign, _ in per),
                        "uncertain": sum(sign == 0 for sign, _ in per),
                        "wall": median(x[2] for x in changes),
                        "cpu": median(x[3] for x in changes),
                        "above_all_controls": min(x[0] for x in changes),
                        "below_all_controls": max(x[1] for x in changes),
                    }
                )
            stats[factor] = groups
        result[str(k)] = stats
    need(len(details) == 672, "missing ablation")
    return result, details


def _effect(raw, plan, actual, nominees):
    clock = archive.load(raw, "attest375")
    same(sha(raw["attest375.json"]), archive.previous.PINS["attest375.json"])
    group = clock["groups"]["55"]
    index = audit.WIDTHS.index(110)
    parts = []
    for k, arm in enumerate(nominees):
        if arm is None:
            continue
        depth, m, count = audit.SHAPES[k]
        amount = group["operator_ns"][f"prefill/dense_{depth * 32}_{m}"]
        subset = [
            r
            for r in plan["predictions"]
            if r["key"][0] == index and r["key"][1] == k and r["key"][3] == arm
        ]
        need(
            len(subset) == 2 * count and 0 < amount < group["wall_ns"],
            "invalid 55+55 projection",
        )
        pred = median(r["wall_saved"][0] for r in subset)
        measured = median(actual[tuple(r["key"])]["wall_saved"] for r in subset)
        fraction = amount / group["wall_ns"]
        parts.append(
            {
                "kind": k,
                "arm": arm,
                "fraction": fraction,
                "forecast": pred,
                "observed_operator": measured,
                "fixed_other_time_forecast": fraction * pred,
                "fixed_other_time_from_operator": fraction * measured,
            }
        )
    return {
        "terms": parts,
        "measured_service_gain": None,
        "transfer": None,
        "time_basis": "whole_CPU_wave_including_decode",
    }


def evaluate(raw, plan):
    trial = archive.load(raw, "prediction379")
    eligible = archive.load(raw, "attest381")["separate_engine_screen"]
    tables = {}
    overview = {}
    proofs = {}
    for version, ids in SPLITS.items():
        rows = tables[version] = samples(raw, version)
        chosen = [
            v for (_, k, _, a, _), v in rows.items() if a == trial["nominated"][k]
        ]
        ablations, matched = _flips(rows, ids)
        overview[str(version)] = {
            "all": _summary(list(rows.values())),
            "chosen": _summary(chosen) if chosen else None,
            "vetoes": [
                [list(z), v["bounds"]]
                for z, v in rows.items()
                if z[3] == trial["nominated"][z[1]] and not v["winner"]
            ],
            "matched": ablations,
            "individual": [
                [
                    k,
                    a,
                    _summary(
                        [
                            v
                            for (_, kind, _, arm, _), v in rows.items()
                            if kind == k and arm == a
                        ]
                    ),
                ]
                for k, a in product(range(2), study.ARMS)
            ],
        }
        proofs[str(version)] = {"series": _series(rows), "interventions": matched}
    same(forecast(tables[378]), plan)
    results = _score(plan, tables[380])
    return {
        "proof": sha(encode(proofs)),
        "comparison": results,
        "receiver": "diagnostic_only",
        "screens": overview,
        "impact": _effect(raw, plan, tables[380], trial["nominated"]),
        "separate_engine_screen": eligible,
        "cause_confirmed": False,
        "training_from_holdout": False,
        "hardware_limit": False,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, proofs
