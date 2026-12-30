"""Test packet address reuse against two controls and a whole-bank placebo.

Summarize paired differences inside each workload, order and clock before
pooling. Treat one input as the unit of analysis. Wall and thread intervals
overlap. The preparatory memory sweep has a separate non-overlapping clock.
"""

import json
from bisect import bisect_left, bisect_right
from fractions import Fraction
from pathlib import Path
from statistics import correlation, median

from ironmule._experience_store import encode, sha

from . import dream_reuse326 as design
from . import dream_reuse327 as judge
from .dream_match import need
from .dream_vertical305 import expand

SCHEDULE = "eafc4aad14ec24ec2ba7725015763ff568f6b42bb1f7d8536641a755503a8a74"


def audit(raw):
    """Rebuild the text and all 42 process receipts without running a binary."""
    plan = json.loads(raw["plan326.json"])
    sessions = json.loads(raw["sessions327.json"])
    logs = json.loads(raw["monitors327.json"])
    schedule = sessions["scheduled327"]
    lab = Path(__file__).parent
    inputs = json.loads(raw["input326.json"])
    need(
        sha(raw["plan326.json"]) == judge.PLAN
        and sha(encode(schedule) + b"\n") == SCHEDULE
        and schedule["runner"] == sha(raw["run327.py"])
        and schedule["analysis"] == sha(raw["score327.py"])
        and schedule["verification"] == sha(Path(judge.__file__).read_bytes())
        and plan["source"] == sha(design.generate(json.loads(raw["packet.json"])))
        and plan["supervisor"] == sha(raw["direct251.py"])
        and plan["prior"] == sha(raw["begin261.json"])
        and plan["machine"] == inputs["machine"]
        and plan["design"]
        == design.choose(
            json.loads(raw["lesson322.json"]),
            json.loads(raw["panels307.json"]),
            inputs["instruction_subset"],
            32 << 20,
        )
        and len(sessions) == 75
        and len(logs) == len(set(logs.values())) == 42,
        "unbound intervention or incomplete experiment",
    )
    for k, expected in plan["precommit"].items():
        value = (lab / k).read_bytes() if k.startswith("dream_") else raw[k]
        need(sha(value) == expected, "different protocol")
    for label, digest in judge.IMAGES.items():
        image = sessions["image326" + label]
        code = expand(raw["assembly326" + label + ".z"], 8 << 20)
        argv = design.gen.commands(
            json.loads(raw["begin261.json"])["args"], label == "check"
        )
        need(
            sha(encode(image) + b"\n") == digest
            and image["assembly"] == sha(code)
            and code.count(b"\n_ZL7executeR5Panelii:\n") == 1
            and b"\tcall\t_ZL7executeR5Panelii\n" in code
            and b"ggml_gemv_q4_K_8x8_q8_K" in code
            and b"quantize_row_q8_K" in code
            and all(
                code.count(b"\t" + k.encode()) == v > 0 for k, v in image["ops"].items()
            )
            and len(image["steps"]) == 3
            and argv == plan["commands"][label],
            "wrong kernel or build",
        )
        for i, stage in enumerate(image["steps"]):
            tag = f"p326{label}{i}"
            judge.old.check.monitor(stage, logs[tag].encode(), argv[i], tag, b"")

    def get(name):
        key, ext = name.rsplit(".", 1)
        if ext == "monitor":
            return logs[key].encode()
        if ext == "json" and key in sessions:
            row = sessions[key]
            if key.startswith("q327r"):
                reservation = {k: v for k, v in row.items() if k != "stage"}
                need(
                    encode(reservation) == encode(sessions["spent" + key]),
                    "unreserved observation",
                )
            return encode(row)
        return raw[name]

    inputs, data, elapsed = collect(get)
    summary, panels = evaluate(inputs, data, elapsed)
    need(
        encode(summary) + b"\n" == raw["address327.json"]
        and encode(panels) + b"\n" == raw["cases327.json"],
        "changed conclusion",
    )
    return summary, contrast(inputs, data)


def collect(get):
    def doc(k):
        return json.loads(get(k + ".json"))

    plan = doc("plan326")
    panels = doc("panels307")
    ref = doc("reference309")
    data = {}
    seconds = 0
    for t in (0, *judge.ROUNDS):
        m = doc("image326" + ("check" if not t else "native"))
        for part in judge.PARTS:
            tag = f"q327r{t}s{part}"
            record = doc(tag)
            cells = judge.validate(
                plan,
                panels,
                ref,
                m,
                record,
                get(tag + ".monitor"),
                get(tag + ".z"),
                t,
                part,
            )
            seconds += record["stage"]["elapsed_ns"]
            for key, vals in cells.items():
                k = (*key, t)
                need(k not in data, "duplicate observation")
                data[k] = vals
    need(len(data) == 128 * 2 * 2 * 3 * 8, "wrong sample count")
    return panels["inputs"], data, seconds


def rank(items):
    """Midranks shifted by a common half. Only their correlation is used."""
    ordered = sorted(items)
    return [(bisect_left(ordered, v) + bisect_right(ordered, v)) / 2 for v in items]


def ppm(v):
    return round(v * 10**6)


def _window(row, clock):
    a, b, c = (slot[clock] for slot in row)
    low, high = b - max(a, c), b - min(a, c)
    need(
        high - low == abs(a - c) and 2 * low == 2 * b - a - c - abs(a - c),
        "control envelope",
    )
    return low, high


def _differences(row, clock):
    a, b, c = (slot[clock] for slot in row)
    return (b - a) / a, (b - c) / c, (a - c) / c


def _diagnose(cases, data):
    """Keep the original units for the interaction and signs on both clocks."""
    signs = []
    by_case = []
    pairs = []
    for i in cases:
        local = []
        for side in range(2):
            for trial in judge.ROUNDS:
                arms = [
                    [data[i, treatment, side, role, trial] for role in range(3)]
                    for treatment in (1, 2)
                ]
                intervals = []
                for clock in range(2):
                    (a, b), (x, y) = (_window(row, clock) for row in arms)
                    intervals.append((a - y, b - x))
                local.append(
                    int(min(d[0] for d in intervals) > 0)
                    - int(max(d[1] for d in intervals) < 0)
                )
                pairs.append(arms)
        signs.extend(local)
        by_case.append(int(min(local) > 0) - int(max(local) < 0))
    clocks = []
    for arm in (0, 1):
        for clock in (0, 1):
            blocks = [pair[arm] for pair in pairs]
            calculation = list(
                zip(*(_differences(row, clock) for row in blocks), strict=True)
            )
            pressure = list(
                zip(*(_differences(row, clock + 2) for row in blocks), strict=True)
            )
            association = [
                ppm(correlation(rank(x), rank(y)))
                for x, y in zip(calculation, pressure, strict=True)
            ]
            half_gaps = [abs(row[0][clock] - row[2][clock]) / 2 for row in blocks]
            clocks.append(
                {
                    "treatment": arm + 1,
                    "clock": ("wall", "thread")[clock],
                    "median_b_minus_a_ppm": ppm(median(calculation[0])),
                    "median_b_minus_aa_ppm": ppm(median(calculation[1])),
                    "median_a_minus_aa_ppm": ppm(median(calculation[2])),
                    "median_abs_control_gap_ppm": ppm(median(map(abs, calculation[2]))),
                    "median_half_gap_ns": median(half_gaps),
                    "sweep_correlations_ppm": association,
                }
            )
    return {
        "matched": len(signs),
        "both_positive": signs.count(1),
        "both_negative": signs.count(-1),
        "ambiguous": signs.count(0),
        "cases": len(cases),
        "positive_in_every_pair": by_case.count(1),
        "negative_in_every_pair": by_case.count(-1),
        "clocks": clocks,
    }


def contrast(inputs, data):
    """Post hoc diagnostic only. The previous decision is immutable."""
    long = [i for i in range(48) if inputs[i]["tokens"] == 110]
    short = [i for i in range(48) if inputs[i]["tokens"] == 52]
    null = [i for i, r in enumerate(inputs) if max(n for n, _ in r["frequency"]) <= 3]
    need([len(x) for x in (long, short, null)] == [24, 24, 14], "wrong control strata")
    return {
        "post_hoc": True,
        "authority": False,
        "training_labels": 0,
        "median_abs_wall_thread_ns": median(abs(w - t) for w, t, _, _ in data.values()),
        "sweep_pair_order": ["B/A", "B/AA", "A/AA"],
        "panels": {
            name: _diagnose(items, data)
            for name, items in (
                ("55+55", long),
                ("26+26", short),
                ("zero_dose", null),
                ("all", range(128)),
            )
        },
    }


def evaluate(inputs, data, seconds):
    """The older timings do not enter either the decision or its thresholds."""
    buckets = {
        "55+55": [i for i in range(48) if inputs[i]["tokens"] == 110],
        "26+26": [i for i in range(48) if inputs[i]["tokens"] == 52],
        "combined": list(range(48, 56)),
        "synthetic": list(range(56, 128)),
    }
    need(list(map(len, buckets.values())) == [24, 24, 8, 72], "case membership")
    changed = [sum(f for n, f in x["frequency"] if n >= 4) for x in inputs]
    out = {}
    stats = {}
    panels = {}
    for i, rec in enumerate(inputs):
        row = []
        for arm in (1, 2):
            for order in range(2):
                for clock in range(2):
                    timings = [
                        [data[i, arm, order, role, t][clock] for role in range(3)]
                        for t in judge.ROUNDS
                    ]
                    effect = [Fraction(b, max(a, c)) - 1 for a, b, c in timings]
                    aa = [Fraction(max(a, c), min(a, c)) - 1 for a, b, c in timings]
                    stats[i, arm, order, clock] = (
                        median(effect),
                        median(aa),
                        sum(x > 0 for x in effect),
                        sum(b < min(a, c) for a, b, c in timings),
                    )
                    row.append(
                        [
                            arm,
                            order,
                            clock,
                            ppm(median(effect)),
                            ppm(median(aa)),
                            sum(x > 0 for x in effect),
                        ]
                    )
        panels[str(i)] = {
            "additional_experts": changed[i],
            "bytes": 294912 * rec["experts"],
            "cells": row,
        }
    joint = []
    for i in range(128):
        joint.append(min(stats[i, 1, o, c][0] for o in range(2) for c in range(2)))
    buckets["zero_dose"] = [i for i in range(128) if not changed[i]]
    for kind, idx in buckets.items():
        if not idx:
            out[kind] = None
            continue
        cells = []
        for o in range(2):
            for c in range(2):
                real = [stats[i, 1, o, c] for i in idx]
                placebo = [stats[i, 2, o, c] for i in idx]
                effect, base, noise = map(
                    median,
                    (
                        [r[0] for r in real],
                        [r[0] for r in placebo],
                        [r[1] for r in real],
                    ),
                )
                cells.append(
                    {
                        "order": judge.old.check.ORDERS[o],
                        "clock": ("wall", "thread")[c],
                        "cost_ppm": ppm(effect),
                        "placebo_ppm": ppm(base),
                        "aa_ppm": ppm(noise),
                        "positive": effect > 0,
                        "exceeds_both": effect > max(abs(base), noise),
                        "strict_adverse": sum(x[2] for x in real),
                        "strict_opposite": sum(x[3] for x in real),
                        "total": len(idx) * 8,
                    }
                )
        wins = sum(joint[i] > 0 for i in idx)
        all_slow = sum(
            all(stats[i, 1, o, c][2] == 8 for o in range(2) for c in range(2))
            for i in idx
        )

        def triplets(i):
            return sum(
                all(
                    data[i, 1, o, 1, t][c]
                    > max(data[i, 1, o, 0, t][c], data[i, 1, o, 2, t][c])
                    for c in range(2)
                )
                for t in judge.ROUNDS
                for o in range(2)
            )

        baseline = median(
            data[i, 1, o, l, t][0]
            for i in idx
            for o in (0, 1)
            for t in judge.ROUNDS
            for l in (0, 2)
        )
        candidate = median(
            data[i, 1, o, 1, t][0] for i in idx for o in (0, 1) for t in judge.ROUNDS
        )
        out[kind] = {
            "n": len(idx),
            "joint_positive": wins,
            "all_rounds_strict_adverse": all_slow,
            "strict_adverse_triplets": sum(map(triplets, idx)),
            "total_triplets": len(idx) * 16,
            "median_min_ppm": ppm(median(joint[i] for i in idx)),
            "cells": cells,
            "median_control_ns": baseline,
            "median_intervention_ns": candidate,
            "active_bytes": median(294912 * inputs[i]["experts"] for i in idx),
            "extra_bytes": median(294912 * changed[i] for i in idx),
            "total_bytes": median(
                294912 * (inputs[i]["experts"] + changed[i]) for i in idx
            ),
        }
    strong = bool(
        out["55+55"]["joint_positive"] >= 18
        and all(row["exceeds_both"] for row in out["55+55"]["cells"])
        and all(row["positive"] for row in out["26+26"]["cells"])
    )
    clocks = [sum(row[k] for row in data.values()) for k in range(4)]
    need(clocks[0] + clocks[2] < seconds, "overlap")
    return {
        "schema": "ironmule.reuse/1",
        "panels": out,
        "plan": judge.PLAN,
        "signals": sha(encode(panels)),
        "supports_locality_intervention": strong,
        "dose_rank_ppm": ppm(correlation(rank(changed), rank(joint))),
        "count": len(data),
        "outputs_per_arm": sum(q["slots"] * 256 for q in inputs),
        "stage_ns": seconds,
        "work_wall_ns": clocks[0],
        "work_thread_ns": clocks[1],
        "sweep_wall_ns": clocks[2],
        "sweep_thread_ns": clocks[3],
        "nonwindow_stage_ns": seconds - clocks[0] - clocks[2],
        "literal_cache_measurement": False,
        "whole_model": False,
        "service": False,
        "gpu": False,
        "adopt": False,
        "g2": False,
    }, panels
