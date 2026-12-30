"""Bounds from synchronized V77 annotations, with no transfer to a service clock."""

import json
from collections import Counter, defaultdict
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_gap156 as gap
from .dream_match import need


def partition(batch):
    """Union of half-open intervals. Includes the boundaries of overlapping decode windows."""
    span = batch["span_ns"]
    events = batch["events"]
    need(type(span) is int and span > 0 and events, "empty marker")
    leading = events[0][0]
    prev = 0
    right = leading
    covered = 0
    holes = []
    for at, duration, _ in events:
        need(
            type(at) is type(duration) is int and prev <= at < at + duration <= span,
            "invalid clock",
        )
        prev = at
        if at > right:
            holes.append(at - right)
        covered += max(0, at + duration - max(at, right))
        right = max(right, at + duration)
    trailing = span - right
    need(leading + sum(holes) + covered + trailing == span, "non-conserving envelope")
    return leading, holes, covered, trailing


def enclosure(bounds):
    """Feasible global translation s of device timestamps into one host session."""
    need(
        bounds and all(type(v) is int and v >= 0 for pair in bounds for v in pair),
        "invalid boundary",
    )
    return -min(a for a, _ in bounds), min(b for _, b in bounds)


def classify(batch, symbols, prior, offset):
    clocks = gap.cost.account(batch, symbols)
    left, holes, covered, right = partition(batch)
    events = batch["events"]
    need(
        covered == sum(e[1] for e in events)
        and left + right + sum(holes)
        == prior["uncovered_ns"]
        == clocks["clocks"]["uncovered"]
        and prior["width"] == batch["prompt"],
        "wrong previous span",
    )
    a, b = offset
    need(-left <= a <= 0 <= b <= right, "infeasible offset")
    n = clocks["events"]
    return {
        "width": batch["prompt"],
        "kernels": len(events),
        "occupied": covered,
        "span": batch["span_ns"],
        "left": left,
        "right": right,
        "left_range": [left + a, left + b],
        "right_range": [right - b, right - a],
        "holes": holes,
        "events": {
            "q4": n["q4"],
            "q5": n["q5"],
            "q8_with_fixup": n["dense"] + n["fixup"],
        },
        "matrix": prior["recorded_ns"],
    }


def summarize(rows, old):
    need(rows, "empty partition")
    matrix = Counter()
    counts = Counter()
    gaps = []
    for row in rows:
        matrix.update(row["matrix"])
        counts.update(row["events"])
        gaps.extend(row["holes"])
    times = {
        k: sum(r[k] for r in rows)
        for k in ("left", "right", "span", "occupied", "kernels")
    }
    ranges = {
        k: [sum(r[k][i] for r in rows) for i in (0, 1)]
        for k in ("left_range", "right_range")
    }
    need(
        times["left"] + times["right"] + times["occupied"] + sum(gaps) == times["span"],
        "time balance",
    )
    ends = {k: [r[k] for r in rows if r[k]] for k in ("left", "right")}
    full = gap.sensitivity(matrix, gaps + ends["left"] + ends["right"])
    need(old == full, "different whole-marker bound")
    interior = gap.sensitivity(matrix, gaps)
    leader = interior["leaders"]
    stability = {}
    if len(leader) == 1:
        for rival, proof in interior["comparisons"].items():
            # For N kernels, sum of interior gaps = t_last - t_first -
            # sum(durations except last). Marker start cancels. In half-ns
            # units, at most N+1, plus both matrix sums by triangle inequality.
            units = times["kernels"] + len(rows) + counts[leader[0]] + counts[rival]
            stability[rival] = {
                "half_ns_units": units,
                "lower_margin_half_ns": 2 * proof["worst_lead_ns"] - units,
            }
    return {
        "windows": len(rows),
        **times,
        **ranges,
        "interior": interior,
        "ideal_rounding": stability,
        "left_larger_even_after_shift": sum(
            r["left_range"][0] > r["right_range"][1] for r in rows
        ),
        "including_one_edge": {
            k: gap.sensitivity(matrix, gaps + v)["comparisons"] for k, v in ends.items()
        },
    }


def audit(raw, reference, prior, account):
    need(
        type(raw) is bytes and sha(raw) == prior["profile"] == gap.cov.PROFILE,
        "unexpected profile",
    )
    need(gap.audit(raw, reference, account) == prior, "previous gap analysis changed")
    index = {(r["label"], r["marker"]): r for r in prior["rows"]}
    waves = gap.cov.routes._reference(reference)["waves"]
    seeds = defaultdict(list)
    widths = defaultdict(list)
    details = []
    sessions = {}
    with ZipFile(BytesIO(raw)) as z:
        for label, ref in sorted(waves.items()):
            panel = json.loads(z.read(label + ".json"))
            batches = panel["batches"]
            bounds = []
            for shape, b in zip(gap.cov.trace.calls(ref), batches, strict=True):
                need(all(b[k] == v for k, v in shape.items()), "unbound marker")
                left, _, _, right = partition(b)
                bounds.append((left, right))
            shift = enclosure(bounds)
            sessions[label] = {"windows": len(batches), "possible_shift": list(shift)}
            for i, b in enumerate(batches):
                if b["decode"]:
                    continue
                prev = index.pop((label, i))
                row = classify(b, panel["symbols"], prev, shift)
                record = summarize(
                    [row],
                    {
                        k: v
                        for k, v in prev.items()
                        if k not in ("label", "marker", "width")
                    },
                )
                details.append(
                    {"label": label, "marker": i, "width": row["width"], **record}
                )
                widths[str(row["width"])].append(row)
                if row["width"] == 110:
                    seeds[label.split("-")[0]].append(row)
    need(
        not index
        and len(details) == 76
        and sum(r["windows"] for r in sessions.values()) == 152,
        "missing marker",
    )
    return {
        "profile": sha(raw),
        "rows": details,
        "sessions": sessions,
        "widths": {k: summarize(v, prior["widths"][k]) for k, v in widths.items()},
        "seeds": {k: summarize(v, prior["pair_seeds"][k]) for k, v in seeds.items()},
        "model": "translation_only_per_wave",
        "clock_calibrated": False,
        "ideal_rounding_only": True,
        "missing_work_serial_only": True,
        "event_loss_excluded": False,
        "cause_confirmed": False,
        "gain": None,
        "ttft": None,
        "next": "pause",
        "training_labels": 0,
    }
