"""Audit direction, interactions and control sensitivity in the Q6 factorial.

Every contrast stays within the same physical workload, measurement
order and reference. No study selector or runtime setting is modified.
"""

from collections import Counter
from fractions import Fraction
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_vocab_study as study
from .dream_match import need

audit = study.audit
AXES = ((4, "nibble"), (2, "broadcast"), (1, "quad_byte"))
NAMES = {
    mask: "_and_".join(name for bit, name in AXES if bit & mask) for mask in range(1, 8)
}


def indices(mask):
    """The upper level is positive for a single factor."""
    need(type(mask) is int and mask in NAMES, "not a projection contrast")
    return [(-1 if (mask & ~i).bit_count() % 2 else 1) for i in range(8)]


def effect(rows, signs):
    """Positive means a saving. Endpoints use both possible controls."""
    need(
        len(rows) == len(signs) and signs.count(1) == signs.count(-1) > 0,
        "unbalanced switch",
    )
    lower = upper = point = Fraction(0)
    wall = work = experiment = 0
    count = signs.count(1)
    for sign, obs in zip(signs, rows, strict=True):
        a, b, aa = obs["elapsed"]
        x = 1 - Fraction(b, min(a, aa))
        y = 1 - Fraction(b, max(a, aa))
        need(sign in (-1, 1) and x <= y, "invalid sensitivity interval")
        point += sign * x
        lower += min(sign * x, sign * y)
        upper += max(sign * x, sign * y)
        wall -= sign * b
        work -= sign * obs["cpu"][1]
        experiment -= sign * sum(obs["charge"])
    need(lower <= point <= upper, "lost reference")
    return {
        "point": float(point / count),
        "low": float(lower / count),
        "high": float(upper / count),
        "wall_ns": wall / count,
        "thread_ns": work / count,
        "acquisition_ns": experiment / count,
        "direction": int(lower > 0 and wall > 0) - int(upper < 0 and wall < 0),
    }


def direction(values):
    flags = set(values)
    need(bool(flags) and flags <= {-1, 0, 1}, "missing direction")
    return next(iter(flags)) if len(flags) == 1 else 0


def summarize(rows):
    by_order = [effect(row, signs) for row, signs in rows]
    return {
        "changes": by_order,
        "direction": direction(x["direction"] for x in by_order),
        "median": median(x["point"] for x in by_order),
        "low": min(x["low"] for x in by_order),
        "high": max(x["high"] for x in by_order),
        "thread_conflict": sum(x["thread_ns"] * x["direction"] < 0 for x in by_order),
        "control_sensitive": sum(x["low"] <= 0 <= x["high"] for x in by_order),
    }


def panel(case, records):
    refs = audit.controls(case)
    match = {(r["control"], r["arm"]): r["directions"] for r in records}
    need(
        len(records) == len(match) == len(refs) * 8
        and all(
            r["case"] == case and r["outputs"] == len(audit.sizes(case))
            for r in records
        )
        and set(match) == {(ref, a) for ref in refs for a in study.ARMS}
        and all(len(v) == 2 for v in match.values()),
        "unpaired observations",
    )
    groups = [
        [match[ref, a][order] for a in study.ARMS] for ref in refs for order in range(2)
    ]
    contrasts = {}
    for mask, name in NAMES.items():
        data = summarize((group, indices(mask)) for group in groups)
        if mask.bit_count() == 1:
            flips = {}
            for arm in range(8):
                if mask & arm:
                    continue
                other = arm | mask
                flips[f"{arm + 1}_to_{other + 1}"] = summarize(
                    ([group[arm], group[other]], [-1, 1]) for group in groups
                )
            flags = {v["direction"] for v in flips.values()}
            data["edges"] = flips
            data["reversal"] = 1 in flags and -1 in flags
            data["every_flip"] = direction(flags)
        contrasts[name] = data
    return {
        "case": case,
        "width": len(audit.sizes(case)),
        "controls": [[ref, k] for ref in refs for k in ("A_B_AA", "B_A_AA")],
        "contrasts": contrasts,
    }


def group(panels):
    need(
        bool(panels) and len({p["case"] for p in panels}) == len(panels), "empty family"
    )
    widths = sorted({p["width"] for p in panels})
    result = {}
    for mask, name in NAMES.items():
        entries = [x["contrasts"][name] for x in panels]
        values = [
            median(x["contrasts"][name]["median"] for x in panels if x["width"] == n)
            for n in widths
        ]
        counts = Counter(x["direction"] for x in entries)
        robust = direction(x["direction"] for x in entries)
        row = {
            "panels": len(entries),
            "widths": widths,
            "positive": counts[1],
            "negative": counts[-1],
            "unresolved": counts[0],
            "control_sensitive": sum(x["control_sensitive"] for x in entries),
            "thread_conflict": sum(x["thread_conflict"] for x in entries),
            "width_medians": values,
            "typical": median(values),
            "uniform_direction": robust,
        }
        if mask.bit_count() == 1:
            row["all_switches"] = direction(x["every_flip"] for x in entries)
            row["reversal_panels"] = [
                x["case"] for x in panels if x["contrasts"][name]["reversal"]
            ]
        result[name] = row
    return result


def compare(first, second):
    panels = []
    families = {}
    for s, series in enumerate((first, second)):
        horizon = range(16 * s, 16 * s + 16)
        need(
            len(series) == 184 and {r["case"] for r in series} == set(horizon),
            "partial factorial",
        )
        for i in horizon:
            panels.append(panel(i, [r for r in series if r["case"] == i]))
    for key, ids in {
        "narrow": [*range(8), *range(16, 24)],
        "wide": [*range(8, 16), *range(24, 32)],
        "two": [i for i in range(32) if audit.BASES[i][0] == 2],
        "pair55": [0, 18],
    }.items():
        sample = [panels[i] for i in ids]
        result = group(sample)
        for mask, name in NAMES.items():
            entry = result[name]
            entry["classification"] = "observation"
            sign = entry["uniform_direction"]
            if sign:
                entry["classification"] = "repeated_pattern"
                if mask.bit_count() == 1 and entry["all_switches"] == sign:
                    entry["classification"] = "consistent_matched_switch"
        families[key] = {
            "summary": result,
            "calibration": group([p for p in sample if p["case"] < 16]),
            "forward": group([p for p in sample if p["case"] >= 16]),
        }
    return {
        "families": families,
        "evidence": sha(encode(panels)),
        "contrasts": sum(len(p["controls"]) * 7 for p in panels),
        "switches": sum(len(p["controls"]) * 12 for p in panels),
        "mechanism": "unresolved",
        "independent_hardware": False,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, panels
