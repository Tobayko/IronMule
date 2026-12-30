"""Blocked timing contrasts and a separate, untimed active-tile test."""

import json
from fractions import Fraction

from ironmule._experience_store import sha

from . import dream_clock160_memory as origin
from . import dream_tilings158 as labels
from .dream_match import need

EXPERT = ("q4", "q5")
CONTROL = ("pre", "post")
# Nine later observations in phases 0,1,2 and eight in phase 3.
UNIT = 72


def matched(values):
    need(
        len(values) == 39 and all(type(x) is int and x > 0 for x in values),
        "incomplete series",
    )
    late = [
        sum(values[j + 4 :: 4]) * (UNIT // len(values[j + 4 :: 4])) for j in range(4)
    ]
    early = values[:4]
    return {
        "first": list(early),
        "late_x72": late,
        "ratio_ppm": round(Fraction(10**6 * UNIT * sum(early), sum(late))),
    }


def compare(x, y):
    # Compare ratios with exact cross multiplication. A common time factor
    # cancels under the narrow null of phase-exchangeable work.
    xe, xl = x["first"], x["late_x72"]
    ye, yl = y["first"], y["late_x72"]
    return (
        sum(xe) * sum(yl) > sum(ye) * sum(xl),
        all(a * d > c * b for a, b, c, d in zip(xe, xl, ye, yl, strict=True)),
    )


def phase_view(roles, *, whole):
    contrasts = {}
    for role in (*EXPERT, *CONTROL):
        index = 2 if role in EXPERT else 1
        values = [sum(triple) if whole else triple[index] for triple in roles[role]]
        contrasts[role] = matched(values)
    checks = [compare(contrasts[k], contrasts[j]) for k in EXPERT for j in CONTROL]
    return {
        "groups": contrasts,
        "above_both": all(x for x, _ in checks),
        "above_every_phase": all(y for _, y in checks),
    }


def summarize(rows, view):
    result = {}
    for role in (*EXPERT, *CONTROL):
        data = [r[view]["groups"][role] for r in rows]
        first = sum(sum(d["first"]) for d in data)
        late = sum(sum(d["late_x72"]) for d in data)
        result[role] = {
            "first_ns": first,
            "matched_ns_x72": late,
            "ratio_ppm": round(Fraction(10**6 * UNIT * first, late)),
        }
    span = sum(r["span_ns"] for r in rows)
    delta = sum(
        UNIT * result[role]["first_ns"] - result[role]["matched_ns_x72"]
        for role in EXPERT
    )
    return {
        "count": len(rows),
        "groups": result,
        "above_both": sum(r[view]["above_both"] for r in rows),
        "above_every_phase": sum(r[view]["above_every_phase"] for r in rows),
        "span_ns": span,
        "excess_ns_x72": delta,
        "descriptive_excess_ppm": round(Fraction(10**6 * delta, UNIT * span)),
    }


def timing(profile):
    rows = [
        {
            "label": r["label"],
            "index": r["index"],
            "span_ns": r["span_ns"],
            "width": r["width"],
            "matrix": phase_view(r["roles"], whole=False),
            "triple": phase_view(r["roles"], whole=True),
        }
        for r in profile
    ]
    by_width = {}
    for key in ["pair55", "other", *sorted({r["label"] for r in rows})]:
        if key in ("pair55", "other"):
            group = [r for r in rows if (r["width"] == 110) == (key == "pair55")]
        else:
            group = [r for r in rows if r["label"] == key]
        by_width[key] = {
            clock: summarize(group, clock) for clock in ("matrix", "triple")
        }
    need(
        len(rows) == 76
        and len({(r["label"], r["index"]) for r in rows}) == 76
        and by_width["pair55"]["matrix"]["count"] == 12,
        "missing blocks",
    )
    return {
        "markers": rows,
        "blocks": by_width,
        "http_bound": None,
        "cause_confirmed": False,
    }


def occupied(columns):
    need(type(columns) is list and len(columns) == 405, "wrong layout")
    seams, tails = columns[:149], columns[149:]
    need(
        all(type(v) is int and 0 <= v < 256 for v in seams)
        and sorted(seams) == seams
        and all(v is None or type(v) is int and v == e for e, v in enumerate(tails)),
        "wrong labels",
    )
    # Expert 0 is a valid, active label. Padding is exclusively None.
    labels_seen = [v for v in columns if v is not None]
    return len(labels_seen), len(set(labels_seen))


def bounded(lower, upper):
    need(
        len(lower) == len(upper) == 39
        and all(a <= b for a, b in zip(lower, upper, strict=True)),
        "inverted bounds",
    )
    return {
        "minimum": matched(lower[:4] + upper[4:]),
        "maximum": matched(upper[:4] + lower[4:]),
    }


def route_test(raw):
    need(
        all(
            sha(raw[k]) == origin.PINS[k]
            for k in ("routes158.json", "bounds158.json", "origin157.json")
        ),
        "unbound route inventory",
    )
    proof = json.loads(raw["bounds158.json"])
    need(
        proof["labels"]
        == json.loads(raw["origin157.json"])["route_capture"]["routes.json"]
        == labels.LABELS
        and proof["timing"] is None
        and proof["transfer"] is False,
        "mixed studies",
    )
    runs = []
    for (half, index, cols), row in zip(
        labels.layers(raw["routes158.json"]), proof["rows"], strict=True
    ):
        count, experts = occupied(cols)
        need(
            (half, index, count, experts)
            == (row["half"], row["index"], row["active"], row["busy"]),
            "route mismatch",
        )
        if index % 39 == 0:
            runs.append(
                {
                    "half": half,
                    "seed": (13 if half == "train" else 16) + index // 39,
                    "j16": [],
                    "experts": [],
                    "min8": [],
                    "max8": [],
                }
            )
        for name, value in zip(
            ("j16", "experts", "min8", "max8"),
            (count, experts, row["lower"], row["upper"]),
            strict=True,
        ):
            runs[-1][name].append(value)
    need([r["seed"] for r in runs] == list(range(13, 19)), "missing route runs")
    for run in runs:
        run["j16_comparison"] = matched(run["j16"])
        run["expert_comparison"] = matched(run["experts"])
        run["j8_bounds"] = bounded(run["min8"], run["max8"])
    return {
        "runs": runs,
        "columns": 405,
        "prompt": 298,
        "timing": None,
        "linked_to_v77": False,
        "cause_confirmed": False,
        "label_source": labels.LABELS,
    }
