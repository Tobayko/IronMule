"""Look up the selected diagnostic interval in an older, separately instrumented study."""

from collections import Counter
from itertools import pairwise
from statistics import median

from ironmule._experience_store import sha

from . import dream_tail113_memory as archive
from .dream_match import need

LESSON = "e4832430664ec9ec90f51011c3d7cfc5f359f284c3a9b93b4e28484493700d3e"


def window(left, right, nodes):
    """Clip each two-worker node envelope. Keep uncovered wall spans explicit."""
    need(left < right, "empty gap")
    family = Counter()
    shapes = Counter()
    cursor = left
    for meta, x, y in nodes:
        start = max(left, min(x[2], y[2]))
        stop = min(right, max(x[3], y[3]))
        if stop <= start:
            continue
        need(start >= cursor, "overlapping spans")
        family["uncovered"] += start - cursor
        op, dtype, k, m = meta[:4]
        name = {
            ("MUL_MAT", "q8_0"): "dense",
            ("MUL_MAT_ID", "q5_K"): "down",
            ("MUL_MAT_ID", "q4_K"): "expert_edges",
        }.get((op, dtype), "other")
        family[name] += stop - start
        shapes[f"{op}/{dtype}/{k}/{m}"] += stop - start
        cursor = stop
    family["uncovered"] += right - cursor
    need(
        family.total() == right - left == shapes.total() + family["uncovered"],
        "missing time",
    )
    return family, shapes


def account(row):
    summary = archive.graph.analyse(row)
    ops = row["ops"]
    need(
        len(ops) == 6 and all(len(w) == 1 for v in ops for w in v), "unexpected replay"
    )
    totals = Counter()
    costs = Counter()
    gaps = []
    for prev, nxt in pairwise(ops):
        left = max(w[0][3] for w in prev)
        right = min(w[0][2] for w in nxt)
        family, shapes = window(left, right, row["graph"])
        totals.update(family)
        costs.update(shapes)
        gaps.append(dict(family))
    need(totals.total() == summary["intermediate_ns"], "lost time")
    return {
        "case": row["case"],
        "mode": row["mode"],
        "prefill_ns": summary["prefill_ns"],
        "interval_ns": totals.total(),
        "family_ns": dict(totals),
        "shape_ns": dict(costs),
        "gaps_ns": gaps,
    }


def shares(rows, key, denominator):
    names = sorted({name for row in rows for name in row[key]})
    return {
        name: median(row[key].get(name, 0) / row[denominator] for row in rows)
        for name in names
    }


def audit(raw, lesson):
    need(
        sha(raw) == archive.PINS["profile113.json"] and sha(lesson) == LESSON,
        "unbound archive",
    )
    advisory = archive.source.PARSE(lesson)
    need(
        advisory["next"] == "pause"
        and advisory["unresolved_interval"] == "between_experts",
        "wrong question",
    )
    panel = archive.source.PARSE(raw)
    rows = [account(v) for v in panel["records"]]
    need(
        [(r["case"], r["mode"]) for r in rows]
        == [
            (case, arm)
            for case in archive.graph.CASES
            for arm in archive.graph.MODES["profile"]
        ],
        "wrong schedule",
    )
    groups = {}
    for mode in (3, 5):
        part = [r for r in rows if r["mode"] == mode]
        groups[str(mode)] = {
            "count": len(part),
            "fraction_of_prefill": median(
                r["interval_ns"] / r["prefill_ns"] for r in part
            ),
            "within_interval": shares(part, "family_ns", "interval_ns"),
            "of_prefill": shares(part, "family_ns", "prefill_ns"),
            "shapes_of_prefill": shares(part, "shape_ns", "prefill_ns"),
        }
    return {
        "source": archive.PINS["profile113.json"],
        "question": LESSON,
        "rows": rows,
        "groups": groups,
        "source_version": 113,
        "post_hoc": True,
        "paired_with_115": False,
        "cause_confirmed": False,
        "service_transfer": None,
        "recommendation": "pause",
        **archive.p.plan.DENY,
    }
