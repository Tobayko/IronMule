"""Identify the excess issued work relative to the frozen standalone route."""

from collections import Counter

from ironmule import expert_residual as solver
from ironmule import expert_table
from ironmule._experience_store import encode, sha

from . import dream_address551_projection as projection
from .dream_match import need
from .dream_pairs494_counters import get, same


def isolate(view, inputs, workloads):
    baseline = view["comparisons"]["x_sg6"]
    widths = view["widths"]
    shapes = {
        ("pair" if i > 8 else "single", i): r["trial"] for i, r in enumerate(widths)
    }
    shapes.update({("parent", i): r["parent"] for i, r in enumerate(widths)})
    rows = []
    maps = {}
    ordered = {}
    for h, a, b in zip(workloads, inputs["plain"], inputs["tagged"], strict=True):
        counts = Counter()
        for _, lo, hi, d in expert_table.reference(h):
            if d <= 8:
                counts[8 + d if d > 0 else hi - lo] += 1
        trial = projection.profile.map_cost(h, shapes)
        same({str(k): n for k, n in counts.items()}, trial["widths"])
        need(
            trial["map"] == a["map"] == b["map"] == sha(encode(list(h)))
            and a["ids"] == b["ids"],
            "misattributed work",
        )
        writer = b["metrics"]["issued"] - a["metrics"]["issued"]
        expected = trial["candidate"]["issued"] - trial["parent"]["issued"] + writer
        row = solver.decompose(dict(counts), widths, writer, expected)
        need(
            row.grouped == b["grouped"] == trial["groups"] and not a["grouped"],
            "mismatched groups",
        )
        rows.append(row)
        maps.setdefault(a["map"], row)
        ordered.setdefault(a["ids"], row)
    result = {}
    for name, panel in zip(
        projection.SUBSETS,
        (
            rows[:9],
            rows[:66],
            rows[66:],
            rows,
            list(maps.values()),
            list(ordered.values()),
        ),
        strict=True,
    ):
        observed = baseline[name]
        report = solver.explain(panel)
        need(
            report["issued"] == observed["total"]["delta"]["issued"]
            and report["terms"]["writer"] == observed["producer"]["delta"]["issued"]
            and report["maps"] == observed["total"]["maps"]
            and report["paired"] == observed["total"]["paired"]
            and report["over"] == observed["total"]["outcomes"]["issued"]["more"],
            "unbalanced issue deltas",
        )
        result[name] = report
    return result


def replay(raw):
    workloads = [
        tuple(h) for v in get(raw, "maps481") for block in v["blocks"] for h in block
    ]
    view = get(raw, "census551")
    decision = isolate(view, get(raw, "success511")["responses"], workloads)
    same(decision, get(raw, "isolate552"))
    return decision
