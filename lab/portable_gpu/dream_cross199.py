"""Conditional logical work and a balanced schedule for routing diagnostics."""

from collections import Counter
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_cross197 as cross
from . import dream_reuse173 as geometry
from .dream_match import need

ORDER = ("A", "B", "AA", "B", "A", "AA")


def logical(designs):
    """Fixed grid. Count only the CTAs assigned to nonempty tiles."""
    primary = [r for r in designs if (r["n"], r["width"]) == (110, 8)]
    need(len(primary) == 1 and not primary[0]["extra"], "unbound geometry")
    outputs = []
    for mode, summary in zip(cross.MODES, primary[0]["arms"], strict=True):
        group = cross.quartet(110, 8, mode)
        need(summary == cross.validate(group, 110, 8), "different geometry")
        cells = []
        for picks in group:
            _, active, _, cost = cross.describe(picks, 110, 8)
            row = {"pairs": cost["pairs"], "active": len(active)}
            for role in ("q4", "q5"):
                visits = [
                    (x, y, e, k)
                    for slot, e in sorted(active)
                    for x, y, k in geometry.blocks(role, slot)
                ]
                need(
                    len({(x, y) for x, y, _, _ in visits}) == len(visits),
                    "duplicate block",
                )
                row[role] = {
                    "ctas": len(visits),
                    "block_visits": sum(v[-1] for v in visits),
                    "assignment": sha(encode(visits)),
                }
            cells.append(row)
        for family in ("q4", "q5"):
            a, b, c, d = [v[family] for v in cells]
            need(
                a == b and c == d and c["block_visits"] > a["block_visits"],
                "unexpected work contrast",
            )
        outputs.append(cells)
    need(outputs[0] == outputs[1] == outputs[2], "layout-dependent weight assignment")
    return outputs[0]


def sequences(crossed):
    if crossed:
        return [
            [(start + t * step) % 4 for t in range(5)]
            for start, step in product(range(4), repeat=2)
        ]
    return [[(s + x) % 4 for x in (0, 0, 1, 3, 2)] for _ in range(4) for s in range(4)]


def inventory(rows):
    need(
        type(rows) is list
        and len(rows) == 16
        and all(
            type(r) is list
            and len(r) == 5
            and all(type(x) is int and 0 <= x < 4 for x in r)
            for r in rows
        ),
        "incomplete crossover",
    )
    triples = Counter((k, r[k], r[k + 1]) for r in rows for k in range(4))
    need(
        all(
            Counter(r[k + 1] for r in rows) == dict.fromkeys(range(4), 4)
            for k in range(4)
        )
        and Counter((r[k], r[k + 1]) for r in rows for k in range(4))
        == dict.fromkeys(product(range(4), repeat=2), 4),
        "biased transitions",
    )
    return len(triples)


def contrasts(values):
    """Unscaled sums. Keep both conditional effects and their interaction."""
    a, b, c, d = values
    return {
        "T": [c - a, d - b],
        "C": [b - a, d - c],
        "interaction": a + d - b - c,
        "diagonal": d - a,
    }


def collect(rows, records):
    """Reject missing primers, permutations and duplicate or censored cells."""
    need(inventory(rows) == 64 and rows == sequences(True), "incomplete joint coverage")
    need(type(records) is list and len(records) == len(ORDER) * 80, "incomplete record")
    totals = []
    cursor = 0
    for i, role in enumerate(ORDER):
        sums = [0] * 4
        for line, row in enumerate(rows):
            for col, cell in enumerate(row):
                record = records[cursor]
                cursor += 1
                need(
                    type(record) is list
                    and len(record) == 6
                    and encode(record[:5]) == encode([i, role, line, col, cell])
                    and type(record[-1]) is int
                    and 0 < record[-1] < 2**63,
                    "misbound observation",
                )
                if col:
                    sums[cell] += record[-1]
        totals.append(sums)
    differences = []
    for b, a in ((1, 0), (1, 2), (3, 4), (3, 5)):
        residual = [x - y for x, y in zip(totals[b], totals[a], strict=True)]
        differences.append(
            {
                "trial": b,
                "control": a,
                "residual": residual,
                "effects": contrasts(residual),
            }
        )
    return {
        "sums": totals,
        "comparisons": differences,
        "qualified": False,
        "training_labels": 0,
    }


def synthetic(rows, effects):
    records = []
    for i, role in enumerate(ORDER):
        for line, row in enumerate(rows):
            for col, cell in enumerate(row):
                offset = (101 + 17 * i) * (1 + col) * (1 + (row[col - 1] if col else 0))
                value = 1000 + offset + (effects[cell] if role == "B" else 0)
                records.append([i, role, line, col, cell, value])
    return records


def nuisance(rows):
    # A previous-cell effect concentrated in the first position.
    sums = [0] * 4
    for r in rows:
        sums[r[1]] += r[0]
    return contrasts(sums)


def study(designs):
    rows = sequences(True)
    fixed = sequences(False)
    need(inventory(fixed) == 16 and inventory(rows) == 64, "unexpected coverage")
    need(
        nuisance(fixed) != nuisance(rows) == contrasts([0] * 4), "weak negative control"
    )
    null = collect(rows, synthetic(rows, [0] * 4))
    need(
        all(d["effects"] == contrasts([0] * 4) for d in null["comparisons"]),
        "nuisance leakage",
    )
    injected = [0, -3, 5, -4]
    report = collect(rows, synthetic(rows, injected))
    target = contrasts([16 * x for x in injected])
    need(
        all(d["effects"] == target for d in report["comparisons"]),
        "misestimated interaction",
    )
    # Row effects cannot be removed by this design in general.
    isolated = [rows[0][1:].count(i) for i in range(4)]
    need(contrasts(isolated) != contrasts([0] * 4), "missing limitation")
    return {
        "logical110": logical(designs),
        "rows": rows,
        "order": list(ORDER),
        "triples": [inventory(fixed), inventory(rows)],
        "scheduled_per_pass": 80,
        "nuisance_only": [nuisance(fixed), nuisance(rows)],
        "row_bias_example": contrasts(isolated),
        "artificial_effects": injected,
        "simulation": report,
        "null": null,
        "device_execution": False,
        "cause_confirmed": False,
        "traffic_measured": False,
    }
