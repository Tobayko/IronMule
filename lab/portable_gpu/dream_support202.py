"""Use measured ranks to test fixture coverage and real ownership changes."""

from collections import Counter
from itertools import combinations

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_cross197 as cross
from . import dream_support201 as source
from .dream_match import need

METRICS = ("experts", "peak", "full", "active", "pairs")


def rotation(picks, n, j):
    """Predict stable compaction after exchanging two equal-sized physical slots.

    Destination indices are token-major. Each expert's old right segment
    now precedes its left segment. Subtract or add half the slots.
    """
    need(
        n % 2 == 0
        and len(picks) == 8 * n
        and type(picks) is bytes
        and all(len(set(picks[i : i + 8])) == 8 for i in range(0, len(picks), 8)),
        "bad source ranks",
    )
    table, dst = cross.vectors.arrays(picks, j)
    offset = len(picks) // 2
    new = []
    start = 0
    for end in table[-256:, 2].tolist():
        segment = dst[start:end].tolist()
        new.extend(d - offset for d in segment if d >= offset)
        new.extend(d + offset for d in segment if d < offset)
        start = end
    return table, np.asarray(new, dtype="<i4")


def validate_swap(before, after, n, j):
    """An unchanged histogram alone never authorizes reuse of an index map."""
    guess, rotated = rotation(before, n, j)
    _, old = cross.vectors.arrays(before, j)
    real, actual = cross.vectors.arrays(after, j)
    half = 4 * n
    logical = before[half:] + before[:half]
    changed = sum(x != y for x, y in zip(logical, after, strict=True))
    direct = np.argsort(np.frombuffer(after, dtype="u1"), kind="stable")
    need(np.array_equal(direct, actual), "incorrect destination")
    same_table = np.array_equal(guess, real)
    same_order = np.array_equal(rotated, actual)
    # Check every position of the dense inverse separately from the forward.
    inverse = np.empty_like(actual)
    inverse[actual] = np.arange(len(actual))
    valid = not changed and same_table and same_order
    if not changed:
        need(
            valid and np.array_equal(inverse[rotated], np.arange(len(actual))),
            "broken composition",
        )
    return {
        "changed": changed,
        "same_table": same_table,
        "rotation": same_order,
        "stale_wrong": int(np.count_nonzero(old != actual)),
        "valid": valid,
        "target": sha(actual.tobytes()),
        "prediction": sha(rotated.tobytes()),
    }


def record(p, n, j):
    fixed, active, _, cost = cross.describe(p, n, j)
    return {
        **cost,
        "full": fixed["full"],
        "mixed": len(fixed["mixed_slots"]),
        "shared": len(fixed["shared"]),
        "hist": sha(encode(sorted(Counter(p).values()))),
        "assignment": sha(encode(sorted(active))),
        "ranks": sha(p),
    }


def support(rows, arms):
    values = [row["cost"] for row in rows]
    comparisons = Counter()
    for x, y in combinations(rows, 2):
        a, b = x["cost"], y["cost"]
        same = x["layer"] == y["layer"]
        comparisons["total"] += 1
        comparisons["same_layer"] += int(same)
        if all(a[k] == b[k] for k in ("experts", "peak", "full")):
            comparisons["matched"] += 1
            for key, other in (("pairs", "active"), ("active", "pairs")):
                if a[key] != b[key] and a[other] == b[other]:
                    comparisons[key] += 1
                    comparisons["same_layer_" + key] += int(same)
    templates = arms[0]["cells"]
    baseline = [{**a, "full": arms[0]["controls"]["full"]} for a in templates]

    def ranges(items):
        return {
            k: [min(v[k] for v in items), max(v[k] for v in items)] for k in METRICS
        }

    def signature(v):
        return tuple(v[k] for k in METRICS)

    return {
        "real": ranges(values),
        "fixture": ranges(baseline),
        "distinct": len({v["hist"] for v in values}),
        "hits": sum(signature(v) in map(signature, baseline) for v in values),
        "comparisons": {
            k: comparisons[k]
            for k in (
                "total",
                "same_layer",
                "matched",
                "pairs",
                "active",
                "same_layer_pairs",
                "same_layer_active",
            )
        },
    }


def outcomes(proof, mode, rep):
    records = [
        v["arms"]
        for v in proof["observations"]
        if v["key"][0] == mode and v["key"][-1] == rep
    ]
    need(len(records) == 4, "incomplete factorial")
    report = {}
    for arm in source.audit.panel.ARMS:
        values = [row[arm] for row in records]
        same = [
            v
            for v in values
            if not any(v["changed_ranks"]) and not v["changed_final_ids"]
        ]
        report[arm] = {
            "rank_equal": len(same),
            "rank_equal_but_stock_changed": sum(
                x["stock"]["distributions"] > 0 for x in same
            ),
            "rank_equal_but_full_changed": sum(
                x["full"]["distributions"] > 0 for x in same
            ),
            "rank_equal_but_stock_argmax_changed": sum(
                x["stock"]["argmax"] > 0 for x in same
            ),
            "rank_equal_but_full_argmax_changed": sum(
                x["full"]["argmax"] > 0 for x in same
            ),
        }
    return report


def analyze(data, proof, designs):
    measured = source.unpack(data, proof)
    report = {}
    for mode, (n, j) in source.SHAPES.items():
        template = [r["arms"] for r in designs if r["n"] == n and r["width"] == j]
        need(len(template) == 1, "missing fixture")
        rows = []
        for i, k in source.PAIRS:
            for layer in range(3):
                a, b = (measured[mode, i, k, rep][layer] for rep in (0, 1))
                checks = [validate_swap(u, v, n, j) for u, v in ((a, b), (b, a))]
                rows.append(
                    {
                        "pair": [i, k],
                        "layer": layer,
                        "cost": record(a, n, j),
                        "swap": checks,
                    }
                )
        checks = [c for row in rows for c in row["swap"]]
        report[mode] = {
            "n": n,
            "j": j,
            "primary": rows,
            "support": support(rows, template[0]),
            "directions": len(checks),
            "valid": sum(v["valid"] for v in checks),
            "unchanged_scatter_wrong": sum(v["stale_wrong"] > 0 for v in checks),
            "stale_mismatches": sum(v["stale_wrong"] for v in checks),
            "outputs": [outcomes(proof, mode, rep) for rep in (0, 1)],
        }
    return report
