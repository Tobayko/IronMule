"""Repair offline probes locally while preserving their measured count multiset."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_marginal203 as marginal
from .dream_match import need


def relabel(picks, recipe):
    """Match the count prefix that fixes seam occupancy. Leave other IDs alone where possible."""
    ids, lengths, _, edits = recipe
    last = max(e for e, _, _ in edits) + 1
    counts = Counter(picks)
    target = {e: c for e, c in zip(ids, lengths, strict=True) if e <= last}
    remaining = Counter(counts.values())
    remaining.subtract(target.values())
    for e in ids:
        if e not in target and remaining[counts[e]]:
            target[e] = counts[e]
            remaining[counts[e]] -= 1
    free = [e for e in ids if e not in target]
    target.update(zip(free, sorted(remaining.elements()), strict=True))
    unchanged = {e for e in ids if target[e] == counts[e]}
    movable = set(ids) - unchanged
    rename = dict(
        zip(
            sorted(movable, key=lambda e: (counts[e], e)),
            sorted(movable, key=lambda e: (target[e], e)),
            strict=True,
        )
    )
    moved = bytes(rename.get(e, e) for e in picks)
    need(Counter(moved) == target, "failed histogram permutation")
    return moved, target


def align(rows, required):
    """Maximum retained memberships for fixed ordered labels, one per row."""
    need(len(required) <= len(rows), "overfull half")
    best = [[0] * (len(rows) + 1)]
    for k, e in enumerate(required, 1):
        current = [-len(rows) - 1] * k
        for t in range(k, len(rows) + 1):
            current.append(max(current[t - 1], best[-1][t - 1] + int(e in rows[t - 1])))
        best.append(current)
    chosen = []
    k, t = len(required), len(rows)
    while k:
        if t > k and best[k][t - 1] == best[k][t]:
            t -= 1
        else:
            chosen.append((t - 1, required[k - 1]))
            k -= 1
            t -= 1
    need(sum(e in rows[i] for i, e in chosen) == best[-1][-1], "failed alignment")
    return chosen[::-1], best[-1][-1]


def install(rows, desired):
    """Swap a missing membership with one unneeded elsewhere.

    The destination lacks e. Two sets of size eight therefore have at
    least one element in the opposite difference. Desired rows are
    disjoint, so a previously settled label cannot be displaced.
    """
    need(
        all(len(r) == len(set(r)) == 8 for r in rows)
        and len(desired) == len({i for i, _ in desired})
        and all(0 <= i < len(rows) for i, _ in desired),
        "invalid assignment",
    )
    counts = Counter(e for row in rows for e in row)
    goal = Counter(e for _, e in desired)
    need(all(counts[e] == n for e, n in goal.items()), "wrong multiplicity")
    swaps = 0
    for target, e in desired:
        if e in rows[target]:
            continue
        donor = next(k for k, r in enumerate(rows) if e in r and (k, e) not in desired)
        left = rows[donor]
        right = rows[target]
        candidates = [(v in goal, i) for i, v in enumerate(right) if v not in left]
        # Never destroy another already-correct desired membership.
        k = left.index(e)
        j = min(candidates)[1]
        left[k], right[j] = right[j], left[k]
        swaps += 1
    need(
        all(e in rows[i] for i, e in desired)
        and all(len(set(r)) == 8 for r in rows)
        and Counter(e for row in rows for e in row) == counts,
        "incomplete repair",
    )
    return swaps


def repair(picks, n, j, recipe):
    moved, target = relabel(picks, recipe)
    rows = [list(moved[i : i + 8]) for i in range(0, len(moved), 8)]
    edits = recipe[-1]
    needed = []
    matched = 0
    for side in range(2):
        labels = []
        for e, _, _ in edits[2 * side : 2 * side + 2]:
            labels.extend([e] * target[e] + [e + 1] * target[e + 1])
        start = side * n // 2
        assigned, hits = align(rows[start : start + n // 2], labels)
        needed.extend((i + start, e) for i, e in assigned)
        matched += hits
    swaps = install(rows, needed)
    need(swaps <= len(needed) - matched, "excessive exchanges")
    base = bytes(e for r in rows for e in r)
    group = []
    for cell in marginal.cross.CELLS:
        out = bytearray(base)
        for e, axis, _ in edits:
            out[base.rindex(e)] += cell[axis]
        group.append(bytes(out))
    info = {
        "assigned": len(needed),
        "matched": matched,
        "swaps": swaps,
        "relabel_changes": sum(x != y for x, y in zip(picks, moved, strict=True)),
    }
    return tuple(group), info


def study(data, proof, baseline):
    source = marginal.search.source
    selections = source.unpack(data, proof)
    report = {}
    for mode, (n, j) in source.SHAPES.items():
        rows = []
        expected = [(i, k, b) for i, k in source.PAIRS for b in range(3)]
        for (i, k, b), old in zip(expected, baseline[mode]["entries"], strict=True):
            original = selections[mode, i, k, 0][b]
            need(
                old["source"] == sha(original)
                and old["pair"] == [i, k]
                and old["layer"] == b,
                "unrelated assignment",
            )
            if old["status"] != "matched":
                need(
                    old["status"] == "peak_at_most_tile"
                    and max(Counter(original).values()) <= j,
                    "unexplained omission",
                )
                rows.append({"key": [i, k, b], "status": old["status"]})
                continue
            recipe, _ = marginal.plan(Counter(original), n, j)
            need(sha(encode(recipe)) == old["recipe"], "different construction")
            group, changes = repair(original, n, j, recipe)
            info = marginal.verify(group, original, n, j)
            need(info["cells"] == old["cells"], "inconsistent changes")
            rows.append(
                {
                    "key": [i, k, b],
                    "status": "synthetic",
                    "before": old["changed_baseline_ranks"],
                    "before_ids": old["changed_id_counts"],
                    **changes,
                    **info,
                }
            )
        good = [v for v in rows if v["status"] == "synthetic"]
        report[mode] = {
            "entries": rows,
            "summary": {
                "matched": len(good),
                "lower": sum(v["before"] > v["changed_baseline_ranks"] for v in good),
                "before": sum(v["before"] for v in good),
                "after": sum(v["changed_baseline_ranks"] for v in good),
                "total": 8 * n * len(good),
                "timing_eligible": False,
            },
        }
    return report
