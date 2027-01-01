"""Audit the fixed-order cache invariant and expose its limit under reordering."""

from __future__ import annotations

import random
from collections import Counter

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import expert_fold_subset as subset
from .dream_match import need

parity = subset.parity
joint = subset.joint
MODES = (*cache.SCHEDULES, *parity.EXTRA, "shuffled")


def certificate(original, changed):
    """Certify a projection of the original stream before any choice of issue order."""
    need(len(original) == len(changed) and original, "different grid")
    need(all(k is None or type(k) is int and 0 <= k < 256 for seq in (original, changed) for k in seq),
         "invalid expert label")
    need(all(b is None or b == a for a, b in zip(original, changed, strict=True)), "moved survivor")
    before, after = (Counter(k for k in labels if k is not None) for labels in (original, changed))
    need(before and before.keys() == after.keys(), "lost expert")
    need(all(before[k] == after[k] or (before[k], after[k]) == (2, 1) for k in before),
         "reuse distance no longer bounded")
    return before.total() - after.total()


def layout(row):
    """Reconstruct by multiplicity, independently of the generated count predicate."""
    size = expert_tiles.size(row)
    width = 8 if size <= 256 else 16
    slots = cache.slots(row, width)
    original = tuple(e if high > low else None for e, low, high in slots)
    if not 9 <= size <= 256:
        return original, original
    collapse = {key for key, count in Counter(original).items() if key is not None and count == 2}
    seen = set()
    changed = []
    for key in original:
        changed.append(None if key in collapse and key in seen else key)
        seen.add(key)
    return original, tuple(changed)


def streams(a, b, mode, seed):
    if mode == "shuffled":
        # Shuffle all grid locations (including holes) exactly once.
        # Reusing a seed on two different *live* lengths would move work.
        ix = list(range(len(a) * cache.ROWS))
        random.Random(seed).shuffle(ix)

        def positions(labels):
            return tuple((labels[i // cache.ROWS], i % cache.ROWS) for i in ix
                         if labels[i // cache.ROWS] is not None)
        return positions(a), positions(b)
    if mode in parity.EXTRA:
        def issue(labels):
            return cache.sequence(tuple(v for q in range(mode) for v in labels[q::mode]), "linear")
        return issue(a), issue(b)
    return cache.sequence(a, mode), cache.sequence(b, mode)


def challenge():
    """Changed issue order can violate the bound even in the same toy model."""
    row = (24,) * 7 + (12, 12) + (0,) * 247
    a, b = layout(row)
    need(certificate(a, b) == 2, "wrong challenge")
    x, y = streams(a, b, "linear", 0)
    z, t = streams(a, b, "row_first", 0)
    counts = [cache.misses(s, 1) for s in (x, y, z, t)]
    need(counts[1] <= counts[0] < counts[3] <= counts[2], "expected a cross-order regression")
    return {"capacity": 1, "linear": counts[:2], "row_first": counts[2:], "changed_order_loss": counts[3] - counts[0]}


def inputs():
    return (joint.base.samples() + list(joint.cross.synthetic()) + parity.fresh() + subset.fresh())


def audit():
    rows = inputs()
    need(len(rows) == 798, "incomplete panels")
    work = {}
    stats = {str(k): Counter() for k in MODES}
    for i, (group, row) in enumerate(rows):
        if i >= 378:
            group = ("challenge" if i >= 678 else "stress") + "_" + group
        a, b = layout(row)
        removed = certificate(a, b)
        n = expert_tiles.size(row)
        eligible = 9 <= n <= 256
        count = sum(x is not None for x in a)
        full = sum((x + 15) // 16 for x in row) if eligible else count
        need(removed == (sum(9 <= x <= 16 for x in row) if eligible else 0)
             and count - removed >= full, "impossible savings")
        group_totals = work.setdefault(group, Counter())
        group_totals.update(maps=1, stock=count, subset=count - removed, full=full, removed=removed,
                            forgone=count - removed - full, changed=int(removed > 0))
        for mode in MODES:
            x, y = streams(a, b, mode, 87773 + i)
            need(len(x) - len(y) == removed * cache.ROWS and set(x) == set(y), "bad slab reduction")
            stat = stats[str(mode)]
            for c in cache.CAPACITIES:
                delta = cache.misses(x, c) - cache.misses(y, c)
                need(delta >= 0, "counterexample to projection")
                stat.update(better=int(delta > 0), tie=int(delta == 0), worse=int(delta < 0), saved=delta)
    cases = len(rows) * len(cache.CAPACITIES)
    need(all(v["better"] + v["tie"] + v["worse"] == cases for v in stats.values()) and
         all(work[k]["removed"] for k in ("serial_149", "old_pairs")), "no improvement on primary groups")
    return {
        "maps": len(rows), "inputs": sha(encode(rows)), "scenarios": cases * len(stats),
        "work": work, "summary": stats, "challenge": challenge(),
        "assumption": "cold fully associative slab LRU with identical physical-slot permutation",
        "device_time": None, "post_hoc": True, **joint.base.maps.study.DENY,
    }


if __name__ == "__main__":
    print(encode(audit()).decode(), end="")
