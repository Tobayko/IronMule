"""Audit only logical work. No cache hit, latency or arithmetic result is inferred."""

from __future__ import annotations

from collections import Counter

from ironmule import expert_locality as cache
from ironmule import expert_tiles

from . import expert_fold_build as build
from .dream_match import need


def tiled(row, width):
    """Match the firm bounds independently per expert and identify cold rows."""
    table = cache.slots(row, width)
    n = expert_tiles.size(row)
    need(len(table) == 256 + (n * 8 + width - 1) // width, "wrong grid size")
    labels, lengths = [], []
    cursor = 0
    # Sorting by the input position is insufficient when several empty experts
    # own the same position. Track both the expert and its original interval.
    offsets = []
    for c in row:
        offsets.append(cursor)
        cursor += c
    visited = [0] * len(row)
    for expert, start, end in table:
        lo = offsets[expert]
        need(lo <= start <= end <= lo + row[expert] and start == lo + visited[expert]
             and end - start <= width, "invalid expert span")
        visited[expert] += end - start
        labels.append(expert if end > start else None)
        if end > start:
            lengths.append(end - start)
    need(tuple(visited) == row and len(lengths) == sum((k + width - 1) // width for k in row),
         "lost input or unexpected tile")
    return tuple(labels), lengths


def count(row):
    n = expert_tiles.size(row)
    need(2 <= n <= 512, "unsupported row count")
    source = 8 if n <= 256 else 16
    change = source == 8 and n > 8
    width = 16 if change else source
    old, before = tiled(row, source)
    new, after = tiled(row, width)
    padded = len(before) * source
    wide = len(after) * width
    adaptive = sum(8 if v <= 8 else 16 for v in after) if change else wide
    need(sum(before) == sum(after) == n * 8 and padded == adaptive <= wide and len(before) >= len(after)
         and len(old) >= len(new), "fold work invariant")
    charges = {
        "maps": 1, "eligible": int(change), "fewer_reads": int(len(before) > len(after)),
        "original_tiles": len(before), "candidate_tiles": len(after), "columns": n * 8,
        "original_grid": len(old), "candidate_grid": len(new),
        "original_lanes": padded, "wide_lanes": wide, "candidate_lanes": adaptive,
        "active_blocks_lost": cache.ROWS * (len(before) - len(after)),
        "weight_bytes_removed": cache.ROWS * cache.SLAB_BYTES * (len(before) - len(after)),
        "descriptor_bytes_removed": (len(old) - len(new)) * 16,
        "unique_slabs": sum(c > 0 for c in row) * cache.ROWS,
    }
    # This applies to one DRAM-independent model of weight-slab LRU. A
    # changed traversal, partial residency or unrelated work can falsify it.
    comparisons = {}
    for mode in cache.SCHEDULES:
        left, right = cache.sequence(old, mode), cache.sequence(new, mode)
        need(set(left) == set(right) and len(set(left)) == charges["unique_slabs"], "lost slab")
        comparisons[mode] = []
        for capacity in cache.CAPACITIES:
            a = cache.misses(left, capacity)
            b = cache.misses(right, capacity) if change else a
            need(charges["unique_slabs"] <= a <= len(left) and charges["unique_slabs"] <= b <= len(right),
                 "unreachable miss count")
            comparisons[mode].append((a, b))
    return charges, comparisons


def report(rows):
    results = {}
    for group, row in rows:
        work, cache_cases = count(row)
        counts, loads = results.setdefault(group, (Counter(), []))
        counts.update(work)
        loads.append({"loads": cache_cases, "potential_reads": work["original_tiles"] * cache.ROWS,
                      "unique_slabs": work["unique_slabs"]})
    summaries = {}
    for group, (counts, observations) in results.items():
        stats = cache.summarize(observations)
        # Reuse the common LRU accumulator but distinguish a change to the
        # grid from permuting the same set of tiles.
        for cases in stats["scenarios"].values():
            for case in cases.values():
                case["fold"] = case.pop("adjacent")
        summaries[group] = {
            "work": dict(counts), "sensitivity": stats["scenarios"], "regressions": stats["regressions"],
        }
    need(all(summaries[k]["work"]["weight_bytes_removed"] > 0 for k in ("serial_149", "old_pairs")),
         "no reduction on the two primary shapes")
    return summaries


def inputs():
    rows = build.samples()
    groups = report(rows)
    return {
        "groups": groups, "post_hoc": True, "slab_bytes": cache.SLAB_BYTES, "row_blocks": cache.ROWS,
        "maps": len(rows), "scenarios": len(rows) * len(cache.SCHEDULES) * len(cache.CAPACITIES),
        "regressions": sum(r["regressions"] for r in groups.values()), "device_time": None,
        "weights": "requested before caching", "issues": "hypothetical order", **build.maps.study.DENY,
    }
