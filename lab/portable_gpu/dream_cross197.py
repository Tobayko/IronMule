"""Construct disjoint diagnostic interventions, never override model routing."""

from collections import Counter
from itertools import pairwise, product

from ironmule._experience_store import encode, sha

from . import dream_cohort193 as cohort
from . import dream_vectors182 as vectors
from .dream_match import need

MODES = ("base", "rows", "names")
CELLS = tuple(product(range(2), repeat=2))
EXTRA = ((37, 8), (83, 8), (117, 8), (91, 16), (257, 16))


def shapes(raw):
    ref = cohort.reader.cov.routes._reference(raw)
    known = Counter(
        (s["prompt"], wave["width"])
        for wave in ref["waves"].values()
        for s in wave["full_shapes"]
        if not s["decode"]
    )
    need(
        sum(known.values()) == 76
        and len(known) == 11
        and known[110, 8] == 12
        and not set(known).intersection(EXTRA),
        "unrecognized prompt shapes",
    )
    return sorted(known), list(EXTRA)


def chunks(n, peak):
    q, r = divmod(n, peak)
    return [peak] * q + ([r] if r else [])


def occupy(offset, a, b, j):
    """Occupied seam or overflow keys, with relative expert number."""
    result = set()
    for e, count in enumerate((a, b)):
        end = offset + count
        for start in range(offset, end, j):
            seam = (start + j - 1) // j
            result.add((e, seam if seam * j < min(start + j, end) else -1))
        offset = end
    return result


def placement(n, j):
    # A boundary moves left by one. The pair count changes by b-a+1.
    # Effects +4 and -4 cancel. Both 2 -> J+1 moves add J each.
    changes = ((j - 3, j, 0, 1), (7, 2, 1, 0), (2, j + 1, 0, 0), (2, j + 1, 1, 0))
    cut = n // 2
    used = set()
    bands = {}
    for index, (a, b, side, gain) in enumerate(changes):
        start, stop = (cut, n) if side else (0, cut)
        found = False
        for rank in range(8):
            if rank in bands:
                continue
            for row in range(start, stop - a - b + 1):
                if row + a - 1 in used:
                    continue
                old = occupy(rank * n + row, a, b, j)
                new = occupy(rank * n + row, a - 1, b + 1, j)
                if old <= new and len(new) - len(old) == gain:
                    bands[rank] = (row, a, b, index // 2)
                    used.add(row + a - 1)
                    found = True
                    break
            if found:
                break
        need(found, "no matched placement")
    return bands


def quartet(n, j, mode):
    """Keep one contiguous expert interval per rank. No interval wraps a token."""
    need(
        type(j) is int
        and j in (8, 16)
        and type(n) is int
        and 2 * (2 * j - 3) <= n <= 298
        and mode in MODES,
        "unsupported diagnostic shape",
    )
    bands = placement(n, j)
    # Reserve two identical filler bands for the pure expert-ID permutation.
    blanks = [i for i in range(8) if i not in bands][-2:]
    result = []
    peak = j + 3
    for cell in CELLS:
        ranks = []
        expert = 0
        for rank in range(8):
            if rank in bands:
                row, a, b, factor = bands[rank]
                move = cell[factor]
                counts = (
                    chunks(row, peak)
                    + [a - move, b + move]
                    + chunks(n - row - a - b, peak)
                )
            else:
                counts = chunks(n, peak)
            need(sum(counts) == n and expert + len(counts) <= 256, "expert capacity")
            ranks.append(
                bytes(expert + i for i, c in enumerate(counts) for _ in range(c))
            )
            expert += len(counts)
        if mode == "names":
            first, last = blanks
            ranks[first], ranks[last] = ranks[last], ranks[first]
        rows = list(zip(*ranks, strict=True))
        if mode == "rows":
            # The transferred token must remain the last of its old
            # group and the first of its new one under stable compaction.
            cuts = {0, n // 2, n}
            for start, a, _, _ in bands.values():
                cuts.update((start + a - 1, start + a))
            edges = sorted(cuts)
            for x, y in pairwise(edges):
                rows[x:y] = reversed(rows[x:y])
        result.append(bytes(e for row in rows for e in row))
    return tuple(result)


def describe(picks, n, j):
    need(type(picks) is bytes and len(picks) == 8 * n, "incorrect rank size")
    rows = [list(picks[k : k + 8]) for k in range(0, len(picks), 8)]
    table, dst = vectors.arrays(picks, j)
    tiles = table.tolist()
    cost = cohort.features(rows, tiles, j)
    active = {(slot, e) for slot, (e, a, b, _) in enumerate(tiles) if a < b}
    lengths = sorted(b - a for _, a, b, _ in tiles if a < b)
    order = dst.tolist()
    split = 8 * (n // 2)
    mixed = [
        k
        for k, (_, a, b, _) in enumerate(tiles)
        if a < b and order[a] < split <= order[b - 1]
    ]
    ids = sorted(set(picks))
    fixed = {
        "ids": sha(encode(ids)),
        "peak": cost["peak"],
        "full": lengths.count(j),
        "mixed_slots": mixed,
        "shared": sorted(set(picks[:split]) & set(picks[split:])),
        "scatter": sha(dst.tobytes()),
    }
    return fixed, active, lengths, cost


def validate(group, n, j):
    need(type(group) is tuple and len(group) == 4, "incomplete design")
    stats = [describe(picks, n, j) for picks in group]
    fixed, original, _, baseline = stats[0]
    need(
        all(row[0] == fixed for row in stats) and fixed["peak"] == j + 3,
        "changed controls",
    )
    changes = []
    for arm in (2, 1):
        diff = [
            i
            for i, (a, b) in enumerate(zip(group[0], group[arm], strict=True))
            if a != b
        ]
        need(
            len(diff) == 2
            and diff[0] // 8 < n // 2 <= diff[1] // 8
            and all(group[arm][i] == group[0][i] + 1 for i in diff),
            "unbalanced intervention",
        )
        changes.append(diff)
    t, c = changes
    need(
        len({p // 8 for p in t + c}) == 4
        and len({group[0][i] + k for i in t + c for k in range(2)}) == 8
        and all(group[3][i] == v + int(i in t + c) for i, v in enumerate(group[0])),
        "dependent interventions",
    )
    need(original < stats[2][1], "lost active slot")
    for (tiles, pairs), (_, active, lengths, cost) in zip(CELLS, stats, strict=True):
        need(
            cost["active"] == baseline["active"] + tiles
            and cost["pairs"] == baseline["pairs"] + 2 * j * pairs
            and lengths == stats[2 * tiles][2]
            and active == stats[2 * tiles][1],
            "coupled factors",
        )
    return {
        "controls": fixed,
        "changes": changes,
        "added": list(next(iter(stats[2][1] - original))),
        "cells": [r[3] for r in stats],
        "inputs": [sha(p) for p in group],
    }


def design(n, j):
    groups = [quartet(n, j, k) for k in MODES]
    base = groups[0]
    summary = [validate(group, n, j) for group in groups]
    for index, group in enumerate(groups[1:], 1):
        need(
            summary[index]["cells"] == summary[0]["cells"]
            and summary[index]["controls"]["scatter"]
            != summary[0]["controls"]["scatter"]
            and all(
                Counter(a) == Counter(b) and a != b
                for a, b in zip(base, group, strict=True)
            ),
            "failed negative control",
        )
    need(len({s["controls"]["scatter"] for s in summary}) == 3, "repeated layout")
    return groups, summary
