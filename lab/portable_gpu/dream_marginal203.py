"""Generate offline tests matching observed count multisets, never model outputs."""

from collections import Counter
from itertools import islice, pairwise, permutations, product

from ironmule._experience_store import encode, sha

from . import dream_support203 as search
from .dream_match import need

cross = search.cross
LIMIT = 4096


def factors(hist, j):
    """Small disjoint pairs, with one full-tile crossing in the first factor."""
    values = sorted(hist)
    peak = max(values)
    gain = []
    flat = []
    increase = []
    for a, b in product(values, repeat=2):
        if a < 2 or b >= peak or a % j == 1 or (b + 1) % j == 0 or a % j == 0:
            continue
        if b % j == 0:
            gain.append((a, b))
        else:
            flat.append((a, b))
            if b - a + 1 == j:
                increase.append((a, b))
    # Restrict to cancelling transfers and exchanging partial lengths.
    first = sorted(
        ((a, b) for a, b in product(gain, flat) if a[1] + b[1] + 2 == a[0] + b[0]),
        key=lambda v: sum(v[0] + v[1]),
    )
    second = sorted(product(increase, repeat=2), key=lambda v: sum(v[0] + v[1]))
    for (a, b), (c, d) in product(first, second):
        if Counter(a + b + c + d) <= hist:
            yield a, b, c, d


def locations(ids):
    """Four disjoint physically consecutive ID pairs, preserving the active set."""
    found = []
    for i, (a, b) in enumerate(pairwise(ids)):
        if b == a + 1 and (not found or i > found[-1] + 1):
            found.append(i)
            if len(found) == 4:
                return found
    return None


def plan(counts, n, j):
    ids = sorted(counts)
    loc = locations(ids)
    if loc is None or max(counts.values()) <= j:
        return None, 0
    attempts = 0
    hist = Counter(counts.values())
    for quartet in islice(factors(hist, j), LIMIT):
        attempts += 1
        left = hist - Counter(v for pair in quartet for v in pair)
        lengths = [0] * len(ids)
        free = set(range(len(ids))) - {i + d for i in loc for d in (0, 1)}
        for index, c in zip(sorted(free), sorted(left.elements()), strict=True):
            lengths[index] = c
        # Put one T and one C move on either side of the midpoint.
        for order in permutations(range(4)):
            if (order[0] < 2) == (order[1] < 2):
                continue
            for i, k in zip(loc, order, strict=True):
                lengths[i : i + 2] = quartet[k]
            split = sum(lengths[: loc[2]])
            if max(split, sum(lengths[loc[2] : loc[3] + 2])) > n // 2:
                continue
            starts = [sum(lengths[:i]) for i in loc]
            for k, offset in zip(order, starts, strict=True):
                a, b = quartet[k]
                old = cross.occupy(offset, a, b, j)
                new = cross.occupy(offset, a - 1, b + 1, j)
                if not (old <= new and len(new) == len(old) + int(k == 0)):
                    break
            else:
                edits = [
                    (ids[i], k // 2, pos + quartet[k][0] - 1)
                    for i, k, pos in zip(loc, order, starts, strict=True)
                ]
                return (ids, lengths, n // 2 - split, edits), attempts
    return None, attempts


def emit(recipe, n):
    ids, lengths, offset, edits = recipe
    flat = bytes(e for e, c in zip(ids, lengths, strict=True) for _ in range(c))
    need(len(flat) == 8 * n and 0 <= offset < n, "bad recipe")
    group = []
    for factors_on in cross.CELLS:
        ranks = bytearray(len(flat))
        for index, e in enumerate(flat):
            ranks[8 * ((offset + index) % n) + index // n] = e
        for e, axis, index in edits:
            pos = 8 * ((offset + index) % n) + index // n
            need(ranks[pos] == e, "bad edit")
            ranks[pos] += factors_on[axis]
        group.append(bytes(ranks))
    return tuple(group)


def verify(group, observed, n, j):
    need(
        type(group) is tuple and len(group) == 4 and len(observed) == 8 * n,
        "missing cell",
    )
    a, b = Counter(observed), Counter(group[0])
    need(
        set(a) == set(b) and sorted(a.values()) == sorted(b.values()),
        "different marginal",
    )
    stats = [cross.describe(p, n, j) for p in group]
    base, c, t, both = stats
    need(
        search.valid(base, t, 1, 0)
        and search.valid(base, c, 0, 2 * j)
        and search.valid(c, both, 1, 0)
        and search.valid(t, both, 0, 2 * j),
        "broken control",
    )
    moves = []
    for arm in (2, 1):
        diff = [
            i
            for i, (u, v) in enumerate(zip(group[0], group[arm], strict=True))
            if u != v
        ]
        need(
            len(diff) == 2
            and diff[0] < 4 * n <= diff[1]
            and all(group[arm][i] == group[0][i] + 1 for i in diff),
            "unbalanced movement",
        )
        moves.extend(diff)
    need(
        len({p // 8 for p in moves}) == 4
        and len({group[0][i] + k for i in moves for k in (0, 1)}) == 8
        and all(group[3][i] == e + int(i in moves) for i, e in enumerate(group[0])),
        "combined transfer",
    )
    return {
        "ranks": [sha(p) for p in group],
        "cells": [s[-1] for s in stats],
        "controls": base[0],
        "changed_baseline_ranks": sum(
            x != y for x, y in zip(group[0], observed, strict=True)
        ),
        "changed_id_counts": sum(a[k] != b[k] for k in a),
    }


def construct(picks, n, j):
    cross.describe(picks, n, j)
    counts = Counter(picks)
    recipe, attempts = plan(counts, n, j)
    result = {
        "source": sha(picks),
        "attempts": attempts,
        "synthetic": True,
        "model_used": False,
    }
    if not recipe:
        return {
            **result,
            "status": "peak_at_most_tile"
            if max(counts.values()) <= j
            else "no_witness_in_family",
        }
    group = emit(recipe, n)
    return {
        **result,
        "status": "matched",
        "recipe": sha(encode(recipe)),
        **verify(group, picks, n, j),
    }


def study(data, proof):
    selections = search.source.unpack(data, proof)
    report = {}
    for mode, (n, j) in search.source.SHAPES.items():
        rows = []
        for i, k in search.source.PAIRS:
            for layer in range(3):
                picks = selections[mode, i, k, 0][layer]
                rows.append({"pair": [i, k], "layer": layer, **construct(picks, n, j)})
        report[mode] = {
            "entries": rows,
            "outcomes": dict(Counter(r["status"] for r in rows)),
        }
    return report
