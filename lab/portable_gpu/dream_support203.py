"""Enumerate counterfactual neighbors of a measured map. No inference path."""

from collections import Counter, defaultdict
from itertools import pairwise, product
from typing import NamedTuple

from ironmule._experience_store import encode, sha

from . import dream_cross197 as cross
from . import dream_support201 as source
from .dream_match import need


class Move(NamedTuple):
    pos: int
    old: int
    new: int
    pairs: int
    tiles: int
    full: int

    @property
    def literal(self):
        return self.new == self.old + 1


def boundaries(picks, j):
    """Complete for disjoint transfers preserving order and occupied IDs.

    Every occupied expert retains an unchanged occurrence. A moved choice
    cannot pass it. The boundary rows must be strictly ordered, since a
    token cannot select either expert twice.
    """
    need(
        type(picks) is bytes
        and 0 < len(picks) <= 298 * 8
        and len(picks) % 8 == 0
        and type(j) is int
        and j in (8, 16),
        "invalid shape",
    )
    hits = defaultdict(list)
    for i, e in enumerate(picks):
        need(not hits[e] or hits[e][-1] // 8 != i // 8, "duplicate expert")
        hits[e].append(i)
    for e, f in pairwise(sorted(hits)):
        u, v = hits[e][-1], hits[f][0]
        if u // 8 >= v // 8:
            continue
        for pos, src, dst in ((u, e, f), (v, f, e)):
            a, b = len(hits[src]), len(hits[dst])
            if a > 1:
                yield Move(
                    pos,
                    src,
                    dst,
                    b - a + 1,
                    int(b % j == 0) - int(a % j == 1),
                    int((b + 1) % j == 0) - int(a % j == 0),
                )


def apply(picks, changes):
    need(
        len({x for m in changes for x in (m.old, m.new)}) == 2 * len(changes)
        and len({m.pos // 8 for m in changes}) == len(changes),
        "overlapping transfers",
    )
    out = bytearray(picks)
    for m in changes:
        need(0 <= m.pos < len(picks) and picks[m.pos] == m.old, "stale transfer")
        out[m.pos] = m.new
    return bytes(out)


def valid(base, candidate, tiles, pairs):
    fixed, active, lengths, cost = base
    other, mask, sizes, after = candidate
    return (
        fixed == other
        and active <= mask
        and len(mask) == len(active) + tiles
        and after["pairs"] == cost["pairs"] + pairs
        and (tiles > 0 or lengths == sizes)
    )


def axes(picks, n, j, base, moves, tiles, pairs):
    """Use additive disjoint costs as a filter, then recheck the full map."""
    second = defaultdict(list)
    for m in moves:
        if m.pos // 8 >= n // 2:
            second[m.pairs, m.tiles, m.full].append(m)
    for a in moves:
        if a.pos // 8 >= n // 2:
            continue
        for b in second[pairs - a.pairs, tiles - a.tiles, -a.full]:
            if len({a.old, a.new, b.old, b.new}) < 4:
                continue
            desc = cross.describe(apply(picks, (a, b)), n, j)
            if valid(base, desc, tiles, pairs):
                yield (a, b), desc


def survey(picks, n, j):
    need(
        type(n) is int and n > 0 and n % 2 == 0 and len(picks) == 8 * n,
        "incomplete pair",
    )
    moves = list(boundaries(picks, j))
    base = cross.describe(picks, n, j)
    t = list(axes(picks, n, j, base, moves, 1, 0))
    c = list(axes(picks, n, j, base, moves, 0, 2 * j))
    combined = []
    for (a, ta), (b, cb) in product(t, c):
        group = a + b
        if (
            len({x for m in group for x in (m.old, m.new)}) != 8
            or len({m.pos // 8 for m in group}) != 4
        ):
            continue
        joint = cross.describe(apply(picks, group), n, j)
        if valid(ta, joint, 0, 2 * j) and valid(cb, joint, 1, 0):
            combined.append(group)

    def counts(values):
        return {
            "right_neighbor": sum(all(m.literal for m in group) for group in values),
            "either_boundary": len(values),
        }

    return {
        "ranks": sha(picks),
        "T": counts([a for a, _ in t]),
        "C": counts([b for b, _ in c]),
        "joint": counts(combined),
        "moves": counts([(m,) for m in moves]),
        "solutions": sha(
            encode(
                [
                    [list(map(list, g)) for g in groups]
                    for groups in ([a for a, _ in t], [b for b, _ in c], combined)
                ]
            )
        ),
        "witness": [list(m) for m in combined[0]] if combined else None,
    }


def aggregate(rows):
    counts = Counter()
    for row in rows:
        for name in ("moves", "T", "C", "joint"):
            for kind, total in row[name].items():
                counts[kind + "_" + name + "_possible"] += int(total > 0)
                counts[kind + "_" + name + "_ways"] += total
    return {"maps": len(rows), "summary": dict(counts), "rows": rows}


def report(data, proof):
    cells = source.unpack(data, proof)
    result = {}
    for mode, (n, j) in source.SHAPES.items():
        result[mode] = [
            aggregate(
                [
                    {
                        "key": [i, k, layer],
                        **survey(cells[mode, i, k, rep][layer], n, j),
                    }
                    for i, k in source.PAIRS
                    for layer in range(3)
                ]
            )
            for rep in (0, 1)
        ]
    return result
