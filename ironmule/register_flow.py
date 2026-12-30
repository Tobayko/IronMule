"""Finite register liveness for candidate instruction schedules.

The graph and def-use masks come from a trusted decoder. This analysis
uses conservative control paths. It does not infer a device stall,
occupancy, performance, or qualification from a count of registers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Effect:
    kind: str
    reads: int
    writes: int
    conditional: bool
    edges: tuple[int, ...]


def mask(base: int, width: int, limit: int) -> int:
    if (
        type(base) is not int
        or type(width) is not int
        or type(limit) is not int
        or width not in (1, 2, 4, 8)
        or not 1 <= limit <= 255
        or not 0 <= base <= limit - width
        or base % width
    ):
        raise ValueError("unrepresentable register span")
    return ((1 << width) - 1) << base


def _validate(ops, limit):
    if (
        type(ops) is not tuple
        or not 0 < len(ops) <= 4096
        or type(limit) is not int
        or not 1 <= limit <= 255
    ):
        raise ValueError("unsupported machine size")
    for op in ops:
        if (
            type(op) is not Effect
            or type(op.kind) is not str
            or not op.kind
            or len(op.kind) > 80
            or type(op.conditional) is not bool
            or any(
                type(x) is not int or x < 0 or x >> limit for x in (op.reads, op.writes)
            )
            or type(op.edges) is not tuple
            or len(op.edges) > 2
            or any(type(i) is not int or not 0 <= i < len(ops) for i in op.edges)
            or len(set(op.edges)) != len(op.edges)
        ):
            raise ValueError("invalid instruction effect")


def _bits(x):
    while x:
        word = x & -x
        yield word
        x ^= word


def _reverse(ops):
    pred = [[] for _ in ops]
    for i, op in enumerate(ops):
        for j in op.edges:
            pred[j].append(i)
    return pred


def _reachable(ops):
    seen = set()
    todo = [0]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(ops[i].edges)
    return seen


def live_in(ops: tuple[Effect, ...], limit: int) -> tuple[int, ...]:
    """Least solution. A predicated write cannot kill every incoming value."""
    _validate(ops, limit)
    pred = _reverse(ops)
    work = list(range(len(ops)))
    pending = set(work)
    states = [0] * len(ops)
    while work:
        i = work.pop()
        pending.remove(i)
        op = ops[i]
        after = 0
        for j in op.edges:
            after |= states[j]
        current = op.reads | (after if op.conditional else after & ~op.writes)
        if current == states[i]:
            continue
        states[i] = current
        for j in pred[i]:
            if j not in pending:
                pending.add(j)
                work.append(j)
    return tuple(states)


def witness(ops: tuple[Effect, ...], limit: int) -> tuple[int, ...]:
    """Independent derivation from each word's uses to its reaching definitions.

    A read-modify-write needs the incoming word at that instruction,
    even though a definite write cuts off a later use.
    """
    _validate(ops, limit)
    pred = _reverse(ops)
    found = [0] * len(ops)
    uses = [[] for _ in range(limit)]
    for i, op in enumerate(ops):
        for word in _bits(op.reads):
            uses[word.bit_length() - 1].append(i)
    for k, start in enumerate(uses):
        bit = 1 << k
        todo = start.copy()
        while todo:
            i = todo.pop()
            if found[i] & bit:
                continue
            found[i] |= bit
            todo.extend(
                j for j in pred[i] if ops[j].conditional or not ops[j].writes & bit
            )
    return tuple(found)


def _origins(ops, site, live, entry):
    """Last definite writers on this straight-line region, without guessing at joins."""
    labels = Counter()
    pred = _reverse(ops)
    cursor = site
    seen = {site}
    while live and cursor != entry and len(pred[cursor]) == 1:
        cursor = pred[cursor][0]
        if cursor in seen:
            break
        seen.add(cursor)
        op = ops[cursor]
        if overlap := live & op.writes:
            label = "conditional" if op.conditional else op.kind
            labels[label] += overlap.bit_count()
            live &= ~overlap
    if live:
        labels["incoming_or_join"] = live.bit_count()
    return dict(sorted(labels.items()))


def profile(ops: tuple[Effect, ...], limit: int, *, begin: int, end: int) -> dict:
    """Summarise the reachable half-open [begin,end) and the function separately."""
    facts = live_in(ops, limit)
    if (
        type(begin) is not int
        or type(end) is not int
        or not 0 <= begin < end <= len(ops)
    ):
        raise ValueError("invalid region")
    if facts != witness(ops, limit):
        raise ValueError("liveness disagreement")
    reachable = _reachable(ops)
    selected = sorted(reachable.intersection(range(begin, end)))
    if not selected or selected[0] != begin:
        raise ValueError("unreachable region")
    counts = [b.bit_count() for b in facts]
    spectrum = Counter(counts[i] for i in selected)
    peak = max(spectrum)
    sites = [i for i in selected if counts[i] == peak]
    contributors = _origins(ops, sites[0], facts[sites[0]], begin)
    return {
        "allocated": limit,
        "reachable": len(reachable),
        "machine_peak": max(counts[i] for i in reachable),
        "region_sites": len(selected),
        "region_peak": peak,
        "peak_sites": sites,
        "first_peak_producers": contributors,
        "entry_words": facts[0].bit_count(),
        "header_live": counts[begin],
        "live_word_sites": sum(counts[i] for i in selected),
        "histogram": sorted([n, k] for n, k in spectrum.items()),
        "above_128": sum(k for n, k in spectrum.items() if n > 128),
    }
