"""Conditional MoE weight reuse from observed tile labels, for Dream only.

One descriptor covers one slab per block row. The sequence of requested
slabs is hypothetical. Even a strict improvement in this model establishes
neither cache traffic nor wall time. No device action is authorized here.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass

from . import expert_tiles

ROWS = 8
SLAB_BYTES = 2 * 64 * 8 * 144  # up and gate, 64 rows, 2048 Q4_K parameters each
CAPACITIES = (1, 4, 16, 40, 128)
SCHEDULES = ("linear", "reverse", "row_first", "interleaved")


def _need(condition):
    if not condition:
        raise ValueError("invalid expert locality input")


def slots(counts, width):
    """Build the stock descriptors directly from a verified routing histogram."""
    n = expert_tiles.size(counts)
    _need(type(width) is int and width in (8, 16) and n >= 2)
    if width == 8 and n <= 256:
        return expert_tiles.descriptors(counts)
    seams, tails = [], []
    offset = 0
    for expert, count in enumerate(counts):
        end = offset + count
        while len(seams) * width < end:
            high = min(end, offset + width)
            seams.append((expert, offset, high))
            offset = high
        tails.append((expert, offset, end))
        offset = end
    return tuple(seams + tails)


def adjacent(columns, width, n):
    """Reconstruct adjacency from labels alone. Slot zero is a valid expert."""
    _need(type(columns) is tuple and type(width) is int and width in (8, 16)
          and type(n) is int and 2 <= n <= 512)
    seams = (8 * n + width - 1) // width
    _need(len(columns) == seams + 256)
    body = columns[:seams]
    _need(all(type(k) is int and 0 <= k < 256 for k in body) and tuple(sorted(body)) == body)
    result = []
    sizes = Counter(body)
    for expert, tail in enumerate(columns[seams:]):
        _need(tail is None or type(tail) is int and tail == expert)
        result.extend([expert] * sizes[expert])
        result.append(tail)
    _need(Counter(columns) == Counter(result))
    return tuple(result)


def sequence(columns, schedule):
    """Four explicit scheduling assumptions. Inactive descriptors issue no weights."""
    _need(schedule in SCHEDULES)
    if schedule == "row_first":
        return tuple((e, y) for e in columns if e is not None for y in range(ROWS))
    if schedule == "interleaved":
        # A stress control. Put even and odd blocks in separate queues.
        columns = columns[::2] + columns[1::2]
    base = tuple((e, y) for y in range(ROWS) for e in columns if e is not None)
    return base[::-1] if schedule == "reverse" else base


def misses(trace, capacity):
    """Fully associative LRU over *weight slabs only*. No activation or output data."""
    _need(type(capacity) is int and capacity > 0)
    cache = OrderedDict()
    loads = 0
    for tag in trace:
        if tag in cache:
            cache.move_to_end(tag)
        else:
            loads += 1
            if len(cache) == capacity:
                cache.popitem(last=False)
            cache[tag] = None
    return loads


def compare(columns, width, n, rule=None):
    joined = adjacent(columns, width, n) if rule is None else place(columns, width, n, rule)
    result = {}
    for mode in SCHEDULES:
        left, right = (sequence(table, mode) for table in (columns, joined))
        _need(Counter(left) == Counter(right))
        floor = len(set(left))
        changes = []
        for capacity in CAPACITIES:
            a = misses(left, capacity)
            b = misses(right, capacity)
            _need(floor <= a <= len(left) and floor <= b <= len(right))
            if mode in ("linear", "reverse"):
                _need(b == floor)
            changes.append((a, b))
        result[mode] = changes
    return {"potential_reads": len(left), "unique_slabs": floor, "loads": result}


def summarize(rows):
    _need(type(rows) is list and rows)
    result = {}
    for mode in SCHEDULES:
        costs = {}
        for j, capacity in enumerate(CAPACITIES):
            pairs = [r["loads"][mode][j] for r in rows]
            a, b = map(sum, zip(*pairs, strict=True))
            costs[str(capacity)] = {
                "stock": a, "adjacent": b, "avoided": a - b,
                "improved": sum(x > y for x, y in pairs), "worse": sum(x < y for x, y in pairs),
                "equal": sum(x == y for x, y in pairs),
            }
        result[mode] = costs
    return {
        "maps": len(rows), "potential_reads": sum(r["potential_reads"] for r in rows),
        "unique_slabs": sum(r["unique_slabs"] for r in rows), "scenarios": result,
        "regressions": sum(r["worse"] for costs in result.values() for r in costs.values()),
        "primary_improved": all(result["linear"][k]["avoided"] > 0 for k in ("16", "40")),
    }


@dataclass(frozen=True)
class Rule:
    """Reposition one unused slot without moving work across expert boundaries."""

    pivot: int | None
    separate: bool

    def __post_init__(self):
        _need((self.pivot is None or type(self.pivot) is int and self.pivot in range(0, 257, 64))
              and type(self.separate) is bool)


def place(columns, width, n, rule):
    """For the odd/even stress schedule, keep both uses in the same queue.

    A spare slot for a single active tile can direct that tile to one queue.
    Prefer earlier experts on the even traversal and later experts on the odd
    traversal to shorten the distance across the boundary between the two.
    """
    _need(type(rule) is Rule)
    joined = adjacent(columns, width, n)
    dst = list(joined)
    counts = Counter(columns[:-256])
    start = 0
    for expert, tail in enumerate(columns[-256:]):
        count = counts[expert]
        stop = start + count
        if tail is None:
            if count == 2 and rule.separate:
                dst[start + 1], dst[stop] = dst[stop], dst[start + 1]
            if count == 1 and rule.pivot is not None and start % 2 != int(expert >= rule.pivot):
                dst[start], dst[stop] = dst[stop], dst[start]
        start = stop + 1
    _need(start == len(columns) and [e for e in dst if e is not None] == [e for e in joined if e is not None])
    return tuple(dst)


def interleaved(columns):
    """Exact LRU count for an ordered expert table split into two subqueues.

    Both halves individually have nondecreasing tags. For a tag appearing in
    both, the distinct tags between visits are disjoint: larger ones in the
    even half and smaller ones in the odd half. No sharing between row slabs.
    """
    halves = [[e for e in columns[i::2] if e is not None] for i in range(2)]
    _need(all(tags == sorted(tags) for tags in halves))
    even, odd = (sorted(set(tags)) for tags in halves)
    right = {key: i for i, key in enumerate(odd)}
    distances = [len(even) - 1 - i + right[key] for i, key in enumerate(even) if key in right]
    cold = len(set(even) | set(odd))
    return tuple(ROWS * (cold + sum(n >= size for n in distances)) for size in CAPACITIES)


def train(examples):
    """Enumerate local swap policies. Only discovery inputs belong here."""
    _need(type(examples) is list and 0 < len(examples) <= 512)
    targets = []
    for columns, width, n in examples:
        adjacent(columns, width, n)
        tags = sequence(columns, "interleaved")
        targets.append(tuple(misses(tags, capacity) for capacity in CAPACITIES))
    trials = []
    for pivot in (None, 0, 64, 128, 192, 256):
        for separate in (False, True):
            rule = Rule(pivot, separate)
            worse = extra = total = 0
            for arguments, stock in zip(examples, targets, strict=True):
                counts = interleaved(place(*arguments, rule))
                for a, b in zip(stock, counts, strict=True):
                    worse += int(b > a)
                    extra += max(0, b - a)
                    total += b
            trials.append((rule, (worse, extra, total, int(pivot is not None) + int(separate))))
    selected = min(trials, key=lambda x: x[1])[0]
    return selected, trials
