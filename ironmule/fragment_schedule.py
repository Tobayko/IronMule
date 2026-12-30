"""Schedule a shared Q4 matrix fragment with exact accumulator dependencies.

A schedule consumes one packed left fragment and two packed right panels.
The search cost is abstract register-word pressure. It does not account
for ptxas reordering, latency hiding or device execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Step:
    name: str
    consumes: tuple[str, ...]
    words: int
    scratch: int = 0


def _steps():
    yield Step("x", (), 4)
    for i in range(2):
        yield Step(f"r{i}", (), 4)
        yield Step(f"a{i}", ("x",), 4)
        yield Step(f"g{i}", (), 4)
    for p in range(2):
        for h in range(2):
            yield Step(f"c{h}{p}", (f"a{h}", f"r{p}"), 4)
            # Scale conversion is local to the fold. The persistent FP32
            # sums are present in each ordering and carry no search credit.
            deps = (f"c{h}{p}", f"g{h}") + ((f"u0{p}",) if h else ())
            yield Step(f"u{h}{p}", deps, 0, 4)


GRAPH = tuple(_steps())
NAMES = tuple(node.name for node in GRAPH)
BITS = {name: 1 << i for i, name in enumerate(NAMES)}
FULL = (1 << len(GRAPH)) - 1
NEEDS = tuple(sum(BITS[d] for d in node.consumes) for node in GRAPH)
USERS = tuple(
    sum(1 << j for j, parents in enumerate(NEEDS) if parents & 1 << i)
    for i in range(len(GRAPH))
)
# Preserve ordered left/right loads and broadcasts for every executed path.
BARRIERS = {"r0": "x", "r1": "r0", "g0": "x", "g1": "g0"}
BEFORE = tuple(
    parents | BITS.get(BARRIERS.get(k), 0)
    for parents, k in zip(NEEDS, NAMES, strict=True)
)
BASELINE = (
    "x",
    "r0",
    "r1",
    "a0",
    "g0",
    "c00",
    "u00",
    "c01",
    "u01",
    "a1",
    "g1",
    "c10",
    "u10",
    "c11",
    "u11",
)


@dataclass(frozen=True)
class Weights:
    matrix: int
    converted: int

    def __post_init__(self):
        if any(
            type(w) is not int or not 1 <= w <= 32
            for w in (self.matrix, self.converted)
        ):
            raise ValueError("unbounded cost")


def from_pressure(report):
    """Use a bounded, versioned bottleneck signal from a prior compiler run."""
    peak = report["region_peak"]
    by = report["first_peak_producers"]
    if (
        type(peak) is not int
        or not 1 <= peak <= 255
        or type(by) is not dict
        or any(type(v) is not int or not 1 <= v <= peak for v in by.values())
        or sum(by.values()) != peak
    ):
        raise ValueError("unbound peak")
    return Weights(
        1 + 16 * by.get("Dot", 0) // peak, 1 + 16 * by.get("Extract", 0) // peak
    )


def _cost(done, w):
    live = pressure = 0
    for i, node in enumerate(GRAPH):
        if done & 1 << i and USERS[i] & ~done:
            live += node.words
            value = {"c": w.matrix, "g": w.converted}.get(node.name[0], 1)
            pressure += node.words * value
    return live, pressure


def _ready(done):
    for i, parents in enumerate(BEFORE):
        if not (done & 1 << i or parents & ~done):
            yield i


def assess(order, w):
    """The verifier does not need the search memo or any chosen transition."""
    if (
        type(w) is not Weights
        or type(order) is not tuple
        or len(order) != len(GRAPH)
        or any(type(n) is not str for n in order)
        or set(order) != set(NAMES)
    ):
        raise ValueError("incomplete or duplicated operation")
    completed = set()
    peak = area = 0
    counts = []
    for name in order:
        it = GRAPH[NAMES.index(name)]
        if not set(it.consumes) <= completed or (
            name in BARRIERS and BARRIERS[name] not in completed
        ):
            raise ValueError("read before write or reassociated fold")
        active = {
            d
            for t in GRAPH
            if t.name not in completed
            for d in t.consumes
            if d in completed
        }
        live = sum(t.words for t in GRAPH if t.name in active)
        counts.append(live + it.words + it.scratch)
        peak = max(peak, counts[-1])
        area += sum(
            t.words
            * (
                w.matrix
                if t.name.startswith("c")
                else w.converted
                if t.name.startswith("g")
                else 1
            )
            for t in GRAPH
            if t.name in active
        )
        completed.add(name)
    return peak, area, tuple(counts)


@lru_cache(maxsize=32)
def solve(w: Weights):
    """Exact minimax peak followed by minimum weighted live area.

    Optimising both by one suffix tuple would be incorrect when the prefix
    already determines the peak. Solve a second DP subject to that cap.
    """
    if type(w) is not Weights:
        raise ValueError("untrusted cost")

    @lru_cache(None)
    def lower(done):
        if done == FULL:
            return 0, 1
        best = 1 << 30
        count = 0
        live, _ = _cost(done, w)
        for i in _ready(done):
            node = GRAPH[i]
            child, n = lower(done | 1 << i)
            best = min(best, max(live + node.words + node.scratch, child))
            count += n
        return best, count

    cap, total = lower(0)

    @lru_cache(None)
    def tight(done):
        if done == FULL:
            return 0, (), 1
        words, weighted = _cost(done, w)
        moves = []
        for i in _ready(done):
            node = GRAPH[i]
            following = done | 1 << i
            if max(words + node.words + node.scratch, lower(following)[0]) > cap:
                continue
            area, tail, ways = tight(following)
            moves.append((weighted + area, (node.name,) + tail, ways))
        a, path, _ = min(moves)
        return a, path, sum(n for cost, _, n in moves if cost == a)

    area, schedule, ties = tight(0)
    if assess(schedule, w)[:2] != (cap, area):
        raise ValueError("independent schedule verification failed")
    return schedule, cap, area, total, ties, lower.cache_info().currsize


def window():
    """Find the smallest legal period for four packed-pair accesses.

    Only the lane-local index into four resident coefficients is bound.
    The original shared offsets, global reduction index, owner and
    per-output accumulation order must use the absolute index.
    """
    addresses = tuple(tuple((2 * k + h) & 3 for h in range(2)) for k in range(4))
    return next(
        length
        for length in range(1, len(addresses) + 1)
        if len(addresses) % length == 0
        and all(value == addresses[i % length] for i, value in enumerate(addresses))
    )
