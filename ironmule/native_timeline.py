"""An exclusive wall ledger for two GGML graph workers.

One thread can wait at an OpenMP barrier while its peer computes.
Wall time shared with arithmetic remains on that arithmetic. A recorded
barrier is the interval around the actual call, including synchronization
and timing overhead, not a count of inactive processor cycles.
"""

from collections import Counter
from dataclasses import dataclass


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _clock(t):
    return type(t) is int and 0 <= t < 2**63


@dataclass(frozen=True)
class Mark:
    start: int
    stop: int
    cpu_in: int
    cpu_out: int

    def __post_init__(self):
        _require(
            all(_clock(t) for t in (self.start, self.stop, self.cpu_in, self.cpu_out))
            and self.start < self.stop
            and self.cpu_in <= self.cpu_out,
            "bad worker clocks",
        )

    def contains(self, other):
        return (
            self.start <= other.start < other.stop <= self.stop
            and self.cpu_in <= other.cpu_in <= other.cpu_out <= self.cpu_out
        )

    def follows(self, previous):
        return previous.stop <= self.start and previous.cpu_out <= self.cpu_in

    @property
    def charge(self):
        return self.cpu_out - self.cpu_in


@dataclass(frozen=True)
class Pair:
    name: str
    lanes: tuple[Mark, Mark]

    def __post_init__(self):
        _require(
            type(self.name) is str
            and self.name
            and self.name.isascii()
            and len(self.name) <= 64
            and type(self.lanes) is tuple
            and len(self.lanes) == 2
            and all(type(v) is Mark for v in self.lanes),
            "missing worker",
        )

    @property
    def start(self):
        return min(v.start for v in self.lanes)

    @property
    def stop(self):
        return max(v.stop for v in self.lanes)

    @property
    def cost(self):
        return sum(v.charge for v in self.lanes)


@dataclass(frozen=True)
class Sync:
    ordinal: int
    between: bool
    waits: Pair

    def __post_init__(self):
        _require(
            _clock(self.ordinal)
            and type(self.between) is bool
            and type(self.waits) is Pair,
            "unknown synchronization",
        )
        a, b = self.waits.lanes
        _require(max(a.start, b.start) <= min(a.stop, b.stop), "peers never met")


def _validate(left, right, nodes, barriers):
    _require(_clock(left) and _clock(right) and left < right, "invalid enclosing call")
    _require(
        type(nodes) is tuple
        and 0 < len(nodes) <= 4096
        and type(barriers) is tuple
        and len(barriers) <= 16384,
        "unbounded record",
    )
    prev = None
    for node in nodes:
        _require(
            type(node) is Pair and left <= node.start < node.stop <= right,
            "node outside graph",
        )
        if prev is not None:
            _require(
                node.start >= prev.stop
                and all(
                    x.follows(y) for x, y in zip(node.lanes, prev.lanes, strict=True)
                ),
                "nonmonotonic worker",
            )
        prev = node
    count = Counter()
    prev = None
    for sync in barriers:
        _require(
            type(sync) is Sync and sync.ordinal < len(nodes), "invalid barrier index"
        )
        w = sync.waits
        _require(left <= w.start < w.stop <= right, "barrier outside graph")
        if prev is not None:
            _require(
                all(x.follows(y) for x, y in zip(w.lanes, prev.lanes, strict=True)),
                "overlapping barriers",
            )
        prev = w
        cursor = sync.ordinal
        for t, mark in enumerate(w.lanes):
            op = nodes[cursor].lanes[t]
            if sync.between:
                _require(
                    mark.follows(op)
                    and (
                        cursor + 1 == len(nodes)
                        or nodes[cursor + 1].lanes[t].follows(mark)
                    ),
                    "misplaced graph barrier",
                )
            else:
                _require(op.contains(mark), "misplaced inner barrier")
        if sync.between:
            count[cursor] += 1
    _require(
        all(count[i] == 1 for i in range(len(nodes) - 1))
        and count[len(nodes) - 1] <= 1,
        "missing graph barrier",
    )


def analyze(left, right, nodes, barriers, *, covered=()):
    """Sweep half-open intervals. Never sum two workers as elapsed time.

    Optional disjoint (start, stop, parent ordinal, instrument) intervals
    allow a second partition using already timed component boundaries.
    Only compare a residual to a residual with exactly the same scope.
    """
    _validate(left, right, nodes, barriers)
    _require(
        type(covered) is tuple and len(covered) <= len(nodes),
        "too many nested intervals",
    )
    changes = []

    def include(a, b, key, value):
        changes.extend(((a, 1, key, value), (b, -1, key, value)))

    charges = Counter()
    for i, node in enumerate(nodes):
        charges["node"] += node.cost
        for t, op in enumerate(node.lanes):
            include(op.start, op.stop, t, i)
    for i, barrier in enumerate(barriers):
        charges["boundary" if barrier.between else "inside"] += barrier.waits.cost
        for t, w in enumerate(barrier.waits.lanes):
            include(w.start, w.stop, 2 + t, i)
    end = left
    for item in covered:
        _require(type(item) is tuple and len(item) == 4, "invalid component")
        a, b, i, name = item
        _require(
            _clock(a)
            and _clock(b)
            and _clock(i)
            and i < len(nodes)
            and end <= a
            and nodes[i].start <= a < b <= nodes[i].stop
            and type(name) is str
            and name
            and name != "other",
            "component outside node",
        )
        end = b
        include(a, b, 4, name)
    wall = Counter()
    assigned = Counter()
    details = {}
    cursor = left
    active = {}

    def charge(elapsed):
        if not elapsed:
            return
        work = [active[t] for t in range(2) if t in active and 2 + t not in active]
        wait = [active[t] for t in (2, 3) if t in active]
        _require(
            len(set(work)) <= 1 and len(work) + len(wait) <= 2,
            "unreconciled concurrency",
        )
        if work:
            kind = (
                "dual_work"
                if len(work) == 2
                else "work_and_barrier"
                if wait
                else "solo_work"
            )
            name = nodes[work[0]].name
        elif wait:
            kind = "dual_barrier" if len(wait) == 2 else "solo_barrier"
            name = "barriers"
        else:
            kind = "uncovered"
            name = "uncovered"
        owner = active.get(4, "other")
        assigned[owner] += elapsed
        wall[kind] += elapsed
        details.setdefault(owner, Counter())[name] += elapsed

    for tick, edge, track, idx in sorted(changes):
        charge(tick - cursor)
        cursor = tick
        if edge > 0:
            _require(track not in active, "overlapping worker records")
            active[track] = idx
        else:
            _require(active.pop(track, None) == idx, "lost endpoint")
    _require(not active, "missing stop")
    charge(right - cursor)
    _require(
        sum(wall.values()) == sum(assigned.values()) == right - left
        and all(sum(v.values()) == assigned[k] for k, v in details.items())
        and charges["inside"] <= charges["node"],
        "lost time",
    )
    blocked = wall["solo_barrier"] + wall["dual_barrier"]
    seen = blocked + wall["work_and_barrier"]
    raw = sum(m.stop - m.start for b in barriers for m in b.waits.lanes)
    _require(seen + wall["dual_barrier"] == raw, "overlap mismatch")
    return {
        "elapsed": right - left,
        "wall_ns": dict(wall),
        "families_ns": dict(assigned),
        "detail_ns": {k: dict(v) for k, v in details.items()},
        "both_or_one_barrier_ns": seen,
        "barrier_without_observed_work_ns": blocked,
        "barrier_lane_ns": raw,
        "cpu_ns": {
            "nodes_outside_barriers": charges["node"] - charges["inside"],
            "barriers_inside_nodes": charges["inside"],
            "barriers_between_nodes": charges["boundary"],
        },
        "barrier_calls": len(barriers),
        "barrier_removable_ns": None,
    }
