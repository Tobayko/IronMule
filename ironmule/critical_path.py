"""Elapsed time and conditional Amdahl analysis on one common monotonic clock.

An activity window is not a dependency graph. Only explicit predecessors (including
ordering on a known serial resource) permit the second, path-based calculation.
No unlabeled interval is assumed to be idle or available for optimization.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

MAX_NS = (1 << 63) - 1
DOMAINS = ("cpu", "gpu", "transfer", "wait")
LIMIT = 1_000_000


def _require(ok):
    if not ok:
        raise ValueError("invalid performance timeline")


def _tick(n):
    return type(n) is int and 0 <= n <= MAX_NS


def _label(s):
    return (
        type(s) is str
        and 0 < len(s) <= 96
        and s.isascii()
        and s.isprintable()
        and s == s.strip()
    )


@dataclass(frozen=True, slots=True)
class Span:
    family: str
    domain: str
    start: int
    stop: int

    def __post_init__(self):
        _require(
            _label(self.family)
            and type(self.domain) is str
            and self.domain in DOMAINS
            and _tick(self.start)
            and _tick(self.stop)
            and self.start < self.stop
        )


def occupancy(wall_ns, spans):
    """Sweep half-open spans. A repeated family is a single owner of elapsed time."""
    _require(_tick(wall_ns) and wall_ns > 0)
    times = []
    cost = Counter()
    for i, x in enumerate(spans):
        _require(i < LIMIT and type(x) is Span and x.stop <= wall_ns)
        times.extend(
            ((x.start, 1, x.family, x.domain), (x.stop, -1, x.family, x.domain))
        )
        cost[x.family] += x.stop - x.start
    _require(len(cost) <= 256)
    current = Counter()
    kinds = Counter()
    intervals = Counter()
    covered = Counter()
    exclusive = Counter()
    lanes = Counter()
    prior = online = busy = overlap = multi = largest_gap = peak = 0
    for t, sign, key, domain in sorted(times):
        length = t - prior
        if length and online:
            busy += length
            if online > 1:
                overlap += length
            if len(current) == 1:
                exclusive[next(iter(current))] += length
            else:
                multi += length
            for name in current:
                covered[name] += length
            for name in kinds:
                lanes[name] += length
            intervals[tuple(sorted(kinds))] += length
        elif length:
            largest_gap = max(largest_gap, length)
        prior = t
        online += sign
        peak = max(peak, online)
        for group, name in ((current, key), (kinds, domain)):
            group[name] += sign
            if not group[name]:
                del group[name]
    _require(
        not online
        and not current
        and not kinds
        and busy == exclusive.total() + multi == intervals.total() <= wall_ns
    )
    return {
        "wall_ns": wall_ns,
        "events": len(times) // 2,
        "work_ns": cost.total(),
        "union_ns": busy,
        "uncovered_ns": wall_ns - busy,
        "longest_uncovered_ns": max(largest_gap, wall_ns - prior),
        "concurrent_ns": overlap,
        "duplicate_ns": cost.total() - busy,
        "parallel_families_ns": multi,
        "peak_concurrency": peak,
        "domain_ns": dict(lanes),
        "domain_partitions_ns": {"+".join(k): v for k, v in intervals.items()},
        "families": {
            name: {
                "work_ns": v,
                "covered_ns": covered[name],
                "exclusive_ns": exclusive[name],
            }
            for name, v in sorted(cost.items())
        },
        # Gaps may include unobserved work or tracing loss.
        "idle_ns": None,
        "critical_path_ns": None,
    }


def amdahl(wall_ns, covered_ns, remaining=Fraction(1, 2), *, overhead_ns=0):
    """Serial thought experiment. Supply already de-overlapped critical work."""
    _require(
        _tick(wall_ns)
        and _tick(covered_ns)
        and 0 <= covered_ns <= wall_ns
        and wall_ns > 0
        and type(remaining) is Fraction
        and 0 <= remaining <= 1
        and _tick(overhead_ns)
    )
    target = wall_ns - covered_ns + overhead_ns + remaining * covered_ns
    return {
        "share": covered_ns / wall_ns,
        "wall_ns": wall_ns,
        "covered_ns": covered_ns,
        "projected_ns": float(target),
        "latency_gain": float(1 - target / wall_ns),
        "speedup": float(wall_ns / target) if target else None,
        "max_speedup": wall_ns / (wall_ns - covered_ns)
        if wall_ns > covered_ns
        else None,
        "conditional": True,
        "measured_gain": None,
    }


@dataclass(frozen=True, slots=True)
class Step:
    """One operation. List all mandatory joins and resource dependencies."""

    name: str
    span: Span
    after: tuple[str, ...] = ()
    stream: str | None = None

    def __post_init__(self):
        _require(
            _label(self.name)
            and type(self.span) is Span
            and type(self.after) is tuple
            and all(_label(k) for k in self.after)
            and len(set(self.after)) == len(self.after)
            and self.name not in self.after
            and (self.stream is None or _label(self.stream))
        )


class Timeline:
    """Replay dependencies with fixed observed release gaps and variable costs.

    The declared path is only as complete as the recorded dependencies. Concurrent
    work changes the longest path after an intervention. No extrapolation across runs.
    """

    def __init__(self, wall_ns, steps):
        _require(
            _tick(wall_ns)
            and wall_ns > 0
            and type(steps) is tuple
            and 0 < len(steps) <= 32768
            and all(type(s) is Step for s in steps)
            and sum(len(x.after) for x in steps) <= 262144
        )
        self.wall = wall_ns
        self.nodes = {}
        last = {}
        self.deps = {}
        self.gaps = {}
        for s in sorted(steps, key=lambda x: (x.span.start, x.name)):
            p = set(s.after)
            if s.stream is not None:
                key = s.span.domain, s.stream
                if key in last:
                    p.add(last[key])
                last[key] = s.name
            _require(
                s.name not in self.nodes
                and p <= self.nodes.keys()
                and s.span.stop <= wall_ns
            )
            release = max((self.nodes[x].stop for x in p), default=0)
            _require(release <= s.span.start)
            self.nodes[s.name] = s.span
            self.deps[s.name] = tuple(sorted(p))
            self.gaps[s.name] = s.span.start - release
        self.families = frozenset(s.family for s in self.nodes.values())
        self.tail = wall_ns - max(x.stop for x in self.nodes.values())

    def _walk(self, ratios):
        finish = {}
        prev = {}
        for name, span in self.nodes.items():
            parent = max(self.deps[name], key=finish.__getitem__, default=None)
            prev[name] = parent
            release = finish[parent] if parent is not None else 0
            finish[name] = (
                release
                + self.gaps[name]
                + (span.stop - span.start) * ratios.get(span.family, 1)
            )
        tip = max(finish, key=finish.__getitem__)
        wall = finish[tip] + self.tail
        spine = []
        while tip is not None:
            spine.append(tip)
            tip = prev[tip]
        return wall, list(reversed(spine))

    def critical(self):
        elapsed, chain = self._walk({})
        _require(elapsed == self.wall)
        costs = Counter()
        for name in chain:
            x = self.nodes[name]
            costs[x.family] += x.stop - x.start
        unknown = self.tail + sum(self.gaps[k] for k in chain)
        _require(costs.total() + unknown == self.wall)
        return {
            "wall_ns": self.wall,
            "path": chain,
            "work_ns": dict(costs),
            "unattributed_ns": unknown,
            "accounted_ns": costs.total(),
            "extent": "declared_dependencies",
        }

    def project(self, ratios, *, overhead_ns=0):
        """Ratios are new duration divided by old. Recompute the join for every node."""
        _require(
            type(ratios) is dict
            and bool(ratios)
            and ratios.keys() <= self.families
            and all(
                type(v) is Fraction and 0 <= v <= 1024 and v.denominator <= 10**12
                for v in ratios.values()
            )
            and _tick(overhead_ns)
        )
        elapsed, chain = self._walk(ratios)
        after = Fraction(elapsed) + overhead_ns
        return {
            "wall_ns": self.wall,
            "projected_ns": float(after),
            "path": chain,
            "overhead_ns": overhead_ns,
            "latency_gain": float(1 - after / self.wall),
            "speedup": float(self.wall / after) if after else None,
            "measured_gain": None,
            "conditional": True,
        }

    def opportunity(self, family):
        _require(_label(family) and family in self.families)
        baseline = self.critical()
        share = baseline["work_ns"].get(family, 0)
        cap = self.project({family: Fraction(0)})
        half = self.project({family: Fraction(1, 2)})
        _require(0 <= cap["latency_gain"] <= share / self.wall)
        return {
            "family": family,
            "chosen_path_ns": share,
            "removable_ns": self.wall - int(self._walk({family: 0})[0]),
            "independent_serial": amdahl(self.wall, share),
            "elimination": cap,
            "double_speed": half,
        }
