"""Rank a measured native bottleneck and bound its impact on each delivery.

This input is downstream of a complete graph and numerical check. A region
represents a single sequential prefill call and its disjoint, observed work
outside any already targeted envelopes. Waiting and gaps cannot enter a
hypothetical saving. All numbers are conditional on the same critical path.
"""

from collections import Counter
from dataclasses import dataclass

MAX = (1 << 63) - 1


def _require(test):
    if not test:
        raise ValueError("invalid native exposure or delivery")


def _ns(value):
    return type(value) is int and 0 < value <= MAX


def _family(label):
    return (
        type(label) is str
        and label.isascii()
        and 0 < len(label) <= 64
        and label.isidentifier()
        and label not in ("barriers", "uncovered")
    )


@dataclass(frozen=True)
class Region:
    start: int
    stop: int
    slots: tuple[int, ...]
    residual: int
    work: tuple[tuple[str, int], ...]

    def __post_init__(self):
        _require(
            _ns(self.start)
            and _ns(self.stop)
            and self.start < self.stop
            and _ns(self.residual)
            and self.residual <= self.stop - self.start
        )
        _require(
            type(self.slots) is tuple
            and 1 <= len(self.slots) <= 16
            and all(type(s) is int and 0 <= s < 16 for s in self.slots)
            and len(set(self.slots)) == len(self.slots)
        )
        _require(
            type(self.work) is tuple
            and len(self.work) <= 512
            and all(
                type(p) is tuple and len(p) == 2 and _family(p[0]) and _ns(p[1])
                for p in self.work
            )
        )
        _require(
            len({k for k, _ in self.work}) == len(self.work)
            and sum(x for _, x in self.work) <= self.residual
        )


@dataclass(frozen=True)
class Wave:
    wall: int
    first: tuple[int, ...]
    finish: tuple[int, ...]
    windows: tuple[Region, ...]

    def __post_init__(self):
        _require(
            _ns(self.wall)
            and type(self.first) is type(self.finish) is tuple
            and 1 <= len(self.first) == len(self.finish) <= 16
            and all(_ns(x) for x in (*self.first, *self.finish))
            and max(self.first) < min(self.finish) <= max(self.finish) <= self.wall
        )
        _require(
            type(self.windows) is tuple
            and 1 <= len(self.windows) <= len(self.first)
            and all(type(w) is Region for w in self.windows)
        )
        seen = []
        prior = 0
        for w in self.windows:
            _require(w.start >= prior)
            for s in w.slots:
                _require(s < len(self.first) and self.first[s] >= w.stop)
                seen.append(s)
            prior = max(self.first[s] for s in w.slots)
        _require(sorted(seen) == list(range(len(self.first))))

    def opportunity(self, family):
        """Return elapsed exposure, not a simultaneous sum of per-job savings."""
        _require(_family(family))
        running = 0
        slots = [0] * len(self.first)
        for span in self.windows:
            running += dict(span.work).get(family, 0)
            for slot in span.slots:
                slots[slot] = running
        _require(
            running < self.wall
            and all(cost < time for cost, time in zip(slots, self.first, strict=True))
        )
        return running, tuple(slots)


def rank(waves):
    """Use all discovery observations, including calls with no eligible work."""
    _require(
        type(waves) is tuple
        and 1 <= len(waves) <= 32768
        and all(type(x) is Wave for x in waves)
    )
    work = Counter()
    residual = native = 0
    for wave in waves:
        for region in wave.windows:
            work.update(dict(region.work))
            residual += region.residual
            native += region.stop - region.start
    wall = sum(x.wall for x in waves)
    _require(sum(work.values()) <= residual <= native < wall)
    names = sorted(work, key=lambda k: (-work[k], k))
    return {
        "order": names,
        "wall_ns": wall,
        "prefill_ns": native,
        "residual_ns": residual,
        "nonwork_or_unknown_ns": residual - sum(work.values()),
        "work_ns": dict(work),
        "candidate": names[0] if names else None,
    }


def _measures(times, charged, units):
    scaled = sorted(2 * t - units * c for t, c in zip(times, charged, strict=True))
    # Quarter ns units retain even-sized medians of half-tick projections.
    n = len(scaled)
    return {
        "median": scaled[(n - 1) // 2] + scaled[n // 2],
        "p95": 2 * scaled[(95 * n - 1) // 100],
        "max": 2 * scaled[-1],
    }


def conditional(waves, family):
    """Bound elapsed changes by recomputing the actual order statistic.

    Exposure is accumulated on each call that finishes before a given
    delivery. Use doubled integer clocks for the 2x fixed-cost thought
    experiment. Never infer a latency quantile from a quantile of savings.
    """
    _require(_family(family))
    info = rank(waves)
    ceiling = info["work_ns"].get(family, 0)
    wall = info["wall_ns"]
    samples = [wave.opportunity(family) for wave in waves]
    _require(sum(ns for ns, _ in samples) == ceiling)
    result = {}
    for key in ("first", "finish"):
        times = []
        charged = []
        for w, (all_ns, by_slot) in zip(waves, samples, strict=True):
            vector = getattr(w, key)
            times.extend(vector)
            charged.extend(by_slot if key == "first" else [all_ns] * len(vector))
        original = _measures(times, charged, 0)
        projections = {
            "double_speed": _measures(times, charged, 1),
            "removed": _measures(times, charged, 2),
        }
        result[key] = {
            "samples": len(times),
            "no_exposure": charged.count(0),
            "observed_quarter_ns": original,
            "projected_quarter_ns": projections,
            "fraction_reduction": {
                mode: {k: 1 - value / original[k] for k, value in metrics.items()}
                for mode, metrics in projections.items()
            },
        }
    pos = info["order"].index(family) + 1 if ceiling else None
    return {
        "family": family,
        "rank": pos,
        "waves": len(waves),
        "exposed_waves": sum(int(x > 0) for x, _ in samples),
        "observed_ns": ceiling,
        "wall_ns": wall,
        "share": ceiling / wall,
        "residual_share": ceiling / info["residual_ns"],
        "throughput_ratio_if_doubled": 2 * wall / (2 * wall - ceiling),
        "throughput_ratio_if_removed": wall / (wall - ceiling),
        "delivery": result,
        "measured_speedup": None,
        "can_promote": False,
    }
