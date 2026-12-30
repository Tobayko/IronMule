"""Find gaps in candidate coverage without turning profiler time into a reward.

Each sample is a disjoint accounting of one complete observation window.
All fractions describe an upper bound with the rest of the window fixed.
They are independent of device eligibility and never imply qualification.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations


def _check(condition):
    if not condition:
        raise ValueError("invalid exposure panel")


@dataclass(frozen=True)
class Window:
    key: str
    workload: str
    span: int
    costs: tuple[int, ...]
    other: int

    def __post_init__(self):
        _check(all(type(v) is str and v for v in (self.key, self.workload)))
        _check(type(self.costs) is tuple and 0 < len(self.costs) <= 12)
        _check(
            all(
                type(v) is int and 0 <= v < 2**63
                for v in (*self.costs, self.other, self.span)
            )
        )
        _check(self.span == sum(self.costs) + self.other > 0)


def _ratio(x):
    return [x.numerator, x.denominator]


def _aggregate(entries):
    observed = sum(x.span for x, _ in entries)
    touched = sum(s for _, s in entries)
    smallest, identity = min((Fraction(s, x.span), x.key) for x, s in entries)
    return {
        "markers": len(entries),
        "exposed": sum(s > 0 for _, s in entries),
        "time_ns": observed,
        "exposed_ns": touched,
        "unaffected_ns": observed - touched,
        "exposure": _ratio(Fraction(touched, observed)),
        "minimum": _ratio(smallest),
        "limiting": identity,
        "half_time_scenario": _ratio(Fraction(touched, 2 * observed)),
    }


@dataclass(frozen=True)
class Panel:
    paths: tuple[str, ...]
    windows: tuple[Window, ...]

    def __post_init__(self):
        _check(
            type(self.paths) is tuple
            and all(type(k) is str and k for k in self.paths)
            and len(set(self.paths)) == len(self.paths)
        )
        _check(
            type(self.windows) is tuple
            and self.windows
            and all(
                type(x) is Window and len(x.costs) == len(self.paths)
                for x in self.windows
            )
        )
        _check(len({w.key for w in self.windows}) == len(self.windows))

    def indices(self, paths):
        _check(
            type(paths) is tuple
            and all(p in self.paths for p in paths)
            and len(paths) == len(set(paths))
        )
        return tuple(self.paths.index(p) for p in paths)

    def totals(self, paths):
        indices = self.indices(paths)
        return tuple((w, sum(w.costs[i] for i in indices)) for w in self.windows)

    def summarize(self, paths):
        samples = self.totals(paths)
        metrics = _aggregate(samples)
        metrics["by_workload"] = {
            name: _aggregate([(w, s) for w, s in samples if w.workload == name])
            for name in sorted({w.workload for w in self.windows})
        }
        return metrics

    def choose(self, count, *, fixed=()):
        """Minimax and pooled priorities, evaluated on exactly the same choices."""
        self.indices(fixed)
        _check(
            type(count) is int
            and len(fixed) <= count <= min(len(self.paths), 3)
            and count > 0
        )
        values = {}
        for paths in combinations(sorted(self.paths), count):
            if not set(fixed).issubset(paths):
                continue
            summary = _aggregate(self.totals(paths))
            values[paths] = (Fraction(*summary["minimum"]), summary["exposed_ns"])
        robust = min(values, key=lambda k: (-values[k][0], -values[k][1], k))
        pooled = min(values, key=lambda k: (-values[k][1], k))
        return {
            "choices": len(values),
            "worst_case_first": list(robust),
            "total_first": list(pooled),
        }

    def replay(self, other, count, *, fixed=()):
        """Freeze both choices on this panel. Never rerank for the second score."""
        _check(type(other) is Panel and self.paths == other.paths)
        _check(
            {x.workload for x in self.windows} == {x.workload for x in other.windows}
        )
        _check(not {x.key for x in self.windows} & {x.key for x in other.windows})
        first = self.choose(count, fixed=fixed)
        reports = {}
        for key in ("worst_case_first", "total_first"):
            arms = tuple(first[key])
            reports[key] = {
                "selection": self.summarize(arms),
                "replay": other.summarize(arms),
            }
        return {
            "first": first,
            "fixed_results": reports,
            "sensitivity_only": other.choose(count, fixed=fixed),
            "qualified": False,
            "training_updates": 0,
            "predicted_time_ns": None,
        }

    def break_even(self, left, right):
        """For equal test costs, return the left/right saving fraction at a tie."""
        _check(type(left) is str and type(right) is str and left != right)
        a, b = (sum(v for _, v in self.totals((path,))) for path in (left, right))
        return _ratio(Fraction(b, a)) if a else None
