"""What can idle-time removal achieve if measured thread work stays fixed?

A thread CPU clock may be read outside the body of interest. Use *outer*
monotonic brackets for both readings. This a posteriori bound deliberately
gives the optimizer free preparation, synchronization and load balancing.
No inferred value may replace a wall measurement.
"""

from dataclasses import dataclass

from .dream_match import need


@dataclass(frozen=True)
class Window:
    earliest: int
    start: int
    end: int
    latest: int
    cpu_before: int
    cpu_after: int

    def bounds(self):
        """Feasible charged time in [start,end] if thread rate is in [0,1]."""
        e, s, t, l = self.earliest, self.start, self.end, self.latest
        u, v = self.cpu_before, self.cpu_after
        need(
            all(type(x) is int and 0 <= x < (1 << 63) for x in (e, s, t, l, u, v))
            and e <= s < t <= l
            and u <= v,
            "invalid worker clock brackets",
        )
        charge = v - u
        if charge > l - e:
            return None
        return [max(0, charge - (s - e) - (l - t)), min(charge, t - s)]


def feasibility(lanes, controls):
    """Minimum required charge reduction in ns to beat both controls strictly.

    The two lower limits are necessary conditions only. In particular,
    crossing the threshold does not guarantee a feasible schedule. Lanes
    may be repacked for the first bound, but not for the second.
    """
    need(
        type(lanes) is tuple
        and 1 <= len(lanes) <= 64
        and all(type(w) is Window for w in lanes)
        and type(controls) is tuple
        and len(controls) == 2
        and all(type(x) is int and 0 < x < (1 << 63) for x in controls),
        "unknown comparison",
    )
    bounds = [w.bounds() for w in lanes]
    receipt = {"workers": bounds, "controls": list(controls)}
    if None in bounds:
        return receipt | {"feasible_clock": False, "balanced": None, "assigned": None}
    count = len(lanes)
    work = [row[0] for row in bounds]
    limit = min(controls) - 1
    balanced_min = (sum(work) + count - 1) // count
    balanced_cost = max(0, sum(work) - limit * count)
    assigned_min = max(work)
    assigned_cost = sum(max(0, item - limit) for item in work)
    need(
        0 <= balanced_min <= assigned_min
        and 0 <= balanced_cost <= assigned_cost
        and (balanced_min > limit) == (balanced_cost > 0)
        and (assigned_min > limit) == (assigned_cost > 0),
        "inconsistent work limit",
    )
    return receipt | {
        "feasible_clock": True,
        "balanced": {
            "lower_ns": balanced_min,
            "necessary_charge_cut_ns": balanced_cost,
        },
        "assigned": {
            "lower_ns": assigned_min,
            "necessary_charge_cut_ns": assigned_cost,
        },
    }
