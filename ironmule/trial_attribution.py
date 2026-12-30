"""Separate acquisition and measured wall time from parallel worker charges.

One launch can overlap preparation on one lane and dot products on another.
A late lane, a runnable lane and a stalled lane may look identical on a wall
clock. This module reports overlap and bounds, never a scheduler diagnosis.
"""

from dataclasses import dataclass
from itertools import pairwise


def _check(condition):
    if not condition:
        raise ValueError("invalid or inconsistent team interval")


def _stamp(t):
    return type(t) is int and 0 <= t < 2**63


@dataclass(frozen=True)
class Lane:
    arrived: int
    begin: int
    prepared: int
    end: int
    cpu_before: int
    cpu_after: int

    def __post_init__(self):
        _check(
            all(
                _stamp(x)
                for x in (
                    self.arrived,
                    self.begin,
                    self.prepared,
                    self.end,
                    self.cpu_before,
                    self.cpu_after,
                )
            )
            and self.arrived <= self.begin <= self.prepared < self.end
            and self.cpu_before < self.cpu_after
        )


# These are disjoint *wall* spans. "Gap" can include joining the initial
# barrier and any interval not covered by either worker phase.
CATEGORIES = ("gap", "preparing", "mixed", "one_body", "parallel_body")


def partition(start, stop, lanes):
    """Split one externally timed acquisition. Worker CPU stays on another axis."""
    _check(
        _stamp(start)
        and _stamp(stop)
        and start < stop
        and type(lanes) is tuple
        and 1 <= len(lanes) <= 64
        and all(type(t) is Lane for t in lanes)
    )
    release = max(t.arrived for t in lanes)
    a = min(t.arrived for t in lanes)
    b = max(t.end for t in lanes)
    _check(start <= a and b <= stop and all(t.begin >= release for t in lanes))
    endpoints = sorted({a, b}.union(*({t.begin, t.prepared, t.end} for t in lanes)))
    spans = dict.fromkeys(CATEGORIES, 0)
    lane_setup = lane_body = 0
    for left, right in pairwise(endpoints):
        setup = sum(t.begin <= left < t.prepared for t in lanes)
        body = sum(t.prepared <= left < t.end for t in lanes)
        if setup:
            grade = "mixed" if body else "preparing"
        elif body:
            grade = "parallel_body" if body > 1 else "one_body"
        else:
            grade = "gap"
        spans[grade] += right - left
        lane_setup += (right - left) * setup
        lane_body += (right - left) * body
    _check(
        sum(spans.values()) == b - a
        and lane_setup == sum(t.prepared - t.begin for t in lanes)
        and lane_body == sum(t.end - t.prepared for t in lanes)
    )
    prefix = a - start
    suffix = stop - b
    charge = sum(t.cpu_after - t.cpu_before for t in lanes)
    # The thread clock brackets the stamped body. Its first read follows
    # the barrier and its last read precedes return to the outer caller.
    valid = all(t.cpu_after - t.cpu_before <= stop - release for t in lanes)
    low = sum(
        max(0, t.cpu_after - t.cpu_before - (t.prepared - release) - (stop - t.end))
        for t in lanes
    )
    high = sum(min(t.end - t.prepared, t.cpu_after - t.cpu_before) for t in lanes)
    if valid:
        _check(0 <= low <= high <= lane_body)
    # This counterfactual assumes that shortening the preparation of one
    # lane shifts only that lane's body, keeping its duration and all lane
    # start times intact. Do not equate it with an achievable acceleration.
    saving = b - max(t.begin + (t.end - t.prepared) for t in lanes)
    _check(0 <= saving <= max(t.prepared - t.begin for t in lanes))
    return {
        "wall": spans,
        "measured_ns": b - a,
        "acquisition_ns": stop - start,
        "outer_ns": [prefix, suffix],
        "preparation_lane_ns": lane_setup,
        "body_lane_ns": lane_body,
        "charged_ns": charge,
        "body_charge_bounds_ns": [low, high] if valid else None,
        "free_preparation_fixed_start_saving_ns": saving,
        "estimated_only": True,
    }


def comparison(control, candidate, counter):
    """Decompose a signed difference against the *same* faster control throughout."""
    trials = (control, candidate, counter)
    rows = [partition(*args) for args in trials]
    _check(len({len(x[2]) for x in trials}) == 1)
    cuts = sorted((args[0], args[1]) for args in trials)
    _check(all(a[1] <= b[0] for a, b in pairwise(cuts)))
    faster = 0 if rows[0]["measured_ns"] <= rows[2]["measured_ns"] else 2
    selected = rows[faster]
    b = rows[1]
    wall = {k: b["wall"][k] - selected["wall"][k] for k in CATEGORIES}
    dt = b["measured_ns"] - selected["measured_ns"]
    charges = [item["body_charge_bounds_ns"] for item in rows]
    valid = all(v is not None for v in charges)
    _check(sum(wall.values()) == dt)
    return {
        "control": faster,
        "wall_delta_ns": wall,
        "measured_delta_ns": dt,
        "acquisition_delta_ns": b["acquisition_ns"] - selected["acquisition_ns"],
        "charged_delta_ns": b["charged_ns"] - selected["charged_ns"],
        "body_charge_delta_bounds_ns": [
            charges[1][0] - charges[faster][1],
            charges[1][1] - charges[faster][0],
        ]
        if valid
        else None,
        "body_charge_bounds_ns": charges,
        "setup_alone_insufficient_fixed_starts": dt
        >= b["free_preparation_fixed_start_saving_ns"],
        "candidate": b,
        "baseline": selected,
        "causal": False,
    }
