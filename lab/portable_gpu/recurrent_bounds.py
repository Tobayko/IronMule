"""What fraction of the measured CPU calls would have to disappear?

These are optimistic requirements at fixed dispatch, output, downstream work
and release dependencies. They are conditional, not measured speedups. A
different algorithm may change any of those assumptions.
"""

from __future__ import annotations

from fractions import Fraction

from ironmule import critical_path as cp

from . import recurrent_assessment as audit
from . import recurrent_panel as p

PPM = 1_000_000


def clock(raw):
    """Calls are serialized on this worker. Wall time is never charged per user."""
    spans = [cp.Span("decode" if n == m else "prefill", "cpu", a, b) for a, b, n, m in raw["calls"]]
    wall = raw["elapsed"]
    used = cp.occupancy(wall, spans)
    counts = audit.accounting(raw)
    p.require(used["peak_concurrency"] == 1 and used["duplicate_ns"] == 0
              and used["uncovered_ns"] == counts["other"], "native time partition")
    # Each client can only benefit from the part in its own outstanding
    # interval. A late release after the first group moves with that group.
    client = []
    for row in raw["rows"]:
        arrival = row["arrival"]
        receipt = {}
        for edge in ("first", "stop"):
            end = row[edge]
            by = {"prefill": 0, "decode": 0}
            for item in spans:
                by[item.family] += max(0, min(end, item.stop) - max(arrival, item.start))
            rest = end - arrival - sum(by.values())
            p.require(rest >= 0, "client overlap")
            receipt[edge] = {"total": end - arrival, **by, "other": rest}
        client.append(receipt)
    return {
        "client": client, "wall": wall, "other": used["uncovered_ns"],
        "limits": {k: cp.amdahl(wall, v, Fraction(4, 5))
                   for k, v in (("prefill", counts["prefix"] + counts["prefill"]), ("decode", counts["decode"]))},
    }


def _values(record, edge, kind, fraction):
    # Twice the ppm-scaled duration makes all comparisons exact even at
    # an even-width median. Re-sort after each proposed change.
    entries = [r[edge] for r in record["client"]]
    shifted = sorted(x["total"] * PPM - x[kind] * fraction for x in entries)
    n = len(shifted)
    return (
        shifted[n // 2] + shifted[(n - 1) // 2],
        2 * shifted[(95 * n - 1) // 100],
        2 * shifted[-1],
    )


def minimum(arms, kind, edges):
    """Smallest uniform fractional saving to reach both control latency profiles."""
    p.require(kind in ("prefill", "decode") and edges in (("first",), ("first", "stop")), "bound")
    targets = {edge: tuple(map(min, zip(*[_values(arms[k], edge, kind, 0) for k in ("A", "AA")], strict=True)))
               for edge in edges}

    def enough(fraction):
        return all(all(x <= y for x, y in zip(_values(arms["B"], edge, kind, fraction), targets[edge], strict=True))
                   for edge in edges)

    if not enough(PPM):
        return None
    low, high = -1, PPM
    while low + 1 < high:
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high


def diagnose(ex):
    arms = {k: clock(ex[k]) for k in audit.ORDINARY}
    deficits = []
    for i, row in enumerate(arms["B"]["client"]):
        data = {}
        for edge in ("first", "stop"):
            target = min(arms[k]["client"][i][edge]["total"] for k in ("A", "AA"))
            gap = max(0, row[edge]["total"] - target)
            data[edge] = {"target_ns": target, "excess_ns": gap, "observed": row[edge]}
        deficits.append(data)
    return {
        "load": ex["name"], "order": ex["order"],
        "per_client": deficits, "limits": arms["B"]["limits"],
        "required_reduction_ppm": {
            name: {kind: minimum(arms, kind, ends) for kind in ("prefill", "decode")}
            for name, ends in (("ttft", ("first",)), ("latency_and_ttft", ("first", "stop")))
        },
        "conditional": True, "vote": None, **p.DENY,
    }


def report(examples):
    comparisons = [diagnose(ex) for ex in examples]
    ttft = [c["required_reduction_ppm"]["ttft"] for c in comparisons]
    full = [c["required_reduction_ppm"]["latency_and_ttft"] for c in comparisons]
    return {
        "comparisons": comparisons,
        "regressed_first": sum(x["prefill"] != 0 for x in ttft),
        "first_outside_decode": sum(x["decode"] is None for x in ttft),
        "first_outside_prefill": sum(x["prefill"] is None for x in ttft),
        "either_outside_decode": sum(x["decode"] is None for x in full),
        "either_outside_prefill": sum(x["prefill"] is None for x in full),
        "hardware_limit_inferred": False, "post_hoc": True, **p.DENY,
    }
