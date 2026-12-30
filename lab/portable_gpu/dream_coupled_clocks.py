"""Joint mixed-wave necessary conditions, never a service qualification.

A clock reduction before first content moves completion by exactly the same
time. The later interval includes queuing, execution and delivery. A change
in host scheduling could move either interval in either direction.
"""

from fractions import Fraction
from itertools import combinations, product

from . import dream_noise_http as http

need = http.need
HANDLES = (
    "lead55.first",
    "lead55.after",
    "lead_other.first",
    "lead_other.after",
    "tail.first",
    "tail.after",
)
ALL = tuple(range(len(HANDLES)))
PAIRS = tuple(combinations(ALL, 2))
METRICS = tuple("mixed." + k for k in http.archive.METRICS)


def vector(group, t, e):
    return tuple(t if k == group else e - t if k == group + 1 else 0 for k in ALL)


def constraints(period, arm=1):
    """Expand max(first-wave end)+max(tail end) into 16 x 2 inequalities.

    All coefficients are nonnegative, so initially met criteria stay met.
    A placebo contrast treats one incumbent as a candidate vs the other.
    """
    http.veto.bounds.check(period)
    gate = period["mixed_tps_gated"]
    need(
        type(arm) is int and arm in (0, 1, 2) and type(gate) is bool,
        "arm or throughput scope",
    )
    jobs = period["mixed_requests"][arm]
    refs = [i for i in (0, 2) if i != arm]
    first, end, rate = [tuple(map(Fraction, period["values"][m])) for m in METRICS]
    tcap = min(first[i] for i in refs)
    ecap = min(end[i] for i in refs)
    floor = max(rate[i] for i in refs)
    need(sum(j[0] == 55 for j in jobs[:16]) == 5, "unexpected task mix")
    rows = []

    def add(key, weights, cap):
        excess = sum(weights) - cap
        if excess > 0:
            rows.append((key, weights, excess, cap))

    spans = []
    for i, (prompt, _, t, e, _) in enumerate(jobs):
        group = 4 if i >= 16 else (0 if prompt == 55 else 2)
        t, e = Fraction(t), Fraction(e)
        add("first", vector(group, t, t), tcap)
        spans.append(vector(group, t, e))
        add("end", spans[-1], ecap)
    if gate and rate[arm] < floor:
        # Keep the actual candidate token count even when controls differ.
        limit = sum(j[1] for j in jobs) * 1000 / floor
        for a, b in product(spans[:16], spans[16:]):
            add("rate", tuple(x + y for x, y in zip(a, b, strict=True)), limit)
        need(any(row[0] == "rate" for row in rows), "inconsistent rate evidence")
    return rows


def cost(rows, handles):
    """Smallest common fractional reduction or None if frozen clocks prevent it."""
    required = Fraction(0)
    for _, v, excess, _ in rows:
        available = sum(v[k] for k in handles)
        if available < excess:
            return None
        required = max(required, excess / available)
    return required


def residual(rows, handles, s):
    return float(
        max(
            [
                0,
                *(
                    (gap - s * sum(v[k] for k in handles)) / cap
                    for _, v, gap, cap in rows
                ),
            ]
        )
    )


def solve(rows):
    full = cost(rows, ALL)
    need(full is not None and 0 <= full <= 1, "bad clock system")

    def fraction(handles):
        scale = cost(rows, handles)
        return None if scale is None else float(scale)

    return {
        "all": float(full),
        "pairs": [fraction(pair) for pair in PAIRS],
        "loss": [residual(rows, pair, full) for pair in PAIRS],
        "before": residual(rows, (), 0),
        "first_only": fraction((0, 2, 4)),
        "after_only": fraction((1, 3, 5)),
        "tail_only": fraction((4, 5)),
        "lead_only": fraction((0, 1, 2, 3)),
        "lead55_only": fraction((0, 1)),
        "both55_and_tail": fraction((0, 1, 4, 5)),
        "handles_needed": next(
            n
            for n in range(7)
            if any(cost(rows, h) is not None for h in combinations(ALL, n))
        ),
        "active": sorted({k for k, *_ in rows}),
    }


def attempt(trial):
    periods = trial["rounds"]
    need(
        trial["status"] == "veto"
        and tuple(r["order"] for r in periods) == http.margin.ORDERS
        and [r["seed"] for r in periods] == list(http.archive.paired_35b.SEEDS),
        "order or veto",
    )
    by_order = [constraints(p) for p in periods]
    union = by_order[0] + by_order[1]
    controls = []
    for arm in (0, 2):
        controls.append(solve([row for p in periods for row in constraints(p, arm)]))
    without_rate = solve([row for row in union if row[0] != "rate"])
    return {
        "orders": [solve(r) for r in by_order],
        "both": solve(union),
        "placebos": controls,
        "without_rate": without_rate,
        "copy_blocked": any(http.veto.classify(p)["copy_loss"] for p in periods),
        "throughput_gated": all(p["mixed_tps_gated"] for p in periods),
    }
