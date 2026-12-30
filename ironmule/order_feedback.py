"""Conservative feedback on one finite order intervention, in nanoseconds."""

from itertools import permutations
from statistics import median

from . import order_control


def compare(values):
    """Compare two clocks, retaining losses even when a summary looks favorable.

    The caller must enforce matching inputs and arm identity. Use the same
    placebo bound for harm as for benefit. Overlap is inconclusive, never
    evidence of equivalence.
    """
    if (
        type(values) is not list
        or len(values) != 16
        or any(
            type(row) is not list
            or len(row) != 2
            or any(type(x) is not int or x <= 0 or x >= 120_000_000_000 for x in row)
            or row[0] > row[1]
            for row in values
        )
    ):
        raise ValueError("unmatched nanosecond clocks")
    labels = order_control.design()["labels"]
    pairs = [(i, i + 1) if labels[i] == "A" else (i + 1, i) for i in range(0, 8, 2)]
    ms = [[x / 1e6 for x in row] for row in values]
    original = order_control.check(ms[:8], ms[8:])
    results = []
    for k, column in enumerate(zip(*values, strict=True)):
        a = [column[8 + i] for i, _ in pairs]
        b = [column[8 + j] for _, j in pairs]
        placebo = [column[j] - column[i] for i, j in pairs]
        deltas = [y - x for x, y in zip(a, b, strict=True)]
        bound = max(map(abs, placebo))
        faster = max(b) < min(a) and max(deltas) < -bound
        slower = min(b) > max(a) and min(deltas) > bound
        # The measured evidence stays integral. A discrepancy at the floating
        # point boundary cannot authorize a favorable result.
        if faster != original["clocks"][k]["separated"]:
            raise ValueError("ambiguous placebo boundary")
        results.append(
            {
                "a_median": median(a),
                "b_median": median(b),
                "placebo": placebo,
                "paired": deltas,
                "median": median(deltas),
                "separated": faster,
                "harm": slower,
                "losses": sum(delta > 0 for delta in deltas),
                "worst_loss": max(0, max(b) - min(a)),
            }
        )
    return {
        "values": values,
        "checks": results,
        "unresolved": original["unresolved"],
        "adopt": False,
        "launch_authorized": False,
        "causal_proof": False,
    }


def prediction_error(clock, forecast):
    """Four held-out residuals, compared to the same zero-change forecast."""
    if type(forecast) not in (int, float) or not abs(forecast) < 120_000_000_000:
        raise ValueError("invalid forecast")
    actual = clock["paired"]
    residuals = [v - forecast for v in actual]
    return {
        "forecast": forecast,
        "actual_median": median(actual),
        "residuals": residuals,
        "mean_absolute_error": sum(map(abs, residuals)) / len(actual),
        "zero_mean_absolute_error": sum(map(abs, actual)) / len(actual),
        "direction_supported": bool(
            (forecast < 0 and clock["separated"]) or (forecast > 0 and clock["harm"])
        ),
    }


def serial_bound(durations):
    """Explore a small fixed-work counterfactual, with no gaps or overlap.

    Jobs served in one call share its completion. This says nothing about
    changes to the calls themselves, contention or actual device timing.
    """
    if (
        type(durations) is not list
        or not 2 <= len(durations) <= 6
        or any(type(x) is not int or not 0 < x < 120_000_000_000 for x in durations)
    ):
        raise ValueError("unbounded serial model")

    def completion(order):
        at = 0
        clocks = [0] * len(durations)
        for k in order:
            at += durations[k]
            clocks[k] = at
        return clocks

    baseline = completion(range(len(durations)))
    count = safe = improves = 0
    for order in permutations(range(len(durations))):
        result = completion(order)
        count += 1
        if all(r <= b for r, b in zip(result, baseline, strict=True)):
            safe += 1
            improves += result != baseline
    return {
        "permutations": count,
        "no_delayed_call": safe,
        "strict_improvements": improves,
        "assumption": "serial_fixed_work_no_gaps",
        "measured": False,
    }
