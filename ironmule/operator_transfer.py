"""Small offline CPU calibrator for projection costs. Never a dispatch gate."""

from math import isfinite
from statistics import mean, median


def _check(ok):
    if not ok:
        raise ValueError("invalid calibration panel")


def _line(rows, penalty):
    # Regress towards the training mean. Width is the only feature.
    x = mean(n for n, _ in rows)
    y = mean(v for _, v in rows)
    slope = sum((n - x) * (v - y) for n, v in rows) / (
        penalty + sum((n - x) ** 2 for n, _ in rows)
    )
    return y - slope * x, slope


def fit(rows):
    """Learn a width response from two ordered contrasts per isolated width.

    Remove both directions of the same width together for tuning. Do not
    extrapolate outside the training support or infer the cost of a wave.
    """
    _check(type(rows) is list and len(rows) >= 4)
    seen = set()
    samples = []
    for n, left, right in rows:
        _check(type(n) is int and 2 <= n <= 16 and n not in seen)
        _check(
            all(
                type(v) in (float, int) and isfinite(v) and v < 1 for v in (left, right)
            )
        )
        seen.add(n)
        samples.append((n, (left + right) / 2))
    candidates = (0, 1, 4, 16, 64)

    def score(penalty):
        losses = []
        for n, left, right in rows:
            a, b = _line([(x, v) for x, v in samples if x != n], penalty)
            losses.extend(abs(a + b * n - v) for v in (left, right))
        return mean(losses)

    errors = [score(k) for k in candidates]
    choice = min(range(len(errors)), key=lambda i: (errors[i], -candidates[i]))
    penalty = candidates[choice]
    a, b = _line(samples, penalty)
    fixed = median(v for _, v in samples)
    forecasts = []
    for n, v in sorted(samples):
        forecasts.append(
            [n, {"ridge": a + b * n, "pooled": fixed, "observed": v, "null": 0.0}]
        )
    return {
        "forecasts": forecasts,
        "slope": b,
        "intercept": a,
        "penalty": penalty,
        "validation_mae": errors,
        "penalties": list(candidates),
        "adopt": False,
    }


def audit(frozen, realized):
    """One vote per load and direction, independent of the number of calls."""
    forecasts = dict(frozen["forecasts"])
    _check(len(forecasts) == len(frozen["forecasts"]) and len(realized) >= 2)
    methods = ("ridge", "pooled", "observed", "null")
    losses = []
    for case in realized:
        _check(len(case) == 2)
        by_direction = []
        for events in case:
            _check(len(events) > 0)
            for n, v in events:
                _check(
                    type(n) is int
                    and n in forecasts
                    and type(v) in (float, int)
                    and isfinite(v)
                    and v < 1
                )
            by_direction.append(
                {k: mean(abs(forecasts[n][k] - v) for n, v in events) for k in methods}
            )
        losses.append({k: mean(d[k] for d in by_direction) for k in methods})
    overall = {k: mean(row[k] for row in losses) for k in methods}
    better = all(all(row["ridge"] < row[k] for k in methods[1:]) for row in losses)
    return {
        "mae": overall,
        "per_load": losses,
        "strict_advantage": better,
        "retire": not better,
        "sampled_widths": sorted({n for case in realized for d in case for n, _ in d}),
        "adopt": False,
        "service_prediction": None,
    }
