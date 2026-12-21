"""Frozen out-of-study predictions from verified CUDA calibration grids.

The caller verifies origin, hardware, chronology and the numerical oracle.
Timings train a search prior only. Dream still needs fresh local measurements.
"""
from __future__ import annotations

import math
from statistics import fmean, median

from ironmule import reduce_codegen, reduction_policy

_SHAPES = tuple(sorted(reduction_policy.ARMS))
_WIDTHS = reduction_policy.WIDTHS
_CELLS = tuple((*s, w) for s in _SHAPES for w in _WIDTHS)


def _observations(studies, seen):
    """Deduplicate actual grid contents independently of row order or numeric encoding."""
    if type(studies) is not list or not studies:
        raise ValueError("missing CUDA studies")
    result = []
    for study in studies:
        if type(study) is not list or len(study) != 4:
            raise ValueError("expected four calibrations per study")
        values = []
        for rows in study:
            if (type(rows) is not list or len(rows) != len(_CELLS)
                    or any(type(r) is not dict or set(r) != {"threads", "parts", "rows", "us"} for r in rows)):
                raise ValueError("invalid calibration layout")
            grid = reduction_policy._grid(rows)
            key = tuple(grid[k] for k in _CELLS)
            if key in seen:
                raise ValueError("duplicate CUDA calibration")
            seen.add(key)
            ratios = {k: grid[k] / grid[(*reduce_codegen.DEFAULT, k[2])] for k in _CELLS}
            if not all(math.isfinite(x) and x > 0 for x in ratios.values()):
                raise ValueError("invalid relative timing")
            values.append({k: math.log(x) for k, x in ratios.items()})
        result.append(values)
    return result


def _model(predictions, count):
    """Break ties by the pair (threads, parts). One global shape follows the v1 objective."""
    def best(widths):
        return list(min(_SHAPES, key=lambda s: fmean(predictions[(*s, w)] for w in widths)))

    return {"training_rows": count * 4 * len(_CELLS), "global_shape": best(_WIDTHS),
            "by_width": {str(w): best([w]) for w in _WIDTHS},
            "log_ratios": {reduction_policy._arm(s): [predictions[(*s, w)] for w in _WIDTHS] for s in _SHAPES}}


def _fit(training, observations):
    models = {}
    # Use both sample sizes for each estimator to separate more data from a model change.
    for prefix, n in (("first", 1), ("pooled", len(training))):
        weights, _ = reduction_policy._fit([grid for study in training[:n] for grid in study])
        ridge = {k: float(weights @ reduction_policy._features(*k)) for k in _CELLS}
        robust = {k: median(median(grid[k] for grid in study) for study in observations[:n]) for k in _CELLS}
        models[prefix + "_ridge"] = _model(ridge, n)
        models[prefix + "_median"] = _model(robust, n)
    return models


def _metrics(model, grids, widths):
    """A ratio of 1.0 is a tie. The oracle minimizes time separately per grid and width."""
    errors, single, routed, oracle = [], [], [], []
    for grid in grids:
        for w in widths:
            single.append(grid[(*model["global_shape"], w)])
            routed.append(grid[(*model["by_width"][str(w)], w)])
            oracle.append(min(grid[(*s, w)] for s in _SHAPES))
            for s in _SHAPES:
                forecast = model["log_ratios"][reduction_policy._arm(s)][_WIDTHS.index(w)]
                errors.append(abs(forecast - grid[(*s, w)]))
    return {"absolute_log_error": fmean(errors),
            "single_ratio_to_default": math.exp(fmean(single)),
            "single_ratio_to_best": math.exp(fmean(single) - fmean(oracle)),
            "routed_ratio_to_default": math.exp(fmean(routed)),
            "routed_ratio_to_best": math.exp(fmean(routed) - fmean(oracle))}


def _score(model, studies):
    def metrics(grids):
        return {**_metrics(model, grids, _WIDTHS), "width_4": _metrics(model, grids, [4])}

    return {"studies": [metrics(study) for study in studies],
            "overall": metrics([g for study in studies for g in study])}


def compare(training, held_out):
    """Fit on complete earlier studies, then evaluate fixed forecasts on later studies."""
    seen = set()
    observations = _observations(training, seen)
    if len(training) < 2:
        raise ValueError("need a second prior study")
    models = _fit(training, observations)
    later = _observations(held_out, seen)
    return {"training_studies": len(training), "test_studies": len(later), "widths": list(_WIDTHS),
            "default": list(reduce_codegen.DEFAULT), "models": models,
            "scores": {name: _score(model, later) for name, model in models.items()},
            "scope": "offline-cuda-calibration-only", "serving_authorized": False, "performance_evidence": False}
