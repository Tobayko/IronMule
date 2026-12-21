"""Can an earlier CUDA calibration help on another A6000 with a fresh grid?

The eight training hosts each contribute one first grid and one target,
the mean log ratios over their next three grids. Weight hosts equally.
Each test host supplies a first grid for inference, never for fitting.
"""
from __future__ import annotations

import math
from statistics import fmean

import numpy as np

from ironmule import reduction_policy
from ironmule._experience_store import encode, sha

from . import kernel_prior

SHAPES = kernel_prior._SHAPES
WIDTHS = kernel_prior._WIDTHS
INCUMBENT = (256, 64)
BASE = SHAPES.index(INCUMBENT)


def _relative(grid):
    times = reduction_policy._grid(grid)
    return np.array([[math.log(times[(*shape, w)] / times[(*INCUMBENT, w)])
                      for w in WIDTHS] for shape in SHAPES])


def fit(studies):
    """Estimate how much each width's local deviation persists in the next grids."""
    if len(studies) < 2:
        raise ValueError("need multiple devices")
    kernel_prior._observations(studies, set())
    x = np.stack([_relative(rows[0]) for rows in studies])
    y = np.stack([np.mean([_relative(grid) for grid in rows[1:]], axis=0) for rows in studies])
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    # A weight of zero ignores short-lived shifts. A weight of one keeps
    # all of the current deviation from the historical mean for this cell.
    num = np.sum((x - xm) * (y - ym), axis=(0, 1))
    den = np.sum((x - xm) ** 2, axis=(0, 1))
    weights = np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), 0, 1)
    return {"studies": len(studies), "local_weights": weights.tolist(),
            "offsets": (ym - weights * xm).tolist(), "widths": list(WIDTHS),
            "shapes": list(map(list, SHAPES)), "reference": list(INCUMBENT)}


def _forecast(model, local):
    weights = np.asarray(model["local_weights"])
    offsets = np.asarray(model["offsets"])
    if (encode(model["widths"]) != encode(WIDTHS) or encode(model["shapes"]) != encode(SHAPES)
            or encode(model["reference"]) != encode(INCUMBENT)
            or weights.shape != (len(WIDTHS),) or offsets.shape != local.shape
            or not np.isfinite(offsets).all() or not (np.all(weights >= 0) and np.all(weights <= 1))
            or np.any(offsets[BASE])):
        raise ValueError("invalid calibration model")
    return offsets + weights * local


def _select(local, expected):
    # A candidate must clear the incumbent at *every* width in both views.
    # Otherwise preserve it. This is a lab probe priority, never an install.
    eligible = np.flatnonzero(np.max(np.maximum(local, expected), axis=1) < 0)
    if not len(eligible):
        return BASE
    return min(map(int, eligible), key=lambda i: (float(np.mean(expected[i])), SHAPES[i]))


def suggest(model, first_grid):
    local = _relative(first_grid)
    idx = _select(local, _forecast(model, local))
    return {"probe": list(SHAPES[idx]) if idx != BASE else None, "parent": list(INCUMBENT),
            "scope": "lab-only", "performance_evidence": False, "serving_authorized": False}


def _score(index, targets):
    ratios = [float(np.mean(values[index])) for values in targets]
    return {"shape": list(SHAPES[index]), "ratio_to_incumbent": math.exp(fmean(ratios)),
            "four_ratio": math.exp(fmean(float(v[index, WIDTHS.index(4)]) for v in targets)),
            "worst_ratio": math.exp(max(float(np.max(v[index])) for v in targets)),
            "grids": len(targets), "faster_grids": sum(value < 0 for value in ratios)}


def _test(model, study):
    local = _relative(study[0])
    forecast = _forecast(model, local)
    selected = {"first_grid": int(local.mean(axis=1).argmin()), "trained": int(forecast.mean(axis=1).argmin()),
                "first_guarded": _select(local, local), "trained_guarded": _select(local, forecast)}
    # All choices are frozen before the remaining measurements are scored.
    targets = [_relative(grid) for grid in study[1:]]
    return {name: _score(idx, targets) for name, idx in selected.items()}


def compare(training, later, external):
    seen = set()
    kernel_prior._observations(training, seen)
    model = fit(training)
    kernel_prior._observations(later, seen)
    # Earlier sessions are an independent transfer check. One has only two
    # completed grids. Never pad it with observations from another session.
    if not external or any(len(rows) not in (2, 4) for rows in external):
        raise ValueError("missing external calibration")
    for study in external:
        for rows in study:
            times = reduction_policy._grid(rows)
            key = tuple(times[k] for k in kernel_prior._CELLS)
            if key in seen:
                raise ValueError("duplicate external calibration")
            seen.add(key)
    return {"model": model, "model_sha256": sha(encode(model)),
            "later": [_test(model, study) for study in later],
            "external": [_test(model, study) for study in external],
            "scope": "lab-only", "performance_evidence": False, "serving_authorized": False}
