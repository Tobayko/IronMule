"""Fit a CPU cost model for a private CUDA experiment. Only Dream selects trials."""

from __future__ import annotations

import math
from contextlib import closing

import numpy as np

from . import dream, reduce_codegen

WIDTHS = (1, 2, 4, 8, 16)
ARMS = tuple(reduce_codegen.schedules())


def _arm(shape):
    return "%dx%d" % tuple(shape)


def _features(t, p, w):
    # Log steps from the centre of each axis, plus shape interactions.
    a, b, c = math.log2(t / 256), math.log2(p / 32), math.log2(w / 4)
    return [1., a, b, c, a*b, a*c, b*c, a*a, b*b, c*c, max(0., b+c)]


def _grid(rows):
    grid = {}
    for entry in rows:
        key = tuple(entry[k] for k in ("threads", "parts", "rows"))
        us = entry["us"]
        if (not all(type(v) is int for v in key) or key[:2] not in ARMS or key[2] not in WIDTHS
                or key in grid or type(us) not in (int, float) or not 0 < us < 1e9):
            raise ValueError("invalid calibration row")
        grid[key] = us
    if len(grid) != len(WIDTHS) * len(ARMS):
        raise ValueError("incomplete CUDA calibration")
    return grid


def _fit(grids):
    x, y = [], []
    for rows in grids:
        grid = _grid(rows)
        for t, p, w in sorted(grid):
            x.append(_features(t, p, w))
            y.append(math.log(grid[t, p, w] / grid[(*reduce_codegen.DEFAULT, w)]))
    if not x:
        raise ValueError("no measurements")
    design = np.array(x)
    weights = np.linalg.solve(design.T @ design + .05 * np.eye(design.shape[1]), design.T @ y)
    if not np.isfinite(weights).all():
        raise ValueError("invalid fit")
    return weights, {"version": 1, "training_rows": len(x), "weights": weights.tolist(),
                     "mean_squared_error": float(np.mean((design @ weights - y) ** 2))}


def train(grids, history=()):
    """Rebuild the model from verified local observations, including failed experiments.

    Fit regularized log time relative to the default at each width. Replay HTTP
    outcomes separately so kernel measurements alone can never qualify a plan.
    """
    weights, fit = _fit(grids)
    predictions = [float(np.mean([weights @ _features(t, p, w) for w in WIDTHS])) for t, p in ARMS]
    arms = [_arm(s) for s in ARMS]
    config = {**dream.DEFAULT_CONFIG, "min_gain_per_s": 0.}
    with closing(dream.Planner(config, arms=arms)) as planner:
        for record in history:
            name = _arm(record["shape"])
            if record["passed"] is True:
                planner.observe(name, record["log_ratio"], record["seconds"])
            else:
                planner.fail(name, record["seconds"])
        index, score = planner.choose(arms, predictions, 0.)
        return {**fit,
                "predictions": dict(zip(arms, predictions, strict=True)),
                "replay": {name: planner.status(name) for name in arms},
                "shape": list(ARMS[index]) if index >= 0 else None, "score": score}


def next_trial(grids, history, champion_shape):
    """Select a fresh CUDA shape relative to the latest qualified champion.

    Replay the local chronology into Dream. Spread observed residuals and failures
    to nearby shapes in log-shape space so experience can guide untried arms;
    only passed records advance the historical champion. These are predictions,
    never qualification evidence. The caller must revoke wins before replay.
    """
    def shape(value):
        if type(value) not in (list, tuple) or len(value) != 2 or any(type(v) is not int for v in value):
            raise ValueError("invalid trial shape")
        result = tuple(value)
        if result not in ARMS:
            raise ValueError("unknown trial shape")
        return result

    champion = reduce_codegen.DEFAULT if champion_shape is None else shape(champion_shape)
    if type(history) is not list:
        raise ValueError("invalid trial history")
    weights, fit = _fit(grids)
    base = {s: float(np.mean([weights @ _features(*s, w) for w in WIDTHS])) for s in ARMS}
    attempted, observations, incumbent = set(), [], reduce_codegen.DEFAULT
    for record in history:
        if type(record) is not dict:
            raise ValueError("invalid trial record")
        current = shape(record.get("shape"))
        passed, status, seconds = record.get("passed"), record.get("status"), record.get("seconds")
        if (type(passed) is not bool or status not in ("passed", "veto", "error", "invalid", "withdrawn")
                or passed != (status == "passed") or type(seconds) not in (int, float)
                or not math.isfinite(seconds) or seconds <= 0 or current in attempted):
            raise ValueError("invalid trial record")
        effect = record.get("log_ratio")
        if passed and (type(effect) not in (int, float) or not math.isfinite(effect)):
            raise ValueError("invalid trial effect")
        # A success measures candidate/champion log cost. A failure is an
        # adverse local signal, not a fabricated measured log ratio.
        residual = float(effect) - (base[current] - base[incumbent]) if passed else .25
        observations.append((current, passed, float(effect) if passed else None, float(seconds), residual))
        attempted.add(current)
        if passed:
            incumbent = current
    names = [_arm(s) for s in ARMS]
    adjusted = {}
    for arm in ARMS:
        influence = []
        for other, _, _, _, residual in observations:
            distance = abs(math.log2(arm[0] / other[0])) + abs(math.log2(arm[1] / other[1]))
            influence.append((math.exp(-distance), residual))
        adjusted[arm] = base[arm] + sum(w * r for w, r in influence) / (1. + sum(w for w, _ in influence))
    eligible = [s for s in ARMS if s not in attempted and s != champion]
    config = {**dream.DEFAULT_CONFIG, "min_gain_per_s": 0.}
    with closing(dream.Planner(config, arms=names)) as planner:
        for arm, passed, effect, seconds, _ in observations:
            if passed:
                planner.observe(_arm(arm), effect, seconds)
            else:
                planner.fail(_arm(arm), seconds)
        candidates = [_arm(s) for s in eligible]
        relative = [adjusted[s] - adjusted[champion] for s in eligible]
        index, score = planner.choose(candidates, relative, 0.) if eligible else (-1, 0.)
        if eligible and index < 0:
            # Extreme predicted differences can underflow expected improvement.
            # Preserve the predicted ordering while rescaling into Dream's
            # numerically useful range, so None means the pool is exhausted.
            scale = max(1., max(abs(value) for value in relative))
            index, score = planner.choose(candidates, [value / scale for value in relative], 0.)
        return {**fit,
                "predictions": {_arm(s): adjusted[s] - adjusted[champion] for s in ARMS},
                "replay": {name: planner.status(name) for name in names},
                "shape": list(eligible[index]) if index >= 0 else None, "score": score}
