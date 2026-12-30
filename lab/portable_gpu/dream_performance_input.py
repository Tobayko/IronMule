"""Build the same pre-trial features for a new local proposal and old exports."""

from __future__ import annotations

from math import expm1, log2
from statistics import median

from ironmule import performance_learning as learn
from ironmule import reduce_codegen, reduction_policy, ttft_feedback
from ironmule._experience_store import encode, sha
from ironmule.resource_roofline import _key

from . import performance_observation as obs


def _check(rule):
    if not rule:
        raise ValueError("invalid pre-trial features")


def _clip(x):
    return round(max(-1.0, min(1.0, x)), 9)


def _signed(x, higher):
    # The direct probe gives a bounded proxy only on its native dimensions.
    # No observation of a serving metric is implied by a direct measurement.
    x = 2 * _clip(x / 2)
    return _clip(expm1(x) if higher else -expm1(-x))


def probe(screen, plan):
    y = [0.0] * learn.ORDER
    delta = []
    if "triple" in plan:
        controls = [
            r["sample"] for r in screen["rows"] if r["plan"] == screen["baseline"]
        ]
        samples = [r["sample"] for r in screen["rows"] if r["plan"] == plan]
        _check(len(controls) == len(samples) == 2 and plan != screen["baseline"])
        values = ttft_feedback.predict(samples, controls)
        _check(len(values) == 12)
        for i, width in enumerate(ttft_feedback.WIDTHS):
            for j, name in enumerate(ttft_feedback.METRICS):
                x = values[3 * i + j]
                y[
                    learn.LOADS.index(str(width)) * learn.WIDTH
                    + obs.METRICS.index(name)
                ] = _signed(x, name in obs.protocol.HIGHER)
        if all("first_ms" in row for row in samples + controls):
            values = ttft_feedback._latency_predict(samples, controls)
            _check(len(values) == 10)
            delta.extend(_signed(x, False) for x in values[-2:])
        if all(
            "mixed" in row and "elapsed" in row["mixed"] for row in samples + controls
        ):
            stats = [median(r["mixed"]["elapsed"]) for r in controls + samples]
            _check(len(stats) == 4 and min(stats) > 0)
            delta.append(_clip(min(stats[:2]) / max(stats[2:]) - 1))
    return tuple(y), tuple([_clip(x * 10) for x in delta] + [0.0] * (3 - len(delta)))


def signal(
    scope,
    hardware,
    model,
    grid,
    *,
    model_hash=obs.observer.MODEL_SHA256,
    workloads=None,
):
    """The fresh calibration and specialized plan are known before B.

    Local replay uses the full runtime fingerprint. Cross-device comparisons
    share only the problem domain, and are explicitly offline.
    """
    _check(_key(scope) and _key(model_hash) and _key(model.get("calibration")))
    workloads = (
        workloads
        if workloads is not None
        else [obs.protocol.workload_digest(seed) for seed in obs.protocol.SEEDS]
    )
    _check(
        type(workloads) is list
        and len(workloads) == len(obs.pm.ORDERS)
        and all(_key(k) for k in workloads)
    )
    _check(tuple(learn.LOADS) == obs.PRINCIPAL and learn.COUNT == len(obs.AXES))
    device = hardware.get("device_sha256", sha(encode(hardware)))
    plan = model.get("strategy", {})
    parent = model["parent"]
    stage = "strategy" if plan else ("first" if parent is None else "reduction")
    domain = sha(
        encode([learn.VERSION, obs.VERSION, obs.AXES, stage, model_hash, workloads])
    )
    parent_hash = sha(encode([scope, "stock"])) if parent is None else parent
    shape = tuple(model["shape"])
    _check(shape in reduction_policy.ARMS and all(type(k) is int for k in shape))
    clocks = reduction_policy._grid(grid)
    widths = reduction_policy.WIDTHS
    ref = [clocks[(*reduce_codegen.DEFAULT, w)] for w in widths]
    shape_us = [clocks[(*shape, w)] for w in widths]
    # Ratios of measured calibration costs, throughput scaling and shape
    # descriptors. Do not rank cards by nominal marketing throughput.
    board = [_clip(log2(a / b) / 3) for a, b in zip(shape_us, ref, strict=True)]
    board.extend(_clip(log2(x / ref[0]) / 4) for x in ref[1:])
    board.extend(_clip(log2(x / 100) / 6) for x in (ref[0], ref[-1]))
    board.extend((_clip(log2(shape[0] / 256)), _clip(log2(shape[1] / 32) / 3)))
    controls = model.get("watcher", {})
    context = [
        float(controls.get("control_spread_p75") is not None),
        0.0
        if controls.get("control_spread_p75") is None
        else _clip(controls["control_spread_p75"] * 10),
        _clip(controls.get("minimum_gain", 0.0) * 10),
    ]
    strategy = [
        _clip(plan.get(k, 0))
        for k in ("burst", "packed", "ordered", "graph", "tile", "triple")
    ]
    strategy.extend(
        [
            float("layout" in plan),
            float("gather_map" in plan),
            float("stripe_map" in plan),
            _clip(plan.get("stripe", 0) / 64),
            _clip(plan.get("gather", 0) / 4),
        ]
    )
    direct, other = probe(model.get("screen"), plan)
    action = sha(
        encode(
            [
                stage,
                shape,
                plan.get("burst"),
                plan.get("packed"),
                "layout" in plan,
                "stripe_map" in plan,
            ]
        )
    )
    # No post-trial clocks, outcome, identifier or status.
    source = sha(
        encode(
            [
                domain,
                scope,
                parent_hash,
                model["calibration"],
                shape,
                plan,
                direct,
                other,
            ]
        )
    )
    return learn.Signal(
        domain,
        scope,
        device,
        parent_hash,
        source,
        action,
        (1.0, *board, *context, *strategy, *other),
        direct,
    )


def effect(x, observed, seconds):
    _check(
        observed["version"] == obs.VERSION
        and observed["axes"] == sha(encode(obs.AXES))
        and observed["answers"] == 636
        and observed["identity"] is True
        and observed["status"] in ("passed", "veto")
        and observed["permission"] is False
        and type(seconds) in (int, float)
        and 0 < seconds <= 86400
    )
    return learn.Effect(
        x,
        observed["trial"],
        observed["status"] == "passed",
        tuple(observed["gain"]),
        tuple(observed["noise"]),
        tuple(observed["tested"]),
        max(1, round(seconds * 1e9)),
    )
