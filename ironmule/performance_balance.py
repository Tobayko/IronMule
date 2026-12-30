"""Convert per-load forecasts to elapsed-time forecasts at fixed answer identity.

The 16 waves of a measurement arm run sequentially. Widths partition copy.
Mixed is a separate group. Aggregating throughput ratios directly would give
the smallest wave the same weight as a long one. No replay can infer energy,
cost or idle GPU time from the client clock.
"""

from __future__ import annotations

from . import performance_learning as pl
from ._experience_store import encode, sha
from .resource_roofline import _nat

WIDTHS = pl.LOADS[:-2]
ORDERS = ("A,B,AA", "B,A,AA")
ROLES = ("A", "B", "AA")


def _check(rule):
    if not rule:
        raise ValueError("invalid generation clock balance")


def _times(clock):
    widths = clock["widths_ns"]
    mixed = clock["mixed_ns"]
    _check(
        set(widths) == set(WIDTHS)
        and len(mixed) == 2
        and all(_nat(v, 1) for v in [*widths.values(), *mixed])
    )
    times = {**widths, "mixed": sum(mixed)}
    _check(_nat(clock["wall_ns"], 1) and sum(times.values()) == clock["wall_ns"])
    return times


def _reference(period, names):
    _check(type(period) is dict and set(period) == set(ROLES))
    all_rows = [_times(period[k]) for k in names]
    # Independent stronger reference within each load. May be better than
    # either control's total and is never substituted for a Watcher rule.
    return {k: min(r[k] for r in all_rows) for k in all_rows[0]}


def _joined(by_width, by_load):
    total = sum(by_width.values())
    impact = {}
    for k, t in by_width.items():
        v = by_load[k]
        _check(type(v) in (float, int) and -1e15 <= v <= 1e15)
        if v <= -1:
            return {"saving": None, "load_savings": None, "reason": "nonpositive_rate"}
        impact[k] = (t / total) * v / (1 + v)
    saving = sum(impact[k] for k in (*WIDTHS, "mixed"))
    _check(saving <= 1)
    return {"saving": saving, "load_savings": impact, "reason": None}


def condition(clocks, mode, estimate, axes):
    _check(
        mode in ("promoted", "comparison")
        and len(clocks) == len(ORDERS)
        and tuple(axes)
        == tuple(
            f"{order}/{load}/{metric}"
            for order in ORDERS
            for load in pl.LOADS
            for metric in (
                "output_tps",
                "per_user_tps",
                "requests_per_s",
                "ttft_p50_ms",
                "ttft_p95_ms",
                "latency_p50_ms",
                "latency_p95_ms",
            )
        )
    )
    trained = estimate["trained"]
    spread = estimate["deviation_scale"]
    values = estimate["projected"]
    _check(
        _nat(trained)
        and len(values) == pl.COUNT
        and (spread is None) == (trained == 0)
        and (
            spread is None
            or (
                len(spread) == pl.COUNT
                and all(type(z) in (float, int) and 0 <= z <= 2e15 for z in spread)
            )
        )
    )
    p = estimate["pass_probability"]
    _check(type(p) in (float, int) and 0 <= p <= 1)
    orders = []
    for order, row in zip(ORDERS, clocks, strict=True):
        basis = _reference(row, ("B",) if mode == "promoted" else ("A", "AA"))
        record = {"order": order, "basis_ns": basis, "central": None, "stress": None}
        if trained:
            slots = {k: axes.index(f"{order}/{k}/output_tps") for k in basis}
            record["central"] = _joined(basis, {k: values[i] for k, i in slots.items()})
            record["stress"] = _joined(
                basis, {k: values[i] - spread[i] for k, i in slots.items()}
            )
        orders.append(record)

    def worst(key):
        scores = [r[key]["saving"] if r[key] is not None else None for r in orders]
        return None if None in scores else min(scores)

    central = worst("central")
    return {
        "schema": "ironmule.wave-balance/1",
        "reference": mode,
        "source": sha(encode(clocks)),
        "orders": orders,
        "predicted_time_saving": central,
        "stress_saving": worst("stress"),
        "probability_weighted_upside": None if central is None else max(0, central) * p,
        "elapsed_estimate_ns": estimate["median_postselection_ns"],
        "charge_micro_usd": None,
        "development_ms": None,
        "gpu_time_ns": None,
        "risk_is_interval": False,
        "permission": False,
    }


def compare(clocks, prediction):
    """Price the same stronger-per-load synthetic reference after replay."""
    _check(len(clocks) == 2)
    losses = []
    for row in clocks:
        control = _reference(row, ("A", "AA"))
        current = _reference(row, ("B",))
        losses.append(1 - sum(current.values()) / sum(control.values()))
    observed = min(losses)
    expected = prediction["predicted_time_saving"] if prediction else None
    return {
        "basis": "stronger_per_load",
        "orders": losses,
        "actual_time_saving": observed,
        "forecast": expected,
        "error": observed - expected if expected is not None else None,
        "permission": False,
    }
