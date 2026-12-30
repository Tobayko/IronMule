"""Read-only, time-limited comparison for a supplied structural history.

Per panel, reserve a complete slot before consulting the next outcome.
The setup is shared by the available proposals and billed exactly once.
No budget, worker or deployment API is present.
"""

from math import fsum

from . import trial_audit as audit
from . import trial_window as window
from ._experience_store import encode, sha
from .trial_forecast import Forecaster
from .trial_history import integer, require
from .trial_portfolio import Portfolio


def _panel(panel, models, budget):
    """The callbacks reveal only the purchased current inspection."""
    menu = tuple(row.proposal for row in panel.results)
    decisions = {}
    for name in audit.METHODS[:-1]:
        seen = set()

        def pay(ticket, seen=seen):
            require(
                ticket.index not in seen
                and ticket.ordinal == len(seen)
                and ticket.source == menu[ticket.index].source
            )
            seen.add(ticket.index)
            return panel.results[ticket.index]

        trace = window.play(
            models.get(name, models["dream"]),
            menu,
            budget,
            "adaptive" if name in models else name,
            pay,
        )
        require(len(seen) == trace["used"])
        decisions[name] = trace
    # Calculate the reference distribution only after all choices have closed.
    uniform = window.uniform(panel.results, budget)
    results = {}
    for name in audit.METHODS:
        if name == "uniform":
            distribution = uniform
            finish = "all_orders"
        else:
            t = decisions[name]
            distribution = {(t["hit"], t["used"], t["elapsed_ns"]): 1}
            finish = t["reason"]
        outcomes = sum(distribution.values())
        hit = sum(n for (ok, _, _), n in distribution.items() if ok)
        time = sum(ns * n for (_, _, ns), n in distribution.items())
        first = sum(ns * n for (ok, _, ns), n in distribution.items() if ok)
        trials = sum(n * k for (_, k, _), n in distribution.items())
        successful = sum(n * k for (ok, k, _), n in distribution.items() if ok)
        results[name] = {
            "hits": hit / outcomes,
            "elapsed_ns": panel.setup_ns + time / outcomes,
            "attempts": trials / outcomes,
            "on_hit_ns": (panel.setup_ns * hit + first) / outcomes,
            "on_hit_attempts": successful / outcomes,
            "stopped": finish,
        }
    return {
        "panel": panel.name,
        "setup_ns": panel.setup_ns,
        "eligible": sum(r.passed for r in panel.results),
        "coverage": len(panel.results),
        "paths": sha(encode(decisions)),
        "results": results,
    }


def _measure(doc, groups, ms):
    require(integer(ms, 0, 2**40))
    limit = window.Window(4, doc["slot_ns"], ms * 1_000_000)

    def fresh():
        return Portfolio(
            Forecaster(doc["domain"], doc["features"], doc["criteria"], doc["slot_ns"])
        )

    model = fresh()
    recent = None
    cold = fresh()
    records = []
    for group in groups:
        if recent is not None:
            snapshot = model.state, recent.state, cold.state
            models = {"dream": model, "cold": cold, "recent": recent}
            for p in group:
                records.append(_panel(p, models, limit))
            require(snapshot == (model.state, recent.state, cold.state))
        key = sha(encode([p.design() for p in group]))
        rows = tuple(p.results for p in group)
        model.study(key, rows)
        recent = fresh()
        recent.study(key, rows)
    summary = {}
    oracle = sum(bool(x["eligible"]) for x in records)
    for name in audit.METHODS:
        values = [x["results"][name] for x in records]

        def total(k, items=values):
            return fsum(r[k] for r in items)

        hits = total("hits")
        time = total("elapsed_ns")
        summary[name] = {
            "expected_hits": hits,
            "missed_panels": oracle - hits,
            "elapsed_ns": time,
            "attempts": total("attempts"),
            "ns_per_hit": time / hits if hits else None,
            "mean_first_ns": total("on_hit_ns") / hits if hits else None,
            "mean_first_attempts": total("on_hit_attempts") / hits if hits else None,
        }
    return {
        "schema": "ironmule.structural-time/1",
        "scope": "supplied_structural_screen_only",
        "charge": doc["charge"],
        "slot_limit": limit.slots,
        "slot_ceiling_ns": limit.cap_ns,
        "setup_ceiling_ns": doc["setup_ns"],
        "search_ns_after_setup": limit.allowance_ns,
        "panels": len(records),
        "panels_with_hits": oracle,
        "evaluated": sum(r["coverage"] for r in records),
        "comparison": summary,
        "episodes": records,
        "next": "pause",
        "adopt": False,
        "service_qualification": False,
        "launch_authorized": False,
        "device_execution": False,
        "g2": False,
        "production_training_labels": 0,
        "ttft": None,
        "throughput": None,
    }


def report(payload, expected, ms):
    """Check the same canonical history as the original fixed-slot report."""
    try:
        return _measure(*audit._records(payload, expected), ms)
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        UnicodeError,
        RecursionError,
    ) as exc:
        raise ValueError("invalid or incompatible time-limited history") from exc
