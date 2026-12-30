"""Group physical phases without reweighting repeated inputs or hiding misses."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_frontier571_routes as split
from . import dream_frontier572_plan as transfer
from .dream_match import need
from .dream_pairs494_counters import same

GROUPS = {
    "pairs": range(6),
    "four": range(6, 8),
    "eight": range(8, 10),
    "sixteen": range(10, 12),
    "ordinary": range(12),
    "later_7": (12, 13),
    "later_10": (14, 15),
    "later_2": (16, 17),
    "overlap": (13, 15, 17),
    "arrival": range(12, 18),
    "target": range(18),
    "control": range(18, 21),
    "concentration": range(21, 24),
    "stress": range(18, 24),
    "all": range(24),
}
LABELS = ("v531", "v552", "v570")


def summarize(rows):
    need(rows, "empty split")
    cells = [r["identity"] for r in rows]
    totals = {
        k: {
            field: sum(r["totals"][k][field] for r in rows) for field in transfer.FIELDS
        }
        for k in LABELS
    }
    diffs = {
        k: {
            field: totals["v570"][field] - totals[k][field] for field in transfer.FIELDS
        }
        for k in LABELS[:2]
    }
    risks = {
        k: [
            r["identity"]["index"]
            for r in rows
            if r["totals"]["v570"]["issued"] >= r["totals"][k]["issued"]
        ]
        for k in LABELS[:2]
    }
    return {
        "observed": len(rows),
        "columns": sum(c["n"] for c in cells),
        "unique": len({c["map"] for c in cells}),
        "ordered": len({c["ids"] for c in cells}),
        "totals": totals,
        "delta": diffs,
        "paired": sum(r["groups"] for r in rows),
        "nondeclines": risks,
        "required_sites": dict(Counter(str(r["next_site"]) for r in rows)),
    }


def combine(records):
    calls = {k: [] for k in range(24)}
    by_map = {}
    by_id = {}
    for i, r in enumerate(records):
        ident = r["identity"]
        need(
            ident["index"] == i
            and not r["device"]
            and r["signed_writer"]["issued"] > 0,
            "invalid or partial case",
        )
        calls[ident["call"]].append(r)
        by_map.setdefault(ident["map"], r)
        original = by_id.setdefault(ident["ids"], r)
        same(original["totals"], r["totals"])
    for k, shape in enumerate(split.scope.LENGTHS):
        meta = [(r["identity"]["span"], r["identity"]["layer"]) for r in calls[k]]
        same(meta, [(list(span), i) for span in split.cuts(shape) for i in range(3)])
    need(len(records) == 159, "coverage")
    results = [summarize(group) for group in calls.values()]
    panels = {
        name: summarize([r for k in keys for r in calls[k]])
        for name, keys in GROUPS.items()
    }
    for name, pool in (("ordered", by_id), ("distinct", by_map)):
        panels[name] = summarize(list(pool.values()))
    outcomes = []
    for i, item in enumerate(results):
        if i not in (13, 15, 17):
            group = calls[i]
            if i in (12, 14, 16):
                group = group + calls[i + 1]
            outcomes.append(summarize(group))
    need(len(outcomes) == 21, "omitted arrivals")
    failures = {
        k: [i for i, rec in enumerate(outcomes[:15]) if rec["delta"][k]["issued"] >= 0]
        for k in LABELS[:2]
    }
    predictions = {
        "v531": not failures["v531"],
        "v552": not failures["v552"],
        "bytes": all(
            item["delta"]["v531"]["global_input"] < 0
            if item["paired"]
            else item["delta"]["v531"]["global_input"] == 0
            for item in outcomes
        ),
        "invariant": all(
            item["delta"]["v552"]["global_input"] == 0 for item in outcomes
        ),
        "stress": any(
            r["totals"]["v570"]["issued"] > r["totals"]["v531"]["issued"]
            and r["totals"]["v570"]["global_input"]
            < r["totals"]["v531"]["global_input"]
            for r in calls[21]
        ),
        "producer": all(r["signed_writer"]["issued"] > 0 for r in records),
    }
    return {
        "series": sha(encode(records)),
        "calls": results,
        "groups": panels,
        "cases": outcomes,
        "forecast": predictions,
        "aggregate_misses": failures,
        "paid": False,
        "measured": "isolated_cpu_producer",
        "consumer": "width_projection",
        "device": False,
        "throughput": None,
        "ttft": None,
        "adopt": False,
        "g2": False,
        "training_labels": 0,
    }
