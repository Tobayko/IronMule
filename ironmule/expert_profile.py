"""Bounded read-only replay of proposed Q4_K owner changes.

Inputs are histograms of complete routed layers. Missing, stale or
overlapping trial sources cannot be silently re-labelled as test data.
"""

import json
from fractions import Fraction

from . import expert_tiles as tiles
from ._experience_store import encode, sha
from .trial_history import digest, require

SCHEMA = "ironmule.expert-counts/1"
LIMIT = 1 << 20
MAX_MAPS = 256


def _label(item):
    require(
        type(item) is dict
        and set(item) == {"split", "input", "repeat", "lengths", "width", "layers"}
    )
    kind, ref, rpt = item["split"], item["input"], item["repeat"]
    require(type(kind) is str and kind in ("discovery", "check") and digest(ref))
    require(type(rpt) is int and 0 <= rpt < MAX_MAPS)
    lengths = item["lengths"]
    require(
        type(lengths) is list
        and 1 <= len(lengths) <= 32
        and all(type(v) is int and 1 <= v <= 512 for v in lengths)
    )
    n = sum(lengths)
    width = item["width"]
    require(
        type(width) is int
        and width in (8, 16)
        and type(item["layers"]) is list
        and 1 <= len(item["layers"]) <= 128
    )
    require(width != 8 or 2 <= n <= 256)
    require(kind != "discovery" or width == 8)
    return kind, ref, rpt


def _read(blob, expected):
    require(
        type(blob) is bytes
        and 0 < len(blob) <= LIMIT
        and digest(expected)
        and sha(blob) == expected
    )
    try:
        panel = json.loads(blob)
    except RecursionError as exc:
        raise ValueError("invalid histogram document") from exc
    require(
        type(panel) is dict
        and set(panel) == {"schema", "source", "observations"}
        and panel["schema"] == SCHEMA
        and digest(panel["source"])
    )
    records = panel["observations"]
    require(type(records) is list and 1 <= len(records) <= MAX_MAPS)
    seen = {}
    groups = {}
    roles = {}
    jobs = []
    total = 0
    for item in records:
        split, ref, trial = _label(item)
        record = (split, item["lengths"], item["width"], len(item["layers"]))
        require(seen.setdefault(ref, record) == record and trial == groups.get(ref, 0))
        groups[ref] = trial + 1
        for layer, x in enumerate(item["layers"]):
            total += 1
            require(total <= MAX_MAPS and type(x) is list)
            counts = tuple(x)
            require(tiles.size(counts) == sum(item["lengths"]))
            require(roles.setdefault(counts, split) == split)
            jobs.append((split, ref, trial, layer, item["width"], counts))
    # Canonical re-encoding excludes duplicate keys, alternate integers and trailers.
    require(encode(panel) + b"\n" == blob and "discovery" in roles.values())
    return panel["source"], jobs


def report(blob: bytes, expected: str):
    """Select from the discovery subset and never re-rank on later maps."""
    source, jobs = _read(blob, expected)
    discovery = tuple(c for split, *_, c in jobs if split == "discovery")
    decision = tiles.evaluate(discovery)
    choice = next(x for x in tiles.CHOICES if x.name == decision["choice"])
    results = []
    audit = []
    for split, ref, trial, layer, width, counts in jobs:
        outcome = {
            "split": split,
            "input": ref,
            "repeat": trial,
            "layer": layer,
            "width": width,
            "tokens": sum(counts) // tiles.TOP_K,
            "active_experts": sum(1 for c in counts if c),
            "counts": sha(encode(counts)),
        }
        if width == 8:
            original = tiles.charge(counts, tiles.BASE)
            selected = tiles.charge(counts, choice)
            delta = original["reads"] - selected["reads"]
            require(original["writes"] == selected["writes"])
            outcome.update(
                {
                    "action": choice.name,
                    "saved_bytes": delta,
                    "baseline": original,
                    "selected": selected,
                }
            )
            if split == "check":
                audit.append(Fraction(delta, original["reads"]))
        else:
            outcome.update({"action": "retain_existing_width", "saved_bytes": None})
        results.append(outcome)
    low = min(audit) if audit else None
    status = "pause"
    if choice != tiles.BASE:
        status = (
            "needs_checks"
            if not audit
            else ("isolation_only" if low > 0 else "investigate_regression")
        )
    return {
        "schema": "ironmule.expert-advice/1",
        "source": source,
        "choice": choice.name,
        "discovery_observations": len(discovery),
        "unique_discovery": decision["unique"],
        "comparisons": decision["totals"],
        "observations": results,
        "checks": len(audit),
        "worst_check": [low.numerator, low.denominator] if low is not None else None,
        "check_wins": sum(x > 0 for x in audit),
        "check_losses": sum(x < 0 for x in audit),
        "unchanged_widths": sum(x["width"] != 8 for x in results),
        "next": status,
        "objective": decision["objective"],
        "predicted_latency": None,
        "training_labels": 0,
        "device_execution": False,
        "service_qualification": False,
        "launch_authorized": False,
        "adopt": False,
        "g2": False,
    }
