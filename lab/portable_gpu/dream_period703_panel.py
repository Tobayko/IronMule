"""Independent prequalification for the two-block reader study.

Structural feasibility is necessary. It is not a lowered-address proof,
a numerical result, deployment authorization or performance evidence.
"""

from __future__ import annotations

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_stripes658_limit as flow
from .dream_match import need

ORIGINAL = "33e3f05700caf3c2d9741309a0d1cf2840e522188477260205ef74384e865484"
STREAM = "2a7e0976029c770534cd4005e78cb441f0b2b121702d7ef7dea57d3336cf3777"
KEYS = tuple("01234567")
COMPARISONS = (
    ("normalization", "0", "1"),
    ("packing", "1", "2"),
    ("packing", "1", "3"),
    ("placement", "2", "3"),
    ("placement", "4", "5"),
    ("placement", "6", "7"),
    ("literal", "2", "4"),
    ("literal", "3", "5"),
    ("even", "4", "6"),
    ("even", "5", "7"),
)


def decide(models, order):
    need(
        type(order) is tuple and order == KEYS and set(models) == set(KEYS),
        "period census",
    )
    for result in models.values():
        need(
            result["probe_only"] is (not result["reasons"])
            and result["eligible"]
            is result["device"]
            is result["service"]
            is result["grant"]
            is False,
            "unsafe probe claim",
        )
        if result["probe_only"]:
            need(
                result["bytes"] <= 44160
                and result["registers"] <= 118
                and all(v <= 0 for v in result["delta"].values())
                and max(result["weighted"]) <= 0,
                "unpriced structural increase",
            )

    def original(k):
        a = models[k]
        return (
            a["probe_only"]
            and a["code"] == ORIGINAL
            and a["stream"] == STREAM
            and a["bytes"] == 44160
            and a["registers"] == 118
            and a["weighted"] == [0, 0, 0]
            and a["delta"] == dict.fromkeys(flow.MODES, 0)
        )

    controls = [original(k) for k in ("0", "1")]
    aliases = {
        k: [a for a in KEYS if a != k and models[a]["code"] == models[k]["code"]]
        for k in KEYS
    }

    def rank(k):
        a = models[k]
        return (
            a["weighted"][0],
            a["weighted"][2],
            a["registers"],
            a["bytes"],
            order.index(k),
        )

    structural = sorted([k for k in KEYS[2:] if models[k]["probe_only"]], key=rank)
    # Same code for semantically different memory orders cannot identify
    # a reader. Same-order lowerings stay in the report but cost one replay.
    unresolved = []
    represent = {}
    for k in structural:
        if any(int(r) < 2 or int(r) % 2 != int(k) % 2 for r in aliases[k]):
            unresolved.append(k)
            continue
        represent.setdefault(models[k]["code"], k)
    pool = list(represent.values()) if all(controls) else []
    contrasts = []
    for factor, lhs, rhs in COMPARISONS:
        a, b = models[lhs], models[rhs]
        contrasts.append(
            {
                "factor": factor,
                "a": lhs,
                "b": rhs,
                "delta_registers": b["registers"] - a["registers"],
                "delta_bytes": b["bytes"] - a["bytes"],
                "delta_path": None
                if a["delta"] is None or b["delta"] is None
                else {j: b["delta"][j] - a["delta"][j] for j in flow.MODES},
                "same_binary": rhs in aliases[lhs],
                "appeared": sorted(set(b["reasons"]) - set(a["reasons"])),
                "removed": sorted(set(a["reasons"]) - set(b["reasons"])),
            }
        )
    failures = Counter(v for k in KEYS[2:] for v in models[k]["reasons"])
    return {
        "controls": controls,
        "structural": structural,
        "ambiguous": unresolved,
        "representatives": pool,
        "aliases": aliases,
        "matches": contrasts,
        "reasons": dict(failures),
        "forecast": {
            "retained": bool(pool),
            "preferred": "4",
            "preferred_first": bool(pool) and pool[0] == "4",
        },
        "next": "address_proof" if pool else "stop",
        "veto": "control_mismatch"
        if not all(controls)
        else "no_identifiable_survivor"
        if not pool
        else None,
        "hardware_maximum": False,
        "performance": None,
        "g2": False,
        **flow.STATUS,
    }


def review(panel, decoded, control, population, order):
    need(order == KEYS, "unregistered order")
    models, _ = flow.score(panel, decoded, control, population, order)
    for k in KEYS:
        m = models[k]
        need(
            m["stream"] == sha(encode(decoded[k])) and not panel[k]["fully_checked"],
            "different instructions",
        )
        need(
            not m["probe_only"]
            or (not panel[k]["unreviewed"] and panel[k]["preflight"]),
            "unresolved instructions",
        )
    return {
        "models": models,
        "outcome": decide(models, order),
        "controller": sha(encode(control)),
        **flow.STATUS,
    }
