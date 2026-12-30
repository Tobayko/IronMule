"""Evaluate the two-factor CPU diagnostic against both output contracts."""

from ironmule._experience_store import encode, sha

from . import dream_partition_repair_check as audit
from .dream_match import need

PROTOCOL = "bb433d48524b9b4b6912a8d35f962070b551c7b3652f16a1409894e64d781c06"
same = audit.same
inspector = audit.v88
ARM_LABELS = ("serial", *audit.ARMS)
SCOPES = ("serial", "stock")
KEYS = ("tokens", "endpoints", "paths")


def _dispatch(stream):
    traces = stream["calls"][0]["trace"]
    return {
        k: [
            sum(b.bit_count() for b in bytes.fromhex(layer[k]))
            for layer in traces["layers"]
        ]
        for k in ("tiled", "split")
    }


def _compare(reference, actual):
    expected, left = reference
    answers, right = actual
    detail = []
    for p, q, a, b in zip(expected, answers, left, right, strict=True):
        targets = [i for i, (x, y) in enumerate(zip(p, q, strict=True)) if x != y]
        endpoints = [
            i
            for i, (x, y) in enumerate(
                zip(inspector.prev.ends(a), inspector.prev.ends(b), strict=True)
            )
            if x[0] != y[0]
        ]
        need(
            set(targets) <= set(endpoints),
            "greedy outputs disagree on identical logits",
        )
        numeric = inspector.path(a) == inspector.path(b)
        changes = inspector.prev.boundaries(a["calls"][0], b["calls"][0])
        ranks = (
            a["calls"][0]["trace"]["router"]["ids"]
            != b["calls"][0]["trace"]["router"]["ids"]
        )
        need(
            numeric == (not (targets or endpoints or ranks or any(changes.values()))),
            "unexplained observation",
        )
        detail.append(
            {
                "tokens": targets,
                "endpoints": endpoints,
                "paths": int(not numeric),
                "tensors": changes,
                "changed_ranks": ranks,
            }
        )
    return {
        "tokens": sum(len(r["tokens"]) for r in detail),
        "paths": sum(r["paths"] for r in detail),
        "endpoints": sum(len(r["endpoints"]) for r in detail),
        "differences": detail,
    }


def _factorial(row):
    # Signed changes in the number of discrepancies vs serial. The mixed
    # finite difference is zero for additive changes, regardless of sign.
    result = {}
    for metric in KEYS:
        start, expert, router, both = [row[k]["serial"][metric] for k in audit.ARMS]
        result[metric] = {
            "expert": expert - start,
            "router": router - start,
            "both": both - start,
            "interaction": both + start - expert - router,
            "both_required": both == 0 and min(start, expert, router) > 0,
        }
    return result


def _panel(panel):
    estimates = []
    arms = panel["arms"]
    positions = {}
    for swap in range(2):
        paths = {}
        for arm in ARM_LABELS:
            value = arms[arm, swap]
            paths[arm] = {ref: _compare(arms[ref, swap], value) for ref in SCOPES}
            paths[arm].update(
                answers=value[0], actions=[_dispatch(s) for s in value[1]]
            )
        # Router experiments are local to the end of the last block.
        effects = []
        for a, b in (("stock", "router_only"), ("adaptive", "adaptive_plus_router")):
            pairs = zip(arms[a, swap][1], arms[b, swap][1], strict=True)
            checks = [inspector.toggle(x, y) for x, y in pairs]
            need(
                all(v["prefix"] and v["continuation"] and v["shared"] for v in checks),
                "unrelated change in router intervention",
            )
            effects.append(checks)
        estimates.append(
            {"arms": paths, "factorial": _factorial(paths), "router": effects}
        )
    for arm in ARM_LABELS:
        positions[arm] = _compare(arms[arm, 0], arms[arm, 1])
    return {"inputs": panel["inputs"], "placements": estimates, "moved": positions}


def _counts(panels, ref, arm):
    # An input pair counts once. Match both slot orders and all controls.
    def matches(panel, key):
        return all(pos["arms"][arm][ref][key] == 0 for pos in panel["placements"])

    return {k: [matches(p, k) for p in panels] for k in KEYS}


def summarize(panels):
    need(len(panels) == 5, "incomplete repair study")
    results = {}
    for arm in ARM_LABELS:
        details = {ref: _counts(panels, ref, arm) for ref in SCOPES}
        both = {
            k: [
                a and b
                for a, b in zip(details["serial"][k], details["stock"][k], strict=True)
            ]
            for k in KEYS
        }
        results[arm] = {
            "matches": details,
            "both": both,
            "stable_slots": [p["moved"][arm]["paths"] == 0 for p in panels],
        }
    return results


def assess(raw):
    decision, stock, probes, resources = audit.evidence(raw, PROTOCOL, True)
    same(audit.load(raw, "receipts407"), {"decision": decision, "resources": resources})
    need(
        len(stock) == len(probes) == 5 and resources["processes"] == 10,
        "incomplete remedies",
    )
    panels = [_panel(pair) for pair in probes]
    summary = summarize(panels)
    counts = {
        "ordinary": 5 * len(list(audit.orders("stock"))),
        "reader": 5 * len(list(audit.orders("reader"))),
    }
    records = sum(counts.values())
    need(counts == {"ordinary": 60, "reader": 240} and records == 300, "missing checks")
    return {
        "protocol": PROTOCOL,
        "reduction": decision["reduction"],
        "orders": 2,
        "controls": 2,
        "resources": resources,
        "trials": counts,
        "greedy_tokens": 6 * records,
        "distinct_inputs": 9,
        "novel_pairs": [3, 4],
        "shared_target": [0, 1],
        "scope": audit.SCOPE,
        "results": summary,
        "raw": sha(encode(panels)),
        "rights": audit.DENY,
        "next": "pause",
        "usd": 0,
    }, panels
