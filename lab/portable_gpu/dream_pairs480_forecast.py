"""Estimate the cost of the new hint before compiling or opening new maps."""

from ironmule import expert_probe as probe
from ironmule import expert_tiles as tiles

from .dream_match import need


def predict(counts):
    """Tie the estimate to actual eligible J8 assignments, not all MoE calls."""
    observed = probe.analyze(counts)
    arms = observed["arms"]
    baseline = arms["no_probe"]
    delta = observed["operand_saving"]
    wide_charge = 4 * tiles.THREADS * observed["calls"]
    # tp computes a tag but reuses the 16-byte store that includes padding.
    # tg consumes it with the original 16-byte read and no second descriptor.
    traffic = {
        "base": baseline,
        "ap": arms["all_single"],
        "wp": arms["leader_single"],
        "tp": baseline,
        "ag": arms["all_pair"],
        "wg": arms["leader_pair"],
        "tg": baseline - delta,
    }
    # For 9..16 columns per group there is one fewer packed Q4 source
    # and one extra activation plus one ID per column and CTA.
    lo, hi = (8 * (128 * 128 * 8 - n * (2 * 144 * 8 + 4)) for n in (16, 9))
    pairs = observed["groups"]
    need(
        lo * pairs <= delta <= hi * pairs and (delta > 0) == (pairs > 0),
        "inconsistent payload estimate",
    )
    need(
        all(traffic[k + "p"] - traffic[k + "g"] == delta for k in ("a", "w", "t")),
        "incorrect pair attribution",
    )
    return {
        "traffic": traffic,
        "writes": observed["writes"],
        "groups": pairs,
        "savings": {a: baseline - q for a, q in traffic.items()},
        "narrow_control": baseline - wide_charge,
        "narrow_tag_savings": delta - wide_charge,
        "additional_metadata": wide_charge,
        "writer_scope": "separate_cost_unmeasured",
        "expected_extra_stack": False,
        "expected_equal_values": True,
    }


def panel(rows):
    need(type(rows) is list and 0 < len(rows) <= 2048, "invalid forecast size")
    # Keep every position, tag repetitions and score each histogram once.
    for row in rows:
        tiles.size(row)
    keys = list(dict.fromkeys(rows))
    positions = {v: i for i, v in enumerate(keys)}
    data = [predict(row) for row in keys]
    totals = {k: sum(r["traffic"][k] for r in data) for k in data[0]["traffic"]}
    miss = [i for i, r in enumerate(data) if r["savings"]["tg"] <= 0]
    narrow = [i for i, r in enumerate(data) if r["narrow_tag_savings"] <= 0]
    return {
        "cases": len(rows),
        "unique": len(keys),
        "index": [positions[k] for k in rows],
        "totals": totals,
        "ties_or_losses": miss,
        "narrow_ties_or_losses": narrow,
        "data": data,
        "scope": "pre_coalescing_source_bytes",
        "measured_device": False,
        "service": False,
        "ttft": None,
        "decision": "diagnostics_only",
        "promote": False,
    }
