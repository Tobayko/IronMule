"""Inspect both conversion phases and price each active branch independently.

The argument is decoded SM86 text from the isolated compiler, never an
address, a performance observation or a reason to run untrusted code.
"""

from __future__ import annotations

from ironmule._experience_store import encode, sha

from . import dream_scale665_flow as exact
from .dream_match import need


def trace(body, masks):
    """Require two independent coefficient groups before comparing masks."""
    need(
        type(body) is list
        and type(masks) is tuple
        and len(masks) == 2
        and all(type(m) is int and m in range(8) for m in masks),
        "unknown phase",
    )
    locations = exact._positions(body)
    codes = [
        exact._byte(body, locations, i)
        for i, (_, op, _) in enumerate(body)
        if op == "I2F.F16"
    ]
    pairs = [
        exact._header(body, locations, i)
        for i, (_, op, terms) in enumerate(body)
        if op == "HMUL2" and len(terms) > 3
    ]
    need(
        len(codes) == 16
        and len(pairs) == 2
        and len({c["source"] for c in codes}) == 4
        and len({p["source"] for p in pairs}) == 2,
        "missing group",
    )
    sites = []
    for phase, mask in enumerate(masks):
        group = codes[phase * 8 : phase * 8 + 8]
        roots = {v["source"] for v in group}
        pair = pairs[phase]
        need(
            len(roots) == 2
            and all(
                sorted(v["byte"] for v in group if v["source"] == root) == [0, 1, 2, 3]
                for root in roots
            )
            and all(
                v["selector"]
                == (v["byte"] in (1, 2) and bool(mask & (1 << (v["byte"] - 1))))
                for v in group
            )
            and bool(pair["sites"]) != bool(mask & 4),
            "incorrect phase transport",
        )
        local = [s for node in group + [pair] for s in node["sites"]]
        need(
            len(local) == 14 - 2 * mask.bit_count(),
            "unexpected extraction cost",
        )
        sites.extend(local)
    need(
        len(sites) == len(set(sites))
        and pairs[0]["multiply"] < codes[8]["conversion"]
        and pairs[1]["multiply"] > codes[7]["conversion"],
        "overlapping phases",
    )
    result = {
        "codes": codes,
        "pairs": pairs,
        "sites": sorted(sites),
        "count": len(sites),
        "body": sha(encode(body)),
    }
    if masks[0] == masks[1]:
        need(result == exact.trace(body, masks[0]), "uniform trace changed")
    return result


def compare(rows, report, masks):
    from . import dream_scale_feedback as feedback
    from . import dream_scale_phases as program

    need(
        sha(encode(rows)) == report["physical_words"]
        and type(masks) is tuple
        and len(masks) == 6,
        "foreign observation",
    )
    observed = {}
    faults = {}
    for i, mode in enumerate(feedback.MODES):
        region = report["inherited"][mode]
        body = rows[region["start"] : region["end"] + 1]
        need(sha(encode(body)) == region["body"], "changed loop")
        try:
            proof = trace(body, masks[2 * i : 2 * i + 2])
        except ValueError as exc:
            faults[mode] = str(exc)
        else:
            observed[mode] = sha(encode(proof))
    return {"proofs": observed, "faults": faults, **program.DENY}
