"""Score signed predictions on compiler outcomes, retaining unmeasured cells."""

from ironmule._experience_store import encode, sha

from . import dream_tensor616_full as full
from .dream_match import need

PINS = {
    "610": "287cc9edfbc7014665dbdcd81ee9b0b08a4d8785b4409b9977e7dc2ed11fd17a",
    "612": "af290a91eb66c5be073880dabd0770baaca44e092d60b276205c68391a235477",
    "613": "10114f6574d071e231d190eccdc6012853925bb6f8cd667fad0424c23fc3eaa3",
    "614": "8b28d6d0ab7420fa7b73d45f440f8b84062ee6f44f89c300940eb6a5537e5c87",
    "615": full.CENSUS,
}


def recorded(q):
    f = q["inherited"]["fold"]
    a, b = f["timing"]["steps"]
    return {
        "first": a["header"],
        "second": b["header"],
        "gap0": a["delta"],
        "gap1": b["delta"],
        "minimum": f["timing"]["lead"],
        "first_use": [a["span"], b["span"]],
        "sites": f["sites"],
        "registers": q["registers"],
        "body": q["code"],
        "vetoes": q["resource_vetoes"],
        "unknown": q["unreviewed"],
        "preflight": q["preflight"],
        "latency": None,
        "ttft": None,
        "service": False,
    }


def timing(rows, report):
    s, e = report["inherited"]["fold"]["start"], report["inherited"]["fold"]["end"]
    need(
        sha(encode(rows)) == report["physical_words"]
        and sha(encode(rows[s : e + 1])) == report["inherited"]["fold"]["body"],
        "unbound counters",
    )
    events = rows[s : e + 1]
    barriers = [i for i, v in enumerate(events) if v[1] == "BAR.SYNC.DEFER_BLOCKING"]
    loads = [i for i, v in enumerate(events) if v[1] == "LDG.E.128"]
    transfer = ["Q8" if v[0] else "Q4" for v in events if v[1] == "LDGSTS.E.BYPASS.128"]
    need(
        len(barriers) == 4
        and len(loads) == 2
        and len(transfer) == 10
        and transfer[:5] == transfer[5:]
        and transfer.count("Q8") == 2,
        "unrecognized intervention",
    )
    gap = loads[1] - barriers[1]
    return gap, transfer[:5].index("Q8")


def recap(studies, listings):
    need(
        set(studies) == set(PINS)
        and all(sha(encode(v) + b"\n") == PINS[k] for k, v in studies.items()),
        "unrecognized schedule cohort",
    )
    ledger = {
        k: [recorded(v["study"][str(i)]) for i in range(8)] for k, v in studies.items()
    }
    roots, delivery, hybrid, compact, permutation = [ledger[k] for k in PINS]
    deltas = []
    for i, r in enumerate(permutation):
        p = i // 4 * 4
        gap0, slot0 = timing(listings["614"][str(p)], studies["614"]["study"][str(p)])
        gap1, slot1 = timing(listings["615"][str(i)], studies["615"]["study"][str(i)])
        need(slot0 == 0 and slot1 == (4 if i % 2 else 1), "different issue position")
        deltas.append(
            {
                "parent": p,
                "gap_before": gap0,
                "gap_after": gap1,
                "q8_position": slot1,
                "lead": r["minimum"] - compact[p]["minimum"],
                "used_earlier": gap1 < gap0,
            }
        )
    last = [
        permutation[q + 1]["minimum"] - permutation[q]["minimum"]
        for q in range(0, 8, 2)
    ]
    mask = [compact[i]["minimum"] - compact[i + 1]["minimum"] for i in range(0, 8, 2)]
    earlier = sum(r["used_earlier"] for r in deltas)
    tests = {
        "explicit_required_to_avoid_indirection": any(
            "BRX" in r["unknown"] for r in roots
        ),
        "early_required_for_p0": any("fold_edge" in r["vetoes"] for r in roots),
        "any_header_before_14": any(r["first"] < 14 for r in delivery[:4]),
        "forced_shorter": any(
            a["sites"] > b["sites"]
            for a, b in zip(delivery[:4], delivery[4:], strict=True)
        ),
        "hybrid_retains_first_and_improves_second": hybrid[0]["gap0"] >= 25
        and hybrid[0]["gap1"] > 20,
        "mask9_larger_minimum": min(mask) > 0,
        "at_least_half_headers_earlier": earlier >= 4,
        "last_improves_average": sum(last) > 0,
    }
    return {
        "observations": ledger,
        "schedule": deltas,
        "forecasts_supported": tests,
        "earlier": earlier,
        "mask9_delta": mask,
        "last_delta": last,
        "units": len(ledger),
        "compiled": 40,
        "distinct": len({r["body"] for rows in ledger.values() for r in rows}),
        "preflight": sum(row["preflight"] for rows in ledger.values() for row in rows),
        "selected": full.select(studies["615"]).key,
        "compiler_ns": sum(v["compiled_ns"] for v in studies.values()),
        "inspection_ns": sum(v["inspect_ns"] for v in studies.values()),
        "evidence": "controlled_source_intervention_fixed_compiler",
        "device": False,
        "service": False,
        "timing_advantage": None,
    }
