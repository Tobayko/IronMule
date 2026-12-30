"""Charge expert selection once, before each verified pair of projections."""

import json
from collections import defaultdict
from fractions import Fraction
from io import BytesIO
from statistics import median
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_matched190 as phases
from . import dream_position189 as positions
from .dream_match import need

PRODUCER = "void topk_moe_cuda<256, false>(float const*, float*, int*, float*, int, int, float, float, topk_moe_config)"
STAGES = (
    "selection",
    "up_map",
    "up_quant",
    "up_matrix",
    "down_map",
    "down_quant",
    "down_matrix",
)


def locate(seq, n, width):
    """The last pruned call has no full-width projection pair."""
    parts = positions.reader.layout(seq, n, width)
    starts = [i for i, (name, _, _) in enumerate(seq) if "topk_moe_cuda" in name]
    maps = [i for i in sorted(parts) if parts[i] == "q4_map"]
    need(
        len(starts) == 40
        and starts[:-1] == [i - 1 for i in maps]
        and starts[-1] > max(parts)
        and starts[0] >= 0,
        "producer placement",
    )
    for slot, i in enumerate(starts):
        size = 1 if slot == 39 else (n + 7) // 8
        need(
            encode(seq[i]) == encode([PRODUCER, [size, 1, 1], [32, 8, 1]]),
            "producer shape",
        )
    return starts


def partition(clock, seq, times, width):
    need(
        len(times) == len(seq) and all(type(t) is int and t > 0 for t in times),
        "partial times",
    )
    at = locate(seq, clock["width"], width)
    stages = {name: [times[i + j] for i in at[:-1]] for j, name in enumerate(STAGES)}
    for j, key in ((1, "q4"), (4, "q5")):
        need(
            [times[i + j : i + j + 3] for i in at[:-1]] == clock["roles"][key],
            "misaligned stages",
        )
    short = times[at[-1]]
    remaining = clock["other_ns"] - sum(stages["selection"]) - short
    dense = sum(sum(v) for key in ("pre", "post") for v in clock["roles"][key]) + sum(
        clock["suffix"]
    )
    rest = {
        "final_selection": short,
        "other": remaining,
        "dense_controls": dense,
        "gaps": clock["gap_ns"],
        "observer": clock.get("observer_ns", 0),
    }
    span = clock["span_ns"]
    need(
        min(rest.values()) >= 0
        and sum(rest.values()) + sum(sum(v) for v in stages.values()) == span,
        "overlapping charges",
    )
    return {"span_ns": span, "stages_ns": stages, "rest_ns": rest, "positions": at}


def summarize(rows):
    span = sum(row["span_ns"] for row in rows)
    stages = {}
    for name in STAGES:
        times = [r["stages_ns"][name] for r in rows]
        ratios = [phases.matched(t)["ratio_ppm"] for t in times]
        total = sum(map(sum, times))
        stages[name] = {
            "total_ns": total,
            "exposure_ppm": round(Fraction(1000000 * total, span)),
            "early_ratio_ppm": median(ratios),
            "early_higher": sum(x > 1000000 for x in ratios),
            "all_ratios_ppm": ratios,
        }
    need(
        sum(v["total_ns"] for v in stages.values())
        + sum(sum(r["rest_ns"].values()) for r in rows)
        == span,
        "incomplete partition",
    )
    return {"windows": len(rows), "span_ns": span, "stages": stages}


def study(profile, reference, device):
    clocks = positions.inspect(profile, reference, device)
    refs = positions.reader.cov.routes._reference(reference)["waves"]
    groups = defaultdict(list)
    with ZipFile(BytesIO(profile)) as z:
        current = None
        for clock in clocks:
            label, index = clock["label"], clock["index"]
            if current != label:
                wave = json.loads(z.read(label + ".json"))
                current = label
            ev = wave["batches"][index]["events"]
            need(sha(encode(ev)) == clock["events"], "changed marker")
            seq = [wave["symbols"][e[2]] for e in ev]
            costs = partition(clock, seq, [e[1] for e in ev], refs[label]["width"])
            groups[str(clock["width"])].append(
                {"label": label, "index": index, "events": clock["events"], **costs}
            )
    return {
        "rows": dict(groups),
        "by_width": {k: summarize(v) for k, v in groups.items()},
        "ranks_observed": False,
        "cause_confirmed": False,
        "service_qualified": False,
    }


def sensitivity(rows):
    """Fixed-clock scenario, no throughput prediction or causal estimate."""
    span = sum(row["span_ns"] for row in rows)
    costs = {}
    for role in ("up_matrix", "down_matrix"):
        diff = []
        for row in rows:
            phases_view = phases.matched(row["stages_ns"][role])
            diff.append(sum(phases_view["first"]) * 72 - sum(phases_view["late_x72"]))
        costs[role] = {"delta_ns_x72": sum(diff), "positive": sum(d > 0 for d in diff)}
    delta = sum(v["delta_ns_x72"] for v in costs.values())
    return {
        "scenario_only": True,
        "roles": costs,
        "replaced_ns": round(Fraction(delta, 72)),
        "share_ppm": round(Fraction(delta * 1000000, 72 * span)),
    }
