"""Necessary changes to actual HTTP clocks if the last pair is left intact.

A faster shared kernel may affect many requests. These bounds restrict which
*outputs* must move, and never identify the kernel responsible.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_noise_http as http
from . import dream_wave as plan

need = plan.need


def required(row):
    """For each unchanged request, could it alone still invalidate the wave?"""
    observed = http.veto.classify(row)
    events = row["mixed_requests"][1]
    a, _, x = row["values"]["mixed.output_tps"]
    rate = max(a, x)
    total = sum(e[1] for e in events)
    tail = max(e[3] for e in events[16:]) / 1000
    limits = []
    for metric in ("ttft", "latency"):
        a, _, x = row["values"]["mixed." + metric + "_p95_ms"]
        limits.append(min(a, x))
    gated = row["mixed_tps_gated"]
    need(type(gated) is bool, "throughput contract")
    blockers = []
    for index, (length, _, first, last, _) in enumerate(events[:16]):
        # Lower bound on elapsed time from a single unfinished member.
        slow = total / (last / 1000 + tail) < rate
        if first > limits[0] or last > limits[1] or (gated and slow):
            blockers.append((index, length))
    frozen = any(e[2] > limits[0] or e[3] > limits[1] for e in events[16:]) or (
        gated and total / tail <= rate
    )
    copies = {k.split(".")[0] for k in observed["copy_loss"]}
    return {"must_move": blockers, "tail_infeasible": frozen, "copy": sorted(copies)}


def summarize(studies):
    counts = Counter()
    shapes = Counter()
    breadth = Counter()
    for study in studies:
        for attempt in study["attempts"]:
            periods = [required(r) for r in attempt["rounds"]]
            need(len(periods) == 2, "both orders")
            must = {n for r in periods for _, n in r["must_move"]}
            nmax = max(len(r["must_move"]) for r in periods)
            copies = {k for r in periods for k in r["copy"]}
            tail = any(r["tail_infeasible"] for r in periods)
            counts.update(
                {
                    "attempts": 1,
                    "tail_itself": int(tail),
                    "first16_only_insufficient": int(tail or bool(copies)),
                    "need_first16": int(bool(must)),
                    "need_copy_and_first16": int(bool(copies and must)),
                    "need_at_least_two_first_members": int(nmax >= 2),
                    "need_all_five_55_in_one_order": int(
                        any(
                            sum(n == 55 for _, n in r["must_move"]) == 5
                            for r in periods
                        )
                    ),
                    "only_55_insufficient_mixed": int(tail or bool(must - {55})),
                    "only_55_insufficient_overall": int(
                        tail or bool(copies) or bool(must - {55})
                    ),
                    "only_26_31_insufficient_mixed": int(tail or bool(must - {26, 31})),
                }
            )
            shapes.update(str(n) for n in must)
            breadth[str(len(copies) + int(bool(must or tail)))] += 1
    return {
        **counts,
        "affected_lengths": dict(shapes),
        "required_gate_group_count": dict(breadth),
    }


def review(history):
    need(sha(encode(history) + b"\n") == http.HISTORY, "HTTP projection")
    return {
        "history": http.HISTORY,
        "assumptions": ["tail_fixed", "equal_tokens", "other_clocks_fixed"],
        "main": summarize(history["main"]),
        "separate": summarize(history["separate"]),
        "sufficient": False,
        **plan.DENY,
    }
