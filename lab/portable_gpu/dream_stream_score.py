"""Per-job critical windows and falsifiable observations, with no speedup estimate."""

from itertools import pairwise

from ironmule._experience_store import encode, sha

from . import dream_stream_review as review

p, need = review.p, review.need


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def detail(w, k):
    """Client delivery may overlap the following token. Partition on client time."""
    calls = w["calls"]
    j, c, ev = w["jobs"][k], w["clients"][k], w["events"][k]
    own = [i for i, call in enumerate(calls) if k in call[4]]
    start, end = calls[own[0]][1:3]
    last = calls[own[-1]][2]
    first, done = c["first"], c["done"]
    stamps = {
        "start": 0,
        "sent": c["sent"],
        "accepted": ev["accepted"],
        "read": ev["read"],
        "parsed": ev["parsed"],
        "submitted": j["submitted"],
        "queued": j["queued"],
        "dequeued": ev["dequeued"],
        "dispatch": j["dispatch"],
        "take": ev["take"],
        "render": ev["render"],
        "ready": ev["ready"],
        "admit": j["admit"],
        "begin": start,
        "end": end,
        "engine": j["first"],
        "worker": j["worker"][0][0],
        "visible": first,
    }
    prefix = {f"{a}_to_{b}": stamps[b] - stamps[a] for a, b in pairwise(stamps)}
    need(
        min(prefix.values()) >= 0
        and sum(prefix.values()) == first
        and end < last <= j["finished"] <= done,
        "unbalanced start",
    )
    seen = set()
    spans = []
    for _, a, b, _, keys, _ in calls:
        cold = set(keys) - seen
        seen.update(keys)
        stage = (
            "own_prefill"
            if k in cold
            else "peer_prefill"
            if cold
            else "shared_decode"
            if k in keys and len(keys) > 1
            else "own_decode"
            if k in keys
            else "peer_decode"
        )
        spans.append((a, b, stage))

    def parts(left, right):
        durations = dict.fromkeys(
            (
                "own_prefill",
                "peer_prefill",
                "shared_decode",
                "own_decode",
                "peer_decode",
            ),
            0,
        )
        for a, b, label in spans:
            durations[label] += overlap(a, b, left, right)
        residual = right - left - sum(durations.values())
        need(residual >= 0, "native double count")
        return {**durations, "outside": residual}

    before = parts(0, first)
    after = parts(first, done)
    need(
        sum(before.values()) == first
        and sum(after.values()) == done - first
        and before["own_prefill"] == end - start,
        "unbalanced timeline",
    )
    return {
        "prompt": c["prompt"],
        "first_ns": first,
        "done_ns": done,
        "to_first_ns": prefix,
        "before_ns": before,
        "after_ns": after,
        "prefill_ns": [start, end],
        "last_decode_ns": last,
        "decode_to_done_ns": done - last,
        "queue_peer_ns": parts(j["queued"], ev["dequeued"])["peer_prefill"],
        "admitted_peer_ns": parts(j["admit"], start)["peer_prefill"],
        "paired": len(calls[own[0]][4]) == 2
        and all(
            not any(m in other[4] for other in calls[: own[0]])
            for m in calls[own[0]][4]
        ),
    }


def clocks(w):
    names = sorted(w["clients"])
    times = {
        f"{k}.{out}": w["clients"][k][out] for k in names for out in ("first", "done")
    }
    times["both"] = max(w["clients"][k]["done"] for k in names)
    return times


def compare(waves):
    need(len(waves) == 4 and {w["arm"] for w in waves} == set("ACFX"), "arm coverage")
    signatures = {w["arm"]: review.signature(w) for w in waves}
    times = {w["arm"]: clocks(w) for w in waves}
    changes = {
        k: len({encode(s[k]) for s in signatures.values()}) > 1 for k in signatures["A"]
    }
    comparable = not any(changes.values())
    costs = {}
    for arm, ref in (("C", "A"), ("C", "X"), ("F", "A"), ("F", "X"), ("F", "C")):
        costs[arm + "-" + ref] = {
            name: v - times[ref][name] for name, v in times[arm].items()
        }
    full = next(w for w in waves if w["full"])
    jobs = {k: detail(full, k) for k in full["arrival"]}
    elapsed = times["F"]["both"]
    both = max(j["first_ns"] for j in jobs.values())
    shared = sum(
        overlap(a, b, both, elapsed)
        for _, a, b, _, keys, _ in full["calls"]
        if len(keys) == 2
    )
    together = max(j["admit"] for j in full["jobs"].values()) <= full["calls"][0][1]
    row = {
        "seed": full["seed"],
        "case": full["case"],
        "order": "".join(w["arm"] for w in waves),
        "route_signatures": {k: sha(encode(v)) for k, v in signatures.items()},
        "route_changes": sorted(k for k, v in changes.items() if v),
        "comparable": comparable,
        "times_ns": times,
        "observed_differences_ns": costs,
        "full": {
            "jobs": jobs,
            "admitted_together": together,
            "arrival": full["arrival"],
            "both_first_ns": both,
            "both_done_ns": elapsed,
            "after_both_first_ns": elapsed - both,
            "shared_after_both_ns": shared,
            "prefill_widths": [
                full["clients"][k]["prompt"] for k in full["calls"][0][4]
            ],
        },
    }
    need(0 <= shared <= elapsed - both, "overlap accounting")
    return row


def decision(panels):
    need(
        [(v["seed"], v["case"], v["order"]) for v in panels] == list(p.panels()),
        "schedule",
    )
    copies = [r["full"] for r in panels if r["case"].startswith("copy")]
    mixed = [r["full"] for r in panels if not r["case"].startswith("copy")]
    ready = [r for r in mixed if r["admitted_together"]]
    hits = sum(r["prefill_widths"] == [55] for r in ready)
    peer = sum(
        j["before_ns"]["peer_prefill"] > 0
        for r in mixed
        for j in r["jobs"].values()
        if j["prompt"] == 26
    )
    majority = sum(2 * r["after_both_first_ns"] > r["both_done_ns"] for r in copies)
    same = sum(r["comparable"] for r in panels)
    # A clock comparison is valid only if all four runs kept the same path.
    # No matching subset can stand in for the whole sweep.
    return {
        "four_way_identical": same,
        "observed": len(panels),
        "all_routes_match": same == len(panels),
        "eligible_for_overhead_summary": same == len(panels),
        "hypotheses": {
            "short_second": {"observed": hits, "eligible": len(ready)},
            "peer_overlap": {"observed": peer, "eligible": len(mixed)},
            "copy_after_both_first_majority": {
                "observed": majority,
                "eligible": len(copies),
            },
        },
        "next": "stabilize_input_order_and_admission"
        if same < len(panels)
        else "isolate_decode_overlap",
        "change_service": False,
        "causal_proof": False,
        "new_gpu": False,
        **p.plan.DENY,
    }
