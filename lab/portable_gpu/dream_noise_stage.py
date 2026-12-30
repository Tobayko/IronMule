"""Exploratory within-request decomposition for the earlier 16 mixed responses."""

from collections import Counter
from statistics import median

from . import dream_noise_bound as bounds

need = bounds.need


def inspect(period):
    bounds.check(period)
    arms = period["mixed_requests"]
    shape = [v[:2] for v in arms[0]]
    need(all([v[:2] for v in a] == shape for a in arms), "unmatched token counts")
    current = arms[1][:16]
    threshold = {}
    for metric in ("ttft", "latency"):
        a, _, x = period["values"][f"mixed.{metric}_p95_ms"]
        threshold[metric] = min(a, x)
    fast = min((0, 2), key=lambda j: max(v[3] for v in arms[j]))
    baseline = arms[fast][:16]
    missed = []
    for j, (row, base) in enumerate(zip(current, baseline, strict=True)):
        width, _, first, finish, _ = row
        if finish <= threshold["latency"]:
            continue
        remaining = finish - first
        control_remaining = base[3] - base[2]
        missed.append(
            {
                "slot": j,
                "width": width,
                "first_delta_ms": first - base[2],
                "remainder_delta_ms": remaining - control_remaining,
                "still_late_if_first_matched": base[2] + remaining
                > threshold["latency"],
                "still_late_if_remainder_matched": first + control_remaining
                > threshold["latency"],
            }
        )

    def unique_max(which, goal):
        peak = max(r[which] for r in current)
        if peak <= goal:
            return None
        winners = {r[0] for r in current if r[which] == peak}
        return str(next(iter(winners))) if len(winners) == 1 else "tie"

    return {
        "first_width": unique_max(2, threshold["ttft"]),
        "finish_width": unique_max(3, threshold["latency"]),
        "control_arm": bounds.archive.ARMS[fast],
        "late": missed,
        "slots": dict(Counter(str(row[0]) for row in current)),
    }


def summarize(attempts):
    rows = [inspect(p) for t in attempts for p in t["rounds"]]
    widths = sorted(set().union(*(r["slots"] for r in rows)))
    first = Counter(r["first_width"] for r in rows if r["first_width"])
    finish = Counter(r["finish_width"] for r in rows if r["finish_width"])
    times = [event for r in rows for event in r["late"]]
    return {
        "first": dict(first),
        "finish": dict(finish),
        "late_requests": len(times),
        "represented_in_every_wave": [
            w for w in widths if all(w in r["slots"] for r in rows)
        ],
        "slots_per_wave": {
            w: sorted({r["slots"].get(w, 0) for r in rows}) for w in widths
        },
        "late_by_width": dict(Counter(str(e["width"]) for e in times)),
        "median_first_delta_ms": median(e["first_delta_ms"] for e in times)
        if times
        else None,
        "median_remainder_delta_ms": median(e["remainder_delta_ms"] for e in times)
        if times
        else None,
        **{
            label: sum(any(e[label] for e in r["late"]) for r in rows)
            for label in (
                "still_late_if_first_matched",
                "still_late_if_remainder_matched",
            )
        },
    }


def recommend(primary, separate):
    """Choose one diagnostic stratum from main data. Preserve every other gate."""

    def sample(studies):
        return summarize([a for s in studies for a in s["attempts"]])

    training = sample(primary)
    candidates = training["finish"]
    focus = next(iter(candidates)) if len(candidates) == 1 else None
    if focus not in training["represented_in_every_wave"]:
        focus = None
    check = sample(separate)
    supported = bool(
        focus
        and set(check["finish"]) == {focus}
        and focus in check["represented_in_every_wave"]
    )
    return {
        "primary": training,
        "external": check,
        "candidate_input_length": focus,
        "replicated_association": supported,
        "next_diagnostic": {
            "scope": "first16",
            "highlight_tokens": int(focus) if supported else None,
            "compare": [
                "unchanged",
                "trace_prefill_only",
                "trace_after_first_only",
                "trace_both",
            ],
            "include": [
                "all_16",
                "55_26",
                "copy_2",
                "copy_4",
                "copy_8",
                "copy_16",
                "singleton",
            ],
            "steps": ["enqueue", "prefill", "first_pick", "each_decode", "last_pick"],
            "controls_per_order": 2,
            "orders": 2,
            "max_sweeps": 1,
            "read_future_outputs": False,
            "adjust_measured_clocks": False,
            "launch_authorized": False,
            "serving_authorized": False,
        },
        "post_hoc": True,
        "prompt_length_is_cause": False,
    }
