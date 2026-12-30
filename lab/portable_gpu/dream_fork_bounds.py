"""Separate identical runtime choices from new experiments and bound removable work."""

from ironmule._experience_store import encode, sha

from . import dream_fork_review as review

need = review.need
PLAN = "64ae8f1f26d96f1789ce96de5b06b781817c00e067b905bd76394464a3103b6f"


def execution(r):
    """Fingerprint actual work on this workload only, excluding times and arm labels."""
    return sha(encode([r["wave"]["route"], [event[:2] for event in r["events"]]]))


def budget(stock, elapsed):
    """Account for wall time starting at the first eligible call, through the last job."""
    start = 0
    decode = selector = 0
    previous = 0
    for call, event in zip(stock["wave"]["calls"], stock["events"], strict=True):
        _, begin, finish, *_ = call
        n, method, decoded, end, samples = event
        need(
            type(n) is int
            and n > 0
            and method in ("P", "S")
            and not samples
            and all(type(t) is int for t in (begin, decoded, end, finish, elapsed))
            and previous <= begin < decoded < end <= finish <= elapsed,
            "wrong baseline clock",
        )
        previous = finish
        if method == "S":
            if not start:
                start = begin
            decode += decoded - begin
            selector += end - decoded
    need(
        start > 0
        and 0 < selector < elapsed - start
        and decode + selector <= elapsed - start,
        "no selector interval",
    )
    return {
        "start": start,
        "to_decode_return": decode,
        "selection": selector,
        "other": elapsed - start - decode - selector,
        "rate_ceiling_gain": selector / (elapsed - selector),
    }


def analyze(data, result):
    summaries = []
    for records, row in zip(data["held"], result["blocks"], strict=True):
        arms = {r["arm"]: r for r in records}
        summary = row["workers"]
        need(set(arms) == set(summary) == set("AMVDX"), "missing arms")
        hashes = {k: execution(a) for k, a in arms.items()}
        need(hashes["A"] == hashes["X"], "mismatched baselines")
        gap = abs(summary["A"]["latest_end"] - summary["X"]["latest_end"])
        windows = {k: budget(arms[k], summary[k]["latest_end"]) for k in "AX"}
        need(
            all(windows[k]["selection"] == summary[k]["read_ns"] for k in "AX"),
            "selection interval changed",
        )
        summaries.append(
            {
                "panel": row["panel"],
                "lead": row["lead"],
                "work": hashes,
                "stock": windows,
                "dynamic_equals_vector": hashes["D"] == hashes["V"],
                "control_gap": gap,
                "removal_below_gap": all(
                    w["selection"] < gap for w in windows.values()
                ),
                "dynamic_minus_vector": summary["D"]["latest_end"]
                - summary["V"]["latest_end"],
            }
        )
    need(len(summaries) == 4, "incomplete support")
    return {
        "plan": PLAN,
        "blocks": summaries,
        "same_choices": sum(b["dynamic_equals_vector"] for b in summaries),
        "below_control_gap": sum(b["removal_below_gap"] for b in summaries),
        "post_fit": True,
        "causal_proof": False,
        **review.p.plan.DENY,
    }
