"""Rebind a cold eight-job contrast to the prescribed physical call schedule."""

from . import dream_ready_calls as native


def _need(ok, what):
    if not ok:
        raise ValueError(f"prompt proof: {what}")


def validate(wave, ids, joined):
    """Check execution and return native totals. The caller grades text with the tokenizer."""
    _need(type(wave) is dict and type(joined) is bool, "wave or treatment")
    _need(
        type(ids) is dict
        and len(ids) == 8
        and all(type(v) is list for v in ids.values()),
        "panel",
    )
    widths = list(map(len, ids.values()))
    _need(widths[:6] == [26] * 6 and widths[6] == widths[7] in (26, 55), "widths")
    keys = list(ids)
    prefill = [keys[:2], keys[2:4], keys[4:6]]
    prefill.extend([keys[6:]] if joined else [keys[6:7], keys[7:]])
    schedule = prefill + [keys] * 5
    calls, jobs = wave.get("calls"), wave.get("jobs")
    _need(
        type(calls) is list
        and len(calls) == len(schedule)
        and type(jobs) is dict
        and jobs.keys() == ids.keys(),
        "coverage",
    )
    for slot, key in enumerate(keys):
        job = jobs[key]
        _need(
            type(job) is dict
            and job.get("slot") == slot
            and job.get("batch") == job.get("admit") == 0
            and job.get("reason") == "eos"
            and type(job.get("tokens")) is list
            and len(job["tokens"]) == 6,
            "placement or horizon",
        )
    stats = native.validate(calls, ids, jobs, wave.get("elapsed"))
    _need(len(set(map(tuple, ids.values()))) == 8, "duplicate input")
    _need([c[4] for c in calls] == schedule, "call order")
    stops = {j["tokens"][-1] for j in jobs.values()}
    _need(all(stops.isdisjoint(j["tokens"][:-1]) for j in jobs.values()), "early stop")

    paired = 8 if joined else 6
    counts = wave.get("counts")
    _need(
        type(counts) is dict
        and all(type(n) is int for n in counts.values())
        and counts
        == {"calls": paired // 2, "prompts": paired, "rows": sum(widths[:paired])}
        and counts["calls"] == stats["prefill_pairs"],
        "pair counters",
    )
    return stats
