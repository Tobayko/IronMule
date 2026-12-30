"""Reconstruct unpadded recurrent calls independently from cold jobs and deliveries."""

from itertools import pairwise

from ironmule._experience_store import encode, sha


def _need(ok, what):
    if not ok:
        raise ValueError(f"invalid native trace: {what}")


def _ns(n):
    return type(n) is int and n >= 0


def _vector(xs):
    return type(xs) is list and xs and all(map(_ns, xs))


def _job(job, elapsed):
    fields = ("batch", "slot", "admit", "first", "finished")
    _need(type(job) is dict and all(_ns(job.get(f)) for f in fields), "job")
    ticks, tokens = job.get("ticks"), job.get("tokens")
    _need(
        job["slot"] < 16
        and _vector(ticks)
        and _vector(tokens)
        and len(tokens) == len(ticks)
        and job["admit"]
        < job["first"]
        <= ticks[0]
        <= ticks[-1]
        <= job["finished"]
        < elapsed
        and all(a < b for a, b in pairwise(ticks)),
        "job clocks or tokens",
    )


def validate(calls, ids, jobs, elapsed):
    _need(
        _ns(elapsed)
        and type(calls) is list
        and calls
        and type(ids) is type(jobs) is dict
        and ids
        and ids.keys() == jobs.keys()
        and all(type(k) is str and k and _vector(v) for k, v in ids.items()),
        "wave",
    )
    for job in jobs.values():
        _job(job, elapsed)
    admissions = sorted({j["admit"] for j in jobs.values()}, reverse=True)
    counts = dict.fromkeys(jobs, 0)
    live, due = set(), set()
    totals = {
        "native_ns": 0,
        "prefill_ns": 0,
        "decode_ns": 0,
        "mixed_ns": 0,
        "calls": len(calls),
        "shared_calls": 0,
        "prefill_pairs": 0,
        "shared_decode": 0,
    }
    batch, prev = -1, 0
    released = [0] * 16
    for raw in calls:
        _need(type(raw) is list and len(raw) == 6, "call")
        b, begin, end, digest, keys, picks = raw
        _need(
            _ns(b) and _ns(begin) and _ns(end) and prev < begin < end < elapsed, "clock"
        )
        if b != batch:
            _need(b == batch + 1 and not live, "batch overlap or skip")
            batch = b
            released = [prev] * 16
        _need(
            type(keys) is list
            and keys
            and all(type(k) is str and k in jobs for k in keys)
            and len(set(keys)) == len(keys)
            and _vector(picks)
            and len(picks) == len(keys),
            "outputs",
        )
        decoded = [k for k in keys if counts[k]]
        cold = keys[len(decoded) :]
        _need(
            keys == sorted(decoded, key=lambda k: jobs[k]["slot"]) + cold, "slot order"
        )
        if decoded:
            # Newly joined prompts can prefill between two decode steps. The
            # second of those steps still uses the engine's old active set.
            missing = live.difference(decoded)
            last_tick = max(jobs[k]["ticks"][counts[k] - 1] for k in decoded)
            _need(
                due.issubset(decoded)
                and all(jobs[k]["admit"] > last_tick for k in missing),
                "skipped active",
            )
        occupied = {jobs[k]["slot"] for k in live}
        rows = []
        prev = end
        for key, pick in zip(keys, picks, strict=True):
            job, t = jobs[key], counts[key]
            tokens, seq, prompt = job["tokens"], job["slot"], ids[key]
            _need(
                job["batch"] == b and t < len(tokens) and tokens[t] == pick,
                "batch or pick",
            )
            if t:
                rows.append([tokens[t - 1], len(prompt) + t - 1, seq, True])
            else:
                _need(
                    seq not in occupied and released[seq] <= job["admit"] <= begin,
                    "slot or admission",
                )
                occupied.add(seq)
                live.add(key)
                rows.extend(
                    [v, i, seq, i == len(prompt) - 1] for i, v in enumerate(prompt)
                )
                _need(prev <= job["first"], "early first")
            _need(prev <= job["ticks"][t], "delivery order")
            prev = job["ticks"][t]
            counts[key] += 1
            if counts[key] == len(tokens):
                live.remove(key)
                prev = released[seq] = job["finished"]
        # Admissions are registered synchronously on the engine thread.
        while admissions and admissions[-1] <= begin:
            admissions.pop()
        _need(not admissions or admissions[-1] >= prev, "admit during call")
        _need(digest == sha(encode(rows)), "native binding")
        if decoded:
            due = live.copy()
        stage = (
            "mixed_ns" if cold and decoded else "prefill_ns" if cold else "decode_ns"
        )
        totals[stage] += end - begin
        totals["native_ns"] += end - begin
        totals["shared_calls"] += len(keys) > 1
        totals["prefill_pairs"] += len(cold) == 2
        totals["shared_decode"] += not cold and len(decoded) > 1
    _need(not live and all(counts.values()), "missing step")
    return totals
