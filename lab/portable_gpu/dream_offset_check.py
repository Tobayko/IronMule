"""Independent release, causal delay and coverage audit for up to two arrivals."""

from collections import Counter
from statistics import median

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_serving331 as paired
from . import dream_serving331_check as check
from .dream_match import need

same = check.same


def layout(sizes, initial):
    """Cold admission rotates one lone prefill. Active streams cannot do so."""
    need(
        type(initial) is int
        and 2 <= initial <= len(sizes) <= 16
        and len(sizes) - initial != 1
        and all(type(t) is int and 4 <= t <= 160 for t in sizes),
        "unknown panel",
    )
    order, first = check.layout(sizes[:initial])
    ops = [(True, x) for x in first[:-1]]
    if initial < len(sizes):
        late = sorted(range(initial, len(sizes)), key=lambda i: (sizes[i], i))
        order.extend(late)
        rest = []
        k = initial
        while k < len(order):
            if k + 1 < len(order) and sizes[order[k]] == sizes[order[k + 1]]:
                ops.append((True, [k, k + 1]))
                k += 2
            else:
                rest.append((True, [k]))
                k += 1
        ops.extend(rest)
    ops.append((False, first[-1]))
    if initial < len(sizes):
        ops.append((False, list(range(initial, len(sizes)))))
    return order, ops


def release(row, initial, lag):
    n = len(row["order"])
    start, stop = row["run"]
    arrivals = row["arrivals"]
    same(arrivals, [start] * initial + [start + lag] * (n - initial))
    need(
        type(lag) is int
        and ((initial == n and lag == 0) or (initial < n and 0 < lag < 200_000_000)),
        "unregistered deadline",
    )
    if initial == n:
        same(row["polls"], [])
        return [start] * n
    times = row["polls"]
    # Poll on entry, before admitting the second wave, after each
    # decode and once again when the idle loop confirms an empty queue.
    need(type(times) is list and len(times) == 5, "incomplete poll history")
    expected = [
        [16, 0, 0],
        [16 - initial, n - initial, initial],
        [16 - (n - initial), 0, n],
        [16, 0, n],
        [16, 0, n],
    ]
    need(all(type(v) is list for v in times), "invalid poll")
    same([v[1:] for v in times], expected)
    prev = start
    admission = None
    for poll in times:
        need(
            type(poll) is list and len(poll) == 4 and all(type(x) is int for x in poll),
            "invalid callback record",
        )
        when, room, joined, done = poll
        need(
            prev < when <= stop
            and all(not c["marks"][0] <= when <= c["marks"][-1] for c in row["calls"]),
            "admission inside call",
        )
        prev = when
        known = sum(when >= t for t in row["first"])
        finished = sum(when >= t for t in row["finish"])
        active = known - finished
        expected = n - initial if when >= start + lag and admission is None else 0
        need(
            done == known and room == 16 - active and 0 <= joined == expected <= room,
            "wrong ready count or occupancy",
        )
        if joined:
            admission = when
    need(
        admission is not None
        and times[0][0] < start + lag < min(row["first"][:initial])
        and max(row["first"][:initial]) <= admission < min(row["finish"][:initial])
        and admission < min(row["first"][initial:]),
        "missing handoff",
    )
    return [start] * initial + [admission] * (n - initial)


def measure(row, sizes, initial, lag, grouped):
    same(
        sorted(row),
        sorted(
            (
                "logits",
                "events",
                "tokens",
                "calls",
                "order",
                "run",
                "process",
                "first",
                "finish",
                "polls",
                "returns",
                "by_client",
                "answers",
                "distributions",
                "arrivals",
            )
        ),
    )
    n = len(sizes)
    for k in ("first", "finish", "run", "process", "arrivals"):
        check.vector(row[k], 2 if k in ("run", "process") else n)
    order, ops = layout(sizes, initial)
    same(row["order"], order)
    need(
        type(grouped) is bool
        and all(type(row[k]) is str and DIGEST.fullmatch(row[k]) for k in check.KEYS),
        "missing event hashes",
    )
    start, stop = row["run"]
    cpu0, cpu1 = row["process"]
    calls = row["calls"]
    need(
        type(calls) is list and len(calls) == len(ops) and cpu1 > cpu0 and start < stop,
        "missing operation",
    )
    admitted = release(row, initial, lag)
    need(
        type(row["returns"]) is list
        and len(row["returns"]) == len(row["polls"])
        and type(row["by_client"]) is list
        and len(row["by_client"]) == n
        and all(type(t) is str and DIGEST.fullmatch(t) for t in row["by_client"]),
        "incomplete receipt",
    )
    answers = row["answers"]
    hashes = row["distributions"]
    need(
        type(answers) is list
        and len(answers) == n
        and all(
            type(pair) is list
            and len(pair) == 2
            and all(type(v) is int and 0 <= v < 248320 for v in pair)
            for pair in answers
        )
        and type(hashes) is list
        and len(hashes) == 2 * n
        and all(type(x) is str and DIGEST.fullmatch(x) for x in hashes),
        "wrong token count, range or logits",
    )
    same(row["by_client"], [sha(encode(pair)) for pair in answers])
    same(row["tokens"], sha(encode(answers)))
    same(row["logits"], sha(encode(hashes)))
    events = []
    latest = start
    for poll, x in zip(row["polls"], row["returns"], strict=True):
        need(
            type(x) is int
            and latest < poll[0] <= x <= stop
            and all(
                x <= c["marks"][0] or poll[0] >= c["marks"][-1] for c in row["calls"]
            ),
            "overlapping callback",
        )
        need(
            all(not poll[0] < stamp < x for stamp in row["first"] + row["finish"]),
            "delivery during callback",
        )
        latest = x
    cursor = start
    thread = 0
    busy = Counter()
    packets = []
    work = Counter()
    attributable = [None] * n
    for j, (c, (prompt, slots)) in enumerate(zip(calls, ops, strict=True)):
        same(sorted(c), ["marks", "ops", "prefill", "rows", "slots", "window"])
        rows = sum(sizes[order[s]] for s in slots) if prompt else len(slots)
        same([c["prefill"], c["rows"], c["slots"]], [prompt, rows, slots])
        events.append(
            [
                prompt,
                rows,
                slots,
                [answers[order[k]][0 if prompt else 1] for k in slots],
            ]
        )
        check.vector(c["marks"], 5)
        check.vector(c["window"], 4)
        enter, a, b, d, e = c["marks"]
        x, y, u, v = c["window"]
        need(
            max(cursor, max(admitted[order[s]] for s in slots))
            <= enter
            <= a
            <= x
            < y
            <= b
            <= d
            < e
            <= stop
            and thread <= u < v,
            "late or overlapping clock",
        )
        thread = v
        cursor = e
        limit = calls[j + 1]["marks"][0] if j + 1 < len(calls) else stop
        event = "first" if prompt else "finish"
        for slot in slots:
            client = order[slot]
            need(
                e <= row[event][client] <= limit
                and start
                <= row["arrivals"][client]
                < row["first"][client]
                < row["finish"][client]
                <= stop,
                "response outside delivery",
            )
            if prompt:
                need(attributable[client] is None, "duplicate prefill")
                attributable[client] = [enter, x, y, e]
        if grouped and prompt and rows <= 128:
            times, signature = check.operations(c["ops"], rows, 2, x, y)
            packets.append(signature)
            busy.update(times)
        else:
            same(c["ops"], [])
        work["checks"] += a - enter + e - b
        work["prefill" if prompt else "decode"] += b - a
        work["native"] += y - x
        work["thread"] += v - u
    same(row["events"], sha(encode(events)))
    work["outer"] = stop - start - sum(work[k] for k in ("prefill", "decode", "checks"))
    need(
        work["outer"] >= 0
        and 0 < work["thread"] <= cpu1 - cpu0
        and busy["worker_ns"] <= cpu1 - cpu0,
        "inconsistent wave clock",
    )
    metrics = {"wall": stop - start, "prefill": work["prefill"]}
    for kind, stat in (("first", "ttft"), ("finish", "latency")):
        values = []
        for i, (release_ns, delivered) in enumerate(
            zip(row["arrivals"], row[kind], strict=True)
        ):
            delta = delivered - release_ns
            metrics[kind + str(i)] = delta
            values.append(delta)
        metrics[kind] = max(values)
        metrics[stat + "_median"] = median(values)
        metrics[stat + "_p95"] = paired.quantile(values)
    # First-token delay is a sum per client. Shared work is still charged once
    # to the wave. Never add amounts across clients or to the native clocks.
    splits = []
    for i, (start_call, x, y, end_call) in enumerate(attributable):
        prior = admitted[i] - row["arrivals"][i]
        before = start_call - admitted[i]
        after = row["first"][i] - end_call
        parts = [prior, before, x - start_call, y - x, end_call - y, after]
        need(
            min(parts) >= 0 and sum(parts) == metrics[f"first{i}"],
            "impossible critical path",
        )
        splits.append(parts)
    return {
        "ns": metrics,
        "n": n,
        "cpu": cpu1 - cpu0,
        "work": dict(work),
        "packets": packets,
        "first_parts": splits,
        "admission": admitted,
    }
