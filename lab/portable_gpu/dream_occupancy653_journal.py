"""Replay a one-shot approval journal, including layers with no new work.

No worker, lock management, live flags or writable state in this module.
A prefix is just a set of candidate files. It cannot authorize continuation
until every event and supervisor receipt verifies against the same basis.
"""

import json

from ironmule._experience_store import encode, sha

from . import dream_occupancy652_batch as batch
from . import dream_tensor640_session as previous
from .dream_match import need
from .dream_pairs494_counters import digest, same

machine = previous.previous
EMPTY = machine.EMPTY
SHADOW = {"device": False, "service": False, "grant": False}
BOUNDARY = 87


def tag(ordinal):
    need(type(ordinal) is int and ordinal in range(batch.COUNT), "unknown execution")
    return f"verify653a{ordinal:04}"


def filenames(index):
    need(type(index) is int and index in range(batch.N), "foreign layer")
    return f"events653-{index:03}.jsonl", f"sealed653-{index:03}.json"


def prefix(observed, groups):
    """Recognize only closed, contiguous whole layers, including empty ones."""
    need(type(observed) is set and len(groups) == batch.N, "missing schedule")
    pending = set(observed)
    next_index = 0
    length = 0
    for i, commands in enumerate(groups):
        if not pending:
            break
        need(commands or i >= BOUNDARY, "missing primary command")
        required = set(filenames(i))
        for item in commands:
            need(
                item["ordinal"] == next_index
                and item["index"] == (i if i < BOUNDARY else i - BOUNDARY)
                and item["scope"]
                == (batch.corpus.PRIMARY if i < BOUNDARY else batch.corpus.TRANSFER),
                "stale schedule",
            )
            required.add(tag(next_index) + ".monitor")
            next_index += 1
        need(required <= pending, "partial observation")
        pending -= required
        length += 1
    need(not pending, "unknown layer receipt")
    return length


def opening(session, stamp, prior, t):
    proof = stamp["proof"]
    need(
        type(t) is int
        and t > session["start"]
        and digest(prior)
        and session["device"] is session["grant"] is session["service"] is False
        and digest(session["seed"])
        and digest(session["binary"])
        and session["time_domain"] == "monotonic_ns"
        and set(session["views"]) == set(batch.KERNEL)
        and all(digest(x) for x in session["views"].values()),
        "invalid authority",
    )
    return dict(
        index=proof["index"],
        start=t,
        basis=session["seed"],
        parent=prior,
        work=sha(encode(stamp)),
        count=len(stamp["jobs"]),
        **SHADOW,
    )


def permit(plan, session, link, at):
    batch.sizes(plan)
    need(type(at) is int and at > session["start"] and digest(link), "bad start")
    return dict(
        tag=tag(plan["ordinal"]),
        parent=link,
        start=at,
        seed=session["seed"],
        plan=sha(encode(plan)),
        program=session["views"][plan["kind"]],
        binary=session["binary"],
        input=plan["vectors"],
        **SHADOW,
    )


def close(allow, plan, step, t):
    return dict(
        step=step,
        end=t,
        ticket=sha(encode(allow)),
        answers=plan["answers"],
        carries=plan["carries"],
        words=plan["words"],
        **SHADOW,
    )


def verify(plan, session, allow, reply, monitor, link, last, workers):
    need(
        type(allow) is dict
        and type(reply) is dict
        and {"step", "end"} <= reply.keys()
        and "start" in allow
        and type(reply["step"]) is dict
        and type(monitor) is bytes
        and type(workers) is set
        and type(last) is int
        and session["start"] <= last,
        "unbound claim",
    )
    same(allow, permit(plan, session, link, allow["start"]))
    step, end = reply["step"], reply["end"]
    cost = step.get("elapsed_ns")
    need(
        type(end) is int
        and type(cost) is int
        and last < allow["start"] < end
        and 0 < cost <= end - allow["start"]
        and cost <= 120_000_000_000,
        "unaccounted interval",
    )
    same(
        step,
        {
            "argv": machine.ARGS,
            "tag": allow["tag"],
            "elapsed_ns": cost,
            "status": 0,
            "children": [],
            "stdout": plan["stdout"],
            "stderr": EMPTY,
            "monitor": sha(monitor),
        },
    )
    same(reply, close(allow, plan, step, end))
    pid = machine._monitor(monitor)
    need(pid not in workers, "reused supervisor report")
    workers.add(pid)
    return sha(encode([link, allow, reply])), end


def seal(stamp, observed, data, link, elapsed, end):
    proof = stamp["proof"]
    return dict(
        index=proof["index"],
        work=sha(encode(stamp)),
        trace=sha(data),
        children=len(stamp["jobs"]),
        words=proof["words"],
        response=observed,
        chain=link,
        elapsed_ns=elapsed,
        end=end,
        **SHADOW,
    )


def events(data, n):
    need(
        type(data) is bytes
        and 0 < len(data) <= 1 << 20
        and data.endswith(b"\n")
        and type(n) is int
        and 0 <= n <= 64,
        "unbounded journal",
    )
    parts = data[:-1].split(b"\n")
    need(
        len(parts) == 2 * n + 1 and all(0 < len(p) <= 16384 for p in parts),
        "missing claim or response",
    )
    try:
        log = [json.loads(p) for p in parts]
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid event") from exc
    need(
        all(
            type(v) is dict and encode(v) == p for p, v in zip(parts, log, strict=True)
        ),
        "noncanonical event or duplicated field",
    )
    return log


def layer(stamp, session, prior, last, state, data, marker, monitors):
    jobs = stamp["jobs"]
    need(
        type(marker) is dict
        and "end" in marker
        and type(marker["end"]) is int
        and type(monitors) is list
        and len(monitors) == len(jobs)
        and type(state) is set,
        "incomplete closure",
    )
    reports = events(data, len(jobs))
    first = reports[0]
    need(
        "start" in first and type(first["start"]) is int and first["start"] > last,
        "backward opening",
    )
    same(first, opening(session, stamp, prior, first["start"]))
    link = sha(encode(first))
    clock = first["start"]
    elapsed = 0
    workers = set(state)
    for i, (job, status) in enumerate(zip(jobs, monitors, strict=True)):
        allow, reply = reports[2 * i + 1 : 2 * i + 3]
        link, clock = verify(job, session, allow, reply, status, link, clock, workers)
        elapsed += reply["step"]["elapsed_ns"]
    need(
        clock < marker["end"]
        and len(workers) == len(state) + len(jobs)
        and (elapsed > 0) == bool(jobs),
        "unaccounted completion",
    )
    same(
        marker,
        seal(stamp, stamp["proof"]["expected"], data, link, elapsed, marker["end"]),
    )
    return sha(encode(marker)), marker["end"], workers
