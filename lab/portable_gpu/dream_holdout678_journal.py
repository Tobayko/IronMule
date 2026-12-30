"""Audit only complete layers from the held-out reader. Never submit work.

Keep the bounded V653 event format. Require the exact three program images,
parent, per-command commitment, machine identity, boot clock and worker reply
of this new panel. Neither a saved prefix nor a valid seal grants a GPU run.
"""

from ironmule._experience_store import encode, sha
from ironmule.trial_prefix import ReceiptSequence

from . import dream_holdout677_batch as batch
from . import dream_occupancy653_journal as base
from .dream_match import need
from .dream_pairs494_counters import digest, same

SHADOW = base.SHADOW
machine = base.machine
seal = base.seal
close = base.close
events = base.events
fingerprint = batch.witness.commitment


def tag(ordinal):
    need(type(ordinal) is int and ordinal in range(batch.TRIALS), "unbound launch")
    return f"unseen678v{ordinal:04}"


def filenames(index):
    need(type(index) is int and index in range(batch.LAYERS), "unknown layer")
    return f"events678-{index:03}.jsonl", f"sealed678-{index:03}.json"


def schedule(groups):
    need(type(groups) is list and len(groups) == batch.LAYERS, "wrong scope")
    segments = []
    position = 0
    for i, commands in enumerate(groups):
        need(type(commands) is list and 0 < len(commands) <= 64, "missing work")
        members = list(filenames(i))
        for job in commands:
            batch.validate(job)
            need(job["index"] == i and job["ordinal"] == position, "stale launch")
            members.append(tag(position) + ".monitor")
            position += 1
        segments.append(tuple(members))
    need(position == batch.TRIALS, "unknown work")
    return ReceiptSequence(tuple(segments))


def prefix(observed, groups):
    return schedule(groups).prefix(observed)


def session(seed, domain, t):
    need(digest(seed) and digest(domain) and type(t) is int and t > 0, "invalid basis")
    return dict(
        seed=seed,
        domain=domain,
        start=t,
        time_domain="monotonic_ns",
        study=batch.STUDY,
        binary=batch.CPU,
        views=dict(batch.IMAGES),
        performance=None,
        **SHADOW,
    )


def fixed(ready):
    need(
        type(ready) is dict and {"seed", "domain", "start"} <= ready.keys(),
        "missing basis",
    )
    same(ready, session(ready["seed"], ready["domain"], ready["start"]))


def opening(ready, stamp, link, t):
    fixed(ready)
    need(type(stamp) is dict and 0 < len(stamp["jobs"]) <= 64, "no observation")
    return base.opening(ready, stamp, link, t) | {"session": fingerprint(ready)}


def permit(plan, ready, link, at):
    fixed(ready)
    batch.validate(plan)
    need(type(at) is int and at > ready["start"] and digest(link), "bad start")
    return dict(
        tag=tag(plan["ordinal"]),
        parent=link,
        start=at,
        seed=ready["seed"],
        session=fingerprint(ready),
        plan=fingerprint(plan),
        program=ready["views"][plan["kind"]],
        binary=ready["binary"],
        input=plan["vectors"],
        **SHADOW,
    )


def verify(plan, ready, claim, reply, monitor, link, last, workers):
    need(
        type(claim) is dict
        and "start" in claim
        and type(reply) is dict
        and {"end", "step"} <= reply.keys()
        and type(reply["step"]) is dict
        and type(workers) is set
        and type(last) is int
        and type(monitor) is bytes,
        "malformed receipt",
    )
    same(claim, permit(plan, ready, link, claim["start"]))
    step, end = reply["step"], reply["end"]
    cost = step.get("elapsed_ns")
    need(
        type(end) is int
        and type(cost) is int
        and ready["start"] <= last < claim["start"] < end
        and 0 < cost <= end - claim["start"]
        and cost <= 120_000_000_000,
        "unaccounted interval",
    )
    same(
        step,
        {
            "argv": machine.ARGS,
            "tag": claim["tag"],
            "elapsed_ns": cost,
            "status": 0,
            "children": [],
            "stdout": plan["stdout"],
            "stderr": machine.EMPTY,
            "monitor": sha(monitor),
        },
    )
    same(reply, close(claim, plan, step, end))
    pid = machine._monitor(monitor)
    need(pid not in workers, "reused supervisor report")
    workers.add(pid)
    return fingerprint([link, claim, reply]), end


def layer(stamp, ready, prior, last, state, data, marker, monitors):
    jobs = stamp["jobs"]
    need(
        type(marker) is dict
        and type(marker.get("end")) is int
        and type(state) is set
        and type(last) is int
        and type(monitors) is list
        and len(monitors) == len(jobs)
        and 0 < len(jobs) <= 64,
        "incomplete layer",
    )
    log = events(data, len(jobs))
    first = log[0]
    need(
        type(first.get("start")) is int and first["start"] > last, "overlapping opening"
    )
    same(first, opening(ready, stamp, prior, first["start"]))
    chain = fingerprint(first)
    clock = first["start"]
    workers = set(state)
    elapsed = 0
    for i, (job, status) in enumerate(zip(jobs, monitors, strict=True)):
        need(
            job["index"] == stamp["proof"]["index"] and job["ordinal"] == len(workers),
            "moved launch",
        )
        claim, reply = log[2 * i + 1 : 2 * i + 3]
        chain, clock = verify(job, ready, claim, reply, status, chain, clock, workers)
        elapsed += reply["step"]["elapsed_ns"]
    need(
        clock < marker["end"]
        and len(workers) == len(state) + len(jobs)
        and elapsed > 0,
        "open interval",
    )
    same(
        marker,
        seal(stamp, stamp["proof"]["expected"], data, chain, elapsed, marker["end"]),
    )
    return sha(encode(marker)), marker["end"], workers
