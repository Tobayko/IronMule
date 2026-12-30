"""Full public replay of the bounded CPU tests for the three-path reader.

Timings quantify CPU diagnostics only. They are never device measurements.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_tensor640_registry as registry
from .dream_match import need
from .dream_pairs494_counters import get, same

series = registry.series
direct = registry.direct
chunk = registry.chunk


def check_link(raw, session, plans, costs, numerics, reference):
    verified = get(raw, "linked640")
    at = verified["checked"]
    need(type(at) is int and session["start"] < at, "no independent preflight")
    before = get(raw, "before640")
    keys = (
        set(registry.reference.PREVIOUS)
        | set(before["contract"]["pins"])
        | {"before640.json", "forecast639.json"}
    )
    keys.update(get(raw, "forecast639")["inputs"])
    same(
        verified,
        dict(
            checked=at,
            inputs=sha(encode({k: sha(raw[k]) for k in sorted(keys)})),
            session=session,
            reference=numerics,
            outputs=sha(encode(reference)),
            price=sha(encode(costs)),
            jobs=sha(encode(plans)),
            inventory=get(raw, "forecast639")["inventory"],
            negatives=5 * 159,
            **direct.SHADOW,
        ),
    )
    return at


def replay_layer(jobs, material, session, workers, clock, chain):
    """One bounded group. Require fresh child identities and exact status."""
    need(
        type(material) is list and len(material) == len(jobs) > 0,
        "incomplete execution",
    )
    elapsed = 0
    for job, record in zip(jobs, material, strict=True):
        need(
            type(record) is list
            and len(record) == 3
            and type(record[2]) is str
            and record[2].isascii(),
            "missing worker status",
        )
        claim, response, monitor = record
        clock = series.verify(
            job, session, claim, response, monitor.encode("ascii"), clock, workers
        )
        chain = sha(encode([chain, claim, response]))
        elapsed += response["step"]["elapsed_ns"]
    return clock, chain, elapsed


def replay(raw, session, plans, costs, numerics, reference):
    floor = check_link(raw, session, plans, costs, numerics, reference)
    orders = get(raw, "routing639")["policy"]["order"]
    same(get(raw, "session640"), session)
    coverage = get(raw, "bound591")["records"]
    need(len(plans) == len(costs) == len(coverage) == 159, "incomplete layers")
    workers = set()
    clock = floor
    chain = session["seed"]
    total = Counter()
    amounts = Counter()
    scope = []
    commitments = {}
    for i, (jobs, bill, rec) in enumerate(zip(plans, costs, coverage, strict=True)):
        name = f"rows641-{i:03}.z"
        material = chunk(raw, name)
        commitments[name] = sha(raw[name])
        clock, chain, duration = replay_layer(
            jobs, material, session, workers, clock, chain
        )
        expected = reference[i % 3]["inputs"][i // 3]
        words = sum(v["words"] for v in jobs)
        need(
            words == 8192 * expected["n"] == 1024 * rec["assigned"], "wrong word count"
        )
        part = dict(
            index=i,
            assignments=rec["assigned"],
            words=words,
            response=expected["output"],
            work=orders[i],
            timing_scope="isolated_cpu_worker",
            price=sha(encode(bill)),
            commands=len(jobs),
            chain=chain,
            elapsed_ns=duration,
            end=clock,
            **direct.SHADOW,
        )
        same(get(raw, f"covered640-{i:03}"), part)
        scope.append(sha(encode(part)))
        total.update(
            {
                "words": words,
                "elapsed_ns": duration,
                "commands": len(jobs),
                "assignments": rec["assigned"],
            }
        )
        for plan in jobs:
            amounts[plan["kind"]] += 1
            amounts["idle_only"] += int(plan["words"] == 0)
            amounts["ctas"] += plan["ctas"]
    complete = get(raw, "complete640")
    need(
        type(complete["end"]) is int
        and clock < complete["end"]
        and total["commands"] == len(workers) == 4188
        and total["words"] == 87220224
        and total["assignments"] == 85176
        and amounts["ctas"] == 410808
        and all(
            amounts[k] == v
            for k, v in get(raw, "forecast639")["inventory"]["images"].items()
        ),
        "incomplete proof",
    )
    same(
        complete,
        dict(
            start=session["start"],
            end=complete["end"],
            result=chain,
            session=sha(encode(session)),
            inputs=sha(encode(plans)),
            layers=159,
            workers=4188,
            **direct.SHADOW,
        ),
    )
    return dict(
        layers=159,
        workers=len(workers),
        receipts=sha(encode(commitments)),
        responses=sha(encode(scope)),
        chain=chain,
        wall_ns=complete["end"] - session["start"],
        worker_ns=total["elapsed_ns"],
        assignments=total["assignments"],
        words=total["words"],
        assignment_mix=dict(amounts),
        timing_scope="isolated_cpu_worker",
        **direct.SHADOW,
    )
