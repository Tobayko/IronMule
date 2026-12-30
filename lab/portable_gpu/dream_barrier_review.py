"""Rebind all 256 requests to the native engine, stream and serial controls."""

from itertools import pairwise
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_barrier_collect as collect
from . import dream_stream_review as streams
from . import dream_stream_score as intervals

model = collect.learning
p, need, setup = collect.p, collect.need, collect.setup


def wave(w, spec, serial, seen):
    panel, lead, arm = spec
    tasks = setup.tasks(panel)
    ids = {t.key: serial["ids"][t.key] for t in tasks}
    need(
        set(w) == (streams.FIELDS - {"seed", "case"}) | {"panel"}
        and encode([w["panel"], w["lead"], w["arm"]]) == encode(list(spec))
        and w["full"] is (arm == "F")
        and streams.natural(w["batches"])
        and 1 <= w["batches"] <= 16
        and streams.original.ordered(w["signal"], w["elapsed"], 65_000_000_000),
        "wave header",
    )
    jobs, clients = w["jobs"], w["clients"]
    need(
        all(w[k].keys() == ids.keys() for k in ("jobs", "clients", "takes", "kinds"))
        and sorted(w["arrival"]) == sorted(ids)
        and all(
            jobs[x]["queued"] <= jobs[y]["queued"] for x, y in pairwise(w["arrival"])
        ),
        "arrival",
    )
    initial = set(list(ids)[:lead])
    need(
        set(w["arrival"][:lead]) == initial
        and all(
            clients[k]["sent"]
            >= max(w["signal"], max(jobs[t]["queued"] for t in initial))
            for k in ids
            if k not in initial
        ),
        "unproven stagger",
    )
    for k, tokens in ids.items():
        streams.original.identity(k, tokens, jobs[k], clients[k], w["elapsed"], seen)
    need(collect.correct(w, tasks, serial["reference"]), "serial mismatch")
    stats = streams.original.verify_counts(w, ids)
    first = streams.route(w, ids)
    streams.timing(w, first)
    checkpoint = max(j["first"] for j in jobs.values())
    last = max(c["done"] for c in clients.values())
    result = {
        "arm": arm,
        "transcript": sha(encode(streams.signature(w))),
        "batches": w["batches"],
        "calls": len(w["route"]),
        "tokens": sum(c["tokens"] for c in clients.values()),
        "paired": w["counts"]["calls"],
        "last_engine_first_ns": checkpoint,
        "last_visible_ns": max(c["first"] for c in clients.values()),
        "last_done_ns": last,
        "live_at_checkpoint": sum(c["done"] > checkpoint for c in clients.values()),
        "joins": sum(k == "join" for k in w["kinds"].values()),
    }
    if w["full"]:
        calls = w["calls"]
        barrier = max(calls[n][2] for n in first.values())
        need(0 < barrier <= checkpoint <= result["last_visible_ns"], "checkpoint order")
        detail = {k: intervals.detail(w, k) for k in ids}
        # Count a native call only once per wave, even for joint execution.
        fresh = set(first.values())
        waited = {}
        for width in (26, 55):
            selected = [d for d in detail.values() if d["prompt"] == width]
            waited[str(width)] = median(d["admitted_peer_ns"] for d in selected)
        result["trace"] = {
            "last_prompt_return_ns": barrier,
            "return_to_pick_ns": checkpoint - barrier,
            "finished_at_return": sum(c["done"] <= barrier for c in clients.values()),
            "visible_at_return": sum(c["first"] <= barrier for c in clients.values()),
            "native_after_return_ns": sum(
                b - a for _, a, b, *_ in calls if a >= barrier
            ),
            "calls_with_fresh": len(fresh),
            "native_ns": stats["native_ns"],
            "median_admitted_peer_ns": waited,
            "jobs": detail,
        }
    return result


def compare(block, spec, serial, seen):
    arms = model.index(block, spec)
    panel, lead, order = spec
    results = {k: wave(arms[k], (panel, lead, k), serial, seen) for k in order}
    matches = len({r["transcript"] for r in results.values()}) == 1
    overhead = None
    if matches:
        overhead = {
            k: {
                m: [results[k][m] - results[ref][m] for ref in "AX"]
                for m in ("last_visible_ns", "last_done_ns")
            }
            for k in "CF"
        }
    return {
        "panel": panel,
        "lead": lead,
        "roles": results,
        "matched": matches,
        "instrumentation_delta_ns": overhead,
    }


def assess(data, serial, *, archived=False):
    expected = collect.mandate()
    if archived:
        from . import epyc_parent

        need(sha(encode(serial) + b"\n") == collect.SERIAL, "changed serial capture")
        fixed = setup.fixed()
        fixed["scope"] = epyc_parent.scope(fixed["scope"])
        setup._validate(serial, fixed)
        expected["protocol"] = sha(encode(fixed))
        expected["scope"] = epyc_parent.scope(expected["scope"])
    else:
        setup.verify(serial)
    need(
        set(data) == {"blocks", "scope", "fit", *p.plan.DENY}
        and all(data[k] is False for k in p.plan.DENY)
        and data["scope"] == sha(encode(expected)),
        "service or source drift",
    )
    seen = set()
    results = [
        compare(block, spec, serial, seen)
        for block, spec in zip(data["blocks"], setup.SCHEDULE, strict=True)
    ]
    decision = model.review(data["blocks"], data["fit"])
    need(len(seen) == 256, "missing streams")
    trace = [b["roles"]["F"]["trace"] for b in results]
    return {
        "source": sha(encode(data)),
        "answers": len(seen),
        "blocks": results,
        "ids_through_eos": sum(
            a["tokens"] for b in results for a in b["roles"].values()
        ),
        "native_calls": sum(a["calls"] for b in results for a in b["roles"].values()),
        "matches": sum(b["matched"] for b in results),
        "ends_after_final_prefill": all(not t["finished_at_return"] for t in trace),
        "overhead_identified": False,
        "scores": decision,
        "causal_proof": False,
        "service_change": False,
        **p.plan.DENY,
    }
