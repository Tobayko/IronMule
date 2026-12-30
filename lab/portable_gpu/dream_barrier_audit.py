"""One fixed-admission experiment. Worker delivery cannot substitute for HTTP."""

from ironmule._experience_store import encode, sha

from . import dream_barrier_replay as play

evidence = play.evidence
p, need, setup = play.p, play.need, play.setup
stream = evidence.review.streams
ordered = stream.original.ordered
PIN = "4f2c2b441d925c5c0d2fcd8f3205901c152543163926ebf560e2b856c58899b2"
FIELDS = {
    "arm",
    "arrival",
    "batches",
    "calls",
    "counts",
    "elapsed",
    "full",
    "jobs",
    "kinds",
    "polls",
    "route",
    "signal",
    "takes",
    "text",
}


def clocks(w, ids):
    calls = w["calls"]
    stream.original.verify_counts(w, ids)
    stream.route(w, ids)
    if w["full"]:
        need(
            encode([[b, h, m, t] for b, _, _, h, m, t in calls]) == encode(w["route"]),
            "trace signature",
        )
    prev = 1
    for _, step, a, b in w["polls"]:
        if w["full"]:
            need(
                ordered(
                    max(prev, calls[step - 1][2] if step else 1),
                    a,
                    b,
                    calls[step][1] if step < len(calls) else w["elapsed"],
                ),
                "poll chronology",
            )
            prev = b
        else:
            need(a is b is None, "control poll clock")


def metrics(w, source, ids, arm):
    need(
        set(w) == FIELDS
        and w["arm"] == arm
        and w["full"] is (arm == "F")
        and ordered(w["signal"], w["elapsed"])
        and w["text"].keys() == w["jobs"].keys() == ids.keys(),
        "wrong replay role",
    )
    play.matched(w, source)
    clocks(w, ids)
    jobs = {}
    tokens = 0
    for k, j in w["jobs"].items():
        stream.original.proof._job(j, w["elapsed"])
        frames = j["worker"]
        text = w["text"][k]
        need(
            set(j) == stream.original.JOB - {"id", "queued", "submitted"}
            and j["digest"] == sha(encode(ids[k]))
            and ordered(j["dispatch"], j["admit"], j["first"])
            and ordered(*(x[0] for x in frames), j["terminal"], w["elapsed"])
            and all(
                len(f) == 2 and ordered(t, f[0])
                for t, f in zip(j["ticks"], frames, strict=True)
            ),
            "worker chronology",
        )
        # These enrolled tasks emit one visible digit per non-EOS token.
        need(text == [*source["clients"][k]["answer"], ""], "worker text frames")
        jobs[k] = {"first": frames[0][0], "end": j["terminal"]}
        tokens += len(frames) - 1
    end = max(r["end"] for r in jobs.values())
    return {
        "jobs": jobs,
        "latest_first": max(r["first"] for r in jobs.values()),
        "latest_end": end,
        "tokens": tokens,
        "tps": tokens * 1e9 / end,
    }


def delta(a, b):
    changes = {
        k: {m: r[m] - b["jobs"][k][m] for m in ("first", "end")}
        for k, r in a["jobs"].items()
    }
    worse = {m: sum(r[m] > 0 for r in changes.values()) for m in ("first", "end")}
    return {
        "jobs_ns": changes,
        "slower": worse,
        "delta": {m: a[m] - b[m] for m in ("latest_first", "latest_end", "tps")},
        "no_loss": not any(worse.values()) and a["tps"] >= b["tps"],
    }


def assess(replay, http, serial, *, archived=False):
    fixed = play.mandate(http)
    if archived:
        from . import epyc_parent

        need(sha(encode(replay) + b"\n") == PIN, "changed replay")
        fixed["scope"] = epyc_parent.scope(fixed["scope"])
    need(
        encode({k: v for k, v in replay.items() if k != "waves"})
        == encode({"scope": sha(encode(fixed)), **p.plan.DENY})
        and len(replay["waves"]) == 16,
        "wrong mandate or arm count",
    )
    rows = []
    for i, (source, order) in enumerate(
        zip(play.sources(http), fixed["arms"], strict=True)
    ):
        ids = {k: serial["ids"][k] for k in source["arrival"]}
        results = {
            arm: metrics(w, source, ids, arm)
            for arm, w in zip(order, replay["waves"][4 * i : 4 * i + 4], strict=True)
        }
        pairs = {
            a + b: delta(results[a], results[b])
            for a, b in ("AX", "CA", "CX", "FA", "FX", "FC")
        }
        rows.append(
            {
                "panel": source["panel"],
                "lead": source["lead"],
                "order": order,
                "matched": sha(encode(stream.signature(source))),
                "before_call_one": sum(v == 0 for v in source["takes"].values()),
                "arms": results,
                "contrasts": pairs,
            }
        )
    return {
        "rows": rows,
        "answers": sum(len(r["arms"][arm]["jobs"]) for r in rows for arm in "AXCF"),
        "calls": sum(len(w["route"]) for w in replay["waves"]),
        "source": sha(encode(replay)),
        "no_loss_cells": {
            arm: sum(
                all(r["contrasts"][arm + b]["no_loss"] for b in "AX") for r in rows
            )
            for arm in "CF"
        },
        "observer_neutrality_proven": False,
        "service_change": False,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = {
        k: evidence.pinned(folder, k, v)
        for k, v in (("worker.json", PIN), ("replay-plan.md", play.PLAN))
    }
    serial = evidence.training_history._json(
        evidence.pinned(folder, "serial.json", evidence.collect.SERIAL)
    )
    deps, http = evidence.remember(store, folder, restore=restore)
    fixed = play.mandate(http)
    result = assess(evidence.training_history._json(blobs["worker.json"]), http, serial)
    code = p.scope(
        "barrier_audit",
        "barrier_replay",
        "barrier_review",
        "ready_review",
        "ready_calls",
        "stream_review",
    )
    with p.locked(store) as db:
        need(
            restore is True or p.plan.record(db, "barrier_replay_claim"),
            "no worker authorization",
        )
        claim = p.plan.save(db, "barrier_replay_claim", fixed["scope"], fixed, deps)
        digest = sha(encode(result))
        proof = p.plan.save(
            db,
            "barrier_replay_evidence",
            code,
            {"pin": PIN, "result": digest, **p.plan.DENY},
            [claim, *deps],
            {**blobs, "contrasts.json": encode(result) + b"\n"},
        )
        branch = {
            "retire": True,
            "selection_prior": None,
            "diagnostic": digest,
            "no_observer_discount": True,
            "keep_dispatch_checks": list(evidence.dispatch.trace.CHANNELS),
            "http_match": False,
            "worker_groups": len(result["rows"]),
            "next": "separate_prefill_from_remaining_decode_before_search",
            **p.plan.DENY,
        }
        p.plan.save(db, "barrier_branch", code, branch, [proof, deps[0], claim])
    return result, branch
