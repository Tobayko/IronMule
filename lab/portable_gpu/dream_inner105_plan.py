"""Consume V104's paired-work proposal once. No lease, controller or adoption."""

from ironmule._experience_store import encode, sha

from . import dream_inner105_profile as profile
from . import dream_order104_memory as parent
from .dream_match import need

p = parent.p
PARENT = "b80199732adaff391c1f02170e22174ae8edc8ae19105ba1a5dfa2b9ddddc2ee"


def origin(db):
    last = p.plan.record(db, "order104_lesson")
    need(
        last
        and sha(encode(last["payload"])) == PARENT
        and last["payload"]["retire"]
        and last["payload"]["proposed_counterexperiment"]["next"]
        == "profile_paired_prefill_work"
        and not any(last["payload"][k] for k in p.plan.DENY),
        "missing veto",
    )
    return last["id"]


def plan(fixture, build, protocol):
    scope = p.scope(
        "inner105_profile",
        "inner105_sandbox",
        "inner105_run",
        "inner105_plan",
        "native_cpu",
        "order104_memory",
        "order104_worker",
        "order104_panel",
        "route_trace",
        "route_data",
    )
    return {
        "scope": scope,
        "fixture": sha(encode(fixture)),
        "profile_binary": build,
        "prior": PARENT,
        "protocol": sha(protocol),
        "seeds": list(profile.SEEDS),
        "slots": profile.TARGET,
        "fixed_order": "A",
        "fresh_inputs": True,
        "profile_only": True,
        "max_proposals": 1,
        "hypothesis": "one recurrent matrix operation dominates the paired prefill",
        "expected_gain": None,
        **p.plan.DENY,
    }


def register(store, folder, fixture, build, protocol):
    reader = parent.PARSE((folder / "reader.json").read_bytes())
    tip = parent.next_probe(store, folder, reader, parent.PINS["rows.json"])
    need(
        tip["observe"] == "profile_paired_prefill_work" and tip["stop_repetition"],
        "unresolved parent",
    )
    expected = {
        **reader,
        "native": {**reader["native"], "libggml-cpu": build["binary"]},
    }
    need(encode(fixture["identity"]) == encode(expected), "changed scope")
    old = {x["prompt"] for x in parent.PARSE((folder / "inputs.json").read_bytes())}
    digests = {x["prompt"] for jobs in fixture["jobs"] for x in jobs}
    need(len(digests) == 48 and not digests.intersection(old), "reused prompts")
    fixed = plan(fixture, build, protocol)
    with p.locked(store) as db:
        last = origin(db)
        need(list(db.entries())[-1]["id"] == last, "stale diagnosis")
        p.claim(db, "inner105_claim", fixed["scope"], fixed, [last])
    return fixed
