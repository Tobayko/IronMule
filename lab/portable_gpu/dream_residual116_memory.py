"""Preserve an unsuccessful search policy and the scope of its offline diagnosis."""

from ironmule._experience_store import encode, sha

from . import dream_factor115_memory as prior
from . import dream_factor115_replay as learning
from . import dream_residual116 as spans
from .dream_match import need

p = prior.p
PARENT = "afcbd99efcaaaed77d0c55b50a04d034e5a7c1aa35e2e40d2b27558f7ab674c6"
PINS = prior.PINS | {
    "lesson115.json": "ab86b432f8569ae9345df301e033c17d1d05e98e49666dd847300a33451c5ed7",
    "ranking115.json": "36e58b6afdd931d2db57ed82820e682e632959352e75682eb18dc29a6e6dda2b",
    "residual116.json": "4f2be22e9b80428f68500c976b4c8c5a0f77626cd2a098abb04419e55b283c25",
}


def read(folder):
    return {
        k: prior.source.pinned(folder / k, digest, 8 << 20)
        for k, digest in PINS.items()
    }


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS, "unbound study")
    d = prior.reconcile({k: raw[k] for k in prior.PINS})
    old = prior.diagnose(d)
    need(
        sha(encode(old)) == PARENT
        and encode(old) + b"\n" == raw["lesson115.json"]
        and old["next"] == "pause",
        "missing veto",
    )
    replay = learning.replay(d["timed115"], d["stock115"])
    residual = spans.explain(d["timed115"]["records"], d["summary115"])
    need(
        encode(replay) + b"\n" == raw["ranking115.json"]
        and encode(residual) + b"\n" == raw["residual116.json"],
        "changed analysis",
    )
    return {**d, "lesson115": old, "ranking115": replay, "residual116": residual}


def diagnose(d):
    replay = d["ranking115"]
    margins = replay["summary"]
    rows = d["residual116"]["rows"]
    not_enough = [r for r in rows if r["insufficient_even_if_free"]]
    need(not_enough, "no residual")
    candidates = (
        "before_expert",
        "between_experts",
        "until_head",
        "after_head",
        "delivery",
        "launch",
    )
    # Require growth against both controls. Never add times from distinct arms.
    evidence = {}
    for key in candidates:
        consensus = [min(d[key] for d in row["deltas_ns"]) for row in not_enough]
        evidence[key] = {
            "pairs_above_both": sum(t > 0 for t in consensus),
            "largest_excess_ns": max(0, max(consensus)),
        }
    issue = max(
        candidates,
        key=lambda k: (
            evidence[k]["pairs_above_both"],
            evidence[k]["largest_excess_ns"],
        ),
    )
    weak = all(
        m["ridge"]["mean_regret"] >= m["random"]["mean_regret"]
        for m in margins.values()
    )
    return {
        "prior": PARENT,
        "identity": d["lesson115"]["identity"],
        "trial": learning.SOURCE,
        "forecast_plan": PINS["forecast-plan.md"],
        "prediction_mse": replay["mse"],
        "performance": margins,
        "ranking_rejected": weak,
        "policy": "length_only_kernel_ridge",
        "target_insufficient": {
            m: sum(r["mask"] == m for r in not_enough) for m in spans.gate.ARMS
        },
        "grouped_evidence": evidence,
        "unresolved_interval": issue if evidence[issue]["pairs_above_both"] else None,
        "observed_scope": "six_cpu_pairs_post_hoc",
        "level": "observation",
        "cause_confirmed": False,
        "service_transfer": None,
        "measurement_qualified": False,
        "next": "pause",
        "usd": 0,
        "advisory_only": True,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    data = reconcile(raw)
    summary = diagnose(data)
    scope = p.scope(
        "residual116_memory",
        "residual116",
        "factor115_memory",
        "factor115_replay",
        "factor115_check",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "factor115_lesson")
        proof = p.plan.record(db, "factor115_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS,
            "missing previous study",
        )
        tip = parent
        for key in ("residual116_evidence", "residual116_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "residual116_evidence",
            scope,
            {"pins": PINS, **p.plan.DENY},
            links,
            {k: v for k, v in raw.items() if k not in prior.PINS},
        )
        p.plan.save(db, "residual116_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["timed115.json"]
        and encode(identity)
        == encode(prior.source.PARSE(read(folder)["timed115.json"])["identity"]),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["unresolved_interval"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
