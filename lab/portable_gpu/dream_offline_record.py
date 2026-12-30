"""Append a locally derived advisory study after verifying an immutable parent.

These links never import authorization, erase the original or set a serving
choice. The stage must compute the summary from a fully pinned replay first.
"""

from pathlib import Path

from ironmule._experience_store import encode, sha

from .archived_cost_proof import source_matches
from .dream_match import need


def pinned(study, folder):
    return {
        name: study.source.pinned(folder / name, digest)
        for name, digest in (study.PINS | study.INPUTS).items()
    }


def origin(study, raw):
    need(
        {k: sha(data) for k, data in raw.items()} == study.PINS | study.INPUTS,
        "unbound study",
    )
    need(
        all(
            source_matches(Path(__file__).parents[2], name, digest, raw)
            for name, digest in study.OTHER.items()
        ),
        "changed supporting code",
    )
    parent = study.source.PARSE(raw[study.PREDECESSOR])
    need(
        sha(encode(parent)) == study.PARENT
        and parent["trial"] == study.INPUTS[study.PRIOR_TRIAL]
        and parent["next"] == "pause"
        and not any(parent[k] for k in study.p.plan.DENY),
        "different predecessor",
    )
    return parent


def remember(study, store, folder):
    raw = pinned(study, folder)
    summary = study.diagnose(study.reconcile(raw))
    plan = study.p.plan
    need(
        summary["prior"] == study.PARENT
        and summary["identity"] == sha(encode(study.INPUTS))
        and summary["trial"] == study.PINS[study.TRIAL]
        and summary["advisory_only"] is True
        and summary["measurement_qualified"] is False
        and summary["next"] == "pause"
        and summary["max_proposals"] == 0
        and not any(summary[k] for k in plan.DENY),
        "unsafe offline record",
    )
    scope = study.p.scope(*study.MODULES)
    scope.update(study.OTHER)
    with study.p.locked(store) as db:
        parent = plan.record(db, study.FROM + "_lesson")
        proof = plan.record(db, study.FROM + "_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == study.PARENT
            and proof["payload"]["pins"] == study.prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in study.INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in (study.NAME + "_evidence", study.NAME + "_lesson"):
            tip = plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = plan.save(
            db,
            study.NAME + "_evidence",
            scope,
            {"pins": study.PINS, "inputs": study.INPUTS, **plan.DENY},
            links,
            raw,
        )
        plan.save(db, study.NAME + "_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(study, store, folder, identity, digest):
    need(
        digest == study.PINS[study.TRIAL] and encode(identity) == encode(study.INPUTS),
        "foreign experiment",
    )
    tip = remember(study, store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **study.p.plan.DENY,
    }
