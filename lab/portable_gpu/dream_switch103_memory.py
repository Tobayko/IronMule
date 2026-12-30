"""Bind the rejected context search, controls, ambiguity and finite follow-up."""

from pathlib import Path

from ironmule import order_control
from ironmule._experience_store import encode, sha

from . import dream_switch103_diagnosis as diagnosis
from . import dream_switch103_study as study
from .dream_match import need

p = study.p
PINS = {
    **study.PINS,
    "pricing.py": "11a267a29880f097e9b4d9be2b871db2b65f1fefc9ec1ef331b90f925eadd92f",
    "plan.json": "9424766b212c9ceef5eec865104e72eebcf950263b14da5ceeaab21c0804de4a",
    "assessment.json": "b4449326c7cd200543931b9fd0f2e0f6371c40fbae910194c57c4a396828cd84",
    "independent.json": "0ed872ba2edd6d9d5a789c072be223cb8f8adcd5e624ae2b4ea69dda32418b8a",
    "ranges.json": "717220beecf828e98a301da84b9543f67b11cec2ad33a1f8dac91b5ba4d3a029",
    "order.json": "57e668a0df32b09b703e97815725cee04766ed1e5778497a149ef157f7dcb3de",
}
PARSE = study.PARSE


def read(folder):
    return {k: study.inputs.u._pinned(folder / k, digest) for k, digest in PINS.items()}


def reconcile(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "unbound switch evidence")
    fixed = PARSE(blobs["plan.json"])
    result = study.assess(fixed, blobs)
    need(
        encode(result) + b"\n" == blobs["assessment.json"]
        and encode(result["events"]) + b"\n" == blobs["independent.json"],
        "different evaluation",
    )
    data = study.load(blobs)
    audit = diagnosis.range_audit(data["cards"], result["diagnosis"])
    need(encode(audit) + b"\n" == blobs["ranges.json"], "unmatched ranges")
    opinion = diagnosis.lesson(result, audit)
    by_order = order_control.inspect(
        [b for c in data["cards"] for b in c], *opinion["most_frequent_blocker"]
    )
    need(encode(by_order) + b"\n" == blobs["order.json"], "different chronology")
    return fixed, opinion, by_order


def diagnose(fixed, opinion, by_order):
    observations = by_order["ordered_pairs"]
    return {
        "source": PINS["waves.json"],
        "identity": sha(encode(fixed["reader"])),
        "prior": study.PARENT,
        "archive_source": PINS["previous.json"],
        "retire": True,
        "advisory_only": True,
        "causal_proof": False,
        "selection_prior": None,
        "regret_audit": opinion,
        "later_control_slower": sum(x["close_minus_open"] > 0 for x in observations),
        "later_median_slower": sum(
            x["median_revisit_minus_first"] > 0 for x in observations
        ),
        "proposed_counterexperiment": by_order["next_design"],
        "device_check": "fresh_arguments_balanced_order_and_service_gates_missing",
        "device_effect": None,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = read(folder)
    fixed, opinion, by_order = reconcile(blobs)
    need(encode(fixed) == encode(study.plan(folder)[0]), "changed training data")
    scope = p.scope("switch103_diagnosis", "switch103_memory", "switch103_study")
    f = Path(order_control.__file__)
    scope[str(f.relative_to(p.ROOT.parent.parent))] = sha(f.read_bytes())
    summary = diagnose(fixed, opinion, by_order)
    with p.locked(store) as db:
        links = study.deps(db)
        tip = links[0]
        for kind in ("claim", "evidence", "lesson"):
            item = p.plan.record(db, "switch103_" + kind)
            if item is None:
                need(kind != "claim" or restore is True, "study not registered")
                break
            tip = item["id"]
        need(list(db.entries())[-1]["id"] == tip, "stale evidence")
        cid = p.plan.save(db, "switch103_claim", fixed["scope"], fixed, links)
        evidence = p.plan.save(
            db,
            "switch103_evidence",
            scope,
            {"pins": PINS, "devices": 8, "waves": 4368, "new_runs": 0, **p.plan.DENY},
            [cid, *links],
            blobs,
        )
        p.plan.save(db, "switch103_lesson", scope, summary, [evidence, cid, *links])
    return summary


def next_probe(store, folder, identity, trial):
    with p.locked(store) as db:
        lesson, proof, claim = [
            p.plan.record(db, "switch103_" + k) for k in ("lesson", "evidence", "claim")
        ]
        need(
            lesson
            and proof
            and claim
            and list(db.entries())[-1]["id"] == lesson["id"]
            and lesson["dependencies"] == [proof["id"], claim["id"], *study.deps(db)],
            "stale or absent evidence",
        )
        source = lesson["payload"]
        need(
            trial == source["source"] and sha(encode(identity)) == source["identity"],
            "foreign trial or backend",
        )
    need(encode(remember(store, folder)) == encode(source), "changed decision")
    return {
        "avoid": trial,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "counterexperiment": source["proposed_counterexperiment"],
        "observe": source["regret_audit"]["next"],
        "unresolved": source["device_check"],
        **p.plan.DENY,
    }
