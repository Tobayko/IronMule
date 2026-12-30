"""Store a synthetic scheduler replay separately from CPU allocator and GPU evidence."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_decode140_memory as prior
from . import dream_host142 as host
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "28a40314d2f88037b295a29b361498587bc01af202e2c226afcc6a4e3fbaae8d"
EXTERNAL = prior.EXTERNAL
INPUTS = dict(prior.INPUTS)
PINS = {
    "pre141.md": "5ca03141df54044a895fd5ff9b2336ab499a1300e541328703275ba025af664d",
    "backlog141.md": "14a63b58a460af9c8bbb4082099d5236a65450ab12fd0ef680874de4bec299d1",
    "lesson140.json": "2d7adfb530335a73533ec7913f74bb986702db77b8944c27f7c8b361fc66c47f",
    "native142.py": "5610ed3d333196a4603ceb045a5a19fc04bd2cb599515863d47d7582a647b749",
    "worker142.py": "7f749b1b64bf20aea348626a1ff15a94cf8daf14bd145911c5922a7247d39f09",
    "scheduler142.json": "ac45d2026872cdaa901ff20de31ee04b6a3ac5225311dc5f0ebf5f8031f049c7",
    "native142.json": "cf8069444d5ea1ebbb9a3d0aa592cf30a131a5de1aeafe42ab0110ba8af65891",
    "splits142.bin": "209825390451143991350162ea8525a843854f3efa21aedc79659683569513ae",
    "comparison142.json": "b50f0c3a0f99807c80a2915bbb464f15124c403fab0d7a47c99adb1ff8ca608d",
    "simulation143.json": "0e08b70f770de1b481faa3939361cf74d6bcbf2e68afad09f2363328e4b86e5e",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson140.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    native = source.PARSE(raw["native142.json"])
    archive = source.PARSE(raw["decode138.json"])
    data = source.PARSE(raw["scheduler142.json"])
    witness = host.audit(raw["reference.json"], archive, data, raw["splits142.bin"])
    need(
        witness == source.PARSE(raw["comparison142.json"])
        and native["result"] == witness["allocator"]
        and native["schedule"] == witness["schedule"]
        and not native["device"]
        and not native["model"]
        and native["source"]
        == sha(Path(__file__).with_name("dream_alloc142.cpp").read_bytes())
        and witness["reference_shapes"]["calls"] == 596
        and witness["other_shapes"]["calls"] == 108
        and witness["matched_archived_decode"] == 76
        and not witness["physical_kv_confirmed"]
        and archive["archive"]
        == parent["archive"]["profile"]
        == host.check.cov.PROFILE,
        "unexpected host replay",
    )
    sim = source.PARSE(raw["simulation143.json"])
    need(
        sim["basis"] == host.check.TRACE
        and sim["kind"] == "simulation"
        and sim["next"] == "pause"
        and sim["changed_id"] == [1, 0]
        and sim["widths"] == [1, 1, 1, 4]
        and sim["decode"] == 4
        and sim["artificial_tokens_and_clocks"]
        and sim["stopped_before_first_profile"]
        and sim["control_and_passes"] == sim["id_replaced_in_runs"] == 7
        and len(sim["host_receipts"])
        == len(set(sim["host_receipts"]))
        == sim["prior_receipts_with_wrong_id"]
        == 6
        and not sim["event_loss_excluded"]
        and not sim["performance_evidence"]
        and not sim["device_execution"]
        and not sim["physical_kv_confirmed"]
        and sim["training_labels"] == 0
        and sim["calls_per_run"] == 17,
        "incomplete simulation",
    )
    return witness, sim


def diagnose(reports):
    witness, sim = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation143.json"],
        "hypothesis": "consistent_widths_can_hide_an_incorrect_sequence_id",
        "allocator": witness,
        "simulation": sim,
        "level": "intervention_in_simulation_only",
        "counterexperiment": "replace_active_id_with_freed_id_in_control_and_all_six_simulated_passes",
        "unknown": ["physical_kv_assignment", "device_time_cause", "source_event_loss"],
        "training_labels": 0,
        "device_execution": False,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "independent_applied_kv_and_loss_witnesses_before_any_new_funded_authorized_device_capture",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "decode140_memory",
        "slots141",
        "host142",
        "capture143",
        "sim143",
        "slots144_memory",
        "device127",
        "bias131",
        "coverage134",
        "decode139",
        "sim139",
        "reap115",
        "inner105_sandbox",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "decode140_lesson")
        proof = p.plan.record(db, "decode140_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("slots144_evidence", "slots144_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "slots144_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "slots144_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation143.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
