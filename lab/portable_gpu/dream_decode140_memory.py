"""Record the allocator intervention separately from the V77 observational evidence."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_coverage136_memory as prior
from . import dream_decode139 as check
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "870348233bd07f949e75cfc6d413920114beb435ff901a03a7f5bfe62d5251a5"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    "reference.json": prior.INPUTS["reference.json"],
    "inventory134.json": prior.INPUTS["inventory134.json"],
    "decode138.json": check.TRACE,
}
PINS = {
    "pre137.md": "a742612ba764d08bc21784c9f869e8f01c28bebb9b210086e9fce9cd4b8cce3d",
    "backlog137.md": "dd96ae122c1953e8ff9faca72d1af359975e81d0e2405ff1341a03fbb4e3a81b",
    "lesson136.json": "05875c8e10a0b48c18a0554f376fe4b00028dae2bf9884784707e82d8f8de878",
    "native137.py": "fee1e1506d38afbc5067a24a05460df0d2a3e40afef923be7129d4463556e343",
    "provenance137.py": "2fadd6105a7e20fabf966437d955a512a7c85870f251aeceecfc4b60c9db5cb9",
    "origins137.json": "44a90a7d9c532a349f1e2813e5f8d9a80fc939a20c14069b65ee8ca08c533fa5",
    "starts137.bin": "c971538fdc7f8aa032da16cab64e9c46bd60896591c6268666a2be40441e6691",
    "native137.json": "931d1c5fc0be7bdeac99056059891ae39c5d83983e8ec53da854c1f3cb7fa111",
    "exposure138.json": "a795f51565dae37ccb3e591533591540db30b77ecd4530f9f776f927968492a0",
    "simulation139.json": "1c70aa51ac5adad221174f5dfa267e5ae2a8ea99925a9c535ee305766288b6ce",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson136.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    native = source.PARSE(raw["native137.json"])
    origin = source.PARSE(raw["origins137.json"])
    table = check.decode.masks(raw["starts137.bin"])
    need(
        table["digest"] == native["result"]
        and table["changed"] == 65399
        and native["source"]
        == sha(Path(__file__).with_name("dream_split137.cpp").read_bytes())
        and not native["device"]
        and not native["model"]
        and origin["sources"]["lab/portable_gpu/kernel_profile.py"]
        == check.decode.SOURCE,
        "different native source",
    )
    archive = source.PARSE(raw["decode138.json"])
    span = source.PARSE(raw["exposure138.json"])
    sim = source.PARSE(raw["simulation139.json"])
    total = check.cost.aggregate(archive["rows"])
    split = check.cost.aggregate([r for r in archive["rows"] if len(r["widths"]) > 1])
    need(
        archive["archive"] == parent["profile"] == check.cov.PROFILE
        and total == archive["all"]
        and split == archive["fragmented"]
        and total["markers"] == 76
        and total["segments"] == 116
        and total["kernels"] == 199603
        and split["markers"] == 16
        and total["span_ns"] == span["decode_ns"]
        and total["between_ns"] == span["boundary_gaps_ns"]
        and not archive["slot_ids_recorded"]
        and not archive["device_cause_confirmed"]
        and span["ttft_gain"] is span["throughput_gain"] is None,
        "different coverage",
    )
    need(
        sim["basis"] == check.TRACE
        and sim["kind"] == "simulation"
        and sim["next"] == "pause"
        and not sim["event_loss_excluded"]
        and not sim["device_execution"]
        and sim["training_labels"] == 0
        and sim["valid_passes"] == sim["prior_compact_passes_with_omission"] == 6
        and sim["loss_refused"] == list(range(6))
        and len({v["seal"] for v in sim["proofs"]}) == 6
        and all(
            r["checked_decode_events"] == 22325
            and r["matched_archived_order"]
            and not r["physical_slots_observed"]
            for r in sim["proofs"]
        ),
        "unverified simulation",
    )
    return table, archive, span, sim


def diagnose(reports):
    table, archive, span, sim = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation139.json"],
        "hypothesis": "gaps_between_live_ids_can_split_one_decode_call",
        "allocator": {
            "level": "intervention",
            "change": "sequential_argument_only",
            "domain": "isolated_cpu_single_row_per_id_no_model",
            **table,
        },
        "archive": {
            "level": "repeated_observation",
            "model": check.cov.routes.paired_watch.MODEL_SHA256,
            "device": "RTX A6000",
            "profile": check.cov.PROFILE,
            "all": archive["all"],
            "fragmented": archive["fragmented"],
            "cross_seed": archive["seven"],
            "time_scope": span,
            "physical_slot_ids_recorded": False,
            "prospective_prediction": False,
        },
        "alternative_explanations": [
            "different_request_progress",
            "device_clocks",
            "profiler_loss",
            "other_dispatch",
        ],
        "counterexperiment": "independently_capture_slot_ids_and_output_boundaries_under_fresh_controls",
        "simulation": sim,
        "level": "observation",
        "training_labels": 0,
        "device_execution": False,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "independent_slot_and_loss_receipts_and_new_funded_authorized_device_capture",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "coverage136_memory",
        "decode137",
        "cost138",
        "decode139",
        "sim139",
        "decode140_memory",
        "bias131",
        "coverage134",
        "sim135",
        "reap115",
        "inner105_sandbox",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "coverage136_lesson")
        proof = p.plan.record(db, "coverage136_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(
                db.read_artifact(proof["id"], k) == raw[k]
                for k in ("reference.json", "inventory134.json")
            ),
            "missing previous study",
        )
        tip = parent
        for key in ("decode140_evidence", "decode140_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "decode140_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "decode140_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation139.json"] and encode(identity) == encode(INPUTS),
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
