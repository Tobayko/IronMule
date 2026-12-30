"""Separate synthetic capture faults and offline linkage from A6000 performance."""

from ironmule._experience_store import encode, sha

from . import dream_backend132_memory as prior
from . import dream_coverage134 as cov
from . import dream_loader133 as loader
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "dedba3d6fa7e9294d3c3e4e289c8d8e2402cfc87c4bae0b9ead7459789712d0a"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    "reference.json": cov.routes.REFERENCE,
    "load130.json": prior.PINS["load130.json"],
    "inventory134.json": cov.CATALOG,
}
PINS = {
    "pre133.md": "47927fd1d1b21bd2f9571a43f65107b0bf0c350c660eee36b7f94f4b90d17137",
    "backlog133.md": "3071780daf5e8a4e0d0f61a35f0184990d60b4af5e5a8c4ad9ee81f2bf3dd757",
    "lesson132.json": "ee1476d079df90557a42a0805ef6296eee448a78aaee34960754fd2fea7cd1bb",
    "loader133.json": "7374433073e821fc9d4842f887da406a521f7e2855bdbfbd03134aad287362d5",
    "simulation135.json": "55c208554fedf4a799270da9995251bed8397aeb67ded1369d99af16f316b205",
    "fault135.json": "a42f5245b211af35dfcc1a0392828ad100801337161908d58493a443faea21ae",
    "outcomes135.md": "d545b772ba8a7024e87243c2ec1f8316f1ab80f5fc6d270a3ef21e9cabf599aa",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson132.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    abi = source.PARSE(raw["loader133.json"])
    need(
        abi["images"] == loader.PINS
        and abi["exports"] == loader.EXPORTS
        and abi["jump_slots"] == loader.SLOTS
        and abi["reader"] == loader.READER
        and abi["worker"] == sha(loader.program())
        and encode(abi["observed"]) == encode(loader.expected())
        and abi["images"][loader.CUDA]
        == parent["offline_backend"]
        == source.PARSE(raw["load130.json"])["backend"]
        and abi["driver_stub"]
        and not any(
            abi[k] for k in ("device_execution", "registry_invoked", "model_started")
        ),
        "unverified consumers",
    )
    catalog = source.PARSE(raw["inventory134.json"])
    sim = source.PARSE(raw["simulation135.json"])
    fault = source.PARSE(raw["fault135.json"])
    need(
        catalog["profile"] == cov.PROFILE
        and catalog["reference"] == cov.routes.REFERENCE
        and len(catalog["cross_seed"]) == 10
        and catalog["single_seed"] == ["60/2"]
        and catalog["cross_seed_markers"] == 73
        and catalog["prompts"] == 76
        and catalog["kernels"] == 169796
        and not catalog["decode_inferred"]
        and sim["kind"] == "simulation"
        and sim["protocol"] == cov.bias.protocol()
        and sim["archive"] == cov.PROFILE
        and sim["catalog"] == cov.CATALOG
        and sim["clock_consistent"]
        and sim["waves"] == 12
        and sim["passes"] == 72
        and sim["comparisons"] == 304
        and sim["prompt_signatures_checked"] == 6 * catalog["kernels"]
        and sim["synthetic_copy_delay_ns"] == 5000000
        and sim["next"] == "pause"
        and not any(
            sim[k]
            for k in (
                "event_loss_excluded",
                "performance_evidence",
                "device_execution",
                "training_labels",
                "decode_sequence_verified",
            )
        ),
        "unverified coverage",
    )
    need(
        fault["kind"] == "simulation"
        and fault["case"] == "44021-mixed16"
        and fault["rows"] == 110
        and fault["new_refusals"] == list(range(6))
        and fault["ordinary_launch_and_kernel"]
        and fault["old_comparison_completed"]
        and fault["orphan_detected"]
        and fault["clock_shift_detected_ns"] == 1
        and not fault["actual_device_loss_known"]
        and not fault["timing_gain_claimed"],
        "unverified ablation",
    )
    return abi, catalog, sim, fault


def diagnose(reports):
    abi, catalog, sim, fault = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation135.json"],
        "hypothesis": "a_shared_profiler_omission_could_distort_cost_assignment",
        "alternative_explanations": [
            "different_build",
            "legitimate_kernel_dispatch",
            "clock_drift",
        ],
        "offline_loader": abi["observed"],
        "profile": cov.PROFILE,
        "cross_seed_markers": catalog["cross_seed_markers"],
        "single_seed": catalog["single_seed"],
        "synthetic_ablation": fault,
        "synthetic_coverage": sim,
        "level": "hypothesis",
        "device_execution": False,
        "training_labels": 0,
        "forecast_rejected": True,
        "measurement_qualified": False,
        "cause_confirmed": False,
        "max_proposals": 0,
        "advisory_only": True,
        "next": "pause",
        "usd": 0,
        "required": "independent_loss_accounting_and_new_funded_authorized_device_capture",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "backend132_memory",
        "loader133",
        "coverage134",
        "sim135",
        "coverage136_memory",
        "bias131",
        "trace126",
        "reap115",
        "inner105_sandbox",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "backend132_lesson")
        proof = p.plan.record(db, "backend132_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(
                db.read_artifact(proof["id"], k) == raw[k]
                for k in ("reference.json", "load130.json")
            ),
            "missing previous study",
        )
        tip = parent
        for key in ("coverage136_evidence", "coverage136_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "coverage136_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "coverage136_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation135.json"] and encode(identity) == encode(INPUTS),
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
