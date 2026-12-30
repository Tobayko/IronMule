"""Bind exact CPU row tests to applied schedules. No CUDA transfer or training."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_reuse176_memory as prior
from . import dream_row179 as study
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "5826b677de2fde8c0dd1b3a8e89134605934db0713df49023ed649522434f516"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k]
    for k in (
        "device173.json",
        "bounds174.json",
        "simulation175.json",
        "reference.json",
    )
}
PINS = {
    "pre177.md": "412ac4070fa432a4809e4f5168931009002dc4f77bf7f300d0fd5ac22c77866e",
    "lesson176.json": "320de5e70941082dbfb07e016945e0e8c818ba317b81a59868f61c11e840470a",
    "scheduler142.json": "ac45d2026872cdaa901ff20de31ee04b6a3ac5225311dc5f0ebf5f8031f049c7",
    "splits142.bin": "209825390451143991350162ea8525a843854f3efa21aedc79659683569513ae",
    "cells145.bin": "208e3f076ecbc408066f80bbcb4a3f2998797ebf6eaa4e5c5169a0bc2658f8bb",
    "origin179.json": "d0b6624d145d5d34ff8c709b1e0165f86b772b5e1b6c7edc25123c798080bc77",
    "schedule177.bin": "3aad3f5c4a69c677a80491b6e3bee4944ecdf9e45c47acb318cab3a27349ecad",
    "native177.json": "41225ba48a93df69ebe5db9e32a31bc097f8c9f70070a5f5573e2213e913d78f",
    "graph177.bin": "03781afa4cdc83fbf7521fae40f1e977d5314688d60823aac5aa0ccc2464c39f",
    "changes177.bin": "3b19a9bfa9aafb2645ff1ab04ab2ad1954ce1da4ffbc042238f5ed09c5bc0920",
    "audit179.json": "3080be90789f9a9a827c4df10bee4419c388da3513a856dba35e012ef2f000c5",
}
OTHER = {
    "lab/portable_gpu/dream_row177.cpp": "ad295fa45ce0be0bab640ed68e9af234e32d50d0cd206c19138ecfbdc5aba787",
    "tests/engine/test_dream_row177.py": "c1c16462fa4c4fd11eef78db22349450239977bad883930f75cebdf6455fa0a7",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson176")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "verify_backend_row_permutation_before_request_level_device_attribution"
        and not any(parent[k] for k in p.plan.DENY),
        "stale observation",
    )
    native = parse("native177")
    groups = study.plan.segments({k: raw[k] for k in study.plan.INPUTS})
    plain, altered = raw["graph177.bin"], raw["changes177.bin"]
    menu = study.plan.schedule(groups)
    need(menu == raw["schedule177.bin"], "changed schedule")
    study.trace.verify_build(native, menu, plain, altered)
    report = study.audit(groups, plain, altered)
    need(encode(report) == encode(parse("audit179")), "changed identity audit")
    return parent, native, report


def diagnose(reports):
    parent, native, report = reports
    results = study.lessons(report)
    need(
        all(v["detected"] == 12 for v in results.values())
        and sum(v["coherent"] for v in results.values()) == 36,
        "incomplete recovery",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["native177.json"],
        "level": "isolated_real_cpu_ggml_synthetic_fp32_row_tags",
        "hypothesis": "matching_expert_counts_and_gate_routes_certify_downstream_row_identity",
        "observation": "down_only_swap_changes_results_with_identical_topk_and_both_first_projections",
        "scope": {
            "source": PINS["origin179.json"],
            "trace": PINS["schedule177.bin"],
            "libs": native["libs"],
            "row_graph": native["source"],
        },
        "process_ns": {
            "compile": native["built"]["ns"],
            "link": native["linked"]["ns"],
            "sandbox": native["elapsed_ns"],
        },
        "clean": report["clean"],
        "interventions": results,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_downstream_rows_from_gate_alone"],
        "unresolved": [
            "attention_state_and_residuals",
            "device_row_order",
            "live_route_replacement",
            "down_mapper_provenance",
            "performance",
        ],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "bind_both_mapper_inputs_and_down_scatter_before_device_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "reuse176_memory",
        "row177",
        "row177_build",
        "row178",
        "row179",
        "row180_memory",
        "reuse173",
        "reuse174",
        "shape121",
        "slots141",
        "host142",
        "cache145",
        "cache148_memory",
        "stream169",
        "ggml161_build",
        "ggml161",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "reuse176_lesson")
        proof = p.plan.record(db, "reuse176_evidence")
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
        for key in ("row180_evidence", "row180_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "row180_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "row180_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["native177.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
