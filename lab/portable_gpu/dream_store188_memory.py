"""Retain the post-routing writeback counterexample as a diagnostic only."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_capture128_memory as origin
from . import dream_dual184_memory as prior
from . import dream_store185 as code
from . import dream_store187 as study
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "a2338ae5152472906dceb1c724e8a7a50d856fbfddf64047d71be6493983383b"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k]
    for k in (
        "routes181.bin",
        "cuda181.json",
        "host182.json",
        "reference.json",
        "device173.json",
    )
}
PINS = {
    "pre185.md": "33a071ba72cd75c0e197cfa91be5e884b69cbc2760dbb6d80d023bd83a780321",
    "lesson184.json": "848caaffd35053e78796a1e2c43d784a8200bd3025234dcb4468873ffdb483e5",
    "steps125.json": "a129131e4d0a9fe945b3e6d680662cf8af499c7df7a4c205d2fb9f243c62cd81",
    "cuda125.json": "faecf9cdf720e466d7fadf4515a030853c191202a94977c1078fb70d33ef0350",
    "origin185.json": "2b27421b98ed25860f3133e557a6cd29c1fedb1b9496ae388a71b81c266c5394",
    "cuda185.json": "5af7a01b2f62825445c9861ff34331358cbe6f70aa6e49ad7e9d3a4b761a6f10",
    "before186.json": "f999d18e9daeb81b5f176b37c9f70f83a9eec8748ff3cbef2c51e09b2af69d37",
    "result186.bin": "0238674068e9c95e96f97c9518adec95ff29041e638ba5b483a06ed3bd3b681a",
    "host186.json": "b57513bc7f2ffdcc97bf85516573da6a5e4fa40228b82233ed4d46b32e9d8e1b",
    "audit187.json": "6fe87ea23e7cfb858d2486c97f112de2f489c707f2772e045edb774708f009c5",
    "build-error186.json": "d66a2ad86a63e7ebeccfffe389aef8e3d4aaf2834a33046b996a42e9fd9de3e0",
}
OTHER = {
    "lab/portable_gpu/dream_store185.cuh": "a9a9f5ff985b9a76b35d049c2337dfd68a822a69f1c9a076909ec71bfb239889",
    "lab/portable_gpu/dream_store185_host.cpp": "a8e8964fdeecc1261151c76a1dd724b4b26043bbb22e95361ca178e70a24d0cf",
    "tests/engine/test_dream_store185.py": "1c218f2c319f2567f4a89499ecb8afc6a63a5464d7072f253cacd01a7d1aa0ec",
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

    parent = parse("lesson184")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "check_independent_row_identity_and_actual_down_writeback_before_transfer"
        and not any(parent[k] for k in p.plan.DENY),
        "stale observation",
    )
    need(
        all(PINS[k] == origin.PINS[k] for k in ("steps125.json", "cuda125.json"))
        and parse("host182")["actual"] == study.design.WIRE
        and parse("cuda181")["artifacts"] == parent["scope"]["binary"]
        and all(
            parse("origin185")["files"]["ggml/src/ggml-cuda/" + k] == v
            for k, v in code.PINS.items()
        ),
        "unbound historical reference",
    )
    compiled = parse("cuda185")
    old = parse("cuda125")
    host = parse("host186")
    failure = parse("build-error186")
    need(
        failure["stage"] == "host_compile"
        and not failure["worker_executed"]
        and compiled["entries"] == sorted(code.ENTRIES)
        and compiled["header"] == code.PIN
        and compiled["headers"] == code.layout_lab.HEADERS
        and host["source"] == OTHER["lab/portable_gpu/dream_store185_host.cpp"]
        and compiled["commands"] == old["commands"] == sha(encode(parse("steps125")))
        and compiled["toolchain"] == old["toolchain"]
        and compiled["source"] == "standalone_store_probe"
        and compiled["children"] == [0]
        and not compiled["graph_enabled"]
        and set(compiled["artifacts"]) == {"unit.o", "mmq.sm_86.cubin"}
        and all(
            compiled["artifacts"][k] != v for k, v in parent["scope"]["binary"].items()
        )
        and not compiled["device_execution"]
        and not host["device_execution"]
        and len(host["stages"]) == 3
        and all(
            stage["children"] == [0]
            and stage["status"] == 0
            and stage["ns"] > 0
            and stage["stderr"] == sha(b"")
            for stage in host["stages"]
        )
        and "-fsanitize=undefined,bounds" in host["stages"][0]["cmd"]
        and host["sanitizers"] == ["undefined", "bounds"]
        and host["isolated"] is True,
        "unknown execution",
    )
    prediction = parse("before186")
    audit = study.inspect(raw["routes181.bin"], raw["result186.bin"])
    need(
        encode(audit) == encode(parse("audit187"))
        and audit["input"] == prediction["input"] == host["data"]
        and audit["output"]
        == prediction["expected"]
        == host["actual"]
        == host["expected"]
        and len(raw["result186.bin"])
        == host["bytes"]
        == prediction["frames"] * study.design.FRAME.size,
        "unexpected writeback",
    )
    return parent, compiled, host, audit, failure


def diagnose(reports):
    parent, compiled, host, audit, failure = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["result186.bin"],
        "level": "isolated_cpu_lane_simulation_with_synthetic_accumulators_and_offline_sm86_build",
        "hypothesis": "valid_maps_and_one_store_per_address_prove_correct_output_ownership",
        "observation": "perfect_coverage_can_mask_wrong_owners_or_operands",
        "scope": {
            "input": compiled["input"],
            "binary": compiled["artifacts"],
            "host": host["binary"],
        },
        "process_ns": {
            "offline_compile": compiled["elapsed_ns"],
            "host_stages": [s["ns"] for s in host["stages"]],
        },
        "initial_build_error": failure["reason"],
        "counts": audit["stats"],
        "interventions": audit["faults"],
        "verified_cuda_launches": 0,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_payload_correctness_from_exact_coverage"],
        "unresolved": [
            "device_execution",
            "attention_row_identity",
            "actual_scatter_writes",
            "mma_numerics",
            "service_gain",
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
        "required": "require_independent_payload_identity_and_live_provenance_before_attribution",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "dual184_memory",
        "store185",
        "store186",
        "store187",
        "store188_memory",
        "dual181",
        "dual182",
        "vectors182",
        "dual183",
        "sim183",
        "reuse173",
        "reuse174",
        "row177",
        "row178",
        "row179",
        "row180_memory",
        "capture125",
        "bind126",
        "trace126",
        "capture128_memory",
        "bias131",
        "coverage134",
        "edges155",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "dual184_lesson")
        proof = p.plan.record(db, "dual184_evidence")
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
        for key in ("store188_evidence", "store188_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "store188_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "store188_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["result186.bin"] and encode(identity) == encode(INPUTS),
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
