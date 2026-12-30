"""Keep an observed CPU bit-identity failure separate from generation results."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_drift220_memory as prior
from . import dream_packet214_worker as supervisor
from . import dream_round221 as check
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "01cb8f8b0cd23d4cd60b108b2e88ff6d5a0120ce1b304bec1329c80e2727530f"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in ("evaluation219.json", "ranks201.bin", "source201.json", "reference.json")
}
PINS = {
    "lesson220.json": "b8b624675b7048892278f1314e3da0b67fa5396ab03addf87a761974126d9397",
    "probe.cpp": "f09b94f8267f8879b888f6200acaed37c2ddf6638320bd84f7de330261554634",
    "bench_worker.py": "ac9581127df49a92da83ebe1e6390840cfa9ca1f5c1fdb8501048ba0711e8983",
    "bench_build.py": "d674db289b2e4d3d167a58f216721febbe85d75caadb8748c75b2b34aaec02df",
    "design.md": "b572d777b4fb73a5c70793d5af4269aaaa23871f12b0f45c34d787a9b619adce",
    "object.json": "2ab4bd067f3ecc3acdf1c5720712052b2fdc4e786606580b68ed6f4029ef6a35",
    "image.json": "825eb7c4a540729291fabba0a61a06a39aca0a9deafb8239baab76d5b6ef004b",
    "link-monitor.txt": "1fd005248c34c3c1e9cc4c807b4fd6dbcbbf3b845a3fd62247896319826f19ab",
    "excluded.sha256": "47a220356a4fd4928be109ec768bd9afaef4912180a356f6b9fb261af9f1bec1",
    "outputs.txt": "4073808f7b967aaa5bdf9a79bf7b28e188f1ca512a6fa4512e44d28c7386f9e3",
    "start.json": "d7cc17aec03a334177acb7b1e0af9fd18026a6ca3af0fd8b4609f52e9b86b20e",
    "receipt.json": "1d58bf2ca48c2ac7fb943cf6f6f8877ea9224b97cec63e7342ccb25ac6881578",
    "end.json": "909fca72c5c3bb64f719eecd4e8e49fe147279d79721cf21e73d115c1e9f7fc0",
    "numeric221.json": "715ed1ef999b32954b5b75320f0c1b284ea093dd8be8ea587a54fb2aa2f30fcd",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_round221.cpp": "f09b94f8267f8879b888f6200acaed37c2ddf6638320bd84f7de330261554634",
    "tests/engine/test_dream_round221.py": "80a1599e15b5999950098ef789e7d8eea56c211c9cd714611fc53046e6249732",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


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

    parent = parse("lesson220")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["evaluation219.json"]
        and parent["max_proposals"] == 0,
        "stale diagnosis",
    )
    start, run, end = map(parse, ("start", "receipt", "end"))
    obj, image = parse("object"), parse("image")
    need(
        raw["probe.cpp"] == check.source()
        and start["source"] == PINS["probe.cpp"]
        and start["driver"] == PINS["bench_build.py"]
        and start["sandbox"] == PINS["bench_worker.py"]
        and start["design"] == PINS["design.md"]
        and start["image"] == image["digest"]
        and start["obj"] == obj["digest"]
        and 0 < obj["assembly"]["ns"] < obj["ns"]
        and image["ns"] > 0
        and start["library"]
        == {
            "/libs/lib" + name + ".so.1": check.kernel.old.hook.native.LIBS[name]
            for name in ("ggml-cpu", "ggml-base")
        },
        "foreign arithmetic",
    )
    supervisor.validate(raw["link-monitor.txt"], 0, [])
    supervisor.validate(run["monitor"].encode(), run["exit"], run["orphans"])
    need(
        end["receipt"] == PINS["receipt.json"]
        and end["process_ns"] > 0
        and run["start"] == PINS["start.json"]
        and run["stderr"] == sha(b"")
        and run["stdout"] == PINS["outputs.txt"],
        "broken evidence chain",
    )
    result = check.audit(raw["outputs.txt"])
    need(digest(result) == PINS["numeric221.json"], "different result")
    return parent, result, start


def diagnose(reports):
    parent, result, start = reports
    need(
        result["outputs"] == 4096
        and result["mismatches"] == 1024
        and not result["bit_identical"]
        and not result["performance_label"]
        and result["answer_effect"] is None,
        "changed witness",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["numeric221.json"],
        "level": "isolated_x86_cpu_ggml_numerical_counterexample",
        "hypothesis": "four_row_ggml_q4_K_q8_K_always_reproduces_single_row_bits",
        "observation": "seven_float_steps_on_constructed_cancellation_in_both_placements",
        "cpu_libraries": start["library"],
        "reference_change": "accumulate_each_64_vs_each_256_before_binary32_rounding",
        "counterfactuals": ["exact_scale", "single_term", "same_terms_in_one_group"],
        "disagreements": result["mismatches"],
        "controls_disagree": result["control_disagreement"],
        "bit_identical": result["bit_identical"],
        "model_answers": None,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "assume_q4_K_8x8_four_row_bit_identity_from_integer_inputs",
        ],
        "unresolved": parent["unresolved"]
        + ["effect_on_real_activations_and_model_tokens"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "verify_full_superblock_integer_accumulation_before_each_fma_offline",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "round221_memory",
        "round221",
        "drift220_memory",
        "drift217",
        "drift218",
        "drift219",
        "worker160",
        "stream172_memory",
        "origin212_memory",
        "packet213",
        "packet213_build",
        "packet214",
        "packet214_worker",
        "packet215",
        "packet216_memory",
        "stream169",
        "stream170",
        "stream171",
        "ggml161_build",
        "ggml162",
        "support201",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "drift220_lesson")
        proof = p.plan.record(db, "drift220_evidence")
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
        for key in ("round221_evidence", "round221_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "round221_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "round221_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["numeric221.json"] and encode(identity) == encode(INPUTS),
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
