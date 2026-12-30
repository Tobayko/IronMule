"""Retain the two-mapper counterexample and common-mode blind spot."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_capture128_memory as origin
from . import dream_dual181 as code
from . import dream_row180_memory as prior
from . import dream_sim183 as sim
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "10d77b0b7764c684fcfa443de9b240a2fe148a178c4a3b9e869ecee50f241fea"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k] for k in ("native177.json", "audit179.json", "schedule177.bin")
}
PINS = {
    "pre181.md": "ccd7e264949482787ed0ed04298d8e04f48de31865d7ff8e134f93a9ab3e59b5",
    "lesson180.json": "7f22dc0d603c114459e444ffcdc6131909fdf5fd1f52a665e0e2c0369bca8ca4",
    "steps125.json": "a129131e4d0a9fe945b3e6d680662cf8af499c7df7a4c205d2fb9f243c62cd81",
    "cuda125.json": "faecf9cdf720e466d7fadf4515a030853c191202a94977c1078fb70d33ef0350",
    "reference.json": "508493c34ae724abeb8263e15476b1e753e124d7b4a09bb5747c97feb6f409f5",
    "device173.json": "0d2a9936e034ee05c9b05076e74a543ba9fc0094a5cd0ec1768270bc72229a1b",
    "cuda181.json": "1f742588f35ddc34597e85464967f764510e9a483605134c9f4004133911358f",
    "routes181.bin": "6c6544c62956d7a5ca234516e8affc6cb541c016347b0e31cec7d98f5bc1e5c9",
    "host182.json": "69334a44030fd08a70f69c8495e0b03ba435aec19034442d28077d9f9ee5cdfd",
    "vectors182.json": "2ed24e95d4f782aa43cfaee835e7fb5990fb8f1b1417df00ae7753e7b7f4ff5a",
    "inventory183.json": "c337e8bbf412982ea56ccff2ec0b482a21fd54c643bd8fc0081530fd9f01a752",
    "simulation183.json": "233818a1d68e85b96cd12b1d8d2744bbb134cd23a0185509993fad9786454437",
}
OTHER = {
    "lab/portable_gpu/dream_dual181.cuh": "a6745609278467af74e85049f8791f30544bf857f799966091e4d313a1a9a82c",
    "lab/portable_gpu/dream_dual181_host.cpp": "bef710792f01c6275787d06ac8cb01cec1b7d96facf71637f1e15f960efe4393",
    "tests/engine/test_dream_dual181.py": "3e2db1a720371c9767d77c1cab230108c26c32e879bc624081155148521bb33a",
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

    parent = parse("lesson180")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "bind_both_mapper_inputs_and_down_scatter_before_device_attribution"
        and not any(parent[k] for k in p.plan.DENY),
        "stale observation",
    )
    need(
        all(PINS[k] == origin.PINS[k] for k in ("steps125.json", "cuda125.json"))
        and all(
            PINS[k] == prior.INPUTS[k] for k in ("reference.json", "device173.json")
        ),
        "unbound historical reference",
    )
    compiled = parse("cuda181")
    old = parse("cuda125")
    host = parse("host182")
    transport = host["transport"]
    need(
        compiled["slots"] == list(range(78))
        and compiled["header"] == code.PIN == host["header"]
        and host["source"] == OTHER["lab/portable_gpu/dream_dual181_host.cpp"]
        and compiled["commands"] == old["commands"] == sha(encode(parse("steps125")))
        and compiled["toolchain"] == old["toolchain"]
        and compiled["source"] == code.old.routes._PINS
        and compiled["children"] == [0]
        and not compiled["graph_enabled"]
        and set(compiled["artifacts"]) == {"unit.o", "mmq.sm_86.cubin"}
        and all(compiled["artifacts"][k] != v for k, v in old["artifact"].items())
        and not compiled["device_execution"]
        and not host["device_execution"]
        and transport["prior"] == "unclean_sandbox_no_retained_output"
        and transport["children"] == [0]
        and transport["returncode"] == 0
        and transport["stderr"] == sha(b"")
        and host["sanitizers"] == ["undefined", "bounds"]
        and host["isolated"] is True,
        "unknown execution",
    )
    data, expected, vectors = sim.fixtures.vectors(raw["routes181.bin"], host=True)
    need(
        sha(data) == host["data"]
        and len(expected) == host["bytes"]
        and sha(expected) == host["expected"] == host["actual"]
        and encode(vectors) == encode(parse("vectors182")),
        "changed serializer",
    )
    inv = parse("inventory183")
    result = parse("simulation183")
    passes = result["passes"]
    need(
        inv["pairs"] == 39 * inv["prompts"]
        and not inv["routing_observed"]
        and result["kind"] == "simulation"
        and result["device_row_identity"] is None
        and not result["performance_qualified"]
        and not result["serving"]
        and not result["event_loss_excluded"]
        and tuple(result["orders"]) == sim.reader.steps
        and len(passes) == 6
        and len({r["body"] for r in passes}) == 1
        and len({r["raw"] for r in passes}) == 6
        and passes[1]["routing"] == passes[3]["routing"]
        and passes[1]["payload"] != passes[3]["payload"],
        "incomplete simulation",
    )
    for role, proof in zip(sim.reader.steps, passes, strict=True):
        times = proof["partition_ns"]
        need(
            (proof["payload"] != sha(b"")) == (role == "B")
            and sum(times.values()) == proof["span_ns"]
            and times.get("observer", 0) == (156000 if role == "B" else 0),
            "observer attribution",
        )
    return parent, compiled, host, vectors, inv


def diagnose(reports):
    parent, compiled, host, vectors, inv = reports
    counts = {
        k: sum(v["counts"].get(k, 0) for v in vectors) for k in vectors[0]["counts"]
    }
    need(
        counts
        == {
            "native": 72,
            "up_only_missed": 12,
            "pair_missed": 48,
            "both_with_origin_missed": 0,
        }
        and sum(len(r["changed"]) for r in vectors) == 12,
        "unexpected intervention count",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation183.json"],
        "level": "offline_cuda_build_and_isolated_host_packet_check_with_simulated_trace",
        "hypothesis": "matching_two_mapper_views_proves_input_origin",
        "observation": "paired_views_reject_down_only_corruption_but_miss_common_reordering",
        "scope": {
            "input": compiled["input"],
            "binary": compiled["artifacts"],
            "host": host["binary"],
        },
        "process_ns": {
            "compile": compiled["elapsed_ns"],
            "verified_host": host["transport"]["ns"],
        },
        "prior_transport": host["transport"]["prior"],
        "counts": counts,
        "recorded_chains": inv["pairs"],
        "verified_cuda_launches": 0,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [*parent["skip"], "infer_host_origin_from_two_matching_maps"],
        "unresolved": [
            "device_execution",
            "attention_row_identity",
            "actual_scatter_writes",
            "issue_order",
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
        "required": "check_independent_row_identity_and_actual_down_writeback_before_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "row180_memory",
        "dual181",
        "dual182",
        "vectors182",
        "dual183",
        "sim183",
        "dual184_memory",
        "reuse173",
        "reuse174",
        "row177",
        "row178",
        "row179",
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
        parent = p.plan.record(db, "row180_lesson")
        proof = p.plan.record(db, "row180_evidence")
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
        for key in ("dual184_evidence", "dual184_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "dual184_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "dual184_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation183.json"] and encode(identity) == encode(INPUTS),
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
