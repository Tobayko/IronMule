"""Advisory numerical evidence with optional independent private recomputation."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_chain246 as plan
from . import dream_chain247 as emitter
from . import dream_chain249 as verify
from . import dream_glu245_memory as prior
from . import dream_packet214_worker as supervisor
from . import dream_quant226 as quant
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "4ba623ea473e4489049f852dae0109594fbb38fe65c792f4aa4228c32524dae1"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "audit244.json",
        "ranks201.bin",
        "source201.json",
        "reference.json",
        "inventory230.json",
        "profile189.json",
        "device173.json",
        "ggml-license.txt",
        "directory.bin",
        "stock243.json",
    )
}
PINS = {
    "lesson245.json": "8264ffac6937cbf87ad2441d39e7ccdd05b5f15d05af195121933e042d14e072",
    "pre246.md": "7e37a232d01cac595be4585a18062d4e1747b4dda33039144c46d89f0e14e39a",
    "chain.cpp": "fad1e09ec7c000f10c106948f8b3e7269126cc6dbff8f31a166993f48bdceedf",
    "bench_worker.py": "6205c8b428ea4dbc71b0f35b1b06b288b752f148c4f1631d435d953146c5b17b",
    "bench_build.py": "193eb55fa95abad2885979ded811fae1e850486cc0419775398e7d48adf68909",
    "kernel.s": "b6ff251058342480b9f96731512550a9bb5c02d294cd66ed78acad37932f4f84",
    "cc-monitor.txt": "ea53d81652c37c91f2f3b24bea8b83844935b7e86975833670fe096d0b2fd6fc",
    "as-monitor.txt": "5ce6087ff8c77ebaca7313fb8e978c74c170149fb0396f528abbe5944a64f50e",
    "link-monitor.txt": "b76995649655573fdf0317bbec16d5cf7da4e67a7bd0214c75d0ed36c15ca9eb",
    "object.json": "766b65f19a185090b0b18b8f8b06924c4f09e9f7c38be1a2f3765c78ce0b7e03",
    "image.json": "12b5ca190e404513a9218290d173c212c68289f0a4ddb223e4dd9ce637b5ee1c",
    "freeze.json": "726e097f5841ef4a9ad1afa24586d3ddfd88f63a27adbcb62faf489618ece5cf",
    "panels246.json": "e9a6af615ed01fca677e65435357e8b8c63702f481f7574e015687898ff730b1",
    "expected248.json": "993ad52e00301ba1fa2ab036158df31d3d271f193b5ce770a1a62948145188ff",
    "start.json": "7f0c379b509d10eb01854f719479b52e1141acb8b0c30c860fc2d56700306795",
    "actual.bin": "67b4bee5047e5c53681e17698bf15ec9fd07e02564cfdab6a32bcc52e769c238",
    "receipt.json": "26922bc3891bbe1e3514b3e612b0cea90898536da99f8cfe0065c91bb7291b39",
    "end.json": "cc4138257c60aab403bf8f46fed7a1072a77eb10141550852cd6b144d215201a",
    "audit247.json": "1ed34727342c6e7d97421d50ad24c0157710f76eb72d891df97e312b6b242e9a",
    "contrasts249.json": "7245f15219c24cfbbcef7e8668888d37d517dfc849ae338fc35bf86ade9782e5",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_chain247.cpp": "ad4812b30bf6ab9c92d267ee27365c77b66c9a0e81ca09b57789bed2baf96bfa",
    "tests/engine/test_dream_chain246.py": "b5ebb8c2b805f0fea19927f12bdffa21034f1b66ca9e27e2e0c3a83685c927f9",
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

    parent = parse("lesson245")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["audit244.json"]
        and parent["next"] == "pause"
        and parent["max_proposals"] == 0
        and not any(parent[k] for k in p.plan.DENY)
        and parent["required"]
        == "connect_packed_gate_up_to_ds4_and_down_before_transfer",
        "stale guidance",
    )
    detail = {
        **plan.contract.directory(raw["directory.bin"]),
        **plan.contract.contract(parse("stock243")),
    }
    need(
        parent["contract"] == detail
        and not parent["gpu_rounding_known"]
        and not parent["continuous_graph"],
        "different activation",
    )
    plan.layout(raw["directory.bin"])
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_chain246.py",
        "dream_chain247.py",
        "dream_chain247.cpp",
        "dream_chain248.py",
    )
    need(
        frozen["files"]
        == {k: sha(Path(__file__).with_name(k).read_bytes()) for k in code}
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"] == {"/libs/libcrypto.so.3": quant.CRYPTO}
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["design"] == PINS["pre246.md"]
        and frozen["source"] == PINS["chain.cpp"]
        and emitter.generate() == raw["chain.cpp"]
        and min(obj["ns"], image["ns"]) > 0
        and frozen["controls"] == PINS["expected248.json"]
        and frozen["panels"] == PINS["panels246.json"]
        and frozen["model"] == plan.weights.EXCERPT
        and frozen["metadata"] == plan.OBSERVE
        and obj["assembly"]["digest"] == PINS["kernel.s"]
        and obj["assembly"]["bytes"] == len(raw["kernel.s"])
        and b"vpmaddubsw" in raw["kernel.s"]
        and b"vfmadd" in raw["kernel.s"],
        "different private build",
    )
    for k in ("cc", "as", "link"):
        supervisor.validate(raw[k + "-monitor.txt"], 0, [])
    start, run, end = map(parse, ("start", "receipt", "end"))
    supervisor.validate(run["monitor"].encode(), run["exit"], run["orphans"])
    rows = parse("panels246")
    plan.validate(rows, raw["ranks201.bin"], raw["source201.json"])
    need(
        start["freeze"] == PINS["freeze.json"]
        and len(bytes.fromhex(start["menu"])) == 32
        and start["bytes"] == 4 + plan.N * (16 + sum(plan.WIDTHS)) + 8192 * plan.ROUTES
        and start["response"] == emitter.EXTENT
        and end["receipt"] == PINS["receipt.json"]
        and end["process_ns"] > 0
        and run["exit"] == 0
        and not run["orphans"]
        and run["start"] == PINS["start.json"]
        and run["stderr"] == sha(b"")
        and run["stdout"] == PINS["actual.bin"],
        "broken evidence chain",
    )
    reference = parse("expected248")
    result = emitter.audit(raw["actual.bin"], rows, reference)
    groups = verify.summarize(rows, reference)
    need(
        digest(result) == PINS["audit247.json"]
        and digest(groups) == PINS["contrasts249.json"],
        "different result",
    )
    return parent, result, groups, frozen, end


def diagnose(reports):
    parent, result, groups, frozen, end = reports
    need(
        result["stage_checks"] == 2856
        and result["accuracy"] is None
        and not result["qualifies"]
        and result["performance"] is None,
        "inconsistent simulation",
    )
    mixed = groups["mixed"]["arms"]["4"]
    need(
        mixed["sum"] == 1
        and not mixed["q8"]
        and not mixed["scale"]
        and mixed["down"] > 0,
        "missing field contrast",
    )
    for seed in ("44021", "44117"):
        row = groups[seed]
        need(
            row["arms"]["4"]["activation"] > 0
            and row["arms"]["4"]["down"] == 0
            and row["weighted"][1] > 0
            and row["weighted"][2] == row["weighted"][4] == 0,
            "different private contrasts",
        )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["audit247.json"],
        "level": "isolated_real_packed_weights_decode_cpu_operands_and_separate_rank_only_prefill",
        "hypothesis": "small_upstream_rounding_effects_always_disappear_in_ds4",
        "observation": "hidden_sum_change_propagated_under_mock_mixed_inputs_but_not_in_two_decode_frames",
        "simulation": groups,
        "proof": result,
        "model_excerpt": frozen["model"],
        "merge_scope": "two_archived_cpu_frames_python_only",
        "prefill_scope": "synthetic_activations_busiest_expert_up_to_sixteen_picks",
        "storage": "digests_only_private_inputs_needed_for_arithmetic_replay",
        "source": PINS["chain.cpp"],
        "image": frozen["image"],
        "worker_process_ns": end["process_ns"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "assume_q4_contraction_disappears_or_transfer_decode_stability_to_prefill",
        ],
        "unresolved": parent["unresolved"],
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "bind_a_passive_device_observer_to_actual_operands_and_chain_identity_before_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "chain249_memory",
        "chain246",
        "chain247",
        "chain248",
        "chain249",
        "glu245_memory",
        "route_data",
        "route_host",
        "glu242",
        "glu243",
        "glu244",
        "glu245",
        "full241_memory",
        "store185",
        "full238",
        "full239",
        "full240",
        "mma237_memory",
        "mma234",
        "mma235",
        "mma236",
        "ds233_memory",
        "reuse173",
        "reuse174",
        "shape121",
        "ds230",
        "ds231",
        "ds232",
        "quant229_memory",
        "position189",
        "position192_memory",
        "dual183",
        "quant226",
        "quant227",
        "quant228",
        "exact225_memory",
        "round221_memory",
        "exact222",
        "exact223",
        "exact224",
        "exact224_terms",
        "exact224_support",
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
        parent = p.plan.record(db, "glu245_lesson")
        proof = p.plan.record(db, "glu245_evidence")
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
        for key in ("chain249_evidence", "chain249_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "chain249_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "chain249_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["audit247.json"] and encode(identity) == encode(INPUTS),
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
