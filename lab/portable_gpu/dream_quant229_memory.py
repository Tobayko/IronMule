"""Bind original GGML quantization, packing and scatter evidence to the CPU repair."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_exact225_memory as prior
from . import dream_quant226 as plan
from . import dream_quant228 as judge
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "8a54876edf2a937aa8bbdd45c743622694cce015cb69423b963b6d7d674affda"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "equality224.json",
        "repair.cpp",
        "ranks201.bin",
        "source201.json",
        "reference.json",
    )
}
PINS = {
    "lesson225.json": "150ddeae8dff83e1ac8438a89104b1133f576f5b74944c51f67d4a34cc472d9f",
    "pre226.md": "185c09fe05b1aeee4982c891cd229a5f2b524780a11840f57e1afe9d18210e5b",
    "integrated.cpp": "2563c7d8e4196c5c8296e7612edaf485e2a5fce8dbb8add7b22ff07cad8d4a7a",
    "bench_worker.py": "5ed9de62e20749da32bc81ed9ebcd5cca24d0f9a2656bbcd76526c4c9f518990",
    "bench_build.py": "dc736cac9f12c10963f4d3f4f1a73fd53763c91b49f21d8215975e73ed946bd2",
    "kernel.s": "6339cad3f5b87b899b9ec5dbe76e28a702dfb60aa42e7d5107002482a0f3685f",
    "cc-monitor.txt": "3c3b51657323ded88371c035dc8be3b5ea93283c5705a9fda61db67a4bfc2704",
    "as-monitor.txt": "efbf076ee4832aba710d725687c504e843ad15b7cfc4de56e91f7bec6d6dce26",
    "link-monitor.txt": "fe6b426862a10acda9cc2413d082d463aaf8cf900862026af2b093f39dc4d369",
    "object.json": "204e5956b41618ba2473dadc6a504dd159f0d239287ab6041621fe62b97895b9",
    "image.json": "12f5e12ad4f06d032e40538bc08f48e11c3841ed6e37a1cb5bdb8a436be39cda",
    "freeze.json": "8f4d96221db8b3cd52ab6a4c29b15c4388dc0c9eaf36b0eb7b6e88f5d657c2b6",
    "start.json": "0563e6a9bd2f36f7339e5aa8dd6e355215c9c617e71063952fc74c857583122d",
    "actual.bin": "4ad397baee4a139f494f5500fc9e611f35ff51eef5eb765a1826b1ce059921aa",
    "receipt.json": "c989d970d64d9fc3fec8e33ad95695ec0358ee777a2584343b7b2aa1c0a91642",
    "end.json": "507ea3ebc42a904dc3244586355de74a63741e1007254e5b2374f43fc200b50e",
    "equality228.json": "dfd3ea70b0c04d17202725bca1f5fa19b7bb1afb6a1a25f774e12795f2e2f264",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_quant226.cpp": "0231e64cf817ce055518d695047bb67757713923dae403cfc9e7c9381552dbbd",
    "tests/engine/test_dream_quant226.py": "8c2cedc72b17c6f941a922d3872fee5512af0583976831ac2610cc0d4648a1e7",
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

    parent = parse("lesson225")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == INPUTS["equality224.json"]
        and parent["max_proposals"] == 0,
        "stale diagnosis",
    )
    need(plan.generate(raw["repair.cpp"]) == raw["integrated.cpp"], "different repair")
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_quant226.cpp",
        "dream_quant226.py",
        "dream_quant227.py",
        "dream_quant228.py",
    )
    need(
        frozen["files"]
        == {k: sha(Path(__file__).with_name(k).read_bytes()) for k in code}
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"]
        == parent["cpu_libraries"] | {"/libs/libcrypto.so.3": plan.CRYPTO}
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["source"] == PINS["integrated.cpp"]
        and frozen["design"] == PINS["pre226.md"]
        and frozen["repair"] == INPUTS["repair.cpp"],
        "different integration build",
    )
    assembly = raw["kernel.s"]
    symbols = (
        "vpmaddubsw",
        "vphaddd",
        "vfmadd",
        "quantize_row_q4_K_ref",
        "quantize_row_q8_K_ref",
        "repackI10block_q4_K",
        "ggml_gemv_q4_K_8x8_q8_K",
    )
    need(
        obj["assembly"]["digest"] == PINS["kernel.s"]
        and obj["assembly"]["bytes"] == len(assembly)
        and 0 < obj["assembly"]["ns"] < obj["ns"]
        and image["ns"] > 0
        and frozen["assembly"] == {k: assembly.count(k.encode()) for k in symbols}
        and min(frozen["assembly"].values()) > 0,
        "assembly drift",
    )
    for k in ("cc-monitor", "as-monitor", "link-monitor"):
        prior.prior.supervisor.validate(raw[k + ".txt"], 0, [])
    start, run, end = map(parse, ("start", "receipt", "end"))
    prior.prior.supervisor.validate(
        run["monitor"].encode(), run["exit"], run["orphans"]
    )
    operands = (frozen["image"], raw["ranks201.bin"], raw["source201.json"])
    data = plan.schedule(*operands)
    need(
        start
        == {
            "freeze": PINS["freeze.json"],
            "menu": sha(data),
            "bytes": len(data),
            "response": plan.EXTENT,
        }
        and end["receipt"] == PINS["receipt.json"]
        and end["process_ns"] > 0
        and run["exit"] == 0
        and not run["orphans"]
        and run["start"] == PINS["start.json"]
        and run["stderr"] == sha(b"")
        and run["stdout"] == PINS["actual.bin"],
        "broken evidence chain",
    )
    result = judge.audit(raw["actual.bin"], *operands)
    need(digest(result) == PINS["equality228.json"], "different arithmetic or routing")
    return parent, result, frozen, start, end


def diagnose(reports):
    parent, result, frozen, start, end = reports
    need(
        result["positions"] == 22609920
        and result["differences"] == 0
        and len(result["series"]) == 36
        and not any(
            result[k]
            for k in ("qualifies", "model_inputs", "service_labels", "device_run")
        )
        and result["zero_blocks"]
        == {"blocks": 52, "stale_sums": 832, "gemv_changed": 0, "panel_changed": 0},
        "unexpected diagnostic result",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["equality228.json"],
        "level": "isolated_x86_cpu_ggml_quantization_and_dispatch",
        "hypothesis": "arithmetic_repair_survives_original_repack_and_variable_expert_panels",
        "observation": "matching_output_bits_on_synthetic_operands_do_not_prove_clean_block_sums",
        "intervention": "prefill_zero_block_sums_with_0x3131_before_reference_quantization",
        "source": frozen["source"],
        "image": frozen["image"],
        "cpu_libraries": frozen["library"],
        "input_bytes": start["bytes"],
        "worker_process_ns": end["process_ns"],
        "routing": "archived_cpu_v88_only",
        "operands": "synthetic_rotated_shared_bank",
        "positions_including_repeats": result["positions"],
        "comparisons": result["summary"],
        "full_partial_switches": result["physical_to_logical_changes"],
        "zero_blocks": result["zero_blocks"],
        "model_answers": None,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_clean_quantized_buffers_from_matching_output_bits",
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
        "required": "distinguish_cpu_and_cuda_quantization_contracts_before_transferring_risks",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "quant229_memory",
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
        parent = p.plan.record(db, "exact225_lesson")
        proof = p.plan.record(db, "exact225_evidence")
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
        for key in ("quant229_evidence", "quant229_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "quant229_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "quant229_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["equality228.json"] and encode(identity) == encode(INPUTS),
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
