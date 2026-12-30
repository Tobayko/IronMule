"""Bind exact packet counts to observation scope. Never infer GPU reuse from CPU ranks."""

import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_ds233_memory as prior
from . import dream_mma234 as plan
from . import dream_mma235 as emitter
from . import dream_mma236 as judge
from . import dream_packet214_worker as supervisor
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "5533e2920c906e78d72b4df96296d5fd3ec4647bd4ab0405a9dbce6b4d519ab6"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "audit232.json",
        "ranks201.bin",
        "source201.json",
        "reference.json",
        "inventory230.json",
        "profile189.json",
        "device173.json",
        "ggml-license.txt",
    )
}
PINS = {
    "lesson233.json": "ea6ca84bd141f83fe7ba32c7a0d67fbe03deb6a022a672e22c615a7126c48953",
    "pre234.md": "3fb64e055b294960fbdc0a210ffb1e3736a9eb011f88f0fbfefa5affed8f14a2",
    "stock235.json": "cb03c55401021bb971473d4e5eea640097165f388e3e0169bb0ee9fe39330aaf",
    "mma.cu": "7c68313e779f7adb654d1562b3bcfc2b3d7cb5e706faf1b4f2b3280eea2d5f3f",
    "mma.cpp": "8e02531961337e5aa0a313ac1a1eb93bbf33136614f71d6eb0eaf15a928c1f80",
    "bench_worker.py": "dc4f17bcd63ef4ae2bddb82445a7638b3e4b07d459a35cb8b52fbaec81ad1e44",
    "bench_build.py": "457c56504aad8852a7a1c38b58ea4e981dfe83af90d0b18fb1cb0288d554c275",
    "kernel.s": "1f8e4b0745ae1eacad5d09071a9624bc920584477b7820f0ffa33d800da5e64b",
    "cc-monitor.txt": "53e4ec765aebdf3fc6eb73539a1a950a3798f8d5dbb859175932d108e053e9c7",
    "as-monitor.txt": "8be4320918c070c6619edef9b3d84a407f3f3ee93cfafe86043f06499d68dc0e",
    "link-monitor.txt": "bbcbc73d0f252bd6e90fcf64b4b14771fd462a7adea35372de06c56c6d072c1b",
    "object.json": "36811012c80eac55c6029960c4b49131805a637628fdf35b0120450c980d5323",
    "image.json": "c98ef3f623e1183aff41f33a2e4fb5ce68962e734597c54a1a42bed47f57be9f",
    "rtc.py": "d8d82c2d745ca847843f25911ee28416cb01c7a9e758581ec2ae05924a1fbcee",
    "rtc-monitor.txt": "011b1519613c748965f7be43a359fc95bba73b9a5c31e461e1789bc1f51fdeb5",
    "gpu-monitor.txt": "615a27f4e07f37ae58137ed1c4d61bca6ae7f6e5e8c9a7ef008883729a708276",
    "rtc.json": "8d212217c25876908afac22c7123dcca8a43929ccdb04656dfe01f9becca496b",
    "gpu.json": "23d52e147b81eab4a1458b1b0870d9580a0981542f899b7cf85e559fc4d565e6",
    "assembler.log": "581e44c0ba2025712728fc8f8e0f53611e1bc3167dce1b7d94b76ef6ffb6b19a",
    "mma.ptx": "c1d86ede4bac1aa8cf19d8a6c4f0a8b8fe5dd7997ea8670e8e9a29f81416eba9",
    "sm86-header.bin": "4dd77beaed1a44b046d7eadae612625131d0246a803198bba3d23c6ae4b2e3fe",
    "instructions235.json": "43815562a23c3d96b0ff1fe2c248bd292d895778b9abc174ba0c89bd50cd8f39",
    "freeze.json": "70397381353350472554e2b791e522cb1da5d945e979320d3af6f67f2e0e28f4",
    "panels236.json": "10d3dd0f811a727e9630caee2e363217d4f545a12b709c839f1c302034714b68",
    "start.json": "01c6e5c0957fa9d92ef67fba623d3af934e0babd6d32431f842840ac85cc8c60",
    "actual.bin": "1250caf8c958d8dac2c0eb2ea27aff02f5761b18e3e142e17e6cf280f026da77",
    "receipt.json": "743b65954bfcb6e2bb59332a08002965baf00d75da29ca07514feb77b7a0d399",
    "end.json": "c982ec9aecfeb0202af2736de35df9344848ab81492a733b501ea204178e89b6",
    "audit236.json": "0d6af479d15f6d464e9e90d0a53ca6d2cd6c2d611dcd66ce58af6d0cb7f3bf13",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_mma235.cpp": "9f132202be5cda7e2d9fda4ec5c5e218a1db393f1d5139db1ac0482e69852428",
    "tests/engine/test_dream_mma234.py": "eac68d972b9f54c2f433544c5b1093c78462be84329a2025e38ce4de6d742262",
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

    parent = parse("lesson233")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["audit232.json"]
        and parent["next"] == "pause"
        and parent["max_proposals"] == 0
        and not any(parent[k] for k in p.plan.DENY),
        "stale guidance",
    )
    inventory = parse("inventory230")
    need(
        inventory == parent["archive"]
        and inventory["time"]["55+55"]["per_role"] == 468
        and not parent["compilation"]["transfer_allowed"],
        "different geometry",
    )
    device, host = emitter.generate(parse("stock235"))
    need(device == raw["mma.cu"] and host == raw["mma.cpp"], "different diagnostic")
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_mma235.cpp",
        "dream_mma234.py",
        "dream_mma235.py",
        "dream_mma236.py",
        "cuda_check.py",
    )
    need(
        frozen["files"]
        == {k: sha(Path(__file__).with_name(k).read_bytes()) for k in code}
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"] == {"/libs/libcrypto.so.3": prior.prior.plan.CRYPTO}
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["design"] == PINS["pre234.md"]
        and frozen["source"] == PINS["mma.cpp"]
        and obj["assembly"]["digest"] == PINS["kernel.s"]
        and obj["assembly"]["bytes"] == len(raw["kernel.s"]),
        "different simulation build",
    )
    for k in ("cc", "as", "link", "rtc", "gpu"):
        supervisor.validate(raw[k + "-monitor.txt"], 0, [])
    rtc, gpu = map(parse, ("rtc", "gpu"))
    compiler = rtc["compiler"]
    need(
        compiler["/mma.cu"] == PINS["mma.cu"]
        and compiler["/rtc.py"] == PINS["rtc.py"]
        and compiler["/cuda_check.py"] == frozen["files"]["cuda_check.py"]
        and rtc["ptx"] == PINS["mma.ptx"]
        and frozen["gpu"] == gpu["binary"]
        and min(x["ns"] for x in (rtc, gpu, obj, image)) > 0,
        "unbound GPU build",
    )
    cuda_check._check_cubin(raw["sm86-header.bin"], 86)
    targets = re.findall(
        rb"Compiling entry function '([^']+)' for '([^']+)'", raw["assembler.log"]
    )
    need(targets == [(b"im_fragment", b"sm_86")], "different target")
    ptx = emitter.inspect_ptx(raw["mma.ptx"])
    need(digest(ptx) == PINS["instructions235.json"], "different fragment")
    start, run, end = map(parse, ("start", "receipt", "end"))
    supervisor.validate(run["monitor"].encode(), run["exit"], run["orphans"])
    operands = (frozen["image"], raw["ranks201.bin"], raw["source201.json"])
    data, rows = judge.prepare(*operands)
    need(
        start
        == {
            "freeze": PINS["freeze.json"],
            "menu": sha(data),
            "bytes": len(data),
            "response": judge.EXTENT,
        }
        and digest(rows) == PINS["panels236.json"]
        and end["receipt"] == PINS["receipt.json"]
        and end["process_ns"] > 0
        and run["exit"] == 0
        and not run["orphans"]
        and run["start"] == PINS["start.json"]
        and run["stderr"] == sha(b"")
        and run["stdout"] == PINS["actual.bin"],
        "broken evidence chain",
    )
    result = judge.diagnosis(rows, judge.audit(raw["actual.bin"], *operands, rows))
    need(digest(result) == PINS["audit236.json"], "different simulator result")
    return parent, result, ptx, frozen, end


def diagnose(reports):
    parent, result, ptx, frozen, end = reports
    need(
        sum(g["differences"] for g in result["groups"].values()) == 0
        and result["recorded_gpu_pairs"] is None
        and not result["qualifies"]
        and result["training_labels"] == 0,
        "inconsistent simulation",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["audit236.json"],
        "level": "archived_cpu_ranks_and_isolated_integer_fragment_simulation",
        "hypothesis": "matching_expert_count_and_active_tiles_determine_pair_reuse",
        "observation": "refuted_by_equal_occupancy_and_concentration_with_different_tile_parity",
        "cpu_support": result["cpu_support"],
        "simulation": result["groups"],
        "controlled_pairs": [row["pairs"] for row in result["synthetic_contrast"]],
        "mma_per_active_j8": {
            k: v["warp_mma"] // 110 for k, v in plan.accounting(110, 0).items()
        },
        "ptx": ptx,
        "source": PINS["mma.cu"],
        "cubin": frozen["gpu"],
        "image": frozen["image"],
        "worker_process_ns": end["process_ns"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_weight_reuse_from_grid_occupancy_or_pair_concentration",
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
        "required": "check_full_k_paired_integer_scaling_and_gate_row_identity_before_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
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
        parent = p.plan.record(db, "ds233_lesson")
        proof = p.plan.record(db, "ds233_evidence")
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
        for key in ("mma237_evidence", "mma237_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "mma237_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "mma237_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["audit236.json"] and encode(identity) == encode(INPUTS),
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
