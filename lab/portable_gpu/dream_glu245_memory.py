"""Preserve fused operator identity and DS4 boundary counterexamples in cold memory."""

import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_full241_memory as prior
from . import dream_glu242 as plan
from . import dream_glu243 as emitter
from . import dream_glu244 as judge
from . import dream_glu245 as sensitivity
from . import dream_packet214_worker as supervisor
from . import dream_quant226 as quant
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "4d1ff17a05f552edafb8d890c1753d2d2735ab9bc518193a199e8b7f6fc6a500"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "audit240.json",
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
    "lesson241.json": "0730528d98f421353dd3e88ba26f69548d646502b6970318f693785373adcf65",
    "pre242.md": "159fc0ae6924fb3704060ac637ef92e2e13aff0cdd1acc2c304a21615669414a",
    "directory.bin": "2121ae6df42739fc41f3cb275ed430dec7dc879b9c2f30765ecf33c152fdf3b6",
    "boundary245.md": "59bd0dde04c76af894ed7833520f3c5bc5679e38220d580bdf15fbbf0cb092cd",
    "boundary245.json": "e0317fff7e8441ef978db63b0125d5992cbb171a95d50b801ccabc5f95bdd19f",
    "effect245.json": "11e062afbbda216961216143c3db62448009a5684572f877d20dd7174f9588f3",
    "stock243.json": "1e3ee3e2675db4fa07f9142ad886553f5a70424d3923f4c5b02ff3bf00dc4dc2",
    "mma.cu": "0eaf307f447d3f08b4019b46875b84ed19ba289a5d59f1109f191fb233725029",
    "mma.cpp": "83372c28fd62f96492a72e83feb5a936583a0d7775b6be873924a0701978bf35",
    "bench_worker.py": "10834c0d526c9cb6a22dd9d43b6c2f88770a501e593c36c29de553515f58dacc",
    "bench_build.py": "9b24f6d11421d5f8b337b518347d8b9edb5d7b4400fad91d119e6e546ca003dc",
    "kernel.s": "fe2c8be9be1bfd2a87c90670c51813181b0436734439af9c14c13206e886207e",
    "cc-monitor.txt": "ec2060bb212c7e232881f451c69e5cd9379c2279016ac29f9f8cac0bdb248043",
    "as-monitor.txt": "0ad76bc37108f111c5b7a5d127b8ac5271c1570b1d2b7d6aafb2142f7e88a417",
    "link-monitor.txt": "047f9b8f34b6d63e226939511e231bace4da5a46dfdd3481fbb268e196d5d0b1",
    "object.json": "9df8ed55b9a424e26e9ef2185aee5cbe30f0be6d969fd69859e9480a6d24326c",
    "image.json": "b2cf37fd194736672c325b369b354fe71c74adf13ba14f875b79416d6c94a98c",
    "rtc.py": "d8d82c2d745ca847843f25911ee28416cb01c7a9e758581ec2ae05924a1fbcee",
    "rtc-monitor.txt": "af8215cc49fc24a4ab28d19b29cc01dda88f189221c176ec23f55586a096a9d9",
    "gpu-monitor.txt": "7780ad0f05be1b09f1ceb0e6a0ad6f8c0a292095c02abcde8fc8fff0bc624957",
    "rtc.json": "e73f5821ad71e77734b02b9bc917fd5e76ae4a7087e6101dff4abaadddf902a3",
    "gpu.json": "c805d879bc2785e8cd4a6de3c3c046cdce9f7bffbb98a843b2a0af384dd5b4d3",
    "assembler.log": "ba606700539bf8abe397728842c56b746ec2c8a1ab3055e86c689d92b2c3b3ac",
    "mma.ptx": "9ced6e1bb1003f885ed0a6d505b942153c44b3e3068532bf3448883243d4ac7f",
    "sm86-header.bin": "9ad4da5d27497c4aff7a5ed909cb1baf850eb40e7e4282df1cf47f19681cb2aa",
    "instructions243.json": "0582fce578c29d58e183c84f6cbf6d03a5595153bd80123a9202788ab4e43df9",
    "freeze.json": "515d50fff0cc62d779a8c368947922430896e1d33bdc141ddef482d63823e8aa",
    "panels244.json": "2450bd07d254cc299b4f3dc0202286fce0d594b756c5c65a24fc3fbd87b04682",
    "start.json": "c175c3a3b4924e911789bf567905a277bbfdb82ca0bb0fbd06907c594c01725f",
    "actual.bin": "de68b7ea21fe3e96083062ce078cd7a20a02107114f8a6755d70e900ed54be2c",
    "receipt.json": "c6c8f85196bce4248ad228add80ce5791ca1bcd1e8fd58ab897e62ff02ce4dbb",
    "end.json": "407170dc0f1096698f01b81663ffb82864618883c182c8257bc9396a70a64204",
    "audit244.json": "29edd5d67bd28333c7fe26ad2d6e1fdd291bd37b348854b2264d72b59362245e",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_glu243.cpp": "a23234c629cc1ee0316d8510746d44a88143a79b0fc72d8245e2d9445bd4b0a1",
    "tests/engine/test_dream_glu242.py": "aed8ca440bfcbe5ffaa86c3c62ccf856d86208d540f0a4c55c8c56dcf9fbf466",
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

    parent = parse("lesson241")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["audit240.json"]
        and parent["next"] == "pause"
        and parent["max_proposals"] == 0
        and not any(parent[k] for k in p.plan.DENY),
        "stale guidance",
    )
    need(
        parse("inventory230")["time"]["55+55"]["per_role"] == 468
        and parent["required"]
        == "check_glu_input_order_and_full_output_coverage_before_transfer"
        and not parent["glu_checked"]
        and not parent["gpu_rounding_known"],
        "different geometry",
    )
    device, host = emitter.generate(parse("stock243"))
    need(device == raw["mma.cu"] and host == raw["mma.cpp"], "different diagnostic")
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_store185.py",
        "dream_glu242.py",
        "dream_glu243.py",
        "dream_glu243.cpp",
        "dream_glu244.py",
        "cuda_check.py",
    )
    need(
        frozen["files"]
        == {k: sha(Path(__file__).with_name(k).read_bytes()) for k in code}
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"] == {"/libs/libcrypto.so.3": quant.CRYPTO}
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["design"] == PINS["pre242.md"]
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
    need(
        sorted(targets)
        == sorted((name.encode(), b"sm_86") for name in emitter.ENTRIES),
        "wrong device",
    )
    ptx = emitter.inspect_ptx(raw["mma.ptx"])
    need(digest(ptx) == PINS["instructions243.json"], "different compiled path")
    start, run, end = map(parse, ("start", "receipt", "end"))
    supervisor.validate(run["monitor"].encode(), run["exit"], run["orphans"])
    operands = (frozen["image"], raw["ranks201.bin"], raw["source201.json"])
    data, rows = plan.prepare(*operands)
    need(
        start
        == {
            "freeze": PINS["freeze.json"],
            "menu": sha(data),
            "bytes": len(data),
            "response": judge.EXTENT,
        }
        and digest(rows) == PINS["panels244.json"]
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
    need(digest(result) == PINS["audit244.json"], "different simulator result")
    detail = {
        **plan.directory(raw["directory.bin"]),
        **plan.contract(parse("stock243")),
    }
    boundaries = sensitivity.boundaries()
    effect = sensitivity.downstream(parent["image"], boundaries)
    need(
        digest(boundaries) == PINS["boundary245.json"]
        and digest(effect) == PINS["effect245.json"],
        "different interventions",
    )
    return parent, result, ptx, frozen, end, detail, effect


def diagnose(reports):
    parent, result, ptx, frozen, end, detail, effect = reports
    groups = result["groups"]
    need(
        result["cases"] == plan.NCASES
        and result["device_time"] is None
        and result["model_answers"] is None
        and not result["qualifies"]
        and result["training_labels"] == 0
        and not result["continuous_graph"]
        and not result["exp_differences"],
        "inconsistent writer",
    )
    for mode, cases, n in (
        ("equal", 6, 880),
        ("mixed", 6, 416),
        ("tails", 1, 136),
        ("blind", 1, 776),
    ):
        item = groups[mode]
        need(
            item["cases"] == cases
            and item["routes"] == cases * n
            and item["glu"] == 512 * cases * n
            and item["down"] == 2048 * cases * n
            and not any(item["host_vs_ideal"].values())
            and item["plus_one_ulp"]["activations"] > 0
            and not item["plus_one_ulp"]["ds4_groups"],
            "changed control outcome",
        )
    need(
        effect["rows"] == 4096
        and all(
            item["combined"]["changed"] > 0 for item in effect["sensitivity"].values()
        ),
        "lost counterexample",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["audit244.json"],
        "level": "isolated_writer_observation_plus_constructed_quantization_boundaries",
        "hypothesis": "matching_outputs_prove_internal_order_and_coefficients_cover_all_ds4_effects",
        "observation": "compensating_swaps_invisible_at_output_independent_q8_scale_sum_controls_required",
        "simulation": result,
        "contract": detail,
        "post_hoc": effect,
        "conditional_fields": ["operand_order", "scale", "sum", "q8"],
        "gpu_rounding_known": False,
        "continuous_graph": False,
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
            "infer_glu_operands_from_output_or_ds4_parity_from_q8_alone",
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
        "required": "connect_packed_gate_up_to_ds4_and_down_before_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "glu245_memory",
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
        parent = p.plan.record(db, "full241_lesson")
        proof = p.plan.record(db, "full241_evidence")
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
        for key in ("glu245_evidence", "glu245_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "glu245_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "glu245_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["audit244.json"] and encode(identity) == encode(INPUTS),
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
