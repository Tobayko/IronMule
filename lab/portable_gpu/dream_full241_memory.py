"""Require full-K panel parity under each explicit rounding contract. No transfer."""

import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_full238 as plan
from . import dream_full239 as emitter
from . import dream_full240 as judge
from . import dream_mma237_memory as prior
from . import dream_packet214_worker as supervisor
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
PARENT = "7f97c39f9caac28a92cda5ae6214b4d072291e915f788e609ac3f63cf1fe544c"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "audit236.json",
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
    "lesson237.json": "be5aad16e7f48604e0eca8eeb8b0f76927604a7c6565ebd77fca727732737e6c",
    "pre238.md": "751ba46bce74061a4348d86f4f01afb30f1feb2d5eb6ab1ed0f335aaef4ac4a3",
    "stock239.json": "1598d8d1ca866370c4aff5b852c853aa2ba74da0d74e85c192aed8b86e8c9e2a",
    "mma.cu": "9fde7d6d391c15755edab369a1ef5037f1924cd2c72414a7440c2d13ecd7f1fd",
    "mma.cpp": "679fdce51e3608f51ef816da35e979d87c7ef73aeca82af9e96fd4782112fda6",
    "bench_worker.py": "d93a2b1c7db521bd0a52957c49251e2e7e9f003805b86e551c8d7dd87b0bfe4e",
    "bench_build.py": "7224105d4b6a5d2735392d9c929ff18ad91809c9c056c3d04a816c9ee44ba681",
    "kernel.s": "8d3541bda26a83987a501245a7633a4a8db408f107e6dcde56e31c317f814661",
    "cc-monitor.txt": "afa01a381dcf726cef0a09b3e9c1370f3f300e33736dd2f9e6a4cf4bb53a6fa8",
    "as-monitor.txt": "9bab12c440d96ec5288c3e7da892c37de1f8a1804f5f561bc8443e13f7cd2c06",
    "link-monitor.txt": "126bf3c1f11f34de1981d4d5f4875f6c5dd2ce2151be852fda8ee0df673c83fb",
    "object.json": "59efd5d5eaf7eaf47412e31a55c4b970c0e86f13a8e4515fbda69391ea85e600",
    "image.json": "84b03176fe5c7643c1d7b83189555ca83d6e799e02e07235dfc6d730eea84ec9",
    "rtc.py": "d8d82c2d745ca847843f25911ee28416cb01c7a9e758581ec2ae05924a1fbcee",
    "rtc-monitor.txt": "de7bda1c5746771e9aec0d7c4f3f8764214022c6e12e2bd737b1a87ff92da0af",
    "gpu-monitor.txt": "daa0759bcdbbc63e5d030b36f400a12bbf1574e319f960d8f6e93f220d64f906",
    "rtc.json": "f74b21d29803401c76d9c04b110e33329aca2269ff391b97e9b5738e08e8e711",
    "gpu.json": "683b14fa64ef562269f86288abdf7f8156622875ea0487d34e3123c96274800c",
    "assembler.log": "6336f10091aafaea5b9d096ab39a1775ab5623350dc2f73c0e3ba0d9ad3ba454",
    "mma.ptx": "aa7d0768514ba4b864ccc94a10eb27945a9f75618aca58811aa646aade192197",
    "sm86-header.bin": "f4b7c9c37105959d65e150d7858fa0be9732f419f5f1014e699aae9df44b27cd",
    "instructions239.json": "886c55724baef03e82bb074f93537dfc5a7601ed3ae089610b11c767519e8224",
    "freeze.json": "f97887c655cf76ec1293d698ef14f4abdc87163628c3ac134bc8fa5719b281e4",
    "panels240.json": "71b7f6267de287a62ece95cac3f4166c0685cf050391e5cd8d010dae6e7013b2",
    "start.json": "6e1592fd75b692126b57b4eff3713a3551105ddf28d248e0a972f20d6ca3ffd1",
    "actual.bin": "897fe64f847bb91c0c8b0617580d12e858db877024f9f9c8765897d8f2fa0136",
    "receipt.json": "c4db0b0e6d202703144cc7369297091fad196c5efa0897927bd6185f2f87547e",
    "end.json": "ec136098b4dca50fc34578acc819bac1ae3c17901fda63bc4a2203c9f4c36c28",
    "audit240.json": "79ce2badedac10e1b47c2d5e81b3ecd524f021cd06f8ea6cd8eb6cc898cb6543",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_full239.cpp": "b2fa40bdcce0b88535c8e78c67327fc14ca7c9c8892b372d24df2df721fb56c8",
    "tests/engine/test_dream_full238.py": "8ed3bfea5441f9db968e38232fb9136609bfaac27d75eb12ca29977640111692",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


def row_contract(shared, stock):
    """Check the internal ABI before the inverse output permutation.

    This is a source witness. An end-to-end hash cannot detect a symmetric
    mistake in the loader and writer. No generated expressions are evaluated.
    """
    header, output, _loop = stock["mmq.cuh"]
    need(
        "GGML_CUDA_MMQ_FUSION_ROWS = 8;" in header
        and "(i / R) % 2 == 0 ? x : x_gate" in header
        and "gate = sum[sum_index + tile_C::ne/2]" in output
        and "glu_op, gate, up," in output,
        "wrong upstream ABI",
    )
    mask = re.findall(
        r"^FN int row_arg\(int bits,int row\)\{return bits==4 \? \(row\^([0-9]+)\):row;\}$",
        shared,
        re.MULTILINE,
    )
    need(
        len(mask) == 1
        and shared.count("row_arg(") == 2
        and "return w+((16*e+row_arg(bits,row))*(bits==4 ? 8:2)+k/8)*(bits==4 ? 144:176);"
        in shared
        and "const U *p=block(w,bits,e,lane/4+8*(l%2),k);" in shared
        and "advance(s[l],block(w,bits,e,lane/4+8*(l/2),k)," in shared,
        "unrecognized panel mapping",
    )
    for lane in range(32):
        for slot in range(4):
            up = slot < 2
            row = lane // 4
            argument = row + 8 if up else row
            for half in range(2):
                word = 2 * half + int(not up)
                weight = row + 8 * (word % 2)
                scale = row + 8 * (slot // 2)
                need(
                    weight == scale and weight ^ int(mask[0]) == argument,
                    "wrong internal row",
                )
    return "source_only_up_then_gate_before_scatter"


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

    parent = parse("lesson237")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["audit236.json"]
        and parent["next"] == "pause"
        and parent["max_proposals"] == 0
        and not any(parent[k] for k in p.plan.DENY),
        "stale guidance",
    )
    need(
        parse("inventory230")["time"]["55+55"]["per_role"] == 468
        and parent["required"]
        == "check_full_k_paired_integer_scaling_and_gate_row_identity_before_transfer"
        and parent["mma_per_active_j8"] == {"q4": 4096, "q5": 2048},
        "different geometry",
    )
    device, host = emitter.generate(parse("stock239"))
    need(device == raw["mma.cu"] and host == raw["mma.cpp"], "different diagnostic")
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_mma235.cpp",
        "dream_full238.py",
        "dream_full239.py",
        "dream_full239.cpp",
        "dream_full240.py",
        "cuda_check.py",
    )
    need(
        frozen["files"]
        == {k: sha(Path(__file__).with_name(k).read_bytes()) for k in code}
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"] == {"/libs/libcrypto.so.3": prior.prior.prior.plan.CRYPTO}
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["design"] == PINS["pre238.md"]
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
    need(targets == [(b"im_full", b"sm_86")], "different target")
    ptx = emitter.inspect_ptx(raw["mma.ptx"])
    ptx["layout"] = row_contract(emitter.SHARED, parse("stock239"))
    left, right = ptx["a_operands"]
    middle = raw["mma.ptx"].decode().split(emitter.old.OP)[1].split(";", 1)[1]
    need(
        digest({k: v for k, v in ptx.items() if k != "layout"})
        == PINS["instructions239.json"]
        and left == right
        and not any(re.search(reg + r"\b", middle) for reg in left),
        "different fragment",
    )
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
        and digest(rows) == PINS["panels240.json"]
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
    need(digest(result) == PINS["audit240.json"], "different simulator result")
    return parent, result, ptx, frozen, end


def diagnose(reports):
    parent, result, ptx, frozen, end = reports
    groups = result["groups"]
    need(
        result["cases"] == plan.NCASES
        and result["device_time"] is None
        and result["model_answers"] is None
        and not result["qualifies"]
        and result["training_labels"] == 0,
        "inconsistent simulation",
    )
    for mode, cases, n in (("equal", 6, 880), ("mixed", 6, 416), ("synthetic", 2, 880)):
        for bits in (4, 5):
            item = groups[f"{mode}_q{bits}"]
            keys = {"fma_vs_split", "reverse", "late_half", "no_min", "rounded_ds_sum"}
            if bits == 4:
                keys.add("swapped")
            need(
                item["cases"] == cases
                and item["pairs"] > 0
                and item["values"] == 16 * cases * n
                and item["checked"] == 4 * item["values"]
                and item["differences"] == 0
                and set(item["sensitivity"]) == keys
                and all(0 < v <= item["values"] for v in item["sensitivity"].values()),
                "invalid controls",
            )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["audit240.json"],
        "level": "archived_cpu_routes_synthetic_packed_panel_cpu_simulation",
        "hypothesis": "integer_agreement_suffices_for_full_k_float_parity",
        "observation": "paired_equal_within_rounding_contract_but_changing_contraction_changes_bits",
        "simulation": groups,
        "split_vs_fused_changes": sum(
            g["sensitivity"]["fma_vs_split"] for g in groups.values()
        ),
        "gpu_rounding_known": False,
        "glu_checked": False,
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
            "derive_full_k_or_token_parity_from_integer_or_host_results",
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
        "required": "check_glu_input_order_and_full_output_coverage_before_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "full241_memory",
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
        parent = p.plan.record(db, "mma237_lesson")
        proof = p.plan.record(db, "mma237_evidence")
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
        for key in ("full241_evidence", "full241_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "full241_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "full241_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["audit240.json"] and encode(identity) == encode(INPUTS),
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
