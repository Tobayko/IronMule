"""Retain separate archived clocks, SM86 build identities and simulation results."""

import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_ds230 as clocks
from . import dream_ds231 as emitter
from . import dream_ds232 as oracle
from . import dream_quant229_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
PARENT = "2ded979c0d7aa8e57fbdd5fcf65062aadcdfda3b8973fa026add0f8a0dc13557"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in ("equality228.json", "ranks201.bin", "source201.json", "reference.json")
}
PINS = {
    "lesson229.json": "09b780a37a92d3fa13b51b266f481730a3409da5c71c82ec73adf155da1fad84",
    "pre230.md": "239fd4182dcb8e15f2e9dedd7b3251b7598e84bc4259183c4ace5b85e5d96e49",
    "reader-at-freeze.py": "92e545d07aea34aaf5a6a0ec153243285e65fc873f1ff9b5f3b4fdea81e6a626",
    "device173.json": "0d2a9936e034ee05c9b05076e74a543ba9fc0094a5cd0ec1768270bc72229a1b",
    "profile189.json": "875c37b5aed648d09a1130074c2db02b52aa5cff7b3c62d5740c3f4c624eed8b",
    "inventory230.json": "476c0cedc2c20e1d888b9845abf0eefc8f82f9f2e51d5d591d48fd195e7cf428",
    "quantize.cu": "57f9d28b6c41d98119b4ff54c5d2ebdfe827b8d8e580156ebdf2f233fa06172a",
    "mmq.cuh": "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89",
    "quantize.cuh": "d51deabea864d217c65d3741f4dd5ffe7df787a7b1be1bca585871337fe97f2a",
    "ggml-license.txt": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    "ds.cu": "ce09264b6b354b3622b03903282bfc79abb0d983dfb4ae1fdf891d8f3abfb07a",
    "ds.cpp": "1de6965fe82992d7d4736c429de926956488828002815950e207228f4731521e",
    "bench_worker.py": "b809d2a8029dc81f817a573ff6ff64aeab216b6b905c94ba9fa93fd03946daf9",
    "bench_build.py": "79ae725e78e39d4c834a8d8018fb8f2fd9515571912914ba6ddab29573c96366",
    "kernel.s": "9ec3ac6ad3417a3b28dc93684708299b448ce9aa0899b32f3e03af0393d062fb",
    "cc-monitor.txt": "18f34d32c6427384c1507fda3109bbf19f99e1d943e1de843c3579aa2dab332a",
    "as-monitor.txt": "4d4968fb9cb0f7f6612048e9063b67c8aec6c93a3fd5d22790a14eac94b345b4",
    "link-monitor.txt": "c1a752dc240ef96bea5ef3fbe1a7207de6b14b18f834d0d97dd1c6d3372f2158",
    "object.json": "388b8cfca924c4fdb444d13136f8f6b4369cc4814c896c33d170641a51aa7a0f",
    "image.json": "7bfc4468c456e92614e7466a6acd818dad41ce5ec7b9c2ff4888db1eb64f419e",
    "rtc.py": "682402176c36fb9f94c7ed42ae6869605be50ad3608d14b88df3cba2cb92b21f",
    "rtc-monitor.txt": "ad5c1e161e7a316e01706c24dc65331537f517255d4cc2ce3017b203fe973f2a",
    "gpu-monitor.txt": "6f9f5feccff1627d6546f56393ad23b2f629dfd689915f2fef4b7dd0b7383551",
    "rtc.json": "dcdee858ec506213b07ac474838f1f935e85ea9056739ea303d5676f0999bc87",
    "gpu.json": "cb313cbd24c394fe5cd7c2fd8707861cb2e4e51783a60c800b4ac9d2c1e93674",
    "assembler.log": "45c5569e339d5676d35967580d11d3a654c85f53892857992716610b64922fea",
    "ds.ptx": "db8e3eb5e99a810cb9d1049877cf602bf8a78dafa9ebf75b427924e7bb01f621",
    "sm86-header.bin": "475054631baa5be75bb684a7345b700247d181281af9426dbdf5ce92964525aa",
    "freeze.json": "76f69d30af8f57aa4890c9315ed99c0f4238d922fdc502c10e6e2d7ac94848fe",
    "start.json": "f5009c195fae789103b09ceb226423394c03d72880a75b05c70dab88dcc1e518",
    "actual.bin": "7a3e9161f1804401ebcd8617d2e80c48db30b897474932466ea70c3611d3361b",
    "receipt.json": "8b53777117b4730bbf309b80f51275c2328b806a1a6526d9ee28ae5ffd83f3d0",
    "end.json": "3aafd6509168fb5f5006b869d6ebf7e7f9abfd6166fb126e9042988a4fcccb2d",
    "audit232.json": "2541a04ae7f764ee1e2597ef5a6c830f3e85c642ea507afa8a3fa9e97b84bc70",
    "post232.md": "e1ba637a32b6816485000faf4924a775d2a54267d8a4012b90c608233c2f736e",
    "ggml-cmake.txt": "ea76b54425e6c2e5a22c2378fcf3b337729c7e472cc439a1a7ce75b9d5d1a129",
    "fast_check.py": "e81dff70ad5b6a0780dd15f9cfe81e444d02622b5d78b13f675317ac082bec81",
    "fast-monitor.txt": "0850e86c913c922f8389d99e57349cb2e1d63b85c6fae331cb4fba94a6da6ebf",
    "fast.ptx": "f47f3518c16c9762cedd01ab61d88b4c1523292829e1bcf95b18018085c2d398",
    "fast.json": "5d5b3c571d1ea81d5163a410b4b351e9d19c802aaaf69eab736ee7644137da12",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_ds231.cpp": "a01db99a2db0f48fe8e9cc55fedd7176647058065568ca8538a0a0a9bb2724f1",
    "tests/engine/test_dream_ds230.py": "c991488ffae67c437efd5c2a80eaca872414abd03e15df5b77971e97fa84b9ca",
    "tests/engine/test_ds233_modes.py": "f31bfbae89717f0948154256aaa593644160977fc17e05f2b7bf39e8638e3d58",
    "lab/portable_gpu/cuda_check.py": "351e16878e3be25218a93af9a731cad68556376784304d04fd1405203ea46f3f",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


def verify_archives(raw, profile, files):
    prior.verify_archives(raw, profile, files)
    need(
        digest(clocks.inventory(profile, raw)) == PINS["inventory230.json"],
        "different profile",
    )


def mode(ptx):
    cuda_check._check_ptx(ptx, 86)
    parts = re.split(rb"\.visible \.entry (\w+)\(", ptx)
    need(tuple(x.decode() for x in parts[1::2]) == emitter.ENTRIES, "entry list")
    result = {}
    for name, part in zip(emitter.ENTRIES, parts[2::2], strict=True):
        counts = {
            k: part.count(k.encode())
            for k in (
                "shfl.sync.bfly.b32",
                "div.rn.f32",
                "div.approx.ftz.f32",
                "cvt.rn.f16.f32",
                ".ftz.",
            )
        }
        need(
            counts["shfl.sync.bfly.b32"] == 6 and counts["cvt.rn.f16.f32"] >= 2,
            "missing exchanges or scales",
        )
        result[name] = counts
    return result


def compare_builds(default, fast):
    a = mode(default)
    b = mode(fast)
    need(
        all(row["div.rn.f32"] == 2 and row[".ftz."] == 0 for row in a.values())
        and all(row["div.approx.ftz.f32"] == 2 and row[".ftz."] for row in b.values()),
        "unresolved compiler contrast",
    )
    return {"precise": a, "fast": b, "transfer_allowed": False, "gpu_numerics": None}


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

    parent = parse("lesson229")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["equality228.json"]
        and parent["next"] == "pause"
        and parent["max_proposals"] == 0
        and not any(parent[k] for k in p.plan.DENY),
        "stale guidance",
    )
    inventory = parse("inventory230")
    rows = parse("profile189")
    need(
        all(PINS.get(k, INPUTS.get(k)) == clocks.history.PINS[k] for k in clocks.FILES)
        and inventory["profile"] == clocks.observed.reader.cov.PROFILE
        and inventory["null_groups_seen"] is None
        and inventory["ttft_bound"] is None,
        "different archive",
    )
    for group, select in (
        ("55+55", lambda n: n == 110),
        ("55", lambda n: n == 55),
        ("other", lambda n: n not in (55, 110)),
    ):
        need(
            clocks.partition([row for row in rows if select(row["width"])])
            == inventory["time"][group],
            "different partition",
        )

    device, host = emitter.generate(raw)
    need(device == raw["ds.cu"] and host == raw["ds.cpp"], "different derivation")
    frozen = parse("freeze")
    obj, image = parse("object"), parse("image")
    code = (
        "dream_ds231.cpp",
        "dream_ds230.py",
        "dream_ds231.py",
        "dream_ds232.py",
        "cuda_check.py",
    )
    original = raw["reader-at-freeze.py"]
    current = Path(oracle.__file__).read_bytes()
    need(
        current
        == original.replace(b"import numpy as np\n", b"import numpy as np\n\n", 1),
        "different verifier",
    )
    need(
        frozen["files"]
        == {
            k: sha(
                original
                if k == "dream_ds232.py"
                else Path(__file__).with_name(k).read_bytes()
            )
            for k in code
        }
        and frozen["image"] == image["digest"]
        and frozen["obj"] == obj["digest"]
        and frozen["library"]
        == {"/libs/libcrypto.so.3": parent["cpu_libraries"]["/libs/libcrypto.so.3"]}
        and frozen["driver"] == PINS["bench_build.py"]
        and frozen["sandbox"] == PINS["bench_worker.py"]
        and frozen["design"] == PINS["pre230.md"]
        and frozen["source"] == PINS["ds.cpp"]
        and obj["assembly"]["digest"] == PINS["kernel.s"]
        and obj["assembly"]["bytes"] == len(raw["kernel.s"]),
        "different simulation build",
    )
    for k in ("cc", "as", "link", "rtc", "gpu", "fast"):
        prior.prior.prior.supervisor.validate(raw[k + "-monitor.txt"], 0, [])
    rtc, fast, gpu = map(parse, ("rtc", "fast", "gpu"))
    compiler = rtc["compiler"]
    need(
        compiler["/ds.cu"] == PINS["ds.cu"]
        and compiler["/rtc.py"] == PINS["rtc.py"]
        and compiler["/cuda_check.py"] == frozen["files"]["cuda_check.py"]
        and rtc["ptx"] == PINS["ds.ptx"]
        and fast["ptx"] == PINS["fast.ptx"]
        and fast["compiler"] == compiler | {"/cuda_check.py": PINS["fast_check.py"]}
        and fast["plan"] == PINS["post232.md"]
        and frozen["gpu"] == gpu["binary"]
        and b"set(CUDA_FLAGS -use_fast_math -extended-lambda)" in raw["ggml-cmake.txt"]
        and min(x["ns"] for x in (rtc, fast, gpu, obj, image)) > 0,
        "unbound GPU build",
    )
    cuda_check._check_cubin(raw["sm86-header.bin"], 86)
    targets = re.findall(
        rb"Compiling entry function '([^']+)' for '([^']+)'", raw["assembler.log"]
    )
    need(
        sorted(targets) == sorted((n.encode(), b"sm_86") for n in emitter.ENTRIES),
        "different target",
    )
    options = b'(C.c_char_p * 2)(f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++17")'
    altered = options.replace(b"* 2", b"* 3")[:-1] + b', b"--use_fast_math")'
    need(
        Path(cuda_check.__file__).read_bytes().replace(options, altered)
        == raw["fast_check.py"],
        "different flags",
    )
    contrast = compare_builds(raw["ds.ptx"], raw["fast.ptx"])
    start, run, end = map(parse, ("start", "receipt", "end"))
    prior.prior.prior.supervisor.validate(
        run["monitor"].encode(), run["exit"], run["orphans"]
    )
    data = oracle.menu(frozen["image"])
    need(
        start
        == {
            "freeze": PINS["freeze.json"],
            "menu": sha(data),
            "bytes": len(data),
            "response": oracle.EXTENT,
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
    result = oracle.audit(raw["actual.bin"], frozen["image"])
    need(digest(result) == PINS["audit232.json"], "different simulator result")
    return parent, inventory, result, contrast, frozen, end


def diagnose(reports):
    parent, inventory, result, contrast, frozen, end = reports
    need(
        result["different_blocks"]
        == result["few_different_bytes"]
        == result["service_labels"]
        == 0
        and not result["gpu_executed"]
        and not result["qualifies"]
        and not contrast["transfer_allowed"],
        "inconsistent simulation",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["audit232.json"],
        "level": "archived_sm86_launches_and_isolated_cpu_simulation",
        "hypothesis": "finite_inverse_guard_can_preserve_ds4_layout_under_precise_math",
        "observation": "matching_host_layout_does_not_cover_fast_math_ftz_or_confirm_device_inputs",
        "archive": inventory,
        "simulator": result,
        "compilation": contrast,
        "source": PINS["ds.cu"],
        "cubin": frozen["gpu"],
        "image": frozen["image"],
        "worker_process_ns": end["process_ns"],
        "model_answers": None,
        "isolated_only": True,
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_fast_math_equivalence_from_precise_ds4_simulation",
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
        "required": "audit_mmq_matrix_work_and_operand_reuse_bounds_before_any_device_search",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "ds233_memory",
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
        parent = p.plan.record(db, "quant229_lesson")
        proof = p.plan.record(db, "quant229_evidence")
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
        for key in ("ds233_evidence", "ds233_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "ds233_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "ds233_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["audit232.json"] and encode(identity) == encode(INPUTS),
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
