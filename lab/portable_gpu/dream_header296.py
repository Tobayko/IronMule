"""Reproduce the isolated header experiment, with no toolchain or GPU access."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bank281 as prior
from . import dream_header294 as proof
from . import dream_header295 as host
from .dream_match import need

plan = proof.plan
emit = host.emit
get = prior.get
expand = plan.audit.expand

EMPTY = sha(b"")
SEAL = {
    "begin293.json": "1b790cddeee6121082c8b6143602c2395d82bd3d0138cc301406043f5de2e082",
    "begin295.json": "c7efa2096dcebbc002a534d7c01db1b6d5eab1e9817b65225edd5ef764e11302",
    "images294.json": "162e6589e2011820f6fa4028a39f01ec5d22337746a0d6a53af4d583d2ff77b5",
    "signatures296.json": "3423ade929858b611395ec3bed6840ef9232917b3a8d51831f9720060c1df8f9",
    "steps293.json": "80515da5a86d32dac7171913f8d28ed74ba72c18eabfacb0fcb58880e92dd7ec",
    "pre294.md": "3575ee13e8355e913f95a9954cef4c5b0d3e81314ab93449be53e53d71b3caf7",
    **{
        k: prior.SEALED[k]
        for k in ("begin261.json", "expected278.json", "direct251.py", "launch254.txt")
    },
}


def evidence(bundle):
    raw = dict(bundle)
    records = get(raw, "sessions296")
    need(len(records) == 13 and not set(records) & set(raw), "session identity")
    for key, datum in records.items():
        raw[key] = encode(datum) + b"\n"
    return raw


def _events(raw):
    monitors = get(raw, "monitors296")
    need(
        len(set(monitors.values())) == len(monitors) == 31, "duplicate or missing child"
    )
    duration = {}

    def accept(record, tag, command, out=EMPTY):
        need(tag in monitors and tag not in duration, "changed child")
        report = monitors[tag].encode()
        plan.audit.monitor.validate(report, record["status"], record["children"])
        need(
            record["tag"] == tag
            and record["monitor"] == sha(report)
            and record["stdout"] == out
            and record["stderr"] == sha(b"")
            and record["argv"] == sha(encode(command))
            and type(record["elapsed_ns"]) is int
            and 0 < record["elapsed_ns"] < 121_000_000_000,
            "inconsistent worker",
        )
        duration[tag] = record["elapsed_ns"]

    return accept, duration


def translations(raw, design, accept):
    state = get(raw, "begin293")
    args = get(raw, "steps293")
    stock = expand(raw["stock293.z"])
    need(
        sha(stock) == state["stock"]
        and state["study"] == plan.PLAN
        and state["policy"] == sha(raw["policy292.json"])
        and len(args) == 8
        and state["launcher"] == SEAL["launch254.txt"]
        and state["supervisor"] == SEAL["direct251.py"],
        "different code generation",
    )

    def command(cmd):
        return [
            "/usr/bin/python3",
            "-I",
            "-B",
            "-c",
            raw["launch254.txt"].decode(),
            json.dumps(cmd),
        ]

    kit = get(raw, "images294")
    signatures = get(raw, "signatures296")
    paths = {}
    assemblies = get(raw, "asm294")
    need(
        kit["study"] == SEAL["pre294.md"]
        and kit["kit"]
        == "250ebe97dd86617574a30daf8d8ee433e6c5d9d10bafff922078779d1ba36073"
        and kit["argv"] == ["-b", "SM86", "-hex", "-ndf", "/obj"],
        "different disassembler",
    )
    for i, (arm, step) in enumerate(zip(plan.ARMS, assemblies, strict=True)):
        image = kit["images"][arm]
        signature = signatures[arm]
        tag = arm + "a"
        src = emit.generate(stock, raw, design, arm)
        entry = expand(raw["entry-" + arm + ".z"])
        built = get(raw, "built-" + tag)
        spent = get(raw, "spent-" + tag)
        details = state["sources"][arm]
        need(
            details["header"] == sha(src)
            and details["recipe"] == sha(encode(args))
            and built["arm"] == arm
            and built["begin"] == SEAL["begin293.json"]
            and spent == {"arm": arm, "begin": built["begin"]}
            and not built["device_execution"]
            and image["image"] == built["cubin"] == signature["image"]
            and image["unchanged"] == 128
            and signature["registers"] == image["registers"]
            and signature["code"] == image["code"]
            and signature["parameters"] == 9
            and signature["extent"] == 60
            and image["section"] == emit.symbol(arm) == ".text." + signature["name"]
            and entry.startswith(b".entry " + signature["name"].encode() + b"(")
            and image["entry"] == sha(entry)
            and b".local" not in entry,
            "wrong translation",
        )
        for j, (cmd, event) in enumerate(zip(args, built["stages"], strict=True)):
            accept(event, tag + str(j), command(cmd))
        asm = expand(raw["sass-" + arm + ".z"])
        accept(step, "ins" + str(i), command(["/kit/nvdisasm", *kit["argv"]]), sha(asm))
        doc = proof.analyze(asm, image, arm, design)
        need(
            doc["requests"] == design["comparisons"][arm]
            and entry.count(b"shfl.sync") == doc["shuffles"]
            and entry.count(b"cp.async.cg") == 5
            and entry.count(b"bar.sync") == 2
            and entry.count(b"mma.sync.") == 8
            and entry.count(b"ldmatrix.") == 4,
            "wrong asynchronous or reduction pattern",
        )
        paths[arm] = doc
    need(
        paths == get(raw, "physical294")
        and len({v["origins"] for v in paths.values()}) == 1,
        "different physical provenance",
    )
    return paths


def numeric(raw, design, accept):
    source = host.program(
        Path(__file__).with_name("dream_bank279.cpp").read_bytes(), raw, design
    )
    layouts = get(raw, "policy274")
    need(
        layouts
        == emit.cuda.search.plan(raw["inventory230.json"], raw["attest271.json"]),
        "different shared layout",
    )
    warp = host.warp(
        layouts, tuple(raw["entry-" + k + ".z"] for k in ("expanded", "permuted"))
    )
    state = get(raw, "begin295")
    built = get(raw, "built295")
    measured = get(raw, "measured295")
    expected = get(raw, "expected278")
    args = get(raw, "begin261")["args"]
    idx = args[0].index("-O2")
    args[0][idx:idx] = ["-mf16c", "-mavx2", "-mfma", "-ffp-contract=off"]
    need(
        state
        == {
            "source": sha(source),
            "header": sha(warp),
            "args": args,
            "oracle": SEAL["expected278.json"],
            "supervisor": SEAL["direct251.py"],
            "rule": SEAL["pre294.md"],
        }
        and all(state[k] == built[k] for k in state)
        and source == expand(raw["generated295.z"])
        and get(raw, "spent295")
        == {
            "image": built["binary"],
            "menu": expected["vectors"],
            "expected": expected["answer"],
        }
        and measured["actual"] == expected["answer"]
        and measured["length"] == expected["bytes"] == 2654208
        and not expected["device"]
        and not expected["qualified"]
        and len(expected["records"]) == 72,
        "incorrect host witness",
    )
    asm = expand(raw["assembly295.z"])
    for arm in plan.ARMS:
        need(
            any(
                b"call" in line and emit.name(arm).encode() in line
                for line in asm.splitlines()
            ),
            "missing call in host listing",
        )
    for i, (command, step) in enumerate(
        zip(args, [*built["stages"], measured["stage"]], strict=True)
    ):
        accept(
            step, "cpu" + str(i), command, measured["actual"] if i == 3 else sha(b"")
        )
    return {
        "visits_per_arm": 72 * 8 * 8 * 256,
        "different_layouts": 1,
        "values": expected["bytes"] // 4,
        "answer": expected["answer"],
        "calls": 72,
        "paths": 2,
        "device": False,
    }


def audit(bundle):
    raw = evidence(bundle)
    need(all(sha(raw[k]) == digest for k, digest in SEAL.items()), "foreign experiment")
    design = plan.plan(raw)
    need(design == get(raw, "policy292"), "changed plan")
    accept, durations = _events(raw)
    gpu = translations(raw, design, accept)
    cpu = numeric(raw, design, accept)
    need(len(durations) == 31, "open workers")
    return {
        "static": gpu,
        "arithmetic": cpu,
        "workers": len(durations),
        "worker_ns": sum(durations.values()),
        "build_ns": {
            arm: sum(durations[arm + "a" + str(i)] for i in range(8))
            for arm in plan.ARMS
        },
        "performance_ns": None,
        "gpu_run": False,
        "service": False,
        "new_cost_usd": 0,
        "activation": False,
        "g2": False,
    }
