"""CPU dispatch test at the actual linked Q4_K template boundary.

Use a separate TU for the unchanged upstream width selector and fixture.
Resolve the external template only from the inspected object. The observer
records CUDA runtime arguments, never calls a driver and never dereferences
a tensor. This is not a GPU execution certificate.
"""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipeline440_build as pipeline
from . import dream_tail262 as tail
from .dream_match import need

gen = pipeline.gen
MARKER = "-DIRONMULE_V293_OFFLINE=1"
ORIGINAL = "/src/src/ggml-cuda/template-instances/mmq-instance-q4_k.cu"
SOURCE = "src/ggml-cuda/mmq.cu"
TEST = "src/fixture444.cu"
PARENT = "lxmh1"
PLAN = "432e001401edf2ac9016b656ec2001fc4f78d1f4ad3cb5d15a4182fd54e55764"
SELECTOR = "d6da8e430c26fac3ffa1d426c1f1b6a395413fb3b7e40a4997333575ab48f29a"
PRELUDE = "41f89ea20b972b72134ee7a92c9abad6a7a5b03ad8e37dcdef1a2888a11e8acb"
ORIGIN = "eea6ee27bbab8d2fe85f6738231127519e72985f93c0c5a3be914e7b14ecef25"
PANEL = (2, 26, 55, 110, 149, 256, 298)
TOTAL = 512 + len(PANEL) * 29
POSITIVE = (0, 1, 25, 27)


def extract(upstream, locked):
    need(
        sha(upstream) == ORIGIN
        and sha(locked)
        == "45317bf5bc57cbb77f46e3daa2d2dae6840ef7637dd096a07650a3b5eb6ed631",
        "wrong MMQ inputs",
    )
    start = upstream.index(b"static int ggml_cuda_mmq_get_J_best(")
    part = upstream[start : upstream.index(b"void ggml_cuda_mul_mat_q(", start)]
    need(sha(part) == SELECTOR and locked.count(part) == 1, "foreign selector")
    return part


def program(raw):
    need(
        sha(raw["protocol444.md"]) == PLAN and sha(raw["selector444.txt"]) == SELECTOR,
        "different CPU challenge",
    )
    pre = Path(__file__).with_name("dream_down101_launch.cu").read_bytes()
    need(sha(pre) == PRELUDE, "foreign context")
    main = Path(__file__).with_name("dream_pipeline444_launch.cu").read_bytes()
    observer = Path(__file__).with_name("dream_pipeline444_recorder.cpp").read_bytes()
    need(
        main.count(b"mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>") == 1
        and main.count(b"ggml_cuda_mmq_get_J_best(") == 1,
        "wrong host program",
    )
    pre = pre[
        pre.index(b'#include "ggml-cuda/mmq.cuh"') : pre.index(
            b'extern "C" void verify_launch'
        )
    ]
    return pre + raw["selector444.txt"] + main, observer


def recipes(raw):
    pipeline.contract(raw)
    steps = json.loads(raw["steps293.json"])
    need(
        len(steps) == 8
        and sum(s.count(MARKER) for s in steps) == 2
        and sum(s.count(ORIGINAL) for s in steps) == 6,
        "unrecognized compiler",
    )
    shim = [
        [
            ("/src/" + TEST if token == ORIGINAL else token)
            for token in step
            if token != MARKER
        ]
        for step in steps
    ]
    cpu, assemble, link, host = json.loads(raw["begin419b.json"])["args"]
    need(
        cpu.count("/src/main.cpp") == 1
        and link.count("/cpp/host.o") == 1
        and host == ["/bin198/host"]
        and "-fsanitize=undefined,bounds" in cpu
        and "-fno-sanitize-recover=all" in cpu,
        "unexpected CPU toolchain",
    )
    cpu = cpu[:]
    cpu.insert(cpu.index("/src/main.cpp"), "-I/kit/include")
    index = link.index("/cpp/host.o") + 1
    link[index:index] = ["/a.o", "/b.o"]
    return {"fixture": shim, "recorder": [cpu, assemble], "link": link, "probe": host}


def selector(raw):
    base = json.loads(raw["catalog440.json"])
    pipeline.verify(base, raw)
    cuda, cpu = program(raw)
    need(TEST not in base and len(base) == 278, "conflicting test source")
    return {
        "inputs": sha(encode(base | {TEST: sha(cuda)})),
        "launch": sha(cuda),
        "observer": sha(cpu),
        "recipe": sha(encode(recipes(raw))),
        "prelude": PRELUDE,
        "choice": SELECTOR,
        "plan": PLAN,
    }


def arm_config(arm):
    if arm == PARENT:
        return 8, 28960, gen.previous.symbol(PARENT)[6:]
    rule = gen.path(arm)
    return rule.local.width, rule.allocation, gen.symbol(arm)[6:]


def standard(raw):
    need(
        sha(raw["unused410.json"]) == pipeline.MATERIAL["unused410.json"],
        "different control functions",
    )
    baseline = json.loads(raw["unused410.json"])
    answer = {}
    for width in (16, 8):
        prefix = (
            f".text._Z9mul_mat_qIL9ggml_type12ELi{width}ELb0EL9ggml_prec30ELb1ELb0EE"
        )
        # The old inventory labels the width-eight fused control as routed.
        if width == 8:
            need(
                prefix == tail.ROUTED
                and "routed" in baseline
                and not any(k.startswith(prefix) for k in baseline),
                "missing original route",
            )
            name = ".text." + answer[16].replace("ELi16E", "ELi8E")
            need(name.startswith(prefix), "width signature")
        else:
            (name,) = [k for k in baseline if k.startswith(prefix)]
        answer[width] = name[6:]
    return answer


def cases():
    """Token count is the joint prompt size before the eight expert routes."""
    for n in range(1, 513):
        for fault in range(30 if n in PANEL else 1):
            yield n, fault


def planned(n, fault, specialization):
    need(
        type(n) is int
        and type(fault) is int
        and 1 <= n <= 512
        and 0 <= fault <= 29
        and (fault == 0 or n in PANEL)
        and type(specialization) is int
        and specialization in (8, 16),
        "unregistered shape",
    )
    automatic = 8 if n <= 256 else 16
    width = 24 - automatic if fault == 26 else automatic
    grid = (8 * n + width - 1) // width + 256 + int(fault == 23)
    hit = (
        fault in POSITIVE
        and width == specialization
        and ((width == 8 and 2 <= n <= 256) or (width == 16 and n == 298))
    )
    return automatic, width, grid, hit


def inspect(raw, arm, transcript):
    width, space, symbol = arm_config(arm)
    control = standard(raw)
    need(
        type(transcript) is bytes
        and b"\r" not in transcript
        and 0 < len(transcript) <= 1 << 20,
        "bad dispatch transcript",
    )
    lines = transcript.decode("ascii").splitlines()
    need(len(lines) == TOTAL, "incomplete dispatch")
    accepted = []
    fired = 0
    for (n, test), line in zip(cases(), lines, strict=True):
        auto, chosen, x, hit = planned(n, test, width)
        allocation = space if hit else (40992 if chosen == 8 else 42048)
        entry = symbol if hit else control[chosen]
        fields = (
            n,
            test,
            auto,
            chosen,
            x,
            129,
            x,
            8,
            1,
            32,
            8,
            1,
            allocation,
            int(test == 27),
            entry,
        )
        need(
            line == " ".join(str(a) for a in fields),
            "wrong selection, grid, shared capacity or stream",
        )
        if hit:
            fired += 1
            if test == 0:
                accepted.append(n)
    need(transcript.endswith(b"\n"), "truncated dispatch")
    return {
        "calls": TOTAL,
        "specialized": fired,
        "fallback": TOTAL - fired,
        "unmodified_rows": accepted,
        "field_controls": TOTAL - 512,
        "width": width,
        "space": space,
        "symbol": symbol,
        "digest": sha(transcript),
        "actual_device": False,
        "service_qualification": False,
    }
