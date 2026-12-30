"""Verify direct and Stream-K code in the emitted Q5_K specialization and its caller."""

import shutil
import struct
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_down101_cuda as gen
from .dream_match import need

CUBIN = "dcac35c9b33b3cb8e17f3e5918c80c327ca8355e38d3381b130f9028d3d8fade"
FIXTURES = {
    "dream_down101_launch.cu": "41f89ea20b972b72134ee7a92c9abad6a7a5b03ad8e37dcdef1a2888a11e8acb",
    "dream_down101_recorder.cpp": "16df1d5b21afcba246741c9cf5485206d9bdddf0818a5526d79c7c8bf5c6a6b7",
}
INPUTS = (26, 55, 298, 52, 29, 149)


def native(raw):
    cuda_check._check_cubin(raw, 86)
    need(sha(raw) == CUBIN, "foreign device code")
    table = struct.unpack_from("<Q", raw, 40)[0]
    width, count, index = struct.unpack_from("<HHH", raw, 58)
    need(
        width == 64 and 0 < index < count and table + count * width <= len(raw),
        "section table",
    )

    def section(i):
        start, length = struct.unpack_from("<QQ", raw, table + width * i + 24)
        need(length and start + length <= len(raw), "section bounds")
        return raw[start : start + length]

    strings = section(index)
    text = {}
    for i in range(count):
        pos = table + i * width
        start = struct.unpack_from("<I", raw, pos)[0]
        name = strings[start : strings.index(b"\0", start)].decode("ascii")
        if name.startswith(".text."):
            need(name not in text, "repeated symbol")
            data = section(i)
            text[name] = [sha(data), len(data), raw[pos + 47]]
    need(len(text) == 128, "missing native control")
    programs = {}
    for j in (8, 16):
        for direct in (0, 1):
            start = f".text._Z9mul_mat_qIL9ggml_type13ELi{j}ELb0EL9ggml_prec30ELb0ELb{direct}EE"
            hits = [v for k, v in text.items() if k.startswith(start)]
            need(len(hits) == 1, "missing specialization")
            programs[f"j{j}-" + ("direct" if direct else "stream")] = hits[0]
    need(len({v[0] for v in programs.values()}) == 4, "aliased specialization")
    return {"text_hash": sha(encode(text)), "count": len(text), "functions": programs}


def verify_launch(arm, report):
    need(arm in gen.ARMS, "unknown build")
    expected = []
    for n in INPUTS:
        j = 16 if n == 298 else 8
        columns = n * 8 // j + 256
        for mutation in range(7):
            hit = int(not mutation and n in gen.TARGETS and arm in ("both", f"j{j}"))
            if mutation == 2:
                # The stock sm_86 TU, with a different simulated host capability,
                # selects a non-streaming 64-row geometry. Never launch this test.
                x, y, shared = columns, 32, 20040 if j == 8 else 21096
            else:
                x, y = (columns, 16) if hit else (16 * columns, 1)
                shared = 40992 if j == 8 else 42048
            expected.append([j, columns, hit, x, y, shared])
    need(encode(expected) == encode(report), "launch geometry, shared bytes or symbol")
    return sum(v[2] for v in report)


def verify(report):
    need(
        set(report) == set(gen.ARMS)
        and len({r["object"] for r in report.values()}) == 4,
        "ablation roster",
    )
    old = report["stock"]["device"]
    for arm, r in report.items():
        need(
            r["device"] == old
            and r["embedded"] == CUBIN
            and r["direct"] == verify_launch(arm, r["calls"]),
            "inconsistent build",
        )
    return True


def inspect(root, shim, profile, raw):
    """Read the actual object fatbin and link to a recording runtime, never to CUDA."""
    need(
        all(
            sha(Path(__file__).with_name(k).read_bytes()) == v
            for k, v in FIXTURES.items()
        ),
        "changed recorder",
    )
    run = gen.lab._run
    result = {}
    for i, arm in enumerate(gen.ARMS):
        obj = (root / (arm + ".o")).resolve()
        image = (root / (arm + ".cubin")).read_bytes()
        device = native(image)
        fat = run(
            [
                shutil.which("objcopy"),
                "-O",
                "binary",
                "--only-section=.nv_fatbin",
                obj,
                "/dev/stdout",
            ],
            root,
        )
        need(
            struct.unpack_from("<IHHQ", fat) == (0xBA55ED50, 1, 16, len(fat) - 16)
            and struct.unpack_from("<HHIQ", fat, 16) == (2, 257, 64, len(image))
            and struct.unpack_from("<I", fat, 44)[0] == 86
            and fat[80 : 80 + len(image)] == image
            and fat.count(image) == 1,
            "mismatched object image",
        )
        run(["g++", "launch.o", "recorder.o", obj, "-o", "check-" + arm], shim)
        output = run(["./check-" + arm, str(i)], shim)
        calls = [list(map(int, s.split())) for s in output.splitlines()]
        result[arm] = {
            "calls": calls,
            "direct": verify_launch(arm, calls),
            "object": sha(obj.read_bytes()),
            "device": device,
            "embedded": sha(image),
            "header": sha(gen.generate(raw, profile, arm)),
        }
    verify(result)
    return result
