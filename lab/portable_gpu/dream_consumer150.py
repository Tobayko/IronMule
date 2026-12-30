"""Reproduce the CPU witness using only exact upstream and wrapper bytes."""

import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_fixup149 as f
from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from .dream_match import need

PINS = {
    "ggml/src/ggml-cuda/common.cuh": "6f5c60a103f55b2cfe0019582ccd0cc8154a53b35d2968a17b193dd065616d3c",
    "ggml/src/ggml-cuda/mmq-config-ampere.cuh": "6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408",
    "ggml/src/ggml-cuda/mmq.cu": "eea6ee27bbab8d2fe85f6738231127519e72985f93c0c5a3be914e7b14ecef25",
    "ggml/src/ggml-cuda/mmq.cuh": "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89",
    "ggml/src/ggml-cuda/quantize.cu": "57f9d28b6c41d98119b4ff54c5d2ebdfe827b8d8e580156ebdf2f233fa06172a",
    "src/llama-graph.h": "3b307f7b39dde2e22e535e733e1424893986dade87a21e67162142284891db63",
    "src/models/qwen35moe.cpp": "09b895f635830ae17f5fa8f4a7bd1bb5e18483efbc01e5da73768230ae8d9a25",
}
FLAGS = [
    "-std=c++20",
    "-O1",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-D_GLIBCXX_ASSERTIONS",
    "-fsanitize=undefined,bounds",
    "-fno-sanitize-recover=all",
]


def extract(src):
    need(
        __debug__
        and type(src) is bytes
        and sha(src) == PINS["ggml/src/ggml-cuda/mmq.cuh"],
        "foreign kernel",
    )
    a = src.index(
        b"    float sum[J / nwarps]",
        src.index(b"static __global__ void mul_mat_q_stream_k_fixup("),
    )
    b = src.index(b"    __shared__ int ids_dst_shared", a)
    body = src[a:b]
    assert body.count(b"#pragma unroll") == 2
    wrapper = Path(__file__).with_name("dream_fixup150.cpp").read_bytes()
    assert (
        sha(wrapper)
        == "34ad0898478531bb2173f30855037ded69fd6e08e200ab47a4df61770250bf3c"
    )
    program_bytes = wrapper.replace(
        b"    // PINNED_DENSE_BODY", body.replace(b"#pragma unroll", b"")
    )

    need(
        sha(program_bytes)
        == "11f40150424606379e9ec9db81288cca819bdab37f85d2fe188a0bceeb8e8a4c",
        "changed instrument",
    )
    return program_bytes


def exercise(src):
    program_bytes = extract(src)
    data_in = f.schedule()
    need(
        sha(data_in)
        == "e6104aa99c25972f063147d8cf45851513b7468d78941ea36160a97781e031dc",
        "changed schedule",
    )
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        base = Path(temp)
        program = base / "main.cpp"
        program.write_bytes(program_bytes)
        schedule = base / "schedule"
        schedule.write_bytes(data_in)
        out = base / "out"
        out.mkdir(mode=0o700)
        with reap.collector() as children:
            p = box.run(
                ["/usr/bin/g++", *FLAGS, "/main.cpp", "-c", "-o", "/out/batch.o"],
                {"/main.cpp": program},
                out,
                timeout=60,
            )
        assert children == [0] and not p.stderr and not p.stdout
        obj = out / "batch.o"
        assert list(out.iterdir()) == [obj] and obj.is_file() and not obj.is_symlink()
        out = base / "linked"
        out.mkdir(mode=0o700)
        gcc = "/usr/lib/gcc/x86_64-linux-gnu/14"
        arch = "/usr/lib/x86_64-linux-gnu"
        with reap.collector() as children:
            p = box.run(
                [
                    "/usr/bin/ld",
                    "--build-id",
                    "--eh-frame-hdr",
                    "-m",
                    "elf_x86_64",
                    "--hash-style=gnu",
                    "-dynamic-linker",
                    "/lib64/ld-linux-x86-64.so.2",
                    "-pie",
                    "-o",
                    "/out/batch",
                    arch + "/Scrt1.o",
                    arch + "/crti.o",
                    gcc + "/crtbeginS.o",
                    "-L" + gcc,
                    "-L" + arch,
                    "/batch.o",
                    "-lstdc++",
                    "-lm",
                    "-lubsan",
                    "-lgcc_s",
                    "-lgcc",
                    "-lc",
                    "-lgcc_s",
                    "-lgcc",
                    gcc + "/crtendS.o",
                    arch + "/crtn.o",
                ],
                {"/batch.o": obj},
                out,
                timeout=60,
            )
        assert children == [0] and not p.stderr and not p.stdout
        exe = out / "batch"
        assert list(out.iterdir()) == [exe] and exe.is_file() and not exe.is_symlink()
        compiled = sha(exe.read_bytes())
        with reap.collector() as children:
            p = box.run(
                ["/batch"],
                {"/batch": exe, "/schedule": schedule},
                timeout=120,
            )
        assert children == [0] and not p.stderr and sha(exe.read_bytes()) == compiled
        return p.stdout, compiled
