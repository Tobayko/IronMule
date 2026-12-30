"""One-thread native GGML projection counterexperiment, CPU only.

Verify the GGUF pin and provide the pinned libraries via LD_LIBRARY_PATH.
The V84 private stdin is unchanged. For each of 40 frames, stdout contains
little-endian float32 gate/up/SwiGLU/down (8192/8192/8192/32768), uint64
timings [6,3] in ns (columns always O,R,C), then int32 IDs [3,2,8].
Require every stage's two equal-length halves to match the original per-token
CPU digests before use. Recopying the matrices is outside the measured graph
but can affect cache residency. The address placebo C is essential.
"""

import shutil
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_route_host as host
from .dream_match import need

WORKER = "b584d3a48d2dd56b3b59a2291cd6368faee9ea0a1d99e607067409f2b156820e"
HEADERS = {
    "ggml.h": "9ba0f37a0484427e7c211d07f37adaa031598814b973a36a313d201fe260f3f4",
    "ggml-cpu.h": "316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e",
    "ggml-alloc.h": "d114067f9099c4a0e2bbc0625c676d4894d9cf0ea27168ee072c7de0e71bb51d",
    "ggml-backend.h": "34464da4b46314c710cd634626578c6f2a6811431d41eddaf5e8aa77082fea2a",
}
LIBS = {
    "libggml-base.so.1": "cea3dfe637eced64511bbc504c4642d70e2971946d123814e433936ae659eb94",
    "libggml-cpu.so.1": "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a",
}
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing"]


def build(tree: Path, output: Path, libs: Path) -> dict:
    cpp = shutil.which("g++")
    need(output.is_absolute() and libs.is_absolute() and cpp, "native CPU paths")
    src = host.old.read("dream_route_native.cpp", WORKER).decode()
    initializer = str(host.OFFSETS).replace("[", "{").replace("]", "}")
    src = host.sub(src, "OFFSETS84", initializer).encode()
    for name, pin in LIBS.items():
        need(sha((libs / name).read_bytes()) == pin, "native GGML ABI")
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        job = Path(temp)
        for name, pin in HEADERS.items():
            raw = (tree / "ggml/include" / name).read_bytes()
            need(sha(raw) == pin, "GGML header")
            (job / name).write_bytes(raw)
        (job / "native.cpp").write_bytes(src)
        links = [str(libs / name) for name in reversed(LIBS)]
        host.bridge.run(
            [cpp, *FLAGS, "native.cpp", *links, "-o", "native"], job, timeout=90
        )
        (job / "native").rename(output / "native")
        return {
            "native": sha((output / "native").read_bytes()),
            "source": sha(src),
            "worker": WORKER,
            "excerpt": host.EXCERPT,
            "offsets_up_gate_down": host.OFFSETS,
            "headers": HEADERS,
            "libs": LIBS,
            "flags": FLAGS,
            "gcc": host.bridge.run([cpp, "-dumpfullversion"], job).decode().strip(),
            "frames": 40,
            "frame_bytes": 229712,
            "threads": 1,
            "warm": "ORC",
            "order": ["ORC", "OCR", "ROC", "RCO", "COR", "CRO"],
            "gpu_executed": False,
        }
