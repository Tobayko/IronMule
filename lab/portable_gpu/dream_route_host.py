"""Generate an instrumented V83 host replay. No CUDA execution or model load.

The caller verifies EXCERPT before invoking host with the private GGUF path.
Each of 40 little-endian output frames contains 128 Q8_1 blocks, 8192 SwiGLU
floats, 256 Q8_1 blocks, 32768 down floats, 4096 merged floats, then uint32
visits [mode, stage, token, rank, peer+1]. Bin zero counts unmatched visits.
"""

import shutil
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_bridge_build as bridge
from .dream_match import need

old, sub = bridge.old, bridge.cuda.sub
PARENT = "8e1e03660384f7859d79741cc895cbe08c18fdf22794ca4a84424e4c84517122"
RUNNER = "04e5a1d49e958bcf5f733a812432c801d4aa13d92eb1fa5a32c0fc1ec56a53ef"
EXCERPT = "9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c"
# Absolute offsets in EXCERPT (tensor data starts at 10948160).
OFFSETS = [
    [1335103040, 1180888640, 995225152],
    [1863029056, 1708814656, 1523151168],
    [2390955072, 2236740672, 2051077184],
    [2921111360, 2766896960, 2581233472],
]


def source(tree: Path) -> bytes:
    _, _, host = bridge.sources(tree)
    need(sha(host) == PARENT, "bridge host digest")
    body = host.removesuffix(old.read("dream_bridge_runner.cuh", bridge.RUNNER))
    need(len(body) < len(host), "bridge runner boundary")
    src = """#include <cstdlib>
static unsigned visits83[2][2][8][9];
static float pre84[8192][2];
static bool replay84;
""" + body.decode()
    for line in ("const int pos=offset+t*n+k;", "const int pos=offset+i*n+k;"):
        src = sub(
            src, line, line + "\n            ++visits83[up?0:1][t][slot][peer+1];"
        )
    # Also compare pre-SiLU inputs. Equal rounded outputs could hide drift.
    src = sub(
        src,
        "if constexpr(up) a*=ggml_cuda_op_silu_single(g);",
        """if constexpr(up) {
        const float pair[2]={a,g};
        if(!std::isfinite(a)||!std::isfinite(g))std::abort();
        auto &ref=pre84[(dst.token*8+dst.slot)*512+dst.row];
        if(!replay84)std::memcpy(ref,pair,sizeof(pair));
        else if(std::memcmp(ref,pair,sizeof(pair)))std::abort();
        a*=ggml_cuda_op_silu_single(g);
    }""",
    )
    src = sub(
        src,
        "block_q8_1 *out) {\n    for(int b=0;b<256;++b)",
        "block_q8_1 *out,int blocks) {\n    for(int b=0;b<blocks;++b)",
    )
    src = sub(
        src,
        "const float scale=max_abs/127.0f;",
        """const float scale=max_abs/127.0f;
        if(max_abs>0 && scale==0)std::abort();""",
    )
    runner = old.read("dream_route_host.cpp", RUNNER).decode()
    initializer = str(OFFSETS).replace("[", "{").replace("]", "}")
    return (src + "\n" + sub(runner, "OFFSETS84", initializer)).encode()


def build(tree: Path, output: Path) -> dict:
    cpp = shutil.which("g++")
    need(output.is_absolute() and cpp, "host compiler and absolute output")
    src = source(tree)
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        job = Path(temp)
        (job / "host.cpp").write_bytes(src)
        bridge.run([cpp, *old.FLAGS, "host.cpp", "-o", "host"], job, timeout=90)
        (job / "host").rename(output / "host")
        return {
            "host": sha((output / "host").read_bytes()),
            "host_source": sha(src),
            "parent": PARENT,
            "runner": RUNNER,
            "excerpt": EXCERPT,
            "offsets_up_gate_down": OFFSETS,
            "host_flags": old.FLAGS,
            "gcc": bridge.run([cpp, "-dumpfullversion"], job).decode().strip(),
            "frames": 40,
            "frame_bytes": 198656,
            "gpu_executed": False,
        }
