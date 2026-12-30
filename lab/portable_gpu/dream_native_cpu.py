"""Build the laboratory profiler from a pinned, local, CPU-only GGML tree."""

import os
import shutil
import subprocess
from pathlib import Path

from ironmule._experience_store import encode, sha

OBJECTS = [
    "ggml-cpu.c",
    "ggml-cpu.cpp",
    "repack.cpp",
    "hbm.cpp",
    "quants.c",
    "traits.cpp",
    "amx/amx.cpp",
    "amx/mmq.cpp",
    "tiled/tiled.cpp",
    "tiled/tiled-kernel.cpp",
    "binary-ops.cpp",
    "unary-ops.cpp",
    "vec.cpp",
    "ops.cpp",
    "llamafile/sgemm.cpp",
    "arch/x86/quants.c",
    "arch/x86/repack.cpp",
]
OBJ_HASH = "35b2d06f98763f236d08771e9f1db2bd5d6e6a8d440dd93b22317fcb63d8ac62"
CPU = "96b330bd3214bf8d6cb26d42bb667b392f80193e9bb9875579ed4246f90451a3"
LIBS = {
    "llama": "813534889f057fcce275134570a442b615168311e9bc9c874a59184b764bcbd1",
    "ggml": "caeab2987c3d842c9c72dbbab74ddc730ddc78f2c9ef2772df75591bf859f676",
    "ggml-base": "cea3dfe637eced64511bbc504c4642d70e2971946d123814e433936ae659eb94",
    "ggml-cpu": "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a",
}
FLAGS = [
    "-DGGML_BACKEND_BUILD",
    "-DGGML_BACKEND_SHARED",
    "-DGGML_SCHED_MAX_COPIES=4",
    "-DGGML_SHARED",
    "-DGGML_USE_CPU_REPACK",
    "-DGGML_USE_LLAMAFILE",
    "-DGGML_USE_OPENMP",
    "-D_GNU_SOURCE",
    "-D_XOPEN_SOURCE=600",
    "-Dggml_cpu_EXPORTS",
    "-O3",
    "-DNDEBUG",
    "-fPIC",
    "-march=native",
    "-fopenmp",
]

# One graph at a time in this process. No changes to thread barriers or node execution.
STATS = r"""
struct im_node {
    const char * op;
    const char * dtype;
    int64_t k,m,n,fused,ns;
};
static struct im_node im_slots[8192];
static int im_size = -1;
static int64_t im_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec*1000000000+t.tv_nsec;
}
void im_begin(void) { im_size=0; }
int im_end(struct im_node **p) {
    int count=im_size;
    im_size=-1;
    *p=im_slots;
    return count;
}
"""
SAVE = r"""
        if (state->ith == 0 && im_size >= 0) {
            const int64_t elapsed = im_clock() - im_start;
            if (im_size<8192) {
                struct ggml_tensor * a = node->src[0];
                im_slots[im_size]=(struct im_node){
                    ggml_op_name(node->op),a ? ggml_type_name(a->type):"none",
                    a ? a->ne[0]:0,node->ne[0],node->ne[1],n_fused,elapsed
                };
            }
            im_size++;
        }
"""


def need(ok, why):
    if not ok:
        raise ValueError(f"unverified CPU experiment ({why})")


def inject(src, key, value):
    need(src.count(key) == 1, "source anchor")
    return src.replace(key, value)


def profile_source(raw):
    need(sha(raw) == CPU, "GGML source")
    txt = raw.decode()
    begin = "static thread_ret_t ggml_graph_compute_thread(void * data) {"
    timer = "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);"
    end = "        if (node_n + 1 < cgraph->n_nodes) {\n            ggml_barrier(state->threadpool);\n        }"
    txt = inject(txt, begin, STATS + begin)
    txt = inject(
        txt,
        timer,
        "        int64_t im_start = state->ith==0 && im_size>=0 ? im_clock() : 0;\n"
        + timer,
    )
    return inject(txt, end, end + SAVE).encode()


def objects(build):
    root = build / "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu"
    objs = {name + ".o": root / (name + ".o") for name in OBJECTS}
    need(
        sha(encode({k: sha(p.read_bytes()) for k, p in objs.items()})) == OBJ_HASH,
        "CPU objects",
    )
    for lib, digest in LIBS.items():
        need(
            sha((build / "bin" / f"lib{lib}.so.1").read_bytes()) == digest,
            "native library",
        )
    return objs


def _compile(native, build, folder, unit, data):
    need(
        unit in OBJECTS and folder.absolute() == folder.resolve(strict=True),
        "CPU translation unit",
    )
    cpu = native / "ggml/src/ggml-cpu"
    objs = objects(build)
    dest = folder / "bin"
    dest.mkdir(mode=0o700)
    for lib in LIBS:
        if lib != "ggml-cpu":
            shutil.copyfile(build / "bin" / f"lib{lib}.so.1", dest / f"lib{lib}.so.1")
        (dest / f"lib{lib}.so").symlink_to(f"lib{lib}.so.1")
    env = {
        "PATH": os.defpath,
        "HOME": str(folder),
        "TMPDIR": str(folder),
        "LC_ALL": "C",
    }
    source = folder / Path(unit).name
    with source.open("xb") as f:
        f.write(data)
    obj = folder / "changed.o"
    cpp = unit.endswith(".cpp")
    flags = [
        "-I" + str(p)
        for p in (
            (cpu / unit).parent,
            cpu.parent.parent,
            cpu.parent,
            cpu,
            cpu.parent.parent / "include",
        )
    ]
    subprocess.run(
        [
            "/usr/bin/c++" if cpp else "/usr/bin/cc",
            *FLAGS,
            *flags,
            "-std=gnu++17" if cpp else "-std=gnu11",
            "-c",
            str(source),
            "-o",
            str(obj),
        ],
        env=env,
        cwd=folder,
        timeout=120,
        check=True,
    )
    objs[unit + ".o"] = obj
    out = dest / "libggml-cpu.so.1"
    subprocess.run(
        [
            "/usr/bin/c++",
            "-fPIC",
            "-O3",
            "-DNDEBUG",
            "-shared",
            "-Wl,-soname,libggml-cpu.so.1",
            "-o",
            str(out),
            *map(str, objs.values()),
            "-Wl,-rpath,$ORIGIN",
            str(dest / "libggml-base.so.1"),
            "-lgomp",
            "-lpthread",
        ],
        cwd=folder,
        env=env,
        timeout=40,
        check=True,
    )
    objects(build)
    return {
        "unit": unit,
        "source": sha(data),
        "binary": sha(out.read_bytes()),
        "objects": OBJ_HASH,
    }


def profiler(native: Path, build: Path, folder: Path):
    unit = "ggml-cpu.c"
    raw = (native / "ggml/src/ggml-cpu" / unit).read_bytes()
    return _compile(native, build, folder, unit, profile_source(raw))
