"""Instrument a pinned CPU graph, retaining the exact V111 repack object."""

import json
import time

from ironmule._experience_store import sha

from . import dream_inner105_run as box
from . import dream_native_cpu as native
from .dream_match import need

OBJECTS = {
    False: "e9d92c87571359a93b8e1b755782d4a9f5778f62d59385dc6875e4d1de793178",
    True: "e721bf537d9e55a16062f6a1c0615ebaf0aee54eb75abaa101a5fb40af8e4036",
}
HEADER = r"""
struct im113_record {
    const char * op;
    const char * dtype;
    int64_t k,m,n,tokens,node,fused,nth;
    int64_t marks[9];
};
struct im113_lane {
    _Alignas(64) int count;
    struct im113_record slots[1024];
};
static struct im113_lane im113_lanes[2];
static int im113_armed;
static inline int64_t im113_read(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id,&t)) abort();
    return (int64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static inline void im113_stamp(int64_t *s) {
    s[0]=im113_read(CLOCK_MONOTONIC);
    s[1]=im113_read(CLOCK_THREAD_CPUTIME_ID);
    s[2]=im113_read(CLOCK_MONOTONIC);
}
int im113_open(void) {
    if (im113_armed) return -1;
    im113_lanes[0].count=im113_lanes[1].count=0;
    im113_armed=1;
    return 0;
}
int im113_end(struct im113_record **a, struct im113_record **b) {
    if (!im113_armed) return -1;
    im113_armed=0;
    if (im113_lanes[0].count!=im113_lanes[1].count) return -2;
    *a=im113_lanes[0].slots; *b=im113_lanes[1].slots;
    return im113_lanes[0].count;
}
"""
ENTER = r"""
        struct im113_record *im113_evt=NULL;
        if (im113_armed) {
            if (params.nth!=2 || (unsigned)state->ith>=2) abort();
            struct im113_lane *lane=&im113_lanes[state->ith];
            if (lane->count>=1024) abort();
            im113_evt=&lane->slots[lane->count++];
            const struct ggml_tensor *a=node->src[0];
            im113_evt->op=ggml_op_name(node->op);
            im113_evt->dtype=a?ggml_type_name(a->type):"none";
            im113_evt->k=a?a->ne[0]:0;
            im113_evt->m=node->ne[0];
            im113_evt->n=node->ne[1];
            im113_evt->tokens=node->ne[2];
            im113_evt->node=node_n;
            im113_evt->nth=params.nth;
            im113_stamp(im113_evt->marks);
        }
"""
DONE = r"""
        if (im113_evt) {
            im113_stamp(im113_evt->marks+3);
            im113_evt->fused=n_fused;
        }
"""
EXIT = r"""
        if (im113_evt) im113_stamp(im113_evt->marks+6);
"""


def instrument(raw):
    need(sha(raw) == native.CPU, "unbound graph")
    text = raw.decode()
    for key, pre, post in (
        ("static thread_ret_t ggml_graph_compute_thread(void * data) {", HEADER, ""),
        (
            "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);",
            ENTER,
            "",
        ),
        ("        if (state->ith == 0 && cplan->abort_callback &&", DONE, ""),
        (
            "        if (node_n + 1 < cgraph->n_nodes) {\n            ggml_barrier(state->threadpool);\n        }",
            "",
            EXIT,
        ),
    ):
        text = native.inject(text, key, pre + key + post)
    return text.encode()


PROGRAM = """import json,subprocess,sys
from pathlib import Path
from lab.portable_gpu.dream_native_cpu import _compile
run=subprocess.run
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if sys.argv[1]=='checked' else []
def compiler(args, **kw):
    if args[0]=='/usr/bin/cc':
        args=['/usr/bin/gcc',*args[1:],*san]
    elif args[0]=='/usr/bin/c++' and '-shared' in args:
        original='/build/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o'
        if args.count(original)!=1: raise ValueError('repack')
        args=['/usr/bin/g++',*['/repack.o' if t==original else t for t in args[1:]],*san]
    else: raise ValueError('compiler')
    return run(args,**kw)
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),Path('/out'),'ggml-cpu.c',Path('/input').read_bytes())))"""


def compile_graph(src, tree, stock, out, repack, checked):
    need(
        type(checked) is bool and sha(repack.read_bytes()) == OBJECTS[checked],
        "foreign treatment",
    )
    code = instrument((tree / "ggml/src/ggml-cpu/ggml-cpu.c").read_bytes())
    source = out.with_suffix(".source")
    with source.open("xb") as f:
        f.write(code)
    out.mkdir(mode=0o700)
    then = time.monotonic_ns()
    run = box.execute(
        src,
        {"/native": tree, "/build": stock, "/input": source, "/repack.o": repack},
        ["-c", PROGRAM, "checked" if checked else "release"],
        out,
        timeout=140,
    )
    elapsed = time.monotonic_ns() - then
    doc = json.loads(run.stdout)
    lib = out / "bin/libggml-cpu.so.1"
    need(
        lib.resolve() == lib
        and sha(lib.read_bytes()) == doc["binary"]
        and doc["source"] == sha(code)
        and doc["objects"] == native.OBJ_HASH
        and sha(repack.read_bytes()) == OBJECTS[checked],
        "foreign image",
    )
    return {
        **doc,
        "repack": OBJECTS[checked],
        "sanitizer": checked,
        "compile_ns": elapsed,
    }
