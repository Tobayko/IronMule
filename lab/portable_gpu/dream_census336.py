"""Build a read-only two-worker CPU trace over the unchanged V330 arithmetic."""

from ironmule._experience_store import sha

from . import dream_native_cpu as native
from .dream_match import need

inject = native.inject
PARENT = "807439382e6f457e308215d7884392c008317133c7f984ab15fb5318c6fb3f2d"
PARENT_DSO = "7dd77efa3ee94fe9895f3cd7a91c77a5b04ee8145bc41e4d60f49b880e3fbda6"
# Index by worker, never by OS thread. A barrier or an OpenMP join separates
# adjacent computed nodes. The calling thread reads the ledgers after joining.
HEADER = r"""
#include <time.h>
struct im336_node {
    const char *op, *type;
    int64_t k,m,n,r,ordinal,fused,route,begin,end,first,last,child,limit;
};
struct im336_expert {
    int64_t id,count,tiled,visited,begin,end;
};
struct im336_worker {
    struct im336_node nodes[8192];
    struct im336_expert experts[32768];
    int count, pieces;
    char pad[128];
};
static struct im336_worker im336_ledgers[2];
static int im336_opened=0;
static inline int64_t im336_clock(clockid_t id) {
    struct timespec ts;
    if (clock_gettime(id,&ts)) abort();
    return (int64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}
int im336_begin(void) {
    if(im336_opened) return 0;
    for(int i=0;i<2;i++) {
        im336_ledgers[i].count=0;
        im336_ledgers[i].pieces=0;
    }
    im336_opened=1;
    return 1;
}
int im336_close(void) {
    if(!im336_opened) return 0;
    im336_opened=0;
    return 1;
}
int im336_read(int t, const struct im336_node **p, const struct im336_expert **q,int *pieces) {
    if(im336_opened || t<0 || t>1 || !p || !q || !pieces) return -1;
    const struct im336_worker *w=im336_ledgers+t;
    *pieces=w->pieces; *p=w->nodes; *q=w->experts;
    return w->count;
}
int im336_checkpoint(int t) {
    if(!im336_opened||t<0||t>1) return -1;
    return im336_ledgers[t].count;
}
static inline void im336_route(int t,int route) {
    if(im336_opened) {
        GGML_ASSERT(t>=0 && t<2 && im336_ledgers[t].count>0);
        struct im336_worker *w=&im336_ledgers[t];
        w->nodes[w->count-1].route=route;
    }
}
"""

BEFORE = r"""
        struct im336_node *im336_op=NULL;
        if(im336_opened) {
            GGML_ASSERT(params.nth==2 && state->ith>=0 && state->ith<2);
            struct im336_worker *w=&im336_ledgers[state->ith];
            GGML_ASSERT(w->count>=0 && w->count<8192);
            im336_op=w->nodes+w->count++;
            const struct ggml_tensor *a=node->src[0];
            *im336_op=(struct im336_node){
                .op=ggml_op_name(node->op),.type=a?ggml_type_name(a->type):"none",
                .k=a?a->ne[0]:0,.m=node->ne[0],.n=node->ne[1],.r=node->ne[2],
                .ordinal=node_n,.child=w->pieces
            };
            im336_op->first=im336_clock(CLOCK_THREAD_CPUTIME_ID);
            im336_op->begin=im336_clock(CLOCK_MONOTONIC);
        }
"""
AFTER = r"""
        if(im336_op) {
            im336_op->end=im336_clock(CLOCK_MONOTONIC);
            im336_op->last=im336_clock(CLOCK_THREAD_CPUTIME_ID);
            im336_op->fused=n_fused;
            im336_op->limit=im336_ledgers[state->ith].pieces;
        }
"""
EXPERT = r"""
        struct im336_expert *im336_piece=NULL;
        if(im336_opened && src0->type==GGML_TYPE_Q5_K) {
            GGML_ASSERT(nth==2 && ith>=0 && ith<2);
            struct im336_worker *w=im336_ledgers+ith;
            GGML_ASSERT(w->pieces>=0 && w->pieces<32768);
            im336_piece=w->experts+w->pieces++;
            *im336_piece=(struct im336_expert){
                .id=cur_a,.count=cne1,.begin=im336_clock(CLOCK_MONOTONIC)
            };
        }
"""


def generate(raw):
    need(sha(raw) == native.CPU, "unrecognized GGML graph")
    text = raw.decode()

    def before(anchor, code):
        nonlocal text
        text = inject(text, anchor, code + anchor)

    def after(anchor, code):
        nonlocal text
        text = inject(text, anchor, anchor + code)

    before("static void ggml_compute_forward_mul_mat_one_chunk(\n", HEADER)
    before("        const int n_fused = ggml_cpu_try_fuse_ops(", BEFORE)
    before("        if (state->ith == 0 && cplan->abort_callback &&", AFTER)
    # Distinguish the exact branch taken from a dispatch inferred from shape.
    for branch, decision in (
        ("if (ggml_cpu_extra_compute_forward(params, tensor)) {", 1),
        ("if (ggml_compute_forward_mul_mat_tiled(params, dst)) {", 2),
        ("goto UseGgmlGemm1;", 3),
        ("goto UseGgmlGemm2;", 4),
        ("UseGgmlGemm2:;", 5),
    ):
        after(branch, f"\n        im336_route(params->ith,{decision});")
    before("        // tiled takes over if profitable for this expert", EXPERT)
    after(
        "&MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {",
        """
            if(im336_piece) {
                im336_piece->end=im336_clock(CLOCK_MONOTONIC);
                im336_piece->tiled=1;
            }""",
    )
    before(
        "            ggml_compute_forward_mul_mat_id_one_chunk(\n",
        """            if(im336_piece) {
                im336_piece->visited+=(ir0_end-ir0_start)*(ir1_end-ir1_start);
            }
""",
    )
    after(
        "current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);\n        }",
        "\n        if(im336_piece) im336_piece->end=im336_clock(CLOCK_MONOTONIC);",
    )
    return text.encode()


# This script only runs inside the pre-existing networkless build namespace.
# Rebuild the parent object there instead of accepting a loose object file.
PROGRAM = r"""import json,subprocess,sys
from pathlib import Path
from ironmule._experience_store import sha
from lab.portable_gpu.dream_native_cpu import _compile
from lab.portable_gpu.dream_census336 import PARENT,PARENT_DSO
native,build,base,inputs=map(Path,('/native','/build','/out','/input'))
out=base/'measure'
out.mkdir(mode=0o700)
run=subprocess.run
if sys.argv[1] not in ('release','checked'): raise ValueError('bad build')
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if sys.argv[1]=='checked' else []
original=build/'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o'
obj=base/'changed.o'
link=[]
def compiler(args, **kw):
    tool={'/usr/bin/cc':'/usr/bin/gcc','/usr/bin/c++':'/usr/bin/g++'}[args[0]]
    args=[tool,*['-std=gnu++20' if t=='-std=gnu++17' else str(t) for t in args[1:]]]
    if kw['cwd']==out:
        if '-shared' in args:
            if args.count(str(original))!=1: raise ValueError('missing parent')
            args[args.index(str(original))]=str(obj)
            link.append(sha(obj.read_bytes()))
        args.extend(san)
    return run(args,**kw)
subprocess.run=compiler
cpp=(inputs/'repack.cpp').read_bytes()
if sha(cpp)!=PARENT: raise ValueError('unrecognized predecessor')
parent=_compile(native,build,base,'repack.cpp',cpp)
if parent['binary']!=PARENT_DSO: raise ValueError('predecessor drift')
doc=_compile(native,build,out,'ggml-cpu.c',(inputs/'ggml-cpu.c').read_bytes())
if len(link)!=1 or link[0]!=sha(obj.read_bytes()): raise ValueError('linkage')
print(json.dumps(dict(doc,parent=parent,linked=link[0])))"""
