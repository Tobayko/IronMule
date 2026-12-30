"""Instrument the V425 GGML graph worker with two independently indexed streams.

Exactly the original OpenMP synchronization is executed. Do not sample
worker clocks after leaving their team. Reading either stream is illegal
before the coordinating thread closes the joined trace. This is a
diagnostic translation unit and has no path to a serving binary.
"""

from ironmule._experience_store import sha

from . import dream_census336 as ancestor
from .dream_match import need

PARENT = "88be897f69155f013b95948eb13a5ae9c2c10f08ac73c297aedd246e4a26ab9c"
NODES = 8192
FENCES = 65536
inject = ancestor.inject

ROOT = r"""
#include <time.h>
#ifndef GGML_USE_OPENMP
#error Tracing requires OpenMP
#endif
struct im450_mark { int64_t start,stop,first,last; };
struct im450_node {
    const char *op,*kind;
    int64_t k,m,n,r,ordinal,fused,route,graph;
    struct im450_mark span;
};
struct im450_edge {
    int64_t cursor,phase;
    struct im450_mark span;
};
struct im450_lane {
    struct im450_node nodes[@N@];
    struct im450_edge edges[@E@];
    int count,fences,graphs,phase;
    char padding[128];
};
static struct im450_lane im450_data[2];
static int im450_enabled;

static inline int64_t im450_now(clockid_t id) {
    struct timespec ts;
    if (clock_gettime(id,&ts)) abort();
    return (int64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}
static inline void im450_start(struct im450_mark *p) {
    p->first=im450_now(CLOCK_THREAD_CPUTIME_ID);
    p->start=im450_now(CLOCK_MONOTONIC);
}
static inline void im450_stop(struct im450_mark *p) {
    p->stop=im450_now(CLOCK_MONOTONIC);
    p->last=im450_now(CLOCK_THREAD_CPUTIME_ID);
}
static inline struct im450_lane *im450_at(int t) {
    GGML_ASSERT((unsigned)t<2 && omp_get_num_threads()==2 && omp_get_thread_num()==t);
    return im450_data+t;
}
static inline void im450_route(int t,int route) {
    if(im450_enabled) {
        struct im450_lane *w=im450_at(t);
        GGML_ASSERT(w->phase==0 && w->count>0);
        w->nodes[w->count-1].route=route;
    }
}
int im450_begin(void) {
    if(im450_enabled || omp_in_parallel()) return 0;
    for(int t=0;t<2;t++) {
        struct im450_lane *w=im450_data+t;
        w->count=w->fences=w->graphs=0;
        w->phase=-1;
    }
    im450_enabled=1;
    return 1;
}
int im450_close(void) {
    if(!im450_enabled || omp_in_parallel()) return 0;
    for(int t=0;t<2;t++) if(im450_data[t].phase!=-1) return 0;
    im450_enabled=0;
    return 1;
}
int im450_read(int t,const struct im450_node **nodes,const struct im450_edge **edges,int *ne) {
    if(im450_enabled || (unsigned)t>=2 || !nodes || !edges || !ne || omp_in_parallel()) return -1;
    const struct im450_lane *w=im450_data+t;
    *nodes=w->nodes; *edges=w->edges; *ne=w->fences;
    return w->count;
}
"""
SYNC = r"""
    struct im450_edge *im450_b=NULL;
    if(im450_enabled) {
        struct im450_lane *w=im450_at(omp_get_thread_num());
        GGML_ASSERT(n_threads==2 && (unsigned)w->phase<=2 && w->count>0 && (unsigned)w->fences<@E@);
        im450_b=w->edges+w->fences++;
        im450_b->cursor=w->count-1;
        im450_b->phase=w->phase;
        im450_start(&im450_b->span);
    }
    #pragma omp barrier
    if(im450_b)im450_stop(&im450_b->span);
"""
BEGIN = r"""
    struct im450_lane *im450_local=NULL;
    if(im450_enabled) {
        im450_local=im450_at(state->ith);
        GGML_ASSERT(params.nth==2 && im450_local->phase==-1 && im450_local->graphs<32);
        ++im450_local->graphs;
        im450_local->phase=1;
    }
"""
BEFORE = r"""
        struct im450_node *im450_n=NULL;
        if(im450_local) {
            GGML_ASSERT(im450_local->phase==1 && (unsigned)im450_local->count<@N@);
            im450_local->phase=0;
            im450_n=im450_local->nodes+im450_local->count++;
            const struct ggml_tensor *a=node->src[0];
            *im450_n=(struct im450_node){
                .op=ggml_op_name(node->op),.kind=a?ggml_type_name(a->type):"none",
                .k=a?a->ne[0]:0,.m=node->ne[0],.n=node->ne[1],.r=node->ne[2],
                .ordinal=node_n,.graph=im450_local->graphs-1
            };
            im450_start(&im450_n->span);
        }
"""
AFTER = r"""
        if(im450_n) {
            im450_stop(&im450_n->span);
            im450_n->fused=n_fused;
            im450_local->phase=1;
        }
"""


def generate(raw):
    need(sha(raw) == PARENT, "unbound native observer")
    text = raw.decode()
    original = text.count("#pragma omp barrier")
    need(original == 3 and "im450_" not in text, "unexpected hooks")
    hook = "void ggml_barrier(struct ggml_threadpool * tp) {"
    text = inject(text, hook, ROOT + "\n" + hook)
    bar = "#ifdef GGML_USE_OPENMP\n    #pragma omp barrier\n#else\n    int n_passed"
    text = inject(
        text, bar, "#ifdef GGML_USE_OPENMP\n" + SYNC + "#else\n    int n_passed"
    )
    start = "    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort,"
    text = inject(text, start, BEGIN + start)
    before = "        const int n_fused = ggml_cpu_try_fuse_ops("
    text = inject(text, before, BEFORE + before)
    after = "        if (state->ith == 0 && cplan->abort_callback &&"
    text = inject(text, after, AFTER + after)
    last = (
        "    ggml_barrier(state->threadpool);\n\n#ifdef GGML_USE_CPU_RISCV64_SPACEMIT"
    )
    text = inject(
        text,
        last,
        "    if(im450_local)im450_local->phase=2;\n    ggml_barrier(state->threadpool);\n    if(im450_local)im450_local->phase=-1;\n\n#ifdef GGML_USE_CPU_RISCV64_SPACEMIT",
    )
    for marker, route in (
        ("if (ggml_cpu_extra_compute_forward(params, tensor)) {", 1),
        ("if (ggml_compute_forward_mul_mat_tiled(params, dst)) {", 2),
        ("goto UseGgmlGemm1;", 3),
        ("goto UseGgmlGemm2;", 4),
        ("UseGgmlGemm2:;", 5),
    ):
        text = inject(
            text, marker, marker + f"\n        im450_route(params->ith,{route});"
        )
    text = text.replace("@N@", str(NODES)).replace("@E@", str(FENCES))
    need(
        text.count("#pragma omp barrier") == original
        and text.count("ggml_barrier(") == raw.count(b"ggml_barrier("),
        "synchronization changed",
    )
    return text.encode()
