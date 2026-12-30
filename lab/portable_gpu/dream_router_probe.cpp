// CPU laboratory. Capture only the one bound fourth-block projection between
// the pre- and post-compute callbacks, with the original two-worker schedule.
#include "ggml-cpu.h"
#include "ggml-cpu/ggml-cpu-impl.h"
#include "ggml-cpu/llamafile/sgemm.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
const ggml_tensor *target;
int action;
int visits[2], decisions[2];
#define check(x) do { if (!(x)) {std::fprintf(stderr,"unverified router geometry %d\n",__LINE__);std::abort();} } while (false)

void matrix(const ggml_tensor *t, const char *name, int cols, int rows) {
    check(t && t->data && !std::strcmp(t->name, name) && t->type==GGML_TYPE_F32);
    check(t->ne[0]==cols && t->ne[1]==rows && t->ne[2]==1 && t->ne[3]==1);
    check(t->nb[0]==4 && t->nb[1]==4u*cols && t->nb[2]==4u*rows*cols &&
          t->nb[3]==t->nb[2] && !t->extra);
}
}

extern "C" void router_begin(const ggml_tensor *dst, int n, int fallback) {
    check(!target && (n==1 || n==2) && (fallback==0 || (fallback==1 && n==2)));
    matrix(dst,"ffn_moe_logits-3",256,n);
    check(dst->op==GGML_OP_MUL_MAT);
    matrix(dst->src[0],"blk.3.ffn_gate_inp.weight",2048,256);
    matrix(dst->src[1],"attn_post_norm-3",2048,n);
    check(dst->src[1]->op==GGML_OP_MUL);
    action=fallback;
    for (int i=0;i<2;++i) { visits[i]=0; decisions[i]=-1; }
    target=dst;
}

#define ARGS const ggml_compute_params *p, int64_t m, int64_t n, int64_t k, \
 const void *a, int64_t lda, const void *b, int64_t ldb, void *c, int64_t ldc, int ta, int tb, int tc
extern "C" bool __real_llamafile_sgemm(ARGS);
extern "C" bool __wrap_llamafile_sgemm(ARGS) {
    auto pass=[&]{return __real_llamafile_sgemm(p,m,n,k,a,lda,b,ldb,c,ldc,ta,tb,tc);};
    if (!target) return pass();
    check(p && !p->use_ref && p->nth==2 && (p->ith==0 || p->ith==1));
    check(a==target->src[0]->data && b==target->src[1]->data && c==target->data);
    check(ta==GGML_TYPE_F32 && ta==tb && tb==tc && lda==2048 && ldb==2048 && ldc==256);
    check(m==256 && n==target->ne[1] && k==2048 && visits[p->ith]++==0);
    if (action) {
        decisions[p->ith]=2;  // requested fallback for this matrix only
        return false;
    }
    const bool native=pass();
    check(native==(n==2));
    decisions[p->ith]=native ? 1 : 0;
    return native;
}

extern "C" void router_end(const ggml_tensor *dst,int *out) {
    check(target && target==dst && out);
    for (int i=0;i<2;++i) {
        check(visits[i]==1 && decisions[i]==(action ? 2 : int(target->ne[1]==2)));
        out[i]=decisions[i];
    }
    target=nullptr;
}
