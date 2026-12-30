"""Lower a validated dense program inside the pinned llama.cpp Q8_0 function.

Build and use only in the isolated lab. The default path is unmodified.
Operand and answer arrays are transient, owned by a single engine process.
"""

from ironmule._experience_store import sha

from . import dream_census336 as base
from . import dream_dense_ir as ir
from . import dream_inner105_codegen as old
from .dream_match import need

inject = base.native.inject
PRELUDE = r"""
#include <bit>
#include <cmath>
#include <cstring>
#include <ctime>
#include <type_traits>
#include <vector>
#include <omp.h>
#if !defined(__AVX512VNNI__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__FMA__) || !defined(_OPENMP)
#error Missing CPU feature
#endif
namespace im_dense {
static constexpr int K=64,M=8192,MAX_N=320,CAP=(MAX_N+9)*K;
static_assert(sizeof(block_q8_0)==34 && sizeof(float)==4);
struct alignas(64) Left{
    __m512i q[K*4],bias[K*4];
    float d[K*4][2];
};
struct alignas(64) Data{
    Left left;
    __m256i q[CAP],bias[CAP];
    __m512i wide_q[CAP],wide_bias[CAP];
    float d[CAP];
};
struct alignas(64) Times{
    int64_t arrive,begin,prepared,end,cpu0,cpu1;
    int64_t arm,rows,tiles,fallback,checked,different,nonfinite;
};
static Data storage[2];
static inline int64_t clock_ns(clockid_t type){
    struct timespec ts;
    if(clock_gettime(type,&ts)) abort();
    return int64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
}
static inline int64_t mono(){return clock_ns(CLOCK_MONOTONIC);}
static inline __m256i bias256(__m256i x){
    const auto zero=_mm256_setzero_si256();
    return _mm256_sub_epi32(zero,_mm256_dpbusd_epi32(zero,_mm256_set1_epi8(-128),x));
}
static inline __m512i bias512(__m512i x){
    const auto zero=_mm512_setzero_si512();
    return _mm512_sub_epi32(zero,_mm512_dpbusd_epi32(zero,_mm512_set1_epi8(-128),x));
}
static inline __m512i duplicate(__m256i y){
    return _mm512_permutexvar_epi32(_mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7),_mm512_zextsi256_si512(y));
}
static inline __m512i alternate(__m512i x){
    return _mm512_permutexvar_epi32(_mm512_setr_epi32(0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15),x);
}
template<bool zipped>
static inline void write_pair(float *out,__m512 x){
    const auto a=_mm512_castps512_ps256(x),b=_mm512_extractf32x8_ps(x,1);
    if constexpr(zipped){
        // Original grouping is ((0+4)+(2+6)) + ((1+5)+(3+7)).
        const auto half=_mm256_add_ps(b,a);
        const auto four=_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1));
        const auto pair=_mm_add_ps(four,_mm_movehl_ps(four,four));
        std::memcpy(out,&pair,2*sizeof(float));
    }else{
        out[0]=hsum(a);
        out[1]=hsum(b);
    }
}
static inline bool supported(const block_q8_0 *b,int n){
    // SSSE3 negation of -128 wraps. Preserve the original sign path.
    for(int i=0;i<n*K;i++){
        const auto q=_mm256_loadu_si256((const __m256i*)b[i].qs);
        if(_mm256_movemask_epi8(_mm256_cmpeq_epi8(q,_mm256_set1_epi8(-128)))) return false;
    }
    return true;
}
"""

PROBE = r"""
using Original=tinyBLAS_Q0_AVX<block_q8_0,block_q8_0,float>;
static inline void original(const block_q8_0 *a,const block_q8_0 *b,float *c,int n,int t,int count){
    Original ref{K,a,K,b,K,c,M,t,count};
    ref.matmul(M,n);
}
struct Snapshot {
    int width=0;
    std::vector<block_q8_0> a,b;
    std::vector<float> gold;
};
static Snapshot frames[4];
static int desired=0,mode=0,ready=0;
struct alignas(64) Ledger { int calls; Times records[4]; };
static Ledger ledgers[2];
static inline void step(const block_q8_0 *a,const block_q8_0 *b,float *c,int n,int t,int arm,Times &v){
    v.arm=arm;
    v.cpu0=clock_ns(CLOCK_THREAD_CPUTIME_ID);
    v.begin=mono();
    if(arm==0 || !supported(b,n)){
        v.fallback=arm!=0;
        v.prepared=mono();
        original(a,b,c,n,t,2);
    }else{
        programs[arm-1](a,b,c,n,t,v);
    }
    v.end=mono();
    v.cpu1=clock_ns(CLOCK_THREAD_CPUTIME_ID);
}
static inline void copy_out(const Times& x,int64_t *p){
    int64_t data[]={x.arrive,x.begin,x.prepared,x.end,x.cpu0,x.cpu1,x.arm,x.rows,x.tiles,x.fallback,x.checked,x.different,x.nonfinite};
    static_assert(sizeof(data)==13*sizeof(int64_t));
    std::memcpy(p,data,sizeof(data));
}
extern "C" int im_dense_size(){return N_PROGRAMS;}
extern "C" int im_dense_open(int arm,int n){
    if(desired || n<2 || n>MAX_N || arm< -1 || arm>N_PROGRAMS) return 0;
    desired=n;mode=arm;ready=0;
    for(auto &v:ledgers) v={};
    return 1;
}
extern "C" int im_dense_close(int64_t *buf){
    if(!desired || !buf) return -1;
    for(auto &v:ledgers){
        if(v.calls!=4) return -1;
        for(auto &s:v.records){copy_out(s,buf);buf+=13;}
    }
    ready=mode<0?4:0;
    desired=0;mode=0;
    return 4;
}
extern "C" int im_dense_view(int index,const block_q8_0 **a,const block_q8_0 **b,const float **c){
    if(desired || index<0 || index>=ready || !a || !b || !c) return -1;
    auto &v=frames[index];
    *a=v.a.data();*b=v.b.data();*c=v.gold.data();
    return v.width;
}
extern "C" int im_dense_synthetic(int n,int wrapping){
    if(desired || n<2 || n>MAX_N || (wrapping!=0 && wrapping!=1)) return -1;
    auto &v=frames[0];
    v.width=n; v.a.resize(M*K);v.b.resize(n*K);v.gold.resize(M*n);
    static constexpr int weights[]={-128,-127,127,0,-1,1,64,-32};
    static constexpr int codes[]={-127,127,-1,0,1,64,126,-97,22};
    static constexpr int scales[]={0x3c00,0x0400,0x0001,0x2d56,0x0000,0x8000,0x4400};
    for(int i=0;i<M*K;i++){
        v.a[i].d=scales[(i/8)%7];
        for(int k=0;k<32;k++) v.a[i].qs[k]=weights[(i+3*k+i/64)%8];
    }
    for(int i=0;i<n*K;i++){
        v.b[i].d=scales[(i+3*(i/64))%7];
        for(int k=0;k<32;k++) v.b[i].qs[k]=codes[(i*7+5*k+i/8)%9];
    }
    if(wrapping)v.b[0].qs[0]=-128;
    original(v.a.data(),v.b.data(),v.gold.data(),n,0,1);
    ready=1;
    return supported(v.b.data(),n)?1:0;
}
static constexpr int GUARD=16;
static constexpr uint32_t TAG=0x7fc00055;
alignas(64) static float probe_buffer[M*MAX_N+2*GUARD];
extern "C" int im_dense_probe(int index,int arm,int64_t *buf){
    if(desired || !buf || index<0 || index>=ready || arm<0 || arm>N_PROGRAMS) return -1;
    auto &v=frames[index];
    const int n=v.width;
    const auto *a=v.a.data(),*b=v.b.data();
    auto *c=probe_buffer+GUARD;
    for(int k=-GUARD;k<n*M+GUARD;k++) c[k]=std::bit_cast<float>(TAG);
    Times times[2]={};
    #pragma omp parallel num_threads(2)
    {
        const int t=omp_get_thread_num();
        GGML_ASSERT(omp_get_num_threads()==2);
        auto &s=times[t];
        s.arrive=mono();
        #pragma omp barrier
        step(a,b,c,n,t,arm,s);
        #pragma omp barrier
        for(int k=t*(n*M/2);k<(t+1)*(n*M/2);k++){
            s.checked++;
            s.different+=std::bit_cast<uint32_t>(c[k])!=std::bit_cast<uint32_t>(v.gold[k]);
            s.nonfinite+=!std::isfinite(c[k]) || !std::isfinite(v.gold[k]);
        }
        copy_out(s,buf+t*13);
    }
    for(int k=0;k<GUARD;k++)
        if(std::bit_cast<uint32_t>(c[-1-k])!=TAG || std::bit_cast<uint32_t>(c[n*M+k])!=TAG) return -2;
    return n;
}
} // namespace im_dense
"""

DISPATCH = r"""
        if(m==im_dense::M && k==im_dense::K && im_dense::desired){
            using namespace im_dense;
            GGML_ASSERT(params->nth==2 && (unsigned)params->ith<2 && n==desired &&
                         lda==k && ldb==k && ldc==m && n<=MAX_N);
            const int t=params->ith;
            auto &state=ledgers[t];
            const int j=state.calls++;
            GGML_ASSERT(j>=0 && j<4);
            auto &record=state.records[j];
            const auto *a=static_cast<const block_q8_0 *>(A);
            const auto *b=static_cast<const block_q8_0 *>(B);
            auto *c=static_cast<float *>(C);
            record.arrive=mono();
            ggml_barrier(params->threadpool);
            if(mode==-1){
                step(a,b,c,n,t,0,record);
                ggml_barrier(params->threadpool);
                if(!t){
                    auto &v=frames[j];
                    v.width=n;
                    v.a.assign(a,a+m*k); v.b.assign(b,b+n*k); v.gold.assign(c,c+m*n);
                }
            }else{
                step(a,b,c,n,t,mode,record);
            }
            ggml_barrier(params->threadpool);
            return true;
        }
"""


def generate(raw, programs):
    need(
        sha(raw) == old.PIN
        and type(programs) is tuple
        and 1 <= len(programs) <= 16
        and all(type(p) is ir.Program for p in programs)
        and len(set(programs)) == len(programs),
        "unsealed Q8 programs",
    )
    compiled = "\n".join(ir.emit(p) for p in programs)
    table = "static constexpr int N_PROGRAMS=" + str(len(programs)) + ";\n"
    table += (
        "static constexpr auto programs=std::array{"
        + ",".join("&" + p.name for p in programs)
        + "};\n"
    )
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    text = inject(
        raw.decode(), anchor, PRELUDE + compiled + "\n" + table + PROBE + "\n" + anchor
    )
    dispatch = "tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float> tb{"
    need(text.count(dispatch) == 1, "unknown Q8 activation")
    prefix, suffix = text.split(dispatch)
    call = "        tb.matmul(m, n);\n        return true;"
    need(call in suffix[:215], "wrong specialization")
    return (prefix + dispatch + suffix.replace(call, DISPATCH + call, 1)).encode()


def compiler():
    script = base.PROGRAM
    script = inject(
        script,
        "'ggml-cpu.c',(inputs/'ggml-cpu.c')",
        "'llamafile/sgemm.cpp',(inputs/'sgemm.cpp')",
    )
    return script
