"""Instrument the packed Q4_K expert path, keeping its two-worker dispatch."""

from ironmule._experience_store import sha

from . import dream_native_cpu as native
from .dream_match import need

PIN = "159d4e6e863ca3d39e0ba0ab4fa3b10be7d0c778f6d59f2baea07dcab00c744a"
ENTRY = "    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {"
QUANT = "        // src1: float32 => param type"
ROUTE = "#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * ne12 + (i1)]"
BARRIER = "        ggml_barrier(params->threadpool);\n\n        // compute each matrix multiplication in sequence"
END = "#undef MMID_MATRIX_ROW"
GUARD = r"""
        bool observe = false;
        if constexpr(std::is_same_v<BLOC_TYPE,block_q4_K> && INTER_SIZE==8 &&
                     NB_COLS==8 && PARAM_TYPE==GGML_TYPE_Q8_K){
            observe=im110_rows>0;
        }
        if(observe){
            GGML_ASSERT(src0->type==GGML_TYPE_Q4_K && src1->type==GGML_TYPE_F32 &&
              op->type==GGML_TYPE_F32 && ids->type==GGML_TYPE_I32 && nth==2 &&
              ith>=0 && ith<2 && ne00==2048 && ne10==2048 && ne01==512 && ne02==256 &&
              ne11==1 && ne12==im110_rows && ne0==512 && ne1==8 && ne2==ne12 &&
              n_ids==8 && ids->ne[1]==ne12 && nb01==1152 && nb02==512*1152 &&
              nb1==2048 && nb2==8*2048 && nbw2==8*sizeof(block_q8_K));
        }
"""
HEADER = r"""
#include <time.h>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <cstdlib>
static inline int64_t im110_ns() {
    struct timespec x;
    if (clock_gettime(CLOCK_MONOTONIC,&x)) abort();
    return int64_t(x.tv_sec)*1000000000+x.tv_nsec;
}
static int im110_rows=0;
struct alignas(64) im110_worker {int64_t count, record[8][134];};
static im110_worker im110_workers[2];
extern "C" int im110_open(int mode,int rows){
    if(mode!=1 || im110_rows || rows<2 || rows>128) return 0;
    im110_rows=rows;
    for(auto &s:im110_workers) s={};
    return 1;
}
extern "C" int im110_close(int64_t *out){
    if(!im110_rows) return -1;
    im110_rows=0;
    for(auto &s:im110_workers){
        if(s.count!=8) return -1;
        memcpy(out,s.record,sizeof(s.record)); out+=8*134;
    }
    return 8;
}
"""
OPEN = r"""
        int64_t *mark=nullptr;
        if(observe){
            auto &state=im110_workers[ith];
            GGML_ASSERT(state.count<8);
            mark=state.record[state.count++];
            mark[0]=im110_ns();
        }
"""
FINISH = r"""
        if(mark){
            mark[4]=im110_ns();
            for(int j=0;j<n_as;j++){
                GGML_ASSERT(matrix_row_counts[j]>=0 && matrix_row_counts[j]<=ne12);
                mark[5+matrix_row_counts[j]]++;
            }
            ggml_barrier(params->threadpool);
        }
"""


def patch(raw, header, body):
    need(sha(raw) == PIN, "changed repack")
    text = raw.decode()
    where = text.index(ENTRY)
    end = text.index(END, where)
    return (header + text[:where] + body(text[where:end]) + text[end:]).encode()


def inject(raw):
    def instrument(text):
        text = native.inject(text, QUANT, GUARD + OPEN + QUANT)
        text = native.inject(
            text, ROUTE, "        if(mark) mark[1]=im110_ns();\n" + ROUTE
        )
        text = native.inject(
            text,
            BARRIER,
            "        if(mark) mark[2]=im110_ns();\n"
            + BARRIER.replace(";\n", ";\n        if(mark) mark[3]=im110_ns();\n"),
        )
        return text + FINISH

    return patch(raw, HEADER, instrument)
