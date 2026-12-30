"""Compose the selected integer lowering with the real two-worker CPU graph.

Only the first six 2048 -> 512 Q4_Kx8 expert projections of a cold prefill
are eligible. The final pruned nodes, decode and every unrelated type run
ordinary GGML code. An explicit open/close receipt is mandatory per call.
"""

from ironmule._experience_store import encode, sha

from . import dream_expert111_build as legacy
from . import dream_packed308 as gen
from .dream_match import need

build = legacy.build
inject = build.native.inject

PREPARE = r"""
        auto evaluate = [&](int arm,int *counts){
        alignas(64) Pre pre[128];
        if(arm==3){
            GGML_ASSERT(ne12>0 && ne12<=128);
            for (int t=0;t<ne12;++t){
                const auto *y=(const block_q8_K *)(wdata+t*nbw2);
                for(int k=0;k<8;++k){
                    const auto *bs=y[k].bsums;
                    const auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(bs));
                    const auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(bs+8));
                    const auto sums=_mm_hadd_epi16(a,b);
                    std::memcpy(pre[t].s[k],&sums,sizeof sums);
                }
            }
            counts[0]=ne12*8;
        }
"""
MEASURE = r"""
        if(!observe){evaluate(1,nullptr); return;}
        auto &s=im110_workers[ith];
        const int node=s.count++;
        GGML_ASSERT(node<8);
        if(node>=6){evaluate(1,nullptr); return;}
        const int total=ne12*8*512;
        float *result=(float *)dst->data;
        const bool verify=im111_mode==1;
        if(verify){
            evaluate(1,nullptr);
            ggml_barrier(params->threadpool);
            memcpy(im111_ref+ith*(total/2),result+ith*(total/2),total/2*sizeof(float));
            ggml_barrier(params->threadpool);
        }
        for(int i=0;i<(verify ? 2 : 1);++i){
            const int arm=verify ? 2+i : im111_mode==5 ? 1 : im111_mode;
            auto &record=s.ops[node][i];
            int counts[4]={};
            if(verify) memset(result+ith*(total/2),255,total/2*sizeof(float));
            ggml_barrier(params->threadpool);
            const int64_t begin=im110_ns();
            ggml_barrier(params->threadpool);
            const int64_t active=im110_ns();
            const int64_t cpu=im330_cpu();
            evaluate(arm,counts);
            const int64_t retired=im330_cpu();
            const int64_t finish=im110_ns();
            ggml_barrier(params->threadpool);
            record[0]=arm;record[1]=begin;record[2]=active;record[3]=finish;
            for(int j=1;j<=3;++j) record[j+3]=counts[j];
            if(verify){
                record[7]=total/2;
                for(int j=ith*(total/2);j<(ith+1)*(total/2);j++){
                    record[8]+=memcmp(im111_ref+j,result+j,sizeof(float))!=0;
                    record[9]+=!std::isfinite(result[j]) || !std::isfinite(im111_ref[j]);
                }
            }
            record[10]=counts[0];record[11]=cpu;record[12]=retired;
            ggml_barrier(params->threadpool);
        }
"""


def header():
    text = legacy.HEADER
    for old, new in (
        ("[6][12][10]", "[6][2][13]"),
        ("out+=6*12*10", "out+=6*2*13"),
        ("int im110_rows=0", "int im330_outputs=0, im110_rows=0"),
        ("int rows){", "int rows,int outputs){"),
        ("mode>5", "mode>5 || mode==4 || outputs<1 || outputs>2 || rows%outputs"),
        ("im110_rows=rows;", "im330_outputs=outputs; im110_rows=rows;"),
        ("im110_rows=im111_mode=0", "im330_outputs=im110_rows=im111_mode=0"),
    ):
        text = inject(text, old, new)
    return (
        text
        + r"""
static inline int64_t im330_cpu(){
    struct timespec t;
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) abort();
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
"""
    )


def reuse():
    text = inject(legacy.REUSE, "arm==2 ? 1 : ", "")
    text = inject(text, "float *out[3];", "float *out[3]; const Pre *aux[3];")
    text = inject(text, "y[j]=", "aux[j]=pre+map.i2;\n                        y[j]=")
    choices = "".join(
        f"case {n}: im308_7_{n}(tile,y,out,aux); break;" for n in range(1, 4)
    )
    dispatch = "im111_dispatch(take,tile,y,out);"
    return inject(
        text,
        dispatch,
        f"if(arm==2) {dispatch} else switch(take){{{choices} default: abort();}}",
    )


def helpers(packet):
    baseline = gen.baseline.emit(packet)
    need(
        sha(encode(packet) + b"\n") == gen.PACKET and sha(baseline) == gen.LEGACY,
        "unknown predecessor",
    )
    return "\n".join(
        [
            baseline.decode(),
            "struct Pre{int s[8][4];};",
            "static inline __m256i im308_header(const uint8_t *p){",
            gen.decode(),
            "}",
            *(gen.body(7, n) for n in (1, 2, 3)),
        ]
    )


def generate(raw, packet):
    guard = inject(legacy.split.guard(), "im110_rows : 2", "im110_rows : im330_outputs")

    def instrument(text):
        text = inject(text, build.QUANT, guard + build.QUANT)
        key = "        // compute each matrix multiplication in sequence"
        text = inject(text, key, PREPARE + key)
        mark = "            for (int ir1 = 0; ir1 < nr1; ir1++) {"
        return inject(text, mark, reuse() + mark) + "\n        };\n" + MEASURE

    output = build.patch(raw, header(), instrument).decode()
    anchor = "class tensor_traits_base : public ggml::cpu::tensor_traits {"
    return inject(output, anchor, helpers(packet) + "\n" + anchor).encode()
