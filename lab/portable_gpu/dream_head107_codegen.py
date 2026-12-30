"""Generate one scoped Q6_K projection with separate stock reduction contracts."""

from statistics import median

from ironmule._experience_store import encode, sha

from .dream_match import need

WIDTHS = (2, 16, 3, 14, 4, 13, 5, 10, 6, 9, 7, 8)
CASES = tuple((10701 + i, n, 55 if n == 2 else 23 + i) for i, n in enumerate(WIDTHS))
ISA = {"avx512f", "avx512bw", "avx512_vnni", "avx512vl", "avx2", "fma", "f16c"}
TARGET = "MUL_MAT/q6_K"
PARENT = "8607f2f7f70f7cd82fb5ac59d22843c14d17a8067803f89d440926a1a29dfc02"


def plan(prior, waves, isa):
    need(
        sha(encode(prior)) == PARENT
        and prior["probe"] == TARGET
        and prior["stop_same_panel"],
        "no independent projection observation",
    )
    need(ISA.issubset(isa) and len(waves) == 3, "local SIMD contract")
    profiles = []
    for row in waves:
        need(len(row["calls"]) == 24, "partial scope")
        by_width = {}
        for _, _, slots, ns, bins in row["calls"]:
            width = len(slots)
            count, duration = bins[TARGET][:2]
            need(
                count == 1 and 0 < duration <= ns and 1 <= width <= 16,
                "incomplete exposure",
            )
            by_width[width] = by_width.get(width, 0) + duration
        total = row["wave_ns"]
        target = row["calls"][row["pair"]["ordinal"]]
        need(len(target[2]) == 2 and target[1], "missing paired output")
        profiles.append(
            {
                "wave_ns": total,
                "width_ns": sorted([k, v] for k, v in by_width.items()),
                "narrow_share": sum(v for k, v in by_width.items() if 2 <= k < 8)
                / total,
                "wide_share": sum(v for k, v in by_width.items() if k >= 8) / total,
                "pair_share": target[4][TARGET][1] / target[3],
            }
        )
    # Scale the generated group size with the observed width and register cap.
    # Per weight row reserve one result and two partial dot-product vectors.
    choices = [
        i for i in (1, 2, 4, 8, 16) if i * 3 + 8 <= 32 and (248320 // 2) % i == 0
    ]
    group = max(choices)
    need(
        all(p["wide_share"] > p["narrow_share"] > 0 for p in profiles),
        "changed dominant regime",
    )
    return {
        "profiles": profiles,
        "isa": sorted(ISA),
        "group": group,
        "layouts": choices,
        "minimum_width": min(WIDTHS),
        "maximum_width": max(WIDTHS),
        "twice_as_fast_wave_scenario": median(
            p["narrow_share"] + p["wide_share"] for p in profiles
        )
        / 2,
        "input": sha(encode(waves)),
        "parent": PARENT,
        "gpu_effect": None,
        "adopt": False,
        "launch_authorized": False,
    }


PREAMBLE = r"""
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
static_assert(sizeof(block_q6_K)==210 && sizeof(block_q8_K)==292);
static constexpr int steps=8, vocabulary=248320;
static inline float horizontal(__m256 v){
    __m128 s=_mm_add_ps(_mm256_extractf128_ps(v,1),_mm256_castps256_ps128(v));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_movehdup_ps(s)));
}
"""


# Within each 128-code half, two 32-byte low-nibble runs precede the
# corresponding high-nibble runs. qh contributes two bits per run.
def offsets(t):
    need(type(t) is int and 0 <= t < 8, "slice")
    return (t // 4 * 64 + t % 2 * 32, t // 4 * 32, 4 * ((t % 4) // 2), 2 * (t % 4))


def slice_code(t):
    low, high, shift, extra = offsets(t)
    return f"""
    {{
        const __m256i lo=_mm256_loadu_si256((const __m256i *)(x.ql+{low}));
        const __m256i hi=_mm256_loadu_si256((const __m256i *)(x.qh+{high}));
        const auto w=_mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(lo,{shift}),_mm256_set1_epi8(15)),
          _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hi,{extra}),4),_mm256_set1_epi8(48)));
        const auto scale=_mm256_inserti128_si256(
          _mm256_castsi128_si256(_mm_set1_epi16(x.scales[{2 * t}])),
          _mm_set1_epi16(x.scales[{2 * t + 1}]),1);
        #pragma GCC unroll 7
        for(int j=0;j<N;j++){{
            auto q=_mm256_loadu_si256((const __m256i*)(y[j*steps+k].qs+{32 * t}));
            sums[j]=_mm256_dpwssd_epi32(sums[j],_mm256_maddubs_epi16(w,q),scale);
        }}
    }}"""


def narrow():
    return (
        r"""
template<int N> static void narrow(int start,int end,const block_q6_K *a,const block_q8_K *y,float *c){
    for(int row=start;row<end;row++){
        __m256 acc[N]={};
        for(int k=0;k<steps;k++){
            const auto &x=a[row*steps+k];
            const auto scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)x.scales));
            __m256i sums[N];
            #pragma GCC unroll 7
            for(int j=0;j<N;j++){
                auto v=_mm256_loadu_si256((const __m256i*)y[j*steps+k].bsums);
                sums[j]=_mm256_sub_epi32(_mm256_setzero_si256(),_mm256_slli_epi32(_mm256_madd_epi16(v,scales),5));
            }
"""
        + "".join(slice_code(t) for t in range(8))
        + r"""
            #pragma GCC unroll 7
            for(int j=0;j<N;j++){
                float d=_cvtsh_ss(x.d)*y[j*steps+k].d;
                acc[j]=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(sums[j]),acc[j]);
            }
        }
        for(int j=0;j<N;j++) c[j*vocabulary+row]=horizontal(acc[j]);
    }
}
"""
    )


def wide(group):
    need(type(group) is int and group in (1, 2, 4, 8), "invalid register allocation")
    # Keep activations resident for all output rows. Form weight broadcasts
    # directly from compressed codes and fuse the -32 offset into DPBUSD.
    return (
        f"static constexpr int band={group};\n"
        + r"""
struct alignas(64) panel {
    int32_t code[64][16], correction[16][16];
    float d[16];
};
static void wide(int n,int start,int end,const block_q6_K *a,const block_q8_K *y,float *c){
    alignas(64) panel p[steps]={};
    for(int j=0;j<n;j++) for(int k=0;k<steps;k++){
        const auto &b=y[j*steps+k];
        p[k].d[j]=b.d;
        for(int u=0;u<64;u++) std::memcpy(&p[k].code[u][j],b.qs+4*u,4);
        for(int s=0;s<16;s++) p[k].correction[s][j]=-32*b.bsums[s];
    }
    for(int row=start;row<end;row+=band){
        __m512 acc[band]={};
        for(int k=0;k<steps;k++){
            __m512i sums[band]={};
            for(int s=0;s<16;s++){
                const auto bias=_mm512_load_si512(p[k].correction[s]);
                const int part=s/8, run=(s/2)%4, sub=s%2;
                const int li=part*64+(run%2)*32+sub*16, hi=part*32+sub*16;
                const auto c0=_mm512_load_si512(p[k].code[4*s]);
                const auto c1=_mm512_load_si512(p[k].code[4*s+1]);
                const auto c2=_mm512_load_si512(p[k].code[4*s+2]);
                const auto c3=_mm512_load_si512(p[k].code[4*s+3]);
                #pragma GCC unroll 8
                for(int r=0;r<band;r++){
                    const auto &x=a[(row+r)*steps+k];
                    auto l=_mm_loadu_si128((const __m128i*)(x.ql+li));
                    auto h=_mm_loadu_si128((const __m128i*)(x.qh+hi));
                    auto w=_mm_or_si128(_mm_and_si128(_mm_srli_epi16(l,4*(run/2)),_mm_set1_epi8(15)),
                         _mm_and_si128(_mm_slli_epi16(_mm_srli_epi16(h,2*run),4),_mm_set1_epi8(48)));
                    auto v=_mm512_dpbusd_epi32(bias,_mm512_set1_epi32(_mm_extract_epi32(w,0)),c0);
                    v=_mm512_dpbusd_epi32(v,_mm512_set1_epi32(_mm_extract_epi32(w,1)),c1);
                    v=_mm512_dpbusd_epi32(v,_mm512_set1_epi32(_mm_extract_epi32(w,2)),c2);
                    v=_mm512_dpbusd_epi32(v,_mm512_set1_epi32(_mm_extract_epi32(w,3)),c3);
                    sums[r]=_mm512_add_epi32(sums[r],_mm512_mullo_epi32(v,_mm512_set1_epi32(x.scales[s])));
                }
            }
            for(int r=0;r<band;r++){
                auto u=_mm512_mul_ps(_mm512_cvtepi32_ps(sums[r]),_mm512_set1_ps(_cvtsh_ss(a[(row+r)*steps+k].d)));
                acc[r]=_mm512_fmadd_ps(u,_mm512_load_ps(p[k].d),acc[r]);
            }
        }
        alignas(64) float out[band][16];
        for(int r=0;r<band;r++) _mm512_store_ps(out[r],acc[r]);
        for(int j=0;j<n;j++) for(int r=0;r<band;r++) c[j*vocabulary+row+r]=out[r][j];
    }
}
"""
    )


def emit(recipe):
    need(
        recipe["parent"] == PARENT
        and recipe["isa"] == sorted(ISA)
        and recipe["group"] == 8,
        "unsupported code generation",
    )
    cases = "".join(
        f"case {n}: narrow<{n}>(lo,hi,a,b,c); return;\n" for n in range(2, 8)
    )
    return (
        PREAMBLE
        + narrow()
        + wide(recipe["group"])
        + r"""
extern "C" void im107_project(int n,int lo,int hi,const void *left,const void *right,float *c){
    const auto *a=static_cast<const block_q6_K*>(left);
    const auto *b=static_cast<const block_q8_K*>(right);
    if(n<2 || n>16 || lo<0 || hi>vocabulary || lo>=hi || (hi-lo)%band) std::abort();
    switch(n){
"""
        + cases
        + r"""
        default: wide(n,lo,hi,a,b,c);
    }
}
"""
    ).encode()
