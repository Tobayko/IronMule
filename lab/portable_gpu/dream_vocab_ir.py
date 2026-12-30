"""Synthesize exact lane-preserving Q6_K reductions for both vocabulary reductions.

Each pass uses the same eight accumulator lanes as GGML for widths <8.
New schedules decide which pairs of bit planes feed an instruction, how to
expand signed scales and how to contract signed inputs. No source parameter.
"""

from dataclasses import asdict, dataclass
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_head107_codegen as old
from .dream_match import need

PAIRS = ("adjacent", "nibble")
SCALES = ("permutation", "broadcast")
CONTRACT = ("pair_word", "quad_byte")
WIDTHS = tuple(range(1, 8))


@dataclass(frozen=True)
class Plan:
    pairing: str
    scales: str
    contract: str

    def __post_init__(self):
        need(
            type(self.pairing) is type(self.scales) is type(self.contract) is str
            and self.pairing in PAIRS
            and self.scales in SCALES
            and self.contract in CONTRACT,
            "invalid vocabulary contraction",
        )

    @property
    def symbol(self):
        return "im_vocab_" + sha(encode(asdict(self)))[:16]

    def slabs(self):
        # A pair consumes either adjacent activations or both nibbles
        # of one packed run, requiring a different placement of the inputs.
        d = 1 if self.pairing == "adjacent" else 2
        return tuple((4 * k + j, 4 * k + j + d) for k in range(2) for j in (0, 3 - d))

    def schedule(self):
        rows = self.slabs()
        need(
            sorted(j for row in rows for j in row) == list(range(8)),
            "vocabulary layout is not a partition",
        )
        result = []
        for pair in rows:
            offsets = [old.offsets(t) for t in pair]
            need(offsets[0][1] == offsets[1][1], "unmatched high bits")
            result.append(
                {
                    "slices": list(pair),
                    "scale_indices": [2 * t + j for t in pair for j in range(2)],
                    "activations": [32 * t for t in pair],
                    "low": [entry[0] for entry in offsets],
                    "high": offsets[0][1],
                    "low_right": [entry[2] for entry in offsets],
                    "high_right": [entry[3] for entry in offsets],
                }
            )
        return result


def universe():
    return tuple(Plan(*v) for v in product(PAIRS, SCALES, CONTRACT))


def bounds():
    # Bound using signed int8 scales and inputs. Integer addition before
    # conversion is exact. Conversion itself can round exactly as in GGML.
    pair = 63 * 128 * 2
    word = pair * 2 * 128
    signed = word * 8
    bias = 32 * 128 * 128 * 32
    need(pair < 2**15 and signed + bias < 2**31, "unsupported integer range")
    return {"pair": pair, "word": word, "weighted_lane": signed, "bias_lane": bias}


def split_shift(var, shifts):
    l, r = shifts
    if l == r:
        return f"_mm512_srli_epi16({var},{l})" if l else var
    if not l:
        return f"_mm512_mask_srli_epi16({var},0xffff0000U,{var},{r})"
    n = f"_mm512_mask_blend_epi16(0xffff0000U,_mm512_set1_epi16({l}),_mm512_set1_epi16({r}))"
    return f"_mm512_srlv_epi16({var},{n})"


def block(p, data):
    need(type(p) is Plan and data in p.schedule(), "foreign bit slices")
    left, right = data["low"]
    a, b = data["activations"]
    g, h, k, l = data["scale_indices"]
    lines = ["{"]
    emit = lines.append
    if left == right:
        emit(
            f"const auto raw=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(x.ql+{left})));"
        )
    else:
        need(right == left + 32, "unbounded nibble read")
        emit(f"const auto raw=_mm512_loadu_si512(x.ql+{left});")
    emit(
        f"const auto hi=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(x.qh+{data['high']})));"
    )
    emit(
        f"const auto lo=_mm512_and_si512({split_shift('raw', data['low_right'])},_mm512_set1_epi8(15));"
    )
    emit(
        f"const auto top=_mm512_and_si512({split_shift('hi', data['high_right'])},_mm512_set1_epi8(3));"
    )
    emit("const auto unsigned_code=_mm512_or_si512(lo,_mm512_slli_epi16(top,4));")
    if p.scales == "permutation":
        indices = ",".join(str(j) for j in reversed([g, h, k, l]) for _ in range(8))
        emit(
            f"const auto scale=_mm512_permutexvar_epi16(_mm512_set_epi16({indices}),_mm512_broadcast_i64x4(scales));"
        )
    else:
        emit(f"auto scale=_mm512_set1_epi16(x.scales[{g}]);")
        for idx, mask in zip(
            (h, k, l), ("0xff00U", "0xff0000U", "0xff000000U"), strict=True
        ):
            emit(f"scale=_mm512_mask_set1_epi16(scale,{mask},x.scales[{idx}]);")
    if p.contract == "quad_byte":
        emit("const auto scale32=_mm512_srai_epi32(scale,16);")
    emit("#pragma GCC unroll 7")
    emit("for(int j=0;j<N;j++){")
    emit("const auto *v=y[j*steps+i].qs;")
    if a + 32 == b:
        emit(f"const auto bytes=_mm512_loadu_si512(v+{a});")
    else:
        emit(
            f"const auto bytes=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(v+{a}))),_mm256_loadu_si256((const __m256i*)(v+{b})),1);"
        )
    if p.contract == "pair_word":
        emit(
            "sums[j]=_mm512_dpwssd_epi32(sums[j],_mm512_maddubs_epi16(unsigned_code,bytes),scale);"
        )
    else:
        emit(
            "const auto dot=_mm512_dpbusd_epi32(_mm512_setzero_si512(),unsigned_code,bytes);"
        )
        emit("sums[j]=_mm512_add_epi32(sums[j],_mm512_mullo_epi32(dot,scale32));")
    emit("}}")
    return "\n".join(lines)


def kernel(plan):
    need(type(plan) is Plan, "invalid vocabulary schedule")
    return f"""
template<int N> static __attribute__((noinline)) void {plan.symbol}(
    int lo,int hi,const block_q6_K *weights,const block_q8_K *y,float *c){{
    static_assert(N>=1 && N<=7);
    for(int row=lo;row<hi;++row){{
        __m256 acc[N]={{}};
        for(int i=0;i<steps;i++){{
            const block_q6_K &x=weights[row*steps+i];
            const auto scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)x.scales));
            __m512i sums[N]={{}};
            {chr(10).join(block(plan, data) for data in plan.schedule())}
            const float dx=_cvtsh_ss(x.d);
            #pragma GCC unroll 7
            for(int j=0;j<N;j++){{
                const auto &v=y[j*steps+i];
                const auto sum=_mm256_add_epi32(_mm512_castsi512_si256(sums[j]),_mm512_extracti64x4_epi64(sums[j],1));
                const auto input=_mm256_loadu_si256((const __m256i*)v.bsums);
                const auto bias=_mm256_slli_epi32(_mm256_madd_epi16(input,scales),5);
                const auto dot=_mm256_sub_epi32(sum,bias);
                acc[j]=_mm256_fmadd_ps(_mm256_set1_ps(dx*v.d),_mm256_cvtepi32_ps(dot),acc[j]);
            }}
        }}
        for(int j=0;j<N;j++) c[j*vocabulary+row]=horizontal(acc[j]);
    }}
}}"""


# The tiled backend reduces all integer columns before multiplying by d.
# Repeating this permutation in registers avoids a temporary unpacked vocabulary.
REDUCE = r"""
static inline __m256i horizontal8(const __m256i *v){
    const auto ab=_mm256_hadd_epi32(v[0],v[1]);
    const auto cd=_mm256_hadd_epi32(v[2],v[3]);
    const auto ef=_mm256_hadd_epi32(v[4],v[5]);
    const auto gh=_mm256_hadd_epi32(v[6],v[7]);
    const auto a=_mm256_hadd_epi32(ab,cd);
    const auto b=_mm256_hadd_epi32(ef,gh);
    return _mm256_add_epi32(_mm256_permute2x128_si256(a,b,0x20),_mm256_permute2x128_si256(a,b,0x31));
}
"""


def tiled(p):
    need(type(p) is Plan, "invalid slab plan")
    dots = "\n".join(block(p, part) for part in p.schedule())
    need(dots.count("y[j*steps+i].qs") == 4, "invalid activation slots")
    dots = dots.replace("y[j*steps+i].qs", "cells[i][j].qs").replace(
        "unroll 7", "unroll 16"
    )
    return f"""
template<int N> static __attribute__((noinline)) void full_{p.symbol}(
    int n,int lo,int hi,const block_q6_K *weights,const block_q8_K *y,float *c){{
    static_assert(N==8 || N==16);
    // Padding is private. Never evaluate an input past n or export a padded logit.
    alignas(64) block_q8_K cells[steps][N]={{}};
    alignas(64) float scales_right[steps][N]={{}};
    for(int j=0;j<n;++j) for(int i=0;i<steps;++i){{
        cells[i][j]=y[j*steps+i];
        scales_right[i][j]=y[j*steps+i].d;
    }}
    for(int row=lo;row<hi;++row){{
        __m256 accumulated[N/8]={{}};
        for(int i=0;i<steps;++i){{
            const block_q6_K &x=weights[row*steps+i];
            const auto scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)x.scales));
            __m512i sums[N]={{}};
            {dots}
            const auto dx=_mm256_set1_ps(_cvtsh_ss(x.d));
            #pragma GCC unroll 2
            for(int g=0;g<N/8;++g){{
                __m256i columns[8];
                #pragma GCC unroll 8
                for(int j=0;j<8;++j){{
                    const int col=g*8+j;
                    const auto value=_mm256_add_epi32(_mm512_castsi512_si256(sums[col]),
                                                       _mm512_extracti64x4_epi64(sums[col],1));
                    const auto input=_mm256_loadu_si256((const __m256i*)cells[i][col].bsums);
                    const auto bias=_mm256_slli_epi32(_mm256_madd_epi16(input,scales),5);
                    columns[j]=_mm256_sub_epi32(value,bias);
                }}
                const auto xdot=_mm256_mul_ps(dx,_mm256_cvtepi32_ps(horizontal8(columns)));
                const auto yd=_mm256_load_ps(scales_right[i]+g*8);
                accumulated[g]=_mm256_fmadd_ps(xdot,yd,accumulated[g]);
            }}
        }}
        alignas(64) float out[N];
        for(int g=0;g<N/8;++g)_mm256_store_ps(out+g*8,accumulated[g]);
        for(int j=0;j<n;++j)c[j*vocabulary+row]=out[j];
    }}
}}"""


def signature(p, wide):
    need(type(p) is Plan and type(wide) is bool, "unknown body")
    return int(sha(encode({"layout": asdict(p), "tiled": wide}))[:8], 16)


OLD_TAG = int(sha(old.narrow().encode())[:8], 16)


def identified(p, wide):
    """Emit the receipt inside the selected no-inline kernel after all stores."""
    tag = signature(p, wide)
    source = tiled(p) if wide else kernel(p)
    start = "__attribute__((noinline)) void "
    need(source.count(start) == 1 and source.endswith("}"), "invalid output boundary")
    source = source.replace(start, "__attribute__((noinline)) uint32_t ")
    return source[:-1] + f"return {tag}U;\n}}"


def build(programs):
    need(
        type(programs) is tuple
        and len(programs) == 8
        and all(type(p) is Plan for p in programs)
        and programs == universe(),
        "unknown vocabulary experiment",
    )
    limits = bounds()
    need(
        8 * (limits["weighted_lane"] + limits["bias_lane"]) < 2**31,
        "horizontal overflow",
    )
    tags = {signature(p, w) for p in programs for w in (True, False)}
    need(
        len(tags) == 16 and 0 not in tags and OLD_TAG not in tags,
        "body identifier collision",
    )
    lines = [
        old.PREAMBLE,
        old.narrow(),
        REDUCE,
        *(identified(p, w) for p in programs for w in (True, False)),
    ]
    lines.append(r"""
extern "C" uint32_t im_vocab_call(int arm,int n,int lo,int hi,const void *x,const void *y,float *out){
    if (!x || !y || !out || lo<0 || lo>=hi || hi>vocabulary || n<1 || n>16) return 0;
    const auto *a=static_cast<const block_q6_K*>(x);
    const auto *b=static_cast<const block_q8_K*>(y);
    switch(arm){""")
    lines.append("case -1:switch(n){")
    for n in range(2, 8):
        lines.append(f"case {n}: narrow<{n}>(lo,hi,a,b,out); return {OLD_TAG}U;")
    lines.append("default:return 0;}")
    for arm, p in enumerate(programs, 1):
        key = p.symbol
        lines.append(f"case {arm}:switch(n){{")
        for n in WIDTHS:
            lines.append(f"case {n}:return {key}<{n}>(lo,hi,a,b,out);")
        lines.append(f"case 8:return full_{key}<8>(n,lo,hi,a,b,out);")
        lines.append(f"default:return full_{key}<16>(n,lo,hi,a,b,out);}}")
    lines.append("default:return 0;}}")
    return "\n".join(lines).encode()
