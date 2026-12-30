"""Plan split packets from measured routing. Generate packed Q4_K × Q8_K SIMD."""

from ironmule._experience_store import encode, sha

from . import dream_head107_codegen as cpu
from .dream_match import need


def groups(n, limit):
    need(type(n) is int and 0 <= n <= 128 and limit in (1, 2, 3), "packet")
    if limit == 1 or n <= 1:
        return [1] * n
    if limit == 2:
        return [2] * (n // 2) + [1] * (n % 2)
    # Spend two pairs for a remainder of four. Avoid a trailing singleton.
    pairs = n % 3 and 3 - n % 3
    return [3] * ((n - pairs * 2) // 3) + [2] * pairs


def plan(assessment, isa):
    need(
        cpu.ISA.issubset(isa)
        and assessment["next"] == "share_expert_unpack"
        and len(assessment["cases"]) == 3,
        "wrong hardware or profile",
    )
    # Per activation: 2 float sums, 2 integer sums and 2 partial byte dots.
    # Reserve 12 vector registers for unpacking, scales and broadcasts.
    choices = []
    for limit in (1, 2, 3):
        if 6 * limit + 12 > 32:
            continue
        scores = []
        for row in assessment["cases"]:
            need(
                row["eligible"]
                and row["routed"] == sum(n * f for n, f in row["widths"]),
                "missing histogram",
            )
            scores.append(sum(len(groups(n, limit)) * f for n, f in row["widths"]))
        choices.append([limit, scores])
    width = min(choices, key=lambda p: (sum(p[1]), p[0]))[0]
    need(width > 1, "no reuse")
    return {
        "source": sha(encode(assessment)),
        "isa": sorted(cpu.ISA),
        "choices": choices,
        "width": width,
        "projection": "Q4_K_8x8",
        "workers": 2,
        "k": 2048,
        "m": 512,
        "gain": None,
        "adopt": False,
        "gpu_effect": None,
        "transfer": None,
    }


PREAMBLE = r"""
// One packed group comprises eight output channels. Adjacent i32 lanes
// hold two partial dot products of 16 bytes each. A partial is bounded
// by 16*15*128, so narrowing to signed i16 below is lossless.
static_assert(sizeof(block_q4_Kx8)==1152 && sizeof(block_q8_K)==292);
static inline __m512i im111_broadcast(const int8_t *p){
    int64_t word;
    memcpy(&word,p,sizeof(word));
    return _mm512_set1_epi64(word);
}
static inline __m128i im111_scales(const uint8_t *p){
    // 8 scales followed by 8 min coefficients, in natural channel order.
    uint32_t a,b,c;
    memcpy(&a,p,4); memcpy(&b,p+4,4); memcpy(&c,p+8,4);
    return _mm_set_epi32(((c>>4)&0x0f0f0f0f)|((b>>2)&0x30303030),b&0x3f3f3f3f,
                        (c&0x0f0f0f0f)|((a>>2)&0x30303030),a&0x3f3f3f3f);
}
"""
TILE = r"""
static inline void im111_packWIDTH(const block_q4_Kx8 *x,const block_q8_K *const *ys,float *const *dst) {
    for(int col=0;col<256;col+=8){
        const auto *tile=x+col;
        INIT
        for(int k=0;k<8;++k){
            const auto &w=tile[k];
            const __m256 d=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)w.d));
            const __m256 m=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)w.dmin));
            BLOCK
            for(int g=0;g<4;++g){
                const __m128i a=im111_scales(w.scales+24*g);
                const __m128i b=im111_scales(w.scales+24*g+12);
                const __m256i sl=_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(a,a));
                const __m256i sh=_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(b,b));
                const __m256i mins=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(a,b));
                PARTIAL
                for(int u=0;u<4;++u){
                    const auto packed=_mm512_loadu_si512(w.qs+256*g+64*u);
                    const auto mask=_mm512_set1_epi8(15);
                    const auto lo=_mm512_and_si512(packed,mask);
                    const auto hi=_mm512_and_si512(_mm512_srli_epi16(packed,4),mask);
                    DOTS
                }
                REDUCE
            }
            ACC
        }
        STORE
    }
}
"""
SNIPPETS = {
    "INIT": "__m256 fI=_mm256_setzero_ps(), hI=_mm256_setzero_ps();",
    "BLOCK": """const block_q8_K &yI=ys[I][k];
            __m256i qI=_mm256_setzero_si256(), zI=_mm256_setzero_si256();""",
    "PARTIAL": """__m512i lI=_mm512_setzero_si512(), rI=_mm512_setzero_si512();""",
    "DOTS": """lI=_mm512_dpbusd_epi32(lI,lo,im111_broadcast(yI.qs+g*64+8*u));
                    rI=_mm512_dpbusd_epi32(rI,hi,im111_broadcast(yI.qs+g*64+8*u+32));""",
    "REDUCE": """qI=_mm256_dpwssd_epi32(qI,_mm512_cvtepi32_epi16(lI),sl);
                qI=_mm256_dpwssd_epi32(qI,_mm512_cvtepi32_epi16(rI),sh);
                const int16_t *bsI=yI.bsums+4*g;
                const auto sumsI=_mm_setr_epi16(bsI[0]+bsI[1],bsI[2]+bsI[3],0,0,0,0,0,0);
                zI=_mm256_dpwssd_epi32(zI,mins,_mm256_broadcastd_epi32(sumsI));""",
    "ACC": """const __m256 dyI=_mm256_set1_ps(yI.d);
            fI=_mm256_fmadd_ps(_mm256_cvtepi32_ps(qI),_mm256_mul_ps(d,dyI),fI);
            hI=_mm256_fmadd_ps(_mm256_cvtepi32_ps(zI),_mm256_mul_ps(m,dyI),hI);""",
    "STORE": "_mm256_storeu_ps(dst[I]+col,_mm256_sub_ps(fI,hI));",
}


def emit(recipe):
    limit = recipe["width"]
    need(
        type(limit) is int and limit in (2, 3) and recipe["isa"] == sorted(cpu.ISA),
        "unbound ISA",
    )
    functions = []
    cases = []
    for n in range(1, limit + 1):
        block = TILE.replace("WIDTH", str(n))
        for marker, snippet in SNIPPETS.items():
            body = "\n".join(snippet.replace("I", str(i)) for i in range(n))
            need(block.count(marker) == 1, "incomplete SIMD lowering")
            block = block.replace(marker, body)
        functions.append(block)
        cases.append(f"case {n}: im111_pack{n}(x,y,dst); break;")
    schedule = [groups(k, limit)[0] if k else 0 for k in range(129)]
    switch = "".join(cases)
    return (
        PREAMBLE
        + "".join(functions)
        + f"""
static constexpr int im111_sizes[129]={{{",".join(map(str, schedule))}}};
static inline void im111_dispatch(int n,const block_q4_Kx8 *x,const block_q8_K *const *y,float *const *dst){{
    switch(n){{{switch} default: abort();}}
}}
"""
    ).encode()
