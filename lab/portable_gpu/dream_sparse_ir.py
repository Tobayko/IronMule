"""Synthesize a paired nibble/dequantization dataflow for sparse down projections.

Only the original 512 -> 2048 Q5_K x Q8_K, below the GGML tiled
threshold. There is no code-string input or serving default. Every
candidate uses the same FP32 operations as the pinned vector dot.
"""

import itertools
from dataclasses import asdict, dataclass

from ironmule._experience_store import encode, sha

from .dream_match import need

PROFILE = "1db20b750e51cc7f60aaabf099789b912e6a8aabe3cb37d89d08471b42a4ace0"
QUANTS = "1fcccdd16e4b3a3244e078796aebcd4022380022032c8c2f1ce156e5fa31582c"
ISA = frozenset(
    (
        "avx2",
        "avx512f",
        "avx512bw",
        "avx512dq",
        "avx512vl",
        "avx512_vnni",
        "f16c",
        "fma",
    )
)
TYPES = ("signed_pairs", "four_byte_dot")
HIGH = ("predicate", "shift")
LABELS = ("reuse", "dot", "fifth_bit")


@dataclass(frozen=True, order=True)
class Plan:
    reuse: int
    dot: str
    fifth_bit: str

    def __post_init__(self):
        need(
            type(self.reuse) is int
            and 1 <= self.reuse <= 7
            and type(self.dot) is str
            and self.dot in TYPES
            and type(self.fifth_bit) is str
            and self.fifth_bit in HIGH,
            "unsupported sparse dataflow",
        )

    @property
    def symbol(self):
        return "im_sparse_" + sha(encode(asdict(self)))[:16]

    def parts(self, n):
        need(type(n) is int and 1 <= n <= 7, "unsupported sparse assignment")
        return [min(n - j, self.reuse) for j in range(0, n, self.reuse)]

    @property
    def registers(self):
        # Floats and min offsets plus the integer dot accumulator per input.
        # Reserve eight ZMM temporaries and four for masks, scales and layout.
        return 12 + 3 * self.reuse

    def changes(self, other):
        return tuple(k for k in LABELS if getattr(self, k) != getattr(other, k))


def bounds():
    """Conservative bounds include every int8 activation, not just GGML quantizer outputs."""
    pair = 31 * 128 * 2
    word = pair * 2 * 63
    fold = word * 8
    negative = 128 * 32 * 63 * 8
    need(
        pair < 2**15 and 128 * 32 < 2**15 and max(fold, negative) < 2**23,
        "integer saturation",
    )
    return {
        "signed_pair": pair,
        "scaled_word": word,
        "lane_total": fold,
        "offset_total": negative,
    }


def universe():
    return tuple(Plan(*v) for v in itertools.product(range(1, 8), TYPES, HIGH))


def propose(profile, features):
    need(
        sha(encode(profile) + b"\n") == PROFILE
        and not any(
            profile[k] for k in ("adopt", "hardware_limit", "g2", "cause_confirmed")
        ),
        "untrusted reference profile",
    )
    if not ISA <= set(features):
        return {"action": "pause", "reason": "local_isa", "adopt": False}
    views = {}
    for group in ("search", "holdout", "55", "55_26", "sixteen", "149"):
        sample = profile["groups"][group]
        room = sample["scenario"]["small"]
        views[group] = {
            "ns": room["elapsed_ns"],
            "assignments": sample["assignments"]["small"],
            "ceiling": room["max_wall_fraction"],
            "if_half": room["if_twice_wall"],
        }
    need(all(views[g]["assignments"] > 0 for g in views), "unobserved expert path")
    # Keep at least eight spare registers on a 32-vector target. Generate
    # matched paths with and without sharing across the selected input rows.
    options = universe()
    reuse = max(p.reuse for p in options if p.registers <= 24)
    chosen = [p for p in options if p.reuse in (1, reuse)]
    need(reuse > 1 and len(chosen) == 8, "incomplete interventions")
    return {
        "action": "isolated_sparse_factorial",
        "profile": PROFILE,
        "unit": QUANTS,
        "op": "Q5_K_Q8_K_512_to_2048",
        "domain": [1, 7],
        "source": "integer_reduction_and_fifth_bit_extraction",
        "matched": list(LABELS),
        "programs": [asdict(v) for v in chosen],
        "required": sorted(ISA),
        "opportunities": views,
        "bounds": bounds(),
        "upstream_tiled_unchanged": True,
        "adopt": False,
        "gpu_effect": None,
    }


def unpack(program, j):
    """Emit 64 unsigned codes in two contiguous halves, for one 64-value slab."""
    chunk = [
        f"const __m512i packed=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(q->qs+{32 * j})));",
        "const __m512i bits=_mm512_and_si512(_mm512_mask_srli_epi16(packed,0xffff0000U,packed,4),nibble);",
    ]
    if program.fifth_bit == "predicate":
        chunk.extend(
            [
                f"const __m512i sel=_mm512_mask_blend_epi8(0xffffffff00000000ULL,_mm512_set1_epi8({1 << (2 * j)}),_mm512_set1_epi8((char){2 << (2 * j)}));",
                "const __mmask64 hits=_mm512_test_epi8_mask(h,sel);",
                "const __m512i a=_mm512_mask_add_epi8(bits,hits,bits,_mm512_set1_epi8(16));",
            ]
        )
    else:
        chunk.extend(
            [
                f"const __m512i sel=_mm512_mask_blend_epi16(0xffff0000U,_mm512_set1_epi16({2 * j}),_mm512_set1_epi16({2 * j + 1}));",
                "const __m512i high=_mm512_and_si512(_mm512_srlv_epi16(h,sel),_mm512_set1_epi8(1));",
                "const __m512i a=_mm512_or_si512(bits,_mm512_slli_epi16(high,4));",
            ]
        )
    size, upper = (
        (16, "0xffff0000U") if program.dot == "signed_pairs" else (32, "0xff00U")
    )
    chunk.append(
        f"const __m512i sc=_mm512_mask_blend_epi{size}({upper},_mm512_set1_epi{size}(scales[{2 * j}]),_mm512_set1_epi{size}(scales[{2 * j + 1}]));"
    )
    return chunk


def core(program, n):
    """Specialize one complete two-block reduction. Only integers in the inner loop."""
    key = program.symbol + "_" + str(n)
    lines = [
        f"static __attribute__((noinline)) void {key}(const block_q5_K *x,const struct im_sparse_io *io,int start,int stop){{"
    ]
    add = lines.append
    add("const __m512i nibble=_mm512_set1_epi8(15);")
    for t in range(n):
        add(f"const block_q8_K *y{t}=io[{t}].src;")
        add(f"__m128i sum{t}[2];")
        add("for(int i=0;i<2;i++){")
        add(f"const __m256i z=_mm256_loadu_si256((const __m256i*)y{t}[i].bsums);")
        add(
            f"sum{t}[i]=_mm_hadd_epi16(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));"
        )
        add("}")
    add("for(int r=start;r<stop;++r){")
    for t in range(n):
        add(f"__m256 out{t}=_mm256_setzero_ps();")
        add(f"float bias{t}=0.f;")
    add("for(int i=0;i<2;i++){")
    add("const block_q5_K *q=x+2*r+i;")
    add("const float dw=_cvtsh_ss(q->d),dm=_cvtsh_ss(q->dmin);")
    add("uint32_t tmp[4]; memcpy(tmp,q->scales,12);")
    add("tmp[3]=((tmp[2]>>4)&0x0f0f0f0f)|(((tmp[1]>>6)&0x03030303)<<4);")
    add("const uint32_t lowmins=tmp[1]&0x3f3f3f3f;")
    add("tmp[1]=(tmp[2]&0x0f0f0f0f)|(((tmp[0]>>6)&0x03030303)<<4);")
    add("tmp[0]&=0x3f3f3f3f; tmp[2]=lowmins;")
    add("const uint8_t *scales=(const uint8_t*)tmp;")
    add(
        "const __m128i mins=_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(scales+8)));"
    )
    add(
        "const __m512i h=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)q->qh));"
    )
    for t in range(n):
        add(f"__m512i z{t}=_mm512_setzero_si512();")
        add("{")
        add(f"__m128i v=_mm_madd_epi16(mins,sum{t}[i]);")
        add("v=_mm_add_epi32(v,_mm_srli_si128(v,8));")
        add("v=_mm_add_epi32(v,_mm_srli_si128(v,4));")
        add(
            f"bias{t}=__builtin_fmaf(-y{t}[i].d*dm,(float)_mm_cvtsi128_si32(v),bias{t});"
        )
        add("}")
    for j in range(4):
        add("{")
        lines.extend(unpack(program, j))
        for t in range(n):
            add(
                f"const __m512i y_{t}=_mm512_loadu_si512((const void*)(y{t}[i].qs+{64 * j}));"
            )
            if program.dot == "signed_pairs":
                add(f"z{t}=_mm512_dpwssd_epi32(z{t},_mm512_maddubs_epi16(a,y_{t}),sc);")
            else:
                add(
                    f"const __m512i dot_{t}=_mm512_dpbusd_epi32(_mm512_setzero_si512(),a,y_{t});"
                )
                add(f"z{t}=_mm512_add_epi32(z{t},_mm512_mullo_epi32(dot_{t},sc));")
        add("}")
    for t in range(n):
        add("{")
        add(
            f"const __m256i v=_mm256_add_epi32(_mm512_castsi512_si256(z{t}),_mm512_extracti64x4_epi64(z{t},1));"
        )
        add(
            f"out{t}=_mm256_fmadd_ps(_mm256_set1_ps(y{t}[i].d*dw),_mm256_cvtepi32_ps(v),out{t});"
        )
        add("}")
    add("}")
    for t in range(n):
        add("{")
        add(
            f"__m128 v=_mm_add_ps(_mm256_extractf128_ps(out{t},1),_mm256_castps256_ps128(out{t}));"
        )
        add("v=_mm_add_ps(v,_mm_movehl_ps(v,v)); v=_mm_add_ss(v,_mm_movehdup_ps(v));")
        add(f"io[{t}].dst[r]=_mm_cvtss_f32(v)+bias{t};")
        add("}")
    add("}}")
    return "\n".join(lines)


def emit(program):
    need(type(program) is Plan and program.registers <= 32, "invalid sparse program")
    m = program.reuse
    lines = [core(program, j) for j in range(1, m + 1)]
    lines.append(
        f"static void {program.symbol}(const block_q5_K *x,const struct im_sparse_io *io,int n,int first,int end){{"
    )
    lines.append(f"for(;n>={m};io+={m},n-={m}) {program.symbol}_{m}(x,io,first,end);")
    for j in range(1, m):
        lines.append(f"if(n=={j}) {program.symbol}_{j}(x,io,first,end);")
    lines.append("}")
    return "\n".join(lines)
