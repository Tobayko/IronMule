"""Plan a transposed activation panel for the residual Q8_0 projection."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_inner105_codegen as old
from .dream_match import need

SOURCE = "958cc3423d5f44661adfb23759cab57644a8f3f5ca156f88bff1b53a71f232e5"
ISA = {
    "avx512f",
    "avx512_vnni",
    "avx512bw",
    "avx512dq",
    "avx512vl",
    "f16c",
    "fma",
    "avx2",
}


def plan(profile, isa, l1):
    need(
        profile["next"] == "isolate_dense"
        and profile["largest"] == "dense"
        and ISA <= set(isa)
        and type(l1) is int
        and l1 in (32768, 49152, 65536),
        "missing local support",
    )
    treated = [r for r in profile["rows"] if r["mode"] == 3]
    need(len(treated) == 10, "missing treatment")
    costs = {}
    for row in treated:
        for name, value in row["shapes"].items():
            op, dtype, k, m, n, depth = name.split("/")
            if (
                op == "MUL_MAT"
                and dtype == "q8_0"
                and int(n) == row["case"][2] * 2
                and depth == "1"
            ):
                costs.setdefault(f"{k}/{m}", []).append(value / row["prefill_ns"])
    need(costs and all(len(v) == 10 for v in costs.values()), "missing projection")
    shares = {k: median(v) for k, v in costs.items()}
    target = max(shares, key=shares.get)
    need(target == "2048/8192", "unsupported dominant shape")
    # Estimate resident input bytes for one depth sweep. Hold two registers
    # per pair, one accumulator per output pair and six scratch registers.
    choices = []
    for rows in (1, 2, 4, 8):
        for pairs in range(1, 7):
            size = 64 * (34 * rows + 72 * pairs)
            if size + 2048 <= l1 and rows * pairs + 2 * pairs + 6 <= 32:
                choices.append([rows, pairs, size])
    rows, pairs, size = min(choices, key=lambda c: (c[2] / (c[0] * c[1]), -c[0] * c[1]))
    return {
        "target": target,
        "shares": shares,
        "rows": rows,
        "pairs": pairs,
        "footprint": size,
        "l1": l1,
        "isa": sorted(ISA),
        "search": choices,
        "source": sha(encode(profile)),
        "old_bytes_per_pair_block": 192,
        "new_bytes_per_pair_block": 72,
        "if_twice_as_fast": shares[target] / 2,
        "expect_smaller_time_than_prior": True,
        "adopt": False,
        "service_transfer": None,
    }


PREAMBLE = r"""
struct alignas(64) im114_panel {
    __m512i values[64*64];
    float scale[64*64][2];
};
static_assert(sizeof(im114_panel)==64*64*72);
static NOINLINE void im114_pack(const block_q8_0 *b,im114_panel &p,int n){
    for(int j=0;j<n/2;j+=SPAN){
        const int group=n/2-j<SPAN?n/2-j:SPAN;
        for(int l=0;l<64;l++) for(int t=0;t<group;++t){
            const auto &x=b[2*(j+t)*64+l],&y=b[(2*(j+t)+1)*64+l];
            const int at=j*64+l*group+t;
            const auto v=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)x.qs)),_mm256_loadu_si256((const __m256i*)y.qs),1);
            p.values[at]=_mm512_xor_si512(v,_mm512_set1_epi8(-128));
            p.scale[at][0]=unhalf(x.d);
            p.scale[at][1]=unhalf(y.d);
        }
    }
}
"""


def tile(rows, pairs):
    lines = [
        f"static inline void im114_{pairs}(const block_q8_0 *a,const im114_panel &p,float *out,int base){{"
    ]
    lines.extend(
        f"__m512 z{i}_{j}=_mm512_setzero_ps();"
        for i in range(rows)
        for j in range(pairs)
    )
    lines.extend(["for(int l=0;l<64;++l){", f"const int at=base*64+l*{pairs};"])
    for j in range(pairs):
        lines.extend(
            [
                f"const auto y{j}=p.values[at+{j}];",
                f"const auto d{j}=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(p.scale[at+{j}][0]),_mm512_set1_ps(p.scale[at+{j}][1]));",
            ]
        )
    for i in range(rows):
        lines.extend(
            [
                "{",
                f"const auto &w=a[{i}*64+l];",
                "const auto x=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)w.qs));",
                "const auto scale=_mm512_set1_ps(unhalf(w.d));",
                "const auto bias=_mm512_sub_epi32(_mm512_setzero_si512(),_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_set1_epi8(-128),x));",
            ]
        )
        for j in range(pairs):
            lines.append(
                f"z{i}_{j}=_mm512_fmadd_ps(_mm512_mul_ps(scale,d{j}),_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias,y{j},x)),z{i}_{j});"
            )
        lines.append("}")
    lines.append("}")
    for i in range(rows):
        for j in range(pairs):
            lines.extend(
                [
                    f"out[{2 * j}*8192+{i}]=hsum(_mm512_castps512_ps256(z{i}_{j}));",
                    f"out[{2 * j + 1}*8192+{i}]=hsum(_mm512_extractf32x8_ps(z{i}_{j},1));",
                ]
            )
    return "\n".join([*lines, "}"])


def emit(recipe):
    rows, pairs = recipe["rows"], recipe["pairs"]
    need(
        type(rows) is int
        and rows in (1, 2, 4, 8)
        and type(pairs) is int
        and 1 <= pairs <= 6
        and rows * pairs + 2 * pairs + 6 <= 32
        and recipe["isa"] == sorted(ISA),
        "invalid layout",
    )
    body = [PREAMBLE.replace("SPAN", str(pairs))]
    body.extend(tile(rows, j) for j in range(1, pairs + 1))
    body.extend(
        [
            "static NOINLINE void im114_run(const block_q8_0 *a,const im114_panel &p,float *out,int n,int lo){",
            f"for(int i=lo;i<lo+4096;i+={rows}){{",
            f"for(int j=0;j<n/2;j+={pairs}){{",
            f"switch(n/2-j<{pairs}?n/2-j:{pairs}){{",
        ]
    )
    body.extend(
        f"case {j}:im114_{j}(a+i*64,p,out+j*16384+i,j);break;"
        for j in range(1, pairs + 1)
    )
    return ("\n".join(body) + "\ndefault:abort();}}}}\n").encode()


def generate(previous, recipe, hooks, dispatch):
    need(sha(previous) == SOURCE, "foreign kernel")
    text = previous.decode()
    begin = text.index("        const int mode=im105_mode;")
    end = text.index("#elif defined(__ARM_FEATURE_DOTPROD)", begin)
    text = old.base.build.inject(text, text[begin:end], dispatch)
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    return old.base.build.inject(
        text, anchor, emit(recipe).decode() + hooks + anchor
    ).encode()
