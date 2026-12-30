"""Lower a Q8 work graph with no replicated weight bank for the isolated ABI.

The reference, canary checks and four-term signed-byte fallbacks come from
the previous checked scaffold. No source strings are accepted from Dream.
"""

from ironmule._experience_store import sha

from . import dream_compact_ir as ir
from . import dream_slab_cpu as prior
from .dream_match import need

base = prior.base
one = prior.one
FIELDS = ("packed", "cached", "uncached", "expansions")

WORKSPACE = r"""
struct alignas(64) Data{
    __m256i weight[4*K];
    float scale[4*K];
    __m512i pair[160*K], correction[160*K];
    float step[160*K][2];
};
static_assert(sizeof(Data)==K*(4*36+160*136));
"""


def _kernel(key, tile):
    nr, nc = tile.rows, tile.pairs
    fun = f"{key.name}_tile{tile.opcode}"
    weights = "" if key.stage_weights else "const block_q8_0 *w,"
    emit = [
        f"static NOINLINE void {fun}(const Data &y,{weights}float *out,int block,int r,int first,int n,int ordinal,Times &cost){{"
    ]
    add = emit.append
    for i, j in ir.product(range(nr), range(nc)):
        add(f"__m512 acc{i}_{j}=_mm512_setzero_ps();")
    add("for(int k=0;k<K;k++){")
    for i in range(nr):
        if key.stage_weights:
            u = f"k*4+r+{i}"
            add(f"const auto weight{i}=duplicate(y.weight[{u}]);")
            add(f"const auto scale{i}=_mm512_set1_ps(y.scale[{u}]);")
        else:
            add(f"const auto &block{i}=w[(block+r+{i})*K+k];")
            add(f"const auto raw{i}=_mm256_loadu_si256((const __m256i*)block{i}.qs);")
            add(
                f"const auto weight{i}=duplicate(_mm256_xor_si256(raw{i},_mm256_set1_epi8(-128)));"
            )
            add(f"const auto scale{i}=_mm512_set1_ps(unhalf(block{i}.d));")
    for j in range(nc):
        add("{")
        add(f"const int v=first*K+k*{nc}+{j};")
        add("const auto values=y.pair[v];")
        add(
            "const auto offset="
            + ("y.correction[v];" if key.cache_offset else "bias512(values);")
        )
        add(
            "const auto steps=_mm512_castsi512_ps(_mm512_set1_epi64(std::bit_cast<int64_t>(y.step[v])));"
        )
        for i in range(nr):
            add(f"const auto sum{i}=_mm512_dpbusd_epi32(offset,weight{i},values);")
            add(
                f"acc{i}_{j}=_mm512_fmadd_ps(_mm512_mul_ps(scale{i},steps),_mm512_cvtepi32_ps(sum{i}),acc{i}_{j});"
            )
        add("}")
    add("}")
    for j in range(nc):
        add(f"{{const int col=2*(first+{j});")
        for i in range(nr):
            add(f"float z{i}[2];write_pair<true>(z{i},acc{i}_{j});")
            add(f"out[col*M+block+r+{i}]=z{i}[0];")
            add(f"if(col+1<n)out[(col+1)*M+block+r+{i}]=z{i}[1];")
        add("}")
    add(f"cost.tiles++;cost.expansions+=K*{nr};")
    if not key.cache_offset:
        add(f"cost.uncached+=K*{nc};")
    # Include the horizontal offset, vertical boundary and order. The
    # reader does not accept a generic invocation count on its own.
    add(f"cost.carry+=int64_t(ordinal)*({tile.opcode}*257+first)*8+r;")
    add("}")
    return "\n".join(emit)


def emit(key):
    need(type(key) is ir.Program and key in ir.universe(), "untrusted plan")
    table = ir.codebook(key)
    tiles = [x for x in ir.TILES if x.opcode in table]
    need(
        len(tiles) == len(set(table)) - 1 and len(table) == 161, "inconsistent lowering"
    )
    out = [_kernel(key, t) for t in tiles]
    add = out.append
    add(
        f"static NOINLINE void {key.name}(const block_q8_0 *w,const block_q8_0 *x,float *out,int n,int t,Times &cost){{"
    )
    add("static constexpr unsigned char next[161]={" + ",".join(map(str, table)) + "};")
    add("Data &y=storage[t];const int pairs=(n+1)/2;")
    add("static_assert(MAX_N==320 && M%8==0);")
    add("for(int first=0;first<pairs;){")
    add("const int b=next[pairs-first]%16;")
    add("for(int k=0;k<K;k++) for(int j=0;j<b;++j){")
    add("const int col=2*(first+j),v=first*K+k*b+j;")
    add("const auto &a=x[col*K+k], &c=x[(col+1<n?col+1:col)*K+k];")
    add("const auto lo=_mm256_loadu_si256((const __m256i*)a.qs);")
    add("const auto hi=_mm256_loadu_si256((const __m256i*)c.qs);")
    add("const auto q=alternate(_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1));")
    add("y.pair[v]=q;y.step[v][0]=unhalf(a.d);y.step[v][1]=unhalf(c.d);")
    if key.cache_offset:
        add("y.correction[v]=bias512(q);")
    add("}")
    if key.cache_offset:
        add("cost.cached+=b*K;")
    add("first+=b;}")
    add(f"cost.signature={ir.signature(key)}LL;cost.prepared=mono();")
    add("for(int block=t*(M/2);block<(t+1)*(M/2);block+=4){")
    if key.stage_weights:
        add("for(int k=0;k<K;k++) for(int i=0;i<4;i++){")
        add("const auto &v=w[(block+i)*K+k];")
        add("const auto bytes=_mm256_loadu_si256((const __m256i*)v.qs);")
        add("y.weight[4*k+i]=_mm256_xor_si256(bytes,_mm256_set1_epi8(-128));")
        add("y.scale[4*k+i]=unhalf(v.d);}")
        add("cost.packed+=4*K;")
    add("for(int first=0,ordinal=1;first<pairs;++ordinal){")
    add("const int tile=next[pairs-first];switch(tile){")
    for item in tiles:
        add(f"case {item.opcode}:")
        args = "y" if key.stage_weights else "y,w"
        for r in range(0, 4, item.rows):
            add(
                f"{key.name}_tile{item.opcode}({args},out,block,{r},first,n,ordinal,cost);"
            )
        add("break;")
    add("default:abort();}")
    add("first+=tile%16;}")
    add("cost.rows+=4;}}")
    return "\n".join(out)


def module(index, programs):
    need(
        type(index) is int
        and index in (0, 1)
        and type(programs) is tuple
        and programs == ir.universe()
        and all(type(p) is ir.Program for p in programs),
        "invalid shape or algebra",
    )
    reference, route = prior.module(index, prior.ir.universe())
    prefix = reference[: reference.index("static NOINLINE void ")]
    suffix = reference[reference.index("using Original=") :]
    prefix = (
        prefix[: prefix.index("struct alignas(64) Left{")]
        + WORKSPACE
        + prefix[prefix.index("struct alignas(64) Times{") :]
    )
    prefix = one(
        prefix, "signature,carry;", "signature,carry," + ",".join(FIELDS) + ";"
    )
    suffix = one(
        suffix,
        "if(wrapping)v.b[0].qs[0]=-128;",
        "if(wrapping){if(n==MAX_N)v.b[n*K-1].qs[31]=-128;else v.b[0].qs[0]=-128;}",
    )
    suffix = one(
        suffix, "x.carry};", "x.carry," + ",".join("x." + k for k in FIELDS) + "};"
    )
    for a, b in (
        ("==15*sizeof(int64_t)", "==19*sizeof(int64_t)"),
        ("buf+=15;", "buf+=19;"),
        ("buf+t*15", "buf+t*19"),
    ):
        suffix = one(suffix, a, b)
    table = "static constexpr int N_PROGRAMS=8;\n"
    table += (
        "static constexpr auto programs=std::array{"
        + ",".join("&" + p.name for p in programs)
        + "};\n"
    )
    piece = prefix + "\n".join(emit(p) for p in programs) + "\n" + table + suffix
    need(
        piece.count("namespace im_slab") == 2
        and "__m512i weight" not in piece
        and piece.count("cost.packed+=") == 4
        and piece.count("cost.cached+=") == 4
        and "stripe_" not in piece,
        "changed weight staging",
    )
    return piece.replace("im_slab", "im_bank"), route.replace("im_slab", "im_bank")


def generate(raw, programs):
    need(type(raw) is bytes and sha(raw) == base.old.PIN, "unknown GGML source")
    parts = [module(k, programs) for k in range(len(ir.SHAPES))]
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    text = one(raw.decode(), anchor, "".join(s for s, _ in parts) + anchor)
    dispatch = "tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float> tb{"
    need(text.count(dispatch) == 1, "unknown multiplication")
    before, after = text.split(dispatch)
    call = "        tb.matmul(m, n);\n        return true;"
    need(call in after[:215], "wrong specialization")
    code = "".join(s for _, s in parts)
    return (before + dispatch + after.replace(call, code + call, 1)).encode()
