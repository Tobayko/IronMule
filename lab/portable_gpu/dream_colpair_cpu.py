"""Lower a validated input-pair policy in the isolated lab only."""

from ironmule._experience_store import sha

from . import dream_colpair_ir as ir
from . import dream_slab_cpu as prior
from .dream_match import need

base = prior.base
one = prior.one

WORKSPACE = r"""
struct alignas(64) Weights {
    __m512i codes[4*K],offset[4*K];
    float scale[4*K];
};
struct alignas(64) Data {
    Weights left;
    __m512i codes[160*K],offset[160*K];
    float scale[160*K][2];
};
"""


def tile(p, t):
    need(type(p) is ir.Program and type(t) is ir.Tile and t in ir.TILES, "bad lowering")
    name = f"{p.name}_{t.opcode}"
    a, b = t.rows, t.pairs
    lines = [
        f"static NOINLINE void {name}(const Data &y,float *c,int block,int r,int first,int n,int ordinal,Times &cost){{",
        "const auto &x=y.left;",
    ]
    add = lines.append
    for i, j in ir.product(range(a), range(b)):
        add(f"__m512 z{i}_{j}=_mm512_setzero_ps();")
    add("for(int k=0;k<K;k++){")
    for i in range(a):
        u = f"k*4+r+{i}"
        add(f"const auto w{i}=x.codes[{u}];")
        add(f"const auto dw{i}=_mm512_set1_ps(x.scale[{u}]);")
        if not p.unsigned_weight:
            add(f"const auto bw{i}=x.offset[{u}];")
    for j in range(b):
        add("{")
        add(f"const int v=first*K+k*{b}+{j};")
        add("const auto q=y.codes[v];")
        if p.unsigned_weight:
            add("const auto bias=y.offset[v];")
        if p.alternate:
            add(
                "const auto dy=_mm512_castsi512_ps(_mm512_set1_epi64(std::bit_cast<int64_t>(y.scale[v])));"
            )
        else:
            add(
                "const auto dy=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(y.scale[v][0]),_mm512_set1_ps(y.scale[v][1]));"
            )
        for i in range(a):
            args = f"bias,w{i},q" if p.unsigned_weight else f"bw{i},q,w{i}"
            add(f"const auto dot{i}=_mm512_cvtepi32_ps(_mm512_dpbusd_epi32({args}));")
            add(f"z{i}_{j}=_mm512_fmadd_ps(_mm512_mul_ps(dw{i},dy),dot{i},z{i}_{j});")
        add("}")
    add("}")
    # Results for the two columns are separated by M floats.
    for j in range(b):
        add(f"{{const int column=2*(first+{j});")
        for i in range(a):
            add(
                f"float pair{i}[2];write_pair<{str(p.alternate).lower()}>(pair{i},z{i}_{j});"
            )
            add(f"c[column*M+block+r+{i}]=pair{i}[0];")
            add(f"if(column+1<n) c[(column+1)*M+block+r+{i}]=pair{i}[1];")
        add("}")
    add(f"++cost.tiles;cost.carry+=ordinal*{t.opcode};")
    add("}")
    return "\n".join(lines)


def emit(p):
    need(type(p) is ir.Program and p in ir.universe(), "untrusted column plan")
    table = ir.codebook(p)
    codes = sorted(set(table) - {0})
    allowed = [t for t in ir.TILES if t.opcode in codes]
    need(len(allowed) == len(codes) and len(table) == 161, "incomplete codebook")
    lines = [tile(p, t) for t in allowed]
    add = lines.append
    add(
        f"static NOINLINE void {p.name}(const block_q8_0 *w,const block_q8_0 *input,float *out,int n,int t,Times &cost){{"
    )
    add("static constexpr unsigned char next[161]={" + ",".join(map(str, table)) + "};")
    add("static_assert(MAX_N==320 && M%8==0);")
    add("Data &y=storage[t]; auto &x=y.left;")
    add("const int pairs=(n+1)/2;")
    add("for(int first=0;first<pairs;){")
    add("const int width=next[pairs-first]%8;")
    add("for(int k=0;k<K;k++) for(int p2=0;p2<width;p2++){")
    add("const int i=first*K+k*width+p2;")
    add("const int j=2*(first+p2);")
    add("const auto &u=input[j*K+k], &v=input[(j+1<n?j+1:j)*K+k];")
    add("const auto lo=_mm256_loadu_si256((const __m256i*)u.qs);")
    add("const auto hi=_mm256_loadu_si256((const __m256i*)v.qs);")
    add("const auto raw=_mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);")
    add("const auto q=" + ("alternate(raw)" if p.alternate else "raw") + ";")
    add("y.scale[i][0]=unhalf(u.d);y.scale[i][1]=unhalf(v.d);")
    if p.unsigned_weight:
        add("y.codes[i]=q;y.offset[i]=bias512(q);")
    else:
        add("y.codes[i]=_mm512_xor_si512(q,_mm512_set1_epi8(-128));")
    add("}first+=width;}")
    add(f"cost.signature={ir.signature(p)}LL;cost.prepared=mono();")
    add("for(int block=t*(M/2);block<(t+1)*(M/2);block+=4){")
    add("for(int k=0;k<K;k++) for(int a=0;a<4;a++){")
    add("const int i=k*4+a;")
    add("const auto &u=w[(block+a)*K+k];")
    add("const auto raw=_mm256_loadu_si256((const __m256i*)u.qs);")
    add(
        "const auto q="
        + ("duplicate(raw)" if p.alternate else "_mm512_broadcast_i64x4(raw)")
        + ";"
    )
    add("x.scale[i]=unhalf(u.d);")
    if p.unsigned_weight:
        add("x.codes[i]=_mm512_xor_si512(q,_mm512_set1_epi8(-128));")
    else:
        add("x.codes[i]=q;x.offset[i]=bias512(q);")
    add("}")
    add("for(int first=0,ordinal=1;first<pairs;++ordinal){")
    add("switch(next[pairs-first]){")
    for t in allowed:
        add(f"case {t.opcode}:")
        for r in range(0, 4, t.rows):
            add(f"{p.name}_{t.opcode}(y,out,block,{r},first,n,ordinal,cost);")
        add(f"first+={t.pairs};break;")
    add("default:abort();}}")
    add("cost.rows+=4;}}")
    return "\n".join(lines)


def module(index, programs):
    need(type(index) is int and index in (0, 1), "unknown dimension")
    need(
        type(programs) is tuple
        and programs == ir.universe()
        and all(type(p) is ir.Program for p in programs),
        "unknown program set",
    )
    # Keep the existing guard, quantization interface, fixture storage and ABI.
    stem, route = prior.module(index, prior.ir.universe())
    start = stem.index("struct alignas(64) Left{")
    end = stem.index("struct alignas(64) Times{")
    stem = stem[:start] + WORKSPACE + stem[end:]
    k = stem.index("static NOINLINE void ")
    j = stem.index("using Original=")
    table = "static constexpr int N_PROGRAMS=8;\n"
    table += (
        "static constexpr auto programs=std::array{"
        + ",".join("&" + p.name for p in programs)
        + "};\n"
    )
    body = stem[:k] + "\n".join(emit(p) for p in programs) + "\n" + table + stem[j:]
    need(
        body.count("namespace im_slab") == 2 and "stripe_" not in body,
        "unexpected loop",
    )
    return body.replace("im_slab", "im_cross"), route.replace("im_slab", "im_cross")


def generate(raw, programs):
    need(
        type(raw) is bytes and sha(raw) == base.old.PIN, "different CPU implementation"
    )
    parts = [module(i, programs) for i in range(len(ir.SHAPES))]
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    text = one(raw.decode(), anchor, "".join(s for s, _ in parts) + anchor)
    dispatch = "tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float> tb{"
    need(text.count(dispatch) == 1, "unknown Q8 activation")
    prefix, suffix = text.split(dispatch)
    call = "        tb.matmul(m, n);\n        return true;"
    need(call in suffix[:215], "wrong specialization")
    code = "".join(s for _, s in parts)
    return (prefix + dispatch + suffix.replace(call, code + call, 1)).encode()
