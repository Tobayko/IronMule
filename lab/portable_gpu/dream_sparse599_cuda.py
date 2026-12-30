"""Generate eight whole device kernels from a fixed V583 header.

Only prevalidated program nodes contribute expressions. No names, code,
addresses, options or permission bits can be supplied by a study record.
"""

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import encode, sha

from . import dream_sparse599_integer as lower
from .dream_match import need

BASE = "630acb7465af19bf4f712827abf9abd8e8b876b68f0c1d591401ebcc21bd4f16"
NAME = "im_nibble516_x_pg3"
MARKER = "IRONMULE_PAIRS480_OFFLINE"
PIVOT = (
    "\n#endif\ntemplate<int J>\n__launch_bounds__(256, 1)\nstatic __global__ void "
    + NAME
    + "("
)
CALL = "    const int offset_y = tile.col_low * (sizeof(block_q8_1_mmq) / sizeof(int));"


def symbol(p):
    need(type(p) is warp.Program, "unknown specialization")
    return "im_sparse599_" + p.key


def _address(layout):
    if layout.mask:
        op = "+" if layout.add else "^"
        expr = f"((v {op} ((r >> {layout.shift}) & {layout.mask})) & 7)"
    else:
        expr = "v"
    stride, start = layout.head
    return f"""
IM599_FN int head@K@(int r) {{ return {stride}*r+{start}; }}
IM599_FN int pos@K@(int r,int v) {{ return {layout.pitch}*r+{layout.offset}+{expr}; }}
"""


def transfers(p):
    need(type(p) is warp.Program, "unverified schedule")
    body = r"""
IM599_FN uint4 pull@K@(const int *slab,int slot) {
    const unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(slab+4*slot));
    uint4 val;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(val.x),"=r"(val.y),"=r"(val.z),"=r"(val.w) : "r"(sm) : "memory");
    return val;
}
IM599_FN void send@K@(int *slab,int slot,const char *src) {
    const unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(slab+4*slot));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(sm), "l"(src) : "memory");
}
template<int pick>
IM599_FN uint4 broadcast@K@(uint4 q) {
    static_assert(pick>=0 && pick<18,"unexpected packet");
    return make_uint4(__shfl_sync(0xffffffffu,q.x,pick),
                      __shfl_sync(0xffffffffu,q.y,pick),
                      __shfl_sync(0xffffffffu,q.z,pick),
                      __shfl_sync(0xffffffffu,q.w,pick));
}
IM599_FN const char *weight@K@(const char *x,const char *gate,int off,int r) {
    return ((r&64)?gate:x) + 144*(off+(r&63)*8);
}
IM599_FN uint4 input@K@(const int *y,int low,int ncols,int kb,int column,int live) {
    uint4 val=make_uint4(0u,0u,0u,0u);
    const int lane=threadIdx.x;
    if (column<live && lane<18) {
        const int half_block=lane>=9;
        const int q=(2*kb+half_block)*ncols+low+column;
        const int *src=y+36*q+4*(lane-9*half_block);
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
             : "=r"(val.x),"=r"(val.y),"=r"(val.z),"=r"(val.w) : "l"(src) : "memory");
    }
    return val;
}
"""
    return (_address(p.layout) + body).replace("@K@", "599_" + p.key)


SETUP = (
    """const int r0=(tid&15)+((tid&96)>>1)+((tid&16)<<2);
    float sum0=0.0f;""",
    """const int r0=tid&63;
    const int r1=r0+64;
    float sum0=0.0f, sum1=0.0f;""",
)

END = (
    """const float other=__shfl_xor_sync(0xffffffffu,sum0,16);
        if (r0<64) {
            dst[ids[column]*512+r0]=ggml_cuda_op_glu_single(op,other,sum0,limit);
        }""",
    """dst[ids[column]*512+r0]=ggml_cuda_op_glu_single(op,sum1,sum0,limit);""",
)


def functions(p):
    need(type(p) is warp.Program, "unverified schedule")
    entry = r"""
IM599_FN void row@K@(const char *x,const char *gate,int off,const int *y,int low,
             int ncols,int live,int *ids,float *dst,ggml_glu_op op,float limit) {
    static_assert(sizeof(block_q4_K)==144 && sizeof(block_q8_1_mmq)==144,"different blocks");
    static_assert(16+128*144<=18720,"shared extent");
    const int tid=threadIdx.x+32*threadIdx.y;
    const int column=tid/@OWNERS@;
    int *const slab=ids+4;
    @BEGIN@
#pragma unroll 1
    for (int kb=0; kb<8; ++kb) {
        if (tid<128) {
            send@K@(slab,head@K@(tid),weight@K@(x,gate,off+kb,tid));
        }
#pragma unroll
        for (int i=0; i<4; ++i) {
            const int r=tid/8+32*i, v=tid&7;
            send@K@(slab,pos@K@(r,v),weight@K@(x,gate,off+kb,r)+16*(1+v));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const uint4 source=input@K@(y,low,ncols,kb,column,live);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (column<live) {
@ITERATION@
        }
        __syncthreads();
    }
    if (column<live) {
        @END@
    }
}
"""
    scope = entry.replace("@OWNERS@", str(p.workers.owners)).replace(
        "@BEGIN@", SETUP[p.planes - 1]
    )
    scope = scope.replace("@END@", END[p.planes - 1]).replace(
        "@ITERATION@", lower.iteration(p)
    )
    body = lower.arithmetic(p) + transfers(p) + scope.replace("@K@", "599_" + p.key)
    need(
        "@" not in body
        and body.count("__syncthreads();") == 2
        and body.count("=update599_") == 8 * p.planes
        and body.count("=broadcast599_") == 16
        and body.count("cp.async.cg.shared.global") == 1,
        "incomplete reduction or synchronization",
    )
    return (
        "\n#define IM599_FN static __device__ __forceinline__\n"
        + body
        + "\n#undef IM599_FN\n"
    )


def dispatch(p):
    need(type(p) is warp.Program, "unverified specialization")
    return """    if (word!=0u && static_cast<unsigned>(live)-1u<2u) {
        row599_@P@(x,gate,offset_x,y,tile.col_low,ncols,live,im_dst,dst+row,op,limit);
        return;
    }
""".replace("@P@", p.key)


def header(base, p):
    need(
        type(base) is bytes and sha(base) == BASE and type(p) is warp.Program,
        "wrong reader input",
    )
    text = base.decode()
    name = symbol(p)
    need(
        text.count(PIVOT) == text.count(CALL) == 1
        and text.count(NAME) == 2
        and name not in text
        and "IM599_FN" not in text,
        "unbound dispatch",
    )
    extra = functions(p)
    route = dispatch(p)
    code = (
        text.replace(PIVOT, extra + PIVOT)
        .replace(CALL, route + CALL)
        .replace(NAME, name)
    )
    need(
        code.count(route) == code.count(extra) == 1
        and code.count(name) == 2
        and code.index("    if (code480) {") < code.index(route) < code.index(CALL)
        and code.replace(route, "").replace(extra, "").replace(name, NAME) == text,
        "unexpected change to inherited body",
    )
    return code.encode()


def probe(base, p):
    from . import dream_pairs483_screen as old

    data = header(base, p).decode()
    start = "#ifdef " + MARKER + "\n"
    end = "\n#endif\nstruct mmq_args {"
    need(data.count(start) == 2 and data.count(end) == 1, "foreign section")
    part = data[data.index(start) + len(start) : data.index(end)]
    need(
        part.count("__global__") == part.count(symbol(p)) == 1
        and part.count("__launch_bounds__(256, 1)") == 1,
        "changed geometry",
    )
    name = old.symbol("tg")
    out = old.wrap(part.replace(symbol(p), name), "tg")
    out = out.replace(name, symbol(p)).replace("inspect483_tg", "inspect599_" + p.key)
    suffix = "_z599" + p.key
    out = out.replace("_stg", suffix)
    need(
        out.startswith(part) or out.replace(suffix, "").startswith(part),
        "changed probe source",
    )
    need(
        out.count(symbol(p)) == 2 and out.count("<<<grid,block,18720,stream>>>") == 1,
        "unbound entry",
    )
    return out


def prepare(base, stock, raw):
    from . import dream_pairs480_build as pipeline
    from . import dream_pairs483_screen as old

    recipe = pipeline.compile_steps(raw, False)
    key = pipeline.INSTANTIATION
    need(sha(stock[key]) == old.UNIT, "different source")
    entries = {}
    parts = []
    for p in warp.programs():
        stub = probe(base, p)
        parts.append(stub)
        entries[p.key] = {
            "name": symbol(p),
            "header": sha(header(base, p)),
            "body": sha(functions(p).encode()),
            "integer": sha(lower.core(p).encode()),
            "sample": sha(stub.encode()),
            "program": p.wire(),
        }
    token = "DECL_MMQ_CASE(GGML_TYPE_Q4_K);"
    need(stock[key].count(token.encode()) == 1, "wrong instantiation")
    body = stock[key].decode().replace(token, "\n".join(parts))
    need(
        body.count("<<<") == 8
        and len({v["header"] for v in entries.values()}) == 8
        and all(body.count(symbol(p)) == 2 for p in warp.programs()),
        "duplicate or missing program",
    )
    sources = stock | {key: body.encode()}
    return (
        sources,
        recipe,
        {
            "files": sha(encode({k: sha(v) for k, v in sources.items()})),
            "arms": list(entries),
            "source": sha(sources[key]),
            "entries": entries,
        },
    )
