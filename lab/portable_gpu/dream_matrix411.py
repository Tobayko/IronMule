"""Compile a data placement into the isolated, opt-in V293 Q4 unit.

Only typed, regenerated operations are admitted. A reverse pass must recover
the exact control bytes, including dispatch and the fused epilogue.
"""

import zlib

from ironmule._experience_store import encode

from . import dream_matrix410 as planner
from .dream_match import need

base = planner.base
MARKER = "IRONMULE_MATRIX411_OFFLINE"


def name(arm):
    need(type(arm) is str and arm in planner.ARMS, "missing intervention")
    return "im_matrix411_" + arm


def symbol(arm):
    word = name(arm)
    return base.cuda.compact.fixed.SYMBOL.replace(
        "12im_fixed_mmq", str(len(word)) + word
    )


def rhs_index():
    """Lower the generated logical vector permutation, then apply slab padding."""
    expressions = []
    for term in planner.layout.cooperative_rhs()["terms"]:
        mask, shift = term["mask"], term["shift"]
        part = f"(lane & {mask})"
        if shift:
            part = f"({part} {'<<' if shift > 0 else '>>'} {abs(shift)})"
        expressions.append(part)
    return " | ".join(expressions)


def rhs_read():
    return (
        r"""            const unsigned lane=threadIdx.x;
            const unsigned v411="""
        + rhs_index()
        + r""";
            const unsigned i411=288*(pair/2)+4+16*(pair%2)+36*(v411/4)+4*(v411%4);
            const unsigned right=static_cast<unsigned>(__cvta_generic_to_shared(tile_y+i411));
            int words411[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                  : "=r"(words411[0]), "=r"(words411[1]), "=r"(words411[2]), "=r"(words411[3])
                  : "r"(right) : "memory");
"""
    )


# Each 36-word row retains its 4-word header gap, which is never read.
# Global headers are loaded once into 16 lanes, independently of cp.async.
_Y_MOVE = r"""        if (v < 128) {
            const int part = v/64, j = (v/8)%8, at = 4+4*(v%8);
            const int valid = j < tile_y_j_sup;
            const int * src = y+ncols_y*(2*kb0+part)*sz+(valid ? 36*j+at : 0);
            int * target = tile_y+36*(v/8)+at;
"""

_Y_HEADERS = r"""        if (v < 16) {
            const int part = v/8, j = v%8;
            const int * header = y + ncols_y*(2*kb0+part)*sz;
            const uint4 d = j < tile_y_j_sup ?
                *reinterpret_cast<const uint4 *>(header+36*j) : make_uint4(0,0,0,0);
            const unsigned h[4]={d.x,d.y,d.z,d.w};
#pragma unroll
            for (int l=0; l<4; ++l) {
                const half2 coeff=__halves2half2(
                    __ushort_as_half(static_cast<unsigned short>(h[l])),
                    __ushort_as_half(static_cast<unsigned short>(h[l]>>16)));
                reinterpret_cast<float2 *>(tile_y+576)[4*v+l]=__half22float2(coeff);
            }
        }
"""


def edits(arm):
    c = planner.treatment(arm)
    need(arm in planner.ARMS, "cannot edit the control")
    if c["rhs"]:
        pivot = "#pragma unroll\n            for(int high=0; high<2; ++high) {"
        yield pivot, rhs_read() + pivot
        yield (
            "                load_generic(B,slab+4+8*(g%4),36);",
            "                B.x[0]=words411[2*high]; B.x[1]=words411[2*high+1];",
        )
    if c["x"]:
        yield "return 44 * r + 4 * v;", f"return {c['row']} * r + 4 * v;"
        yield "return 32 + 44 * r + g;", f"return 16 + {c['row'] // 2} * r + g;"
        yield (
            "((half2 *)tile_x)[im275_dm(r,4*half_index+l)]=dm*make_half2(sc, mn);",
            "((float2 *)tile_x)[im275_dm(r,4*half_index+l)]=__half22float2(dm*make_half2(sc, mn));",
        )
        yield (
            "const float2 dm=__half22float2(((const half2 *)tile_x)[im275_dm(r,g)]);",
            "const float2 dm=((const float2 *)tile_x)[im275_dm(r,g)];",
        )
    if c["y"]:
        src = base.cuda.compact._LOOP
        yield src[src.index("        if (v < 144)") : src.index("IM_MOVE")], _Y_MOVE
        pivot = '        asm volatile("cp.async.commit_group;" ::: "memory");\n'
        yield pivot, pivot + _Y_HEADERS
        yield "int * tile_x = tile_y + 576;", f"int * tile_x = tile_y + {c['y_words']};"
        yield (
            "const float2 ds=__half22float2(((const half2 *)slab)[36*j+g%4]);",
            "const float2 ds=((const float2 *)(tile_y+576))[4*(8*(g/4)+j)+g%4];",
        )
    if c["y"] and c["rhs"]:
        yield (
            "                const int * slab = tile_y+288*(g/4);\n                tile<16,8,int> A;",
            "                tile<16,8,int> A; // Both operands have separate coefficients.",
        )
    if c["x"] or c["y"]:
        yield "block_dims, 24864, stream", f"block_dims, {c['shared_bytes']}, stream"


def control(raw):
    stock = zlib.decompress(raw["stock293.z"])
    return base.generate(stock, raw, base.planner.plan(raw), planner.CONTROL)


def generate(stock, raw, design, arm):
    need(encode(design) == encode(planner.plan(raw)), "plan drift")
    need(
        type(stock) is bytes and stock == zlib.decompress(raw["stock293.z"]),
        "upstream drift",
    )
    source = control(raw).decode("ascii")
    old, new = base.name(planner.CONTROL), name(arm)
    need(
        source.count(old) == source.count(base.MARKER) == 2
        and new not in source
        and MARKER not in source,
        "control scope",
    )
    operations = list(edits(arm))
    candidate = source
    for before, after in operations:
        candidate = base.cuda.once(candidate, before, after)
    result = candidate.replace(old, new).replace(base.MARKER, MARKER)
    restored = result.replace(new, old).replace(MARKER, base.MARKER)
    for before, after in reversed(operations):
        restored = base.cuda.once(restored, after, before)
    need(restored == source and len(operations) > 0, "incomplete rollback")
    return result.encode("ascii")
