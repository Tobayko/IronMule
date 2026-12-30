"""Synthesize a narrow projection by reassigning tensor output columns.

Keep the proven pair and ordinary single source byte-for-byte, including
the preexisting mask/scale schedule, guards and compiled launch envelope.
"""

from dataclasses import dataclass

from ironmule import expert_column_order as search
from ironmule._experience_store import encode, sha

from . import dream_sparse599_cuda as cu
from . import dream_tensor610_relation as relation
from .dream_match import need

STAGE = "    if (threadIdx.y == 0 && threadIdx.x < live) {\n        im_dst[threadIdx.x] = ids[tile.col_low + threadIdx.x];\n    }\n"
ORDINARY = "    const int row = blockIdx.y * 64;\n    const int offset_x = (expert487 * 512 + row) * row_stride;\n    const int offset_y = tile.col_low * (sizeof(block_q8_1_mmq) / sizeof(int));\n    im275_process<GGML_TYPE_Q4_K, J, false, false, GGML_PREC_Q8, true>(\n        x, gate, offset_x, y + offset_y, im_dst, dst + row, nullptr,\n        nullptr, op, limit, nullptr, nullptr, row_stride, ncols, 512,\n        512 - row - 1, live, 0, row_stride);\n"
FINISH = "    if (fixup) {\n        write_back(sum, ids_dst, tmp_fixup + blockIdx.x*(J*I), y_scale, I, I, J, glu_op, glu_limit, x_scale, gate_scale);\n    } else {\n        write_back(sum, ids_dst, dst, y_scale, stride_col_dst, tile_x_i_max, tile_y_j_sup, glu_op, glu_limit, x_scale, gate_scale);\n    }\n}"
TEMPLATE = "template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>\nstatic __device__ __forceinline__ void im275_process("
FIRST = "            const unsigned v411=((lane & 24) >> 3) | ((lane & 7) << 2);"
COLUMNS = "const int j = tile<16,8,int>::get_j(l);"
LOOP = "                for (int l=0; l<4; ++l) {"
RETURN = "    if (word!=0u && static_cast<unsigned>(live)-1u<2u) {\n"


@dataclass(frozen=True)
class Fold:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "unregistered fold")

    @property
    def key(self):
        return str(self.index)

    @property
    def order(self):
        return search.solve()[self.index % 2]

    @property
    def late(self):
        return bool(self.index & 2)

    @property
    def generic(self):
        return bool(self.index & 4)

    def wire(self):
        return {
            "projection": self.order.wire(),
            "late": self.late,
            "generic": self.generic,
        }

    @property
    def entry(self):
        return "im_columns610_" + self.key

    @property
    def process(self):
        return "im_fold610_" + self.key


def arms():
    return tuple(Fold(i) for i in range(8))


def select(prior):
    need(
        set(prior) == set("01234567")
        and all(
            "single_edge" in v["resource_vetoes"]
            and not v["service"]
            and not v["eligible"]
            and not v["children"]
            for v in prior.values()
        ),
        "different prior basis",
    )
    return {
        "selected": [],
        "conditions": {p.key: p.wire() for p in arms()},
        "order": list("01234567"),
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def replace(s, before, after, times=1):
    need(s.count(before) == times and before != after, "changed CUDA input")
    return s.replace(before, after)


def instruction(order):
    terms, flip = order.network()
    chunks = []
    for delta, mask in terms:
        direction = "<<" if delta > 0 else ">>"
        chunks.append(f"((lane & {mask}u) {direction} {abs(delta)})")
    formula = " | ".join(chunks)
    if flip:
        formula = f"({formula}) ^ {flip}u"
    return "            const unsigned v411=" + formula + ";"


def writeback(a):
    s = r"""    const int column610 = threadIdx.x & 3;
    const int row610 = 8*threadIdx.y + (threadIdx.x >> 2);
    if (column610 < tile_y_j_sup) {
        const float up610=sum[0], gate610=sum[1];
        float value610;
@GUARD@
        value610=ggml_cuda_op_glu_single(glu_op,gate610,up610,glu_limit);
        dst[ids_dst[column610]*stride_col_dst+row610]=value610;
    }
}"""
    active = """        if (glu_op==GGML_GLU_OP_SWIGLU)
            value610=ggml_cuda_op_glu_single(GGML_GLU_OP_SWIGLU,gate610,up610,glu_limit);
        else"""
    return s.replace("@GUARD@", "" if a.generic else active)


def body(base, a):
    need(
        type(base) is bytes and sha(base) == cu.BASE and type(a) is Fold,
        "unapproved reader",
    )
    text = base.decode()
    need(text.count(TEMPLATE) == text.count(cu.PIVOT) == 1, "wrong base")
    old = text[text.index(TEMPLATE) : text.index(cu.PIVOT)]
    need(old.endswith(FINISH) and len(old) == 12552, "foreign terminal")
    code = replace(old, "im275_process", a.process)
    tag = "    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, J, fallback, prec_src1, has_fusion>();"
    code = replace(
        code, tag, '    static_assert(!fixup && has_fusion, "fused narrow only");'
    )
    code = replace(code, "float sum[J*I / (nwarps*warp_size)]", "float sum[2]")
    code = replace(code, FIRST, instruction(a.order), 2)
    code = replace(code, LOOP, LOOP.replace("l<4", "l<2"), 2)
    code = replace(code, COLUMNS, "const int j = lane & 3;", 2)
    code = replace(code, "dm=gathered433[l/2];", "dm=gathered433[l];", 2)
    code = replace(
        code, "ds.x*C.x[l];", "ds.x*C.x[2*l+" + str(a.order.parity) + "];", 2
    )
    code = replace(code, FINISH, writeback(a))
    need(
        code.count("+im275_fragment") == old.count("+im275_fragment") == 2
        and code.count("im440_issue<") == code.count("__syncthreads();") // 2 == 2
        and code.count("mma.sync.aligned.") == 2
        and code.count("else mma(C,A,B);") == 2
        and code.count("sum[l] +=") == 4
        and "write_back(" not in code,
        "lost reduction",
    )
    return code


def dispatch(a):
    call = replace(ORDINARY, "im275_process", a.process)
    return RETURN + ("" if a.late else STAGE) + call + "        return;\n    }\n"


def header(base, a):
    process = body(base, a)
    route = dispatch(a)
    before = base.decode()
    after = replace(before, cu.PIVOT, "\n" + process + cu.PIVOT)
    at = ORDINARY if a.late else STAGE + ORDINARY
    after = replace(after, at, route + at)
    after = replace(after, cu.NAME, a.entry, 2)
    need(
        after.index("    if (code480) {") < after.index(RETURN) < after.index(ORDINARY)
        and after.count(RETURN) == 1
        and after.count(a.process) == 2
        and after.replace(route, "")
        .replace("\n" + process, "")
        .replace(a.entry, cu.NAME)
        == before,
        "unexpected parent alteration",
    )
    return after


def probe(base, p):
    from . import dream_pairs483_screen as old

    data = header(base, p)
    start = "#ifdef " + cu.MARKER + "\n"
    end = "\n#endif\nstruct mmq_args {"
    need(data.count(start) == 2 and data.count(end) == 1, "foreign section")
    part = data[data.index(start) + len(start) : data.index(end)]
    need(
        part.count("__global__") == part.count(p.entry) == 1
        and part.count("__launch_bounds__(256, 1)") == 1,
        "changed geometry",
    )
    name = old.symbol("tg")
    out = old.wrap(part.replace(p.entry, name), "tg")
    out = out.replace(name, p.entry).replace("inspect483_tg", "inspect610_" + p.key)
    suffix = "_z610" + p.key
    out = out.replace("_stg", suffix)
    need(
        out.startswith(part) or out.replace(suffix, "").startswith(part),
        "changed probe source",
    )
    need(
        out.count(p.entry) == 2 and out.count("<<<grid,block,18720,stream>>>") == 1,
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
    for p in arms():
        stub = probe(base, p)
        parts.append(stub)
        entries[p.key] = {
            "name": p.entry,
            "header": sha(header(base, p).encode()),
            "body": sha(body(base, p).encode()),
            "relation": relation.prove(p.order),
            "sample": sha(stub.encode()),
            "program": p.wire(),
        }
    token = "DECL_MMQ_CASE(GGML_TYPE_Q4_K);"
    need(stock[key].count(token.encode()) == 1, "wrong instantiation")
    unit = stock[key].decode().replace(token, "\n".join(parts))
    need(
        unit.count("<<<") == 8
        and len({v["header"] for v in entries.values()}) == 8
        and all(unit.count(p.entry) == 2 for p in arms()),
        "duplicate or missing program",
    )
    sources = stock | {key: unit.encode()}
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
