"""Lower a suffix grouping decision to offline Q4_K J=8 CUDA.

The split changes spatial ownership only. Two 64 x 8 CTAs become two
32 x 16 CTAs. Each warp still owns one 8 x 8 output and a single
accumulator. Only pinned diagnostic inputs are accepted.
"""

from ironmule._experience_store import sha

from .dream_match import need

PARENT = "cea1da210d9e24145356ecb24db94d65a5fd02bdc3be8a27f19c1137515c95c2"
PRODUCER = "11021543682099fdc7e4dfc1b22c00bb6192ddf386f5613ef30af0a9db796f3b"
MARKER = "IRONMULE_PAIRS480_OFFLINE"
ARMS = ("ap", "wp", "tp", "ag", "wg", "tg")
WRITERS = ("untagged", "tagged")
SYMBOL = "im_slots459_pj8x0"
ORIGINAL = "IRONMULE_SLOTS459_OFFLINE"


def name(arm):
    need(type(arm) is str and arm in ARMS, "unknown pair diagnostic")
    return "im_pairs480_" + arm


def _change(text, before, after, count=1):
    need(text.count(before) == count and before != after, "wrong code extent")
    return text.replace(before, after)


def _between(text, start, end):
    need(text.count(start) == 1, "wrong boundary")
    i = text.index(start)
    return text[i : text.index(end, i + len(start))]


# The code identifies which half of the 64 rows to own and how much
# of the second panel is live. A zero code never changes ownership.
TAG = r"""
IM480_FN int im480_tag(int start, int count, int low) {
    const int rest=start+count-low;
    if (rest <= 0) return 0;
    const int index=(rest-1)/8;
    if (index & 1) return 0x4800 + (rest >= 16 ? 8 : rest-8);
    if (low >= start+8) return 0x4808 + (rest >= 8 ? 8 : rest);
    return 0;
}
"""

READ_TAG = r"""
IM480_FN int im480_read(ggml_cuda_mm_id_tile_spec tile, int ncols) {
    if (tile.padding<=0x4800 || tile.padding>0x4810) return 0;
    const int code=tile.padding-0x4800;
    const int live=tile.col_high-tile.col_low;
    if (code<=8) return live==8 && ncols-tile.col_high>=code ? code : 0;
    return tile.col_low>=8 && live==code-8 ? code : 0;
}
"""

FIND = r"""
IM480_FN int im480_find(const ggml_cuda_mm_id_tile_spec *specs,
                         ggml_cuda_mm_id_tile_spec tile, int seams) {
    const auto tail=specs[seams+tile.expert];
    const int low=tile.col_low;
    const int high=tile.col_high;
    if (tail.expert!=tile.expert || tail.col_high<high) return 0;
    const int from_end=(tail.col_high-1-low)/8;
    if ((from_end & 1)==0) {
        if (low<8) return 0;
        const auto prev=specs[(low-1)/8];
        return prev.expert==tile.expert && prev.col_low==low-8 &&
                prev.col_high==low ? 8+(high-low) : 0;
    }
    const int seam=(high+7)/8;
    const bool trailing=high==tail.col_low && tail.col_low<tail.col_high;
    if (high-low!=8 || (!trailing && seam>=seams)) return 0;
    const auto next=trailing ? tail : specs[seam];
    const int size=next.col_high-next.col_low;
    return next.expert==tile.expert && next.col_low==high &&
            size>0 && size<=8 ? size : 0;
}
"""

GEOMETRY = r"""
IM480_FN int im480_row(int block, int code) { return block*64+(code>8?32:0); }
IM480_FN int im480_low(int low, int code) { return low-(code>8?8:0); }
IM480_FN int im480_other(int code) { return code>8?code-8:code; }
IM480_FN int im480_panel(int warp) { return warp/4; }
IM480_FN int im480_warp(int warp) { return warp%4; }
IM480_FN int im480_tid(int tid) { return tid%128; }
IM480_FN int im480_columns(int other, int panel) { return panel?other:8; }
IM480_FN int im480_right(int panel, int part, int col) {
    return 576*panel+288*part+4*col;
}
IM480_FN bool im480_valid(int other, int panel, int col) {
    return col < 9*im480_columns(other,panel);
}
IM480_FN int im480_from(int panel, int col) { return 288*panel+4*col; }
IM480_FN int im480_id(int warp, int j) { return im480_panel(warp)*8+j; }
IM480_FN int im480_out(int warp, int i) { return im480_warp(warp)*8+i; }
"""

ISSUE = r"""
IM275_FN void im480_issue(
        const char *x, const char *x_gate, int offset_x, const int *y,
        int ncols_y, int other, int stride_row_x, int kb0, int *tile_y) {
    int *tile_x=tile_y+1152;
    const int tid=threadIdx.y*32+threadIdx.x;
    if (tid < 144) {
#pragma unroll
        for (int panel=0; panel<2; ++panel) {
            const int part=tid/72, col=tid%72;
            const int valid=im480_valid(other,panel,col);
            const int *src=y+ncols_y*(2*kb0+part)*36+(valid?im480_from(panel,col):0);
            int *target=tile_y+im480_right(panel,part,col);
            const unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(target));
            asm volatile("{ .reg .pred dead;\n\t"
                         "setp.eq.s32 dead, %2, 0;\n\t"
                         "cp.async.cg.shared.global [%0], [%1], 16, dead;\n\t}"
                         :: "r"(addr), "l"(src), "r"(valid) : "memory");
        }
    }
"""

WRITE = r"""    const int warp480=threadIdx.y;
#pragma unroll
    for (int l=0; l<2; ++l) {
        const int j=tile<16,8,int>::get_j(l);
        if (j<im480_columns(tile_y_j_sup,im480_panel(warp480))) {
            const int i=im480_out(warp480,tile<16,8,int>::get_i(l));
            const int col=ids_dst[im480_id(warp480,j)];
            dst[col*stride_col_dst+i]=ggml_cuda_op_glu_single(glu_op,sum[l+2],sum[l],glu_limit);
        }
    }
}
"""

CALL = r"""    if (code480) {
        const int low480=im480_low(tile.col_low,code480);
        const int other480=im480_other(code480);
        if (threadIdx.y==0 && threadIdx.x<8+other480) {
            im_dst[threadIdx.x]=ids[low480+threadIdx.x];
        }
        const int row480=im480_row(blockIdx.y,code480);
        const int x480=(tile.expert*512+row480)*row_stride;
        im480_process<GGML_TYPE_Q4_K, J, false, false, GGML_PREC_Q8, true>(
            x, gate, x480, y+low480*36, im_dst, dst+row480, nullptr,
            nullptr, op, limit, nullptr, nullptr, row_stride, ncols, 512,
            512-row480-1, other480, 0, row_stride);
        return;
    }
"""


def probe(arm):
    name(arm)
    if arm[0] == "a":
        return "    const int code480=im480_find(specs,tile,ncols/8);\n"
    if arm[0] == "w":
        return (
            "    const int leader480=threadIdx.x==0 ? im480_find(specs,tile,ncols/8) : 0;\n"
            "    const int code480=__shfl_sync(0xffffffffu,leader480,0,32);\n"
        )
    return "    const int code480=im480_read(tile,ncols);\n"


SINK = '    asm volatile("" :: "r"(code480) : "memory");\n'


def process(old):
    """Retain the arithmetic and all fences of the sealed K loop."""
    start = "static __device__ __forceinline__ void im275_process("
    end = "\n#endif\ntemplate<int J>"
    part = _between(old, start, end)
    first = old.index(start)
    prefix = old[old.rindex("template <", 0, first) : first]
    core = part[: part.index("    if (fixup) {")]
    core = _change(core, "im275_process(", "im480_process(")
    core = _change(
        core,
        "    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, J, fallback, prec_src1, has_fusion>();\n",
        "",
    )
    left = "        int * tile_y = im_stage + J + 0;\n        int * tile_x = tile_y + 576;\n        im440_issue(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,kb0,tile_y);"
    right = """        int * const base480=im_stage+16;
        int * tile_y=base480+576*im480_panel(threadIdx.y);
        int * tile_x=base480+1152;
        im480_issue(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,kb0,base480);"""
    core = _change(core, left, right, 2)
    core = _change(core, "im418_writer(tid)", "im418_writer(im480_tid(tid))", 2)
    core = _change(
        core,
        "im275_fragment(threadIdx.y,",
        "im275_fragment(im480_warp(threadIdx.y),",
        2,
    )
    return prefix + core + WRITE


def issue(old):
    part = _between(old, "IM275_FN void im440_issue(", "#undef IM275_FN")
    suffix = part[part.index("#pragma unroll\n        for (int step=0; step<4;") :]
    return ISSUE + _change(suffix, "step<4;", "step<2;")


def lower(body, arm):
    """Generate an independent header; preserve the complete single arm."""
    symbol = name(arm)
    need(type(body) is bytes and sha(body) == PARENT, "different J8 parent")
    old = body.decode("utf-8")
    new = _change(_change(old, SYMBOL, symbol, 2), ORIGINAL, MARKER, 2)
    grouped = arm.endswith("g")
    detection = READ_TAG if arm.startswith("t") else FIND
    helpers = detection + (GEOMETRY if grouped else "")
    marker = "#undef IM275_FN\n"
    new = _change(
        new,
        marker,
        helpers.replace("IM480_FN", "IM275_FN")
        + (issue(old) if grouped else "")
        + marker
        + (process(old) if grouped else ""),
    )
    anchor = "    extern __shared__ __align__(16) int im_dst[];\n"
    new = _change(new, anchor, anchor + probe(arm) + (CALL if grouped else SINK))
    return new.encode("utf-8")


SCOPE = (
    "if constexpr (n_expert_used_template==8) {\n"
    "        tag480=gridDim.x==256 && n_tokens>=2 && n_tokens<=256 &&\n"
    "            tile_width.z==8 && nchannels_y==1 && write_inverse;\n"
    "    }"
)


def writer(body, arm):
    """Only provide the padding hint for the named private routing layout."""
    need(
        type(body) is bytes
        and sha(body) == PRODUCER
        and type(arm) is str
        and arm in WRITERS,
        "unexpected descriptor producer",
    )
    if arm == "untagged":
        return body
    old = body.decode("utf-8")
    start = "template <int n_expert_used_template>\n__launch_bounds__"
    intro = (
        "#ifndef "
        + MARKER
        + '\n#error "isolated producer only"\n#endif\n'
        + TAG.replace("IM480_FN", "static __device__ __forceinline__")
        + "\n"
    )
    new = _change(old, start, intro + start)
    scope = "    bool tag480=false;\n    " + SCOPE + "\n"
    new = _change(
        new, "    int col_low  = nex_prev;", scope + "    int col_low  = nex_prev;"
    )
    new = _change(
        new, "/*padding =*/ 0", "tag480 ? im480_tag(nex_prev,n_dumped,col_low) : 0", 2
    )
    return new.encode("utf-8")
