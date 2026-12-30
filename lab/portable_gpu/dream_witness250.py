"""Generate a private J8 observation build. Never register or load the object."""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_observe206 as producer
from .dream_match import need

HEADER = Path(__file__).with_suffix(".cuh")
PIN = "5a5dd5e3a9a44a8d69e6f2b99d1aaf86d7de5859c82a600c29dc0acabe762878"
TAKE = b"""
                static_assert(QK8_1_MMQ == 128 && sizeof(block_q8_1_mmq) == 144);
                static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176);
                if (layer == t.view.layer) {
                    t.view.page = im181.buffer + 78*im181.words + 39*(16+8*t.n);
                    t.view.weights = (const unsigned char *)src0_d;
                    t.view.gate = (const unsigned char *)fusion_device.gate;
                    t.view.packed = (const unsigned char *)src1_q8_1.get();
                    t.view.input = (const unsigned char *)src1_d;
                    t.view.output = (const unsigned char *)dst_d;
                }
"""
CONTRACT = b"""
                !src1_q8_1.get() || ne10_padded != in || J_best != 8 ||
                mmq_get_q8_1_ds_layout(src0->type) != MMQ_Q8_1_DS_LAYOUT_DS4 ||
                nb01 != size_t(down ? 352 : 1152) || nb02 != nb01*ne01 ||
                nb00 != size_t(down ? 176 : 144) || nb10 != 4 || nb0 != 4 ||
                src1_d == dst_d || fusion_device.x_scale || fusion_device.gate_scale ||
                (!down && (!gate || gate->data == src0->data ||
                    fusion_device.glu_op != GGML_GLU_OP_SWIGLU ||
                    fusion_device.glu_limit != 0.0f ||
                    !ggml_are_same_shape(gate,src0) ||
                    !ggml_are_same_stride(gate,src0))) ||
"""


def generate(mmq, topk, header):
    need(sha(header) == PIN, "changed witness")
    # Keep both pre-existing packet families intact, including every check
    # on pitch, stream, tensor names, precision and the final pruned layer.
    units = producer.generate(mmq, topk, producer.HEADER.read_bytes())
    main = units["mmq"]
    before = b"    im181_pack(blockIdx.x*blockDim.x+threadIdx.x, gridDim.x*blockDim.x,"
    for old, new in (
        (
            b"struct im181_ticket {",
            header + b"\nstruct im181_ticket {\n    im250_view view;",
        ),
        (
            before,
            b"""    im250_gather(blockIdx.x*blockDim.x+threadIdx.x, gridDim.x*blockDim.x,
                 Slot,ticket.n,ticket.pitch,ticket.key,picks,dst,source,ticket.view);
"""
            + before,
        ),
        (
            b"int ironmule206_begin(int n, int width, int outputs,",
            b"int ironmule250_begin(int n, int width, int outputs, int layer, int row, int rank,",
        ),
        (
            b"    if (!key || (outputs",
            b"""    if (width != 8 || n < 2 || n > 256 || layer < 0 || layer >= 4 ||
        row < 0 || row >= n || rank < 0 || rank >= 8) return 0;
    if (!key || (outputs""",
        ),
        (
            b"    im181.order.outputs = outputs;",
            b"""    im181.order.outputs = outputs;
    im181.ticket.view.layer = layer;
    im181.ticket.view.row = row;
    im181.ticket.view.rank = rank;""",
        ),
        (
            b"    const size_t bytes = (78*",
            b"""    uint32_t any = 0;
    for (auto v : im181.ticket.key) any |= v;
    if (!any) return 0;
    const size_t bytes = (im250_words+78*""",
        ),
        (b"int ironmule206_end(", b"int ironmule250_end("),
        (b"words == 78*im181.words+39*", b"words == im250_words+78*im181.words+39*"),
        (b"ne00 != in ||", CONTRACT + b"                ne00 != in ||"),
        (
            b"                im181_submit<77>",
            TAKE + b"                im181_submit<77>",
        ),
    ):
        main = producer.replace(main, old, new)
    units["mmq"] = main
    return units


def sources(tree):
    producer.dual.sources(tree)
    root = tree / producer.dual.old.routes.moe_codegen.TARGET
    return generate(
        (root / "mmq.cu").read_bytes(),
        (root / "topk-moe.cu").read_bytes(),
        HEADER.read_bytes(),
    )
