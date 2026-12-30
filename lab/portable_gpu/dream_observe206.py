"""Generate two linked diagnostic translation units. No model-serving build."""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_dual181 as dual
from .dream_match import need

HEADER = Path(__file__).with_suffix(".cuh")
TOPK = "e73be4b692bf4a64b786f8e90817eabde96d0d9026815318c0f02c78a82715a2"
PIN = "c369e3122f36726a46a61971d5aeecd3d1970f8f2f51577d9d773bf100e11dc8"
DECL = b"""
__attribute__((visibility("hidden"))) im206_note im206_producer(
    cudaStream_t stream, const ggml_tensor * ids, int rows, int experts, int used, bool biased)"""
BODY = b""" {
    std::lock_guard<std::mutex> guard(im181_lock);
    im206_note note{};
    if (!im181.buffer || im181.bad) return note;
    const int layer = im181.order.seen;
    char expected[64];
    std::snprintf(expected,sizeof(expected),"ffn_moe_topk-%d",layer);
    cudaStreamCaptureStatus status;
    int device = -1;
    if (biased || experts != 256 || used != 8 || !ids ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != rows ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != 4 || ids->nb[1] != 1024 ||
        std::strcmp(ids->name,expected) || (layer && stream != im181.stream) ||
        cudaGetDevice(&device) != cudaSuccess || device != 0 ||
        cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
        status != cudaStreamCaptureStatusNone || cudaPeekAtLastError() != cudaSuccess ||
        !im181.order.produce(im181.count,rows,im181.ticket.n,ids->data)) {
        im181.bad = true;
        return note;
    }
    im181.stream = stream;
    if (layer == 39) return note;
    note.out = im181.buffer + 78*im181.words + layer*(16+8*rows);
    note.n = rows;
    note.width = im181.ticket.width;
    note.outputs = im181.order.outputs;
    note.layer = layer;
    std::memcpy(note.key,im181.ticket.key,32);
    return note;
}
"""


def replace(unit, before, after):
    need(unit.count(before) == 1, "ambiguous insertion")
    return unit.replace(before, after)


def generate(mmq, topk, header):
    need(sha(topk) == TOPK and sha(header) == PIN, "changed producer")
    base = dual.generate(mmq, dual.HEADER.read_bytes())
    # Use one allocation and the same challenge. A stale call can never fill
    # a different producer slot just by supplying a plausible post-MMQ map.
    for a, b in (
        (b"struct im181_ticket {", header + b"\nstruct im181_ticket {"),
        (b"struct im181_state {", b"struct im181_state {\n    im206_order order{};"),
        (
            b"int ironmule181_begin(int n, int width,",
            b"int ironmule206_begin(int n, int width, int outputs,",
        ),
        (
            b"if (!key || n < 1",
            b"if (!key || (outputs != 1 && outputs != 2) || n <= outputs",
        ),
        (
            b"im181.ticket.n = n;",
            b"im181.order.outputs = outputs;\n    im181.ticket.n = n;",
        ),
        (
            b"78*im181.words*sizeof(uint32_t)",
            b"(78*im181.words+39*(16+8*n))*sizeof(uint32_t)",
        ),
        (b"int ironmule181_end(", b"int ironmule206_end("),
        (
            b"im181.count == 78 && output && words == 78*im181.words;",
            b"im181.count == 78 && im181.order.seen == 40 && output && words == 78*im181.words+39*(16+8*im181.ticket.n);",
        ),
        (
            b"if (slot >= 78 ||",
            b"if (!im181.order.consumes(slot,ids->data) || stream != im181.stream || slot >= 78 ||",
        ),
    ):
        base = replace(base, a, b)
    producer = replace(
        topk,
        b"struct topk_moe_config {",
        header + DECL + b";\nstruct topk_moe_config {\n    im206_note mirror;",
    )
    producer = replace(
        producer,
        b"    topk_moe_config config;\n",
        b"""    topk_moe_config config;
    config.mirror = im206_producer(ctx.stream(),ids,n_rows,n_experts,n_expert_used,bias != nullptr);
""",
    )
    producer = replace(
        producer,
        b"ids[k] = max_expert;",
        b"""ids[k] = max_expert;
            if constexpr (n_experts == 256 && !has_bias) {
                im206_emit(config.mirror,row,k,max_expert);
            }""",
    )
    return {"mmq": base + b"\n" + DECL + BODY, "topk-moe": producer}


def sources(tree):
    dual.sources(tree)
    root = tree / dual.old.routes.moe_codegen.TARGET
    return generate(
        (root / "mmq.cu").read_bytes(),
        (root / "topk-moe.cu").read_bytes(),
        HEADER.read_bytes(),
    )
