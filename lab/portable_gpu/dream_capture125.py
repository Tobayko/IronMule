"""Generate one pinned instrumentation unit for a separate, graph-free lab build."""

from pathlib import Path

from ironmule._experience_store import sha

from . import profile_routes as routes
from .dream_match import need

HEADER = Path(__file__).with_suffix(".cuh")
PIN = "2a6bd578c940170af2518b98e9e2f3d2e83653be978792002fd63898bb5c24b3"
HOOK = b"""
    if (src0->type == GGML_TYPE_Q4_K && gate) {
        std::lock_guard<std::mutex> guard(im125_lock);
        if (im125.buffer && !im125.bad) {
            const int i = im125.count;
            char up_name[64], gate_name[64];
            std::snprintf(up_name,sizeof(up_name),"blk.%d.ffn_up_exps.weight",i);
            std::snprintf(gate_name,sizeof(gate_name),"blk.%d.ffn_gate_exps.weight",i);
            cudaStreamCaptureStatus status;
            const size_t pitch = ids->nb[1]/sizeof(int32_t);
            if (i >= 39 || !dedup_bcast || ne00 != 2048 || ne01 != 512 || ne02 != 256 ||
                ne03 != 1 || ne10 != 2048 || ne12 != im125.ticket.n || n_expert_used != 8 ||
                !ids->data || !gate->data || !src0->data || ids->type != GGML_TYPE_I32 ||
                ids->ne[1] != ne12 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
                ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) ||
                pitch < 8 || pitch > 4096 || fallback || prec_src1 != GGML_PREC_Q8 ||
                J_best != im125.ticket.width || ntj != 256 + (8*ne12+J_best-1)/J_best ||
                std::strcmp(src0->name,up_name) || std::strcmp(gate->name,gate_name) ||
                gate->type != GGML_TYPE_Q4_K || (i && im125.stream != stream) ||
                cudaStreamIsCapturing(stream,&status) != cudaSuccess ||
                status != cudaStreamCaptureStatusNone || cudaPeekAtLastError() != cudaSuccess) {
                im125.bad = true;
            } else {
                im125.stream = stream;
                im125.ticket.stride = (int)pitch;
                im125_submit<38>(i,im125.ticket,(const int32_t *)ids->data,tile_spec.get(),
                                 ids_dst.get(),ids_src1.get(),im125.buffer + i*im125.words,stream);
                im125.bad = cudaPeekAtLastError() != cudaSuccess;
                ++im125.count;
            }
        }
    }
"""


def generate(stock, header):
    """Return bytes only. Never edit a live checkout or invoke a compiler."""
    need(sha(stock) == routes._PINS["mmq.cu"] and sha(header) == PIN, "changed source")
    include = b"#include <cstdint>\n"
    after = b"        ntj, J_best, fusion_device};\n\n    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n"
    need(stock.count(include) == stock.count(after) == 1, "routed dispatch")
    return stock.replace(include, include + header + b"\n").replace(after, after + HOOK)


def sources(tree):
    """Require the original routing, kernel and graph declarations."""
    root = tree / routes.moe_codegen.TARGET
    need(root.resolve(strict=True) == root.absolute(), "indirect source")
    sources = {}
    for name, pin in routes._PINS.items():
        path = root / name
        need(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_nlink == 1
            and path.stat().st_size <= 1 << 20,
            "invalid source",
        )
        data = path.read_bytes()
        need(sha(data) == pin, "source identity")
        sources[name] = data
    return generate(sources["mmq.cu"], HEADER.read_bytes())
