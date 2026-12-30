"""Generate one diagnostic-only CUDA translation unit for the pinned model geometry."""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_capture125 as old
from .dream_match import need

HEADER = Path(__file__).with_suffix(".cuh")
PIN = "a6745609278467af74e85049f8791f30544bf857f799966091e4d313a1a9a82c"
HOOK = b"""
    {
        std::lock_guard<std::mutex> guard(im181_lock);
        if (im181.buffer && !im181.bad) {
            const int slot = im181.count;
            const bool down = (slot%2) != 0;
            const int layer = slot/2;
            const int in = down ? 512 : 2048;
            const int out = down ? 2048 : 512;
            const int channels = down ? 8 : 1;
            char weight[64], gate_name[64];
            std::snprintf(weight,sizeof(weight),"blk.%d.ffn_%s_exps.weight",layer,down?"down":"up");
            std::snprintf(gate_name,sizeof(gate_name),"blk.%d.ffn_gate_exps.weight",layer);
            cudaStreamCaptureStatus status;
            const bool role_ok = down ?
                (!fusion && src0->type == GGML_TYPE_Q5_K &&
                 src1->data == im181.activation && ids->data == im181.ids) :
                (gate && gate->data && gate->type == GGML_TYPE_Q4_K &&
                 !std::strcmp(gate->name,gate_name) && src0->type == GGML_TYPE_Q4_K);
            if (slot >= 78 || !role_ok || dedup_bcast == down || id != 0 ||
                ne00 != in || ne01 != out || ne02 != 256 || ne03 != 1 ||
                ne10 != in || ne11 != channels || ne12 != im181.ticket.n || ne13 != 1 ||
                ne0 != out || ne1 != 8 || ne2 != ne12 || ne3 != 1 ||
                nb11 != sizeof(float)*in || nb12 != nb11*channels ||
                nb1 != sizeof(float)*out || nb2 != nb1*8 ||
                !ids->data || !src0->data || !src1->data || !dst->data ||
                ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != ne12 ||
                ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
                ids->nb[1] != 256*sizeof(int32_t) || fallback || prec_src1 != GGML_PREC_Q8 ||
                J_best != im181.ticket.width || ntj != 256 + (8*ne12+J_best-1)/J_best ||
                std::strcmp(src0->name,weight) || (slot && im181.stream != stream) ||
                cudaStreamIsCapturing(stream,&status) != cudaSuccess ||
                status != cudaStreamCaptureStatusNone || cudaPeekAtLastError() != cudaSuccess) {
                im181.bad = true;
            } else {
                im181.stream = stream;
                im181.ids = down ? nullptr : ids->data;
                im181.activation = down ? nullptr : dst->data;
                im181_ticket t = im181.ticket;
                t.pitch = ids->nb[1]/sizeof(int32_t);
                t.channels = ne11;
                t.sis1 = nb12/nb11;
                t.input_ld = nb11/sizeof(float);
                t.output_ld = nb1/sizeof(float);
                im181_submit<77>(slot,t,(const int32_t *)ids->data,tile_spec.get(),
                                 ids_dst.get(),ids_src1.get(),im181.buffer + slot*im181.words,stream);
                im181.bad = cudaPeekAtLastError() != cudaSuccess;
                ++im181.count;
            }
        }
    }
"""


def generate(stock, header):
    need(
        sha(stock) == old.routes._PINS["mmq.cu"] and sha(header) == PIN,
        "changed source",
    )
    include = b"#include <cstdint>\n"
    after = b"        ntj, J_best, fusion_device};\n\n    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n"
    need(stock.count(include) == stock.count(after) == 1, "routed dispatch")
    return stock.replace(include, include + header + b"\n").replace(after, after + HOOK)


def sources(tree):
    old.sources(tree)
    root = tree / old.routes.moe_codegen.TARGET
    return generate((root / "mmq.cu").read_bytes(), HEADER.read_bytes())
