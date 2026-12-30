"""Simulate the generated trace statements and dispatch on CPU without MMQ math."""

import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_dispatch_trace as trace
from .dream_match import need

code = trace.code
lab = code.gen.pair.layout_lab

PRELUDE = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>
#define __forceinline__ inline
#define __device__
#define __global__
#define __shared__
#define __launch_bounds__(x, y)
#define __CUDA_ARCH__ 860
constexpr int QK_K=256, columns=405;
enum ggml_type { GGML_TYPE_Q4_K };
enum ggml_prec { GGML_PREC_Q8 };
enum ggml_glu_op { GGML_GLU_OP_SWIGLU = 4 };
struct block_q8_1_mmq { int words[36]; };
struct ggml_cuda_mm_id_tile_spec { int32_t expert, col_low, col_high, padding; };
struct coord { unsigned x, y, z; };
coord blockIdx, threadIdx;
int im_dst[42048 / sizeof(int)];
static int y_base[2384 * 36];
static float dst_base[2384 * 512];
static char x_base[1], gate_base[1];
static int32_t perm[2384];
static unsigned atomicAdd(unsigned *p, unsigned n) {
    unsigned previous=*p; *p+=n; return previous;
}
"""

DRIVER = r"""
int main() {
    unsigned char im_nonce[32];
    using table = std::array<ggml_cuda_mm_id_tile_spec,405>;
    if (std::fread(im_nonce,1,32,stdin)!=32) return 1;
    im91_y=y_base;
    im91_dst=dst_base;
    for (unsigned im_case=0; im_case<3; ++im_case) {
        table spec,shifted;
        if(std::fread(spec.data(),sizeof(spec),1,stdin)!=1) return 2;
        for(int j=0;j<2384;++j) perm[j]=(37*j+97*im_case)%2384;
        SHIFT
        for(unsigned phase=0;phase<=5;++phase) {
            EPOCH
            im91_epoch=epoch;
            std::fill(std::begin(im91_words),std::end(im91_words),im91_word{});
            const auto & table_now = phase == 3 ? shifted : spec;
            if(phase!=1) for(unsigned r=0;r<8;++r) for(unsigned col=0;col<405;++col) {
                blockIdx={col,r,0};
                // Include silent writers. V90 separately tests every simulated thread.
                for (coord th : {coord{0,0,0},coord{1,0,0},coord{0,1,0},coord{31,7,0}}) {
                    threadIdx=th;
                    im_width_mmq<16>(x_base,gate_base,y_base,perm,table_now.data(),
                                     dst_base,2384,GGML_GLU_OP_SWIGLU,0.0f);
                }
            }
            if(std::fwrite(im91_words,sizeof(im91_words),1,stdout)!=1) return 3;
        }
    }
    return std::fgetc(stdin)==EOF ? 0 : 4;
}
"""


def simulate_source(stock, mode):
    text = code.traced(stock, mode).decode()
    start = text.index("struct im91_word {")
    body = text.index(code.INSIDE, start) + len(code.INSIDE)
    kernel = text.index("template<int J>\n__launch_bounds__", body)
    end = text.index("\n}\n", kernel) + 3
    # Compile verbatim wrapper, note, template signature and inside-template
    # observation. Stop before any shared-memory computation.
    section = text[start:body] + "}\n" + text[kernel:end]
    shift = code.REPLAY[
        code.REPLAY.index("const unsigned shift") : code.REPLAY.index(
            "    std::vector<int> shuffled"
        )
    ]
    key = code.INIT[
        code.INIT.index("const unsigned idx") : code.INIT.index("        std::fill")
    ]
    need(
        "im91_note(J," in section and "im_width_mmq(" in section, "missing observation"
    )
    return (
        PRELUDE + section + DRIVER.replace("SHIFT", shift).replace("EPOCH", key)
    ).encode()


def panel(tree, reader):
    headers = lab._headers(Path(tree))
    stock = headers[lab.TARGET]
    with tempfile.TemporaryDirectory(prefix="width-host-") as tmp:
        folder = Path(tmp)
        for mode in code.MODES:
            source = simulate_source(stock, mode)
            (folder / "probe.cc").write_bytes(source)
            lab._run(
                [
                    "c++",
                    "-std=c++17",
                    "-O1",
                    "-no-pie",
                    "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all",
                    "probe.cc",
                    "-o",
                    "probe",
                ],
                folder,
            )
            for i in (0, 5):
                nonce = trace.challenge(i)
                frame = trace.fixture(reader, i)
                clean = lab._run([folder / "probe"], folder, payload=nonce + frame)
                trace.verify(clean, mode, frame, nonce)
                yield mode, i, sha(source), clean
