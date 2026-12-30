"""Generate one bounded CPU-only experiment on a pinned matrix bottleneck."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native_tiles as history

build, need = history.build, history.need
PROFILE = "6cdb512aa7364e6f66f75a8e82e19cbfdefbe9da153cdcef1353c8f7b3df1438"
PIN = "159d4e6e863ca3d39e0ba0ab4fa3b10be7d0c778f6d59f2baea07dcab00c744a"
UNIT = "repack.cpp"
ROWS = (26, 55, 149, 298)


def design(profile):
    registered = history.diagnose(profile)
    need(
        registered["k"] == 1024
        and registered["m"] == 3584
        and registered["median_share"] > 0.20,
        "unsupported projection",
    )
    ticket = registered["m"] // 8
    # Use two exact SIMD-aligned divisors covering distinct working-set sizes.
    widths = []
    for ceiling in (64 * 1024, 20 * 1024):
        widths.append(
            max(
                x
                for x in range(16, ticket, 16)
                if ticket % x == 0 and x * 576 <= ceiling
            )
        )
    need(widths == [112, 32], "strip geometry")
    return {
        "profile": registered["profile"],
        "original": PIN,
        "shape": [1024, 3584],
        "rows": list(ROWS),
        "ticket": ticket,
        "widths": widths,
        **history.trace.DENY,
    }


HEADER = r"""
#include <type_traits>
#include <time.h>
#include <vector>
#include <cmath>

// Only the synchronous, single-context laboratory worker sets this mode.
// Separate cache lines for each of the two ggml threads.
struct alignas(64) im100_stat {
    int64_t nodes, tickets, pieces, checked, ns, bad;
    int64_t masks[64];
};
static im100_stat im100_stats[2];
static int im100_mode = 0, im100_expected = 0;
extern "C" int im100_begin(int mode, int rows) {
    if (im100_expected || (mode != -1 && mode != 448 && mode != 112 && mode != 32)
        || (rows != 26 && rows != 55 && rows != 149 && rows != 298 && rows != 1 && rows != 2)) return 0;
    im100_mode = mode;
    im100_expected = rows;
    for (auto & s : im100_stats) s = {};
    return 1;
}
extern "C" const im100_stat * im100_end(int thread) {
    im100_expected = 0;
    im100_mode = 0;
    return thread >= 0 && thread < 2 ? &im100_stats[thread] : nullptr;
}
static inline int64_t im100_time() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
"""

GUARD = r"""
        im100_stat * im100 = nullptr;
        if constexpr (std::is_same_v<BLOC_TYPE, block_q4_K> && INTER_SIZE == 8
                && NB_COLS == 8 && PARAM_TYPE == GGML_TYPE_Q8_K) {
            if (im100_expected && nth == 2 && ne00 == 1024 && ne01 == 3584
                && ne10 == 1024 && ne0 == 3584 && ne11 == ne1
                && (ne11 == 26 || ne11 == 55 || ne11 == 149 || ne11 == 298)) {
                im100 = &im100_stats[ith];
                if (im100_expected != ne11 || disable_chunking
                    || src0->type != GGML_TYPE_Q4_K || dst->type != GGML_TYPE_F32
                    || ne02 != 1 || ne12 != 1 || ne2 != 1 || ne03 != 1 || ne13 != 1 || ne3 != 1
                    || nb01 != 576 || nb10 != 4 || nb11 != 4096 || nb1 != 14336
                    || nchunk0 != 8 || nchunk1 != 1 || dr0 != 448 || im100->nodes >= 64) {
                    ++im100->bad;
                    im100 = nullptr;
                } else {
                    ++im100->nodes;
                }
            }
        }
"""

ANCHOR = "            forward_mul_mat_one_chunk(params, dst, src0_start, src0_end, src1_start, src1_end);"
BODY = r"""
            if (!im100) {
                forward_mul_mat_one_chunk(params, dst, src0_start, src0_end, src1_start, src1_end);
            } else {
                GGML_ASSERT(src0_start == current_chunk*448 && src0_end == src0_start+448);
                GGML_ASSERT(src1_start == 0 && src1_end == ne11);
                auto & mask = im100->masks[im100->nodes - 1];
                GGML_ASSERT((mask & (1LL << current_chunk)) == 0);
                mask |= 1LL << current_chunk;
                ++im100->tickets;
                auto run = [&](int width) {
                    for (int64_t x = src0_start; x < src0_end; x += width) {
                        forward_mul_mat_one_chunk(params, dst, x, x+width, src1_start, src1_end);
                    }
                    im100->pieces += 448/width;
                };
                if (im100_mode == -1) {
                    // This ticket exclusively owns the selected columns until
                    // the scheduler completes this node. Verify every float.
                    run(448);
                    std::vector<float> saved(ne11*448);
                    float * ptr = static_cast<float *>(dst->data) + src0_start;
                    for (int64_t row = 0; row < ne11; ++row) {
                        memcpy(saved.data()+row*448, ptr+row*3584, 448*sizeof(float));
                    }
                    for (float v : saved) GGML_ASSERT(std::isfinite(v));
                    for (int width : { 112, 32 }) {
                        for (int64_t row = 0; row < ne11; ++row) {
                            memset(ptr+row*3584, 0xff, 448*sizeof(float));
                        }
                        run(width);
                        for (int64_t row = 0; row < ne11; ++row) {
                            GGML_ASSERT(memcmp(saved.data()+row*448, ptr+row*3584, 448*sizeof(float)) == 0);
                        }
                        im100->checked += ne11*448;
                    }
                } else {
                    int64_t before = im100_time();
                    run(im100_mode);
                    im100->ns += im100_time() - before;
                }
            }
"""


def generate(raw, profile):
    plan = design(profile)
    need(sha(raw) == PIN and plan["widths"] == [112, 32], "changed native source")
    text = raw.decode()
    head = "#define GGML_COMMON_IMPL_CPP"
    text = build.inject(text, head, HEADER + "\n" + head)
    anchor = "        // The first chunk comes from our thread_id, the rest will get auto-assigned."
    text = build.inject(text, anchor, GUARD + "\n" + anchor)
    return build.inject(text, ANCHOR, BODY).encode()


def compile_probe(native, stock, folder, profile):
    source = (Path(native) / "ggml/src/ggml-cpu" / UNIT).read_bytes()
    out = generate(source, profile)
    return {
        **build._compile(native, stock, folder, UNIT, out),
        "design": sha(encode(design(profile))),
    }
