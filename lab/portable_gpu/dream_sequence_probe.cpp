// Private CPU reader only. Call begin/end outside a single synchronous decode.
// Both workers read the original (rank, token) table after GGML's own barrier.
#include "ggml-cpu.h"
#include "ggml-cpu/ggml-cpu-impl.h"
#include "ggml-cpu/tiled/tiled.h"
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace {
int length, streams, rule = -1;
int counts[3][2][2][256];  // layer, worker, sequence, expert. Positive iff tiled.
int separated[3][2][256];
int16_t routes[3][2][512][8];  // independent per-worker proof of exact coverage
static_assert(sizeof(int) == 4 && sizeof(float) == 4);
#define require(ok) do { if (!(ok)) { std::fprintf(stderr, "rejected V86 geometry at %d\n", __LINE__); std::abort(); } } while (false)

bool shape(const ggml_tensor *t, ggml_type type, int x, int y, int z,
           size_t block, size_t stride) {
    return t && t->data && t->type == type && t->ne[0] == x && t->ne[1] == y &&
           t->ne[2] == z && t->ne[3] == 1 && t->nb[0] == block && t->nb[1] == stride &&
           t->nb[2] == y*stride && t->nb[3] == z*y*stride;
}

void geometry(const ggml_compute_params *p, const ggml_tensor *dst, int b, int id,
              const int32_t *map, const char *scratch) {
    static const char *weights[] = {"blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight",
                                    "blk.2.ffn_down_exps.weight"};
    static const char *inputs[] = {"ffn_moe_swiglu-0", "ffn_moe_swiglu-1", "ffn_moe_swiglu-2"};
    static const char *indices[] = {"ffn_moe_topk-0", "ffn_moe_topk-1", "ffn_moe_topk-2"};
    const auto *w = dst->src[0], *a = dst->src[1], *ids = dst->src[2];
    const int n = length * streams;
    require(dst->op == GGML_OP_MUL_MAT_ID && shape(dst, GGML_TYPE_F32, 2048, 8, n, 4, 8192) &&
            shape(w, GGML_TYPE_Q5_K, 512, 2048, 256, 176, 352) && !w->extra &&
            shape(a, GGML_TYPE_F32, 512, 8, n, 4, 2048) && a->op == GGML_OP_GLU &&
            ggml_get_glu_op(a) == GGML_GLU_OP_SWIGLU &&
            shape(ids, GGML_TYPE_I32, 8, n, 1, 4, 1024) &&
            !std::strcmp(w->name, weights[b]) && !std::strcmp(a->name, inputs[b]) &&
            !std::strcmp(ids->name, indices[b]));

    // Pinned ggml-cpu.c: Q8_K activations, row counts, row table, cache-line
    // counters, then two 512 KiB tiled slots. Never modify GGML's bookkeeping.
    const uintptr_t base = reinterpret_cast<uintptr_t>(p->wdata);
    const size_t table = size_t(n)*8*584 + 256*8;
    const size_t pitch = size_t(n)*8*8;
    const uintptr_t ws = ((base + table + 256*pitch + 63) & ~uintptr_t(63)) + 256*64;
    require(base && base%8 == 0 && ggml_row_size(GGML_TYPE_Q8_K, 512) == 584 &&
            reinterpret_cast<uintptr_t>(map) == base + table + id*pitch &&
            reinterpret_cast<uintptr_t>(scratch) == ws && ws >= base &&
            ws - base + 2*512*1024 <= p->wsize);
}

// The unmodified tiled path divides 32 groups of 64 output channels equally
// across two workers. Use the same disjoint ownership for the short segment.
void short_rows(const ggml_compute_params *p, ggml_tensor *dst, int id,
                int n, const int32_t *map) {
    const auto *traits = ggml_get_type_traits_cpu(GGML_TYPE_Q5_K);
    require(n > 0 && n < 8 && traits && traits->vec_dot &&
            traits->vec_dot_type == GGML_TYPE_Q8_K);
    const auto *w = dst->src[0];
    const auto *matrix = static_cast<const char *>(w->data) + id*w->nb[2];
    const int begin = p->ith*1024;
    for (int j = 0; j < n; ++j) {
        const int col = map[2*j] + 8*map[2*j+1];
        const auto *input = static_cast<const char *>(p->wdata) + col*584;
        auto *output = static_cast<float *>(dst->data) + col*2048;
        for (int r = begin; r < begin+1024; ++r)
            traits->vec_dot(512, output+r, 0, matrix+r*w->nb[1], 0, input, 0, 1);
    }
}
}

extern "C" void sequence_begin(int len, int n, int policy) {
    require(rule == -1 && len >= 1 && len <= 256 && (n == 1 || n == 2) &&
            policy >= 0 && policy <= 3 && (n == 2 || policy == 0));
    std::memset(separated, 0, sizeof separated);
    std::memset(counts, 0, sizeof counts);
    std::memset(routes, 0xff, sizeof routes);
    length = len;
    streams = n;
    rule = policy;
}

extern "C" void sequence_end(int *out, int *split) {
    require(rule >= 0 && out && split);
    for (int b = 0; b < 3; ++b) {
        require(!std::memcmp(separated[b][0], separated[b][1], sizeof separated[b][0]));
        require(!std::memcmp(counts[b][0], counts[b][1], sizeof counts[b][0]) &&
                !std::memcmp(routes[b][0], routes[b][1], sizeof routes[b][0]));
        for (int t = 0; t < length*streams; ++t)
            for (int id : routes[b][0][t]) require(id >= 0 && id < 256);
    }
    std::memcpy(split, separated, sizeof separated);
    std::memcpy(out, counts, sizeof counts);
    rule = -1;
}

#define ARGS const ggml_compute_params *p, ggml_tensor *dst, int64_t id, \
             int64_t rows, const int32_t *map, char *scratch
extern "C" bool __real_ggml_compute_forward_mul_mat_id_tiled(ARGS);
extern "C" bool __wrap_ggml_compute_forward_mul_mat_id_tiled(ARGS) {
    const auto real = [&](int64_t n, const int32_t *start) {
        return __real_ggml_compute_forward_mul_mat_id_tiled(p, dst, id, n, start, scratch);
    };
    if (rule < 0) return real(rows, map);
    require(p && dst);
    static const char *names[] = {"ffn_moe_down-0", "ffn_moe_down-1", "ffn_moe_down-2"};
    int b = 0;
    while (b < 3 && std::strcmp(names[b], dst->name)) ++b;
    if (b == 3) return real(rows, map);  // includes the cropped final block
    require(!p->use_ref && p->nth == 2 && p->ith >= 0 && p->ith < 2 && id >= 0 &&
            id < 256 && rows > 0 && rows <= length*streams && map && scratch);
    geometry(p, dst, b, int(id), map, scratch);
    auto &record = counts[b][p->ith];
    require(!record[0][id] && !record[1][id]);
    const auto *ids = static_cast<const int32_t *>(dst->src[2]->data);
    int n[2] = {};
    for (int i = 0; i < rows; ++i) {
        const int rank = map[2*i], token = map[2*i+1];
        require(rank >= 0 && rank < 8 && token >= 0 && token < length*streams &&
                (!i || token > map[2*i-1]) && ids[256*token+rank] == id);
        auto &slot = routes[b][p->ith][token][rank];
        require(slot == -1);
        slot = int16_t(id);
        ++n[token/length];
    }

    const bool both = n[0] && n[1];
    const bool conflict = both && ((n[0] >= 8) != (n[1] >= 8));
    const bool split = (rule >= 2 && conflict) || (rule == 3 && n[0] >= 8 && n[1] >= 8);
    if (split) {
        for (int s = 0; s < 2; ++s) {
            const int32_t *start = map + (s ? 2*n[0] : 0);
            if (n[s] >= 8) require(real(n[s], start));
            else short_rows(p, dst, int(id), n[s], start);
            record[s][id] = n[s] >= 8 ? n[s] : -n[s];
        }
        separated[b][p->ith][id] = 1;
        return true; // both segments complete, suppress the outer fallback
    }
    // When both sequences are short their sum can still cross the stock floor.
    const bool fallback = rule != 0 && ((n[0] && n[0] < 8) || (n[1] && n[1] < 8));
    const bool tiled = !fallback && real(rows, map);
    require(tiled == (!fallback && rows >= 8));
    for (int s = 0; s < 2; ++s) record[s][id] = tiled ? n[s] : -n[s];
    return tiled;
}
