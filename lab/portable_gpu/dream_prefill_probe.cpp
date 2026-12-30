// Private CPU lab link only. The stock tiled dispatcher and vec_dot are unchanged.
// Set the mask only between complete llama_decode calls in the single-reader process.
#include "ggml-cpu/ggml-cpu-impl.h"
#include "ggml-cpu/tiled/tiled.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
int layers = -1;
int counts[3][2][256]; // per-thread signed count. positive iff tiled returned true
}

extern "C" void prefill_begin(int allow) {
    if (allow < 0 || allow > 7 || layers != -1) std::abort();
    std::memset(counts, 0, sizeof counts);
    layers = allow;
}

extern "C" void prefill_end(int *out) {
    if (layers == -1 || !out) std::abort();
    layers = -1;
    std::memcpy(out, counts, sizeof counts);
}

#define ARGS const ggml_compute_params *p, ggml_tensor *dst, int64_t id, \
             int64_t rows, const int32_t *map, char *scratch
extern "C" bool __real_ggml_compute_forward_mul_mat_id_tiled(ARGS);

extern "C" bool __wrap_ggml_compute_forward_mul_mat_id_tiled(ARGS) {
    const auto stock = [&]() {
        return __real_ggml_compute_forward_mul_mat_id_tiled(p, dst, id, rows, map, scratch);
    };
    if (layers < 0) return stock();
    static const char *names[] = {"ffn_moe_down-0", "ffn_moe_down-1", "ffn_moe_down-2"};
    for (int b = 0; b < 3; ++b) {
        if (std::strcmp(names[b], dst->name)) continue;
        if (p->use_ref || p->nth != 2 || p->ith < 0 || p->ith >= 2 ||
            dst->src[0]->type != GGML_TYPE_Q5_K || dst->src[0]->extra ||
            dst->ne[0] != 2048 || dst->ne[1] != 8 || dst->ne[2] > 298 ||
            id < 0 || id >= 256 || rows <= 0 || rows > dst->ne[2] ||
            counts[b][p->ith][id] != 0) std::abort();
        const bool tiled = (layers & (1 << b)) && stock();
        counts[b][p->ith][id] = tiled ? int(rows) : -int(rows);
        return tiled;
    }
    return stock();
}
