// Host-only fixture. The device properties, pointers and contiguity flags
// are synthetic. Width selection and the generated predicates are inserted
// from pinned sources. Never launch, allocate a tensor or initialize a GPU.
#include "mmq.cuh"
#include <cstdio>
#include <cstdlib>

static ggml_cuda_device_info info{};
const ggml_cuda_device_info & ggml_cuda_info() { return info; }
extern "C" bool ggml_is_contiguous(const ggml_tensor * t) { return !t->flags; }
extern "C" void ggml_abort(const char *, int, const char *, ...) {
    std::fputs("dispatch assertion\n", stderr);
    std::abort();
}
static void require(bool condition) {
    if (!condition) std::abort();
}

// PREDICATE
// CONFIGURATION

alignas(16) static int storage[8];
static ggml_tensor tensor(ggml_type t, int a, int b, int c, int d) {
    ggml_tensor value{};
    value.data = storage;
    value.type = t;
    value.ne[0] = a; value.ne[1] = b; value.ne[2] = c; value.ne[3] = d;
    value.nb[0] = t == GGML_TYPE_Q4_K ? sizeof(block_q4_K) : 4;
    value.nb[1] = value.nb[0] * a / (t == GGML_TYPE_Q4_K ? 256 : 1);
    value.nb[2] = value.nb[1] * b;
    value.nb[3] = value.nb[2] * c;
    return value;
}

static bool select_trial(int n, int fault) {
    const int id = 0;
    auto & board = info.devices[id];
    const int cc = board.cc = fault == 1 ? 890 : 860;
    board.nsm = fault == 2 ? 80 : 84;
    board.warp_size = fault == 3 ? 64 : 32;
    const size_t smpbo = board.smpbo = fault == 4 ? 42047 : 101376;
    auto up = tensor(GGML_TYPE_Q4_K, 2048, 512, 256, 1);
    auto activation = tensor(GGML_TYPE_F32, 2048, 1, n, 1);
    auto output = tensor(GGML_TYPE_F32, 512, 8, n, 1);
    auto index = tensor(GGML_TYPE_I32, 8, n, 1, 1);
    auto other = up;
    const ggml_tensor *src0 = &up, *src1 = &activation, *ids = &index;
    const ggml_tensor *gate = fault == 5 ? nullptr : &other;
    ggml_tensor *dst = &output;
    ggml_cuda_mm_fusion_args_device fusion_device{};
    fusion_device.gate = fault == 6 ? nullptr : storage;
    fusion_device.glu_op = fault == 7 ? GGML_GLU_OP_GEGLU : GGML_GLU_OP_SWIGLU;
    if (fault == 8) fusion_device.x_scale = storage;
    if (fault == 9) fusion_device.gate_scale = storage;
    if (fault == 10) up.type = GGML_TYPE_Q5_K;
    if (fault == 11) up.data = nullptr;
    if (fault == 12) activation.data = nullptr;
    if (fault == 13) output.data = nullptr;
    if (fault == 14) index.data = nullptr;
    if (fault == 15) up.ne[0] = 1792;
    if (fault == 16) up.ne[1] = 511;
    if (fault == 17) up.ne[2] = 128;
    if (fault == 18) up.ne[3] = 2;
    if (fault == 19) activation.ne[0] = 1024;
    if (fault == 20) activation.ne[1] = 8;
    if (fault == 21) activation.ne[3] = 2;
    if (fault == 22) index.ne[0] = 4;
    if (fault == 23) output.ne[0]++;
    if (fault == 24) output.ne[1]++;
    if (fault == 25) output.ne[2]++;
    if (fault == 26) output.ne[3]++;
    if (fault >= 27 && fault <= 29) index.ne[fault - 26]++;
    if (fault >= 30 && fault <= 32) up.nb[fault - 29] += sizeof(block_q4_K);
    if (fault >= 33 && fault <= 35) output.nb[fault - 32] += sizeof(float);
    if (fault == 36) index.nb[1] += 4;
    if (fault == 37) activation.nb[2] += 4;
    ggml_tensor *tensors[] = {&up, &activation, &index, &output, &other};
    if (fault >= 38 && fault <= 42) tensors[fault - 38]->flags = 1;

    GGML_TENSOR_BINARY_OP_LOCALS;
    const size_t ts_src0 = sizeof(block_q4_K), ts_dst = sizeof(float);
    const char *src0_d = (const char *)src0->data;
    const float *src1_d = (const float *)src1->data;
    float *dst_d = (float *)dst->data;
    const auto prec_src1 = GGML_PREC_Q8;
    const bool use_native_fp4 = false;
    // STRIDES
    // WIDTH
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    if (!fault) require(J_best == (n <= 256 ? 8 : 16));
    // CHOOSE
    if (!im_fold) return false;
    require(im_width == J_best && ntj == 256 + n && ne_get_rows == 8*n);
    // ACTIVATION
    mmq_args args{};
    args.y = storage + int(fault == 43);
    args.ids_dst = fault == 44 ? nullptr : storage;
    ggml_cuda_mm_id_tile_spec descriptor{};
    args.tile_spec = fault == 45 ? nullptr : &descriptor;
    args.stride_channel_y = s12 + int(fault == 46);
    args.stride_sample_y = s13 + int(fault == 47);
    args.ntj = ntj + int(fault == 48);
    // FINAL
    return true;
}

int main(int argc, char **argv) {
    if (argc == 2) {
        select_trial(149, std::atoi(argv[1]));
        return 2;
    }
    int eligible=0, stock=0, rejected=0;
    for (int n=1; n<=512; ++n) {
        bool hit = select_trial(n, 0);
        require(hit == (n >= 9 && n <= 256));
        if (hit) ++eligible; else ++stock;
        if (hit) for (int fault=1; fault<=42; ++fault) {
            require(!select_trial(n, fault));
            ++rejected;
        }
    }
    std::printf("%d %d %d\n", eligible, stock, rejected);
}
