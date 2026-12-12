// Qwen3-32B on one SM80. Numeric experiment for PK2, never used for decoding.
// The order of channels must be identical for activations and weights.
static int rotation_mode() {
    const char * mode = std::getenv("IRONMULE_ROTATE");
    if (mode && mode[0] >= '1' && mode[0] <= '8' && !mode[1]) return mode[0] - '0';
    return 0;
}

static std::atomic<uint64_t> reuse_calls{0};
extern "C" GGML_BACKEND_API uint64_t ironmule_reuse_calls();
extern "C" GGML_BACKEND_API uint64_t ironmule_reuse_calls() { return reuse_calls.load(); }
static std::atomic<uint64_t> rotation_calls{0}, down_calls{0}, q_calls{0};
extern "C" GGML_BACKEND_API uint64_t ironmule_down_calls();
extern "C" GGML_BACKEND_API uint64_t ironmule_q_calls();
extern "C" GGML_BACKEND_API uint64_t ironmule_down_calls() { return down_calls.load(); }
extern "C" GGML_BACKEND_API uint64_t ironmule_q_calls() { return q_calls.load(); }
extern "C" GGML_BACKEND_API uint64_t ironmule_rotation_calls();
extern "C" GGML_BACKEND_API uint64_t ironmule_rotation_calls() {
    return rotation_calls.load(std::memory_order_relaxed);
}

static constexpr int rotation_k = 5120, rotation_n = 25600;
static constexpr int rotation_stride = rotation_n * (rotation_k + sizeof(float));

// One block per row. Signed 128-point Walsh-Hadamard groups (4 x 32)
// redistribute outliers. Fold normalization into each row's dequantizer.
static __global__ void rotate_rows(const half * input, int8_t * output, float * scales) {
    constexpr int width = 256;
    int t = threadIdx.x;
    const int base = rotation_k * blockIdx.x + t;
    float values[20], peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < 20; i += 4) {
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned h = (t + (i + j)*width + 1u) * 0x9e3779b9u;
            h = (h ^ (h >> 16)) * 0x85ebca6bu;
            v[j] = __half2float(input[base + (i + j)*width]) * ((h >> 31) ? -1.0f : 1.0f);
        }
        float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = v[j];
            #pragma unroll
            for (int bit = 1; bit < 32; bit *= 2) {
                float other = __shfl_xor_sync(0xffffffff, y, bit);
                y = (t & bit) ? other - y : other + y;
            }
            values[i+j] = y;
            peak = fmaxf(peak, fabsf(y));
        }
    }
    __shared__ float maxima[8];
    #pragma unroll
    for (int bit = 16; bit; bit /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, bit));
    if (!(t & 31)) maxima[t / 32] = peak;
    __syncthreads();
    peak = maxima[t & 7];
    #pragma unroll
    for (int bit = 4; bit; bit /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, bit));
    if (t == 0) scales[blockIdx.x] = peak * (0.08838834764831845f / 127.0f);
    const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        output[base + i*width] = (int8_t)__float2int_rn(values[i]*inv);
    }
}

// One warp performs a normalized signed 1024-point Walsh-Hadamard transform.
// Twenty-five warps share the row scale for the 25,600 down-projection inputs.
static __global__ __launch_bounds__(800) void rotate_down(const half * in, int8_t * out, float * scales) {
    constexpr int width = 25600;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int base = width * blockIdx.x;
    float values[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int col = warp*1024 + i*32 + lane;
        unsigned h = (col + 1u) * 0x9e3779b9u;
        h = (h ^ (h >> 16)) * 0x85ebca6bu;
        values[i] = __half2float(in[base + col]) * ((h >> 31) ? -1.f : 1.f);
    }
    #pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            if (!(i & bit)) {
                const float a = values[i], b = values[i + bit];
                values[i] = a + b;
                values[i + bit] = a - b;
            }
        }
    }
    float peak = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = values[i];
        #pragma unroll
        for (int bit = 1; bit < 32; bit *= 2) {
            float other = __shfl_xor_sync(0xffffffff, v, bit);
            v = (lane & bit) ? other - v : other + v;
        }
        values[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    __shared__ float maxima[25];
    #pragma unroll
    for (int bit = 16; bit; bit /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, bit));
    if (!lane) maxima[warp] = peak;
    __syncthreads();
    peak = lane < 25 ? maxima[lane] : 0;
    #pragma unroll
    for (int bit = 16; bit; bit /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, bit));
    if (!threadIdx.x) scales[blockIdx.x] = peak / (32.f*127.f);
    const float inv = peak > 0 ? 127.f/peak : 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) out[base + warp*1024 + i*32 + lane] = (int8_t)__float2int_rn(values[i]*inv);
}

static __global__ void rotation_out(float * output, const float * w, const float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i + blockIdx.y * n;
    output[p] = (float)__float_as_int(output[p]) * (w[i] * x[blockIdx.y]);
}

#ifndef IRONMULE_ROTATION_STANDALONE
// Owned by the ggml weight buffer. Publish only after conversion completes.
// Reject mutation, an extra model, or a failed allocation rather than silently
// measuring or qualifying a different set of matrices.
static std::mutex rotation_mutex;
static bool rotation_owned = false;
struct rotation_cache {
    int8_t * base = nullptr;
    std::map<const void *, int8_t *> slots;
    size_t cursor = 0;
    int8_t * activation = nullptr;
    cudaStream_t owner_stream = nullptr;
    const void * node = nullptr;
    const void * input = nullptr;
    const void * half_input = nullptr;
    size_t count = 0;
    unsigned long long epoch = ~0ull;
    void invalidate() {
        if (!rotation_mode()) return;
        std::lock_guard<std::mutex> guard(rotation_mutex);
        GGML_ASSERT(!base && "the rotation trial requires immutable weights");
    }
    void release(int device) {
        if (!base) return;
        std::lock_guard<std::mutex> guard(rotation_mutex);
        const int before = ggml_cuda_get_device();
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(base));
        ggml_cuda_set_device(before);
        rotation_owned = false;
    }
    template<class Convert>
    const int8_t * get(const void * data, cudaStream_t stream, size_t bytes, Convert convert) {
        std::lock_guard<std::mutex> guard(rotation_mutex);
        const int mode = rotation_mode();
        const size_t total = size_t(mode == 6 ? 148 : mode >= 4 ? 192 : mode == 1 ? 128 : 64) * rotation_stride
            + (mode == 5 ? size_t(64)*8192*(5120+sizeof(float)) : 0);
        if (!base) {
            GGML_ASSERT(!rotation_owned);
            const size_t scratch = mode == 8 ? size_t(8192)*(rotation_k+sizeof(float)) : 0;
            CUDA_CHECK(cudaMalloc((void **)&base, total + scratch));
            activation = base + total;
            owner_stream = stream;
            rotation_owned = true;
        }
        const auto it = slots.find(data);
        if (it != slots.end()) return it->second;
        GGML_ASSERT(cursor + bytes <= total);
        int8_t * p = base + cursor;
        cursor += bytes;
        convert(p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        slots.emplace(data, p);
        return p;
    }
};
#endif
