// One pinned SM86 Q8_0 × Q8_1 projection. No backend or model initialization.
#include "ggml-cuda/mmvq.cu"
#include "ggml-cuda/graph.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void ggml_abort(const char *, int, const char *, ...) { std::exit(2); }
// Stock prefix also declares a host selector. The fixed ABI must never call it.
bool ggml_is_quantized(ggml_type) { std::exit(2); }
void ggml_cuda_error(const char *, const char *, const char *, int line, const char * msg) {
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", line, msg);
    std::exit(2);
}

namespace dense {
constexpr int rows = 8192, depth = 2048, blocks = 64, guard = 4096;
using weights = std::vector<block_q8_0>;
using vectors = std::vector<block_q8_1>;
static_assert(QK8_0 == 32 && QK8_1 == 32 && sizeof(block_q8_0) == 34 && sizeof(block_q8_1) == 36);
static_assert(VDR_Q8_0_Q8_1_MMVQ == 2 && QI8_0 == 8);
static_assert(sizeof(float) == 4 && GGML_TYPE_Q8_0 == 8);

static void require(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "Invalid dense fixture, graph or output\n");
        std::exit(2);
    }
}
static void emit(const void * bytes, size_t count) {
    require(std::fwrite(bytes, 1, count, stdout) == count);
}
static uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
static float scale(uint32_t salt, uint32_t block) {
    const uint32_t h = mix(block ^ salt ^ 0x165667b1u);
    return std::ldexp(float(1 + (h & 7u)), int((h >> 8) & 7u) - 13);
}
template<class T>
static void fill(std::vector<T> & values, uint32_t salt) {
    for (uint32_t i = 0; i < values.size(); ++i) {
        int sum = 0;
        for (int k = 0; k < 32; ++k) {
            const int v = int(mix((32*i+k) ^ salt) & 255u) - 128;
            values[i].qs[k] = int8_t(v);
            sum += v;
        }
        const float d = scale(salt, i);
        if constexpr (std::is_same_v<T, block_q8_0>) {
            values[i].d = __float2half(d);
        } else {
            values[i].ds = __floats2half2_rn(d, d * sum);
        }
    }
}

// One lane consumes two DP4A products from each of blocks b and b+32.
// The scale significands are <=8 so each scaled dot product is exactly
// representable in FP32, even with contraction. Addition order matters.
static std::vector<float> reference(const weights & x, const vectors & y, int width) {
    std::vector<float> ref(rows*width);
    for (int j = 0; j < width; ++j) {
        for (int r = 0; r < rows; ++r) {
            float lanes[128] = {};
            for (int b = 0; b < blocks; ++b) {
                const auto & a = x[r*blocks+b];
                const auto & z = y[j*blocks+b];
                const float d = __half2float(a.d) * __low2float(z.ds);
                for (int i = 0; i < 4; ++i) {
                    int dot = 0;
                    for (int k = 8*i; k < 8*i+8; ++k) dot += int(a.qs[k]) * int(z.qs[k]);
                    lanes[(4*b+i)%128] += float(dot) * d;
                }
            }
            for (int warp = 1; warp < 4; ++warp)
                for (int lane = 0; lane < 32; ++lane) lanes[lane] += lanes[32*warp+lane];
            for (int offset = 16; offset > 0; offset /= 2)
                for (int lane = 0; lane < offset; ++lane) lanes[lane] += lanes[lane+offset];
            ref[j*rows+r] = lanes[0];
        }
    }
    return ref;
}

// Preserve alignment at the start of each tensor. Check both guard regions
// and every byte of the input allocations after graph execution.
template<class T> struct buffer {
    unsigned char * base;
    std::vector<unsigned char> expected;
    explicit buffer(const std::vector<T> & data): expected(data.size()*sizeof(T) + 2*guard, 0x5a) {
        std::memcpy(expected.data()+guard, data.data(), data.size()*sizeof(T));
        CUDA_CHECK(cudaMalloc(&base, expected.size()));
        CUDA_CHECK(cudaMemcpy(base, expected.data(), expected.size(), cudaMemcpyHostToDevice));
        require(reinterpret_cast<uintptr_t>(get()) % 256 == 0);
    }
    T * get() const { return reinterpret_cast<T *>(base+guard); }
    void check() const {
        std::vector<unsigned char> copy(expected.size());
        CUDA_CHECK(cudaMemcpy(copy.data(), base, copy.size(), cudaMemcpyDeviceToHost));
        require(copy == expected);
    }
    ~buffer() { CUDA_CHECK(cudaFree(base)); }
};

#if IM_DENSE_CANDIDATE
#define DENSE_KERNEL im_dense_mmvq<N>
#else
#define DENSE_KERNEL mul_mat_vec_q<GGML_TYPE_Q8_0,N,false,false,false>
#endif

template<int N>
static void device(const weights & x, const vectors & y, const std::vector<float> & ref) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    require(count == 1);
    cudaDeviceProp card{};
    CUDA_CHECK(cudaGetDeviceProperties(&card, 0));
    require(card.major == 8 && card.minor == 6 && card.warpSize == 32);
    cudaFuncAttributes func{};
    CUDA_CHECK(cudaFuncGetAttributes(&func, (const void *) DENSE_KERNEL));
    require(func.binaryVersion == 86 && func.maxThreadsPerBlock >= 128);
    buffer<block_q8_0> a(x);
    buffer<block_q8_1> b(y);
    buffer<float> out(ref);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto one = init_fastdiv_values(1);
    const auto none = make_uint3(0, 0, 0);
    ggml_cuda_mm_fusion_args_device fusion{};
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto poison = [&]() {
        CUDA_CHECK(cudaMemsetAsync(out.get(), 0xff, ref.size()*sizeof(float), stream));
    };
    auto launch = [&]() {
        DENSE_KERNEL<<<dim3(rows/2,1,1), dim3(32,4,1), 0, stream>>>(
            a.get(), b.get(), nullptr, fusion, out.get(), depth, none, blocks, blocks, rows,
            one, blocks*rows, blocks*N, rows*N, one, blocks*rows, blocks*N, rows*N, 0);
        CUDA_CHECK(cudaGetLastError());
    };
    poison();
    launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out.check();
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes == 1);
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphGetNodes(graph, &node, &nodes));
    cudaKernelNodeParams params{};
    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
    require(params.func == (void *) DENSE_KERNEL);
    const uint32_t dims[] = {params.gridDim.x, params.gridDim.y, params.gridDim.z,
                             params.blockDim.x, params.blockDim.y, params.blockDim.z, params.sharedMemBytes};
    const uint32_t correct[] = {4096,1,1,32,4,1,0};
    require(!std::memcmp(dims, correct, sizeof(dims)));
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    poison();
    for (int i = 0; i < 8; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out.check();
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float times[41];
    for (float & us : times) {
        poison();
        CUDA_CHECK(cudaEventRecord(start, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&us, start, stop));
        us *= 1000;
        require(std::isfinite(us) && us > 0);
        out.check();
    }
    a.check();
    b.check();
    std::vector<float> observed(ref.size());
    CUDA_CHECK(cudaMemcpy(observed.data(), out.get(), observed.size()*sizeof(float), cudaMemcpyDeviceToHost));
    require(!std::memcmp(observed.data(), ref.data(), observed.size()*sizeof(float)));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    emit(card.uuid.bytes, 16);
    emit(dims, sizeof(dims));
    emit(times, sizeof(times));
    emit(observed.data(), observed.size()*sizeof(float));
}

static int argument(const char * value, int lo, int hi) {
    require(value && value[0] >= '0'+lo && value[0] <= '0'+hi && value[1] == 0);
    return value[0]-'0';
}
} // namespace dense

int main(int argc, char ** argv) {
    using namespace dense;
    require(argc == 4 && (!std::strcmp(argv[1], "--host") || !std::strcmp(argv[1], "--device")));
    const int width = argument(argv[2], 2, 4), seed = argument(argv[3], 0, 2);
    const auto table = get_device_table_id(860);
    require(calc_nwarps(GGML_TYPE_Q8_0, width, table) == 4);
    require(calc_rows_per_block(GGML_TYPE_Q8_0, width, table, false, 4) == 2);
    const uint32_t salt = 0x9e3779b9u * (seed+1) ^ 0x85ebca6bu * width;
    weights x(rows*blocks);
    vectors y(width*blocks);
    fill(x, salt);
    fill(y, salt ^ 0xc2b2ae35u);
    auto ref = reference(x, y, width);
    if (!std::strcmp(argv[1], "--host")) {
        emit(ref.data(), ref.size()*sizeof(float));
    } else {
        switch (width) {
            case 2: device<2>(x,y,ref); break;
            case 3: device<3>(x,y,ref); break;
            case 4: device<4>(x,y,ref); break;
        }
    }
    require(!std::fflush(stdout));
}
