// One fixed laboratory launch. Use the pinned native host and device templates.
#include "ggml-cuda/mmq.cuh"
#include <cmath>
#include <cstring>

struct ggml_cuda_stream_context {};
ggml_backend_cuda_context::ggml_backend_cuda_context(int id) : device(id) {}
ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;

void ggml_abort(const char *, int, const char *, ...) { std::abort(); }
void ggml_cuda_error(const char *, const char *, const char *, int, const char * msg) {
    std::fprintf(stderr, "CUDA error: %s\n", msg);
    std::abort();
}
static ggml_cuda_device_info device_info;
const ggml_cuda_device_info & ggml_cuda_info() { return device_info; }
int ggml_cuda_get_device() { return 0; }
static void invoke(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    launch_mul_mat_q<GGML_TYPE_Q4_K, 16, false, GGML_PREC_Q8, true>(ctx, args, stream);
    CUDA_CHECK(cudaGetLastError());
}

// Three fixed 298-token shapes, eight selected experts per token. The recorded
// expert labels constrain the extents. All numbers and permutations are synthetic.
constexpr int rows = 512, slots = 2384, experts = 256, depth = 2048, columns = 405;
constexpr int outputs = rows * slots, guard = 1024, repeats = 41;
constexpr int stride = depth / QK_K;
using table = std::array<ggml_cuda_mm_id_tile_spec, columns>;
using weights = std::vector<block_q4_K>;
using activations = std::vector<block_q8_1_mmq>;

static void require(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "Invalid MMQ fixture, dispatch or output\n");
        std::exit(2);
    }
}

static void emit(const void * ptr, size_t n) {
    require(std::fwrite(ptr, 1, n, stdout) == n);
}

static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static void make_weights(weights & up, weights & gate) {
    for (size_t i = 0; i < up.size(); ++i) {
        auto & u = up[i];
        auto & g = gate[i];
        u.dm = g.dm = __floats2half2_rn(1.f/256, 1.f/256);
        // Q4_K stores the last four scales and minima split across bytes.
        // Here both fit entirely in the low four bits of each field.
        for (int j = 0; j < 4; ++j) {
            u.scales[j]   = g.scales[j]   = 1 + (i%stride*8+j)%3;
            u.scales[j+4] = g.scales[j+4] = 8;
            u.scales[j+8] = g.scales[j+8] = 128 + 1 + (i%stride*8+j+4)%3;
        }
        for (int j = 0; j < 128; ++j) {
            const unsigned k = i*256 + j/32*64 + j%32;
            const unsigned a = mix(k), b = mix(k+32);
            u.qs[j] = (a & 15) | ((b & 15) << 4);
            g.qs[j] = ((a >> 4) & 15) | (b & 240);
        }
    }
}

static void prepare(const table & spec, int trial, std::vector<int> & ids, activations & y) {
    std::array<int, slots> coverage = {};
    for (auto t : spec) {
        require(t.expert >= 0 && t.expert < experts && t.col_low >= 0 &&
                t.col_low <= t.col_high && t.col_high <= slots && t.col_high-t.col_low <= 16 && !t.padding);
        for (int j = t.col_low; j < t.col_high; ++j) ++coverage[j];
    }
    for (int j = 0; j < slots; ++j) {
        require(coverage[j] == 1);
        ids[j] = (37*j + 97*trial) % slots;
        for (int i = 0; i < depth/128; ++i) {
            auto & b = y[i*slots+j];
            for (int s = 0; s < 4; ++s) {
                int total = 0;
                for (int l = s*32; l < (s+1)*32; ++l) {
                    const unsigned k = (trial*slots+j)*depth + i*128+l;
                    b.qs[l] = int(mix(k)%127) - 63;
                    total += b.qs[l];
                }
                b.ds4[s] = __floats2half2_rn(1.f/256, total/256.f);
            }
        }
    }
}

// Scalar decode of packed Q4_K and Q8_1. All scaled partial sums are exactly
// representable here. Check every output row of every routed token.
static float dot(const block_q4_K * x, const block_q8_1_mmq * y) {
    int acc = 0;
    for (int i = 0; i < stride; ++i) {
        const auto & b = x[i];
        for (int s = 0; s < 8; ++s) {
            const uint8_t * p = b.scales;
            const int scale = s < 4 ? p[s]&63 : (p[s+4]&15) | ((p[s-4]>>6)<<4);
            const int bias = s < 4 ? p[s+4]&63 : (p[s+4]>>4) | ((p[s]>>6)<<4);
            const int8_t * a = y[(2*i+s/4)*slots].qs + (s%4)*32;
            for (int l = 0; l < 32; ++l) {
                const int q = (b.qs[(s/2)*32+l] >> (4*(s%2))) & 15;
                acc += (scale*q - bias)*a[l];
            }
        }
    }
    return acc / 65536.f;
}

static std::vector<float> reference(const table & spec, const weights & up, const weights & gate, const activations & y) {
    std::vector<float> ref(slots*rows);
    for (auto t : spec) {
        for (int j = t.col_low; j < t.col_high; ++j) {
            for (int l = 0; l < rows; ++l) {
                const int pos = (t.expert*rows + l)*stride;
                const float u = dot(&up[pos], &y[j]), g = dot(&gate[pos], &y[j]);
                ref[j*rows+l] = u * (g / (1.f + std::exp(-g)));
            }
        }
    }
    return ref;
}

template <class T>
static T * upload(const T * src, size_t count) {
    T * dest = nullptr;
    CUDA_CHECK(cudaMalloc(&dest, sizeof(T)*count));
    CUDA_CHECK(cudaMemcpy(dest, src, sizeof(T)*count, cudaMemcpyHostToDevice));
    return dest;
}

static std::vector<float> read_output(float * base, const std::vector<int> & ids, const std::vector<float> & ref) {
    std::vector<float> host(outputs+2*guard);
    CUDA_CHECK(cudaMemcpy(host.data(), base, host.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < guard; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &host[i], 4);
        std::memcpy(&b, &host[outputs+guard+i], 4);
        require(a == 0xffffffffu && b == 0xffffffffu);
    }
    for (int i = 0; i < outputs; ++i) require(std::isfinite(host[i+guard]));
    for (int j = 0; j < slots; ++j) {
        for (int l = 0; l < rows; ++l) {
            const float exp = ref[j*rows+l];
            const float got = host[guard+ids[j]*rows+l];
            require(std::abs(exp-got) <= 2e-7f + 3e-5f*std::abs(exp));
        }
    }
    return host;
}

static void evaluate(const weights & up, const weights & gate, const activations & y, const table & spec,
                     const std::vector<int> & ids, const std::vector<float> & ref) {
    ggml_backend_cuda_context ctx(0);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto x = upload(up.data(), up.size());
    auto g = upload(gate.data(), gate.size());
    auto rhs = upload(y.data(), y.size());
    auto map = upload(ids.data(), ids.size());
    auto tiles = upload(spec.data(), spec.size());
    float * base;
    const size_t bytes = (outputs + 2*guard)*sizeof(float);
    CUDA_CHECK(cudaMalloc(&base, bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    const int sy = depth/128 * sizeof(block_q8_1_mmq)/sizeof(int);
    mmq_args args = {
        (const char *) x, GGML_TYPE_Q4_K, (const int *) rhs, map, tiles, base+guard, nullptr,
        depth, rows, slots, stride, slots, rows,
        experts, 1, rows*stride, sy, 8*rows, 1, 1, experts*rows*stride, 298*sy, outputs, columns, 16, {}};
    args.fusion.gate = g;
    args.fusion.glu_op = GGML_GLU_OP_SWIGLU;
    CUDA_CHECK(cudaMemsetAsync(base, 0xff, bytes, stream));
    invoke(ctx, args, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto direct = read_output(base, ids, ref);

    // Capture the actual upstream launch instead of inferring dispatch from a plan.
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    invoke(ctx, args, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    require(count == 1);
    cudaGraphNode_t node;
    cudaKernelNodeParams params = {};
    CUDA_CHECK(cudaGraphGetNodes(graph, &node, &count));
    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
    const unsigned dims[] = {params.gridDim.x, params.gridDim.y, params.gridDim.z,
        params.blockDim.x, params.blockDim.y, params.blockDim.z, params.sharedMemBytes};
    emit(dims, sizeof(dims));
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaMemsetAsync(base, 0xff, bytes, stream));
    for (int i = 0; i < 8; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto warm = read_output(base, ids, ref);
    require(!std::memcmp(direct.data(), warm.data(), bytes));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float times[repeats];
    std::vector<float> checked(outputs+2*guard);
    for (auto & us : times) {
        // Poisoning and copy-back are outside the timed graph. A stale value from
        // the preceding iteration must never conceal a missing store.
        CUDA_CHECK(cudaMemsetAsync(base, 0xff, bytes, stream));
        CUDA_CHECK(cudaEventRecord(start, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&us, start, stop));
        us *= 1000;
        CUDA_CHECK(cudaMemcpy(checked.data(), base, bytes, cudaMemcpyDeviceToHost));
        require(!std::memcmp(direct.data(), checked.data(), bytes));
    }
    emit(times, sizeof(times));
    emit(direct.data()+guard, outputs*sizeof(float));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(g));
    CUDA_CHECK(cudaFree(rhs));
    CUDA_CHECK(cudaFree(map));
    CUDA_CHECK(cudaFree(tiles));
    CUDA_CHECK(cudaFree(base));
}

int main(int argc, char ** argv) {
    require(argc == 2 && (!std::strcmp(argv[1], "--host") || !std::strcmp(argv[1], "--device")));
    const bool gpu = !std::strcmp(argv[1], "--device");
    auto cfg = ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K, 16, false, 860, GGML_PREC_Q8);
    require(cfg.I == 128 && cfg.nthreads == 256 && mmq_get_nbytes_shared(cfg, 860) == 42048);
    if (gpu) {
        int count;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        require(count == 1);
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        require(prop.major == 8 && prop.minor == 6 && prop.warpSize == 32);
        emit(prop.uuid.bytes, 16);
        device_info.devices[0].cc = 860;
        device_info.devices[0].warp_size = prop.warpSize;
        device_info.devices[0].nsm = prop.multiProcessorCount;
    }
    weights up(experts*rows*stride), gate(up.size());
    make_weights(up, gate);
    for (int trial = 0; trial < 3; ++trial) {
        table spec;
        require(std::fread(spec.data(), sizeof(spec[0]), columns, stdin) == columns);
        std::vector<int> ids(slots+15);
        // Like the native unconditional vector loads, allow an extra 3072 bytes.
        activations y(slots*(depth/128) + (3072+143)/144);
        prepare(spec, trial, ids, y);
        auto ref = reference(spec, up, gate, y);
        emit(ref.data(), ref.size()*sizeof(float));
        if (gpu) evaluate(up, gate, y, spec, ids, ref);
    }
    require(std::fgetc(stdin) == EOF && std::fflush(stdout) == 0);
}
