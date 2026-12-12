// Laboratory cuBLASLt search for PK2 single-GPU prompt GEMMs.
// Only timings and algorithm identities survive the offline probe. The server
// enumerates valid algorithms again for the actual shape and library version.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <tuple>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr int kCandidates = 24;
constexpr int kMaximumRows = 8192;
constexpr int kShapes[][2] = {{8192,5120}, {1024,5120}, {5120,8192}, {25600,5120}, {5120,25600}};
struct Shape {
    int m, n, k;
    bool operator<(const Shape & s) const {
        return std::tie(m,n,k) < std::tie(s.m,s.n,s.k);
    }
};
static std::string identity() {
    int id, count, driver;
    cudaDeviceProp p;
    if (cudaGetDeviceCount(&count) || count != 1 || cudaGetDevice(&id) ||
        cudaGetDeviceProperties(&p, id) || p.major != 8 || p.minor != 0 ||
        cudaDriverGetVersion(&driver)) return {};
    std::ostringstream result;
    result << "IM-LT1-" << driver << '-' << cublasLtGetVersion() << '-';
    for (unsigned char c : p.uuid.bytes) result << std::hex << (256 + int(c));
    return result.str();
}

// Only portable, public numeric configuration attributes, never binary algorithm objects.
static uint64_t signature(const cublasLtMatmulAlgo_t & algo) {
    uint64_t code = 14695981039346656037ull;
    for (int i = 0; i <= 6; ++i) {
        uint32_t v = 0;
        size_t bytes = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&algo, cublasLtMatmulAlgoConfigAttributes_t(i), &v,
                                                sizeof(v), &bytes) || bytes != sizeof(v)) return 0;
        if (i == CUBLASLT_ALGO_CONFIG_SPLITK_NUM && v > 1) return 0;
        code = (code ^ v) * 1099511628211ull;
    }
    return code;
}

struct Operation {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    std::map<uint64_t, cublasLtMatmulAlgo_t> choices;

    Operation(cublasLtHandle_t handle, Shape s) {
        const cublasOperation_t trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) ||
            cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, s.k, s.m, s.k) ||
            cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, s.k, s.n, s.k) ||
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, s.m, s.n, s.m) ||
            cublasLtMatmulPreferenceCreate(&pref)) return;
        const uint32_t align = 16;
        for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
            if (cublasLtMatmulPreferenceSetAttribute(pref, attr, &align, sizeof(align))) return;
        }
        // Zero workspace by default, both here and during serving.
        std::array<cublasLtMatmulHeuristicResult_t, kCandidates> found{};
        int n = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, pref, kCandidates, found.data(), &n)) return;
        for (int i = 0; i < n; ++i) {
            const auto & h = found[i];
            if (h.state != CUBLAS_STATUS_SUCCESS || h.workspaceSize) continue;
            uint64_t key = signature(h.algo);
            if (key) choices.emplace(key, h.algo);
        }
    }
    ~Operation() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
    bool run(cublasLtHandle_t handle, uint64_t key, const half * x, const half * y, float * z, cudaStream_t stream) {
        auto it = choices.find(key);
        if (it == choices.end()) return false;
        const float alpha = 1.f, beta = 0.f;
        return cublasLtMatmul(handle, desc, &alpha, x, a, y, b, &beta, z, c, z, c, &it->second,
                              nullptr, 0, stream) == CUBLAS_STATUS_SUCCESS;
    }
};

struct Handle {
    cublasLtHandle_t lt = nullptr;
    ~Handle() { if (lt) cublasLtDestroy(lt); }
};
struct Server : Handle {
    std::map<Shape, uint64_t> plan;
    struct Entry {
        uint64_t key = 0;
        std::unique_ptr<Operation> op;
    };
    std::map<Shape, Entry> cache;
    Server() {
        const char * file = std::getenv("IRONMULE_LT_PLAN");
        if (!file) return;
        std::ifstream in(file);
        std::string tag;
        int count;
        std::map<Shape, uint64_t> parsed;
        if (!(in >> tag >> count) || tag != identity() || count < 1 || count > 256) return;
        for (int i = 0; i < count; ++i) {
            Shape s;
            uint64_t key;
            if (!(in >> s.m >> s.n >> s.k >> key) || s.n < 64 || s.n > kMaximumRows ||
                !parsed.emplace(s, key).second) return;
        }
        if (in >> tag || !in.eof() || cublasLtCreate(&lt)) return;
        plan.swap(parsed);
    }
    bool apply(Shape s, const half * x, const half * y, float * z, cudaStream_t stream) {
        if (plan.empty()) return false;
        auto found = cache.find(s);
        if (found == cache.end()) {
            if (cache.size() >= 256) return false;
            auto & e = cache[s];
            int best = s.n / 20 + 1;
            for (const auto & p : plan) {
                if (p.first.m != s.m || p.first.k != s.k) continue;
                int distance = std::abs(p.first.n - s.n);
                if (distance < best) {
                    best = distance;
                    e.key = p.second;
                }
            }
            if (e.key) e.op.reset(new Operation(lt, s));
            found = cache.find(s);
        }
        auto & e = found->second;
        if (!e.op || !e.op->run(lt, e.key, x, y, z, stream)) return false;
        return true;
    }
};
static std::atomic<uint64_t> hits{0};

__global__ void values(half * x, int n, uint32_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t v = uint32_t(idx) + seed;
    v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
    x[idx] = __float2half_rn((int(v & 65535) - 32768) * (1.f / 32768.f));
}
__global__ void error_bounds(const float * ref, const float * test, unsigned * stats, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0, peak = 0;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        e = fmaxf(e, isfinite(test[i]) && isfinite(ref[i]) ? fabsf(ref[i] - test[i]) : CUDART_INF_F);
        peak = fmaxf(peak, fabsf(ref[i]));
    }
    for (int j = 16; j > 0; j >>= 1) {
        e = fmaxf(e, __shfl_xor_sync(0xffffffff, e, j));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, j));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMax(stats, __float_as_uint(e));
        atomicMax(stats + 1, __float_as_uint(peak));
    }
}
} // namespace

extern "C" uint64_t ironmule_lt_hits() { return hits.load(std::memory_order_relaxed); }

extern "C" int ironmule_lt_matmul(int m, int n, int k, const half * x, const half * y, float * z, cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    if (!x || !y || !z || ((uintptr_t(x) | uintptr_t(y) | uintptr_t(z)) & 15) ||
        n < 64 || n > kMaximumRows || cudaStreamIsCapturing(stream, &status) || status != cudaStreamCaptureStatusNone)
        return 0;
    try {
        static thread_local Server session;
        if (!session.apply({m,n,k}, x, y, z, stream)) return 0;
        if (!hits.fetch_add(1, std::memory_order_relaxed))
            fprintf(stderr, "IronMule: cuBLASLt plan engaged (%d x %d x %d)\n", m,n,k);
        return 1;
    } catch (...) {
        return 0;
    }
}

namespace {
struct Probe : Handle {
    cublasHandle_t original = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, finish = nullptr;
    half * x = nullptr, * y = nullptr;
    float * z = nullptr, * ref = nullptr;
    unsigned * stats = nullptr;

    ~Probe() {
        if (stream) cudaStreamSynchronize(stream);
        if (x) cudaFree(x);
        if (y) cudaFree(y);
        if (z) cudaFree(z);
        if (ref) cudaFree(ref);
        if (stats) cudaFree(stats);
        if (start) cudaEventDestroy(start);
        if (finish) cudaEventDestroy(finish);
        if (original) cublasDestroy(original);
        if (stream) cudaStreamDestroy(stream);
    }

    bool init(int rows) {
        int weights = 25600 * 5120, activations = 25600 * rows;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ||
            cudaEventCreate(&start) || cudaEventCreate(&finish) ||
            cublasLtCreate(&lt) || cublasCreate(&original) || cublasSetStream(original, stream) ||
            cudaMalloc(&x, weights * sizeof(half)) || cudaMalloc(&y, activations * sizeof(half)) ||
            cudaMalloc(&z, activations * sizeof(float)) || cudaMalloc(&ref, activations * sizeof(float)) ||
            cudaMalloc(&stats, 2 * sizeof(unsigned))) return false;
        values<<<(weights+255)/256,256,0,stream>>>(x, weights, 17137);
        values<<<(activations+255)/256,256,0,stream>>>(y, activations, 789144031);
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }
    bool run(Shape s, Operation & op, uint64_t key) {
        if (key) return op.run(lt, key, x, y, z, stream);
        const float alpha = 1.f, beta = 0.f;
        return cublasGemmEx(original, CUBLAS_OP_T, CUBLAS_OP_N, s.m, s.n, s.k,
                           &alpha, x, CUDA_R_16F, s.k, y, CUDA_R_16F, s.k, &beta, ref, CUDA_R_32F, s.m,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
    }
    float timed(Shape s, Operation & op, uint64_t key, int repeats) {
        if (cudaEventRecord(start, stream)) return -1;
        for (int i = 0; i < repeats; ++i) if (!run(s, op, key)) return -1;
        if (cudaEventRecord(finish, stream) || cudaEventSynchronize(finish)) return -1;
        float ms = 0;
        if (cudaEventElapsedTime(&ms, start, finish)) return -1;
        return ms * 1000.f / repeats;
    }
    float error(Shape s) {
        float count[2];
        if (cudaMemsetAsync(stats, 0, sizeof(count), stream)) return -1;
        error_bounds<<<512,256,0,stream>>>(ref, z, stats, s.m * s.n);
        if (cudaMemcpyAsync(count, stats, sizeof(count), cudaMemcpyDeviceToHost, stream) ||
            cudaStreamSynchronize(stream) || !(count[1] > 0) || !std::isfinite(count[1])) return -1;
        return count[0] / count[1];
    }
    bool tune(Shape s, uint64_t & chosen) {
        Operation op(lt, s);
        const int repeats = s.n <= 512 || s.m == 1024 ? 4 : 1;
        if (!run(s, op, 0)) return false;
        std::vector<uint64_t> ids{0};
        for (const auto & algo : op.choices) if (run(s, op, algo.first)) ids.push_back(algo.first);
        std::map<uint64_t, std::array<float, 3>> trial;
        for (int round = 0; round < 3; ++round) {
            for (auto key : ids) {
                trial[key][round] = timed(s, op, key, repeats);
                if (trial[key][round] <= 0.f) return false;
            }
            std::reverse(ids.begin(), ids.end());
            if (round == 1) std::rotate(ids.begin(), ids.begin()+ids.size()/2, ids.end());
        }
        for (auto & t : trial) std::sort(t.second.begin(), t.second.end());
        uint64_t winner = 0;
        for (auto & t : trial) if (t.second[1] < trial[winner][1]) winner = t.first;
        float stock = trial[0][1], test = trial[winner][1], err = 0;
        chosen = 0;
        if (winner && test <= stock * .985f) {
            std::array<float, 5> a, b;
            for (int i = 0; i < 5; ++i) {
                if (i & 1) b[i] = timed(s, op, winner, repeats);
                a[i] = timed(s, op, 0, repeats);
                if (!(i & 1)) b[i] = timed(s, op, winner, repeats);
                if (a[i] <= 0 || b[i] <= 0) return false;
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            stock = a[2]; test = b[2];
            err = error(s);
            if (err >= 0.f && err <= 5.e-5f && test <= .98f * stock) chosen = winner;
        }
        fprintf(stdout, "m=%d n=%d k=%d alternatives=%zu stock_us=%.2f winner_us=%.2f rel_error=%.6g adopted=%d\n",
                s.m, s.n, s.k, ids.size()-1, stock, test, err, chosen != 0);
        fflush(stdout);
        return true;
    }
};
} // namespace

extern "C" int ironmule_lt_tune(const char * path) {
    try {
        std::string tag = identity();
        if (!path || !*path || tag.empty()) return 1;
        std::set<int> rows;
        const char * opt = std::getenv("IRONMULE_LT_ROWS");
        std::istringstream input(opt ? opt : "224 240 264 416 448 960 1056 1600 1664 2048 4096 6400 6656 8192");
        int n;
        while (input >> n) {
            if (n < 64 || n > kMaximumRows || rows.size() >= 48) return 2;
            rows.insert(n);
        }
        if (!input.eof() || rows.empty()) return 2;
        Probe probe;
        if (!probe.init(*rows.rbegin())) return 3;
        std::map<Shape, uint64_t> output;
        int wins = 0;
        for (int width : rows) for (const auto & p : kShapes) {
            Shape s{p[0], width, p[1]};
            if (!probe.tune(s, output[s])) return 4;
            wins += output[s] != 0;
        }
        std::ofstream out(path);
        out << tag << ' ' << output.size() << '\n';
        for (const auto & pair : output)
            out << pair.first.m << ' ' << pair.first.n << ' ' << pair.first.k << ' ' << pair.second << '\n';
        out.close();
        fprintf(stdout, "Selected %d of %zu shapes.\n", wins, output.size());
        fflush(stdout);
        return out ? 0 : 5;
    } catch (...) {
        return 6;
    }
}
