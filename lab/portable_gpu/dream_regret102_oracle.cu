// Isolated Q5_K prefill oracle. This binary never changes the service.
// --host checks the synthetic data and closed-form integer reference.
// --device additionally requires a single physical RTX A6000 and real CUDA.
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include "ggml-cuda/mmq.cuh"

struct ggml_cuda_graph {};
struct ggml_cuda_stream_context {};
ggml_backend_cuda_context::ggml_backend_cuda_context(int d) : device(d) {}
ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;
struct NoAllocation : ggml_cuda_pool {
    void * alloc(size_t,size_t *) override { std::abort(); }
    void free(void *,size_t) override { std::abort(); }
};
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(
        ggml_backend_cuda_context &,int,int) { return std::make_unique<NoAllocation>(); }
static ggml_cuda_device_info info;
int ggml_cuda_get_device() { return 0; }
const ggml_cuda_device_info & ggml_cuda_info() { return info; }
void ggml_cuda_error(const char *,const char *,const char *,int,const char *) { std::abort(); }
extern "C" void ggml_abort(const char *,int,const char *,...) { std::abort(); }

using Spec = ggml_cuda_mm_id_tile_spec;
constexpr int rows = 2048, experts = 256;
enum Change { base, pad_y, pad_ids, rotate, reverse_ids, change_x, change_y, restore };
static_assert(sizeof(block_q5_K) == 176 && sizeof(block_q8_1_mmq) == 144);
static_assert(IM_DIRECT == 0 || IM_DIRECT == 1);

static void require(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "Q5 oracle failed at %d\n", line);
        std::exit(2);
    }
}
#define REQUIRE(c) require((c), __LINE__)
#define CHECK(call) REQUIRE((call) == cudaSuccess)
template<typename T> void read_exact(T * ptr, int count) {
    REQUIRE(std::fread(ptr, sizeof(T), count, stdin) == size_t(count));
}

struct Packet {
    int c, j, nt;
    std::vector<uint8_t> route;
    std::vector<int> dest;
    std::vector<Spec> table;
    Packet(int n) : c(n*8), j(n == 298 ? 16 : 8), nt(256 + c/j),
                     route(c), dest(c), table(nt) {
        int tag = 0;
        read_exact(&tag, 1);
        REQUIRE(tag == n);
        read_exact(route.data(), c);
        read_exact(dest.data(), c);
        read_exact(table.data(), nt);
        std::vector<int> seen(c), covered(c);
        for (int i = 0; i < c; ++i) {
            for (int k = i-i%8; k < i; ++k) REQUIRE(route[k] != route[i]);
            int d = dest[i];
            REQUIRE(0 <= d && d < c && !seen[d]++);
            if (i) {
                int prev = dest[i-1];
                REQUIRE(route[prev] < route[d] || (route[prev] == route[d] && prev < d));
            }
        }
        int empty = 0, partial = 0;
        for (int t = 0; t < nt; ++t) {
            const auto v = table[t];
            int lo = v.col_low, hi = v.col_high;
            REQUIRE(0 <= lo && lo <= hi && hi <= c && hi-lo <= j && !v.padding);
            if (t < c/j) REQUIRE(lo <= j*t && j*t < hi);
            else REQUIRE(v.expert == t-c/j && hi-lo < j);
            empty += lo == hi;
            partial += hi > lo && hi-lo < j;
            for (int i = lo; i < hi; ++i) {
                REQUIRE(route[dest[i]] == v.expert && !covered[i]++);
            }
        }
        for (int count : covered) REQUIRE(count == 1);
        REQUIRE(empty && partial);
    }
};

// A tag for every output row, expert, original rank and K block. The eight
// groups exercise the fifth code bit and the split 6-bit scale/min fields.
using Weights = std::vector<block_q5_K>;
static void pack(Weights & x, bool change) {
    for (int e = 0; e < experts; ++e) for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < 2; ++b) {
            auto & w = x[(e*rows+r)*2+b];
            int q[8] = {r&31, (r>>5)&31, r>>10, e&31, e>>5, 0, 17, change ? 3 : 1};
            int s[8] = {1,1,1,1,1,1,17,1}, m[8] = {0,0,0,0,0,1,33,0};
            if (b) {
                for (int g = 0; g < 8; ++g) {
                    q[g] = (g == 0 || g == 4) ? 1 : 17;
                    s[g] = g == 0 ? 1 : g == 4 ? 32 : 0;
                    m[g] = 0;
                }
            }
            w.dm = __floats2half2_rn(b ? 512.f : 1.f, 1.f);
            int high = 0;
            for (int g = 0; g < 8; ++g) high |= (q[g] >> 4) << g;
            std::memset(w.qh, high, 32);
            for (int i = 0; i < 4; ++i) {
                w.scales[i]   = s[i] | ((s[i+4]>>4) << 6);
                w.scales[i+4] = m[i] | ((m[i+4]>>4) << 6);
                w.scales[i+8] = (s[i+4] & 15) | ((m[i+4] & 15) << 4);
                std::memset(w.qs+32*i, (q[2*i]&15) | ((q[2*i+1]&15)<<4), 32);
            }
        }
    }
}

struct Input {
    std::vector<block_q8_1_mmq> y;
    std::vector<int> ids;
    std::vector<Spec> specs;
    Input(const Packet & p, int change) : y(4*p.c), ids(p.dest), specs(p.table) {
        if (change == rotate) for (auto & v : specs) v.expert = (v.expert+1)%256;
        if (change == reverse_ids) for (auto & id : ids) id = p.c-1-id;
        ids.resize(p.c+p.j-1, change == pad_ids ? p.c+1 : p.c);
        for (int i = 0; i < p.c; ++i) {
            int d = p.dest[i];
            int sums[16] = {1,1,1,1,1,p.route[d],1,change == change_y ? 4 : 1,
                            d%32+1,0,0,0,d/32+1,0,0,0};
            int dy[16] = {1,32,1024,1,32,1,1,1,4,0,0,0,4,0,0,0};
            for (int g = 0; g < 16; ++g) {
                auto & a = y[(g/4)*p.c+i];
                a.ds4[g%4] = __floats2half2_rn(dy[g], dy[g]*sums[g]);
                auto * code = a.qs+32*(g%4);
                for (int l = 0; l < 32; ++l) {
                    code[l] = l < 3 ? (sums[g]+l)/3 : l == 3 ? 127 : l == 4 ? -127 : 0;
                }
            }
        }
    }
};

static int oracle(int r, int d, int expert, int change) {
    int delta = change == rotate ? (expert == 255 ? -255 : 1)
              : change == change_x ? 2 : change == change_y ? 3 : 0;
    return 2048*(d+33)+r+257+delta;
}

// Decode packed groups independently. All 32 X lanes per group are constant
// in these fixtures, so one verified scalar per group suffices for the dot.
struct Decoded { int col[16]; };
static void decode(const Weights & x, std::vector<Decoded> & out) {
    for (size_t i = 0; i < x.size(); ++i) {
        const auto & w = x[i];
        float2 dm = __half22float2(w.dm);
        for (int g = 0; g < 8; ++g) {
            auto t = w.scales;
            int s = g < 4 ? t[g]&63 : (t[g+4]&15) + 16*(t[g-4]>>6);
            int m = g < 4 ? t[g+4]&63 : (t[g+4]>>4) + 16*(t[g]>>6);
            int first = -1;
            for (int l = 0; l < 32; ++l) {
                int code = ((w.qs[32*(g/2)+l] >> (4*(g%2))) & 15)
                         + 16*((w.qh[l] >> g) & 1);
                if (!l) first = code;
                REQUIRE(first == code);
            }
            out[i/2].col[8*(i%2)+g] = int(dm.x*s*first - dm.y*m);
        }
    }
}
static uint64_t verify(const Packet & p, int change, const Input & in,
                       const std::vector<Decoded> & x, std::vector<int> & expected) {
    uint64_t sum = 0;
    std::fill(expected.begin(), expected.end(), 0);
    for (auto v : in.specs) for (int i = v.col_low; i < v.col_high; ++i) {
        int d = p.dest[i], dst = in.ids[i];
        REQUIRE(dst == (change == reverse_ids ? p.c-1-d : d));
        int factors[16];
        for (int g = 0; g < 16; ++g) {
            const auto & y = in.y[(g/4)*p.c+i];
            auto ds = __half22float2(y.ds4[g%4]);
            int total = 0;
            for (int l = 0; l < 32; ++l) total += y.qs[32*(g%4)+l];
            REQUIRE(ds.x*total == ds.y);
            factors[g] = int(ds.y);
        }
        for (int r = 0; r < rows; ++r) {
            int value = 0;
            for (int g = 0; g < 16; ++g) value += x[v.expert*rows+r].col[g]*factors[g];
            REQUIRE(value == oracle(r,d,p.route[d],change) && value > 0 && value < (1<<24));
            REQUIRE(expected[dst*rows+r] == 0);
            expected[dst*rows+r] = value;
            sum += value;
        }
    }
    return sum;
}

template<class T> struct Device {
    T * ptr = nullptr;
    size_t bytes;
    Device(size_t n, size_t pad = 0) : bytes(n*sizeof(T)+pad) {
        CHECK(cudaMalloc((void **)&ptr, bytes));
    }
    void put(const std::vector<T> & source, int fill = 0) {
        size_t used = source.size()*sizeof(T);
        REQUIRE(used <= bytes);
        CHECK(cudaMemcpy(ptr, source.data(), used, cudaMemcpyHostToDevice));
        if (used < bytes) CHECK(cudaMemset((char *)ptr+used, fill, bytes-used));
    }
    Device(const Device &) = delete;
    ~Device() { CHECK(cudaFree(ptr)); }
};

template<class T> void param(void ** args, int i, const T & value) {
    REQUIRE(args[i] && std::memcmp(args[i], &value, sizeof(value)) == 0);
}

template<int J> int graph_arm(cudaGraph_t graph, const mmq_args & a) {
    size_t count = 0;
    CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    REQUIRE(count == 1);
    cudaGraphNode_t node;
    CHECK(cudaGraphGetNodes(graph, &node, &count));
    cudaKernelNodeParams k = {};
    CHECK(cudaGraphKernelNodeGetParams(node, &k));
    void * stream = (void *)mul_mat_q<GGML_TYPE_Q5_K,J,false,GGML_PREC_Q8,false,false>;
    void * tiled = (void *)mul_mat_q<GGML_TYPE_Q5_K,J,false,GGML_PREC_Q8,false,true>;
    REQUIRE(stream != tiled && (k.func == stream || k.func == tiled));
    int direct = k.func == tiled;
    REQUIRE(direct == IM_DIRECT && k.kernelParams && !k.extra);
    REQUIRE(k.gridDim.x == a.ntj*(direct ? 1 : 16) && k.gridDim.y == (direct ? 16 : 1)
            && k.gridDim.z == 1 && k.blockDim.x == 32 && k.blockDim.y == 8
            && k.blockDim.z == 1 && k.sharedMemBytes == (J == 8 ? 40992 : 42048));
    auto v = k.kernelParams;
    param(v,0,a.x); param(v,2,a.y); param(v,3,a.ids_dst);
    param(v,4,a.tile_spec); param(v,5,a.dst);
    for (int i : {1,6,7,10,11}) param(v,i,(void *)nullptr);
    param(v,8,a.fusion.glu_op); param(v,9,a.fusion.glu_limit);
    param(v,12,init_fastdiv_values(2));
    param(v,13,rows); param(v,14,int(a.ncols_dst)); param(v,15,2);
    param(v,16,int(a.ncols_dst)); param(v,17,rows);
    for (int i : {18,19,23,24}) param(v,i,init_fastdiv_values(1));
    param(v,20,4096); param(v,21,1152); param(v,22,16384);
    param(v,25,1048576); param(v,26,int(a.ncols_dst*144));
    param(v,27,int(a.ncols_dst*rows)); param(v,28,init_fastdiv_values(a.ntj));
    return direct;
}

// Capture the actual guarded launcher in the same TU. Keep all addresses
// stable, repopulate one input at a time, and re-poison the output each time.
struct Execution {
    Device<block_q5_K> x;
    Device<block_q8_1_mmq> y;
    Device<int> ids;
    Device<Spec> table;
    Device<float> out;
    ggml_backend_cuda_context ctx{0};
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    int observed = -1;
    Execution(const Packet & p) : x(experts*rows*2), y(4*p.c,p.j == 8 ? 2048 : 3072),
            ids(p.c+p.j-1), table(p.nt), out((p.c+3)*rows) {
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    void check(const std::vector<int> & expected, bool untouched) {
        CHECK(cudaStreamSynchronize(stream));
        std::vector<float> actual(out.bytes/sizeof(float));
        CHECK(cudaMemcpy(actual.data(), out.ptr, out.bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < actual.size(); ++i) {
            if (untouched || i < rows || i >= expected.size()+rows) {
                unsigned bits;
                std::memcpy(&bits,&actual[i],4);
                REQUIRE(bits == 0xffffffffu);
            } else REQUIRE(expected[i-rows] > 0 && actual[i] == float(expected[i-rows]));
        }
    }
    void poison() {
        CHECK(cudaMemsetAsync(out.ptr, 255, out.bytes, stream));
        CHECK(cudaStreamSynchronize(stream));
    }
    void run(const Packet & p, int change, const Weights & weights,
             const Input & in, const std::vector<int> & expected) {
        x.put(weights);
        y.put(in.y, change == pad_y ? 0x55 : 0);
        ids.put(in.ids);
        table.put(in.specs);
        CHECK(cudaDeviceSynchronize());
        mmq_args a = {(const char *)x.ptr,GGML_TYPE_Q5_K,(const int *)y.ptr,
            ids.ptr,table.ptr,out.ptr+rows,nullptr,512,rows,p.c,2,p.c,rows,
            256,1,4096,1152,16384,1,1,1048576,p.c*144,p.c*rows,p.nt,p.j,{}};
        auto launch = [&]() {
            if (p.j == 8) launch_mul_mat_q<GGML_TYPE_Q5_K,8,false,GGML_PREC_Q8,false>(ctx,a,stream);
            else launch_mul_mat_q<GGML_TYPE_Q5_K,16,false,GGML_PREC_Q8,false>(ctx,a,stream);
            CHECK(cudaGetLastError());
        };
        poison();
        launch();
        check(expected, false);
        poison();
        if (change == base) {
            CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            launch();
            CHECK(cudaStreamEndCapture(stream,&graph));
            observed = p.j == 8 ? graph_arm<8>(graph,a) : graph_arm<16>(graph,a);
            CHECK(cudaGraphInstantiate(&exec,graph,0));
            check(expected, true);
        }
        CHECK(cudaGraphLaunch(exec,stream));
        check(expected, false);
    }
    ~Execution() {
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaStreamDestroy(stream));
    }
};

static void verify_device() {
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    REQUIRE(count == 1);
    CHECK(cudaSetDevice(0));
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    REQUIRE(!std::strcmp(d.name,"NVIDIA RTX A6000") && d.major == 8 && d.minor == 6
            && d.multiProcessorCount == 84 && d.warpSize == 32);
    info.device_count = info.physical_device_count = 1;
    auto & gpu = info.devices[0];
    gpu.cc = 860; gpu.nsm = d.multiProcessorCount; gpu.warp_size = d.warpSize;
    gpu.smpbo = d.sharedMemPerBlockOptin; gpu.smpb = d.sharedMemPerBlock;
}

int main(int argc, char ** argv) {
    REQUIRE(argc == 2);
    const bool device = !std::strcmp(argv[1],"--device");
    REQUIRE(device || !std::strcmp(argv[1],"--host"));
    if (device) verify_device();
    Weights weights(experts*rows*2);
    std::vector<Decoded> decoded(experts*rows);
    for (int n : {298,55,26}) {
        Packet p(n);
        std::vector<int> expected(p.c*rows);
        std::unique_ptr<Execution> gpu(device ? new Execution(p) : nullptr);
        for (int change = base; change <= restore; ++change) {
            if (change == base || change == change_x || change == change_y) {
                pack(weights,change == change_x);
                decode(weights,decoded);
            }
            Input input(p,change);
            uint64_t sum = verify(p,change,input,decoded,expected);
            if (device) {
                gpu->run(p,change,weights,input,expected);
                std::printf("device direct=%d n=%d j=%d case=%d checked_twice=%d sum=%llu\n",
                    gpu->observed,n,p.j,change,p.c*rows,(unsigned long long)sum);
            } else {
                int header[] = {n,change,p.c*rows,p.j};
                REQUIRE(std::fwrite(header,4,4,stdout) == 4);
                REQUIRE(std::fwrite(&sum,sizeof(sum),1,stdout) == 1);
            }
        }
    }
    REQUIRE(std::fgetc(stdin) == EOF && !std::ferror(stdin) && !std::fflush(stdout));
}
