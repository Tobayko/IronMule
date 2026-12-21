// Link once against the pinned ABI. Each process uses exactly one frozen image.
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <sys/stat.h>
#include <vector>

static void require(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "Invalid MMVQ library, inputs, grid, counters or outputs\n");
        std::exit(2);
    }
}

static void emit(const void * p, size_t bytes) {
    require(std::fwrite(p, 1, bytes, stdout) == bytes);
}

static void mapped(const void * symbol, const std::string & expected) {
    Dl_info info{};
    struct stat a{}, b{};
    require(dladdr(symbol, &info) && info.dli_fname && !stat(info.dli_fname, &a) &&
            !stat(expected.c_str(), &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino);
}

constexpr int experts = 11, slots = 8, id_stride = 11, guard = 256;
using counter_fn = int (*)(unsigned long long *);
using stripe_fn = int (*)(int);
static counter_fn counter;
static stripe_fn stripe;
using counts = std::array<unsigned long long, 9>;

static counts read_counts() {
    counts result{};
    if (counter) require(counter(result.data()) == 1);
    return result;
}

static ggml_tensor tensor(ggml_type type, int k, int rows, int channels, void * p) {
    ggml_tensor t{};
    t.type = type;
    t.data = p;
    t.ne[0] = k; t.ne[1] = rows; t.ne[2] = channels; t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, k);
    t.nb[2] = t.nb[1] * rows;
    t.nb[3] = t.nb[2] * channels;
    return t;
}

// Integer codes with distinct weights per expert, row, K block and projection.
// Consecutive 32-element groups alternate between low and high packed values.
template<class T>
static std::vector<T> make_weights(int k, int rows, int salt) {
    const int stride = k/256;
    // One extra readable row for the last unpaired stock block.
    std::vector<T> weights(((experts+1)*rows+1)*stride);
    for (int i=0; i<int(weights.size()); ++i) {
        T & b = weights[i];
        const int row = i/stride%rows, expert = i/(stride*rows), block = i%stride;
        const unsigned n = (row*19 + expert*37 + block*53 + salt*11 + row*block*3 + expert*row*5);
        const int a = (n ^ (n>>4)) & 63, h = (n*7 + 5 + (n>>3)) & 63;
        if constexpr (std::is_same_v<T,block_q6_K>) {
            b.d = __float2half(1.f/128);
            std::memset(b.scales, 1, sizeof b.scales);
            std::memset(b.ql, (a&15)*17, sizeof b.ql);
            std::memset(b.qh, (a>>4)*85, sizeof b.qh);
        } else {
            constexpr bool five = std::is_same_v<T,block_q5_K>;
            b.dm = __floats2half2_rn(1.f/128, five ? 2.f/128 : 1.f/128);
            for (int j=0; j<4; ++j) {
                b.scales[j] = 1;
                b.scales[j+4] = 8;
                b.scales[j+8] = 129;
            }
            std::memset(b.qs, (a&15) | ((h&15)<<4), sizeof b.qs);
            if constexpr (five) std::memset(b.qh, ((a>>4)&1)*85 + ((h>>4)&1)*170, sizeof b.qh);
        }
    }
    return weights;
}

struct buffers {
    std::vector<ggml_backend_buffer_t> storage;
    void * allocate(size_t bytes, const void * data = nullptr) {
        auto b = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(0), bytes);
        require(b != nullptr);
        storage.push_back(b);
        void * p = ggml_backend_buffer_get_base(b);
        if (data) CUDA_CHECK(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice));
        return p;
    }
    template<class T> T * upload(const std::vector<T> & v) {
        return static_cast<T *>(allocate(v.size()*sizeof(T), v.data()));
    }
    ~buffers() { for (auto b : storage) ggml_backend_buffer_free(b); }
};

template<class T>
static void run(ggml_backend_cuda_context * ctx, ggml_type type, int k, int rows,
                int cols, int channels, bool fused, bool bias, bool shared) {
    require(ggml_type_size(type) == sizeof(T) && get_mmvq_mmid_max_batch(type, 860) == 8);
    auto x = make_weights<T>(k,rows,1), g = make_weights<T>(k,rows,2);
    std::vector<int> ids(cols*id_stride,-1);
    std::vector<float> y(cols*channels*k), bx(experts*rows), bg(experts*rows);
    for (int i=0; i<experts*rows; ++i) {
        bx[i] = (i%13-6)/64.f;
        bg[i] = (i%11-5)/64.f;
    }
    for (int t=0; t<cols; ++t) {
        for (int s=0; s<slots; ++s) ids[t*id_stride+s] = (t*3+s*5+1)%experts;
        for (int c=0; c<channels; ++c) {
            for (int j=0; j<k; ++j) {
                const int group = j/32;
                // Force the exact Q8_1 scale 1/256 in every group.
                int q = j%32 == 0 ? 127 : j%32 == 1 ? -127 :
                        ((group*7 + t*13 + c*3 + group*t + group*c*2)%17)-8;
                y[(t*channels+c)*k+j] = q/256.f;
            }
        }
    }
    const int main_n=cols*slots*rows, total=main_n+(shared ? cols*rows : 0);
    std::vector<float> result(total);
    uint32_t frame[11] = {uint32_t(type), uint32_t(rows), uint32_t(cols),
                         uint32_t(stripe ? stripe(cols) : 0)};
    if (!ctx) {
        // Use the frozen GGML scalar dequantizers. The independent Python
        // oracle computes the same outputs directly from signed integer codes.
        auto unpack = ggml_get_type_traits(type)->to_float;
        require(unpack != nullptr);
        std::vector<float> a(k), b(k);
        for (int t=0; t<cols; ++t) for (int s=0; s<slots+shared; ++s) {
            const int e = s==slots ? experts : ids[t*id_stride+s];
            const int dest = s==slots ? main_n+t*rows : (t*slots+s)*rows;
            const float * values = &y[(t*channels+s%channels)*k];
            for (int r=0; r<rows; ++r) {
                const int p = e*rows+r;
                unpack(&x[p*(k/256)], a.data(), k);
                if (fused) unpack(&g[p*(k/256)], b.data(), k);
                float u=bias ? bx[p] : 0, v=bias ? bg[p] : 0;
                for (int j=0; j<k; ++j) {
                    u += a[j]*values[j];
                    if (fused) v += b[j]*values[j];
                }
                result[dest+r] = fused ? u*(v/(1.f+std::exp(-v))) : u;
            }
        }
    } else {
        buffers mem;
        auto up = tensor(type,k,rows,experts,mem.upload(x));
        up.buffer = mem.storage.back();
        auto gate = tensor(type,k,rows,experts,mem.upload(g));
        auto other = tensor(type,k,rows,1,static_cast<T *>(up.data)+experts*rows*(k/256));
        auto other_g = tensor(type,k,rows,1,static_cast<T *>(gate.data)+experts*rows*(k/256));
        auto rhs = tensor(GGML_TYPE_F32,k,channels,cols,mem.upload(y));
        auto map = tensor(GGML_TYPE_I32,id_stride,cols,1,mem.upload(ids));
        map.ne[0] = slots;
        auto xb = tensor(GGML_TYPE_F32,rows,experts,1,mem.upload(bx));
        auto gb = tensor(GGML_TYPE_F32,rows,experts,1,mem.upload(bg));
        // Separate guarded destinations so the shared expert cannot overwrite
        // the ordinary slot array, even at an uneven row boundary.
        const int n = total + 3*guard;
        auto base = static_cast<float *>(mem.allocate(n*sizeof(float)));
        auto dst = tensor(GGML_TYPE_F32,rows,slots,cols,base+guard);
        auto side = tensor(GGML_TYPE_F32,rows,cols,1,base+main_n+2*guard);
        ggml_cuda_mm_fusion_args_host f{};
        f.gate = &gate;
        f.glu_op = GGML_GLU_OP_SWIGLU;
        if (bias) { f.x_bias = &xb; f.gate_bias = &gb; }
        if (shared) { f.shared_up = &other; f.shared_gate = &other_g; f.shared_dst = &side; }
        auto stream = ctx->stream();
        auto invoke = [&] { ggml_cuda_mul_mat_vec_q(*ctx,&up,&rhs,&map,&dst,fused ? &f : nullptr); };
        auto clear = [&] { CUDA_CHECK(cudaMemsetAsync(base,255,n*sizeof(float),stream)); };
        auto read = [&] {
            std::vector<uint32_t> bytes(n);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(bytes.data(),base,n*sizeof(float),cudaMemcpyDeviceToHost));
            for (int p : {0, main_n+guard, total+2*guard}) {
                for (int j=0; j<guard; ++j) require(bytes[p+j]==0xffffffffu);
            }
            std::vector<float> values(total);
            std::memcpy(values.data(),bytes.data()+guard,main_n*sizeof(float));
            if (shared) std::memcpy(values.data()+main_n,bytes.data()+main_n+2*guard,cols*rows*sizeof(float));
            for (auto value : values) require(std::isfinite(value));
            return values;
        };
        // Synchronous H2D copies from pageable vectors may still be staged.
        // The GGML stream is nonblocking, so fence the uploads explicitly.
        CUDA_CHECK(cudaDeviceSynchronize());
        auto before = read_counts();
        clear();
        invoke();
        result = read();
        auto direct = read_counts();
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        invoke();
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        auto capture = read_counts();
        size_t count = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph,nullptr,&count));
        require(count == 2);
        cudaGraphNode_t nodes[2];
        CUDA_CHECK(cudaGraphGetNodes(graph,nodes,&count));
        cudaGraphNode_t mmvq=nullptr, quantize=nullptr;
        for (auto node : nodes) {
            cudaKernelNodeParams params{};
            CUDA_CHECK(cudaGraphKernelNodeGetParams(node,&params));
            if (params.blockDim.x==32 && params.blockDim.y==unsigned(cols) && params.blockDim.z==1) {
                mmvq=node;
                frame[4]=params.gridDim.x; frame[5]=params.gridDim.y; frame[6]=params.gridDim.z;
            } else {
                quantize=node;
            }
        }
        require(mmvq && quantize);
        size_t deps=0;
        CUDA_CHECK(cudaGraphNodeGetDependencies(mmvq,nullptr,&deps));
        require(deps==1);
        cudaGraphNode_t producer=nullptr;
        CUDA_CHECK(cudaGraphNodeGetDependencies(mmvq,&producer,&deps));
        require(deps==1 && producer==quantize);
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        clear();
        CUDA_CHECK(cudaGraphLaunch(exec,stream));
        auto replay=read();
        require(!std::memcmp(result.data(),replay.data(),total*sizeof(float)));
        auto first = read_counts();
        // A reused pool buffer can already contain the direct call's Q8_1
        // values. Rotate activations AND routing in place, keeping graph
        // addresses fixed. Every output must follow its original token.
        std::rotate(y.begin(),y.begin()+channels*k,y.end());
        std::rotate(ids.begin(),ids.begin()+id_stride,ids.end());
        CUDA_CHECK(cudaMemcpyAsync(rhs.data,y.data(),y.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
        CUDA_CHECK(cudaMemcpyAsync(map.data,ids.data(),ids.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
        clear();
        CUDA_CHECK(cudaGraphLaunch(exec,stream));
        auto rotated=read();
        for (int t=0; t<cols; ++t) {
            const int source=(t+1)%cols;
            require(!std::memcmp(&rotated[t*slots*rows],&result[source*slots*rows],slots*rows*sizeof(float)));
            if (shared) require(!std::memcmp(&rotated[main_n+t*rows],&result[main_n+source*rows],rows*sizeof(float)));
        }
        require(std::memcmp(result.data(),rotated.data(),total*sizeof(float))!=0);
        auto end = read_counts();
        for (int i=0; i<9; ++i) {
            const int delta = counter && i==cols && frame[6]>1;
            require(direct[i]==before[i]+delta && capture[i]==direct[i] &&
                    first[i]==direct[i]+delta && end[i]==first[i]+delta);
        }
        frame[7]=direct[cols]-before[cols]; frame[8]=capture[cols]-direct[cols];
        frame[9]=first[cols]-capture[cols]; frame[10]=end[cols]-first[cols];
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    emit(frame,sizeof(frame));
    emit(result.data(),total*sizeof(float));
}

int main(int argc, char ** argv) {
    require(argc==3);
    std::string mode(argv[1]), root(argv[2]);
    require(mode=="--host" || mode=="--device");
    mapped((void *) ggml_cuda_mul_mat_vec_q,root+"/libggml-cuda.so");
    mapped((void *) ggml_get_type_traits,root+"/libggml-base.so");
    counter = reinterpret_cast<counter_fn>(dlsym(RTLD_DEFAULT,"ironmule_striped_calls"));
    stripe = reinterpret_cast<stripe_fn>(dlsym(RTLD_DEFAULT,"ironmule_width_stripe"));
    require(bool(counter)==bool(stripe));
    if (counter) {
        mapped((void *)counter,root+"/libggml-cuda.so");
        mapped((void *)stripe,root+"/libggml-cuda.so");
    }
    ggml_backend_cuda_context * ctx = nullptr;
    if (mode=="--device") {
        int n;
        CUDA_CHECK(cudaGetDeviceCount(&n));
        require(n==1);
        ggml_cuda_set_device(0);
        require(ggml_cuda_info().devices[0].cc==860);
        ctx = new ggml_backend_cuda_context(0);
        require(read_counts()==counts{});
    }
    for (int c : {2,3,4,8}) {
        run<block_q4_K>(ctx,GGML_TYPE_Q4_K,2048,512,c,1,true,false,false);
        run<block_q5_K>(ctx,GGML_TYPE_Q5_K,512,2048,c,8,false,false,false);
        run<block_q6_K>(ctx,GGML_TYPE_Q6_K,512,65,c,8,true,true,false);
        run<block_q4_K>(ctx,GGML_TYPE_Q4_K,256,65,c,1,true,false,true);
        run<block_q5_K>(ctx,GGML_TYPE_Q5_K,512,16,c,8,false,false,false);
    }
    delete ctx;
    return std::fflush(stdout)!=0;
}
