// Diagnostic-only insertion into a private, graph-free mmq.cu translation unit.
// Every route packet belongs to one launch. Nothing here changes the MMQ.
#include <cstdint>
#include <cstdio>
#include <cstring>

struct im125_ticket {
    uint32_t key[8];
    int n, width, stride;
};

#ifdef __CUDACC__
#define IM125_DEVICE __device__ __forceinline__
#else
#define IM125_DEVICE inline
#endif

// Also exercised with a separate bounded C++20 scalar driver on the CPU.
IM125_DEVICE void im125_pack(
        int tid, int step, int ordinal, im125_ticket t, const int32_t * picks,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * dst,
        const int32_t * inverse, uint32_t * out) {
    const int size = 8*t.n;
    const int nt = 256 + (size+t.width-1)/t.width;
    if (tid == 0) {
        out[0] = 0x494d007dU;
        out[1] = ordinal;
        out[2] = t.n;
        out[3] = t.width;
        out[4] = t.stride;
        out[5] = nt;
        out[6] = size;
        out[7] = 16 + 4*nt + 3*size;
        for (int j = 0; j < 8; ++j) out[8+j] = t.key[j];
    }
    out += 16;
    for (int i = tid; i < nt; i += step) {
        out[4*i]   = tiles[i].expert;
        out[4*i+1] = tiles[i].col_low;
        out[4*i+2] = tiles[i].col_high;
        out[4*i+3] = tiles[i].padding;
    }
    out += 4*nt;
    for (int i = tid; i < size; i += step) {
        out[i]        = dst[i];
        out[size+i]   = inverse[i];
        out[2*size+i] = picks[(i/8)*t.stride+i%8];
    }
}
#undef IM125_DEVICE

#ifdef __CUDACC__
#ifdef GGML_CUDA_USE_GRAPHS
#error "im125 requires a fresh, graph-free diagnostic backend"
#endif
#include <mutex>

// Template specialization makes the ordinal visible in the CUPTI symbol.
// Launch geometry stays the same for all 39 slots.
template<int Slot>
__global__ void im125_snapshot(im125_ticket ticket, const int32_t * picks,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * dst,
        const int32_t * inverse, uint32_t * output) {
    im125_pack(blockIdx.x*blockDim.x+threadIdx.x, gridDim.x*blockDim.x,
               Slot, ticket, picks, tiles, dst, inverse, output);
}

namespace {
struct im125_state {
    uint32_t * buffer = nullptr;
    im125_ticket ticket{};
    int count = 0;
    int words = 0;
    bool bad = false;
    cudaStream_t stream = nullptr;
};
std::mutex im125_lock;
im125_state im125;

template<int Slot>
void im125_submit(int target, im125_ticket t, const int32_t * picks,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * dst,
        const int32_t * inverse, uint32_t * output, cudaStream_t stream) {
    if (target == Slot) {
        im125_snapshot<Slot><<<32, 128, 0, stream>>>(t, picks, tiles, dst, inverse, output);
    } else if constexpr (Slot > 0) {
        im125_submit<Slot-1>(target,t,picks,tiles,dst,inverse,output,stream);
    }
}
}

extern "C" __attribute__((visibility("default")))
int ironmule125_begin(int n, int width, const void * key) {
    std::lock_guard<std::mutex> guard(im125_lock);
    if (im125.buffer || !key || n < 1 || n > 298 || (width != 8 && width != 16)) return 0;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != 0) return 0;
    im125 = {};
    im125.ticket.n = n;
    im125.ticket.width = width;
    std::memcpy(im125.ticket.key,key,32);
    im125.words = 16 + 4*(256 + (8*n+width-1)/width) + 24*n;
    const size_t bytes = 39*im125.words*sizeof(uint32_t);
    if (cudaMalloc((void **)&im125.buffer,bytes) != cudaSuccess) return 0;
    if (cudaMemset(im125.buffer,0xff,bytes) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(im125.buffer);
        im125 = {};
        return 0;
    }
    return 1;
}

extern "C" __attribute__((visibility("default")))
int ironmule125_end(void * output, int words) {
    std::lock_guard<std::mutex> guard(im125_lock);
    if (!im125.buffer) return 0;
    bool ok = cudaDeviceSynchronize() == cudaSuccess && !im125.bad &&
              im125.count == 39 && output && words == 39*im125.words;
    if (ok) ok = cudaMemcpy(output,im125.buffer,words*sizeof(uint32_t),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
    const bool freed = cudaFree(im125.buffer) == cudaSuccess;
    im125 = {};
    return ok && freed;
}
#endif
