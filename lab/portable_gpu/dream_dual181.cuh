// Graph-free lab instrumentation. A slot identifies one specific projection.
#include <cstdint>
#include <cstdio>
#include <cstring>

struct im181_ticket {
    uint32_t key[8];
    int n, width, pitch, channels, sis1, input_ld, output_ld;
};

#ifdef __CUDACC__
#define IM181_DEVICE __device__ __forceinline__
#else
#define IM181_DEVICE inline
#endif

IM181_DEVICE void im181_pack(
        int tid, int step, int ordinal, im181_ticket t, const int32_t * picks,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * dst,
        const int32_t * source, uint32_t * out) {
    const int size = 8*t.n;
    const int nt = 256 + (size+t.width-1)/t.width;
    if (tid == 0) {
        out[0] = 0x494d00b5U;
        out[1] = ordinal;
        out[2] = t.n;
        out[3] = t.width;
        out[4] = t.pitch;
        out[5] = nt;
        out[6] = size;
        out[7] = 20 + 4*nt + 3*size;
        for (int j = 0; j < 8; ++j) out[8+j] = t.key[j];
        out[16] = t.channels;
        out[17] = t.sis1;
        out[18] = t.input_ld;
        out[19] = t.output_ld;
    }
    out += 20;
    for (int i = tid; i < nt; i += step) {
        out[4*i]   = tiles[i].expert;
        out[4*i+1] = tiles[i].col_low;
        out[4*i+2] = tiles[i].col_high;
        out[4*i+3] = tiles[i].padding;
    }
    out += 4*nt;
    for (int i = tid; i < size; i += step) {
        out[i]        = dst[i];
        out[size+i]   = source[i];
        out[2*size+i] = picks[(i/8)*t.pitch+i%8];
    }
}
#undef IM181_DEVICE

#ifdef __CUDACC__
#ifdef GGML_CUDA_USE_GRAPHS
#error "im181 requires a separate graph-free diagnostic image"
#endif
#include <mutex>

template<int Slot>
__global__ void im181_snapshot(im181_ticket ticket, const int32_t * picks,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * dst,
        const int32_t * source, uint32_t * output) {
    im181_pack(blockIdx.x*blockDim.x+threadIdx.x, gridDim.x*blockDim.x,
               Slot, ticket, picks, tiles, dst, source, output);
}

namespace {
struct im181_state {
    uint32_t * buffer = nullptr;
    im181_ticket ticket{};
    int count = 0;
    int words = 0;
    bool bad = false;
    cudaStream_t stream = nullptr;
    const void * ids = nullptr;
    const void * activation = nullptr;
};
std::mutex im181_lock;
im181_state im181;

template<int Slot>
void im181_submit(int target, im181_ticket t, const int32_t * picks,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * dst,
        const int32_t * source, uint32_t * output, cudaStream_t stream) {
    if (target == Slot) {
        im181_snapshot<Slot><<<32, 128, 0, stream>>>(t, picks, tiles, dst, source, output);
    } else if constexpr (Slot > 0) {
        im181_submit<Slot-1>(target,t,picks,tiles,dst,source,output,stream);
    }
}
}

extern "C" __attribute__((visibility("default")))
int ironmule181_begin(int n, int width, const void * key) {
    std::lock_guard<std::mutex> guard(im181_lock);
    if (im181.buffer) { im181.bad = true; return 0; }
    if (!key || n < 1 || n > 298 || (width != 8 && width != 16)) return 0;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != 0) return 0;
    im181 = {};
    im181.ticket.n = n;
    im181.ticket.width = width;
    std::memcpy(im181.ticket.key,key,32);
    im181.words = 20 + 4*(256 + (8*n+width-1)/width) + 24*n;
    const size_t bytes = 78*im181.words*sizeof(uint32_t);
    if (cudaMalloc((void **)&im181.buffer,bytes) != cudaSuccess) return 0;
    if (cudaMemset(im181.buffer,0xff,bytes) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(im181.buffer);
        im181 = {};
        return 0;
    }
    return 1;
}

extern "C" __attribute__((visibility("default")))
int ironmule181_end(void * output, int words) {
    std::lock_guard<std::mutex> guard(im181_lock);
    if (!im181.buffer) return 0;
    bool ok = cudaDeviceSynchronize() == cudaSuccess && !im181.bad &&
              im181.count == 78 && output && words == 78*im181.words;
    if (ok) ok = cudaMemcpy(output,im181.buffer,words*sizeof(uint32_t),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
    const bool freed = cudaFree(im181.buffer) == cudaSuccess;
    im181 = {};
    return ok && freed;
}
#endif
