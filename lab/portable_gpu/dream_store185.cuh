// Diagnostic-only writeback. One counter per dense destination plus an overflow
// counter. The discard cell is thread-private, including for duplicate stores.
struct im185_sink {
    float *cells;
    unsigned *counts;
    int offset, size;
    float discard;

    __device__ float &operator[](int index) {
        const bool valid = index >= 0 && index < size - offset;
        const int address = valid ? offset + index : size;
#ifdef IM185_HOST
        unsigned seen = counts[address]++;
#else
        unsigned seen = atomicAdd(counts + address, 1u);
#endif
        return valid && !seen ? cells[address] : discard;
    }
};

// A negative gate must be the exact partner of this positive up tag.
// This deliberately tests operand ownership without evaluating SwiGLU.
static __device__ float im185_pair(ggml_glu_op, float gate, float up, float) {
    return gate == -(up + 2.0f) ? up : -1.0f;
}

// INSERT_WRITEBACK

template<int J, bool fused>
static __device__ void im185_lane(int jt, int it, int nt, const int *ids,
                                  int valid, int size, float *cells, unsigned *counts,
                                  int fault) {
    constexpr int stride = fused ? 512 : 2048;
    constexpr int rows = fused ? 64 : 128;
    constexpr int slots = J / 2;
    const int lane = threadIdx.y * 32 + threadIdx.x;
    const int start = ((it * nt + jt) * 256 + lane) * slots + 1;
    float sums[slots];
    for (int k = 0; k < slots; ++k) {
        int reg = k;
        if (fault == 4) {
            if (fused && (k & 2)) reg ^= 1;
            if (!fused) reg ^= 2;
        }
        if (fault == 5) reg &= 3;
        sums[k] = float(start + reg) * ((fused && (k & 2)) ? -1.0f : 1.0f);
    }
    im185_sink sink{cells, counts, it * rows, size, 0.0f};
    im185_write<fused ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K, J, false, GGML_PREC_Q8, fused>(
        sums, ids, sink, nullptr, stride, stride - it * rows - 1, valid,
        GGML_GLU_OP_SWIGLU, 0.0f, nullptr, nullptr);
}

#ifndef IM185_HOST
// This isolated synthetic probe has no service hook. Supply verified table
// records, J-1 padded ids, poisoned cells and zeroed counts of length size+1.
template<int J, bool fused>
static __device__ void im185_probe(const int *table, const int *dst_ids,
                                   float *cells, unsigned *counts) {
    constexpr int n = J == 8 ? 110 : 298;
    constexpr int nt = 256 + (8 * n + J - 1) / J;
    constexpr int size = 8 * n * (fused ? 512 : 2048);
    if (blockDim.x != 32 || blockDim.y != 8 || blockDim.z != 1 ||
        gridDim.x != (fused ? nt : 16 * nt) || gridDim.y != (fused ? 8 : 1) || gridDim.z != 1) {
        atomicAdd(counts + size, 1u);
        return;
    }
    const int jt = blockIdx.x % nt;
    const int it = fused ? blockIdx.y : blockIdx.x / nt;
    const int low = table[4 * jt + 1], high = table[4 * jt + 2];
    if (low < 0 || high < low || high > 8 * n || high - low > J) {
        atomicAdd(counts + size, 1u);
        return;
    }
    if (low == high) return;
    __shared__ int ids[J];
    if (!threadIdx.y && threadIdx.x < J) {
        const int id = dst_ids[low + threadIdx.x];
        ids[threadIdx.x] = id >= 0 && id < 8 * n ? id : 8 * n;
    }
    __syncthreads();
    im185_lane<J, fused>(jt, it, nt, ids, high - low, size, cells, counts, 0);
}
#endif
