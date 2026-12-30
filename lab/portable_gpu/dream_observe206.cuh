// Lab only. One mirror store by the same lane that publishes the winning ID.
#include <cstdint>
#ifdef GGML_CUDA_USE_GRAPHS
#error "The producer and both consumers require graph-free execution"
#endif

struct im206_note {
    uint32_t * out;
    uint32_t key[8];
    int layer, n, width, outputs;
};

#ifdef __CUDACC__
__device__ __forceinline__
#else
inline
#endif
void im206_emit(const im206_note & note, int row, int k, int expert) {
    if (!note.out) return;
    if (row == 0 && k == 0) {
        note.out[0] = 0x494D00CEU;
        note.out[1] = note.layer;
        note.out[2] = note.n;
        note.out[3] = note.width;
        note.out[4] = note.outputs;
        note.out[5] = 256;
        note.out[6] = 8;
        note.out[7] = 16 + 8*note.n;
        for (int j = 0; j < 8; ++j) note.out[8+j] = note.key[j];
    }
    note.out[16 + 8*row + k] = (expert < 0 || expert >= 256) ? 0xffffffffU :
        (0x54000000U | (uint32_t(note.layer) << 20) | (uint32_t(row) << 11)
                     | (uint32_t(k) << 8) | uint32_t(expert));
}

// The final selection is pruned. It closes the full chain without
// creating another full slot or permitting a second prompt.
struct im206_order {
    int seen = 0;
    int outputs = 0;
    const void * ranks = nullptr;
    bool produce(int count, int rows, int n, const void * ids) {
        if (seen >= 40 || count != 2*seen || !ids ||
            rows != (seen == 39 ? outputs : n)) return false;
        ranks = ids;
        ++seen;
        return true;
    }
    bool consumes(int count, const void * ids) const {
        return count >= 0 && count < 78 && seen == 1 + count/2 &&
               ranks && ranks == ids;
    }
};
