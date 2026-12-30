// Graph-free lab observer. No writes to model, routing or activation buffers.
// The two pages live only inside the private diagnostic worker.
#include <cstdint>

struct im250_view {
    uint32_t * page;
    const unsigned char * weights;
    const unsigned char * gate;
    const unsigned char * packed;
    const unsigned char * input;
    const unsigned char * output;
    int layer, row, rank;
};

static constexpr int im250_lanes = 4096;
static constexpr int im250_header = 24;
static constexpr int im250_q4 = im250_header + 2048 + 512 + 16*36 + 2*147456 + im250_lanes;
static constexpr int im250_q5 = im250_header + 512 + 2048 + 4*36 + 180224 + im250_lanes;
static constexpr int im250_words = im250_q4 + im250_q5;

#ifdef __CUDACC__
#define IM250_INLINE __device__ __forceinline__
#else
#define IM250_INLINE inline
#endif

IM250_INLINE uint32_t im250_word(const unsigned char * source, int index) {
    // Character access preserves FP32 bits and does not assume aliasing or alignment.
    const unsigned char * p = source + 4*index;
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

IM250_INLINE void im250_gather(int tid, int step, int slot, int n, int pitch,
        const uint32_t * key, const int32_t * picks, const int32_t * dst,
        const int32_t * source, const im250_view & v) {
    if (!v.page || slot/2 != v.layer || unsigned(slot) >= 8 ||
        unsigned(tid) >= im250_lanes || step != im250_lanes ||
        n < 2 || n > 256 || pitch != 256 || unsigned(v.row) >= unsigned(n) ||
        unsigned(v.rank) >= 8 || !key || !picks || !dst || !source ||
        !v.weights || !v.input || !v.output || !v.packed) return;
    const int route = 8*v.row + v.rank;
    const int expert = picks[pitch*v.row + v.rank];
    const bool down = (slot & 1) != 0;
    // Q4 inverse maps route to compact. Same-stream Q5 must agree with that
    // slot in both forward arrays. Never dereference a stale or invalid index.
    const uint32_t c = down ? v.page[8] : uint32_t(source[route]);
    if (unsigned(expert) >= 256 || c >= unsigned(8*n) || dst[c] != route ||
        (down ? (source[c] != route || v.page[7] != unsigned(expert) || v.gate)
              : !v.gate)) return;
    const int in = down ? 512 : 2048;
    const int out = down ? 2048 : 512;
    const int blocks = in/128;
    const int slab = down ? 180224 : 147456;
    const int count = down ? im250_q5 : im250_q4;
    uint32_t * page = v.page + (down ? im250_q4 : 0);
    if (!tid) {
        const uint32_t meta[16] = {0x494D00FAu, 1, unsigned(slot), unsigned(n),
            unsigned(v.layer), unsigned(v.row), unsigned(v.rank), unsigned(expert),
            c, unsigned(in), unsigned(out), unsigned(blocks), unsigned(count),
            unsigned(slab), 8, unsigned(route)};
        for (int i=0; i<16; ++i) page[i] = meta[i];
        for (int i=0; i<8; ++i) page[16+i] = key[i];
    }
    uint32_t * cut = page + im250_header;
    if (tid < in) cut[tid] = im250_word(v.input, (down ? route : v.row)*in + tid);
    if (tid < out) cut[in+tid] = im250_word(v.output, route*out + tid);
    cut += in+out;
    // DS4 uses K-major blocks of 144 bytes, compact row second.
    if (tid < blocks*36) cut[tid] = im250_word(v.packed, (tid/36*(8*n)+int(c))*36 + tid%36);
    cut += blocks*36;
    for (int i=tid; i<slab; i+=step) {
        cut[i] = im250_word(v.weights, expert*slab+i);
        if (!down) cut[slab+i] = im250_word(v.gate, expert*slab+i);
    }
    // Completion is independent of the operand bits, including the 0xff fill.
    page[count-im250_lanes+tid] = 0x5A000000u | (uint32_t(slot)<<16) | uint32_t(tid);
}
#undef IM250_INLINE
