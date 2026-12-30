// Host-only numerical check for tagged MoE projection dispatch.
// Compile the reference and the synthesized program into *separate* sandboxes.
// Neither sees the other's input layout, output file or IEEE-754 witnesses.
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Byte = unsigned char;
using Word = std::uint32_t;
using Buffer = std::vector<Byte>;
constexpr int Bank = 256 * 512 * 8 * 144;
constexpr std::array Sizes = {52,52,52,52,110,110,110,110,2,7,17,43,65,101,171,256};
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

static void need(bool ok) {
    if (!ok) std::exit(41);
}

template<class T>
static T load(const void *b) {
    T x;
    std::memcpy(&x, b, sizeof(T));
    return x;
}

static Buffer take(FILE *f, int n) {
    need(f && n > 0 && n <= Bank);
    Buffer b(n);
    need(std::fread(b.data(), b.size(), 1, f) == 1);
    return b;
}

static void finish(FILE *f) {
    need(std::getc(f) == EOF && std::feof(f) && !std::ferror(f));
    need(!std::fclose(f));
}

static Buffer bank(const char *path) {
    FILE *f = std::fopen(path, "rb");
    Buffer bytes = take(f, Bank);
    finish(f);
    return bytes;
}

static inline float fp16(const Byte *p) {
    return _cvtsh_ss(load<unsigned short>(p));
}

static inline float rounded(float x) {
    return _cvtsh_ss(_cvtss_sh(x, 0));
}

#if INDEPENDENT
// No tiles, permutation, tags, DS4 strides, or vector lanes from the treatment.
// Direct integer dot. Each byte product pair fits in int16 even before widening.
static int dot(const Byte *block, int group, const Byte *y) {
    __m256i w = load<__m256i>(block + 16 + (group / 2) * 32);
    if (group & 1) w = _mm256_srli_epi16(w, 4);
    w = _mm256_and_si256(w, _mm256_set1_epi8(15));
    const auto pairs = _mm256_maddubs_epi16(w, load<__m256i>(y));
    const auto four = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(four), _mm256_extracti128_si256(four, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xb1)));
}

static std::vector<float> compute(
    int n, FILE *in, const Buffer& ranks, const Byte *const weights[2]) {
    const auto x = take(in, n * 64 * 36);
    const int size = n * 8 * 512 * 2;
    std::vector<float> out(2 * size);
    for (int slot = 0; slot < n * 8; ++slot) {
        for (int row = 0; row < 512; ++row) {
            for (int k = 0; k < 2; ++k) {
                float fused = 0.f, split = 0.f;
                const auto base = weights[k] + (512 * ranks[slot] + row) * 8 * 144;
                for (int g = 0; g < 64; ++g) {
                    const auto p = base + (g / 8) * 144;
                    const auto y = x.data() + ((slot / 8) * 64 + g) * 36;
                    const int j = g & 3;
                    int d = p[4+j] & 63, m = p[8+j] & 63;
                    if (g & 4) {
                        d = (p[12+j] & 15) + 16 * (p[4+j] >> 6);
                        m = (p[12+j] >> 4) + 16 * (p[8+j] >> 6);
                    }
                    const float scale = rounded(fp16(p) * d) * fp16(y);
                    const float bias = rounded(-fp16(p+2) * m) * fp16(y+2);
                    const float z = float(dot(p, g % 8, y+4));
                    fused = std::fma(z, scale, fused) + bias;
                    split += z * scale;
                    split += bias;
                }
                need(std::isfinite(fused) && std::isfinite(split));
                const int offset = (slot * 512 + row) * 2 + k;
                out[offset] = fused;
                out[size + offset] = split;
            }
        }
    }
    return out;
}
#else
// The dot products run across columns. All inactive lanes are initialized.
// Each activation is transposed once per tile for reuse across the assigned
// output rows and both banks. There is no horizontal reduction in this path.
template<int W> struct alignas(64) Columns {
    Word bytes[64][8][W]{};
    float scales[64][W]{};
    float sums[64][W]{};
};

template<int W> struct Lane;
/* SYNTHESIZED_LANES */

struct Panel {
    int cols;
    const Byte *const *weights;
    const Buffer& ranks;
    Buffer y, dst;
    std::vector<float> out;
    std::vector<Byte> writes;

    int slot(int c) const {
        const int j = load<std::int32_t>(dst.data() + 4*c);
        need(j >= 0 && j < cols);
        return j;
    }

    template<int W> void tile(int e, int first, int live, int half) {
        need(first >= 0 && live >= 1 && live <= W && first + live <= cols);
        Columns<W> x;
        std::array<int, W> index;
        for (int lane = 0; lane < live; ++lane) {
            index[lane] = slot(first + lane);
            need(ranks[index[lane]] == e);
            for (int group = 0; group < 64; ++group) {
                const auto p = y.data() + 144 * ((group / 4) * cols + first + lane);
                const auto q = p + 4 * (group % 4);
                x.scales[group][lane] = fp16(q);
                x.sums[group][lane] = fp16(q+2);
                for (int j = 0; j < 8; ++j)
                    x.bytes[group][j][lane] = load<Word>(p + 16 + 32*(group%4) + 4*j);
            }
        }
        for (int row = 0; row < 512; ++row) {
            if (half != -1 && (row / 32) % 2 != half) continue;
            const int base = (e * 512 + row) * 1152;
            for (int bank_id = 0; bank_id < 2; ++bank_id) {
                alignas(64) float f[W];
                Lane<W>::project(weights[bank_id] + base, x, f);
                for (int c = 0; c < live; ++c) {
                    const int pos = 2 * (index[c] * 512 + row) + bank_id;
                    need(!writes[pos] && std::isfinite(f[c]));
                    writes[pos] = 1;
                    out[pos] = f[c];
                }
            }
        }
    }

    void route(const Byte *p) {
        const int e = load<std::int32_t>(p);
        const int lo = load<std::int32_t>(p+4), hi = load<std::int32_t>(p+8);
        const Word tag = load<Word>(p+12);
        need(e >= 0 && e <= 255 && lo >= 0 && lo <= hi && hi <= cols && hi-lo <= 8);
        const int code = (tag >> 8) & 31;
        need(!tag || ((tag & 255) == Word(e) && (tag>>13) + (tag&8191) == 8191 && code <= 16));
        if (hi == lo) {
            need(code == 0);
        } else if (!code && tag && hi - lo <= 4) {
            tile<4>(e, lo, hi-lo, -1);
        } else if (!code) {
            tile<8>(e, lo, hi-lo, -1);
        } else if (code <= 8) {
            need(hi-lo == 8);
            tile<16>(e, lo, 8+code, 0);
        } else {
            need(hi-lo == code-8);
            tile<16>(e, lo-8, code, 1);
        }
    }
};

static std::vector<float> compute(
    int n, FILE *in, const Buffer& ranks, const Byte *const weights[2]) {
    const int cols = 8 * n, size = cols * 512 * 2;
    Panel panel{cols, weights, ranks, take(in, cols*2304 + 8*144), take(in, cols*4 + 32),
                std::vector<float>(size), std::vector<Byte>(size)};
    const auto specs = take(in, (n + 256) * 16);
    for (int i = 0; i < n+256; ++i) panel.route(specs.data() + i*16);
    need(std::all_of(panel.writes.begin(), panel.writes.end(), [](Byte w) {return w == 1;}));
    return std::move(panel.out);
}
#endif

int main() {
    const auto gate = bank("/gate"), up = bank("/up");
    const Byte *weights[2] = {gate.data(), up.data()};
    FILE *in = std::fopen("/input", "rb");
    FILE *out = std::fopen("/out/f32", "wb");
    need(in && out && _MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST);
    for (int n : Sizes) {
        const auto ranks = take(in, n * 8);
        const auto v = compute(n, in, ranks, weights);
        need(std::fwrite(v.data(), sizeof(float), v.size(), out) == v.size());
    }
    finish(in);
    need(!std::fclose(out));
}
