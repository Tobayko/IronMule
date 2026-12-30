// CPU audit only. Substitute the pinned scalar loop, never a candidate.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {
constexpr int n_tokens = 298;
constexpr int n_expert_used = 8;
constexpr int total = n_tokens * n_expert_used;
using Counts = std::array<uint16_t, 256>;
struct Tile { int expert, col_low, col_high, padding; };
struct Divisor { int z; };
int fastdiv(int n, Divisor d) { return n / d.z; }

void assign(Tile *tile_spec, Divisor tile_width, int expert, int nex_prev, int n_dumped) {
    using std::min;
    // PINNED_MAPPER
}

template<int J>
void verify(const Counts &counts, const std::array<int, total> &reference) {
    constexpr int seams = total / J;
    static_assert(total % J == 0);
    std::array<Tile, seams + 256> table;
    table.fill({-1,-1,-1,-1});
    int prefix = 0;
    for (int e = 0; e < 256; ++e) {
        assign(table.data(), {J}, e, prefix, counts[e]);
        prefix += counts[e];
    }
    std::array<bool, total> seen{};
    std::array<int16_t, seams + 256> labels;
    uint32_t live = 0;
    for (int i = 0; i < seams + 256; ++i) {
        const auto [e, lo, hi, pad] = table[i];
        assert(e >= 0 && e < 256 && pad == 0);
        assert(0 <= lo && lo <= hi && hi <= total && hi - lo <= J);
        if (i < seams) {
            assert(lo <= i * J && i * J < hi);
        } else {
            assert(i == seams + e && hi <= ((lo + J - 1) / J) * J);
        }
        labels[i] = lo == hi ? -1 : e;
        live += lo != hi;
        for (int slot = lo; slot < hi; ++slot) {
            assert(!seen[slot] && reference[slot] == e);
            seen[slot] = true;
        }
    }
    assert(std::all_of(seen.begin(), seen.end(), [](bool x){return x;}));
    uint32_t words_per_call = 0;
    for (int half = 0; half < 2; ++half)
        for (int l0 = 0; l0 < J * 36; l0 += 256)
            for (int lane = 0; lane < 256; ++lane)
                ++words_per_call;
    const uint32_t calls = live * 8 * 8;
    const uint32_t work[] = {live * J, calls, calls * words_per_call};
    assert(fwrite(labels.data(), sizeof(int16_t), labels.size(), stdout) == labels.size());
    assert(fwrite(work, sizeof(uint32_t), 3, stdout) == 3);
}
} // namespace

int main() {
    static_assert(std::endian::native == std::endian::little);
    FILE *f = fopen("/schedule", "rb");
    assert(f);
    for (int i = 0; i < 702; ++i) {
        Counts counts;
        assert(fread(counts.data(), sizeof(uint16_t), counts.size(), f) == counts.size());
        std::array<int, total> slots;
        int offset = 0;
        for (int e = 0; e < 256; ++e) {
            assert(counts[e] <= n_tokens && offset + counts[e] <= total);
            for (int j = 0; j < counts[e]; ++j) slots[offset++] = e;
        }
        assert(offset == total);
        for (int j = n_tokens; j < total; ++j) assert(slots[j] > slots[j - n_tokens]);
        verify<16>(counts, slots);
        verify<8>(counts, slots);
    }
    assert(fgetc(f) == EOF && feof(f) && !ferror(f));
    assert(fclose(f) == 0);
    assert(fflush(stdout) == 0 && !ferror(stdout));
}
