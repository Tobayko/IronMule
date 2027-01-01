// Scalar checker for the generated descriptor addresses. No CUDA execution.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

struct Divisor { int z; };
struct Tile {
    int expert, low, high, padding;
    auto operator<=>(const Tile &) const = default;
};
struct Checked {
    std::vector<Tile> table;
    explicit Checked(int size) : table(size, {-1, -1, -1, -1}) {}
    Tile &operator[](int i) {
        auto &slot = table.at(i);
        assert(slot.expert == -1);
        return slot;
    }
};
static int fastdiv(int n, Divisor d) { return n / d.z; }
constexpr int n_expert_used = 8;
using Counts = std::array<int, 256>;
static void original(Checked &tile_spec, Divisor tile_width, int expert,
                     int nex_prev, int n_dumped, int n_tokens) {
    using std::min;
    // STOCK_LOOP
}
static void adjacent(Checked &tile_spec, Divisor tile_width, int expert,
                     int nex_prev, int n_dumped, int n_tokens) {
    using std::min;
    (void)n_tokens;
    // ADJACENT_LOOP
}

static uint64_t checked = 0, tiles = 0, columns = 0, empty = 0;

static void verify(const Counts &counts, int width) {
    int sum = std::accumulate(counts.begin(), counts.end(), 0);
    int n = sum / n_expert_used;
    assert(2 <= n && n <= 512 && sum == n * n_expert_used);
    assert(*std::max_element(counts.begin(), counts.end()) <= n);
    int slots = (sum + width - 1) / width + 256;
    Checked stock(slots), next(slots);
    int pos = 0;
    for (int e = 0; e < 256; ++e) {
        assert(counts[e] >= 0);
        original(stock, {width}, e, pos, counts[e], n);
        adjacent(next, {width}, e, pos, counts[e], n);
        pos += counts[e];
    }
    auto &a = stock.table;
    auto &b = next.table;
    // Equality covers every tile boundary and each empty tail, not only
    // the set of occupied columns. No arithmetic within a block can move.
    std::sort(a.begin(), a.end());
    assert(a == b);
    int prior = 0;
    std::vector<int> owners;
    for (int e = 0; e < 256; ++e) {
        owners.insert(owners.end(), counts[e], e);
    }
    int start = 0;
    for (auto tile: b) {
        assert(tile.expert >= prior && tile.expert < 256 && !tile.padding);
        prior = tile.expert;
        assert(tile.low == start && tile.high >= tile.low && tile.high <= sum);
        assert(tile.high - tile.low <= width);
        for (int i = start; i < tile.high; ++i) {
            assert(owners.at(i) == tile.expert);
        }
        empty += tile.low == tile.high;
        start = tile.high;
    }
    assert(start == sum);
    ++checked;
    tiles += slots;
    columns += sum;
}

int main() {
    // All supported row counts. Use both widths even across the specialization
    // boundary. Generate valid top-eight assignments including concentrated
    // experts, many empty tails and partial last seams.
    std::mt19937 gen(912086);
    for (int n = 2; n <= 512; ++n) {
        for (int mode = 0; mode < 6; ++mode) {
            Counts counts{};
            for (int i = 0; i < n; ++i) {
                unsigned start = mode == 0 ? 248 : mode == 1 ? i * 8 : mode == 2 ? i : gen();
                unsigned step = mode <= 2 ? 1 : gen() | 1;
                for (int j = 0; j < 8; ++j) {
                    ++counts[(start + step * j) & 255];
                }
            }
            for (int width: {8, 16}) verify(counts, width);
        }
    }
    // Real histograms and independently reconstructed feasible witnesses.
    int width;
    while (std::scanf("%d", &width) == 1) {
        assert(width == 8 || width == 16);
        Counts counts{};
        for (auto &x: counts) {
            assert(std::scanf("%d", &x) == 1 && x >= 0 && x <= 512);
        }
        verify(counts, width);
    }
    assert(std::feof(stdin));
    std::printf("%llu %llu %llu %llu\n", (unsigned long long)checked, (unsigned long long)tiles,
                (unsigned long long)columns, (unsigned long long)empty);
}
