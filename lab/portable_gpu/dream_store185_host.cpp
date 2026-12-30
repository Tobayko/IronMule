// Exercise the isolated diagnostic one thread at a time, never in the service.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "instrumented.h"

static_assert(sizeof(int) == 4 && sizeof(unsigned) == 4);
static void require(bool ok) {
    if (!ok) std::abort();
}
static std::vector<int> read_words(FILE *file, int n) {
    std::vector<int> words(n);
    require(std::fread(words.data(), sizeof(int), n, file) == size_t(n));
    return words;
}

template<int J, bool fused>
static void sweep(int index, int pair, int short_tile, const std::vector<int>& tables,
                  const std::vector<int>& ids, const std::vector<int>& owners) {
    constexpr int stride = fused ? 512 : 2048;
    constexpr int rows = fused ? 64 : 128;
    const int nt = int(tables.size()) / 4;
    const int size = int(owners.size()) / 2 * stride;
    require(pair >= 0 && pair < nt && short_tile >= 0 && short_tile < nt);
    for (int fault = 0; fault <= 6; ++fault) {
        if (fault == 5 && J == 8) continue;
        constexpr int guard = 32;
        std::vector<float> memory(size + 2 * guard, -2.0f);
        std::vector<unsigned> seen(size + 1);
        float *cells = memory.data() + guard;
        for (int jt = 0; jt < nt; ++jt) {
            const int low = tables.at(jt * 4 + 1), high = tables.at(jt * 4 + 2);
            require(low >= 0 && low <= high && high <= size / stride && high - low <= J);
            if (low == high) continue;
            int local[J];
            for (int j = 0; j < J; ++j) {
                local[j] = ids.at(low + j);
                require(local[j] >= 0 && local[j] <= size / stride);
            }
            int valid = high - low;
            if (pair == jt) {
                require(valid >= 2);
                if (fault == 1) std::swap(local[0], local[valid - 1]);
                if (fault == 2) local[1] = local[0];
                if (fault == 6) local[0] = size / stride;
            }
            if (short_tile == jt && fault == 3) {
                require(valid < J && high < size / stride);
                ++valid;
            }
            for (int it = 0; it < stride / rows; ++it)
                for (threadIdx.y = 0; threadIdx.y < 8; ++threadIdx.y)
                    for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x)
                        im185_lane<J, fused>(jt, it, nt, local, valid, size, cells, seen.data(), fault);
        }
        for (int i = 0; i < guard; ++i)
            require(memory.at(i) == -2.0f && memory.at(size + guard + i) == -2.0f);
        unsigned writes = seen.back(), holes = 0, repeated = 0, wrong = 0;
        // Walk dense destinations in memory order. Invert the owner independent
        // of the store loop, using the rank occurrences from the original picks.
        for (int address = 0; address < size; ++address) {
            const unsigned count = seen[address];
            writes += count;
            if (!count) {
                require(cells[address] == -2.0f);
                ++holes;
                continue;
            }
            repeated += count - 1;
            const int slot = address / stride, i = address % stride;
            const int jt = owners[slot * 2], col = owners[slot * 2 + 1];
            require(jt >= 0 && jt < nt && col >= 0 && col < J);
            const int warp = (i % rows) / (fused ? 8 : 16);
            const int lane = 4 * (i % 8) + (col % 8) / 2;
            const int reg = (col / 8) * 4 + (fused ? 0 : (i / 8 % 2) * 2) + col % 2;
            const int block = (i / rows) * nt + jt;
            const int tag = 1 + (block * 256 + warp * 32 + lane) * (J / 2) + reg;
            require(tag < (1 << 24));
            wrong += cells[address] != float(tag);
        }
        const unsigned report[] = {unsigned(index), !fused, unsigned(fault), unsigned(size),
                                   writes, holes, repeated, seen.back(), wrong};
        require(std::fwrite(report, sizeof(unsigned), 9, stdout) == 9);
    }
}

int main() {
    FILE *file = std::fopen("/vectors", "rb");
    require(file && read_words(file, 1)[0] == 14);
    for (int index = 0; index < 14; ++index) {
        auto meta = read_words(file, 5);
        const int n = meta[0], width = meta[1], nt = meta[2];
        require(index < 12 ? (width == 8 && n == 880) : (width == 16 && n == 2384));
        require(nt == 256 + (n + width - 1) / width);
        auto tables = read_words(file, 4 * nt);
        auto ids = read_words(file, n);
        ids.resize(n + width - 1, n);
        auto owners = read_words(file, 2 * n);
        if (width == 8) {
            sweep<8, true>(index, meta[3], meta[4], tables, ids, owners);
            sweep<8, false>(index, meta[3], meta[4], tables, ids, owners);
        } else {
            sweep<16, true>(index, meta[3], meta[4], tables, ids, owners);
            sweep<16, false>(index, meta[3], meta[4], tables, ids, owners);
        }
    }
    require(std::fgetc(file) == EOF && std::feof(file) && !std::ferror(file));
    require(!std::fclose(file) && !std::fflush(stdout));
}
