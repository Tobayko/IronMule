// CPU-only diagnostic. Neither runtime model code nor a device kernel.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

using Picks = std::vector<unsigned char>;
using Index = std::vector<int>;
using Tile = std::array<int, 4>;
using Table = std::vector<Tile>;
static_assert(sizeof(int) == 4 && sizeof(Tile) == 16);
struct Map {
    Table table;
    Index dst, inverse;
};
static void check(bool valid) {
    if (!valid) std::abort();
}
static int read32() {
    int value;
    check(std::fread(&value, sizeof value, 1, stdin) == 1);
    return value;
}
static void emit(const auto& array) {
    check(std::fwrite(array.data(), sizeof(array[0]), array.size(), stdout) == array.size());
}
static bool valid(const Picks& p) {
    std::array<int, 256> seen{};
    for (int i = 0; i < int(p.size()); ++i) {
        const int row = 1 + i/8;
        if (seen[p[i]] == row) return false;
        seen[p[i]] = row;
    }
    return true;
}

// Count endpoints, fill stable ranks backwards and derive each seam
// by looking up its owner. No descriptors or permutations from the driver.
static Map rebuild(const Picks& p, int j) {
    const int size = int(p.size()), seams = (size+j-1)/j;
    check(valid(p));
    std::array<int, 257> ends{};
    for (int e : p) ++ends[e+1];
    for (int e = 0; e < 256; ++e) ends[e+1] += ends[e];
    auto cursor = ends;
    Map m{Table(256+seams), Index(size), Index(size)};
    for (int i = size; i-- > 0;) {
        const int pos = --cursor[p[i]+1];
        m.dst.at(pos) = i;
        m.inverse.at(i) = pos;
    }
    for (int e = 0; e < 256; ++e)
        m.table[seams+e] = {e, ends[e], ends[e+1], 0};
    for (int t = 0; t < seams; ++t) {
        const int e = p[m.dst.at(t*j)];
        const int begin = ends[e]+(t*j-ends[e])/j*j;
        const int end = std::min(begin+j, ends[e+1]);
        check(m.table[seams+e][1] == begin);
        m.table[t] = {e, begin, end, 0};
        m.table[seams+e][1] = end;
    }
    return m;
}

// Only for transfers between disjoint adjacent experts with unchanged
// stable destination order. Validate every condition before any write.
static int patch(const Picks& a, const Picks& b, int j, Map& m, Index& touched) {
    std::array<int, 256> change{};
    const int size = int(a.size()), seams = (size+j-1)/j;
    if (b.size() != a.size() || !valid(b)) return -1;
    for (int i = 0; i < size; ++i) {
        if (a[i] == b[i]) continue;
        if (std::abs(a[i]-b[i]) != 1 || change[a[i]] || change[b[i]]) return -1;
        change[a[i]] = -1;
        change[b[i]] = 1;
    }
    for (int i = 1; i < size; ++i) {
        const int u = m.dst[i-1], v = m.dst[i];
        if (b[u] > b[v] || (b[u] == b[v] && u >= v)) return -2;
    }
    auto write = [&](int slot, Tile tile) {
        touched.push_back(slot);
        m.table.at(slot) = tile;
    };
    for (int e = 0; e < 255; ++e) {
        if (!change[e]) continue;
        check(change[e]+change[e+1] == 0);
        int start = e == 0 ? 0 : m.table[seams+e-1][2];
        for (int k : {e,e+1}) {
            const int stop = m.table[seams+k][2]+(k == e ? change[e] : 0);
            while (start < stop) {
                const int t = (start+j-1)/j;
                const int end = std::min(start+j, stop);
                if (t*j >= end) break;
                write(t, {k, start, end, 0});
                start = end;
            }
            write(seams+k, {k, start, stop, 0});
            start = stop;
        }
        ++e;
    }
    return int(touched.size());
}

int main() {
    if (!std::freopen("/vectors", "rb", stdin)) return 1;
    const int samples = read32();
    check(samples > 0 && samples <= 64);
    for (int sample = 0; sample < samples; ++sample) {
        const int n = read32(), j = read32();
        check(n >= 26 && n <= 298 && (j == 8 || j == 16));
        std::array<Picks,4> cells;
        std::array<Map,4> maps;
        for (int i = 0; i < 4; ++i) {
            cells[i].resize(8*n);
            check(std::fread(cells[i].data(), 1, 8*n, stdin) == size_t(8*n));
            maps[i] = rebuild(cells[i], j);
            emit(maps[i].table);
            emit(maps[i].dst);
            emit(maps[i].inverse);
        }
        Index writes;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                auto copy = maps[a];
                Index ids;
                const int count = patch(cells[a], cells[b], j, copy, ids);
                check(count >= 0 && (count == 0) == (a == b));
                check(copy.table == maps[b].table && copy.dst == maps[b].dst &&
                      copy.inverse == maps[b].inverse);
                writes.push_back(count);
                std::sort(ids.begin(), ids.end());
                writes.insert(writes.end(), ids.begin(), ids.end());
            }
            for (int fault = 0; fault < 3; ++fault) {
                auto copy = maps[a];
                auto bad = cells[a];
                if (fault == 0) bad[1] = bad[0];
                else if (fault == 1) std::swap(bad[0], bad[7]);
                else {
                    // Same histogram as a legal neighboring transfer,
                    // but move the first occurrence instead of the last.
                    const int first = maps[a].dst.front();
                    check(bad[first] == 0 && bad[maps[a].dst[1]] == 0);
                    ++bad[first];
                    check(valid(bad));
                }
                Index ids;
                const int rejected = patch(cells[a], bad, j, copy, ids);
                check(rejected == (fault == 2 ? -2 : -1) && ids.empty());
                check(copy.table == maps[a].table && copy.dst == maps[a].dst &&
                      copy.inverse == maps[a].inverse);
            }
        }
        emit(writes);
    }
    return std::fgetc(stdin) == EOF ? 0 : 2;
}
