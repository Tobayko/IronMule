// Differential checker for the private mapper and both live widths. The
// generator inserts the pinned scalar writer and the actual grid functions.
// UPSTREAM
// GRID

// Keep the conditional test visible to both the device and this checker.
static int arithmetic(int live) {
    assert(live >= 1 && live <= 16);
    return /* NARROW */ ? 8 : 16;
}

static uint64_t assignments = 0, columns = 0, active8 = 0, active16 = 0;
static uint64_t work8 = 0, work16 = 0, wide = 0, changed = 0;
static void check(const Counts &counts) {
    const int m = std::accumulate(counts.begin(), counts.end(), 0);
    const int n = m / 8;
    assert(2 <= n && n <= 512 && m == 8 * n);
    const int base = n <= 256 ? 8 : 16;
    const bool fold = im_fold_rows(n, base);
    assert(fold == (9 <= n && n <= 256));
    assert(!im_fold_rows(n, 16) && !im_fold_rows(n, 32));
    const int selected = im_grid_width(fold, base);
    assert(selected == (fold ? 16 : base));

    // oracle[x] identifies the expert at ordered activation x. ids[x] is
    // a nonidentity scatter to the original destination (a permutation).
    std::vector<int> oracle, ids;
    for (int e = 0; e < 256; ++e) {
        assert(counts[e] >= 0 && counts[e] <= n);
        oracle.insert(oracle.end(), counts[e], e);
    }
    for (int k = 0; k < m; ++k) ids.push_back((m + 3 - k) % m);
    std::array<std::vector<std::pair<int,int>>,2> outputs;
    int grids[2] = {}, blocks[2] = {}, padded[2] = {};
    for (int arm = 0; arm < 2; ++arm) {
        const int j = arm ? selected : base;
        grids[arm] = im_grid_columns(m, j, 256);
        assert(grids[arm] == 256 + (m - 1) / j + 1);
        Checked target(grids[arm]);
        int pos = 0;
        for (int e = 0; e < 256; ++e) {
            original(target, {j}, e, pos, counts[e], n);
            pos += counts[e];
        }
        auto &out = outputs[arm];
        out.assign(m, {-1, -1});
        for (auto tile: target.table) {
            assert(0 <= tile.expert && tile.expert < 256 && !tile.padding);
            assert(tile.low >= 0 && tile.high >= tile.low && tile.high <= m);
            const int live = tile.high - tile.low;
            if (!live) continue;
            const int lanes = fold && arm ? arithmetic(live) : j;
            assert(live <= lanes && lanes <= j);
            assert(!fold || !arm || lanes == ((live + 7) / 8) * 8);
            ++blocks[arm];
            padded[arm] += lanes;
            for (int l = 0; l < live; ++l) {
                const int src = tile.low + l;
                assert(tile.expert == oracle.at(src));
                // Two 128-value Q8 blocks per K step, nine int4 per block.
                const uint64_t last = 9ull * (15ull * m + src) + 8;
                assert(last < 16ull * m * 9);
                auto &dest = out.at(ids.at(src));
                assert(dest.first == -1);
                dest = {tile.expert, src};
            }
        }
        assert(std::all_of(out.begin(), out.end(), [](auto x) { return x.first >= 0; }));
    }
    assert(outputs[0] == outputs[1]);
    assert(grids[1] <= grids[0] && blocks[1] <= blocks[0] && padded[0] == padded[1]);
    if (!fold) assert(grids[0] == grids[1] && blocks[0] == blocks[1]);
    changed += blocks[1] < blocks[0];
    columns += m;
    active8 += blocks[0];
    active16 += blocks[1];
    work8 += padded[0];
    work16 += padded[1];
    wide += blocks[1] * selected;
    ++assignments;
}

int main() {
    // All lengths, including the last odd shape, eight hot experts, highly
    // skewed ranks, cyclic and dispersed assignments. No prompt material.
    std::mt19937 gen(781921);
    for (int n = 2; n <= 512; ++n) {
        for (int mode = 0; mode < 6; ++mode) {
            Counts counts{};
            for (int i = 0; i < n; ++i) {
                unsigned start = mode == 0 ? 248 : mode == 1 ? i * 8 : mode == 2 ? i : gen();
                unsigned step = mode <= 2 ? 1 : gen() | 1;
                for (int r = 0; r < 8; ++r) {
                    const int expert = mode == 3 && r < 4 ? r :
                        mode == 3 ? 4 + ((start + r) % 252) : (start + step * r) & 255;
                    ++counts[expert];
                }
            }
            check(counts);
        }
    }
    int first;
    while (std::scanf("%d", &first) == 1) {
        Counts counts{};
        counts[0] = first;
        for (int i = 1; i < 256; ++i) assert(std::scanf("%d", &counts[i]) == 1);
        check(counts);
    }
    assert(std::feof(stdin));
    for (auto x: {assignments, columns, active8, active16, work8, work16, wide}) {
        std::printf("%llu ", (unsigned long long)x);
    }
    std::printf("%llu\n", (unsigned long long)changed);
}
