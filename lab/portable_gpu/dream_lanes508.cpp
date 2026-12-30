// Domain-specific SM86 routing interpreter for V508. No execution of PTX.
// Every address is virtual. Private input and output buffers use fixed limits.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
using U = std::uint32_t;
using Q = std::uint64_t;
using I = std::int32_t;
constexpr U stop = 4096, full = ~U(0), pt = 87, width = 32;
constexpr Q base[] = {0x10fffffff0ULL, 0x20fffffff0ULL, 0x30fffffff0ULL, 0x40fffffff0ULL};
enum Op : U {
    Trap, Null, Exit, Jump, Mark, Join, Tid, Block, Copy, Pair, Wide, High, Mad, Add,
    Scale, Extract, Shift, Signed, ShiftLeft, Mask, Choose, Min, Compare, Vote, Sum,
    Count, Load, Store, Shared, Publish
};
enum Metric : U {
    Prefix, Tail, EnabledPrefix, EnabledTail, ActivePrefix, ActiveTail, IdLoad,
    PutInverse, PutDst, PutTable, ReadScratch, WriteScratch, Ballot, Reduction,
    CarryIn, CarryOut, Metrics
};
struct Image { char magic[4]; U size, last, tagged, count; };
struct Ins { U op, guard, count, a[6]; };
struct Site { U issued, enabled, lanes; };
static_assert(sizeof(Ins) == 36 && sizeof(Site) == 12 && sizeof(Image) == 20);
static_assert(std::endian::native == std::endian::little);
Image image;
Ins instructions[2256];
U literals[128], ordinal, current, expert;
bool probe;

[[noreturn]] void reject(const char * reason) {
    auto * f = probe ? stdout : stderr;
    std::fprintf(f, "rejected %s sample=%u expert=%u pc=%u\n", reason, ordinal, expert, current);
    std::fflush(f);
    std::_Exit(probe ? 0 : 92);
}
void check(bool valid, const char * reason) {
    if (!valid) [[unlikely]] reject(reason);
}
void read_exact(FILE * f, void * dst, size_t bytes) {
    check(f && std::fread(dst, 1, bytes, f) == bytes, "truncated");
}
void finish(FILE * f) {
    check(std::fgetc(f) == EOF && std::feof(f) && !std::ferror(f) && !std::fclose(f), "extra-data");
}
void emit(const void * src, size_t n) {
    check(std::fwrite(src, 1, n, stdout) == n, "output");
}
bool allowed(U i) {
    return i < 110 || (327 <= i && i <= 401) || (560 <= i && i <= 562) ||
        i == 1846 || i == 1847 || (2117 <= i && i <= image.last);
}
bool valid_pred(U x) {
    const U pred = x & ~2048u;
    return pred >= 80 && pred <= pt;
}
void layout() {
    auto * f = std::fopen("/obj", "rb");
    read_exact(f, &image, sizeof(image));
    const auto & h = image;
    check(!std::memcmp(h.magic, "IW08", 4) && h.tagged <= 1 &&
          h.size == (h.tagged ? 2256u : 2176u) && h.last == (h.tagged ? 2244u : 2163u) &&
          h.count == (h.tagged ? 34u : 24u), "layout");
    read_exact(f, literals, h.count * sizeof(U));
    read_exact(f, instructions, h.size * sizeof(Ins));
    finish(f);
    check(!literals[0], "zero");
    constexpr U arities[] = {0,0,0,2,2,1,1,1,2,2,4,4,4,4,4,4,3,3,3,5,4,3,5,2,2,2,4,4,4,4};
    static_assert(sizeof(arities) / sizeof(U) == Publish + 1);
    for (U i = 0; i < h.size; ++i) {
        const auto & z = instructions[i];
        if (!allowed(i)) {
            const Ins empty{};
            check(!std::memcmp(&z, &empty, sizeof(z)), "dead-range");
            continue;
        }
        check(z.op > Trap && z.op <= Publish && z.count == arities[z.op] && valid_pred(z.guard), "unknown-op");
        for (U j = z.count; j < 6; ++j) check(!z.a[j], "padding");
        if (z.op == Jump) check(z.a[0] < h.size && valid_pred(z.a[1]), "unbound-jump");
        if (z.op == Mark) check(z.a[0] < 2 && i < z.a[1] && z.a[1] <= h.last, "scope");
        if (z.op == Join) check(z.a[0] < 2, "join");
        if (z.op >= Load) {
            check(z.a[1] < 48 && (z.a[2] == 1 || z.a[2] == 4) && z.a[3] % 4 == 0 &&
                  z.a[3] <= 384, "offset");
            if (z.op <= Store) check(!(z.a[1] % 2) && z.a[2] == 1, "global-base");
        }
        if (z.op == Exit) check(i == 2118 || i == h.last, "early-exit");
    }
}

struct Panel {
    U n;
    std::uint8_t ids[2048];
    U inverse[2048], dst[2048], table[2048];
    Site sites[2256];
    U stats[256][Metrics];
    void load(FILE * f) {
        read_exact(f, &n, sizeof(n));
        check(n >= 2 && n <= 256, "count");
        read_exact(f, ids, n * 8);
        for (U i = 0; i < n; ++i) {
            bool found[256]{};
            for (U j = 0; j < 8; ++j) {
                const U e = ids[i * 8 + j];
                check(!found[e], "repeat");
                found[e] = true;
            }
        }
        std::fill_n(inverse, n * 8, full);
        std::fill_n(dst, n * 8, full);
        std::fill_n(table, 4 * (n + 256), full);
        std::memset(sites, 0, sizeof(sites));
        std::memset(stats, 0, sizeof(stats));
    }
    void dump() const {
        for (U i = 0; i < 8 * n; ++i)
            check(dst[i] < n * 8 && inverse[dst[i]] == i, "missing-id");
        for (U i = 0; i < 4 * (n + 256); ++i) check(table[i] != full, "missing-entry");
        emit(stats, sizeof(stats));
        for (U i = 0; i < image.size; ++i) if (allowed(i)) emit(&sites[i], sizeof(Site));
        emit(inverse, 8 * n * sizeof(U));
        emit(dst, 8 * n * sizeof(U));
        emit(table, 4 * (n + 256) * sizeof(U));
    }
} panel;

U logic(U x, U y, U z, U lut) {
    switch (lut) {
        case 0x30: return x & ~y;
        case 0x33: return ~y;
        case 0xc0: return x & y;
        case 0xf6: return x | (y ^ z);
        case 0xf8: return x | (y & z);
        case 0xfc: return x | y;
        default: reject("logic");
    }
}
U test(U x, U y, U combine, U mode) {
    bool answer;
    check(mode < 32 && combine <= 1, "compare");
    if (!(mode & 8)) { x ^= 0x80000000u; y ^= 0x80000000u; }
    switch (mode & 7) {
        case 0: answer = x == y; break;
        case 1: answer = x != y; break;
        case 2: answer = x >= y; break;
        case 3: answer = x > y; break;
        case 4: answer = x < y; break;
        default: reject("comparison");
    }
    return mode & 16 ? answer || combine : answer && combine;
}

struct Worker {
    U registers[88][width]{}, defined[88]{}, scratch[384]{};
    bool written[384]{}, consumed[384]{};
    U pc[width]{}, scopes[2]{}, masks[2]{}, * counts;
    explicit Worker(U * dst) : counts(dst) {}

    U parameter(U at) const {
        // Device metadata at 0x28 and 0x118 is not an application input.
        // Its register locations are never used as parameter addresses.
        switch (at) {
            case 12: return 256;
            case 40: case 280: case 284: return 0;
            case 352: case 360: case 368: case 376: return U(base[(at-352)/8]);
            case 356: case 364: case 372: case 380: return U(base[(at-356)/8] >> 32);
            case 384: return panel.n;
            case 392: case 396: case 416: return 1;
            case 400: return 3;
            case 404: case 408: return 8;
            case 420: return panel.n + 128;
            default: reject("parameter");
        }
    }
    U reg(U slot, U lane) const {
        check((slot < 48 || (slot >= 64 && slot < 87)) &&
              (defined[slot] & (1u << lane)), "undefined");
        return registers[slot][lane];
    }
    U value(U arg, U lane) const {
        const U slot = arg & 1023;
        check(arg < 3072, "modifier");
        U result;
        if (slot == pt) result = 1;
        else if (slot < 88) result = reg(slot, lane);
        else if (slot >= 128 && slot < 128 + image.count) result = literals[slot - 128];
        else if (slot >= 256 && slot <= 361) result = parameter(4 * (slot - 256));
        else reject("source");
        if (arg & 2048) { check(slot >= 80 && slot <= pt, "predicate"); return !result; }
        return arg & 1024 ? 0u - result : result;
    }
    Q pair(U arg, U lane) const {
        check(!(arg & 1) && (arg < 48 || (arg >= 64 && arg < 80) ||
              (arg >= 256 && arg < 361)), "wide-source");
        return Q(value(arg,lane)) | (Q(value(arg+1,lane)) << 32);
    }
    void put(U slot, U lane, U word) {
        check(slot < 48 || (slot >= 64 && slot < 80) ||
              (slot >= 80 && slot < pt && word <= 1), "destination");
        defined[slot] |= 1u << lane;
        registers[slot][lane] = word;
    }
    void wide(U slot, U lane, Q word) {
        check(slot < 80 && !(slot & 1), "wide-destination");
        put(slot,lane,U(word));
        put(slot+1,lane,U(word>>32));
    }
    void memory(U lane, const Ins & ins) {
        const U * a = ins.a;
        if (ins.op == Shared || ins.op == Publish) {
            const Q address = Q(value(a[1],lane)) * a[2] + a[3];
            check(!(address & 3) && address < 4ull * panel.n, "shared-address");
            const auto idx = unsigned(address / 4);
            if (ins.op == Publish) {
                check(!written[idx], "duplicate-shared");
                written[idx] = true;
                scratch[idx] = value(a[0],lane);
                ++counts[WriteScratch];
            } else {
                check(written[idx] && !consumed[idx], "unfilled-shared");
                consumed[idx] = true;
                put(a[0],lane,scratch[idx]);
                ++counts[ReadScratch];
            }
            return;
        }
        const Q address = pair(a[1],lane) + a[3];
        check(!(address & 3), "alignment");
        if (ins.op == Load) {
            check(address >= base[0] && address < base[0] + 32ull * panel.n, "id-address");
            put(a[0],lane,panel.ids[(address - base[0])/4]);
            ++counts[IdLoad];
            counts[CarryIn] += U(address) < U(base[0]);
            return;
        }
        const U bank = address >= base[3] ? 3 : address >= base[2] ? 2 : 1;
        const U size = bank == 3 ? 4 * (panel.n + 256) : 8 * panel.n;
        check(address >= base[bank] && address < base[bank] + 4ull * size, "store-address");
        U * data = bank == 3 ? panel.table : bank == 2 ? panel.dst : panel.inverse;
        const U idx = U((address - base[bank]) / 4);
        const U word = value(a[0],lane);
        check(data[idx] == full && word != full && (bank != 3 || lane == 0), "duplicate-store");
        data[idx] = word;
        ++counts[PutInverse + bank - 1];
        counts[CarryOut] += U(address) < U(base[bank]);
    }
    void scalar(U lane, const Ins & ins) {
        const U * a = ins.a;
        auto get = [&](U i) { return value(a[i],lane); };
        auto shift = [&](U i) { const U k = get(i); check(k < 32, "shift"); return k; };
        U v = 0;
        switch (ins.op) {
            case Exit:
                pc[lane] = stop;
                return;
            case Null: return;
            case Jump:
                if (get(1)) pc[lane] = a[0];
                return;
            case Tid: v = lane; break;
            case Block: v = expert; break;
            case Copy: v = get(1); break;
            case Pair: wide(a[0],lane,pair(a[1],lane)); return;
            case Wide: {
                const U x = get(1), y = get(2);
                check((x | y) < 0x80000000u, "outside-positive-range");
                wide(a[0],lane,Q(x)*y + pair(a[3],lane));
                return;
            }
            case High: {
                // In the physical IMAD.HI encoding the third input is
                // a register pair, not a scalar high-word addend.
                const Q addend = pair(a[3],lane);
                check(a[1] == a[3] + 1 && get(2) == 1 && U(addend) == 0,
                      "fastdiv-encoding");
                v = U((Q(get(1))*get(2) + addend) >> 32);
                check((v >> 3) == get(1) / 8, "quotient");
                break;
            }
            case Mad: v = get(1)*get(2) + get(3); break;
            case Add: v = get(1)+get(2)+get(3); break;
            case Scale: v = (get(1) << shift(3)) + get(2); break;
            case Extract: v = U((Q(get(1)) << shift(3)) >> 32) + get(2); break;
            case Shift: v = get(1) >> shift(2); break;
            case Signed: v = U(I(get(1)) >> shift(2)); break;
            case ShiftLeft: v = get(1) << shift(2); break;
            case Mask: v = logic(get(1),get(2),get(3),get(4)); break;
            case Choose: v = get(3) ? get(1) : get(2); break;
            case Min: v = U(std::min(I(get(1)),I(get(2)))); break;
            case Compare: v = test(get(1),get(2),get(3),a[4]); break;
            case Count: v = std::popcount(get(1)); break;
            case Load: case Store: case Shared: case Publish: memory(lane,ins); return;
            default: reject("unsupported");
        }
        put(a[0],lane,v);
    }
    void run() {
        U steps = 0;
        for (;;) {
            current = *std::min_element(pc, pc + width);
            if (current == stop) break;
            check(++steps <= 8192 && current < image.size && allowed(current), "escaped");
            const auto & ins = instructions[current];
            const unsigned tail = current > 2118;
            U executing = 0, enabled = 0;
            for (U t = 0; t < width; ++t) if (pc[t] == current) {
                executing |= 1u << t;
                if (value(ins.guard,t) && (ins.op != Jump || value(ins.a[1],t))) enabled |= 1u << t;
                ++pc[t];
            }
            if (tail) check(executing == 1, "leader");
            if (current == 2118) check(enabled == full - 1 && executing == full, "dispatch");
            if (current == image.last) check(enabled == 1, "last-lane");
            ++counts[Prefix+tail];
            counts[EnabledPrefix+tail] += enabled != 0;
            counts[ActivePrefix+tail] += std::popcount(enabled);
            auto & site = panel.sites[current];
            ++site.issued;
            site.enabled += enabled != 0;
            site.lanes += std::popcount(enabled);
            if (ins.op == Mark || ins.op == Join) {
                const U j = ins.a[0];
                check(enabled == executing, "guarded-scope");
                if (ins.op == Mark) {
                    check(!scopes[j] && !masks[j], "double-mark");
                    scopes[j] = ins.a[1];
                    masks[j] = enabled;
                } else {
                    check(scopes[j] == current + 1 && masks[j] == enabled, "partial-join");
                    scopes[j] = masks[j] = 0;
                }
            } else if (ins.op == Vote || ins.op == Sum) {
                check(enabled == full, "partial-collective");
                U result = 0;
                for (U t = 0; t < width; ++t) {
                    const U word = value(ins.a[1], t);
                    if (ins.op == Vote) {
                        check(word <= 1, "vote");
                        result |= word << t;
                    } else result += word;
                }
                for (U t = 0; t < width; ++t) put(ins.a[0],t,result);
                ++counts[ins.op == Vote ? Ballot : Reduction];
            } else {
                for (auto mask = enabled; mask; mask &= mask - 1)
                    scalar(std::countr_zero(mask),ins);
            }
        }
        check(!scopes[0] && !scopes[1] && counts[IdLoad] == 8 * panel.n &&
              counts[PutDst] == counts[PutInverse] && counts[PutDst] == counts[ReadScratch] &&
              counts[ReadScratch] == counts[WriteScratch] && counts[Ballot] == 4*((panel.n+15)/16) &&
              counts[Reduction] == 1 && counts[PutTable] >= 4 && !(counts[PutTable] % 4), "coverage");
        for (U i = 0; i < panel.n; ++i)
            check(consumed[i] == (i < counts[PutDst]), "noncontiguous-scratch");
    }
};
} // namespace

int main(int argc, char ** argv) {
    check(argc == 1 || (argc == 2 && !std::strcmp(argv[1],"probe")), "arguments");
    probe = argc == 2;
    layout();
    auto * f = std::fopen("/vectors","rb");
    U header[2];
    read_exact(f, header, sizeof(header));
    check(!std::memcmp(header,"IX08",4) && header[1] && header[1] <= 12, "panel");
    for (ordinal = 0; ordinal < header[1]; ++ordinal) {
        panel.load(f);
        for (expert = 0; expert < 256; ++expert) Worker(panel.stats[expert]).run();
        panel.dump();
    }
    finish(f);
    check(!std::fflush(stdout), "flush");
    return 0;
}
