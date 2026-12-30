// The controller appends this harness to the signed VNNI projection source.
// Only the two half-owner descriptors change. All other calls go through
// the previous route, including the no-pair alias of the new policy.
#include <atomic>
#include <ctime>
#include <openssl/sha.h>
#include <sched.h>

using Tick = std::uint64_t;
struct Tally {
    Word narrow, wide, halves, whole;
};

static Tick now(clockid_t type) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    timespec ts{};
    need(clock_gettime(type, &ts) == 0);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    return Tick(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

struct Action {
    int selector;
    bool reuse;
    Buffer table;
};

static Tally apply(Panel& p, const Action& a) {
    Tally count{};
    // Each first/last tag records the same owner and length at the same
    // slot. Check the pairing even when no work is assigned to the tail.
    std::array<int, 2048> peers{};
    for (size_t j = 0; j < a.table.size(); j += 16) {
        const auto b = a.table.data() + j;
        const int lo = load<std::int32_t>(b+4);
        const int hi = load<std::int32_t>(b+8);
        const Word tag = load<Word>(b+12);
        const int code = (tag >> 8) & 31;
        need(0 <= lo && lo <= hi && hi <= p.cols && hi-lo <= 8);
        if (!code) {
            if (hi > lo) {
                if (tag && hi-lo <= 4) ++count.narrow;
                else ++count.wide;
            }
            p.route(b);
            continue;
        }
        const int e = load<std::int32_t>(b);
        const bool second = code > 8;
        const int start = second ? lo-8 : lo;
        const int live = second ? code : 8+code;
        need(e >= 0 && e <= 255 && (tag & 255) == Word(e) && code <= 16);
        need((tag >> 13) + (tag & 8191) == 8191);
        need(start >= 0 && start + live <= p.cols && hi-lo == (second ? code-8 : 8));
        // Two owners can appear in either order. The sign encodes the half.
        const int owner = (1 + e*16 + live) * (second ? -1 : 1);
        need(!peers[start] || peers[start] == -owner);
        peers[start] += owner;
        if (!a.reuse) {
            ++count.halves;
            p.route(b);
        } else if (!second) {
            ++count.whole;
            p.tile<16>(e, start, live, -1);
        }
    }
    need(std::all_of(peers.begin(), peers.begin()+p.cols, [](int x) {return x == 0;}));
    return count;
}

// Do not expose a successful prefix of a rejected process.
static std::array<Byte,149*76> transcript{};
static size_t used = 0;
template<class T>
static void send(const T& value) {
    need(used + sizeof(value) <= transcript.size());
    std::memcpy(transcript.data()+used, &value, sizeof(value));
    used += sizeof(value);
}

int main() {
    need(_MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST && sched_getcpu() == 2);
    const auto gate = bank("/gate"), up = bank("/up");
    const Byte *weights[2] = {gate.data(), up.data()};
    FILE *in = std::fopen("/input", "rb");
    const auto hdr = take(in, 8);
    const int n = load<std::int32_t>(hdr.data());
    const int total = load<std::int32_t>(hdr.data()+4);
    need(n >= 2 && n <= 256 && (total == 5 || total == 125 || total == 149));
    const int cols = 8 * n, size = cols * 512 * 2;
    const auto ranks = take(in, cols);
    Panel p{cols, weights, ranks, take(in, cols*2304+8*144), take(in, 4*cols+32),
            std::vector<float>(size), std::vector<Byte>(size)};
    std::array<Action,5> actions;
    for (int i = 0; i < 5; ++i) {
        auto cfg = take(in, 2);
        need(cfg[0] <= i && cfg[1] <= 1 && (!cfg[1] || i == 4));
        actions[i] = {cfg[0], bool(cfg[1]), take(in,(n+256)*16)};
    }
    const auto order = take(in,total);
    finish(in);
    for (int i = 0; i < total; ++i) {
        const int requested = order[i];
        need(requested < 5 && (i >= 5 || requested == i));
        const int label = actions[requested].selector;
        const auto& action = actions[label];
        need(action.selector == label && actions[requested].table == action.table);
        std::fill(p.writes.begin(), p.writes.end(), Byte{0});
        std::fill(p.out.begin(), p.out.end(), std::bit_cast<float>(Word(0x7FC0BEEF)));
        const Tick w = now(CLOCK_MONOTONIC_RAW);
        const Tick c = now(CLOCK_THREAD_CPUTIME_ID);
        const auto count = apply(p, action);
        const Tick cpu = now(CLOCK_THREAD_CPUTIME_ID) - c;
        const Tick wall = now(CLOCK_MONOTONIC_RAW) - w;
        need(cpu && wall && sched_getcpu() == 2);
        need(std::all_of(p.writes.begin(), p.writes.end(), [](Byte x){return x == 1;}));
        std::array<unsigned char, SHA256_DIGEST_LENGTH> digest;
        need(SHA256(reinterpret_cast<const Byte*>(p.out.data()), p.out.size()*4,
                    digest.data()) == digest.data());
        send(Word(i)); send(Word(requested)); send(Word(label));
        send(count.narrow); send(count.wide); send(count.halves); send(count.whole);
        send(wall); send(cpu); send(digest);
    }
    need(used == size_t(total)*76);
    need(std::fwrite(transcript.data(), used, 1, stdout) == 1 && !std::fflush(stdout));
}
