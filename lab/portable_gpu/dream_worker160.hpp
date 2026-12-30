#pragma once
// Linux-only diagnostic. Keep worker CPU and wall bounds separate.
// Snapshots bracket the CPU reading. No files are read in the timed body.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/resource.h>

namespace im160 {
using ns = int64_t;
inline ns clock_ns(clockid_t clock) {
    timespec t{};
    if (clock_gettime(clock, &t) != 0) std::abort();
    return ns(t.tv_sec)*1000000000 + t.tv_nsec;
}
struct Reading {
    ns left, cpu, right;
};
struct Counters {
    long voluntary, involuntary, minor, major;
    long long queued;
};
inline Reading sample() {
    return {clock_ns(CLOCK_MONOTONIC), clock_ns(CLOCK_THREAD_CPUTIME_ID),
            clock_ns(CLOCK_MONOTONIC)};
}
inline Counters auxiliary() {
    rusage r{};
    if (getrusage(RUSAGE_THREAD, &r) != 0) std::abort();
    long long busy, queued = -1, times;
    if (FILE* f = fopen("/proc/thread-self/schedstat", "r")) {
        if (fscanf(f,"%lld %lld %lld", &busy, &queued, &times) != 3) queued = -1;
        fclose(f);
    }
    return {r.ru_nvcsw, r.ru_nivcsw, r.ru_minflt, r.ru_majflt, queued};
}
struct Window {
    Counters before;
    Reading start, end;
    Counters after;
    void enter() { before = auxiliary(); start = sample(); }
    void leave() { end = sample(); after = auxiliary(); }
};
} // namespace im160
