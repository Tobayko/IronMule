#pragma once
#include "dream_worker160.hpp"
#include <cerrno>
#include <omp.h>
#include <sched.h>
#include <unistd.h>

namespace im161 {
using namespace im160;
// One sequential graph. The original OpenMP barriers publish the per-lane
// records. No activation or model content is written to the record.
struct alignas(64) Probe {
    ns ticket, kind, slot, lane, rows, thread, core, quantized, routes;
    Reading stamp[7];
    Counters before, after;
    ns paused, resumed;
};
struct Session {
    ns ticket, kind;
    Probe receipt[2][8];
};
extern Session session;

inline Probe *enter(int lane, int slot, int rows) {
    if (!session.kind) return nullptr;
    if (slot < 0 || slot >= 8 || lane < 0 || lane >= 2 ||
        omp_get_num_threads()!=2 || omp_get_thread_num()!=lane) std::abort();
    Probe& r=session.receipt[lane][slot];
    if (r.ticket!=0 || !session.ticket) std::abort();
    r.ticket=session.ticket;
    r.kind=session.kind;
    r.slot=slot;
    r.lane=lane;
    r.rows=rows;
    r.thread=gettid();
    r.core=sched_getcpu();
    if (r.kind!=2 && r.kind!=3) r.before=auxiliary();
    r.stamp[0]=sample();
    return &r;
}

inline void pulse(Probe* r) {
    if (r && r->slot==1 && r->kind==4+r->lane) {
        timespec remaining{0,12000000};
        r->paused=clock_ns(CLOCK_MONOTONIC);
        while (nanosleep(&remaining,&remaining)!=0) if(errno!=EINTR) std::abort();
        r->resumed=clock_ns(CLOCK_MONOTONIC);
    }
}
inline void leave(Probe* r) {
    if (!r) return;
    if (r->core!=sched_getcpu() || r->thread!=gettid()) std::abort();
    if (r->kind!=2 && r->kind!=3) r->after=auxiliary();
}
} // namespace im161
