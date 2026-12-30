#pragma once
// A single owner of the CUDA 12.8 global activity queue. Never share with
// Kineto. The existing owner's callbacks feed this object. It does not
// subscribe, register callbacks, initialize a device or start any work.
#include <cupti.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>

namespace ironmule::loss154 {
static_assert(CUPTI_API_VERSION == 26);

enum Issue : unsigned {
    api = 1, loss = 2, lifecycle = 4, ownership = 8, size = 16,
    record = 32, no_data = 64, completion = 128
};

struct Observation {
    unsigned issues = 0, requests = 0, returned = 0, reads = 0, kernels = 0;
    size_t dropped = 0;
    bool closed = false;
    bool counters_clean() const {
        return closed && !issues && requests && requests == returned &&
               reads == returned + 2 && kernels && !dropped;
    }
};

struct Source {
    uint32_t device, context, stream;
};

template<size_t limit=256>
class Ledger {
    struct Slot {
        uint8_t *address = nullptr;
        size_t bytes = 0;
        bool done = false;
    };
    // Bounded one-shot buffer identities. Do not recycle an address within
    // the session. No heap allocation or exception crosses the callback.
    std::array<Slot,limit> slots{};
    Source source;
    Observation state;
    bool started = false;
    std::mutex guard;
    decltype(&cuptiActivityGetNumDroppedRecords) dropped;
    decltype(&cuptiActivityGetNextRecord) next;

    void sample() {
        size_t n = 0;
        ++state.reads;
        if (dropped(nullptr,0,&n) != CUPTI_SUCCESS) {
            state.issues |= api;
        } else if (n) {
            state.issues |= loss;
            if (n > std::numeric_limits<size_t>::max() - state.dropped) state.issues |= api;
            else state.dropped += n;
        }
    }

    bool active() {
        if (started && !state.closed) return true;
        state.issues |= lifecycle;
        return false;
    }

public:
    explicit Ledger(Source expected,
                    decltype(dropped) read = cuptiActivityGetNumDroppedRecords,
                    decltype(next) parse = cuptiActivityGetNextRecord)
        : source(expected), dropped(read), next(parse) {}

    // Called after registration, before enabling activity. A dirty baseline
    // is an ambiguous boundary, even if all later intervals read zero.
    void begin(bool sole_reader) {
        std::lock_guard lock(guard);
        if (!sole_reader || !source.context || started || state.closed || !dropped || !next) {
            state.issues |= lifecycle;
            return;
        }
        started = true;
        sample();
    }

    void request(uint8_t *p, size_t bytes) {
        std::lock_guard lock(guard);
        if (!active()) return;
        if (!p || reinterpret_cast<uintptr_t>(p)%8 || bytes < sizeof(CUpti_ActivityKernel9) ||
            state.requests >= limit) {
            state.issues |= size;
            return;
        }
        for (unsigned i=0; i<state.requests; ++i) if (slots[i].address==p) {
            state.issues |= ownership;
            return;
        }
        slots[state.requests++] = {p,bytes,false};
    }

    void complete(CUcontext context, uint32_t stream, uint8_t *p, size_t bytes, size_t valid) {
        std::lock_guard lock(guard);
        if (!active()) return;
        // A callback consumes a reset-on-read global count even when empty.
        sample();
        if (context || stream) state.issues |= ownership;
        unsigned i=0;
        while (i<state.requests && slots[i].address!=p) ++i;
        if (i==state.requests || slots[i].done) {
            state.issues |= ownership;
            return;
        }
        slots[i].done=true;
        ++state.returned;
        if (bytes!=slots[i].bytes || valid>bytes) {
            state.issues |= size;
            return;
        }
        if (!valid) return;
        CUpti_Activity *r=nullptr;
        size_t seen=0;
        for (;;) {
            auto status=next(p,valid,&r);
            if (status==CUPTI_ERROR_MAX_LIMIT_REACHED) {
                if (!seen) state.issues |= record;
                break;
            }
            if (status!=CUPTI_SUCCESS || !r || ++seen>valid/sizeof(CUpti_Activity)) {
                state.issues |= record;
                break;
            }
            if (r->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
            const auto &k=*reinterpret_cast<const CUpti_ActivityKernel9 *>(r);
            if (!k.start || k.end<=k.start || !k.correlationId ||
                k.contextId!=source.context || k.deviceId!=source.device ||
                k.streamId!=source.stream) state.issues |= record;
            ++state.kernels;
        }
    }

    // Only after the owner has quiesced producers and drained callbacks.
    // cuptiActivityFlushAll(0) does not synchronize the underlying devices.
    void finish(bool synchronized, CUptiResult disable, CUptiResult flush) {
        std::lock_guard lock(guard);
        if (!active()) return;
        if (!synchronized || disable!=CUPTI_SUCCESS || flush!=CUPTI_SUCCESS)
            state.issues |= api;
        sample();
        if (state.requests!=state.returned) state.issues |= completion;
        if (!state.kernels) state.issues |= no_data;
        state.closed=true;
    }

    Observation snapshot() {
        std::lock_guard lock(guard);
        return state;
    }
};
}
