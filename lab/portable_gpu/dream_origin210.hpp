#pragma once
// CUDA 12.8 one-shot activity drain. Called by a *single* trusted owner,
// never from a second subscriber or a deserializer of untrusted addresses.
// No SDK registration, device commands, I/O or allocation in callbacks.
#include "dream_loss154.hpp"
#include <cstdio>
#include <cstring>
#include <memory>
#include <algorithm>

namespace ironmule::origin210 {
using loss154::Ledger;
using loss154::Source;
using Api=CUpti_ActivityAPI;
using Kernel=CUpti_ActivityKernel9;
using External=CUpti_ActivityExternalCorrelation;
using U=uint32_t;
using T=uint64_t;
static_assert(sizeof(Api)==40 && sizeof(Kernel)==208 && sizeof(External)==24);

constexpr auto rt=CUPTI_CB_DOMAIN_RUNTIME_API;
constexpr auto dr=CUPTI_CB_DOMAIN_DRIVER_API;
constexpr U sync_id=CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020;

inline bool allowed(U domain,U cbid) {
    if (domain==rt) return cbid==211 || cbid==214 || cbid==430 || cbid==431 || cbid==sync_id;
    return domain==dr && (cbid==307 || cbid==442 || cbid==652 || cbid==653);
}

// The name pointer is only valid during the trusted SDK callback. Never
// export or keep an address. Leave names unchanged (including mangling).
struct Launch {
    U id, device, context, stream;
    T start, end;
    int dims[6];
    char symbol[1024];
};
struct Edge { U domain, cbid, id, context, site, status; };
struct Marker { T external, start, end; U pid,tid; };

template<size_t limit=4096>
class Collector {
    std::mutex guard;
    Marker mark{};
    U context;
    bool opened=false, sealed=false, failed=false;
    std::array<Launch,limit> kernels;
    std::array<Api,2*limit+1> calls;
    std::array<External,2*limit+1> tags;
    struct Symbol { U id; char name[1024]; };
    std::array<Symbol,2*limit> symbols;
    size_t ns=0, nr=0;
    struct Area { uintptr_t start; size_t length; };
    std::array<Area,128> areas;
    std::array<Edge,4*limit+2> edges;
    size_t nk=0,na=0,nt=0,ne=0,offset=0;
    inline static thread_local Collector *current=nullptr;
    Ledger<128> ledger;

    bool take(const CUpti_Activity *r,size_t remaining) {
        switch (r->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            if (nt!=na || remaining<sizeof(Kernel) || nk==kernels.size()) return false;
            Kernel k;
            std::memcpy(&k,r,sizeof(k));
            if (k.graphId || k.graphNodeId || k.launchType || !k.name) return false;
            auto &dst=kernels[nk++];
            const size_t n=strnlen(k.name,sizeof(dst.symbol));
            if (!n || n>=sizeof(dst.symbol)) return false;
            for (size_t i=0;i<n;++i) if (k.name[i]<32 || k.name[i]>126) return false;
            std::memcpy(dst.symbol,k.name,n+1);
            dst.id=k.correlationId; dst.device=k.deviceId;
            dst.context=k.contextId; dst.stream=k.streamId;
            dst.start=k.start; dst.end=k.end;
            size_t i=0;
            for (int d : {k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ}) {
                if (d<=0) return false;
                dst.dims[i++]=d;
            }
            offset+=sizeof(k);
            return true;
        }
        case CUPTI_ACTIVITY_KIND_DRIVER:
        case CUPTI_ACTIVITY_KIND_RUNTIME: {
            if (remaining<sizeof(Api) || na==calls.size()) return false;
            auto &a=calls[na++];
            std::memcpy(&a,r,sizeof(a));
            offset+=sizeof(a);
            return nt==na && tags[na-1].correlationId==a.correlationId &&
                   allowed(a.kind==CUPTI_ACTIVITY_KIND_DRIVER ? dr : rt,a.cbid)
                && a.correlationId && !a.returnValue && a.start && a.start<a.end
                && a.processId==mark.pid && a.threadId==mark.tid;
        }
        case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
            if (nt!=na || remaining<sizeof(External) || nt==tags.size()) return false;
            auto &e=tags[nt++];
            std::memcpy(&e,r,sizeof(e));
            offset+=sizeof(e);
            return e.externalKind==CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0 &&
                   e.externalId==mark.external && e.correlationId;
        }
        default: return false;
        }
    }

    static CUptiResult CUPTIAPI parse(uint8_t *p,size_t n,CUpti_Activity **r) {
        auto *s=current;
        if (!s || s->offset>n) return CUPTI_ERROR_INVALID_PARAMETER;
        const size_t remain=n-s->offset;
        // Never ask the iterator to inspect a truncated prefix.
        if (remain && remain<sizeof(CUpti_Activity)) return CUPTI_ERROR_INVALID_PARAMETER;
        auto code=cuptiActivityGetNextRecord(p,n,r);
        if (code==CUPTI_ERROR_MAX_LIMIT_REACHED && !remain) return code;
        if (code!=CUPTI_SUCCESS || !remain ||
            reinterpret_cast<uint8_t *>(*r)!=p+s->offset || !s->take(*r,remain))
            return CUPTI_ERROR_INVALID_PARAMETER;
        return CUPTI_SUCCESS;
    }
    bool active() {
        if (!opened || sealed) failed=true;
        return !failed;
    }
public:
    explicit Collector(Source track,decltype(&cuptiActivityGetNumDroppedRecords) counter=
                       cuptiActivityGetNumDroppedRecords)
        : context(track.context),ledger(track,counter,parse) {}
    void begin(bool sole,Marker m) {
        std::lock_guard lock(guard);
        if (opened || sealed || !sole || !m.external || !m.pid || !m.tid || !m.start || m.end) {
            failed=true; return;
        }
        opened=true;
        mark=m;
        ledger.begin(sole);
    }
    void request(uint8_t *p,size_t bytes) {
        std::lock_guard lock(guard);
        if (!active()) return;
        auto start=reinterpret_cast<uintptr_t>(p);
        if (!start || bytes>UINTPTR_MAX-start || nr==areas.size()) {failed=true; return;}
        for (size_t i=0;i<nr;++i) {
            const auto &a=areas[i];
            if (start<a.start+a.length && a.start<start+bytes) {failed=true; return;}
        }
        areas[nr++]={start,bytes};
        ledger.request(p,bytes);
    }
    void complete(CUcontext ctx,U stream,uint8_t *p,size_t bytes,size_t valid) {
        std::lock_guard lock(guard);
        if (!active()) return;
        if (current) {failed=true; return;}
        offset=0;
        current=this;
        ledger.complete(ctx,stream,p,bytes,valid);
        current=nullptr;
        if (nt!=na || offset!=valid) failed=true;
    }
    static void CUPTIAPI callback(void *self,CUpti_CallbackDomain domain,CUpti_CallbackId cbid,
                                  const void *ptr) {
        auto &s=*static_cast<Collector *>(self);
        std::lock_guard lock(s.guard);
        if (!s.active() || s.ne==s.edges.size() || !ptr || !allowed(domain,cbid)) {
            s.failed=true; return;
        }
        const auto &data=*static_cast<const CUpti_CallbackData *>(ptr);
        U status=0;
        if (data.callbackSite==CUPTI_API_EXIT && data.functionReturnValue)
            std::memcpy(&status,data.functionReturnValue,sizeof(status));
        else if (data.callbackSite!=CUPTI_API_ENTER) s.failed=true;
        if (!data.correlationId || data.contextUid!=s.context || status) s.failed=true;
        if (data.callbackSite==CUPTI_API_ENTER && cbid!=sync_id) {
            if (s.ns==s.symbols.size() || !data.symbolName) {s.failed=true; return;}
            auto &symbol=s.symbols[s.ns++];
            size_t n=strnlen(data.symbolName,sizeof(symbol.name));
            if (!n || n>=sizeof(symbol.name)) {s.failed=true; return;}
            std::memcpy(symbol.name,data.symbolName,n+1);
            symbol.id=data.correlationId;
        }
        s.edges[s.ne++]={domain,cbid,data.correlationId,data.contextUid,data.callbackSite,status};
    }
    // Called only after final synchronization, marker pop, disable, flush
    // and owner drain. Each operation must have succeeded independently.
    void finish(T end,T popped,bool synced,CUptiResult disable,CUptiResult flush) {
        std::lock_guard lock(guard);
        if (!active()) return;
        sealed=true;
        mark.end=end;
        ledger.finish(synced,disable,flush);
        if (end<=mark.start || popped!=mark.external || ns+1!=na) failed=true;
        // Exact byte equality only. No guessing at demangling or API links.
        std::array<const Launch *,limit> sorted;
        for (size_t i=0;i<nk;++i) sorted[i]=&kernels[i];
        auto stop=sorted.begin()+nk;
        std::sort(sorted.begin(),stop,[](auto x,auto y){return x->id<y->id;});
        for (size_t i=0;i<ns;++i) {
            const auto &symbol=symbols[i];
            auto it=std::lower_bound(sorted.begin(),stop,symbol.id,
                                     [](auto x,U id){return x->id<id;});
            if (it==stop || (*it)->id!=symbol.id || std::strcmp((*it)->symbol,symbol.name))
                failed=true;
        }
    }
    bool readable() {
        std::lock_guard lock(guard);
        return sealed && !failed && ledger.snapshot().counters_clean() &&
            ledger.snapshot().kernels==nk && nt==na && ne==2*na && na>=nk+1;
    }
    // Only on a quiesced owner. This is raw evidence, not a verdict.
    bool write(FILE *file) {
        if (!readable() || !file) return false;
        std::lock_guard lock(guard);
        if (failed) return false;
        const auto s=ledger.snapshot();
        using L=unsigned long long;
        std::fprintf(file,"M %llu %llu %llu %u %u %u %u %u %u %zu %u\n",
            L(mark.external),L(mark.start),L(mark.end),mark.pid,mark.tid,
            s.requests,s.returned,s.reads,s.issues,s.dropped,s.kernels);
        for (size_t i=0;i<nt;++i)
            std::fprintf(file,"E %u %llu\n",tags[i].correlationId,L(tags[i].externalId));
        for (size_t i=0;i<na;++i) {
            const auto &a=calls[i];
            std::fprintf(file,"A %u %u %u %u %u %llu %llu %u\n",
                a.kind==CUPTI_ACTIVITY_KIND_DRIVER?1u:2u,a.cbid,a.correlationId,
                a.processId,a.threadId,L(a.start),L(a.end),a.returnValue);
        }
        for (size_t i=0;i<ne;++i) {
            const auto &e=edges[i];
            std::fprintf(file,"C %u %u %u %u %u %u\n",e.domain,e.cbid,e.id,e.context,e.site,e.status);
        }
        for (size_t i=0;i<nk;++i) {
            const auto &k=kernels[i];
            std::fprintf(file,"K %u %llu %llu %u %u %u",k.id,L(k.start),L(k.end),
                         k.device,k.context,k.stream);
            for (auto v : k.dims) std::fprintf(file," %d",v);
            std::fprintf(file," %s\n",k.symbol);
        }
        return !std::ferror(file);
    }
};
}
