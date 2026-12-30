// CPU-only adversarial fixtures using the official CUPTI ABI.
#include "dream_loss154.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>

using namespace ironmule::loss154;
static size_t pending;
static bool read_error, parse_error;
static CUptiResult CUPTIAPI counter(CUcontext c, uint32_t s, size_t *n) {
    assert(!c && !s);
    *n=pending;
    pending=0;
    return read_error ? CUPTI_ERROR_NOT_INITIALIZED : CUPTI_SUCCESS;
}
static CUptiResult CUPTIAPI parser(uint8_t *p, size_t bytes, CUpti_Activity **next) {
    if (parse_error || bytes!=sizeof(CUpti_ActivityKernel9)) return CUPTI_ERROR_INVALID_PARAMETER;
    if (*next) return CUPTI_ERROR_MAX_LIMIT_REACHED;
    *next=reinterpret_cast<CUpti_Activity *>(p);
    return CUPTI_SUCCESS;
}

int main() {
    // Real library in a dedicated, GPU-invisible process without a subscriber.
    uint32_t version=0;
    auto status=cuptiGetVersion(&version);
    assert(status==CUPTI_SUCCESS && version==CUPTI_API_VERSION);
    size_t value=0;
    auto rc=cuptiActivityGetNumDroppedRecords(nullptr,0,&value);
    std::printf("sdk %u %d %zu\n",version,int(rc),sizeof(CUpti_ActivityKernel9));
    // No activity session exists, so neither value nor rc measures losses.
    constexpr const char *names[] = {
        "clean","baseline","first","empty","tail","two","read_error",
        "foreign_context","foreign_stream","foreign_device","bad_time",
        "missing","duplicate","unowned","reused","late","oversized",
        "no_sync","disable","flush","parser","no_kernels","shared",
        "bad_global","partial","double_end","allocation","over_limit"
    };
    for (auto label:names) {
        auto is=[&](const char *s){return std::strcmp(label,s)==0;};
        pending=is("baseline");
        read_error=parse_error=false;
        Ledger<2> ledger({0,3,7},counter,parser);
        ledger.begin(!is("shared"));
        alignas(8) CUpti_ActivityKernel9 k{},e{},alien{};
        k.kind=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
        k.start=1;
        k.end=is("bad_time") ? 1 : 2;
        k.contextId=is("foreign_context") ? 4 : 3;
        k.streamId=is("foreign_stream") ? 9 : 7;
        k.deviceId=is("foreign_device");
        k.correlationId=11;
        constexpr auto bytes=sizeof(k);
        auto p=reinterpret_cast<uint8_t *>(&k);
        auto q=reinterpret_cast<uint8_t *>(&e);
        auto r=reinterpret_cast<uint8_t *>(&alien);
        ledger.request(p,bytes);
        ledger.request(q,bytes);
        if (is("allocation")) ledger.request(nullptr,0);
        if (is("over_limit")) ledger.request(r,bytes);
        pending=is("first")||is("two") ? 3 : 0;
        read_error=is("read_error");
        parse_error=is("parser");
        ledger.complete(nullptr,is("bad_global"),p,bytes,
                        is("no_kernels") ? 0 : is("oversized") ? bytes+1 : bytes);
        read_error=false;
        if (is("duplicate")) ledger.complete(nullptr,0,p,bytes,bytes);
        if (is("reused")) ledger.request(p,bytes);
        pending=is("empty") ? 4 : 0;
        if (!is("missing")) ledger.complete(nullptr,0,is("unowned")?r:q,bytes,0);
        assert(!ledger.snapshot().counters_clean());
        pending=is("tail")||is("two") ? 5 : 0;
        if (!is("partial")) ledger.finish(!is("no_sync"),
            is("disable") ? CUPTI_ERROR_NOT_INITIALIZED : CUPTI_SUCCESS,
            is("flush") ? CUPTI_ERROR_NOT_INITIALIZED : CUPTI_SUCCESS);
        if (is("late")) ledger.complete(nullptr,0,q,bytes,0);
        if (is("double_end")) ledger.finish(true,CUPTI_SUCCESS,CUPTI_SUCCESS);
        auto s=ledger.snapshot();
        assert(s.counters_clean()==is("clean"));
        if (is("two")) assert(s.dropped==8);
        std::printf("%s %d %u %u %u %u %u %zu\n",label,s.counters_clean(),
                    s.issues,s.requests,s.returned,s.reads,s.kernels,s.dropped);
    }
}
