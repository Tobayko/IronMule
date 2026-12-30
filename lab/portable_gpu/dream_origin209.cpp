// ABI probe for the isolated CPU lab. Never issues a CUDA command.
#include <cupti.h>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>

static void CUPTIAPI empty_callback(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *) {}

int main() {
    static_assert(CUPTI_API_VERSION==26);
    uint32_t version=0;
    assert(cuptiGetVersion(&version)==CUPTI_SUCCESS && version==26);
    std::printf("abi %u %zu %zu %zu\n",version,sizeof(CUpti_ActivityAPI),
                sizeof(CUpti_ActivityKernel9),sizeof(CUpti_ActivityExternalCorrelation));
    std::fflush(stdout);
    uint64_t before=0,after=0;
    const auto rc=cuptiGetTimestamp(&before);
    for (unsigned id : {211,214,430,431,165,311,312,307,442,652,653}) {
        auto domain=(id==307||id==442||id==652||id==653) ?
            CUPTI_CB_DOMAIN_DRIVER_API : CUPTI_CB_DOMAIN_RUNTIME_API;
        const char *name=nullptr;
        auto code=cuptiGetCallbackName(domain,id,&name);
        std::printf("name %u %u %d %s\n",unsigned(domain),id,int(code),
                    code==CUPTI_SUCCESS && name ? name : "unsupported");
    }
    const auto rc2=cuptiGetTimestamp(&after);
    std::printf("clock %d %d %d\n",int(rc),int(rc2),int(before && before<after));
    std::fflush(stdout);
    // Constructed records, including a real in-process name pointer.
    CUpti_ActivityAPI runtime{},driver{};
    runtime.kind=CUPTI_ACTIVITY_KIND_RUNTIME;
    runtime.cbid=CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000;
    runtime.start=100; runtime.end=200; runtime.correlationId=31;
    driver=runtime;
    driver.kind=CUPTI_ACTIVITY_KIND_DRIVER;
    driver.cbid=CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel;
    CUpti_ActivityKernel9 kernel{};
    kernel.kind=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
    kernel.name="fixture";
    kernel.start=135; kernel.end=260; kernel.correlationId=31;
    CUpti_ActivityExternalCorrelation external{};
    external.kind=CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION;
    external.externalKind=CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0;
    external.externalId=90210; external.correlationId=31;
    alignas(16) std::array<uint8_t,4096> buf{};
    size_t off=0;
    auto push=[&](auto &v) {
        assert(off+sizeof(v)<=buf.size());
        std::memcpy(buf.data()+off,&v,sizeof(v));
        off+=sizeof(v);
    };
    push(external); push(runtime); push(driver); push(kernel);
    CUpti_Activity *record=nullptr;
    for (unsigned i=0;i<5;++i) {
        const auto status=cuptiActivityGetNextRecord(buf.data(),off,&record);
        std::printf("next %u %d %d %td\n",i,int(status),
                    status==CUPTI_SUCCESS ? int(record->kind) : -1,
                    status==CUPTI_SUCCESS ? reinterpret_cast<uint8_t *>(record)-buf.data() : -1);
        if (status!=CUPTI_SUCCESS) break;
    }
    std::fflush(stdout);
    CUpti_SubscriberHandle sub=nullptr;
    const auto subscribed=cuptiSubscribe(&sub,empty_callback,nullptr);
    std::printf("exclusive %d %d\n",int(subscribed),
        subscribed==CUPTI_SUCCESS ? int(cuptiUnsubscribe(sub)) : -1);
    std::printf("end %d\n",int(CUPTI_ERROR_MAX_LIMIT_REACHED));
}
