// Offline only. Construct normal ABI objects within this program, never
// deserialize a name pointer. Actual CUPTI iteration, emulated delivery.
#include "dream_origin210.hpp"
#include <cassert>
#include <fstream>
#include <string>
using namespace ironmule::origin210;

static size_t drop=0;
static CUptiResult CUPTIAPI counter(CUcontext c,U s,size_t *v) {
    assert(!c && !s);
    *v=drop;
    drop=0;
    return CUPTI_SUCCESS;
}

using Drain=Collector<3072>;
struct Buffer {
    alignas(16) std::array<uint8_t,65536> bytes{};
    size_t off=0;
    template<class Item>
    void add(const Item &item) {
        assert(off+sizeof(item)<=bytes.size());
        std::memcpy(bytes.data()+off,&item,sizeof(item));
        off+=sizeof(item);
    }
    void deliver(Drain &d,size_t minus=0) {
        assert(off>=minus);
        d.request(bytes.data(),bytes.size());
        d.complete(nullptr,0,bytes.data(),bytes.size(),off-minus);
        bytes.fill(0x5a);
    }
};

static External tag(T id,U c) {
    External x{};
    x.kind=CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION;
    x.externalKind=CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0;
    x.correlationId=c; x.externalId=id;
    return x;
}

static Api api(U c,T begin,T end,U cbid=211) {
    Api a{};
    a.kind=CUPTI_ACTIVITY_KIND_RUNTIME;
    a.cbid=cbid; a.start=begin; a.end=end;
    a.processId=11; a.threadId=7; a.correlationId=c;
    return a;
}
static void notify(Drain &d, const Api &a,bool exit,U status=0,const char *name="fixture") {
    CUpti_CallbackData data{};
    data.symbolName=a.cbid==sync_id ? nullptr:name;
    data.contextUid=1; data.correlationId=a.correlationId;
    data.callbackSite=exit ? CUPTI_API_EXIT : CUPTI_API_ENTER;
    data.functionReturnValue=exit ? &status : nullptr;
    Drain::callback(&d,a.kind==CUPTI_ACTIVITY_KIND_RUNTIME ? rt:dr,a.cbid,&data);
}

static Kernel kernel(U c,T start,T end,const char *name) {
    Kernel k{};
    k.kind=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
    k.start=start; k.end=end; k.contextId=1; k.streamId=7;
    k.correlationId=c; k.name=name;
    k.gridX=k.gridY=k.gridZ=k.blockX=k.blockY=k.blockZ=1;
    return k;
}

static void probe(int fault) {
    auto owner=std::make_unique<Drain>(Source{0,1,7},counter);
    Drain &d=*owner;
    Buffer b;
    d.begin(fault!=1,{99,10,0,11,7});
    b.add(tag(fault==2 ? 98 : 99,1));
    auto a=api(1,11,21);
    auto inner=api(1,13,16,307);
    inner.kind=CUPTI_ACTIVITY_KIND_DRIVER;
    auto k=kernel(1,19,23,"fixture");
    if (fault==3) k.graphId=1;
    if (fault==4) k.streamId=8;
    if (fault==5) a.returnValue=1;
    if (fault==6) a.threadId=8;
    if (fault==7) a.cbid=311;
    if (fault==8) k.name=nullptr;
    if (fault==9) k.blockY=0;
    if (fault==10) drop=1;
    b.add(a); if (fault!=23) b.add(tag(99,1)); b.add(inner);
    notify(d,a,false); notify(d,inner,false,0,fault==24?"wrong":"fixture");
    notify(d,inner,true,fault==11);
    if (fault!=12) notify(d,a,true);
    if (fault!=13) {
        auto sync=api(2,22,25,sync_id);
        notify(d,sync,false); notify(d,sync,true);
        b.add(tag(99,2)); b.add(sync);
    }
    if (fault==14) {
        CUpti_ActivityMemset4 bad{};
        bad.kind=CUPTI_ACTIVITY_KIND_MEMSET;
        b.add(bad);
    }
    b.add(k);
    b.deliver(d,fault==15 ? 8:0);
    if (fault==25) d.request(b.bytes.data()+8,512);
    if (fault==16) d.complete(nullptr,0,b.bytes.data(),b.bytes.size(),0);
    if (fault==17) drop=1;
    const auto bad=CUPTI_ERROR_INVALID_PARAMETER;
    d.finish(29,fault==18 ? 98:99,fault!=19,fault==20 ? bad:CUPTI_SUCCESS,
             fault==21 ? bad:CUPTI_SUCCESS);
    if (fault==22) notify(d,a,true);
    assert(d.readable()==(fault==0));
    if (!fault) assert(d.write(stdout));
    else assert(!d.write(stdout));
}

int main() {
    uint32_t version=0;
    assert(cuptiGetVersion(&version)==CUPTI_SUCCESS && version==26);
    for (int i=0;i<=25;++i) probe(i);
    std::ifstream in("/vectors");
    for (int pass=0;pass<6;++pass) {
        T id=0,left=0,right=0; U n=0;
        assert(in>>id>>left>>right>>n);
        assert(n && n<=3072 && right>left+1000);
        auto owner=std::make_unique<Drain>(Source{0,1,7},counter);
        Drain &d=*owner;
        d.begin(true,{id,left,0,11,7});
        auto blocks=std::make_unique<Buffer[]>(32);
        std::array<std::string,128> symbols;
        U i=0;
        for (U j=0;j<n;++j) {
            U c; T x,y,u,v;
            assert(in>>c>>x>>y>>u>>v);
            std::string &name=symbols[j%128];
            auto k=kernel(c,u,v,nullptr);
            int dims[6];
            for (auto &dim:dims) assert(in>>dim);
            k.gridX=dims[0]; k.gridY=dims[1]; k.gridZ=dims[2];
            k.blockX=dims[3]; k.blockY=dims[4]; k.blockZ=dims[5];
            assert(in.get()==' ' && std::getline(in,name) && name.size()<1024);
            k.name=name.c_str();
            auto a=api(c,x,y);
            notify(d,a,false,0,k.name); notify(d,a,true);
            blocks[i].add(tag(id,c)); blocks[i].add(a); blocks[i].add(k);
            if ((j+1)%128==0 || j+1==n) blocks[i++].deliver(d);
        }
        for (auto &s:symbols) s.assign(s.size(),'!');
        auto sync=api(n+1,right-900,right-100,sync_id);
        notify(d,sync,false); notify(d,sync,true);
        blocks[i].add(tag(id,n+1)); blocks[i].add(sync);
        blocks[i++].deliver(d);
        blocks[i].deliver(d);  // empty completion still samples a reset-on-read count
        d.finish(right,id,true,CUPTI_SUCCESS,CUPTI_SUCCESS);
        assert(d.write(stdout));
    }
    assert((in>>std::ws).eof());
    return std::fflush(stdout)!=0;
}
