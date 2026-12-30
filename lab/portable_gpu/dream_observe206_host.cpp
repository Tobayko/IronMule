// Scalar contract test only. The CUDA winner lanes may publish in any order.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "dream_observe206.cuh"

static void require(bool test) {
    if (!test) std::abort();
}

int main() {
    require(std::freopen("/vectors", "rb", stdin) != nullptr);
    for (int n : {110, 52, 298}) {
        int a=1,b=2;
        im206_note t{};
        require(std::fread(t.key,4,8,stdin)==8);
        t.n=n;
        t.width=n==298 ? 16 : 8;
        t.outputs=2;
        im206_order order{};
        order.outputs=t.outputs;
        require(!order.consumes(0,&a));
        for (int layer=0;layer<39;++layer) {
            t.layer=layer;
            const int count=2*layer;
            require(!order.produce(count+1,n,n,&a));
            require(!order.produce(count,n-1,n,&a));
            require(!order.produce(count,n,n,nullptr));
            require(order.produce(count,n,n,&a));
            require(!order.produce(count,n,n,&a));
            for (int offset : {0,1}) {
                require(order.consumes(count+offset,&a));
                require(!order.consumes(count+offset,&b));
                require(!order.consumes(count+offset+2,&a));
            }
            std::vector<uint8_t> picks(n*8);
            require(std::fread(picks.data(),1,picks.size(),stdin)==picks.size());
            std::vector<uint32_t> record(18+n*8,0xffffffffU);
            t.out=nullptr;
            im206_emit(t,0,0,5);
            t.out=record.data()+1;
            for (int i=n*8-1;i>=0;--i) im206_emit(t,i/8,i%8,picks[i]);
            require(record.front()==0xffffffffU && record.back()==0xffffffffU);
            require(std::fwrite(t.out,4,16+8*n,stdout)==size_t(16+8*n));
        }
        require(!order.produce(78,n,n,&a));
        require(order.produce(78,t.outputs,n,&a));
        require(!order.produce(78,t.outputs,n,&a) && !order.consumes(78,&a));
        require(order.seen==40);
    }
    return std::fgetc(stdin)==EOF ? 0 : 1;
}
