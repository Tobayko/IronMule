// Isolated control of reuse distance at fixed Q4_K GEMV arithmetic.
#include "repack.h"
#include "dream_worker160.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <omp.h>
#include <sched.h>
#include <unistd.h>
#include <vector>

namespace {
using namespace im160;
using W = block_q4_Kx8;
using Y = std::array<block_q8_K,8>;
struct alignas(64) Output { float f[512]; };
static_assert(sizeof(W)==1152 && sizeof(Y)==2336 && sizeof(Output)==2048);
void require(bool ok) { if(!ok) std::abort(); }
struct Random {
    uint32_t s;
    int next(int mod) {
        s=s*1664525u+1013904223u;
        return int(s>>8)%mod;
    }
};

// All scales are one in float, packed scale/min integers in [1,15].
// The Q8 values are bounded by 15. Even 2048*15*15*15 is below 2^24.
// Every partial integer sum and its conversion to float is exact.
void inputs(int seed,W* base,Y* y,Output* ref) {
    Random gen{uint32_t(seed)};
    for(int i=0;i<8;i++) for(auto& b:y[i]) {
        b.d=1.f;
        for(int j=0;j<256;j++){
            b.qs[j]=int8_t(gen.next(31)-15);
            b.bsums[j/16]+=b.qs[j];
        }
    }
    for(int group=0;group<64;group++) for(int k=0;k<8;k++) {
        auto& b=base[8*group+k];
        for(int ch=0;ch<8;ch++) {
            b.d[ch]=b.dmin[ch]=0x3c00;
            for(int g=0;g<8;g++) {
                int scale=1+gen.next(15),minimum=1+gen.next(15);
                auto* pack=b.scales+g*12;
                if(ch<4){ pack[ch]=scale; pack[4+ch]=minimum; }
                else pack[ch+4]=scale+16*minimum;
                int partial[8]{};
                for(int l=0;l<32;l++) {
                    int nibble=gen.next(16);
                    b.qs[(g/2)*256+(l/8)*64+8*ch+l%8]|=uint8_t(nibble<<(4*(g%2)));
                    for(int i=0;i<8;i++)
                        partial[i]+=(nibble*scale-minimum)*int(y[i][k].qs[g*32+l]);
                }
                for(int i=0;i<8;i++) ref[i].f[group*8+ch]+=float(partial[i]);
            }
        }
    }
}
int permute(int expert,int g) { return ((1+2*(expert/64))*g+expert)%64; }
struct alignas(64) Trace {
    Reading a,b;
    int tid,core,calls;
};
uint64_t mix(uint64_t s, uint64_t v) { return s*1000003u+v+1; }
void emit(Reading x) { printf(" %lld %lld %lld",(long long)x.left,(long long)x.cpu,(long long)x.right); }
void run(int seed,int n,int distinct,const char *arms,const int *cores) {
    require(seed>0 && n>32 && n<=128 && (distinct==0 || distinct==1));
    int count=2*n, jobs=4*count;
    auto weights=std::make_unique<W[]>(size_t(count)*512);
    auto base=std::make_unique<W[]>(512);
    Y inputs8[8]{};
    Output oracle[8]{};
    inputs(seed,base.get(),inputs8,oracle);
    for(int e=0;e<count;e++) for(int g=0;g<64;g++){
        const int from=distinct?permute(e,g):g;
        std::memcpy(&weights[e*512+g*8],&base[from*8],8*sizeof(W));
    }
    std::vector<const W*> table(jobs);
    std::vector<Y> y(jobs);
    std::vector<Output> out(jobs),expected(jobs);
    for(int trial=0;arms[trial];trial++) {
        const char mode=arms[trial];
        require(mode=='A'||mode=='B'||(!distinct && (mode=='H'||mode=='D')));
        const ns prepare=clock_ns(CLOCK_MONOTONIC);
        uint64_t path=0;
        for(int i=0;i<jobs;i++) {
            int e=mode=='B'?i/4:(mode=='H'?0:i%count);
            e=(e+seed+(mode=='D'?n:0))%count;
            int visit=mode=='B'?i%4:i/count;
            int a=distinct?(e+visit)%8:i%8;
            table[i]=&weights[e*512];
            y[i]=inputs8[a];
            path=mix(path,8*e+a);
            for(int g=0;g<64;g++){
                int from=distinct?permute(e,g):g;
                std::memcpy(expected[i].f+8*g,oracle[a].f+8*from,8*sizeof(float));
            }
        }
        // Poison before every call batch. Exclude oracle preparation from timings.
        std::memset(out.data(),0xff,out.size()*sizeof(Output));
        Trace trace[2]{};
        const ns begin=clock_ns(CLOCK_MONOTONIC);
        #pragma omp parallel num_threads(2)
        {
            int t=omp_get_thread_num();
            require(omp_get_num_threads()==2 && t>=0 && t<2);
            auto& x=trace[t];
            x.tid=gettid(); x.core=sched_getcpu();
            require(x.core==cores[t]);
            #pragma omp barrier
            x.a=sample();
            for(int i=0;i<jobs;i++) {
                ggml_gemv_q4_K_8x8_q8_K(2048,out[i].f+256*t,512,table[i]+256*t,y[i].data(),1,256);
                x.calls++;
            }
            x.b=sample();
            require(sched_getcpu()==x.core && gettid()==x.tid);
        }
        const ns end=clock_ns(CLOCK_MONOTONIC);
        require(std::memcmp(out.data(),expected.data(),out.size()*sizeof(Output))==0);
        uint64_t checksum=0;
        for(const auto& row:out) for(float v:row.f){
            require(std::isfinite(v) && std::fabs(v)<8000000.f);
            checksum=mix(checksum,uint64_t(int(v)+8000000));
        }
        printf("G %d %d %d %d %d %llu %llu %lld %lld %lld",seed,n,distinct,trial,int(mode),
               (unsigned long long)path,(unsigned long long)checksum,
               (long long)prepare,(long long)begin,(long long)end);
        for(auto& x:trace) { printf(" %d %d %d",x.tid,x.core,x.calls); emit(x.a); emit(x.b); }
        require(puts("")>=0 && fflush(stdout)==0);
    }
}
} // namespace
int main() {
    omp_set_dynamic(0);
    cpu_set_t allowed;
    require(sched_getaffinity(0,sizeof(allowed),&allowed)==0);
    int cores[2]={-1,-1};
    for(int i=0,j=0;i<CPU_SETSIZE && j<2;i++) if(CPU_ISSET(i,&allowed)) cores[j++]=i;
    require(cores[1]>=0);
    #pragma omp parallel num_threads(2)
    {
        const int lane=omp_get_thread_num();
        require(omp_get_num_threads()==2 && lane<2);
        cpu_set_t mask;
        CPU_ZERO(&mask); CPU_SET(cores[lane],&mask);
        require(sched_setaffinity(0,sizeof(mask),&mask)==0);
    }
    FILE* f=fopen("/schedule","r");
    require(f!=nullptr);
    int seed,n,distinct;
    char arms[80];
    while(fscanf(f,"%d%d%d%79s",&seed,&n,&distinct,arms)==4)
        run(seed,n,distinct,arms,cores);
    require(feof(f) && !ferror(f) && fclose(f)==0);
    require(omp_pause_resource_all(omp_pause_hard)==0);
    require(puts("Q 1")>=0 && fflush(stdout)==0);
}
