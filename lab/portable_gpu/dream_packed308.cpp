// CPU laboratory worker. No model execution and no authority to adopt a kernel.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <sched.h>
#include <vector>

using U=unsigned char;
using Hash=std::array<U,32>;
using Clock=uint64_t;
struct block_q4_Kx8 { uint16_t d[8],dmin[8]; uint8_t scales[96],qs[1024]; };
struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };
struct Pre { int s[8][4]; };
static_assert(std::endian::native==std::endian::little && sizeof(int)==4 && sizeof(long)==8);
static_assert(sizeof(Pre)==128 && __FLT_EVAL_METHOD__==0);
extern "C" U *SHA256(const U *,size_t,U *);
extern "C" void ggml_gemv_q4_K_8x8_q8_K(int,float *,size_t,const void *,const void *,int,int);
extern "C" void quantize_row_q8_K(const float *,void *,int64_t);
static void check(bool ok){ if(!ok)std::abort(); }
static Hash digest(const void *p,size_t n){
    Hash h{};
    check(SHA256(static_cast<const U *>(p),n,h.data())==h.data());
    return h;
}
static void load(FILE *f,void *dst,size_t n){check(std::fread(dst,1,n,f)==n);}
static void writeout(const void *p,size_t n){check(std::fwrite(p,1,n,stdout)==n);}
static void send(const Hash& h){writeout(h.data(),h.size());}
static Clock now(clockid_t type){
    struct timespec t{};
    check(!clock_gettime(type,&t));
    return Clock(t.tv_sec)*1000000000+t.tv_nsec;
}
static inline __m256i im308_header(const uint8_t *p){
    @HEADER@
}

@SOURCE@

constexpr int groups=6,channels=256,per=256,words=8;
using Bank=std::vector<block_q4_Kx8>;
static Bank banks[groups];
static constexpr long bases[groups]={@OFFSETS@};
static constexpr long half=channels*words*144;
static void pack_row(block_q4_Kx8 &out,const U *source,int k){
    uint8_t scales[8][8]{},mins[8][8]{};
    for(int r=0;r<8;r++){
        const U *p=source+(8*r+k)*144;
        std::memcpy(&out.d[r],p,2);
        std::memcpy(&out.dmin[r],p+2,2);
        for(int i=0;i<16;i++)std::memcpy(out.qs+64*i+8*r,p+16+i*8,8);
        for(int g=0;g<8;g++){
            int a=p[4+g%4],b=p[8+g%4],c=p[12+g%4];
            scales[g][r]=g<4?a&63:(a/64)*16+c%16;
            mins[g][r]=g<4?b&63:(b/64)*16+c/16;
        }
    }
    for(int g=0;g<8;g++)
        for(int i=0;i<4;i++){
            int low=scales[g][4+i],high=mins[g][4+i];
            out.scales[g*12+i]=scales[g][i]+(low/16)*64;
            out.scales[g*12+i+4]=mins[g][i]+(high/16)*64;
            out.scales[g*12+i+8]=low%16+(high%16)*16;
        }
}
static void weights(){
    auto f=std::fopen("/prior","rb");
    check(f && !std::fseek(f,0,SEEK_END) && std::ftell(f)==3073228608L);
    std::vector<U> src(half*per);
    for(int b=0;b<groups;b++){
        auto &bank=banks[b];
        bank.resize(per*channels);
        for(int e=0;e<per;e++){
            check(!std::fseek(f,bases[b]+(2*e+(b/2+b%2)%2)*half,SEEK_SET));
            load(f,src.data()+e*half,half);
            for(int col=0;col<channels;col+=8)
                for(int k=0;k<8;k++)pack_row(bank[e*channels+col+k],src.data()+e*half+col*8*144,k);
        }
        send(digest(src.data(),src.size()));
        send(digest(bank.data(),bank.size()*sizeof(block_q4_Kx8)));
    }
    check(!std::fclose(f));
}

struct Panel {
    int index=0,projection=0,n=0,packets=0;
    int start[257]{},slots[1024]{};
    std::vector<U> ids;
    std::vector<block_q8_K> y;
    std::vector<float> golden,output;
    alignas(64) Pre pre[128];
    void read(FILE *f,int i,int p,int tokens){
        index=i;projection=p;n=tokens;
        ids.resize(n*8);
        load(f,ids.data(),ids.size());
        std::vector<float> x(n*2048);
        load(f,x.data(),x.size()*sizeof(float));
        y.resize(n*8);
        golden.resize(n*8*channels);
        output.resize(golden.size());
        std::fill(golden.begin(),golden.end(),std::bit_cast<float>(uint32_t(0x7fc00000)));
        for(int token=0;token<n;token++){
            quantize_row_q8_K(x.data()+token*2048,y.data()+token*8,2048);
            for(int j=0;j<8;j++)
                for(int k=0;k<j;k++)check(ids[token*8+j]!=ids[token*8+k]);
        }
        int cursor=0;
        for(int e=0;e<256;e++){
            start[e]=cursor;
            for(int s=0;s<n*8;s++)if(ids[s]==e){
                slots[cursor++]=s;
                ggml_gemv_q4_K_8x8_q8_K(2048,golden.data()+s*channels,0,
                    banks[p].data()+e*channels,y.data()+(s/8)*8,1,channels);
            }
            packets+=(cursor-start[e]+2)/3;
        }
        start[256]=cursor;
        check(cursor==8*n && packets>0);
        check(std::all_of(golden.begin(),golden.end(),[](float v){return std::isfinite(v);}));
        float spot[16];
        for(int j=0;j<16;j++)spot[j]=golden[((index*37+j*71+5)%cursor)*channels+(index*89+j*29+3)%256];
        int header[]={i,p,n,packets,sched_getcpu()};
        writeout(header,sizeof header);
        send(digest(ids.data(),ids.size()));
        send(digest(x.data(),x.size()*sizeof(float)));
        send(digest(y.data(),y.size()*sizeof(block_q8_K)));
        send(digest(spot,sizeof spot));
        send(digest(golden.data(),golden.size()*sizeof(float)));
    }
};

template<int arm>
[[gnu::noinline]] static int execute(Panel& data) {
    if constexpr(arm&2){
        for(int i=0;i<data.n;i++){
            for(int k=0;k<8;k++){
                const auto *s=data.y[i*8+k].bsums;
                const auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
                const auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(s+8));
                const auto sums=_mm_hadd_epi16(a,b);
                std::memcpy(data.pre[i].s[k],&sums,sizeof sums);
            }
        }
    }
    int calls=0;
    const auto *base=banks[data.projection].data();
    for(int e=0;e<256;e++){
        const auto *x=base+e*channels;
        int stop=data.start[e+1];
        for(int pos=data.start[e];pos<stop;){
            const int take=im111_sizes[stop-pos];
            check(0<take && take<=3 && take+pos<=stop);
            float *dst[3];
            const block_q8_K *y[3];
            const Pre *aux[3];
            for(int j=0;j<take;j++){
                const int s=data.slots[pos+j];
                y[j]=data.y.data()+s/8*8;
                dst[j]=data.output.data()+s*channels;
                aux[j]=data.pre+s/8;
            }
            if constexpr(arm==0)im111_dispatch(take,x,y,dst);
            @DISPATCH@
            ++calls;
            pos+=take;
        }
    }
    return calls;
}

using Path=int(*)(Panel&);
static constexpr Path functions[]={execute<0>,execute<1>,execute<2>,execute<3>,execute<4>,execute<5>,execute<6>,execute<7>};
static int serial=0;
static void test(Panel& p,int arm,int order,int step,int role,int variant){
    std::fill(p.output.begin(),p.output.end(),std::bit_cast<float>(uint32_t(0x7fc00000)));
    const int first=sched_getcpu();
    const auto fn=functions[variant];
    Clock tick[2]{},wall=0,cpu=0;
    if(order>=0){wall=now(CLOCK_MONOTONIC_RAW);cpu=now(CLOCK_THREAD_CPUTIME_ID);}
    const int count=fn(p);
    if(order>=0){tick[1]=now(CLOCK_THREAD_CPUTIME_ID)-cpu;tick[0]=now(CLOCK_MONOTONIC_RAW)-wall;}
    const int last=sched_getcpu();
    check(count==p.packets && first==last && first>=0);
    check(std::memcmp(p.output.data(),p.golden.data(),p.output.size()*sizeof(float))==0);
    int h[]={serial++,p.index,p.n,p.projection,arm,order,step,role,variant,count,first,last};
    writeout(h,sizeof h);writeout(tick,sizeof tick);
    send(digest(p.output.data(),p.output.size()*sizeof(float)));
}

int main(int argc,char **argv){
    check(argc==3 && !argv[1][1] && !argv[2][1]);
    const int trial=argv[1][0]-'0',part=argv[2][0]-'0';
    check(0<=part && part<4 && 0<=trial && trial<=7 && CHECKED==(trial==0));
    check((_mm_getcsr()&0xe040u)==0);
    writeout("IM308v1\n",8);
    int header[]={trial,part,CHECKED,sched_getcpu()};
    writeout(header,sizeof header);
    weights();
    auto f=std::fopen("/vectors","rb");
    int prefix[4];
    check(f);
    load(f,prefix,sizeof prefix);
    check(prefix[0]==307 && prefix[1]==128 && prefix[2]==256 && prefix[3]==2048);
    std::array<Panel,32> batch;
    for(int i=0;i<128;i++){
        int h[3];load(f,h,sizeof h);
        check(h[0]==i && 0<=h[1] && h[1]<6 && 2<=h[2] && h[2]<=128);
        if(i%4==part)batch[i/4].read(f,i,h[1],h[2]);
        else check(!std::fseek(f,h[2]*(8L+8192L),SEEK_CUR));
    }
    check(std::fgetc(f)==EOF && !std::ferror(f));
    check(!std::fclose(f));
    for(int pos=0;pos<32;pos++){
        // Each panel sees all seven first positions in exactly seven rounds.
        auto &input=batch[(5*pos+13*trial)%32];
        for(int arm=0;arm<8;arm++)test(input,arm,-1,-1,-1,arm);
        if(!trial)continue;
        for(int a=0;a<7;a++){
            const int arm=1+(input.index+trial+a)%7;
            for(int k=0;k<2;k++){
                const int order=(input.index+trial+k)%2;
                for(int step=0;step<3;step++){
                    const int role=order && step<2?1-step:step;
                    test(input,arm,order,step,role,role==1?arm:0);
                }
            }
        }
    }
    check(serial==32*(trial?50:8));
    int tail[]={serial,308,sched_getcpu()};
    writeout(tail,sizeof tail);
    check(!std::fflush(stdout));
}
