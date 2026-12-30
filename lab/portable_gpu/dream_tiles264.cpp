// CPU-only laboratory program for replaying Q4_K expert strips.
// This translation unit is completed by dream_tiles264.generate().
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

using U = unsigned char;
using Clock = uint64_t;
using Bytes = std::vector<U>;
using Digest = std::array<U,32>;
constexpr int WIDTH=32, LAYERS=3, COUNT=60, K=2048, ROW=8*144;
constexpr int SLOTS=2048;
static_assert(sizeof(int)==4 && sizeof(float)==4 && std::endian::native==std::endian::little);
static_assert(__FLT_EVAL_METHOD__==0 && K==64*32);
extern "C" U *SHA256(const U *,size_t,U *);
static void require(bool ok) { if (!ok) std::abort(); }
static void load(FILE *f,void *data,size_t n) { require(std::fread(data,1,n,f)==n); }
static void send(const void *p,size_t n) { require(std::fwrite(p,1,n,stdout)==n); }
static Digest digest(const float *out,int n) {
    Digest d;
    require(SHA256(reinterpret_cast<const U*>(out),size_t(n)*8*WIDTH*sizeof(float),d.data())==d.data());
    return d;
}

struct ggml_cuda_mm_id_tile_spec { int expert, col_low, col_high, pad; };
#define IM259_FN static inline
// INSERT_OWNER
#undef IM259_FN

struct Panel {
    int index=0, layer=0, tokens=0;
    Bytes ranks, y;
    std::array<int,SLOTS> dst{};
    std::array<ggml_cuda_mm_id_tile_spec,512> specs{};
    int active=0, merged=0;
    void read(FILE *f,int expected) {
        int header[3];
        load(f,header,sizeof header);
        index=header[0];layer=header[1];tokens=header[2];
        require(index==expected && layer>=0 && layer<LAYERS && tokens>=2 && tokens<=256);
        ranks.resize(tokens*8); y.resize(tokens*16*144);
        load(f,ranks.data(),ranks.size()); load(f,y.data(),y.size());
        for (int j=0;j<tokens*8;j++)
            for (int k=j&~7;k<j;k++) require(ranks[j]!=ranks[k]);
        int cursor=0;
        for (int e=0;e<256;e++) {
            int begin=cursor;
            for (int j=0;j<tokens*8;j++) if (ranks[j]==e) dst[cursor++]=j;
            specs[tokens+e]={e,cursor,cursor,0};
            for (int low=begin;low<cursor;low+=8) {
                int high=std::min(cursor,low+8);
                int seam=(low+7)&~7;
                int t=seam<high?seam/8:tokens+e;
                require(t<tokens+256 && specs[t].col_low==specs[t].col_high);
                specs[t]={e,low,high,0};
            }
            active+=(cursor-begin+7)/8;
            merged+=(cursor-begin+15)/16;
        }
        require(cursor==tokens*8 && active>=merged && merged>0);
        // Binding and exact cover are checked even in the timing worker.
        for(int p: {0,1}) {
            int calls=0;
            std::array<int,SLOTS> covered{};
            for(int i=0;i<tokens+256;i++) {
                const auto t=specs[i];
                auto work=p?im259_pick(specs.data(),i,tokens*8):im259_work{t.expert,t.col_low,t.col_high};
                if(work.low==work.high) continue;
                require(work.low>=0 && work.low<work.high && work.high<=cursor && work.high-work.low<=(p?16:8));
                ++calls;
                for(int j=work.low;j<work.high;j++) {
                    int d=dst[j];
                    require(d>=0 && d<cursor && ranks[d]==work.expert && ++covered[d]==1);
                }
            }
            require(calls==(p?merged:active));
            for(int i=0;i<cursor;i++)require(covered[i]==1);
        }
    }
};

static inline float half(const U *p) {
    unsigned short x;
    std::memcpy(&x,p,2);
    return _cvtsh_ss(x);
}
static inline float rounded(float x) { return _cvtsh_ss(_cvtss_sh(x,0)); }
static inline __m256i unpack(const U *p,int g) {
    __m256i x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+16+32*(g/2)));
    if(g%2) x=_mm256_srli_epi16(x,4);
    return _mm256_and_si256(x,_mm256_set1_epi8(15));
}
static inline __m256i partials(__m256i x,const U *bytes) {
    const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(x,y),_mm256_set1_epi16(1));
}
static inline int direct_dot(__m256i x,const U *bytes) {
    auto pairs=partials(x,bytes);
    __m128i sum=_mm_add_epi32(_mm256_castsi256_si128(pairs),_mm256_extracti128_si256(pairs,1));
    sum=_mm_add_epi32(sum,_mm_shuffle_epi32(sum,0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum,_mm_shuffle_epi32(sum,0xb1)));
}
static inline __m256i dot8(const __m256i *x,const U *y) {
    // INSERT_REDUCE
}

static inline void coefficients(const U *p,int g,float& d,float& m) {
    int low=p[4+g%4], mid=p[8+g%4], high=p[12+g%4];
    int scale=g<4?low&63:(low>>6)*16+(high&15);
    int minimum=g<4?mid&63:(mid>>6)*16+(high>>4);
    d=rounded(half(p)*scale);
    m=rounded(-half(p+2)*minimum);
}

static inline void direct(const U *p,const U *const *ys,int live,float *acc,int base) {
    for(int g=0;g<8;g++) {
        float d,m;
        coefficients(p,g,d,m);
        const auto w=unpack(p,g);
        for(int j=0;j<live;j++) {
            const U *b=ys[j]+base+144*(g/4);
            int dot=direct_dot(w,b+16+32*(g%4));
            const U *meta=b+4*(g%4);
            acc[j]+=(d*half(meta))*float(dot);
            acc[j]+=m*half(meta+2);
        }
    }
}

static inline void together(const U *p,const U *const *ys,int live,float *acc,int base) {
    alignas(32) __m256i x[8];
    alignas(32) float d[8],m[8];
    for(int g=0;g<8;g++) {
        x[g]=unpack(p,g);
        coefficients(p,g,d[g],m[g]);
    }
    const auto mask=_mm_setr_epi8(/* INSERT_MASK */);
    const auto sd=_mm256_load_ps(d), sm=_mm256_load_ps(m);
    for(int j=0;j<live;j++) {
        const U *y=ys[j]+base;
        const auto a=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y)),mask);
        const auto b=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y+144)),mask);
        const auto dy=_mm256_cvtph_ps(_mm_unpacklo_epi64(a,b));
        const auto sy=_mm256_cvtph_ps(_mm_unpackhi_epi64(a,b));
        const auto dots=_mm256_cvtepi32_ps(dot8(x,y));
        alignas(32) float products[8],bias[8];
        _mm256_store_ps(products,_mm256_mul_ps(_mm256_mul_ps(sd,dy),dots));
        _mm256_store_ps(bias,_mm256_mul_ps(sm,sy));
        float a0=acc[j];
        // Dot and minimum corrections must reach binary32 in the same order.
        for(int g=0;g<8;g++) { a0+=products[g]; a0+=bias[g]; }
        acc[j]=a0;
    }
}

template<bool pair,bool simd>
[[gnu::noinline]] static int execute(const Panel& panel,const U *weights,float *out) {
    int jobs=0;
    for(int id=0;id<panel.tokens+256;id++) {
        auto t=panel.specs[id];
        const auto range=pair?im259_pick(panel.specs.data(),id,panel.tokens*8):
            im259_work{t.expert,t.col_low,t.col_high};
        int live=range.high-range.low;
        if(!live)continue;
        ++jobs;
        const int *dst=panel.dst.data()+range.low;
        const U *ys[16];
        for(int j=0;j<live;j++)ys[j]=panel.y.data()+(dst[j]/8)*16*144;
        const U *bank=weights+(panel.layer*256+range.expert)*WIDTH*ROW;
        for(int row=0;row<WIDTH;row++) {
            float acc[16]{};
            for(int k=0;k<8;k++) {
                const U *p=bank+row*ROW+k*144;
                if constexpr(simd)together(p,ys,live,acc,k*288);
                else direct(p,ys,live,acc,k*288);
            }
            for(int j=0;j<live;j++)out[dst[j]*WIDTH+row]=acc[j];
        }
    }
    return jobs;
}

using Kernel = int (*)(const Panel&,const U*,float*);
static constexpr Kernel kernels[]={execute<false,false>,execute<true,false>,execute<false,true>,execute<true,true>};
static Clock ticks(clockid_t type) {
    struct timespec spec{};
    require(!clock_gettime(type,&spec));
    return Clock(spec.tv_sec)*1000000000+Clock(spec.tv_nsec);
}

struct Worker {
    Bytes weights=Bytes(LAYERS*256*WIDTH*ROW);
    std::array<Panel,COUNT> list{};
    std::array<float,WIDTH*SLOTS> output{};
    int calls=0;
    void read() {
        auto f=std::fopen("/vectors","rb");
        require(f);
        int prefix[4];
        load(f,prefix,sizeof prefix);
        require(prefix[0]==263 && prefix[1]==COUNT && prefix[2]==WIDTH && prefix[3]==LAYERS);
        load(f,weights.data(),weights.size());
        for(int i=0;i<COUNT;i++)list[i].read(f,i);
        require(std::fgetc(f)==EOF && !std::ferror(f));
        require(!std::fclose(f));
    }
    void test(int i,int arm,int order,int step,int role,int variant) {
        const auto &p=list[i];
        const int length=p.tokens*8*WIDTH;
        std::fill_n(output.data(),length,std::bit_cast<float>(uint32_t(0x7fc00000)));
        const auto kernel=kernels[variant];
        const int first=sched_getcpu();
        Clock values[2]={};
        const bool measured=order>=0;
        Clock wall=0,cpu=0;
        if(measured) {
            wall=ticks(CLOCK_MONOTONIC_RAW);
            cpu=ticks(CLOCK_THREAD_CPUTIME_ID);
        }
        int jobs=kernel(p,weights.data(),output.data());
        if(measured) {
            values[1]=ticks(CLOCK_THREAD_CPUTIME_ID)-cpu;
            values[0]=ticks(CLOCK_MONOTONIC_RAW)-wall;
            require(values[0] && values[1]);
        }
        const int last=sched_getcpu();
        require(first>=0 && first==last);
        require(jobs==(variant%2?p.merged:p.active));
        require(std::all_of(output.begin(),output.begin()+length,[](float x){ return std::isfinite(x); }));
        Digest h=digest(output.data(),p.tokens);
        int info[12]={calls++,p.index,p.tokens,p.layer,arm,order,step,role,variant,jobs,first,last};
        send(info,sizeof info); send(values,sizeof values); send(h.data(),h.size());
    }
    void run(int round) {
        send("IMT264.\n",8);
        int meta[]={round,CHECKED};
        send(meta,sizeof meta);
        constexpr int multipliers[]={1,1,7,11};
        for(int pos=0;pos<COUNT;pos++) {
            int i=(multipliers[round]*pos+13*round)%COUNT;
            // Checked or native warmup. No clock readings.
            for(int arm=0;arm<4;arm++)test(i,arm,-1,-1,-1,arm);
            if(!round)continue;
            for(int j=0;j<3;j++){
                int arm=1+(j+round+pos)%3;
                for(int q=0;q<2;q++){
                    int order=(q+round+pos)%2;
                    for(int step=0;step<3;step++){
                        int role=order && step<2?1-step:step;
                        test(i,arm,order,step,role,role==1?arm:0);
                    }
                }
            }
        }
        require(calls==COUNT*(round?22:4));
        int end[]={calls,264};
        send(end,sizeof end);require(!std::fflush(stdout));
    }
};

int main(int argc,char **argv) {
    require(argc==2 && std::strlen(argv[1])==1);
    const int round=argv[1][0]-'0';
    require(round>=0 && round<=3 && CHECKED==(round==0));
    require((_mm_getcsr()&0xe040u)==0);
    Worker worker;
    worker.read();
    worker.run(round);
}
