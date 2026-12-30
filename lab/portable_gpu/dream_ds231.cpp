// CPU simulation only. Replay each lane to its next shuffle, capture all 32,
// then replay with that exchange resolved. No GPU execution or timing labels.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfenv>
#include <vector>
#include <immintrin.h>

extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
static void require(bool b){ if(!b) std::abort(); }
#define __global__
#define __device__
#define __forceinline__ inline
// Any dispatch into the separate D2S6 layout invalidates this simulation.
struct half {uint16_t bits;void operator=(float) { std::abort(); }};
using half2=uint32_t;
struct alignas(4) char4 {int8_t x,y,z,w;};
struct alignas(16) float4 {float x,y,z,w;};
struct alignas(16) int4 {int x,y,z,w;};
struct Index {int x,y,z;};
static Index blockIdx,blockDim,threadIdx,gridDim;
static float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
static char4 make_char4(int8_t x,int8_t y,int8_t z,int8_t w){return {x,y,z,w};}
static half2 make_half2(float d,float s){
    return std::bit_cast<uint16_t>(_Float16(d)) | (uint32_t(std::bit_cast<uint16_t>(_Float16(s)))<<16);
}
struct Pause {};
static int pass,step;
static uint32_t sent[6][32];
template<class T> static T ggml_cuda_shfl_xor(T v,int delta,int width) {
    const int j=step++,lane=threadIdx.x%32;
    require(j<=pass && j<6 && width==32 && delta==(4>>(j%3)));
    auto bits=std::bit_cast<uint32_t>(v);
    if(j==pass) {
        sent[j][lane]=bits;
        throw Pause{};
    }
    require(sent[j][lane]==bits);
    return std::bit_cast<T>(sent[j][lane^delta]);
}
template<class F> static void block(F f){
    for(int first=0;first<blockDim.x;first+=32){
        for(pass=0;pass<=6;pass++){
            for(int i=0;i<32;i++){
                threadIdx.x=first+i;
                step=0;
                try {
                    f();
                    require(pass==6 && step==6);
                } catch(Pause &) { require(pass<6 && step==pass+1); }
            }
        }
    }
}

// INSERT_DS4

template<class T> static std::vector<T> load(FILE *f,size_t n){
    std::vector<T> x(n);
    require(std::fread(x.data(),sizeof(T),n,f)==n);
    return x;
}
static void send(const void *p,size_t n){require(std::fwrite(p,1,n,stdout)==n);}
static void edge(const void *p,size_t n){
    auto b=static_cast<const unsigned char *>(p);
    for(size_t i=0;i<n;++i) require(b[i]==0xa5);
}
static void run(FILE *f,int tokens,int padded,int real,bool scatter) {
    int rows=tokens*8,inputs=scatter?tokens:rows;
    auto ids=load<int32_t>(f,rows);
    auto src=load<float>(f,inputs*real);
    std::vector<int> seen(rows);
    for(auto i:ids) require(i>=0 && i<rows && seen[i]++==0);
    int count=padded/128*rows;
    std::vector<block_q8_1_mmq> result(count+2);
    std::memset(result.data(),0xa5,result.size()*144);
    blockDim={128,1,1};
    gridDim={inputs,padded/512,1};
    for(int i=0;i<inputs;i++)for(int j=0;j<gridDim.y;j++){
        blockIdx={i,j,0};
        block([&]{
            auto fn=scatter?im_scatter:im_indexed;
            fn(src.data(),ids.data(),result.data()+1,real,real,real,0,padded,rows,1,8);
        });
    }
    edge(&result.front(),144);
    edge(&result.back(),144);
    for(int i=1;i<=count;i++){
        unsigned char digest[32];
        require(SHA256((const unsigned char*)&result[i],144,digest)==digest);
        send(digest,32);
    }
}
int main(){
    require((_mm_getcsr()&(0x6000|0x8000|0x40))==0);
    FILE *f=std::fopen("/schedule","rb");
    require(f && std::feclearexcept(FE_ALL_EXCEPT)==0);
    send("DS4v231\n",8);
    run(f,110,2048,2048,true);
    run(f,110,512,512,false);
    run(f,17,512,260,true);
    run(f,17,512,132,false);
    auto src=load<float4>(f,8*64);
    alignas(16) int4 output[146];
    std::memset(output,0xa5,sizeof output);
    blockDim={64,1,1};
    gridDim={8,1,1};
    for(int i=0;i<8;i++){
        blockIdx={i,0,0};
        block([&]{im_few_store(src.data(),output+1);});
    }
    edge(output,16);
    edge(output+145,16);
    send(output+1,144*16);
    require(std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW)==0);
    require(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    require(std::fclose(f)==0);
    send("DONE231\n",8);
    require(std::fflush(stdout)==0);
}
