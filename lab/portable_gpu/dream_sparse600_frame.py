"""Fixed C++20 harness for the packed integer operator, never a service.

The one-expert frame supplies only the two local weight banks and one or
two columns. The virtual extents mirror the full kernel so a translation
can check every address before loading any byte.
"""

HARNESS = r"""
#include <immintrin.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(unsigned)==4 && sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
#define IM599_FN static inline
struct alignas(16) uint4 { unsigned x,y,z,w; };
struct float2 { float x,y; };
struct Answer {
    float gate,up;
    bool written=false;
    void operator=(float2 v) {
        if(written || !std::isfinite(v.x) || !std::isfinite(v.y)) std::abort();
        written=true;
        gate=v.x; up=v.y;
    }
};
static void require(bool ok) {
    if(!ok) std::abort();
}
static constexpr int columns=2048, expert_bytes=512*8*144;
alignas(16) static char weights[2][256*expert_bytes];
alignas(16) static int activation[16*columns*36];
static Answer answer[columns*512];
static unsigned fetched[1152],visits[1152];
static int origin;
static int block_row;
static int depth;
static unsigned sends,reads,words;
static const unsigned absent=0xffffffffu;
static constexpr uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d) {
    return {a,b,c,d};
}
static float2 ggml_cuda_op_glu_single(int op,float gate,float up,float limit) {
    require(op==1 && limit==0);
    return {gate,up};
}
IM599_FN float __fmaf_rn(float a,float b,float c) { return std::fma(a,b,c); }
IM599_FN float __fmul_rn(float a,float b) { return a*b; }
IM599_FN float half_float(unsigned x) { return _cvtsh_ss(static_cast<unsigned short>(x)); }
IM599_FN float rounded(float a) { return half_float(_cvtss_sh(a,_MM_FROUND_TO_NEAREST_INT)); }
IM599_FN float2 metadata(unsigned p) { return {half_float(p),half_float(p>>16)}; }
IM599_FN float2 scale_pair(unsigned p,unsigned s,unsigned m) {
    const auto h=metadata(p);
    require(s<=63 && m<=63);
    return {rounded(h.x*static_cast<float>(s)),rounded(-h.y*static_cast<float>(m))};
}
IM599_FN int integer_dot(unsigned a,unsigned b,int prior) {
    require(!(a&0xf0f0f0f0u));
    const __m128i x=_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(a)));
    const __m128i y=_mm_cvtepi8_epi32(_mm_cvtsi32_si128(std::bit_cast<int>(b)));
    const __m128i xy=_mm_mullo_epi32(x,y);
    const __m128i lo=_mm_add_epi32(xy,_mm_srli_si128(xy,8));
    return prior+_mm_cvtsi128_si32(_mm_add_epi32(lo,_mm_srli_si128(lo,4)));
}
static void transfer(int *slab,int slot,const char *src,int row,int packet) {
    require(static_cast<unsigned>(row)<128 && static_cast<unsigned>(packet)<9);
    require(static_cast<unsigned>(slot)<1152 && !fetched[slot]);
    const int logical=(row/64);
    const int source=origin*expert_bytes+((block_row+row%64)*8+depth)*144+packet*16;
    require(src==weights[logical]+source && !(reinterpret_cast<uintptr_t>(src)&15));
    fetched[slot]=1+9*row+packet;
    std::memcpy(slab+slot*4,src,16);
    ++sends;
}
static uint4 consume(const int *slab,int slot,int plane_row,int packet) {
    require(static_cast<unsigned>(slot)<1152);
    require(static_cast<unsigned>(plane_row)<128 && static_cast<unsigned>(packet)<9);
    require(fetched[slot]==static_cast<unsigned>(1+9*plane_row+packet));
    ++visits[slot];
    uint4 v;
    std::memcpy(&v,slab+slot*4,16);
    ++reads;
    return v;
}
static uint4 fetch(const int *src,int lane,int low,int ncols,int kb,int column,int live) {
    require(static_cast<unsigned>(column)<static_cast<unsigned>(live) && lane>=0 && lane<18);
    const int which=(kb*2+lane/9)*ncols+low+column;
    require(0<=which && which<16*ncols && src==activation+36*which+4*(lane%9));
    require(!(reinterpret_cast<uintptr_t>(src)&15));
    ++words;
    uint4 v;
    std::memcpy(&v,src,16);
    return v;
}
static float exchange(const float *values,int lane,int active) {
    const int other=lane^16;
    require(other>=0 && other<active && other/32==lane/32);
    return values[other];
}
struct Frame {
    unsigned ncols,expert,low,first,second,width,legacy;
    unsigned labels[16];
};
static_assert(sizeof(Frame)==92);
static void take(FILE *src,void *out,size_t bytes) {
    require(std::fread(out,1,bytes,src)==bytes);
}
static Frame populate(FILE *src) {
    Frame v{};
    take(src,&v,sizeof(v));
    require(v.ncols>=16 && v.ncols<=columns && !(v.ncols%8) && v.expert<256
        && v.width>=1 && v.width<=2 && v.low<=v.ncols-v.width
        && v.first<v.ncols/8+256 && v.second==absent && !v.legacy);
    for(unsigned i=0;i<16;++i) {
        require(i<v.width ? v.labels[i]<v.ncols : v.labels[i]==absent);
    }
    require(v.width==1 || v.labels[0]/8!=v.labels[1]/8);
    origin=static_cast<int>(v.expert);
    for(int dir=1;dir>=0;--dir) take(src,weights[dir]+origin*expert_bytes,expert_bytes);
    for(int i=0;i<16;++i) take(src,activation+36*(i*v.ncols+v.low),v.width*144);
    return v;
}
static void emit(Frame f) {
    for(unsigned col=0;col<f.width;++col) {
        float output[1024];
        for(unsigned r=0;r<512;++r) {
            Answer &value=answer[512*f.labels[col]+r];
            require(value.written);
            output[r]=value.gate;
            output[512+r]=value.up;
            value.written=false;
        }
        require(std::fwrite(output,1,sizeof(output),stdout)==sizeof(output));
    }
}
"""

ENTRY = r"""
using Job=void(*)(Frame,int);
static constexpr Job variants[] = { @JOBS@ };
int main() {
    FILE *src=std::fopen("/vectors","rb");
    require(src);
    unsigned magic, count, mask;
    take(src,&magic,4);take(src,&count,4);take(src,&mask,4);
    require(magic==0x3939534eU && count>=1 && count<=12 && mask>0 && mask<=255);
    for(unsigned j=0;j<count;++j) {
        const Frame f=populate(src);
        for(unsigned k=0;k<8;++k) if((mask>>k)&1u) {
            for(int block=0;block<8;++block) variants[k](f,block);
            emit(f);
        }
    }
    require(std::fgetc(src)==EOF && std::feof(src) && !std::ferror(src));
    require(std::fclose(src)==0 && std::fflush(stdout)==0 && !std::ferror(stdout));
    return 0;
}
"""
