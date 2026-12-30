// Isolated arithmetic fixture. Only the bound Python emitter fills the SIMD sites.
#include "repack.h"
#include <immintrin.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <cstdlib>

// @packing

static_assert(sizeof(W)==1152 && sizeof(Y)==2336);
static __m256i unpack(const uint8_t *p, int g) {
    auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    if(g&1) x = _mm256_srli_epi16(x,4);
    return _mm256_and_si256(x,_mm256_set1_epi8(15));
}
static __m256i broadcast(const int8_t *p) {
    int64_t x;
    std::memcpy(&x,p,8);
    return _mm256_set1_epi64x(x);
}
static __m256i factors(const uint8_t *p, int minimum) {
    uint8_t bytes[8];
    for(int k=0;k<4;k++) {
        const auto v = p[4*minimum+k];
        bytes[k] = v&63;
        bytes[4+k] = ((p[8+k]>>(4*minimum))&15) | ((v>>6)<<4);
    }
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes)));
}
struct alignas(64) Output {
    uint32_t left[16];
    float lane[256];
    uint32_t right[16];
};
static constexpr uint32_t GUARD = 0x5a5a5a5a;
static void check(bool b) { if(!b) std::abort(); }

__attribute__((noinline))
static int repair(const W *weight, const block_q8_Kx4 *rows, int active,
                  int columns, int blocks, Output *out) {
    int updates=0;
    const auto ones=_mm256_set1_epi16(1);
    for(int col=0;col<columns;col+=8) {
        __m256 acc_primary[4]{},acc_minimum[4]{};
        for(int b=0;b<blocks;b++) {
            const auto &w=weight[(col/8)*blocks+b];
            const auto &r=rows[b];
            __m256i primary[4]{},minimum[4]{};
            for(int g=0;g<8;g++) {
                const auto scales=factors(w.scales+12*g,0);
                const auto mins=factors(w.scales+12*g,1);
                const auto *q=w.qs+(g/2)*256;
                // @load
                for(int i=0;i<active;i++) {
                    const auto *t=r.qs+128*g+8*i;
                    const auto *s=r.bsums+16*(g/2)+4*i+2*(g%2);
                    const auto sum=_mm256_set1_epi32(int(s[0])+int(s[1]));
                    // @reduce
                }
            }
            const auto d=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.d)));
            const auto dmin=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.dmin)));
            for(int i=0;i<active;i++) {
                const auto yscale=_mm256_set1_ps(r.d[i]);
                // @commit
            }
        }
        for(int i=0;i<active;i++)
            _mm256_storeu_ps(out[i].lane+col,_mm256_sub_ps(acc_primary[i],acc_minimum[i]));
    }
    return updates;
}

static void read_exact(FILE *f, void *p, size_t size) {
    check(std::fread(p,1,size,f)==size);
}
static void verify(const Output *data,int active,int columns) {
    for(int i=0;i<4;i++) {
        for(auto v:data[i].left) check(v==GUARD);
        for(auto v:data[i].right) check(v==GUARD);
        for(int j=(i<active?columns:0); j<256; j++) check(bits(data[i].lane[j])==GUARD);
    }
}
int main() {
    check((_mm_getcsr() & (0x6000|0x8000|0x40))==0);
    FILE *f=std::fopen("/schedule","rb");
    check(f!=nullptr);
    uint32_t count;
    read_exact(f,&count,4);
    check(count && count<=64);
    for(uint32_t id=0;id<count;id++) {
        uint32_t spec[6];
        read_exact(f,spec,sizeof(spec));
        int active=spec[1],columns=spec[2],blocks=spec[3];
        check(spec[0]==id && active>=1 && active<=4 && columns>=8 &&
              columns<=256 && columns%8==0 && blocks>=1 && blocks<=8 &&
              spec[4]<=1 && spec[5]<=1 && (!spec[5]||active==4));
        alignas(64) W weights[256]{};
        alignas(64) Y y[4]{};
        read_exact(f,weights,sizeof(W)*(columns/8)*blocks);
        read_exact(f,y,sizeof(Y)*active);
        int index[4]{};
        for(int i=0;i<active;i++) index[i]=8*i;
        Panel p{};
        p.gather(y,index);
        Output a[4],b[4],aa[4];
        std::memset(a,0x5a,sizeof(a));
        std::memset(b,0x5a,sizeof(b));
        std::memset(aa,0x5a,sizeof(aa));
        auto baseline=[&](Output *out){
            for(int i=0;i<active;i++)
                ggml_gemv_q4_K_8x8_q8_K(blocks*256,out[i].lane,columns,weights,y[i].data(),1,columns);
        };
        if(!spec[4]) baseline(a);
        int updates=repair(weights,p.packed,active,columns,blocks,b);
        if(spec[4]) baseline(a);
        baseline(aa);
        check(updates==active*(columns/8)*blocks);
        for(auto out:{a,b,aa}) verify(out,active,columns);
        if(spec[5])
            ggml_gemm_q4_K_8x8_q8_K(blocks*256,p.result[0],256,weights,p.packed,4,columns);
        std::printf("P %u %d %d %d %u %u %d\n",id,active,columns,blocks,spec[4],spec[5],updates);
        for(int i=0;i<active;i++) {
            std::printf("R %d",i);
            for(int j=0;j<columns;j++){
                std::printf(" %08x %08x %08x",bits(a[i].lane[j]),bits(b[i].lane[j]),bits(aa[i].lane[j]));
                if(spec[5]) std::printf(" %08x",bits(p.result[i][j]));
            }
            std::printf("\n");
        }
    }
    check(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    check(std::fclose(f)==0);
    std::printf("OK %u\n",count);
}
