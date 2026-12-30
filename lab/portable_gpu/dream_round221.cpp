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

#include <cstdio>
using W = block_q4_Kx8;
using Y = std::array<block_q8_K,8>;
struct alignas(64) Panel {
    block_q8_Kx4 packed[8];
    float result[4][256];
    void gather(const Y *input, const int *index) {
        for(int b=0;b<8;++b) {
            auto &dst=packed[b];
            for(int j=0;j<4;++j) {
                const auto &src=input[index[j]/8][b];
                dst.d[j]=src.d;
                for(int l=0;l<32;++l)
                    std::memcpy(&dst.qs[32*l+8*j],&src.qs[8*l],8);
                for(int l=0;l<16;++l)
                    dst.bsums[16*(l/4)+4*j+l%4]=src.bsums[l];
            }
        }
        // Keep the entire pack in the GEMV ablation, too.
        asm volatile("" : : "m"(packed) : "memory");
    }
};
static_assert(sizeof(Panel::packed)==4*sizeof(Y));

static uint32_t bits(float v) {
    uint32_t word;
    std::memcpy(&word,&v,4);
    return word;
}
static void inputs(Y *y, int which) {
    for(int i=0;i<4;i++) {
        auto &b=y[i][which?7:0];
        const int sign=which?-1:1;
        b.d=sign*(i==1?-0.125f:-0.1f);
        if (i==2) b.qs[64]=int8_t(sign*(-3));
        else {
            const int step=(i==3)?1:64;
            b.qs[0]=int8_t(sign*(-127));
            b.qs[step]=int8_t(sign*(-3));
            b.qs[2*step]=int8_t(sign*127);
        }
        for(int pos=0;pos<256;pos++) b.bsums[pos/16]+=b.qs[pos];
    }
}
static void run(int which,int swap) {
    alignas(64) static W weights[256]{};
    for(auto &b:weights) {
        for(int c=0;c<8;c++) {
            b.d[c]=0x3c00;
            for(int g=0;g<8;g++) b.scales[g*12+(c<4?c:c+4)]=1;
        }
        std::memset(b.qs,0x11,sizeof(b.qs));
    }
    alignas(64) Y y[4]{};
    inputs(y,which);
    int order[2][4]={{0,8,16,24},{16,24,8,0}};
    auto *index=order[swap];
    Panel p{};
    p.gather(y,index);
    alignas(64) float a[4][256]{},aa[4][256]{};
    auto baseline=[&](float (*out)[256]){
        for(int i=0;i<4;i++)
            ggml_gemv_q4_K_8x8_q8_K(2048,out[i],256,weights,y[index[i]/8].data(),1,256);
    };
    auto packed=[&](){
        ggml_gemm_q4_K_8x8_q8_K(2048,p.result[0],256,weights,p.packed,4,256);
    };
    if(swap){packed();baseline(a);}
    else {baseline(a);packed();}
    baseline(aa);
    for(int i=0;i<4;i++) {
        std::printf("R %d %d %d %d",which,swap,i,index[i]/8);
        for(int j=0;j<256;j++) std::printf(" %08x %08x %08x",bits(a[i][j]),bits(p.result[i][j]),bits(aa[i][j]));
        std::printf("\n");
    }
}
int main() {
    for(int which:{0,1}) for(int swap:{0,1}) run(which,swap);
    return 0;
}
