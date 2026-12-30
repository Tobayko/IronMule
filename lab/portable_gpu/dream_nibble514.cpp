// Independent host arithmetic contract. This file does not run device code.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <limits>
#include <initializer_list>
#include "candidate.hpp"

namespace {
using U = std::uint32_t;
using N = std::uint64_t;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
void check(bool ok) {
    if (!ok) std::abort();
}
U bits(float v) { return std::bit_cast<U>(v); }
bool agree(float a,float b) { return bits(a)==bits(b); }
float expand(U v) { return _cvtsh_ss(static_cast<unsigned short>(v)); }
float split(float a,float b,float c) { return a*b+c; }

N products=0,positions=0,commute=0,fusions=0,different=0,zeros=0,patterns=0,cancels=0;
N wrong[8]={};
void integers() {
    // All values of the irrelevant neighbour travel in the same word.
    for (U a=0;a<256;++a) for (U r=0;r<256;++r) {
        const int right = r<128 ? int(r) : int(r)-256;
        const int old_low=int(a%16)*right, old_high=int(a/16)*right;
        for (U lane=0;lane<32;++lane) {
            U off=8*(lane%4);
            U z=0xa583c91du ^ (0x03c9b827u*lane);
            U w=(z&~(255u<<off)) | (a<<off);
            const int new_low=candidate::value(w,false,off)*right;
            const int new_high=candidate::value(w,true,off)*right;
            check(new_low==old_low && new_high==old_high*candidate::factor);
            check(std::abs(new_high)*32<=983040);
            if (!lane) {
                const int hi=int(a&0xf0);
                wrong[0]+=(hi>=128?hi-256:hi)*right!=new_high;
                wrong[1]+=hi*int(r)!=new_high;
                wrong[2]+=int(a&0xe0)*right!=new_high;
            }
            ++positions;
        }
        products+=2;
    }
    for (int d=-32*15*128;d<=32*15*127;++d) {
        const int actual=d*candidate::factor;
        check(actual<=975360 && actual>=-983040 && int(float(actual))==actual);
        check(agree(float(actual)*candidate::inverse,float(d)));
    }
}

void scalar(float x,float y) {
    float z=x*y;
    float x1=candidate::correct(x)*y;
    float y1=x*candidate::correct(y);
    check(std::isfinite(z) && agree(x1,y1) && agree(x1,z*candidate::inverse));
    check(double(x)*double(y)==double(z));
    check(double(x1)*double(candidate::factor)==double(z));
    check(z==0 || (std::isnormal(z) && std::isnormal(x1)));
    ++commute;
    zeros+=z==0;
    for (int d : {-61440,-30529,-257,-1,0,1,511,31919,60960}) {
        const float q0=float(d);
        const float q1=float(d*candidate::factor);
        check(agree(z*q0,x1*q1));
        const float rounded=z*q0;
        const float accs[]={0.0f,-0.0f,0x1.34p-16f,-0x1.701p5f,
                             -rounded,std::nextafter(-rounded,0.0f)};
        for (const float acc:accs) {
            const float fused=std::fma(z,q0,acc);
            const float separate=split(z,q0,acc);
            check(agree(fused,std::fma(x1,q1,acc)) && agree(fused,std::fma(y1,q1,acc)));
            check(agree(separate,split(x1,q1,acc)) && agree(separate,split(y1,q1,acc)));
            different+=!agree(fused,separate);
            cancels+=acc!=0 && acc==-rounded;
            ++fusions;
        }
        float accumulator=0x1.104p-6f;
        const float ref=std::fma(z,q0,accumulator);
        wrong[3]+=!agree(ref,std::fma(z,q1,accumulator));
        wrong[4]+=!agree(ref,std::fma(x1*2,q1,accumulator));
        wrong[5]+=!agree(ref,std::fma(z,q1,accumulator)*candidate::inverse);
        float narrow=expand(_cvtss_sh(candidate::correct(x),_MM_FROUND_TO_NEAREST_INT));
        wrong[6]+=!agree(ref,std::fma(narrow*y,q1,accumulator));
        wrong[7]+=!agree(std::fma(x,y,ref),std::fma(x,candidate::correct(y),ref));
    }
}
} // namespace

int main() {
    check((_mm_getcsr()&0xe040u)==0);
    constexpr U edges[]={0,0x8000,1,0x8001,0x03ff,0x83ff,0x0400,0x8400,
                         0x3c00,0xbc00,0x7bff,0xfbff,0x3555,0xb7ff,0x5099,0xc283};
    integers();
    for(U x=0;x<65536;++x) if((x&0x7c00)!=0x7c00) {
        const float a=expand(x);
        check(_cvtss_sh(a,_MM_FROUND_TO_NEAREST_INT)==x);
        ++patterns;
        for(U y:edges) {
            const float b=expand(y);
            scalar(a,b);
            scalar(b,a);
        }
    }
    check(zeros && cancels && different && patterns==63488);
    for(auto count:wrong) check(count);
    const N results[]={patterns,products,positions,commute,zeros,fusions,different,cancels,
                       wrong[0],wrong[1],wrong[2],wrong[3],wrong[4],wrong[5],wrong[6],wrong[7]};
    check(std::fwrite(results,sizeof(results),1,stdout)==1);
    check(!std::fflush(stdout));
}
