// Body for one lowering of a transposed 16-row Q4_K word bank. Each lane
// owns one result, so no horizontal floating-point reduction is needed.
#pragma GCC push_options
#pragma GCC target("@ISA@")
namespace @SPACE@ {
using I = __m@BITS@i;
using V = __m@BITS@;
constexpr int rows = @ROWS@;
static inline I word(const U *p) {
    I v;
    std::memcpy(&v,p,sizeof v);
    return v;
}
static inline I broadcast(const U *p) {
    int x;
    std::memcpy(&x,p,4);
    return _mm@BITS@_set1_epi32(x);
}
static inline I mask(I v,int x) { return _mm@BITS@_and_si@BITS@(v,_mm@BITS@_set1_epi32(x)); }
static inline I merge(I a,I b) { return _mm@BITS@_or_si@BITS@(a,b); }
static inline I shift(I v,int bits) { return @SHR@; }
static inline V integer(I v) { return @FLOAT@; }
static inline V halfword(I v) { return @BASE@; }
static inline V narrow(V v) { return @ROUND@; }
static inline I add(I acc,I x,I y) { return @MAC@; }
static inline V scale(V d,I packed,int bit) {
    return narrow(d * integer(mask(shift(packed,bit),63)));
}

template<int count>
static inline void strip(const U *bank, const U *const *ys, const int *dst, float *out) {
    for(int row=0;row<WIDTH;row+=rows) {
        const U *stripe=bank+(row/16)*(16*ROW)+(row%16)*4;
        V acc[count]{};
        for(int k=0;k<8;k++) {
            const U *p=stripe+k*144*16;
            const I h0=word(p),h1=word(p+64),h2=word(p+128),h3=word(p+192);
            const V d=halfword(mask(h0,65535));
            const V m=halfword(_mm@BITS@_xor_si@BITS@(shift(h0,16),_mm@BITS@_set1_epi32(32768)));
            @GATHER@
            for(int pair=0;pair<4;pair++) {
                const int bit=(pair%2)*16;
                const I sd=(pair<2?s0:s1),sm=(pair<2?m0:m1);
                const U *x=p+256+pair*512;
                I lo[count]{},hi[count]{};
                const int yoff=288*k+144*(pair/2);
                for(int piece=0;piece<8;piece++) {
                    const I both=word(x+piece*64);
                    const I a=mask(both,0x0f0f0f0f),b=mask(shift(both,4),0x0f0f0f0f);
                    @DOTS@
                }
                const V d0=scale(d,sd,bit),m_0=scale(m,sm,bit);
                const V d1=scale(d,sd,bit+8),m_1=scale(m,sm,bit+8);
                for(int j=0;j<count;j++) {
                    const U *meta=ys[j]+yoff+8*(pair%2);
                    // Preserve every half round and the original add sequence.
                    acc[j]+=(d0*half(meta))*integer(lo[j]);
                    acc[j]+=m_0*half(meta+2);
                    acc[j]+=(d1*half(meta+4))*integer(hi[j]);
                    acc[j]+=m_1*half(meta+6);
                }
            }
        }
        for(int j=0;j<count;j++)std::memcpy(out+dst[j]*WIDTH+row,&acc[j],sizeof(V));
    }
}

template<int limit>
[[gnu::noinline]] static int compute(const Panel& panel,const U *weights,float *out) {
    int jobs=0;
    for(int i=0;i<panel.tokens+256;i++) {
        const auto t=panel.specs[i];
        const int live=t.col_high-t.col_low;
        if(!live)continue;
        ++jobs;
        const int *dst=panel.dst.data()+t.col_low;
        const U *ys[8];
        for(int j=0;j<live;j++)ys[j]=panel.y.data()+(dst[j]/8)*16*144;
        const U *bank=weights+(panel.layer*256+t.expert)*WIDTH*ROW;
        int pos=0;
        @COVER@
    }
    return jobs;
}
}
#pragma GCC pop_options
