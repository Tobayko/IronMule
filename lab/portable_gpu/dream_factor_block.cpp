// Included in the independent W8 experiment only. Decode the same 16 bytes
// once per block. Even inactive columns have initialized inputs.
static void shuffled(const Byte *w, Byte *out) {
/* SHUFFLE */
}

static void scalar_fields(const Byte *w, Byte *out) {
    for (int j=0; j<4; ++j) {
        out[j]=w[4+j]&63;
        out[j+4]=(w[4+j]>>6)*16+(w[12+j]&15);
        out[j+8]=w[8+j]&63;
        out[j+12]=(w[8+j]>>6)*16+(w[12+j]>>4);
    }
}

template<bool Packed>
static inline void expand(float scale, const Byte *codes, float *result) {
    if constexpr (Packed) {
        const auto values=_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(load<std::int64_t>(codes)));
        const auto x=_mm256_mul_ps(_mm256_set1_ps(scale),_mm256_cvtepi32_ps(values));
        _mm256_store_ps(result,_mm256_cvtph_ps(_mm256_cvtps_ph(x,0)));
    } else {
        for (int j=0;j<8;++j)
            result[j]=rounded(scale*codes[j]);
    }
}

static void prove_decode() {
    alignas(16) Byte w[16]{}, a[16], b[16];
    for (int j=0;j<=128;++j) {
        std::memset(w, j==128 ? 255 : 0,16);
        if (j<128) w[j/8]=Byte(1u<<(j%8));
        scalar_fields(w,a);
        shuffled(w,b);
        need(std::memcmp(a,b,16)==0);
    }
    alignas(32) float x[8], y[8];
    // Both signs and each six-bit multiplier, including half-rounding ties.
    for (const unsigned short h : {0u,1u,0x03ffu,0x0401u,0x3555u,0x3c01u,0x6111u}) {
        for (const float d : {_cvtsh_ss(h),-_cvtsh_ss(h)}) {
            for (int q=0;q<64;q+=8) {
                for (int k=0;k<8;++k) a[k]=Byte(q+k);
                expand<false>(d,a,x);
                expand<true>(d,a,y);
                need(std::memcmp(x,y,sizeof(x))==0);
            }
        }
    }
}

template<int Mode>
static void factors(const Byte *weight, const Columns<8>& x, float *out) {
    static_assert(Mode>=1 && Mode<=4);
    auto acc=_mm256_setzero_ps();
    for (int block=0;block<8;++block) {
        const auto w=weight+144*block;
        alignas(16) Byte fields[16];
        if constexpr ((Mode-1)&1) shuffled(w,fields);
        else scalar_fields(w,fields);
        alignas(32) float d8[8], m8[8];
        constexpr bool packed=Mode>=3;
        expand<packed>(fp16(w),fields,d8);
        expand<packed>(-fp16(w+2),fields+8,m8);
        for (int j=0;j<8;++j) {
            const int g=8*block+j;
/* DOT */
            const auto d=_mm256_set1_ps(d8[j]);
            const auto m=_mm256_set1_ps(m8[j]);
/* FMA */
        }
    }
    _mm256_store_ps(out,acc);
}

/* DISPATCH */
template<int Mode> static Tally visit(Panel& p, const Action& a) {
    Word blocks=0;
    for (size_t j=0;j<a.table.size();j+=16) {
        const auto b=a.table.data()+j;
        const int e=load<std::int32_t>(b);
        const int lo=load<std::int32_t>(b+4);
        const int hi=load<std::int32_t>(b+8);
        need(e>=0 && e<256 && lo>=0 && lo<=hi && hi<=p.cols && hi-lo<=8);
        need(load<Word>(b+12)==0);
        if (hi>lo) {
            p.tile<8,Mode>(e,lo,hi-lo,-1);
            ++blocks;
        }
    }
    return {Mode,blocks,(Mode==2 || Mode==4) ? blocks : 0,Mode>=3 ? blocks : 0};
}

static Tally apply(Panel& p, const Action& a) {
    switch (a.selector) {
        case 0: return visit<0>(p,a);
        case 1: return visit<1>(p,a);
        case 2: return visit<2>(p,a);
        case 3: return visit<3>(p,a);
        case 4: return visit<4>(p,a);
        default: std::exit(41);
    }
}
