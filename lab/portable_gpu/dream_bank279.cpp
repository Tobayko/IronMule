// Sandboxed C++20 model of X and Y traffic before the Q4_K GLU epilogue.
// The included primitives are exactly those emitted for the three device layouts.
// This checks addressing and arithmetic, not CUDA execution or elapsed time.
#include <bit>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include "warp.h"

using U = uint32_t;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
static_assert(sizeof(unsigned) == 4 && cases == 72);

static void require(bool ok) {
    if (!ok) std::_Exit(93);
}

struct alignas(16) Q4 {
    U dm, scales[3], bytes[32];
};
static_assert(sizeof(Q4) == 144);
struct Result {
    float split, fused;
};
static_assert(sizeof(Result) == 8);

static Q4 source[2][512][8];
static U packed_y[16][8][36];
static Result response[8][1024];

static const Q4 &weight(int cta, int r, int k) {
    require(0 <= r && r < 128);
    const int row = cta*64 + (r/16)*8 + r%8;
    // The logical banks in the challenge are Gate, Up. The CUDA lanes
    // instead alternate eight rows of Up with eight rows of Gate.
    return source[1 - (r/8)%2][row][k];
}

static float lo(U a) { return _cvtsh_ss(uint16_t(a)); }
static float hi(U a) { return _cvtsh_ss(uint16_t(a>>16)); }
static U unpack(const Q4 &b, int i) {
    const U a = b.scales[(i%2)+(i!=0)] >> (4*(i & (i/2)));
    return (a & 0x0f0f0f0fu) | ((b.scales[i/2] >> (2*(i%2))) & 0x30303030u);
}

struct Left {
    U q[128][8][8];
    U dm[128][8];
};
struct Right {
    U q[8][8][8];
    U ds[8][8];
};

template<class View> static void matrix(Left &out, int cta, int k) {
    constexpr U empty = 0xee7348cdu;
    alignas(16) U tile[View::words];
    unsigned char writes[View::words]{}, reads[View::words]{};
    for (U &v : tile) v = empty;
    auto put = [&](int dst, U x) {
        require(0 <= dst && dst < View::words && !writes[dst]);
        ++writes[dst];
        tile[dst] = x;
    };
    auto get = [&](int pos) -> U {
        require(0 <= pos && pos < View::words && writes[pos] == 1 && !reads[pos]);
        ++reads[pos];
        return tile[pos];
    };
    for (int tid=0; tid<256; ++tid) {
        for (int step=0; step<4; ++step) {
            const int r=View::im275_writer_row(tid,step);
            const int base=View::im275_q(r,tid%8);
            require(base%4 == 0);
            const auto &b=weight(cta,r,k);
            for (int j=0; j<4; ++j) put(base+j,b.bytes[4*(tid%8)+j]);
        }
        const int half=tid%2, r=tid/2;
        const auto &b=weight(cta,r,k);
        const U s=unpack(b,half), m=unpack(b,half+2);
        for (int j=0; j<4; ++j) {
            const float dx=lo(b.dm)*float(uint8_t(s>>(8*j)));
            const float mn=-hi(b.dm)*float(uint8_t(m>>(8*j)));
            const U word=U(_cvtss_sh(dx,0)) | (U(_cvtss_sh(mn,0))<<16);
            put(View::im275_dm(r,4*half+j),word);
        }
    }
    // A word in register l of lane t comes from the address supplied
    // by a different lane. The lower two bits of t select a 32-bit word.
    for (int warp=0; warp<8; ++warp)
        for (int pair=0; pair<4; ++pair)
            for (int t=0; t<32; ++t)
                for (int l=0; l<4; ++l) {
                    const int r=warp*16+t/4+8*(l%2);
                    const int j=t%4+4*(l/2);
                    const int provider=t/4+8*l;
                    const int base=View::im275_fragment(warp,provider,pair);
                    require(base%4 == 0);
                    const U word=get(base+t%4);
                    require(weight(cta,r,k).bytes[8*pair+j]==word);
                    const U a=View::im275_expand(word,0);
                    const U b=View::im275_expand(word,1);
                    require((a | (b<<4))==word && ((a|b)&0xf0f0f0f0u)==0);
                    out.q[r][2*pair][j]=a;
                    out.q[r][2*pair+1][j]=b;
                }
    for (int r=0; r<128; ++r)
        for (int g=0; g<8; ++g)
            out.dm[r][g]=get(View::im275_dm(r,g));
    int holes=0;
    for (int i=0; i<View::words; ++i) {
        require(writes[i]==reads[i]);
        if (!writes[i]) {
            require(tile[i]==empty);
            ++holes;
        }
    }
    require(holes==View::words-5120);
}

static void activations(Right &out, int live, int k) {
    alignas(16) U y[576];
    for (int v=0; v<144; ++v) {
        const int part=v/72, col=v%72;
        for (int t=0; t<4; ++t)
            y[4*v+t]=col<9*live ? packed_y[2*k+part][col/9][4*(col%9)+t] : 0u;
    }
    bool seen[576]{};
    auto get=[&](int at) {
        require(0<=at && at<576 && !seen[at]);
        seen[at]=true;
        return y[at];
    };
    for (int g=0; g<8; ++g) {
        const int a=288*(g/4);
        for (int j=0; j<8; ++j) {
            out.ds[j][g]=get(a+36*j+g%4);
            require(j<live || !out.ds[j][g]);
        }
        for (int t=0; t<32; ++t)
            for (int l=0; l<2; ++l) {
                const int j=t/4, i=4*l+t%4;
                out.q[j][g][i]=get(a+4+8*(g%4)+36*j+i);
                require(j<live || !out.q[j][g][i]);
            }
    }
    for (bool b : seen) require(b);
}

static int product(const U *x, const U *y) {
    int sum=0;
    for (int i=0; i<8; ++i)
        for (int shift=0; shift<32; shift+=8) {
            const int a=uint8_t(x[i]>>shift);
            const int b=std::bit_cast<int8_t>(uint8_t(y[i]>>shift));
            require(a<=15 && b!=-128);
            sum+=a*b;
        }
    require(-60960<=sum && sum<=60960);
    return sum;
}

static void project(int live) {
    std::memset(response,0,sizeof(response));
    bool completed[8][1024]{};
    for (int k=0; k<8; ++k) {
        Right y{};
        activations(y,live,k);
        for (int cta=0; cta<8; ++cta) {
            Left x{}, check{};
            matrix<packed>(x,cta,k);
            matrix<separate>(check,cta,k);
            require(!std::memcmp(&x,&check,sizeof(x)));
            matrix<permuted>(check,cta,k);
            require(!std::memcmp(&x,&check,sizeof(x)));
            for (int warp=0; warp<8; ++warp)
                for (int t=0; t<32; ++t) {
                    auto row=[&](int l){return warp*16+t/4+8*(l/2);};
                    auto col=[&](int l){return 2*(t%4)+l%2;};
                    for (int l=0; l<4; ++l) {
                        const int r=row(l), j=col(l);
                        const int rx=row(row_read[row_use[l]]);
                        const int jy=col(column_read[column_use[l]]);
                        require(rx==r && jy==j);
                        const int dest=64*cta+8*warp+t/4+(l<2 ? 512 : 0);
                        if (!k) {
                            require(!completed[j][dest]);
                            completed[j][dest]=true;
                        }
                        auto &out=response[j][dest];
                        for (int g=0; g<8; ++g) {
                            const int dot=product(x.q[r][g],y.q[j][g]);
                            const U dm=x.dm[rx][g], ds=y.ds[jy][g];
                            const float a=lo(dm)*lo(ds), b=hi(dm)*hi(ds);
                            out.split+=a*float(dot);
                            out.split+=b;
                            out.fused=std::fma(a,float(dot),out.fused);
                            out.fused+=b;
                        }
                        require(std::isfinite(out.split) && std::isfinite(out.fused));
                        if (j>=live) require(out.split==0 && out.fused==0);
                    }
                }
        }
    }
    for (auto &row : completed) for (bool b : row) require(b);
}

int main() {
    auto *f=std::fopen("/vectors","rb");
    require(f && std::fegetround()==FE_TONEAREST);
    auto take=[&](void *p,size_t n){require(std::fread(p,1,n,f)==n);};
    U prefix[2]{};
    take(prefix,sizeof(prefix));
    require(!std::memcmp(prefix,"IM78",4) && prefix[1]==cases);
    for (int i=0; i<cases; ++i) {
        U live=0;
        take(&live,4);
        require(0<live && live<=8);
        take(source,sizeof(source));
        std::memset(packed_y,0xff,sizeof(packed_y));
        for (auto &slab : packed_y) take(slab,144*live);
        project(int(live));
        require(std::fwrite(response,sizeof(response[0]),live,stdout)==live);
    }
    require(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    require(std::fclose(f)==0 && std::fflush(stdout)==0);
    return 0;
}
