// Sanitized C++20 projection of the frozen CUDA operand transformations.
// One process per placement. No timer, GPU, weights file or answer oracle.
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

using U = uint32_t;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
static_assert(sizeof(unsigned) == 4);
static void require(bool ok) {
    if (!ok) std::_Exit(93);
}

struct alignas(16) Q4 {
    U dm, scales[3], bytes[32];
};
static_assert(sizeof(Q4) == 144);
struct Header293 { U base, sc, mn; };
struct Result { float split, fused; };
struct uint4 { U x, y, z, w; };
struct float2 { float x, y; };
using half2 = U;
static_assert(sizeof(Result) == 8);
static float lo(U a) { return _cvtsh_ss(uint16_t(a)); }
static float hi(U a) { return _cvtsh_ss(uint16_t(a >> 16)); }
static U __ushort_as_half(uint16_t x) { return x; }
static U __halves2half2(U a, U b) { return a | (b << 16); }
static float2 __half22float2(U x) { return {lo(x), hi(x)}; }
static uint4 make_uint4(U a, U b, U c, U d) { return {a, b, c, d}; }

static Q4 source[2][512][8];
static U packed_y[16*8*36];
static Result response[8][1024];

static const Q4 &weight(int cta, int r, int k) {
    require(0 <= r && r < 128);
    const int row = cta*64 + (r/16)*8 + r%8;
    return source[1 - (r/8)%2][row][k];
}

template<int Count> struct Shared {
    U words[Count]{};
    bool written[Count]{}, used[Count]{};

    void put(int p, U x) {
        require(0 <= p && p < Count && !written[p]);
        words[p] = x;
        written[p] = true;
    }
    void put_pair(int p, float2 v) {
        require(p % 2 == 0);
        put(p, std::bit_cast<U>(v.x));
        put(p+1, std::bit_cast<U>(v.y));
    }
    U get(int p) {
        require(0 <= p && p < Count && written[p] && !used[p]);
        used[p] = true;
        return words[p];
    }
    float2 get_pair(int p) {
        require(p % 2 == 0);
        return {std::bit_cast<float>(get(p)), std::bit_cast<float>(get(p+1))};
    }
    void finish(int total) const {
        int n = 0;
        for (int p = 0; p < Count; ++p) {
            require(used[p] == written[p]);
            n += int(used[p]);
        }
        require(n == total);
    }
};

struct Source {
    int k, live;
    bool seen[576]{};
    U read(int at) {
        const int rel = at - 576*k;
        require(0 <= rel && rel < 576 && (rel/36)%8 < live && !seen[rel]);
        seen[rel] = true;
        return packed_y[at];
    }
    uint4 header(int at) {
        require(at%36 == 0);
        return {read(at),read(at+1),read(at+2),read(at+3)};
    }
    void finish() const {
        for (int p = 0; p < 576; ++p)
            require(seen[p] == ((p/36)%8 < live));
    }
};

#include "warp.h"

struct Left {
    U q[128][8][8];
    float2 dm[128][8];
};
struct Right {
    U q[8][8][8];
    float2 ds[8][8];
};

template<class T> static void matrix(Left &out, int cta, int k) {
    Shared<T::pitch*128> shared;
    for (int tid = 0; tid < 256; ++tid) {
        for (int step = 0; step < 4; ++step) {
            const int r = T::im275_writer_row(tid,step);
            const int target = T::im275_q(r,tid%8);
            require(target%4 == 0);
            const auto &b = weight(cta,r,k);
            for (int j = 0; j < 4; ++j)
                shared.put(target+j,b.bytes[4*(tid%8)+j]);
        }
        const int h = tid%2, r = tid/2;
        const auto z = read_im_header293_wide(weight(cta,r,k),h);
        for (int l = 0; l < 4; ++l) {
            const float dx = lo(z.base)*float(uint8_t(z.sc >> (8*l)));
            const float mn = -hi(z.base)*float(uint8_t(z.mn >> (8*l)));
            // Narrow at the original arithmetic boundary, even if the
            // chosen producer immediately widens the result again.
            const U word = U(_cvtss_sh(dx,0)) | (U(_cvtss_sh(mn,0))<<16);
            const int p = T::im275_dm(r,4*h+l);
            if constexpr (T::x) shared.put_pair(2*p,__half22float2(word));
            else shared.put(p,word);
        }
    }
    for (int warp = 0; warp < 8; ++warp)
        for (int pair = 0; pair < 4; ++pair)
            for (int lane = 0; lane < 32; ++lane)
                for (int l = 0; l < 4; ++l) {
                    const int r = warp*16+lane/4+8*(l%2);
                    const int j = lane%4+4*(l/2);
                    const int base = T::im275_fragment(warp,lane/4+8*l,pair);
                    require(base%4 == 0);
                    const U word = shared.get(base+lane%4);
                    require(word == weight(cta,r,k).bytes[8*pair+j]);
                    for (int half = 0; half < 2; ++half)
                        out.q[r][2*pair+half][j]=T::im275_expand(word,half);
                }
    for (int r = 0; r < 128; ++r)
        for (int g = 0; g < 8; ++g) {
            const int p = T::im275_dm(r,g);
            if constexpr (T::x) out.dm[r][g] = shared.get_pair(2*p);
            else out.dm[r][g] = __half22float2(shared.get(p));
        }
    shared.finish(128*(32 + (T::x ? 16 : 8)));
}

template<class T> static void activations(Right &out, int live, int k) {
    Shared<T::ysize> shared;
    Source input{k,live};
    for (int v = 0; v < 256; ++v)
        T::send(input,shared,v,k,live);
    input.finish();
    for (int g = 0; g < 8; ++g) {
        for (int j = 0; j < 8; ++j) {
            out.ds[j][g]=T::coefficient(shared,j,g);
            const auto ds = out.ds[j][g];
            if (j >= live)
                require(!std::bit_cast<U>(ds.x) && !std::bit_cast<U>(ds.y));
        }
        for (int t = 0; t < 32; ++t)
            for (int l = 0; l < 2; ++l) {
                const int j = t/4, i = 4*l+t%4;
                // The supplying lane is distinct from the final consumer.
                const int p = T::supply(g,t,l);
                require(p%4 == 0);
                const U word = shared.get(p+t%4);
                const U expected = j < live ?
                    packed_y[576*k+288*(g/4)+36*j+4+8*(g%4)+i] : 0u;
                require(word == expected);
                out.q[j][g][i] = word;
            }
    }
    shared.finish(512 + (T::y ? 128 : 64));
}

static int product(const U *x, const U *y) {
    int sum = 0;
    for (int i = 0; i < 8; ++i)
        for (int shift = 0; shift < 32; shift += 8) {
            const int a = uint8_t(x[i]>>shift);
            const int b = std::bit_cast<int8_t>(uint8_t(y[i]>>shift));
            require(a <= 15 && b != -128);
            sum += a*b;
        }
    require(-60960 <= sum && sum <= 60960);
    return sum;
}

template<class T> [[gnu::noinline]] static void project(int live) {
    std::memset(response,0,sizeof(response));
    bool completed[8][1024]{};
    for (int k = 0; k < 8; ++k) {
        Right y{};
        activations<T>(y,live,k);
        for (int cta = 0; cta < 8; ++cta) {
            Left x{};
            matrix<T>(x,cta,k);
            for (int warp = 0; warp < 8; ++warp)
                for (int t = 0; t < 32; ++t)
                    for (int l = 0; l < 4; ++l) {
                        const int r = warp*16+t/4+8*(l/2);
                        const int j = 2*(t%4)+l%2;
                        const int dest = 64*cta+8*warp+t/4+(l < 2 ? 512 : 0);
                        if (!k) {
                            require(!completed[j][dest]);
                            completed[j][dest] = true;
                        }
                        auto &out = response[j][dest];
                        for (int g = 0; g < 8; ++g) {
                            const int dot = product(x.q[r][g],y.q[j][g]);
                            const auto dm = x.dm[r][g], ds = y.ds[j][g];
                            const float a = dm.x*ds.x, b = dm.y*ds.y;
                            out.split += a*float(dot);
                            out.split += b;
                            out.fused = std::fma(a,float(dot),out.fused);
                            out.fused += b;
                        }
                        require(std::isfinite(out.split) && std::isfinite(out.fused));
                        if (j >= live)
                            require(out.split == 0 && out.fused == 0);
                    }
        }
    }
    for (auto &row : completed) for (bool b : row) require(b);
}

int main(int argc, char **argv) {
    require(argc == 2 && std::fegetround()==FE_TONEAREST);
    void (*dispatch)(int) = nullptr;
    // IM415_SELECT
    require(dispatch != nullptr);
    auto *f = std::fopen("/vectors","rb");
    require(f != nullptr);
    auto take=[&](void *p,size_t n){ require(std::fread(p,1,n,f)==n); };
    U prefix[2]{};
    take(prefix,sizeof(prefix));
    require(!std::memcmp(prefix,"IM78",4) && prefix[1]==96);
    for (int i = 0; i < 96; ++i) {
        U live = 0;
        take(&live,4);
        require(0 < live && live <= 8);
        take(source,sizeof(source));
        std::memset(packed_y,0xff,sizeof(packed_y));
        for (int slab = 0; slab < 16; ++slab)
            take(packed_y+slab*8*36,144*live);
        dispatch(int(live));
        require(std::fwrite(response,sizeof(response[0]),live,stdout)==live);
    }
    require(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    require(std::fclose(f)==0 && std::fflush(stdout)==0);
    return 0;
}
