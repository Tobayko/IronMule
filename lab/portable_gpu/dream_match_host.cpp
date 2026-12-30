// CPU differential fixture. The generator inserts verified Q4_K helpers at
// the two markers. It never accepts a source patch or invokes a GPU.
#include <cstdint>
#include <cstdio>
#include <cstring>

#define __device__
#define __forceinline__ inline
constexpr int QR4_K = 2, QI8_1 = 8;
struct half2 { _Float16 x, y; };
struct float2 { float x, y; };
static float2 __half22float2(half2 a) { return {float(a.x), float(a.y)}; }
static float __low2float(half2 a) { return a.x; }
struct alignas(4) block_q4_K { half2 dm; uint8_t scales[12], qs[128]; };
struct alignas(4) block_q8_1 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q4_K)==144 && sizeof(block_q8_1)==36);
static int ggml_cuda_dp4a(int a, int b, int c) {
    for (unsigned i=0; i<32; i+=8) {
        c += int8_t(uint32_t(a)>>i)*int8_t(uint32_t(b)>>i);
    }
    return c;
}
// INSERT_FUNCTIONS

static uint32_t rng = 0x684ea1f3u;
static uint32_t draw() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

int main() {
    int checks=0;
    for (int k=0;k<2048;k++) {
        block_q4_K w[4];
        block_q8_1 y[24];
        for (auto &row : w) {
            for (auto &v:row.qs) v=draw();
            for (auto &v:row.scales) v=draw();
            row.dm={_Float16((draw()%187)/128.f), _Float16((draw()%199)/512.f)};
        }
        for (auto &a:y) {
            for (auto &v:a.qs) v=(k==0 ? -128 : k==1 ? 127 : k==2 ? 0 : int8_t(draw()));
            a.ds={_Float16(int8_t(draw())/64.f),_Float16(0)};
        }
        const int kby=8*(k%3);
        for (int kqs=0;kqs<32;kqs+=2) {
            // INSERT_LOAD
            for (int row=0;row<4;row++) {
                float a=vec_dot_q4_K_q8_1(w,&y[kby],row,kqs);
                float b=im_fold_dot(w,u,d8,sums,row,kqs);
                if (std::memcmp(&a,&b,sizeof(a))) return 2;
                ++checks;
            }
        }
    }
    std::printf("%d\n",checks);
    return checks==131072 ? 0 : 1;
}
