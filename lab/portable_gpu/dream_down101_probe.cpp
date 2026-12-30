// Host-only harness. The generator inserts the pinned upstream CUDA scheduling
// body and actual variant predicates. There is no GPU arithmetic or timing.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using std::min;
using u = uint32_t;
struct uint2 { u x, y; };
struct uint3 { u x, y, z; };
struct ggml_cuda_mm_id_tile_spec { int expert, col_low, col_high, padding; };
struct block_q8_1_mmq { int words[36]; };
constexpr int GGML_TYPE_Q5_K=13, GGML_TYPE_NVFP4=99, GGML_PREC_Q8=30;
constexpr bool ggml_cuda_mmq_get_stream_k(int, int, bool, int) { return true; }
constexpr int ggml_cuda_mmq_get_K_vram(int, int, bool, int) { return 256; }
static uint2 fast_div_modulo(u x, uint3 d) { return {x/d.z,x%d.z}; }
static u fastmodulo(u x, uint3 d) { return x%d.z; }
static u fastdiv(u x, uint3 d) { return x/d.z; }

struct Args {
    int type_x=13, ncols_x=512, nrows_x=2048, nrows_dst=2048;
    int nchannels_x=256, nchannels_y=1, nsamples_x=1, nsamples_y=1;
    int stride_row_x=2, stride_channel_x=4096, stride_sample_x=1048576;
    int stride_channel_y=1152, stride_channel_dst=16384;
    int64_t stride_sample_y, stride_sample_dst, ncols_dst, ncols_y, ntj;
    int J_best;
    bool ids_dst=true, tile_spec=true, x=true, y=true, dst=true, y_scale=false;
    struct { bool gate=false, x_scale=false, gate_scale=false; } fusion;
};
struct Config { bool stream_k=true; int I=128, J=8, K_vram=256, nthreads=256; };

// Return a mask of the isolated ablations that would select the direct path.
static int dispatch(int n, int change) {
    int type=13, prec_src1=30, cc=860, nsm=84, warp_size=32;
    int J=n==298 ? 16 : 8, nti=16, ntzw=1, k_chunks=2;
    bool fallback=false, has_fusion=false;
    Args args;
    Config config;
    config.J=args.J_best=J;
    args.ncols_y=args.ncols_dst=int64_t(n)*8;
    args.ntj=(args.ncols_dst+J-1)/J+256;
    int ntiles_dst=args.ntj*nti;
    int tiles_efficiency_percent=100*ntiles_dst/(nsm*((ntiles_dst+nsm-1)/nsm));
    args.stride_sample_y=int64_t(n)*1152;
    args.stride_sample_dst=int64_t(n)*16384;
    /* MUTATIONS */
    /* PREDICATES */
}

static int lane, barriers, count, slot;
static int expect_x, expect_y, expect_dst, expect_width, expect_stride;
static void __syncthreads() { ++barriers; }

// Record all scheduling arguments at the boundary before the first MMA.
// Each thread is run separately. Only the ID it wrote may be read here.
template<int type, int J, bool fallback, bool fixup, int precision, bool fusion>
void mul_mat_q_process_tile(int,int,int ox,int oy,const int *ids,int od,int,
        const float*,int,float,const float*,const float*,int stride,int cols,
        int pitch,int last,int width,int begin,int end) {
    static_assert(!fallback && !fixup && !fusion && type==13 && precision==30);
    assert(++count==1 && lane<J && ids[lane]==slot);
    assert(ox==expect_x && oy==expect_y && od==expect_dst);
    assert(stride==2 && cols==expect_stride && pitch==2048 && last==2047-od);
    assert(width==expect_width && begin==0 && end==2);
}

template<int J, bool force_tiling>
void schedule(uint3 blockIdx, uint3 gridDim, const int *ids_dst,
        const ggml_cuda_mm_id_tile_spec *tile_spec, int slots, u columns) {
    const uint3 threadIdx={u(lane),0,0};
    constexpr int type=13, warp_size=32, nwarps=8, qk=256, I=128, prec_src1=30;
    constexpr bool fallback=false, has_fusion=false;
    const uint3 blocks_per_ne00={0,0,2}, ntj={0,0,columns};
    const uint3 channel_ratio={0,0,1}, nchannels_y=channel_ratio,
                sample_ratio=channel_ratio, nsamples_y=channel_ratio;
    const int nrows_x=2048, ncols_dst=slots, stride_row_x=2, ncols_y=slots, stride_col_dst=2048;
    const int stride_channel_x=4096, stride_channel_y=1152, stride_channel_dst=16384;
    const int stride_sample_x=1048576, stride_sample_y=144*slots, stride_sample_dst=2048*slots;
    const int x=0,x_gate=0,y=0,dst=0,tmp_fixup=0,glu_op=0;
    const float *y_scale=nullptr,*x_scale=nullptr,*gate_scale=nullptr;
    const float glu_limit=0;
    /* DEVICE_SCHEDULER */
    // A residual partial-K region would have entered the fixup path.
    std::abort();
}

template<int J>
void verify(int n) {
    int slots=n*8;
    u columns=256+slots/J;
    std::vector<ggml_cuda_mm_id_tile_spec> ts(columns);
    std::vector<int> dest(slots+J-1,-1);
    std::vector<unsigned char> expert(slots), seen(slots);
    assert(std::fread(expert.data(),1,slots,stdin)==size_t(slots));
    assert(std::fread(dest.data(),4,slots,stdin)==size_t(slots));
    assert(std::fread(ts.data(),16,columns,stdin)==columns);
    int live=0, active=0, empty=0, pad=0;
    for (u x=0;x<columns;++x) {
        const auto &t=ts[x];
        assert(0<=t.expert && t.expert<256 && t.padding==0);
        assert(0<=t.col_low && t.col_low<=t.col_high && t.col_high<=slots);
        expect_width=t.col_high-t.col_low;
        assert(expect_width<=J);
        if (expect_width) {
            ++live;
            assert(t.col_low+J<=slots+J-1);
            for (int i=t.col_low;i<t.col_high;++i) {
                int k=dest[i];
                assert(k>=0 && k<slots && !seen[k]++ && expert[k]==t.expert);
            }
        }
        for (u row=0; row<16; ++row) {
            if (expect_width) ++active; else ++empty;
            expect_x=t.expert*4096 + row*256;
            expect_y=t.col_low*36;
            expect_dst=row*128;
            expect_stride=slots;
            for (lane=0;lane<J;++lane) {
                slot=expect_width ? dest[t.col_low+lane] : -1;
                if (expect_width && slot<0) ++pad;
                count=barriers=0;
                schedule<J,false>({row*columns+x,0,0},{16*columns,1,1},dest.data(),ts.data(),slots,columns);
                assert(count==(expect_width>0) && barriers==(expect_width ? 3 : 1));
                count=barriers=0;
                schedule<J,true>({x,row,0},{columns,16,1},dest.data(),ts.data(),slots,columns);
                assert(count==(expect_width>0) && barriers==(expect_width ? 2 : 1));
            }
        }
    }
    for (int v:seen) assert(v==1);
    std::printf("%d %d %d %d %d\n",n,live,active,empty,pad);
}

int main() {
    int controls=0,mutants=0;
    for(int n=1;n<=512;++n) {
        int mask=n==298 ? 12 : (n==55 || n==26 ? 10 : 0);
        assert(dispatch(n,0)==mask);
        ++controls;
        if(mask) for(int i=1;i<= /* COUNT */ ;++i) {
            assert(dispatch(n,i)==0);
            ++mutants;
        }
    }
    std::printf("%d %d\n",controls,mutants);
    int n;
    while(std::fread(&n,4,1,stdin)==1) {
        assert(n==298 || n==26 || n==55);
        if(n==298) verify<16>(n); else verify<8>(n);
    }
    assert(std::feof(stdin));
}
