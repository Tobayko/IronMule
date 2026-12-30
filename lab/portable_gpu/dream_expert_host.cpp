// Typed host stand-ins for the exact generated two-row specialization.
#include <cmath>
#include <cstdlib>
#include <limits>

// IM_ARITHMETIC
struct uint3 { uint32_t x,y,z; };
static uint3 make_uint3(unsigned x,unsigned y,unsigned z) { return {x,y,z}; }
static uint32_t fastmodulo(uint32_t n,uint3 fd) {
    const uint32_t hi=uint32_t((uint64_t(n)*fd.x)>>32);
    return n-((hi+n)>>fd.y)*fd.z;
}
constexpr int QK8_1=32, GGML_TYPE_Q4_K=12, GGML_TYPE_NVFP4=40;
using ggml_type=int;
template <int T> struct ggml_cuda_type_traits { static constexpr int qk=256,qi=32; };
constexpr int get_vdr_mmvq(int) { return 2; }
constexpr int ggml_cuda_get_physical_warp_size() { return 32; }
constexpr auto get_vec_dot_q_cuda(int) { return vec_dot_q4_K_q8_1; }
using vec_dot_q_cuda_t=decltype(&vec_dot_q4_K_q8_1);
#define GGML_CUDA_RESTRICT __restrict__
#define GGML_UNUSED_VARS(...) ((void)0)
static void ggml_cuda_pdl_sync() {}
static void ggml_cuda_pdl_lc() {}
enum ggml_glu_op { GGML_GLU_OP_SWIGLU,GGML_GLU_OP_GEGLU,GGML_GLU_OP_SWIGLU_OAI,GGML_GLU_OP_SWIGLU_CLAMP };
static float ggml_cuda_op_gelu_single(float) { std::abort(); }
static float ggml_cuda_op_swiglu_oai_single(float,float) { std::abort(); }
static float ggml_cuda_op_swiglu_clamp_single(float,float,float) { std::abort(); }

// IM_FUSION

static float reduce_host(const float p[32][4],unsigned lane,int component) {
    float a[32],b[32];
    for (int t=0;t<32;t++) a[t]=p[t][component];
    for (int delta=16;delta>0;delta>>=1) {
        for (int t=0;t<32;t++) b[t]=a[t]+a[t^delta];
        for (int t=0;t<32;t++) a[t]=b[t];
    }
    return a[lane];
}

// IM_SIGNATURE
    const uint3 gridDim{256,8,1};
    for (unsigned c=0;c<gridDim.y;c++) for (unsigned b=0;b<gridDim.x;b++)
    for (unsigned t=0;t<2;t++) {
        const uint3 blockIdx{b,c,0};
        float partials[32][4]{};
        for (unsigned lane=0;lane<32;lane++) {
            const uint3 threadIdx{lane,t,0};
            // IM_BODY
            for (int i=0;i<2;++i) {
                partials[lane][i]=tmp[i];
                partials[lane][2+i]=tmp_gate[i];
            }
        }
        for (unsigned lane=0;lane<2;lane++) {
            const uint3 threadIdx{lane,t,0};
            // IM_PREFIX
            float tmp[2],tmp_gate[2];
            // IM_REDUCE_AND_STORE
        }
    }
}
