// CPU test of the actual Q5_K object. Link only with the recording runtime
// in dream_down101_recorder.cpp. No CUDA execution or driver calls.
#include "ggml-cuda/mmq.cuh"

struct ggml_cuda_graph {};
struct ggml_cuda_stream_context {};
ggml_backend_cuda_context::ggml_backend_cuda_context(int d) : device(d) {}
ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;
struct NoAllocation : ggml_cuda_pool {
    void * alloc(size_t,size_t *) override { std::abort(); }
    void free(void *,size_t) override { std::abort(); }
};
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(
        ggml_backend_cuda_context &,int,int) { return std::make_unique<NoAllocation>(); }
static ggml_cuda_device_info info;
int ggml_cuda_get_device() { return 0; }
const ggml_cuda_device_info & ggml_cuda_info() { return info; }
void ggml_cuda_error(const char *,const char *,const char *,int,const char *) { std::abort(); }
extern "C" void ggml_abort(const char *,int,const char *,...) { std::abort(); }

extern "C" void verify_launch(int, int, int);
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const int arm = std::atoi(argv[1]);
    info.device_count=info.physical_device_count=1;
    auto & gpu = info.devices[0];
    gpu.cc=860; gpu.nsm=84; gpu.warp_size=32; gpu.smpbo=101376; gpu.smpb=49152;
    ggml_backend_cuda_context ctx(0);
    alignas(128) static char x[256];
    alignas(128) static int y[256], ids[256];
    alignas(128) static ggml_cuda_mm_id_tile_spec specs[2];
    alignas(128) static float dst[256];
    for (int n : { 26, 55, 298, 52, 29, 149 }) {
        int J = n==298 ? 16 : 8;
        int slots=n*8;
        for (int test=0; test<7; ++test) {
            mmq_args a = {x,GGML_TYPE_Q5_K,y,ids,specs,dst,nullptr,
                512,2048,slots,2,slots,2048,
                256,1,4096,1152,16384,
                1,1,1048576,n*1152,slots*2048,slots/J+256,J,{}};
            gpu.nsm = test==1 ? 80 : 84;
            gpu.cc = test==2 ? 800 : 860;
            if(test==3) ++a.stride_channel_dst;
            if(test==4) ++a.stride_sample_y;
            if(test==5) ++a.stride_channel_x;
            if(test==6) ++a.stride_sample_x;
            const bool hit=test==0 && (n==26 || n==55 || n==298) && (arm & (J==8 ? 1:2));
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx,a,nullptr);
            verify_launch(J,a.ntj,hit);
        }
    }
}
