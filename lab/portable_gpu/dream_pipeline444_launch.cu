// CPU-only fixture. The generator inserts the context definitions from
// V101 and the upstream column-width selector before this file.
extern "C" void im444_prepare(int, int, int, int, int, const void *const *, const int *, cudaStream_t, float);
extern "C" void im444_collect();

int main() {
    info.device_count=info.physical_device_count=1;
    auto &gpu=info.devices[0];
    gpu.cc=860; gpu.nsm=84; gpu.warp_size=32; gpu.smpbo=101376; gpu.smpb=49152;
    ggml_backend_cuda_context ctx(0);
    alignas(128) static char x[256],gate[256],stream_tag[128];
    alignas(128) static int y[256], ids[256];
    alignas(128) static ggml_cuda_mm_id_tile_spec specs[2];
    alignas(128) static float dst[256],scales[32];
    for(int n=1;n<=512;++n) {
        const int slots=n*8;
        const int best=ggml_cuda_mmq_get_J_best(GGML_TYPE_Q4_K,(slots+255)/256,false,860,gpu.smpbo,GGML_PREC_Q8);
        if(best!=8 && best!=16) return 94;
        const bool panel=(n==2 || n==26 || n==55 || n==110 || n==149 || n==256 || n==298);
        for(int variation=0;variation<=(panel ? 29 : 0);++variation) {
            cudaStream_t stream=nullptr;
            const int J=variation==26 ? 24-best : best;
            mmq_args a={x,GGML_TYPE_Q4_K,y,ids,specs,dst,nullptr,
                2048,512,slots,8,slots,512,256,1,4096,576,4096,
                1,1,1048576,n*576,slots*512,(slots+J-1)/J+256,J,{}};
            a.fusion.gate=gate;
            a.fusion.glu_op=GGML_GLU_OP_SWIGLU;
            gpu.cc=860;
            gpu.nsm=84;
            switch(variation) {
                case 0: break;
                case 1: gpu.nsm=80; break;
                case 2: gpu.cc=870; break;
                case 3: a.fusion.glu_op=GGML_GLU_OP_GEGLU; break;
                case 4: a.x=x+1; break;
                case 5: a.fusion.gate=gate+1; break;
                case 6: a.y=y+1; break;
                case 7: a.tile_spec=nullptr; break;
                case 8: a.dst=nullptr; break;
                case 9: a.fusion.x_scale=scales; break;
                case 10: a.fusion.gate_scale=scales+1; break;
                case 11: a.y_scale=scales+2; break;
                case 12: ++a.stride_row_x; break;
                case 13: ++a.stride_channel_x; break;
                case 14: ++a.stride_channel_y; break;
                case 15: ++a.stride_channel_dst; break;
                case 16: ++a.stride_sample_x; break;
                case 17: ++a.stride_sample_y; break;
                case 18: ++a.stride_sample_dst; break;
                case 19: ++a.ncols_y; break;
                case 20: ++a.nrows_dst; break;
                case 21: a.ncols_x+=256; break;
                case 22: --a.nchannels_x; break;
                case 23: ++a.ntj; break;
                case 24: a.type_x=GGML_TYPE_Q5_K; break;
                case 25: a.fusion.glu_limit=1.25f; break;
                case 26: break;
                case 27: stream=reinterpret_cast<cudaStream_t>(stream_tag); break;
                case 28: a.x=nullptr; break;
                case 29: a.y=nullptr; break;
                default: return 95;
            }
            const void * expected[]={a.x,a.fusion.gate,a.y,a.ids_dst,a.tile_spec,a.dst,nullptr,
                a.y_scale,a.fusion.x_scale,a.fusion.gate_scale};
            const int fields[]={int(a.fusion.glu_op),int(a.nrows_x),int(a.ncols_dst),int(a.stride_row_x),int(a.ncols_y),
                int(a.nrows_dst),int(a.stride_channel_x),int(a.stride_channel_y),int(a.stride_channel_dst),int(a.stride_sample_x),
                int(a.stride_sample_y),int(a.stride_sample_dst)};
            im444_prepare(n,variation,best,J,int(a.ntj),expected,fields,stream,a.fusion.glu_limit);
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx,a,stream);
            im444_collect();
        }
    }
    return 0;
}
