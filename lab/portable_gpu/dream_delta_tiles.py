"""Generate shadow-only row tiles. The native call always produces the actual answer."""

from ironmule._experience_store import sha

from . import dream_delta_build as probe

need = probe.build.need
TILES = (1, 4, 8, 16, 32, 64)
ANCHOR = "static void ggml_compute_forward_gated_delta_net_one_chunk("
# Each output row is independent at a given token. Preserve each dot product,
# state update and token recurrence. Keep all non-tested shapes on stock.
BODY = r"""
            GGML_ASSERT(!kda && K==1 && S_v==128);
            const float factor=expf(g_d[0]);
            for (int j0=0;j0<128;j0+=tile) {
                ggml_vec_scale_f32(tile*128, s_out+j0*128, factor);
                for (int j=j0; j<j0+tile; ++j) {
                    float sum=0.0f;
                    ggml_vec_dot_f32(128,&sum,0,s_out+j*128,0,k_d,0,1);
                    delta[j]=(v_d[j]-sum)*beta_val;
                }
                for (int j=j0; j<j0+tile; ++j) {
                    ggml_vec_mad_f32(128,s_out+j*128,k_d,delta[j]);
                }
                for (int j=j0; j<j0+tile; ++j) {
                    float sum=0.0f;
                    ggml_vec_dot_f32(128,&sum,0,s_out+j*128,0,q_d,0,1);
                    attn_data[j]=sum*scale;
                }
            }

"""
# No generated row is returned to the caller. Re-run stock in the same
# buffer, and check every score and state byte on both workers.
HARNESS = r"""
#include <time.h>
alignas(64) static float im_shadow[128*16*2*(55+128)];
struct alignas(64) im_results {
    int index;
    int64_t rows[18][16];
};
static im_results im_worker[2];
static int im_direction=-1;
static int64_t im_now() {
    struct timespec t;
    GGML_ASSERT(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)==0);
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
extern "C" void im_tiles_begin(int direction) {
    GGML_ASSERT(im_direction==-1 && (direction==0 || direction==1));
    memset(im_worker,0,sizeof(im_worker));
    im_direction=direction;
}
extern "C" int im_tiles_end(int64_t * out) {
    GGML_ASSERT(im_direction!=-1);
    im_direction=-1;
    for (int i=0;i<2;++i) {
        if (im_worker[i].index!=18) return -1;
        memcpy(out+18*16*i,im_worker[i].rows,sizeof(im_worker[i].rows));
    }
    return 18;
}
static void im_compare(const ggml_compute_params * params, ggml_tensor * dst,
                        int64_t first, int64_t last, int chunk, int64_t * rec) {
    ggml_tensor alt=*dst;
    alt.data=im_shadow;
    const int64_t width=dst->src[2]->ne[2], streams=dst->src[2]->ne[3];
    const int64_t heads=streams*16;
    GGML_ASSERT(dst->src[2]->ne[0]==128 && dst->src[2]->ne[1]==16 &&
                dst->src[3]->ne[0]==1 && ggml_get_op_params_i32(dst,0)==1 &&
                (streams==1 || streams==2) && (width==26 || width==55) &&
                first==chunk*2*streams && last==first+2*streams && last<=heads &&
                ggml_nbytes(dst)==sizeof(float)*128*heads*(width+128));
    GGML_ASSERT((rec[5]&(1<<chunk))==0);
    rec[5]|=1<<chunk;
    rec[6]++;
    const float * expected=(const float *)dst->data;
    // Seven measured arms. Rotate starting positions and mirror pass two.
    using Fn=decltype(&ggml_compute_forward_gated_delta_net_one_chunk);
    const Fn run[7]={ggml_compute_forward_gated_delta_net_one_chunk,GENERATED};
    const int64_t state=128*heads*width+first*128*128;
    const size_t state_bytes=(last-first)*128*128*sizeof(float);
    const size_t token_bytes=(last-first)*128*sizeof(float);
    for (int k=0;k<7;++k) {
        const int id=(rec[1]+chunk+(im_direction ? 6-k:k))%7;
        memset(im_shadow+state,255,state_bytes);
        for (int64_t ir=first;ir<last;++ir) {
            for (int t=0;t<width;++t) {
                const int64_t at=((ir/16*width+t)*16+ir%16)*128;
                memset(im_shadow+at,255,128*sizeof(float));
            }
        }
        const int64_t t0=im_now();
        run[id](params,&alt,first,last);
        const int64_t dt=im_now()-t0;
        GGML_ASSERT(dt>0);
        rec[9+id]+=dt;
        GGML_ASSERT(memcmp(expected+state,im_shadow+state,state_bytes)==0);
        for (int64_t ir=first;ir<last;++ir) {
            for (int t=0;t<width;++t) {
                const int64_t at=((ir/16*width+t)*16+ir%16)*128;
                GGML_ASSERT(memcmp(expected+at,im_shadow+at,128*sizeof(float))==0);
            }
        }
        rec[7]+=1;
        rec[8]+=state_bytes+token_bytes*width;
    }
}
"""


def source(data):
    need(sha(data) == probe.PIN, "unexpected GDN input")
    start, body = data.decode().split(ANCHOR)
    original, tail = body.split(probe.ANCHOR)
    head, rest = original.split("            if (kda) {")
    end = "            attn_data += S_v * H;"
    need(rest.count(end) == 1, "row boundary")
    modified = (
        "template<int tile>\nstatic void im_rows("
        + head
        + BODY
        + end
        + rest.split(end)[1]
    )
    helpers = probe.build.inject(
        HARNESS, "GENERATED", ",".join(f"im_rows<{tile}>" for tile in TILES)
    )
    routine, rest = tail.split("\n}\n\nvoid ggml_compute_forward_gated_delta_net(")
    ptr = "    int current_chunk = ith;"
    routine = probe.build.inject(
        routine,
        ptr,
        ptr
        + r"""
    int64_t * rec=nullptr;
    if (im_direction!=-1) {
        GGML_ASSERT(nth==2 && ith>=0 && ith<2 && nchunk==8);
        im_results & worker=im_worker[ith];
        GGML_ASSERT(worker.index<18);
        rec=worker.rows[worker.index];
        rec[0]=ith;
        rec[1]=worker.index++;
        rec[2]=V->ne[2];
        rec[3]=V->ne[3];
        rec[4]=im_direction;
    }
""",
    )
    site = (
        "        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);"
    )
    routine = probe.build.inject(
        routine,
        site,
        site + "\n        if(rec) im_compare(params,dst,ir0,ir1,current_chunk,rec);",
    )
    return (
        start
        + ANCHOR
        + original
        + modified
        + helpers
        + probe.ANCHOR
        + routine
        + "\n}\n\nvoid ggml_compute_forward_gated_delta_net("
        + rest
    ).encode()


def compile_tiles(native, stock, folder):
    raw = (native / "ggml/src/ggml-cpu" / probe.UNIT).read_bytes()
    return probe.build._compile(native, stock, folder, probe.UNIT, source(raw))
