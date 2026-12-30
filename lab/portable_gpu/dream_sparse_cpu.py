"""Build a guarded Q5_K specialization and a two-worker in-memory reference lab."""

from ironmule._experience_store import sha

from . import dream_census336 as builder
from . import dream_sparse_ir as ir
from .dream_match import need

UNIT = "ggml-cpu.c"
PROGRAM = builder.PROGRAM
inject = builder.native.inject

HEADER = r"""
#include <immintrin.h>
#include <limits.h>
#define IM_S_ROWS 320
#define IM_S_ASSIGN (8*IM_S_ROWS)
#define IM_S_OUT 2048
#define IM_S_GUARD 16
#define IM_S_CODE 0x7fc0aa33u
_Static_assert(sizeof(block_q5_K)==176 && sizeof(block_q8_K)==292, "unexpected block size");
_Static_assert(CHAR_BIT==8 && sizeof(float)==4, "unsupported storage");
struct im_sparse_io { const block_q8_K *src; float *dst; };
typedef void (*im_sparse_dot)(const block_q5_K*,const struct im_sparse_io*,int,int,int);
static inline int64_t im_sparse_clock(clockid_t type){
    struct timespec t;
    GGML_ASSERT(!clock_gettime(type,&t));
    return (int64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static void im_sparse_original(const block_q5_K *x,const struct im_sparse_io *io,int n,int first,int end){
    float tmp[16];
    for(int r=first;r<end;r+=16){
        for(int j=0;j<n;++j){
            for(int k=0;k<16;++k)
                ggml_vec_dot_q5_K_q8_K(512,tmp+k,0,x+2*(r+k),0,io[j].src,0,1);
            memcpy(io[j].dst+r,tmp,sizeof(tmp));
        }
    }
}
"""

PROBE = r"""
struct im_sparse_frame {
    const block_q5_K *x;
    int rows,synthetic,groups;
    int32_t ids[IM_S_ASSIGN];
    int32_t count[256],slot[256][7];
    block_q8_K y[IM_S_ASSIGN*2];
    float gold[IM_S_ASSIGN*IM_S_OUT];
};
struct im_sparse_stats {
    int64_t arrive,begin,end,cpu0,cpu1,arm,rows,groups,small,other,visited,checked,errors,nonfinite;
};
struct im_sparse_worker { int index; struct im_sparse_stats trace[4]; char pad[64]; };
static struct im_sparse_frame im_sparse_snap[4];
static struct im_sparse_worker im_sparse_log[2];
static int im_sparse_mode=0,im_sparse_n=0,im_sparse_outputs=0,im_sparse_ready=0;
static _Alignas(64) float im_sparse_result[IM_S_GUARD*2+IM_S_ASSIGN*IM_S_OUT];
static block_q5_K im_sparse_test_x[IM_S_OUT*2];

static inline void im_sparse_receipt(const struct im_sparse_stats *v,int64_t *z){
    const int64_t values[]={v->arrive,v->begin,v->end,v->cpu0,v->cpu1,v->arm,v->rows,v->groups,v->small,
                           v->other,v->visited,v->checked,v->errors,v->nonfinite};
    memcpy(z,values,sizeof(values));
}
int im_sparse_size(void){ return IM_S_PROGRAMS; }
int im_sparse_open(int mode,int n,int outputs){
    if(im_sparse_n || mode< -1 || mode>IM_S_PROGRAMS || n<2 || n>IM_S_ROWS ||
       outputs<1 || outputs>2 || n%outputs!=0) return 0;
    im_sparse_n=n; im_sparse_mode=mode; im_sparse_outputs=outputs; im_sparse_ready=0;
    memset(im_sparse_log,0,sizeof(im_sparse_log));
    return 1;
}
int im_sparse_close(int64_t *out){
    if(!im_sparse_n || !out) return -1;
    for(int t=0;t<2;t++){
        const struct im_sparse_worker *w=im_sparse_log+t;
        if(w->index!=4) return -1;
        for(int j=0;j<4;j++)im_sparse_receipt(w->trace+j,out+14*(4*t+j));
    }
    im_sparse_ready=im_sparse_mode<0?4:0;
    im_sparse_n=im_sparse_mode=im_sparse_outputs=0;
    return 4;
}
int im_sparse_view(int j,const void **x,const void **y,const void **gold,const void **ids){
    if(im_sparse_n || j<0 || j>=im_sparse_ready || !x || !y || !gold || !ids)return -1;
    const struct im_sparse_frame *p=im_sparse_snap+j;
    *x=p->x; *y=p->y; *gold=p->gold; *ids=p->ids;
    return p->rows;
}
static void im_sparse_index(struct im_sparse_frame *p){
    memset(p->count,0,sizeof(p->count));p->groups=0;
    for(int i=0;i<8*p->rows;i++){
        const int id=p->ids[i];
        GGML_ASSERT((unsigned)id<256);
        for(int prior=i-i%8;prior<i;prior++) GGML_ASSERT(p->ids[prior]!=id);
        const int lane=p->count[id]++;
        if(lane<7)p->slot[id][lane]=i;
    }
    for(int id=0;id<256;id++) p->groups+=p->count[id]>0 && p->count[id]<8;
    GGML_ASSERT(p->groups>0);
}
static void im_sparse_replay(const struct im_sparse_frame *p,im_sparse_dot code,int t,float *result,struct im_sparse_stats *stats){
    for(int id=0;id<256;++id){
        const int n=p->count[id];
        if(!n)continue;
        if(n>=8){stats->other+=n;continue;}
        const block_q5_K *x=p->x+(p->synthetic?0:id*2*IM_S_OUT);
        struct im_sparse_io io[7];
        for(int idx=0;idx<n;idx++){
            const int pos=p->slot[id][idx];
            io[idx]=(struct im_sparse_io){p->y+2*pos,result+pos*IM_S_OUT};
        }
        code(x,io,n,t*(IM_S_OUT/2),(t+1)*(IM_S_OUT/2));
        ++stats->groups;stats->small+=n;stats->visited+=n*(IM_S_OUT/2);
    }
}
int im_sparse_probe(int j,int mode,int64_t *ledgers){
    if(im_sparse_n || j<0 || j>=im_sparse_ready || mode<0 || mode>IM_S_PROGRAMS || !ledgers)return -1;
    const struct im_sparse_frame *p=im_sparse_snap+j;
    const int length=p->rows*8*IM_S_OUT;
    float *result=im_sparse_result+IM_S_GUARD;
    const uint32_t tag=IM_S_CODE;
    for(int k=-IM_S_GUARD;k<length+IM_S_GUARD;++k)memcpy(result+k,&tag,4);
    #pragma omp parallel num_threads(2)
    {
        const int t=omp_get_thread_num();
        GGML_ASSERT(omp_get_num_threads()==2);
        struct im_sparse_stats stats={.arm=mode,.rows=p->rows};
        stats.arrive=im_sparse_clock(CLOCK_MONOTONIC);
        #pragma omp barrier
        stats.cpu0=im_sparse_clock(CLOCK_THREAD_CPUTIME_ID);
        stats.begin=im_sparse_clock(CLOCK_MONOTONIC);
        im_sparse_replay(p,im_sparse_functions[mode],t,result,&stats);
        stats.end=im_sparse_clock(CLOCK_MONOTONIC);
        stats.cpu1=im_sparse_clock(CLOCK_THREAD_CPUTIME_ID);
        #pragma omp barrier
        for(int i=0;i<8*p->rows;++i){
            const int small=p->count[p->ids[i]]<8;
            const int offset=i*IM_S_OUT+t*(IM_S_OUT/2);
            for(int k=offset;k<offset+IM_S_OUT/2;++k){
                uint32_t a,b;memcpy(&a,result+k,4);memcpy(&b,p->gold+k,4);
                stats.errors+=a!=(small?b:tag);
                if(small){
                    stats.checked++;
                    stats.nonfinite+=!isfinite(result[k]) || !isfinite(p->gold[k]);
                }
            }
        }
        im_sparse_receipt(&stats,ledgers+14*t);
    }
    for(int k=0;k<IM_S_GUARD;++k)
        if(memcmp(result-1-k,&tag,4) || memcmp(result+length+k,&tag,4))return -2;
    return p->rows;
}
int im_sparse_synthetic(int n){
    if(im_sparse_n || n<1 || n>7)return -1;
    struct im_sparse_frame *p=im_sparse_snap;
    p->rows=n;p->synthetic=1;p->x=im_sparse_test_x;
    const uint16_t half[]={0,0x8000,0x0001,0x0400,0x3c00,0xbc00,0x3407,0x7bff};
    for(int k=0;k<IM_S_OUT*2;++k){
        block_q5_K *v=im_sparse_test_x+k;
        v->d=half[k%8];v->dmin=half[((k/7)+5)%8];
        for(int i=0;i<12;i++)v->scales[i]=(uint8_t)(k%8==0?255:k*13+i*29);
        for(int i=0;i<32;i++)v->qh[i]=(uint8_t)(k%7==0?255:(k%5==1?1u<<(i%8):(unsigned)(i*19+k)));
        for(int i=0;i<128;i++)v->qs[i]=(uint8_t)(k%6==0?255:k*37+i*11);
    }
    for(int i=0;i<n*8;i++)p->ids[i]=i%8;
    im_sparse_index(p);
    for(int t=0;t<n*16;++t){
        block_q8_K *v=p->y+t;
        v->d=t%5==0?-1.f:(t%7==1?0.f:(float)(t+3)/259.f);
        for(int k=0;k<256;k++)v->qs[k]=(int8_t)(t%7==0?-128:(t%7==2?127:((t+23*k)%256)-128));
        for(int k=0;k<16;k++){
            int sum=0;
            for(int i=0;i<16;i++)sum+=v->qs[16*k+i];
            v->bsums[k]=(int16_t)sum;
        }
    }
    for(int pos=0;pos<8*n;pos++)for(int k=0;k<IM_S_OUT;++k){
        ggml_vec_dot_q5_K_q8_K(512,p->gold+pos*IM_S_OUT+k,0,im_sparse_test_x+2*k,0,p->y+2*pos,0,1);
    }
    im_sparse_ready=1;
    return n;
}
"""

BEGIN = r"""
    struct im_sparse_stats *im_trial=NULL;
    int im_layer=-1;
    if(im_sparse_n && type==GGML_TYPE_Q5_K){
        GGML_ASSERT(nth==2 && (unsigned)ith<2 && n_as==256 && n_ids==8);
        struct im_sparse_worker *w=im_sparse_log+ith;
        im_layer=w->index++;
        GGML_ASSERT((unsigned)im_layer<4);
        const int expected=im_layer==3?im_sparse_outputs:im_sparse_n;
        GGML_ASSERT(ne00==512 && ne01==2048 && ne02==256 && ne03==1 &&
                    ne10==512 && ne11==8 && ne12==expected && ne13==1 &&
                    ne0==2048 && ne1==8 && ne2==expected && ne3==1 &&
                    nb01==2*sizeof(block_q5_K) && nb02==2048*nb01 &&
                    vec_dot_type==GGML_TYPE_Q8_K && src1->type==GGML_TYPE_F32 &&
                    nb0==4 && nb1==2048*nb0 && nb2==8*nb1 &&
                    ids->ne[1]==expected && ids->type==GGML_TYPE_I32);
        im_trial=w->trace+im_layer;
        im_trial->arrive=im_sparse_clock(CLOCK_MONOTONIC);
        im_trial->arm=im_sparse_mode<0?0:im_sparse_mode;im_trial->rows=expected;
        ggml_barrier(params->threadpool);
        im_trial->cpu0=im_sparse_clock(CLOCK_THREAD_CPUTIME_ID);
        im_trial->begin=im_sparse_clock(CLOCK_MONOTONIC);
    }

"""

TILED = r"""
            if(im_trial){
                GGML_ASSERT(cne1>=8);
                im_trial->other+=cne1;
            }
"""

DISPATCH = r"""
        if(im_trial){
            GGML_ASSERT(nr1>=1 && nr1<8 && row_size==2*sizeof(block_q8_K));
            ++im_trial->groups; im_trial->small+=nr1;
            if(im_sparse_mode>0){
                struct im_sparse_io table[7];
                for(int j=0;j<nr1;++j){
                    const struct mmid_row_mapping where=MMID_MATRIX_ROW(cur_a,j);
                    GGML_ASSERT((unsigned)where.i1<8 && (unsigned)where.i2<ne12);
                    const int index=where.i1+8*where.i2;
                    table[j]=(struct im_sparse_io){
                        ((const block_q8_K *)wdata)+index*2,
                        ((float*)dst->data)+index*2048
                    };
                }
                im_sparse_functions[im_sparse_mode]((const block_q5_K*)src0_cur,table,(int)nr1,ith*1024,(ith+1)*1024);
                im_trial->visited+=1024*nr1;
                continue;
            }
        }
"""

FINISH = r"""
    if(im_trial){
        im_trial->end=im_sparse_clock(CLOCK_MONOTONIC);
        im_trial->cpu1=im_sparse_clock(CLOCK_THREAD_CPUTIME_ID);
        ggml_barrier(params->threadpool);
        if(ith==0 && im_sparse_mode<0){
            struct im_sparse_frame *p=im_sparse_snap+im_layer;
            p->rows=(int)ne12;p->synthetic=0;
            p->x=(const block_q5_K*)src0->data;
            memcpy(p->y,params->wdata,ne12*16*sizeof(block_q8_K));
            memcpy(p->gold,dst->data,ne12*8*2048*sizeof(float));
            for(int t=0;t<ne12;++t)for(int col=0;col<8;col++){
                const char *entry=(const char*)ids->data+t*ids->nb[1]+col*ids->nb[0];
                memcpy(p->ids+8*t+col,entry,4);
            }
            im_sparse_index(p);
            for(int e=0;e<n_as;e++){
                GGML_ASSERT(p->count[e]==matrix_row_counts[e]);
                for(int i=0;p->count[e]<8 && i<p->count[e];i++){
                    const struct mmid_row_mapping ref=MMID_MATRIX_ROW(e,i);
                    GGML_ASSERT(p->slot[e][i]==ref.i1+8*ref.i2);
                }
            }
        }
        ggml_barrier(params->threadpool);
    }
"""


def generate(raw, dot, programs):
    need(
        sha(raw) == builder.native.CPU and sha(dot) == ir.QUANTS,
        "unknown upstream build",
    )
    need(
        type(programs) is tuple
        and 1 <= len(programs) <= 16
        and all(type(p) is ir.Plan for p in programs)
        and len(set(programs)) == len(programs),
        "untrusted sparse program",
    )
    body = "\n".join(ir.emit(p) for p in programs)
    table = f"\n#define IM_S_PROGRAMS {len(programs)}\n"
    table += "static const im_sparse_dot im_sparse_functions[]={im_sparse_original,"
    table += ",".join(p.symbol for p in programs) + "};\n"
    text = raw.decode()

    def before(anchor, code):
        nonlocal text
        text = inject(text, anchor, code + anchor)

    def after(anchor, code):
        nonlocal text
        text = inject(text, anchor, anchor + code)

    before(
        "// ggml_compute_forward_mul_mat_id\n\n#define MMID_MATRIX_ROW",
        HEADER + body + table + PROBE + "\n",
    )
    before(
        "    for (int cur_a = 0; cur_a < n_as; ++cur_a) {\n        const int64_t cne1 = matrix_row_counts[cur_a];",
        BEGIN,
    )
    after(
        "if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {",
        TILED,
    )
    after("        const int64_t nr1 = cne1;\n", DISPATCH)
    before(
        "            ggml_compute_forward_mul_mat_id_one_chunk(\n",
        "            if(im_trial) im_trial->visited+=(ir0_end-ir0_start)*(ir1_end-ir1_start);\n",
    )
    after(
        "current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);\n        }\n    }\n",
        FINISH,
    )
    return text.encode()
