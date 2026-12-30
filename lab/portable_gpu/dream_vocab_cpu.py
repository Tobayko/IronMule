"""Replace only the final Q6_K reduction in the sandboxed, two-worker lab.

All paths are dormant by default. Every active invocation first obtains its
own reference on the unmodified arithmetic. Separate stock processes provide
independent model answers. This module never compiles or loads its output.
"""

from ironmule._experience_store import sha

from . import dream_census336 as base
from . import dream_vocab_ir as ir
from .dream_match import need

CPP = "2c289d3f1d33c1a21a67f658705bc0f860a0345db9ee13f5e4ffe0d0ecd55f4d"

HARNESS = r"""
extern uint32_t im_vocab_call(int,int,int,int,const void*,const void*,float*);
enum {IMV_W=248320,IMV_K=2048,IMV_R=16,IMV_C=96,IMV_F=24,IMV_G=16};
enum { IMV_T=IMV_W*IMV_R };
static struct {
    int width, count, received, order[IMV_C];
    int64_t ledger[2][IMV_C][IMV_F];
    const void *weights;
    _Alignas(64) float inputs[IMV_R*IMV_K];
    _Alignas(64) block_q8_K converted[IMV_R*8];
    _Alignas(64) float truth[IMV_T];
    _Alignas(64) float chosen[IMV_T];
    _Alignas(64) float data[IMV_T+2*IMV_G];
} imv;

static int64_t imv_ns(clockid_t type) {
    struct timespec t;
    if(clock_gettime(type,&t)) abort();
    return ((int64_t)t.tv_sec)*1000000000+t.tv_nsec;
}
static int64_t imv_clock(void){return imv_ns(CLOCK_MONOTONIC);}
static int64_t imv_thread(void){return imv_ns(CLOCK_THREAD_CPUTIME_ID);}

int imv_open(int width,int count,const int *order){
    if(imv.count || !order || width<1 || width>IMV_R ||
        count<2 || count>IMV_C) return 0;
    int seen=0;
    for(int i=0;i<count;++i){
        int arm=order[i];
        if(arm < -1 || arm>8 || (arm<0 && (width<2 || width>=8))) return 0;
        if(arm>0) seen=1;
    }
    if(!seen) return 0;
    imv.received=0;
    imv.weights=NULL;
    imv.width=width;
    imv.count=count;
    memcpy(imv.order,order,count*sizeof(int));
    memset(imv.ledger,0,sizeof(imv.ledger));
    return 1;
}

// A successful close is also the only way to export an operand view.
int imv_close(int64_t *out,const void **ptrs){
    if(!imv.count || !out || !ptrs || imv.received!=1 || !imv.weights) return -1;
    int n=imv.count;
    memcpy(out,imv.ledger,sizeof(imv.ledger));
    ptrs[0]=imv.weights; ptrs[1]=imv.inputs; ptrs[2]=imv.converted;
    ptrs[3]=imv.truth; ptrs[4]=imv.chosen;
    imv.count=0;
    return n;
}
static uint32_t imv_bits(const float *f){
    uint32_t u;
    memcpy(&u,f,sizeof(u));
    return u;
}

void ggml_compute_forward_mul_mat(const struct ggml_compute_params *p, struct ggml_tensor *dst){
    const struct ggml_tensor *a=dst->src[0],*b=dst->src[1];
    if(!imv.count || a->type!=GGML_TYPE_Q6_K || a->ne[1]!=IMV_W){
        imv_stock(p,dst);
        return;
    }
    const int n=imv.width,id=p->ith,total=IMV_W*n,len=total/2;
    const int lo=id*(IMV_W/2),hi=lo+IMV_W/2;
    GGML_ASSERT(p->nth==2 && (id==0 || id==1) && !p->use_ref &&
        !a->extra && a->ne[0]==IMV_K && ggml_is_contiguous(a) && ggml_is_matrix(a) &&
        b->type==GGML_TYPE_F32 && b->ne[0]==IMV_K && b->ne[1]==n &&
        b->nb[0]==sizeof(float) && b->nb[1]>=IMV_K*sizeof(float) && ggml_is_matrix(b) &&
        dst->type==GGML_TYPE_F32 && dst->ne[0]==IMV_W && dst->ne[1]==n &&
        ggml_is_contiguous(dst) && ggml_is_matrix(dst) &&
        p->wsize>=8*n*sizeof(block_q8_K));
    if(!id){
        GGML_ASSERT(imv.received==0);
        imv.weights=a->data;
        imv.received=1;
        memset(imv.converted,0,sizeof(imv.converted));
    }
    ggml_barrier(p->threadpool);
    for(int j=id;j<n;j+=2){
        float *copy=imv.inputs+j*IMV_K;
        memcpy(copy,(const char*)b->data+j*b->nb[1],IMV_K*sizeof(float));
        quantize_row_q8_K(copy,imv.converted+j*8,IMV_K);
    }
    ggml_barrier(p->threadpool);
    imv_stock(p,dst);
    ggml_barrier(p->threadpool);
    memcpy(imv.truth+id*len,(float*)dst->data+id*len,len*sizeof(float));
    ggml_barrier(p->threadpool);
    float *result=imv.data+IMV_G;
    struct ggml_tensor target=*dst;
    target.data=result;
    block_q8_K *y=(block_q8_K*)p->wdata;
    int chosen=-1;
    for(int run=0;run<imv.count;++run) if(imv.order[run]>0) chosen=run;
    GGML_ASSERT(chosen>=0);
    for(int run=0;run<imv.count;++run){
        int arm=imv.order[run];
        int64_t *rec=imv.ledger[id][run];
        rec[19]=imv_clock();
        rec[20]=imv_thread();
        memset(result+id*len,0xff,len*sizeof(float));
        if(!id){
            memset(imv.data,0xa5,IMV_G*sizeof(float));
            memset(result+total,0xa5,IMV_G*sizeof(float));
            memset(y,0,n*8*sizeof(block_q8_K));
        }
        rec[0]=imv_clock();
        ggml_barrier(p->threadpool);
        rec[1]=imv_clock();
        rec[2]=imv_thread();
        rec[3]=imv_clock();
        uint32_t tag=0;
        if(arm==0){
            rec[4]=rec[3];
            imv_stock(p,&target);
        }else{
            for(int j=id;j<n;j+=2){
                const float *row=(const float*)((const char*)b->data+j*b->nb[1]);
                quantize_row_q8_K(row,y+j*8,IMV_K);
            }
            ggml_barrier(p->threadpool);
            rec[4]=imv_clock();
            tag=im_vocab_call(arm,n,lo,hi,a->data,y,result);
            GGML_ASSERT(tag);
        }
        rec[5]=imv_clock();
        rec[6]=imv_thread();
        rec[7]=imv_clock();
        ggml_barrier(p->threadpool);
        rec[8]=arm; rec[9]=tag; rec[10]=n; rec[11]=run; rec[12]=id;
        rec[13]=arm==0?0:hi-lo;
        for(int i=id*len;i<(id+1)*len;++i){
            rec[14]++;
            rec[15]+=imv_bits(result+i)!=imv_bits(imv.truth+i);
            rec[16]+=!isfinite(result[i]) || !isfinite(imv.truth[i]);
        }
        for(int k=0;k<IMV_G;k++){
            rec[17]+=imv_bits(imv.data+k)!=UINT32_C(0xa5a5a5a5);
            rec[17]+=imv_bits(result+total+k)!=UINT32_C(0xa5a5a5a5);
        }
        for(int j=id;j<n;j+=2){
            rec[18]+=memcmp(imv.inputs+j*IMV_K,(const char*)b->data+j*b->nb[1],
                            IMV_K*sizeof(float))!=0;
            if(arm) rec[18]+=memcmp(imv.converted+j*8,y+j*8,8*sizeof(block_q8_K))!=0;
        }
        GGML_ASSERT(rec[14]==len && !rec[15] && !rec[16] && !rec[17] && !rec[18]);
        rec[23]=(run==chosen);
        if(run==chosen) memcpy(imv.chosen+id*len,result+id*len,len*sizeof(float));
        ggml_barrier(p->threadpool);
        rec[21]=imv_thread();
        rec[22]=imv_clock();
        ggml_barrier(p->threadpool);
    }
    memcpy((float*)dst->data+id*len,imv.chosen+id*len,len*sizeof(float));
    ggml_barrier(p->threadpool);
}
"""


def inject(raw):
    need(
        type(raw) is bytes and sha(raw) == base.native.CPU, "unverified vocabulary host"
    )
    code = base.native.inject(
        raw.decode(), "void ggml_compute_forward_mul_mat(\n", "static void imv_stock(\n"
    )
    cpp = ir.build(ir.universe())
    need(sha(cpp) == CPP, "unknown projection")
    return (code + HARNESS).encode(), cpp


C = "6de19d786919994373e7f80a406f6ea4f51248f893e37f361321d857ec9c578a"


def compiler():
    emit = base.native.inject
    source = emit(
        base.PROGRAM,
        "from lab.portable_gpu.dream_native_cpu import _compile",
        "from lab.portable_gpu.dream_native_cpu import _compile, FLAGS",
    )
    source = emit(
        source,
        "link=[]",
        f"""link=[]
operator=out/'vocab.o'
if sha((inputs/'vocab.cpp').read_bytes())!='{CPP}' or sha((inputs/'ggml-cpu.c').read_bytes())!='{C}':
    raise ValueError('unrecognized host or arithmetic')""",
    )
    source = emit(
        source,
        "link.append(sha(obj.read_bytes()))",
        """link.append(sha(obj.read_bytes()))
            args.append(str(operator))""",
    )
    source = emit(
        source,
        "doc=_compile(native,build,out,",
        """run(['/usr/bin/g++','-std=gnu++20','-I/native/ggml/src',*FLAGS,*san,'-c','/input/vocab.cpp','-o',str(operator)],
    check=True,timeout=140,cwd=out)
doc=_compile(native,build,out,""",
    )
    return emit(
        source, "linked=link[0]", "linked=link[0],operator=sha(operator.read_bytes())"
    )
