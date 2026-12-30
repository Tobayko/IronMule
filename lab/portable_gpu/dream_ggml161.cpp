// Real GGML graph, synthetic tensors only. Each graph output is poisoned
// before execution and compared byte-for-byte outside the measured region.
#include "dream_ggml161.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
extern "C" int im110_open(int, int) __attribute__((weak));
extern "C" int im110_close(int64_t *) __attribute__((weak));
im161::Session im161::session{};

namespace {
using namespace im161;
void check(bool ok, const char* message) {
    if (!ok) { fprintf(stderr,"graph control failed %s\n",message); std::abort(); }
}
struct Generator {
    uint32_t state;
    float next() {
        state = state*1664525u+1013904223u;
        return (int(state>>16)-32768)/32768.f;
    }
};
void print(ns x) { printf(" %lld",(long long)x); }
void print(Counters x) {
    print(x.voluntary); print(x.involuntary); print(x.minor); print(x.major); print(x.queued);
}
void emit(Probe& r) {
    for(auto x:{r.ticket,r.kind,r.slot,r.lane,r.rows,r.thread,r.core,r.quantized,r.routes}) print(x);
    for(auto s:r.stamp) { print(s.left); print(s.cpu); print(s.right); }
    print(r.before); print(r.after); print(r.paused); print(r.resumed);
}
struct Team {
    int cpu[2]={-1,-1};
    int tid[2]={-1,-1};
    Team() {
        cpu_set_t allowed;
        check(sched_getaffinity(0,sizeof(allowed),&allowed)==0,"allowed CPUs");
        for (int i=0,k=0; i<CPU_SETSIZE && k<2; ++i) if(CPU_ISSET(i,&allowed)) cpu[k++]=i;
        check(cpu[1]>=0,"cores");
        omp_set_dynamic(0);
        omp_set_num_threads(2);
        #pragma omp parallel num_threads(2)
        {
            int lane=omp_get_thread_num();
            check(omp_get_num_threads()==2 && lane<2,"worker count");
            cpu_set_t set;
            CPU_ZERO(&set); CPU_SET(cpu[lane],&set);
            check(sched_setaffinity(0,sizeof(set),&set)==0,"bind");
            tid[lane]=gettid();
        }
        check(tid[0]!=tid[1] && gettid()==tid[0],"thread identity");
    }
};

struct Weights {
    ggml_context *ctx;
    ggml_tensor *a;
    ggml_backend_buffer_t buf;
    Weights() {
        ctx=ggml_init({1u<<20,nullptr,true});
        check(ctx!=nullptr,"weight context");
        a=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,2048,512,256);
        auto buft=ggml_backend_cpu_repack_buffer_type();
        check(buft && std::strcmp(ggml_backend_buft_name(buft),"CPU_REPACK")==0,"repack");
        buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
        check(buf && a->extra && ggml_nbytes(a)==150994944,"weight shape");
        Generator gen{149173};
        std::vector<float> sample(2048*512);
        for(float &v:sample) v=gen.next();
        std::vector<uint8_t> raw(150994944);
        const size_t row=1152, block=row*512;
        std::vector<uint8_t> seed_block(block);
        check(ggml_quantize_chunk(GGML_TYPE_Q4_K,sample.data(),seed_block.data(),0,512,2048,nullptr)==block,"quantization");
        for(size_t e=0;e<256;++e) {
            auto* p=raw.data()+e*block;
            const size_t shift=e*row;
            memcpy(p,seed_block.data()+shift,block-shift);
            if (shift) memcpy(p+block-shift,seed_block.data(),shift);
        }
        ggml_backend_tensor_set(a,raw.data(),0,raw.size());
    }
    ~Weights(){ggml_backend_buffer_free(buf);ggml_free(ctx);}
};

void execute(Weights& weights, Team& team, int seed, int n, int phase, const char *arms) {
    check(n>=4 && n<=128 && seed>0 && phase>=0 && phase<=3,"scope");
    const bool reference=phase==0;
    check((im110_open!=nullptr)==!reference && (im110_close!=nullptr)==!reference,"image");
    auto *ctx=ggml_init({64u<<20,nullptr,false});
    check(ctx!=nullptr,"graph context");
    auto *graph=ggml_new_graph(ctx);
    std::array<ggml_tensor*,8> outputs{};
    Generator gen{uint32_t(seed)};
    size_t bytes=0;
    for(int node=0;node<8;++node) {
        const int rows=node<6?n:2;
        auto *b=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,2048,1,rows);
        auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,8,rows);
        auto *in=(float*)b->data;
        for(int j=0;j<rows*2048;++j) in[j]=gen.next();
        for(int j=0;j<rows;++j) {
            int start=(seed+node*17+13*(j/3)+j%3)%256;
            for(int t=0;t<8;++t) ((int32_t*)ids->data)[j*8+t]=(start+31*t)%256;
        }
        auto *y=ggml_mul_mat_id(ctx,weights.a,b,ids);
        check(y->ne[0]==512 && y->ne[1]==8 && y->ne[2]==rows,"geometry");
        outputs[node]=y;
        bytes+=ggml_nbytes(y);
        ggml_build_forward_expand(graph,y);
    }
    check(ggml_graph_n_nodes(graph)==8 && bytes==size_t(6*n+4)*8*512*4,"nodes");
    auto params=ggml_threadpool_params_default(2);
    auto *pool=ggml_threadpool_new(&params);
    auto plan=ggml_graph_plan(graph,2,pool);
    check(pool && plan.n_threads==2 && plan.work_size>0,"plan");
    std::vector<uint8_t> scratch(plan.work_size),expected(bytes);
    plan.work_data=scratch.data();
    char filename[64];
    std::snprintf(filename,sizeof(filename),reference?"/out/ref%d":"/refs/ref%d",seed);
    if (!reference) {
        FILE* file=fopen(filename,"rb");
        check(file && fread(expected.data(),1,bytes,file)==bytes && fgetc(file)==EOF &&
              !ferror(file) && fclose(file)==0,"stock reference");
    }
    for(int trial=0;arms[trial];++trial) {
        int kind=arms[trial]-'0';
        check(kind>=0 && kind<=5 && (kind==0 || phase>=2),"treatment");
        for(auto *t:outputs) memset(t->data,0xff,ggml_nbytes(t));
        session={};
        session.ticket=ns(seed)*1000+phase*100+trial+1;
        session.kind=kind;
        int64_t legacy[2][6][12][10]{};
        if(!reference) check(im110_open(5,n)==1 && im110_open(5,n)==0,"open once");
        ns enter=clock_ns(CLOCK_MONOTONIC);
        auto status=ggml_graph_compute(graph,&plan);
        ns exit=clock_ns(CLOCK_MONOTONIC);
        check(status==GGML_STATUS_SUCCESS,"compute");
        if(!reference) check(im110_close(&legacy[0][0][0][0])==8 && im110_close(nullptr)==-1,"close once");
        size_t pos=0;
        for(auto *t:outputs){
            auto *p=(float*)t->data;
            size_t len=ggml_nbytes(t);
            for(size_t i=0;i<len/sizeof(float);++i) check(std::isfinite(p[i]),"nonfinite output");
            if(reference) memcpy(expected.data()+pos,t->data,len);
            else check(!memcmp(expected.data()+pos,t->data,len),"bit mismatch");
            pos+=len;
        }
        check(pos==bytes,"output size");
        if(reference){
            FILE* file=fopen(filename,"wbx");
            check(file && fwrite(expected.data(),1,bytes,file)==bytes && fclose(file)==0,"stock write");
        }
        printf("G %d %d %d %d %d %d %d %d %d %zu",seed,n,phase,trial,kind,team.tid[0],team.tid[1],team.cpu[0],team.cpu[1],bytes);
        print(session.ticket); print(enter); print(exit); puts("");
        if(!reference) for(int lane=0;lane<2;++lane) for(int j=0;j<8;++j) {
            printf("R %d %d",lane,j);
            if(j<6) {
                for(int k=0;k<4;++k) print(legacy[lane][j][0][k]);
                for(int m=0;m<12;++m) for(int k=m?0:4;k<10;++k)
                    check(legacy[lane][j][m][k]==0,"unrequested operation");
            }
            if(kind) emit(session.receipt[lane][j]);
            puts("");
        }
        check(fflush(stdout)==0,"receipt");
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}
} // namespace
int main() {
    Team team;
    ggml_cpu_init();
    Weights weights;
    FILE *f=fopen("/schedule","r");
    check(f!=nullptr,"schedule");
    int seed,n,phase;
    char arms[80];
    while(fscanf(f,"%d%d%d%79s",&seed,&n,&phase,arms)==4) execute(weights,team,seed,n,phase,arms);
    check(feof(f) && !ferror(f) && fclose(f)==0,"schedule end");
}
