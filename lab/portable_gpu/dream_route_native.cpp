// CPU only. The caller verifies the private GGUF excerpt and libraries.
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace {
void check(bool ok) { if (!ok) std::exit(2); }
constexpr int order[][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
constexpr size_t offsets[4][3]=OFFSETS84;  // up, gate, down
struct Packet { int ids[16]; float weights[16], norm[4096]; };
struct Result {
    float gate[8192], up[8192], swiglu[8192], down[32768];
    uint64_t ns[6][3];
    int ids[3][16];
};
static_assert(sizeof(Packet)==16512 && sizeof(Result)==229712 && sizeof(int)==4);
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
static Packet packets[40];
static Result results[40];

void routes(const Packet &p,Result &out) {
    for (float v:p.norm) check(std::isfinite(v));
    bool used[256]={};
    for (int t=0;t<2;++t) {
        bool seen[256]={};
        float total=0;
        for (int r=0;r<8;++r) {
            const int i=t*8+r, e=p.ids[i];
            check(0<=e && e<256 && !seen[e] && std::isfinite(p.weights[i]) && p.weights[i]>=0);
            total+=p.weights[i];
            seen[e]=used[e]=true;
            out.ids[0][i]=out.ids[1][i]=e;
            out.ids[2][i]=(e+97)%256;
        }
        check(total>0 && std::isfinite(total));
    }
    int next=0;
    for (int r=0;r<8;++r) for (int s=0;s<8;++s) {
        if (r==s || p.ids[8+r]!=p.ids[s]) continue;
        while (next<256 && used[next]) ++next;
        check(next<256);
        used[next]=true;
        out.ids[1][8+r]=next;
    }
}

uint64_t clock_ns() {
    timespec t{};
    check(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
void *scratch(size_t bytes) {
    void *p=nullptr;
    check(bytes && posix_memalign(&p,4096,bytes)==0);
    std::memset(p,0,bytes);
    return p;
}

struct Replay {
    ggml_context *ctx;
    ggml_tensor *w[3], *ids, *input, *stages[4];
    ggml_cgraph *graph;
    ggml_cplan plan;
    Replay() {
        ggml_cpu_init();
        ctx=ggml_init({2u<<20,nullptr,true});
        check(ctx);
        for (int i=0;i<3;++i) {
            w[i]=i<2 ? ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,2048,512,256)
                     : ggml_new_tensor_3d(ctx,GGML_TYPE_Q5_K,512,2048,256);
            check(w[i]->nb[2]==4096u*(i<2?144:176) && ggml_nbytes(w[i])==256*w[i]->nb[2]);
            w[i]->data=scratch(ggml_nbytes(w[i]));
        }
        ggml_set_no_alloc(ctx,false);
        input=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,2048,1,2);
        auto *roster=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,256,2);
        std::memset(roster->data,0xff,ggml_nbytes(roster));
        ids=ggml_view_2d(ctx,roster,8,2,1024,0);
        check(ids->nb[1]==1024 && ids->data==roster->data);
        stages[0]=ggml_mul_mat_id(ctx,w[1],input,ids);
        stages[1]=ggml_mul_mat_id(ctx,w[0],input,ids);
        stages[2]=ggml_swiglu_split(ctx,stages[0],stages[1]);
        stages[3]=ggml_mul_mat_id(ctx,w[2],stages[2],ids);
        for (int i=0;i<4;++i)
            check(stages[i]->type==GGML_TYPE_F32 && ggml_is_contiguous(stages[i])
                  && ggml_nbytes(stages[i])==(i==3?131072:32768));
        graph=ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(graph,stages[3]);
        auto params=ggml_threadpool_params_default(1);
        auto *pool=ggml_threadpool_new(&params);
        check(pool);
        plan=ggml_graph_plan(graph,1,pool);
        check(plan.threadpool==pool && plan.n_threads==1 && plan.work_size<=(8u<<20));
        plan.work_data=static_cast<uint8_t *>(scratch(plan.work_size));
    }
    ~Replay() {
        ggml_threadpool_free(plan.threadpool);
        std::free(plan.work_data);
        for (auto *tensor:w) std::free(tensor->data);
        ggml_free(ctx);
    }
    void frame(const unsigned char *model,int layer,const Packet &p,Result &out) {
        std::memcpy(input->data,p.norm,sizeof(p.norm));
        float *ref[]={out.gate,out.up,out.swiglu,out.down};
        for (int row=-1;row<6;++row) for (int j=0;j<3;++j) {
            const int arm=row<0?j:order[row][j];
            const int *physical=out.ids[arm];
            // Identical 16 copies per projection, including duplicate destinations.
            // Reinstall every arm, since a C destination may alias an O or R slot.
            for (int k=0;k<3;++k) {
                const size_t stride=w[k]->nb[2];
                for (int i=0;i<16;++i)
                    std::memcpy(static_cast<unsigned char *>(w[k]->data)+physical[i]*stride,
                                model+offsets[layer][k]+p.ids[i]*stride,stride);
            }
            for (int t=0;t<2;++t)
                std::memcpy(static_cast<int *>(ids->data)+256*t,physical+8*t,32);
            for (auto *v:stages) std::memset(v->data,0xff,ggml_nbytes(v));
            const uint64_t begin=clock_ns();
            const auto status=ggml_graph_compute(graph,&plan);
            const uint64_t end=clock_ns();
            check(status==GGML_STATUS_SUCCESS && end>begin);
            if (row>=0) out.ns[row][arm]=end-begin;
            for (int k=0;k<4;++k) {
                const size_t bytes=ggml_nbytes(stages[k]);
                if (row<0 && j==0) {
                    std::memcpy(ref[k],stages[k]->data,bytes);
                    for (size_t i=0;i<bytes/4;++i) check(std::isfinite(ref[k][i]));
                } else check(std::memcmp(ref[k],stages[k]->data,bytes)==0);
            }
        }
    }
};
}
int main(int argc,char **argv) {
    check(argc==2 && std::fread(packets,sizeof(packets),1,stdin)==1);
    check(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    for (int i=0;i<40;++i) routes(packets[i],results[i]);
    const int fd=open(argv[1],O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    struct stat status{};
    check(fd>=0 && fstat(fd,&status)==0 && S_ISREG(status.st_mode) && status.st_size==3073228608LL);
    void *mapping=mmap(nullptr,status.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    check(mapping!=MAP_FAILED && close(fd)==0);
    {
        Replay replay;
        for (int i=0;i<40;++i)
            replay.frame(static_cast<const unsigned char *>(mapping),i%4,packets[i],results[i]);
    }
    check(munmap(mapping,status.st_size)==0);
    check(std::fwrite(results,sizeof(results),1,stdout)==1 && std::fflush(stdout)==0);
}
