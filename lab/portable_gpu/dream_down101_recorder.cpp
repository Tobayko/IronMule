// Test double for the CUDA runtime ABI. Reject unregistered kernels, unexpected
// launch counts, partial work and fixup. Do not link this to a service.
#include <cuda_runtime.h>
#include <cassert>
#include <string>
#include <cstdio>
static const void *func[512];
static const char *names[512];
static int registered, calls;
static const char *symbol;
static dim3 grid, block;
static size_t smem;
static void *stream;
static bool pending;
extern "C" {
void **__cudaRegisterFatBinary(void *f) { static void *p; p=f; return &p; }
void __cudaRegisterFatBinaryEnd(void **) {}
void __cudaUnregisterFatBinary(void **) {}
void __cudaRegisterVar(void **,char *,char *,const char *,int,size_t,int,int) {}
void __cudaRegisterFunction(void **,const char *ptr,char *,const char *s,int,uint3 *,uint3 *,dim3 *,dim3 *,int *) {
    assert(registered<512 && s && ptr);
    func[registered]=ptr;
    names[registered++]=s;
}
cudaError_t cudaFuncSetAttribute(const void *,cudaFuncAttribute,int) {return cudaSuccess;}
const char *cudaGetErrorString(cudaError_t) {return "test runtime";}
cudaError_t cudaGetLastError() {return cudaSuccess;}
unsigned __cudaPushCallConfiguration(dim3 g,dim3 b,size_t s,void *q) {
    assert(!pending);pending=true;grid=g;block=b;smem=s;stream=q;return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3 *g,dim3 *b,size_t *s,void *q) {
    assert(pending);pending=false;*g=grid;*b=block;*s=smem;*static_cast<void **>(q)=stream;return cudaSuccess;
}
cudaError_t cudaLaunchKernel(const void *p,dim3 g,dim3 b,void **a,size_t s,cudaStream_t q) {
    assert(!pending && ++calls==1 && q==nullptr && s==smem && smem>0);
    assert(g.x==grid.x && g.y==grid.y && g.z==1 && b.x==32 && b.y==8 && b.z==1);
    assert(*static_cast<float **>(a[6])==nullptr);
    symbol=nullptr;
    for(int k=0;k<registered;k++) if(func[k]==p) symbol=names[k];
    assert(symbol);
    return cudaSuccess;
}
void verify_launch(int j,int columns,int direct) {
    assert(!pending && calls==1);
    std::string prefix="_Z9mul_mat_qIL9ggml_type13ELi"+std::to_string(j)+
        "ELb0EL9ggml_prec30ELb0ELb"+std::to_string(direct)+"EE";
    assert(std::string(symbol).find(prefix)==0);
    // The test double reports cc 800 to an sm_86-only build on the
    // third launch. This selects the stock non-streaming 64-row fallback.
    static int trial=0;
    if (trial++%7==2) {
        assert(!direct && grid.x==unsigned(columns) && grid.y==32);
    } else {
        assert(grid.x==unsigned(columns*(direct?1:16)) && grid.y==unsigned(direct?16:1));
    }
    std::printf("%d %d %d %u %u %zu\n",j,columns,direct,grid.x,grid.y,smem);
    calls=0;
}
}
