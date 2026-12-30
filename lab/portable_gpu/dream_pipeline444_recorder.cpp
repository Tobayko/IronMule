// CPU recorder for the CUDA runtime API. No loader, device memory or driver.
// Do not link this into an application. Every failure is fatal even if
// NDEBUG was set in either of the objects being examined.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(bool valid) {
    if (!valid) std::_Exit(96);
}
template<class T> static T read_at(void **args,int n) {
    T value{};
    check(args[n]!=nullptr);
    std::memcpy(&value,args[n],sizeof(T));
    return value;
}
static const void *func[512];
static const char *names[512];
static int registered,calls;
static const char *symbol;
static dim3 grid,block;
static size_t smem;
static void *stream;
static bool pending,armed;
static const void *const *pointers;
static const int *fields;
static int rows,trial,selected,width,tiles;
static float limit;
static cudaStream_t queue;
extern "C" {
void **__cudaRegisterFatBinary(void *f) {static void *p;check(f);p=f;return &p;}
void __cudaRegisterFatBinaryEnd(void **) {}
void __cudaUnregisterFatBinary(void **) {}
void __cudaRegisterVar(void **,char *,char *,const char *,int,size_t,int,int) {}
void __cudaRegisterFunction(void **,const char *ptr,char *,const char *s,int,uint3 *,uint3 *,dim3 *,dim3 *,int *) {
    check(registered<512 && s && ptr);
    for(int k=0;k<registered;++k) check(ptr!=func[k] && std::strcmp(names[k],s)!=0);
    func[registered]=ptr;
    names[registered++]=s;
}
cudaError_t cudaFuncSetAttribute(const void *,cudaFuncAttribute,int) {return cudaSuccess;}
const char *cudaGetErrorString(cudaError_t) {return "recording runtime";}
cudaError_t cudaGetLastError() {return cudaSuccess;}
unsigned __cudaPushCallConfiguration(dim3 g,dim3 b,size_t s,void *q) {
    check(armed && !pending && calls==0 && s>0 && q==queue);
    pending=true;grid=g;block=b;smem=s;stream=q;
    return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3 *g,dim3 *b,size_t *s,void *q) {
    check(armed && pending && !calls && g && b && s && q);
    pending=false;*g=grid;*b=block;*s=smem;*static_cast<void **>(q)=stream;
    return cudaSuccess;
}
cudaError_t cudaLaunchKernel(const void *p,dim3 g,dim3 b,void **a,size_t s,cudaStream_t q) {
    check(armed && !pending && ++calls==1 && q==queue && s==smem && smem>0 && a);
    check(g.x==grid.x && g.y==grid.y && g.z==grid.z && b.x==block.x && b.y==block.y && b.z==block.z);
    symbol=nullptr;
    for(int k=0;k<registered;++k) if(func[k]==p) symbol=names[k];
    check(symbol!=nullptr);
    const bool standard=std::strstr(symbol,"_Z9mul_mat_qI")==symbol;
    check(standard || std::strstr(symbol,"im_pipe440_") || std::strstr(symbol,"im_warp433_"));
    for(int i=0;i<6;++i) check(read_at<const void *>(a,i)==pointers[i]);
    if(standard) {
        const int address_index[]={6,7,10,11};
        for(int i=0;i<4;++i) check(read_at<const void *>(a,address_index[i])==pointers[6+i]);
        const int value_index[]={8,13,14,15,16,17,20,21,22,25,26,27};
        for(int i=0;i<12;++i) check(read_at<int>(a,value_index[i])==fields[i]);
        check(read_at<float>(a,9)==limit);
    } else {
        check(read_at<int>(a,6)==fields[2] && read_at<int>(a,7)==fields[0]);
        check(read_at<float>(a,8)==limit);
    }
    return cudaSuccess;
}
void im444_prepare(int n,int variation,int best,int j,int count,const void *const *ptrs,const int *values,cudaStream_t q,float bound) {
    check(!pending && !armed && !calls && ptrs && values && registered>0);
    rows=n;trial=variation;selected=best;width=j;tiles=count;
    queue=q;pointers=ptrs;fields=values;limit=bound;armed=true;
}
void im444_collect() {
    check(armed && !pending && calls==1 && symbol);
    std::printf("%d %d %d %d %d %d %u %u %u %u %u %u %zu %d %s\n",rows,trial,selected,width,tiles,registered,
        grid.x,grid.y,grid.z,block.x,block.y,block.z,smem,int(queue!=nullptr),symbol);
    calls=0;armed=false;pointers=nullptr;fields=nullptr;symbol=nullptr;
}
}
