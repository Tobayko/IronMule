// Controlled synthetic packets only. The offline builder invokes host workers only.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace bridge83 {
static void check(bool ok){ if(!ok)std::exit(2); }
static_assert(sizeof(block_q4_K)==144 && sizeof(block_q5_K)==176 && sizeof(block_q8_1)==36);
template<class T> static void take(T *p,size_t n){check(std::fread(p,sizeof(T),n,stdin)==n);}

template<class T> struct buffer {
    std::vector<T> host;
    T *p;
    const size_t n;
    explicit buffer(size_t size):host(size+128),p(host.data()),n(size){
        std::memset(host.data(),0xa5,host.size()*sizeof(T));
#if IM_DEVICE
        check(cudaMalloc((void **)&p,host.size()*sizeof(T))==cudaSuccess);
#endif
    }
    T *data(){return p+64;}
    T *base(){return host.data()+64;}
    void upload(){
#if IM_DEVICE
        check(cudaMemcpy(p,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess);
#endif
    }
    void input(){take(base(),n);upload();}
    void output(){
#if IM_DEVICE
        check(cudaMemcpy(host.data(),p,host.size()*sizeof(T),cudaMemcpyDeviceToHost)==cudaSuccess);
#endif
        const auto *a=(const unsigned char *)host.data();
        for(size_t i=0;i<64*sizeof(T);++i)check(a[i]==0xa5 && a[i+(n+64)*sizeof(T)]==0xa5);
        check(std::fwrite(a,sizeof(T),host.size(),stdout)==host.size());
    }
    ~buffer(){
#if IM_DEVICE
        check(cudaFree(p)==cudaSuccess);
#endif
    }
    buffer(const buffer&)=delete;
    buffer& operator=(const buffer&)=delete;
};

template<class T> static void weights(buffer<T> &matrix,int shift){
    for(int i=0;i<8;i++){
        auto ptr=matrix.base()+17*i*4096;
        take(ptr,4096);
        std::memcpy(ptr+136*4096,ptr,4096*sizeof(T));
    }
    for(int i=0;i<8;i++){
        auto ptr=matrix.base()+(17*i+1)*4096;
        std::memcpy(ptr,matrix.base()+17*((i+shift)%8)*4096,4096*sizeof(T));
    }
    matrix.upload();
}

static void validate(const int *ids){
    for(int t=0;t<2;t++){
        bool seen[256]={};
        for(int s=0;s<256;++s){
            const int e=ids[256*t+s];
            if(s>=8){ check(e==-1); continue; }
            check(e>=0 && e<256 && (e%17==0 || (e%17==1 && e/17<8)) && !seen[e]);
            seen[e]=true;
        }
    }
}

static void execute(){
    unsigned char mode;
    take(&mode,1);check(mode<=3);
    int roster[6*512];
    take(roster,6*512);
    for(int b=0;b<6;b++)validate(roster+512*b);
#if IM_DEVICE
    int count=0;
    cudaDeviceProp prop{};
    check(cudaGetDeviceCount(&count)==cudaSuccess && count==1);
    check(cudaGetDeviceProperties(&prop,0)==cudaSuccess && prop.major==8 && prop.minor==6);
    check(std::strcmp(prop.name,"NVIDIA RTX A6000")==0 && prop.warpSize==32);
#endif
    buffer<block_q8_1> input(128);
    buffer<float> mix(16);
    input.input();mix.input();
    buffer<block_q4_K> up(256*4096),gate(256*4096);
    buffer<block_q5_K> down(256*4096);
    weights(up,1);weights(gate,1);weights(down,3);
    check(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    for(int b=0;b<6;b++){
        buffer<int> ids(512);
        std::memcpy(ids.base(),roster+b*512,512*sizeof(int));
        buffer<float> a(8192),out(32768),dest(4096);
        buffer<block_q8_1> q(256);
        ids.upload();a.upload();q.upload();out.upload();dest.upload();
#if IM_DEVICE
        const dim3 threads(32,2,1);
        ggml_cuda_mm_fusion_args_device fusion{};
        fusion.gate=gate.data();
        fusion.glu_op=GGML_GLU_OP_SWIGLU;
        if(mode&1)im_pair4<<<dim3(256,8),threads>>>(up.data(),gate.data(),input.data(),ids.data(),a.data());
        else im_probe<<<dim3(256,8),threads>>>(up.data(),input.data(),ids.data(),fusion,
            a.data(),2048,make_uint3(1,0,1),512,8,64,4096,4096,64,512,2,256);
        check(cudaGetLastError()==cudaSuccess);
        quantize_q8_1<<<dim3(2,8,2),256>>>(a.data(),q.data(),512,512,4096,8192,512,8,make_uint3(1,1,2));
        check(cudaGetLastError()==cudaSuccess);
        if(mode&2)im_pair5<<<dim3(1024,8),threads>>>(down.data(),q.data(),ids.data(),out.data());
        else im_stock5<<<dim3(1024,8),threads>>>(down.data(),q.data(),ids.data(),{},
            out.data(),512,make_uint3(1,3,8),2048,2,128,16384,4096,16,2048,2,256);
        check(cudaGetLastError()==cudaSuccess);
        moe_weighted_reduction_f32<<<dim3(2,8),256>>>(out.data(),nullptr,mix.data(),dest.data(),2048,8);
        check(cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess);
#else
        host83<true>(up.data(),gate.data(),input.data(),ids.data(),a.data(),mode&1);
        quant83(a.data(),q.data());
        host83<false>(down.data(),nullptr,q.data(),ids.data(),out.data(),mode&2);
        merge83(out.data(),mix.data(),dest.data());
#endif
        ids.output();a.output();q.output();out.output();dest.output();
    }
}
}
int main(){bridge83::execute();return std::fflush(stdout)==0?0:2;}
