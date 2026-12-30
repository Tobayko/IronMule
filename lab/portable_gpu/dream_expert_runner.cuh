// Append only to the pinned SM86 unit or its host transcription.
// Fixed packet length, explicit input strides, and no clocks or serving path.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace fixture {
static void check(bool valid) {
    if (!valid) std::exit(2);
}
template <class T> static void take(T *dst, size_t count) {
    check(std::fread(dst,sizeof(T),count,stdin)==count);
}

constexpr int k=2048, rows=512, guard=64;
static_assert(sizeof(block_q4_K)==144 && sizeof(block_q8_1)==36);
static_assert(k%256==0 && rows%2==0);

struct layout {
    int ids, row, x, channels, y, ycol, dst, dcol;
    bool bias;
};

struct projection {
    std::vector<block_q4_K> w;
    std::vector<float> bias;
    projection(const layout &l): w(256*l.x), bias(256*l.dst) {
        for (int i=0; i<8; ++i) {
            for (int r=0; r<rows; ++r) {
                auto p=w.data()+17*i*l.x+r*l.row;
                take(p,8);
                // The inactive copy has a different physical expert ID.
                std::memcpy(p+17*8*l.x,p,8*sizeof(*p));
            }
        }
        for (int i=0; i<8; ++i) {
            auto p=bias.data()+17*i*l.dst;
            take(p,rows);
            std::memcpy(p+17*8*l.dst,p,rows*sizeof(float));
        }
    }
};

template<class T> struct buffer {
    T *ptr;
    size_t size;
    explicit buffer(std::vector<T> &host): ptr(host.data()),size(host.size()*sizeof(T)) {
#if IM_DEVICE
        check(cudaMalloc((void **)&ptr,size)==cudaSuccess);
        check(cudaMemcpy(ptr,host.data(),size,cudaMemcpyHostToDevice)==cudaSuccess);
#endif
    }
    void read(std::vector<T> &host) {
#if IM_DEVICE
        check(cudaMemcpy(host.data(),ptr,size,cudaMemcpyDeviceToHost)==cudaSuccess);
#else
        check(ptr==host.data());
#endif
    }
    ~buffer() {
#if IM_DEVICE
        check(cudaFree(ptr)==cudaSuccess);
#endif
    }
    buffer(const buffer&)=delete;
    buffer& operator=(const buffer&)=delete;
};

static void run(const layout &l) {
    std::vector<block_q8_1> a(2*l.ycol);
    for (int t=0;t<2;t++) for (int c=0;c<l.channels;c++) take(a.data()+t*l.ycol+c*l.y,64);
    projection up(l),gate(l);
    std::vector<int32_t> ids(8*l.ids);
    take(ids.data(),ids.size());
    check(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    for (int h=0;h<4;h++) for (int t=0;t<2;t++) for (int s=0;s<l.ids;s++) {
        int route=s;
        if (t==1) route=h==3 ? (s+1)%8 : (s<4*h ? s : s+8);
        check(ids[(h*2+t)*l.ids+s]==(s<8 ? 17*route : -1));
    }
#if IM_DEVICE
    int count=0;
    cudaDeviceProp prop{};
    check(cudaGetDeviceCount(&count)==cudaSuccess && count==1);
    check(cudaGetDeviceProperties(&prop,0)==cudaSuccess && prop.major==8 && prop.minor==6);
    check(std::strcmp(prop.name,"NVIDIA RTX A6000")==0 && prop.warpSize==32);
#endif
    buffer<block_q4_K> w(up.w), g(gate.w);
    buffer<float> bx(up.bias), bg(gate.bias);
    buffer<block_q8_1> y(a);
    buffer<int32_t> idx(ids);
    for (int h=0;h<4;h++) for (int mode=0;mode<3;mode++) {
        ggml_cuda_mm_fusion_args_device fusion{};
        fusion.glu_op=GGML_GLU_OP_SWIGLU;
        fusion.gate=mode==2 ? g.ptr : nullptr;
        fusion.x_bias=l.bias ? (mode==1 ? bg.ptr : bx.ptr) : nullptr;
        fusion.gate_bias=l.bias && mode==2 ? bg.ptr : nullptr;
        std::vector<float> out(2*l.dcol+2*guard,-7777.75f);
        buffer<float> dest(out);
        const uint3 shape=make_uint3(1,l.channels==1 ? 0 : 3,l.channels);
#if IM_DEVICE
        im_probe<<<dim3(256,8,1),dim3(32,2,1)>>>(
#else
        im_probe(
#endif
            mode==1 ? g.ptr : w.ptr,y.ptr,idx.ptr+h*2*l.ids,fusion,dest.ptr+guard,
            k,shape,rows,l.row,l.ycol,l.dcol,l.x,l.y,l.dst,2,l.ids);
#if IM_DEVICE
        check(cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess);
#endif
        dest.read(out);
        check(std::fwrite(out.data(),sizeof(float),out.size(),stdout)==out.size());
    }
}
} // namespace fixture

int main() {
    unsigned char mode;
    fixture::take(&mode,1);
    fixture::check(mode<2);
    if (mode==0) fixture::run({256,8,4096,1,64,64,512,4096,false});
    else fixture::run({11,9,4613,8,67,539,520,4165,true});
    return std::fflush(stdout)==0 ? 0 : 2;
}
