// Host-only test of the exact gather on strided buffers in an isolated worker.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>
#include "dream_witness250.cuh"

using Byte = unsigned char;
using Row = std::vector<Byte>;
static void check(bool valid) { if (!valid) std::abort(); }
static void read_exact(FILE * f, void * data, size_t count) {
    check(std::fread(data,1,count,f) == count);
}
struct Bank {
    std::unique_ptr<Byte, decltype(&std::free)> data;
    Bank(FILE * f,int expert,int bytes) :
        data(static_cast<Byte *>(std::calloc(256,bytes)),std::free) {
        check(data != nullptr);
        read_exact(f,data.get()+expert*bytes,bytes);
    }
};
static void one(FILE * f) {
    int32_t shape[4];
    uint32_t key[8];
    read_exact(f,shape,sizeof(shape));
    read_exact(f,key,sizeof(key));
    const auto [n,layer,row,rank] = shape;
    check(n>=2 && n<=256 && unsigned(layer)<4 && unsigned(row)<unsigned(n) && unsigned(rank)<8);
    const int route = 8*row+rank, size=8*n;
    Row ranks(size);
    read_exact(f,ranks.data(),size);
    std::vector<int32_t> padded(n*256,-1), dst(size), inv(size);
    for (int i=0;i<size;++i) padded[(i/8)*256+i%8]=ranks[i];
    std::iota(dst.begin(),dst.end(),0);
    std::stable_sort(dst.begin(),dst.end(),[&](int a,int b){return ranks[a]<ranks[b];});
    for (int i=0;i<size;++i) inv[dst[i]]=i;
    const int expert=ranks[route], compact=inv[route];
    Bank gate(f,expert,589824), up(f,expert,589824), down(f,expert,720896);
    Row x(n*8192,0xa5), glu(size*2048,0xa5), result(size*8192,0xa5);
    Row q4(size*2304,0xa5), q5(size*576,0xa5);
    read_exact(f,x.data()+row*8192,8192);
    read_exact(f,glu.data()+route*2048,2048);
    read_exact(f,result.data()+route*8192,8192);
    for (int b=0;b<16;++b) read_exact(f,q4.data()+144*(b*size+compact),144);
    for (int b=0;b<4;++b) read_exact(f,q5.data()+144*(b*size+compact),144);
    std::vector<uint32_t> pages(im250_words,~0u);
    for (int mode=0;mode<2;++mode) {
        im250_view v{pages.data(),mode?down.data.get():up.data.get(),mode?nullptr:gate.data.get(),
                     mode?q5.data():q4.data(),mode?glu.data():x.data(),mode?result.data():glu.data(),
                     layer,row,rank};
        int slot=layer*2+mode;
        auto emit = [&](int t){
            im250_gather(t,4096,slot,n,256,key,padded.data(),dst.data(),mode?dst.data():inv.data(),v);
        };
        // Mismatched and out-of-range compact slots must not read or publish data.
        if (mode) ++dst[compact]; else inv[route]=-1;
        for (int t=0;t<4096;++t) emit(t);
        const auto start=pages.begin()+(mode?im250_q4:0);
        check(std::all_of(start,pages.end(),[](auto w){return w==~0u;}));
        if (mode) --dst[compact]; else inv[route]=compact;
        // Descending order avoids relying on lane zero to run first.
        for (int t=4095;t>=0;--t) emit(t);
    }
    check(std::fwrite(pages.data(),4,pages.size(),stdout)==pages.size());
}
int main() {
    FILE * f=std::fopen("/vectors","rb");
    check(f!=nullptr);
    for(int i=0;i<4;++i) one(f);
    check(std::fgetc(f)==EOF && !std::ferror(f));
    check(!std::fclose(f) && !std::fflush(stdout));
}
