// CPU instrumentation only. The controller inserts a digest-checked fragment
// of the dense Stream-K consumer. No model data, CUDA API or timing.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct uint2 { int x, y; };
struct Divisor { int z; };
int fastdiv(int n, Divisor d) { assert(n >= 0); return n/d.z; }
int fastmodulo(int n, Divisor d) { assert(n >= 0); return n%d.z; }
uint2 fast_div_modulo(int n, Divisor d) { return {fastdiv(n,d),fastmodulo(n,d)}; }

struct Trace {
    int J, grid, lane, warp;
    int count = 0, path[1024] = {};
    long long accesses = 0;
    float operator[](int offset) {
        const int x = offset/(128*J);
        const int col = offset/128%J;
        assert(x >= 0 && x < grid && offset%128 == lane && col%4 == warp);
        if (col < 4) {
            assert(count < grid);
            path[count++] = x;
        }
        assert(count > 0 && x == path[count-1]);
        ++accesses;
        // Exact synthetic payload, unique column/lane contribution plus source.
        return float(x+1+col+lane);
    }
};
template<int J>
void consume(uint2 blockIdx, uint2 threadIdx, uint2 gridDim, Trace &tmp_last_tile,
             float *dst, int nrows_x, int ncols_dst, Divisor blocks_per_ne00, Divisor ntj) {
    constexpr int nwarps=4, warp_size=32, I=128, blocks_per_iter=8;
    const int stride_col_dst=nrows_x, stride_channel_dst=0, stride_sample_dst=0;
    const Divisor nchannels_y{1}, nsamples_y{1};
    const bool fallback=nrows_x%128!=0;
    const int *ids_dst=nullptr;
    // PINNED_DENSE_BODY
}

template<int J>
void check(int n, int k, int m, int g) {
    const int cols=(n+J-1)/J;
    std::vector<float> output(n*m,0.0f);
    long long reads=0, writes=0;
    std::printf("%d %d %d %d %d\n",n,k,m,J,g);
    for (int x=0;x<g;++x) {
        const int start=x*((m+127)/128)*cols*(k/256)/g;
        const int tile=start/(k/256);
        assert(tile < ((m+127)/128)*cols);
        const int row_origin=(tile/cols)*128, col_origin=(tile%cols)*J;
        Trace first{J,g,0,0};
        for (int lane=0;lane<128;++lane) for (int warp=0;warp<4;++warp) {
            Trace trace{J,g,lane,warp};
            consume<J>({x,lane/32},{lane%32,warp},{g,4},trace,output.data(),
                       m,n,{k/32},{cols});
            if (!lane && !warp) first=trace;
            assert(trace.count==first.count && trace.accesses==trace.count*(J/4));
            reads+=trace.accesses;
            if (trace.count==0) continue;
            for (int b=0;b<trace.count;++b) assert(trace.path[b]==first.path[b]);
            if (row_origin+lane>=m) continue;
            for (int j=warp;j<J && j+col_origin<n;j+=4) {
                int expected=0;
                for (int b=0;b<trace.count;++b) expected+=trace.path[b]+1+j+lane;
                auto &cell=output.at((j+col_origin)*m+row_origin+lane);
                assert(cell==float(expected) && expected>0);
                cell=0;
                ++writes;
            }
        }
        if (!first.count) continue;
        std::printf("%d %d",x,tile);
        for (int b=0;b<first.count;++b) std::printf(" %d",first.path[b]);
        std::puts("");
    }
    for (float cell: output) assert(cell==0);
    std::printf("-1 %lld %lld\n",reads,writes);
}
int main() {
    FILE *f=std::fopen("/schedule","r");
    assert(f);
    int n,k,m,j,g;
    while (std::fscanf(f,"%d%d%d%d%d",&n,&k,&m,&j,&g)==5) {
        assert(n>0 && n<=512 && k>0 && k<=4096 && k%256==0 && m>0 && m<=8192 && g>0 && g<=84);
        switch (j) {
#define PROBE(J) case J: check<J>(n,k,m,g); break
            PROBE(8); PROBE(16); PROBE(32); PROBE(40); PROBE(64);
            PROBE(96); PROBE(112); PROBE(128);
#undef PROBE
            default: std::abort();
        }
    }
    assert(std::feof(f) && !std::ferror(f));
    std::fclose(f);
}
