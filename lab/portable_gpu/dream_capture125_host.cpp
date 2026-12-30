// Scalar test driver for the exact packet writer shared with the device probe.
// Read only the bounded local synthetic vectors supplied by the supervisor.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert, col_low, col_high, padding;
};
#include "dream_capture125.cuh"

static void read_exact(void *out, size_t bytes) {
    if (std::fread(out,1,bytes,stdin)!=bytes) std::abort();
}
int main() {
    static_assert(sizeof(im125_ticket)==44);
    static_assert(sizeof(ggml_cuda_mm_id_tile_spec)==16);
    if (!std::freopen("/vectors","rb",stdin)) return 1;
    int count=0;
    read_exact(&count,4);
    if (count < 1 || count > 32) return 2;
    for (int sample=0;sample<count;++sample) {
        for (int ordinal=0;ordinal<39;++ordinal) {
            im125_ticket t{};
            read_exact(&t,sizeof(t));
            if (t.n<1 || t.n>298 || t.stride<8 || t.stride>4096 ||
                (t.width!=8 && t.width!=16)) return 3;
            const int size=8*t.n;
            const int nt=256+(size+t.width-1)/t.width;
            const int words=16+nt*4+size*3;
            std::vector<ggml_cuda_mm_id_tile_spec> table(nt);
            std::vector<int32_t> dst(size+t.width-1,-1),inverse(size),ids(t.n*t.stride);
            std::vector<uint32_t> result(words+2,0xfefefefeU);
            read_exact(table.data(),nt*16);
            read_exact(dst.data(),size*4);
            read_exact(inverse.data(),size*4);
            read_exact(ids.data(),ids.size()*4);
            for (int tid=4095;tid>=0;--tid)
                im125_pack(tid,4096,ordinal,t,ids.data(),table.data(),dst.data(),
                           inverse.data(),result.data()+1);
            if (result.front()!=0xfefefefeU || result.back()!=0xfefefefeU) return 4;
            if (std::fwrite(result.data()+1,4,words,stdout)!=size_t(words)) return 5;
        }
    }
    return std::fgetc(stdin)==EOF ? 0 : 6;
}
