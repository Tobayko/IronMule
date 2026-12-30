// Stand-alone execution of the ownership and address expressions from V260.
// Only ranks enter the worker. No weights, GPU libraries or controller state.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct ggml_cuda_mm_id_tile_spec {
    int expert, col_low, col_high, padding;
};
#define IM259_FN static inline
#include "tail.h"
#undef IM259_FN

static_assert(sizeof(int) == 4 && sizeof(im259_work) == 12);
static void require(bool condition) {
    if (!condition) std::abort();
}
static void read_exact(FILE* src, void* out, size_t count) {
    require(std::fread(out, 1, count, src)==count);
}

static void trial(FILE *src) {
    int n = 0;
    read_exact(src,&n,sizeof n);
    require(n >= 2 && n <= 256);
    int slots = n*8;
    unsigned char ranks[2048]{};
    read_exact(src,ranks,slots);
    std::array<int,256> histogram{};
    for (int i=0;i<slots;i++) {
        for (int j=i&~7;j<i;j++) require(ranks[j]!=ranks[i]);
        ++histogram[ranks[i]];
    }

    // Rebuild using seam containment, independently from the Python mapper.
    ggml_cuda_mm_id_tile_spec table[512]{};
    int mapped[2048]{},head = 0;
    for (int e=0;e<256;e++) {
        int upper = head + histogram[e];
        int cursor = head;
        for (int i=0;i<slots;i++) if (ranks[i] == e) mapped[cursor++]=i;
        require(cursor==upper);
        table[n+e]={e,upper,upper,0};
        while (head<upper) {
            int stop=std::min(head+8,upper);
            int next=(head+7)&~7;
            int index=next<stop ? next/8 : n+e;
            require(table[index].col_low==table[index].col_high);
            table[index]={e,head,stop,0};
            head=stop;
        }
    }
    require(head==slots);
    int writes[2048]{};
    int tiles=0, reuse=0;
    for (int i=0;i<n+256;i++) {
        auto output=im259_pick(table,i,slots);
        require(std::fwrite(&output,sizeof(output),1,stdout)==1);
        if (output.expert<0) {
            require(output.expert==-1 && !output.low && !output.high);
            continue;
        }
        int live=output.high-output.low;
        require(live>=1 && live<=16 && output.low>=0 && output.high<=slots && output.expert<256);
        tiles++;
        reuse += live>8;
        for (int j=0;j<live;j++) {
            int id=mapped[output.low+j];
            require(id>=0 && id<slots && ranks[id]==output.expert && ++writes[id]==1);
        }
        for (int row=0;row<512;row+=64) {
            int x=im259_weight(output.expert,row);
            require(x==4096*output.expert+8*row && x>=0 && x+64*8<=1048576);
        }
        // Every live 16-byte vector is copied exactly once across each
        // 128-value half-block. Inactive lanes use a safe in-range address.
        int count=0;
        for (int k=0;k<16;k++) {
            for (int v=0;v<(live>8 ? 144 : 72);v++) {
                bool valid=v<9*live;
                int word=36*output.low + im259_word(slots,0,k,v,valid);
                require(word>=0 && (word&3)==0 && word+4<=slots*36*16);
                if (valid) {
                    int column=(word/36)%slots;
                    require(word/(36*slots)==k && column==output.low+v/9 && word%36==4*(v%9));
                    count++;
                } else {
                    require(word==36*(slots*k+output.low));
                }
            }
        }
        require(count==16*9*live);
    }
    require(std::all_of(writes,writes+slots,[](int n){ return n==1; }));
    int old=0,new_count=0;
    for (int c:histogram) {
        old+=(c+7)/8;
        new_count+=(c+15)/16;
    }
    require(old-new_count==reuse && tiles==new_count);
}

int main() {
    FILE* src=std::fopen("/vectors","rb");
    require(src);
    int jobs=0;
    read_exact(src,&jobs,sizeof jobs);
    require(jobs>0 && jobs<=1400);
    for (int n=0;n<jobs;n++) trial(src);
    require(std::fgetc(src)==EOF && !std::ferror(src));
    require(!std::fclose(src) && !std::fflush(stdout));
}
