// CPU only. The launcher must check the private, immutable GGUF excerpt's
// digest before starting this worker. Offsets are relative to that excerpt.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace route84 {
static void check(bool ok) { if (!ok) std::exit(2); }

struct Packet {
    int ids[16];
    float weights[16], norm[4096];
};
struct Stages {
    block_q8_1 input[128];
    float activation[8192];
    block_q8_1 quant[256];
    float down[32768], merged[4096];
};
struct Result {
    Stages stages;
    unsigned visits[4][2][2][8][9];
};
static_assert(sizeof(int)==4 && sizeof(unsigned)==4 && sizeof(float)==4);
static_assert(sizeof(block_q4_K)==144 && sizeof(block_q5_K)==176 && sizeof(block_q8_1)==36);
static_assert(sizeof(Packet)==16512 && sizeof(Stages)==194048 && sizeof(Result)==198656);
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
static Packet packets[40];
static Result results[40];

template<size_t N> static void finite(const float (&a)[N]) {
    for (float v:a) check(std::isfinite(v));
}
template<size_t N> static void finite(const block_q8_1 (&a)[N]) {
    for (const auto &v:a)
        check(std::isfinite(float(v.ds.x)) && std::isfinite(float(v.ds.y)));
}

static void validate(const Packet &p) {
    finite(p.norm);
    finite(p.weights);
    for (int t=0;t<2;++t) {
        bool seen[256]={};
        float total=0;
        for (int s=0;s<8;++s) {
            const int i=8*t+s, e=p.ids[i];
            check(0<=e && e<256 && !seen[e] && p.weights[i]>=0);
            seen[e]=true;
            total+=p.weights[i];
        }
        check(std::isfinite(total) && total>0);
    }
}

static void execute(const Packet &p, const unsigned char *model, int layer, Result &out) {
    // GGUF tensors ffn_{up,gate,down}_exps, in this order.
    static constexpr size_t offsets[4][3]=OFFSETS84;
    const auto *up=model+offsets[layer][0], *gate=model+offsets[layer][1],
               *down=model+offsets[layer][2];
    int ids[512];
    for (int &e:ids) e=-1;
    for (int i=0;i<16;++i) ids[(i/8)*256+i%8]=p.ids[i];
    for (int mode=0;mode<4;++mode) {
        std::memset(visits83,0,sizeof(visits83));
        replay84=mode!=0;
        Stages a{};
        quant83(p.norm,a.input,128);
        finite(a.input);
        host83<true>(up,gate,a.input,ids,a.activation,mode&1);
        finite(a.activation);
        quant83(a.activation,a.quant,256);
        finite(a.quant);
        host83<false>(down,nullptr,a.quant,ids,a.down,mode&2);
        finite(a.down);
        merge83(a.down,p.weights,a.merged);
        finite(a.merged);
        if (!mode) out.stages=a;
        else check(std::memcmp(&a,&out.stages,sizeof(a))==0);
        for (int stage=0;stage<2;++stage) for (int t=0;t<2;++t) for (int s=0;s<8;++s) {
            int bin=0;
            if (mode&(1<<stage)) for (int j=0;j<8;++j)
                if (p.ids[8*t+s]==p.ids[8*(1-t)+j]) bin=j+1;
            for (int j=0;j<9;++j)
                check(visits83[stage][t][s][j]==(j==bin?(bin?32768u:65536u):0u));
        }
        std::memcpy(out.visits[mode],visits83,sizeof(visits83));
    }
}
}
int main(int argc,char **argv) {
    using namespace route84;
    check(argc==2 && std::fread(packets,sizeof(packets),1,stdin)==1);
    check(std::fgetc(stdin)==EOF && !std::ferror(stdin));
    for (const auto &p:packets) validate(p);
    const int fd=open(argv[1],O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    struct stat status{};
    check(fd>=0 && fstat(fd,&status)==0 && S_ISREG(status.st_mode) && status.st_size==3073228608LL);
    void *mapping=mmap(nullptr,status.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    check(mapping!=MAP_FAILED && close(fd)==0);
    for (int i=0;i<40;++i) execute(packets[i],static_cast<const unsigned char *>(mapping),i%4,results[i]);
    check(munmap(mapping,status.st_size)==0);
    check(std::fwrite(results,sizeof(results),1,stdout)==1 && std::fflush(stdout)==0);
}
