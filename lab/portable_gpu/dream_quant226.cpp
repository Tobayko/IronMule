// Integration harness appended to the unchanged, source-bound V222 kernel.
#include <vector>
#include <algorithm>
#include <array>
extern "C" {
void quantize_row_q4_K_ref(const float *,block_q4_K *,int64_t);
void quantize_row_q8_K_ref(const float *,block_q8_K *,int64_t);
unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
}
namespace ggml::cpu::repack {
template<class T,int64_t I,int64_t N> int repack(ggml_tensor*,const void*,size_t);
template<> int repack<block_q4_K,8,8>(ggml_tensor*,const void*,size_t);
}

static_assert(sizeof(block_q4_K)==144 && sizeof(float)==4);
constexpr int K=2048,C=512,E=256,R=460,MAX_N=298;
static_assert(K%256==0 && C%8==0);
using Row=std::array<float,C>;
static_assert(sizeof(Row)==C*4);
using Bank=std::vector<W>;
static void send(const void *p,size_t n) {
    check(std::fwrite(p,1,n,stdout)==n);
}
static void seal(const void *p,size_t n) {
    unsigned char hash[32];
    check(SHA256(static_cast<const unsigned char*>(p),n,hash)==hash);
    send(hash,sizeof(hash));
}
static void input(FILE *f,float *x) {
    uint8_t bytes[K];
    read_exact(f,bytes,K);
    for(int j=0;j<K;j++) x[j]=(int(bytes[j])-128)*(1+(j/32)%13)*0x1p-12f;
}
static void weights(FILE *f,Bank &bank) {
    std::vector<block_q4_K> base(C*8),source(C*8);
    alignas(64) float x[K];
    for(int c=0;c<C;c++) {
        input(f,x);
        quantize_row_q4_K_ref(x,base.data()+8*c,K);
    }
    send(base.data(),base.size()*sizeof(block_q4_K));
    for(int e=0;e<E;e++) {
        for(int c=0;c<C;c++) {
            int from=(c+73*e)%C;
            std::memcpy(source.data()+8*c,base.data()+8*from,8*sizeof(block_q4_K));
        }
        ggml_tensor t{};
        t.type=GGML_TYPE_Q4_K;
        t.ne[0]=K;t.ne[1]=C;t.ne[2]=t.ne[3]=1;
        t.data=bank.data()+e*C;
        const size_t len=source.size()*sizeof(block_q4_K);
        check(ggml::cpu::repack::repack<block_q4_K,8,8>(&t,source.data(),len)==0);
        seal(t.data,len);
    }
}
static void activations(FILE *f,const Bank &bank,std::vector<Y> &clean) {
    alignas(64) float x[K];
    uint32_t zero=0,stale=0,single=0,multi=0;
    for(int r=0;r<R;r++) {
        input(f,x);
        Y dirty{};
        for(auto &b:dirty) for(auto &v:b.bsums) v=0x3131;
        // A zero block may leave the sums untouched in a reused buffer.
        std::memset(clean[r].data(),0,sizeof(Y));
        quantize_row_q8_K_ref(x,clean[r].data(),K);
        quantize_row_q8_K_ref(x,dirty.data(),K);
        bool has_zero=false;
        for(int j=0;j<8;j++){
            auto &a=clean[r][j],&b=dirty[j];
            check(bits(a.d)==bits(b.d) && std::memcmp(a.qs,b.qs,sizeof(a.qs))==0);
            if(a.d==0) {
                ++zero;
                has_zero=true;
                for(auto v:a.bsums) check(v==0);
                for(auto v:b.bsums) stale+=v==0x3131;
            } else check(std::memcmp(a.bsums,b.bsums,sizeof(a.bsums))==0);
        }
        if(has_zero) {
            const W *w=bank.data()+(r%E)*C;
            Row ref{},probe{};
            ggml_gemv_q4_K_8x8_q8_K(K,ref.data(),C,w,clean[r].data(),1,C);
            ggml_gemv_q4_K_8x8_q8_K(K,probe.data(),C,w,dirty.data(),1,C);
            Y test[2]={clean[r],dirty};
            const int index[4]={0,8,0,8};
            Panel panel{};
            panel.gather(test,index);
            Output out[4];
            std::memset(out,0x5a,sizeof out);
            check(repair(w,panel.packed,2,256,8,out)==512);
            verify(out,2,256);
            for(int c=0;c<C;c++) single+=bits(ref[c])!=bits(probe[c]);
            for(int c=0;c<256;c++) {
                check(bits(ref[c])==bits(out[0].lane[c]));
                multi+=bits(out[0].lane[c])!=bits(out[1].lane[c]);
            }
        }
    }
    send(clean.data(),R*sizeof(Y));
    const uint32_t meta[]={zero,stale,single,multi};
    send(meta,sizeof(meta));
}
struct Count {
    uint32_t panels=0,updates=0;
    std::vector<uint16_t> route;
};
static Count grouped(const Bank &bank,const std::vector<Y> &y,const uint8_t *ids,
                     int count,Row *dst) {
    Count ledger;
    std::array<int,E+1> starts{};
    for(int k=0;k<count;k++) ++starts[ids[k]+1];
    for(int e=0;e<E;e++) starts[e+1]+=starts[e];
    auto pos=starts;
    std::vector<int> by_expert(count);
    for(int k=0;k<count;k++) by_expert[pos[ids[k]]++]=k;
    std::vector<uint8_t> written(count);
    for(int e=0;e<E;e++) {
        for(int begin=starts[e];begin<starts[e+1];begin+=4) {
            const int active=std::min(4,starts[e+1]-begin);
            int index[4];
            for(int i=0;i<4;i++) index[i]=by_expert[begin+(i<active?i:0)];
            Panel panel{};
            panel.gather(y.data(),index);
            ++ledger.panels;
            for(int i=0;i<active;i++) {
                check(ids[index[i]]==e);
                ledger.route.push_back(uint16_t(((active-1)<<12)|index[i]));
            }
            for(int half=0;half<2;half++) {
                Output part[4];
                std::memset(part,0x5a,sizeof part);
                ledger.updates+=repair(bank.data()+C*e+256*half,panel.packed,active,256,8,part);
                verify(part,active,256);
                for(int i=0;i<active;i++) {
                    int k=index[i];
                    check(written[k]==((1<<half)-1));
                    std::memcpy(dst[k].data()+256*half,part[i].lane,sizeof(part[i].lane));
                    written[k]|=1<<half;
                }
            }
        }
    }
    for(auto marker:written) check(marker==3);
    check(int(ledger.route.size())==count && int(ledger.updates)==count*C);
    return ledger;
}
static void run(FILE *f,const Bank &bank,const std::vector<Y> &all) {
    uint32_t spec[3];
    read_exact(f,spec,sizeof spec);
    int id=spec[0],n=spec[1],slot=spec[2];
    check(id>=54 && id<72 && (n==110||n==52||n==298) && (slot==0||slot==1));
    int offset=n==110?0:(n==52?110:162);
    int count=8*n;
    std::vector<uint8_t> ids(count);
    read_exact(f,ids.data(),count);
    std::vector<Y> y(n);
    for(int j=0;j<n;j++) y[j]=all[offset+(j+slot*(n/2))%n];
    for(int order=0;order<2;order++) {
        std::vector<Row> a(count+2),b(count+2),aa(count+2);
        for(auto buf:{a.data(),b.data(),aa.data()}) std::memset(buf,0x5a,(count+2)*sizeof(Row));
        auto baseline=[&](Row *out) {
            for(int k=0;k<count;k++)
                ggml_gemv_q4_K_8x8_q8_K(K,out[k].data(),C,bank.data()+C*ids[k],y[k/8].data(),1,C);
        };
        if(!order) baseline(a.data()+1);
        auto ledger=grouped(bank,y,ids.data(),count,b.data()+1);
        if(order) baseline(a.data()+1);
        baseline(aa.data()+1);
        uint32_t misses=0,drift=0;
        for(int k=1;k<=count;k++) for(int c=0;c<C;c++) {
            misses+=bits(a[k][c])!=bits(b[k][c]);
            drift+=bits(a[k][c])!=bits(aa[k][c]);
        }
        uint32_t info[]={spec[0],spec[1],spec[2],uint32_t(order),ledger.panels,
                         ledger.updates,misses,drift};
        send(info,sizeof info);
        send(ledger.route.data(),ledger.route.size()*2);
        for(auto buf:{a.data(),b.data(),aa.data()}) {
            for(int c=0;c<C;c++) check(bits(buf[0][c])==GUARD && bits(buf[count+1][c])==GUARD);
            seal(buf+1,count*sizeof(Row));
        }
    }
}
int main() {
    check((_mm_getcsr()&(0x6000|0x8000|0x40))==0);
    FILE *f=std::fopen("/schedule","rb");
    check(f!=nullptr);
    send("IM226v1",8);
    Bank bank(E*C);
    std::vector<Y> clean(R);
    weights(f,bank);
    activations(f,bank,clean);
    for(int i=0;i<18;i++) run(f,bank,clean);
    check(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    check(std::fclose(f)==0);
    send("DONE226",8);
    check(std::fflush(stdout)==0);
}
