// Isolated CPU arithmetic only. Logical order of each output pair: split, fused.
#include <bit>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <immintrin.h>

extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
static void require(bool ok){if(!ok)std::abort();}
static_assert(sizeof(int)==4 && sizeof(float)==4 && std::endian::native==std::endian::little);
static float from16(unsigned short h){return _cvtsh_ss(h);}
static float round16(float x){return from16(_cvtss_sh(x,0));}
static float separate(float a,float b,float c){return a*b+c;}
static float joined(float a,float b,float c){return std::fma(a,b,c);}
#define FN static inline
// INSERT_ARITHMETIC

static_assert(sizeof(Acc)==8 && offsetof(Acc,split)==0);
using Bytes=std::vector<U>;
using Floats=std::vector<float>;
using Pairs=std::vector<Acc>;
template<class T> static std::vector<T> load(FILE *f,size_t n){
    std::vector<T> x(n);
    require(std::fread(x.data(),sizeof(T),n,f)==n);
    return x;
}
static void send(const void *p,size_t n){require(std::fwrite(p,1,n,stdout)==n);}
template<class T> static void commit(Bytes &record,const std::vector<T> &values){
    U h[32];
    require(SHA256((const U*)values.data(),values.size()*sizeof(T),h)==h);
    record.insert(record.end(),h,h+32);
}

static Bytes quantize(const Floats &x){
    require(x.size()%128==0);
    Bytes out(x.size()/128*144);
    for(size_t i=0;i<x.size();i+=32){
        U *p=out.data()+i/128*144;
        int g=int(i/32%4);
        float peak=0;
        for(int j=0;j<32;j++){
            require(std::isfinite(x[i+j]) && std::abs(x[i+j])<=1024);
            peak=std::fmax(peak,std::abs(x[i+j]));
        }
        float inv=peak>0?127.0f/peak:0;
        require(std::isfinite(inv));
        float d=peak>0?1.0f/inv:0;
        int sum=0;
        for(int j=0;j<32;j++){
            int q=int(std::round(x[i+j]*inv));
            require(q>=-127 && q<=127);
            p[16+g*32+j]=U(q);
            sum+=q;
        }
        unsigned short ds[]={_cvtss_sh(d,0),_cvtss_sh(d*float(sum),0)};
        require(std::isfinite(from16(ds[0])) && std::isfinite(from16(ds[1])));
        std::memcpy(p+4*g,ds,4);
    }
    return out;
}

// Adjacent pair sums cannot saturate int16: 2*31*127 = 7874.
static int dot32(__m256i a,const U *b){
    __m256i v=_mm256_loadu_si256((const __m256i*)b);
    __m256i sums=_mm256_madd_epi16(_mm256_maddubs_epi16(a,v),_mm256_set1_epi16(1));
    __m128i total=_mm_add_epi32(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1));
    total=_mm_hadd_epi32(total,total);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(total,total));
}

template<int bits,bool shared>
static Pairs project(const Bytes &bank,const Bytes &input,int n){
    constexpr int width=bits==4?1024:2048;
    constexpr int groups=bits==4?64:16;
    constexpr int stride=bits==4?144:176;
    require(int(bank.size())==width*(groups/8)*stride && int(input.size())==n*(groups/4)*144);
    Pairs result(n*width);
    if constexpr(shared) {
        for(int row=0;row<width;row++)for(int k=0;k<groups;k++){
            const U *p=bank.data()+(row*(groups/8)+k/8)*stride;
            alignas(32) U unpacked[32];
            for(int t=0;t<32;t++)unpacked[t]=U(weight(p,bits,k%8,t));
            __m256i a=_mm256_load_si256((const __m256i*)unpacked);
            for(int col=0;col<n;col++){
                const U *b=input.data()+(col*(groups/4)+k/4)*144;
                int dot=dot32(a,b+16+32*(k%4));
                advance(result[col*width+row],p,b,bits,k,dot);
            }
        }
    }else{
        for(int col=0;col<n;col++)for(int row=0;row<width;row++){
            Acc s{};
            for(int k=0;k<groups;k++){
                const U *p=bank.data()+(row*(groups/8)+k/8)*stride;
                const U *b=input.data()+(col*(groups/4)+k/4)*144;
                int dot=0;
                for(int t=0;t<32;t++){
                    int v=b[16+32*(k%4)+t];
                    dot+=int(weight(p,bits,k%8,t))*(v>=128?v-256:v);
                }
                advance(s,p,b,bits,k,dot);
            }
            result[col*width+row]=s;
        }
    }
    for(Acc s:result)require(std::isfinite(s.split) && std::isfinite(s.fma));
    return result;
}

template<bool shared>
static Bytes evaluate(const Floats &x,const Bytes &gate_up,const Bytes &down,int n){
    Bytes receipt;
    auto input=quantize(x);
    commit(receipt,input);
    auto gu=project<4,shared>(gate_up,input,n);
    commit(receipt,gu);
    for(int f:{0,1})for(int perturb:{0,1}){
        Floats act(512*n);
        auto pick=[f](Acc a){return f?a.fma:a.split;};
        for(int d=0;d<n;d++)for(int i=0;i<512;i++){
            int slot=d*1024+i;
            float g=pick(gu[slot]), u=pick(gu[slot+512]);
            require(std::abs(g)<80);
            float e=float(std::exp(-double(g)));
            if(perturb) e=std::nextafter(e,INFINITY);
            act[d*512+i]=u*(g/(1.0f+e));
        }
        auto ds=quantize(act);
        auto y=project<5,shared>(down,ds,n);
        commit(receipt,act);commit(receipt,ds);commit(receipt,y);
    }
    require(receipt.size()==448);
    return receipt;
}

int main(){
    FILE *f=std::fopen("/schedule","rb");
    require(f && load<int>(f,1)[0]==34);
    send("IMv247.\n",8);
    int total=0;
    for(int i=0;i<34;i++){
        auto meta=load<int>(f,4);
        int n=meta[3];
        require(meta[0]==i && meta[1]>=0 && meta[1]<4 && meta[2]>=0 && meta[2]<256 && n>0 && n<=16);
        auto x=load<float>(f,n*2048);
        auto gate_up=load<U>(f,1179648);
        auto down=load<U>(f,720896);
        total+=n;
        for(int order:{0,1}){
            Bytes a;
            if(!order)a=evaluate<false>(x,gate_up,down,n);
            auto b=evaluate<true>(x,gate_up,down,n);
            if(order)a=evaluate<false>(x,gate_up,down,n);
            auto aa=evaluate<false>(x,gate_up,down,n);
            Bytes digests;
            commit(digests,a);commit(digests,b);commit(digests,aa);
            int header[]={i,meta[1],meta[2],n,order,14,int(a==b),int(a==aa)};
            send(header,32);
            send(digests.data(),96);
            send(b.data(),448);
        }
    }
    require(total==208 && std::fgetc(f)==EOF && !std::ferror(f) && std::fclose(f)==0);
    send("DONE247\n",8);
    return std::fflush(stdout)!=0;
}
