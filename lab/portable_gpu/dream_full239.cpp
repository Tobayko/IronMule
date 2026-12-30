// CPU simulation only. The emitter injects the packed arithmetic shared with
// the offline CUDA probe. One compact panel per expert, no graph or GLU.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <bit>
#include <vector>
#include <limits>
#include <immintrin.h>

extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
static void require(bool b){ if(!b) std::abort(); }
static_assert(sizeof(int)==4 && sizeof(float)==4 && std::endian::native==std::endian::little);
static float from16(unsigned short h){ return _cvtsh_ss(h); }
static float round16(float x){ return from16(_cvtss_sh(x,0)); }
static float separate(float a,float b,float c){ return a*b+c; }
static float joined(float a,float b,float c){ return std::fma(a,b,c); }
#define FN static inline
// INSERT_ARITHMETIC

template<class T> static std::vector<T> load(FILE *f,size_t n) {
    std::vector<T> x(n);
    require(std::fread(x.data(),sizeof(T),n,f)==n);
    return x;
}
static void send(const void *p,size_t n){ require(std::fwrite(p,1,n,stdout)==n); }
using Rows=std::vector<Acc>;
using Bytes=std::vector<unsigned char>;
using Index=std::vector<int>;
static void digest(const Rows &v) {
    unsigned char hash[32];
    require(SHA256((const unsigned char*)v.data(),v.size()*sizeof(Acc),hash)==hash);
    send(hash,32);
}
static_assert(sizeof(Acc)==8 && sizeof(Job)==16);

static Rows single(const Bytes &w,const Bytes &y,const Bytes &labels,int bits) {
    Rows result(16*labels.size());
    const int steps=bits==4 ? 64:16;
    for(int d=0;d<int(labels.size());d++)for(int row=0;row<16;row++){
        Acc &a=result[16*d+row];
        for(int k=0;k<steps;k++){
            const U *p=w.data()+((labels[d]*16+row)*(steps/8)+k/8)*(bits==4?144:176);
            const U *b=y.data()+((bits==4 ? d/8:d)*(steps/4)+k/4)*144;
            int total=0;
            for(int t=0;t<32;t++){
                int v=b[16+32*(k%4)+t];
                total+=int(weight(p,bits,k%8,t))*(v<128?v:v-256);
            }
            advance(a,p,b,bits,k,total);
        }
    }
    return result;
}

// INSERT_MMA

static Rows paired(const Bytes &w,const Bytes &y,const Index &dst,
                   const std::vector<Job> &jobs,int bits) {
    Rows out(16*dst.size());
    Index seen(out.size());
    for(const Job &j:jobs) {
        Acc acc[2][32][4]={};
        for(int k=0;k<(bits==4?64:16);k++){
            int a[32][4];
            for(int lane=0;lane<32;lane++) make_a(w.data(),bits,j.e,k,lane,a[lane]);
            for(int h=0;h<2;h++) {
                const int live=h?j.second:j.first;
                if(!live) continue;
                const int *ids=dst.data()+j.start+8*h;
                int b[32][2],c[32][4];
                for(int lane=0;lane<32;lane++) make_b(y.data(),bits,ids,k,lane,live,b[lane]);
                for(int lane=4*live;lane<32;lane++) require(b[lane][0]==0 && b[lane][1]==0);
                mma(a,b,c);
                for(int lane=0;lane<32;lane++)
                    reduce(w.data(),y.data(),bits,j.e,ids,k,lane,live,c[lane],acc[h][lane]);
            }
        }
        for(int h=0;h<2;h++)for(int lane=0;lane<32;lane++)for(int l=0;l<4;l++){
            int col=2*(lane%4)+l%2;
            if(col>=(h?j.second:j.first)) continue;
            int p=16*dst.at(j.start+8*h+col)+row_arg(bits,lane/4+8*(l/2));
            require(!seen.at(p)++);
            out.at(p)=acc[h][lane][l];
        }
    }
    for(int n:seen) require(n==1);
    return out;
}

static void trial(FILE *f,const Bytes (&bank)[2][2],int index){
    auto head=load<int>(f,3);
    int size=head[1],nj=head[2];
    require(head[0]==index && (size==880 || size==416) && nj>0 && nj<=size);
    auto labels=load<U>(f,size);
    auto jobs=load<Job>(f,nj);
    auto dst=load<int>(f,size);
    Index used(size);
    int offset=0,last=-1,previous_count=0,tiles=0;
    for(Job j:jobs){
        require(j.e>=0 && j.e<256 && j.start==offset && j.e>=last);
        require(j.first>0 && j.first<=8 && j.second>=0 && j.second<=8 && (!j.second||j.first==8));
        require(j.e!=last || previous_count==16);
        previous_count=j.first+j.second;
        tiles+=1+(j.second>0);
        int stop=offset+previous_count;
        require(stop<=size);
        for(;offset<stop;offset++){
            int d=dst[offset];
            require(d>=0 && d<size && !used[d]++ && labels[d]==j.e);
            require(offset==0 || labels[dst[offset-1]]!=j.e || dst[offset-1]<d);
        }
        last=j.e;
    }
    require(offset==size);
    for(int bits:{4,5})for(int order:{0,1}){
        auto &w=bank[bits-4][0], &y=bank[bits-4][1];
        Rows a,b,aa;
        if(!order) a=single(w,y,labels,bits);
        b=paired(w,y,dst,jobs,bits);
        if(order) a=single(w,y,labels,bits);
        aa=single(w,y,labels,bits);
        int errors=0;
        for(int i=0;i<16*size;i++){
            require(std::isfinite(a[i].fma) && std::isfinite(a[i].split));
            for(int l=0;l<2;l++){
                auto word=[i,l](const Rows &v){
                    return std::bit_cast<unsigned>(l?v[i].split:v[i].fma);
                };
                require(word(a)==word(aa));
                errors+=word(a)!=word(b);
            }
        }
        int summary[]={index,bits,order,size,nj,tiles,32*size,errors};
        send(summary,32);digest(a);digest(b);digest(aa);
    }
}
int main(){
    FILE *f=std::fopen("/schedule","rb");
    require(f);
    Bytes bank[2][2];
    for(int i=0;i<2;i++){
        int nb=i?2:8;
        bank[i][0]=load<U>(f,256*16*nb*(i?176:144));
        bank[i][1]=load<U>(f,(i?880:110)*nb*288);
    }
    send("J8v239.\n",8);
    for(int i=0;i<14;i++) trial(f,bank,i);
    require(std::fgetc(f)==EOF && !std::ferror(f) && std::fclose(f)==0);
    send("DONE239\n",8);
    return std::fflush(stdout)!=0;
}
