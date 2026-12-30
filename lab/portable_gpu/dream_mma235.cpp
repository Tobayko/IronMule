// Simulate one integer MMA group in coordinates independent of the emitter.
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <cstring>
#include <limits>
#include <algorithm>
extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
static void require(bool b){ if(!b) std::abort(); }
static_assert(sizeof(int)==4 && sizeof(signed char)==1);
constexpr int EMPTY=std::numeric_limits<int>::min();
static void write_once(int &where,int value) {
    require(where==EMPTY && value>=-126976 && value<=126976);
    where=value;
}
#define STORE(place,value) write_once(place,value)
#define __device__
#define __forceinline__ inline
// INSERT_LANES

static_assert(sizeof(Job)==16);
using Words=std::vector<int>;
using Labels=std::vector<unsigned char>;
template<class T> static std::vector<T> load(FILE *f,size_t n) {
    std::vector<T> x(n);
    require(std::fread(x.data(),sizeof(T),n,f)==n);
    return x;
}
static void send(const void *p,size_t n){ require(std::fwrite(p,1,n,stdout)==n); }
static void digest(const Words &v) {
    unsigned char hash[32];
    require(SHA256((const unsigned char*)v.data(),v.size()*4,hash)==hash);
    send(hash,32);
}
static int byte(int val,int k) {
    unsigned u=(uint32_t(val)>>(8*(k%4)))&255u;
    return u<128 ? int(u) : int(u)-256;
}
static Words direct(const Words &x,const Words &y,const Labels &e) {
    Words out(e.size()*16,0);
    for(size_t d=0;d<e.size();d++)for(int r=0;r<16;r++)
        for(int k=0;k<32;k++) out[16*d+r]+=byte(x[128*e[d]+8*r+k/4],k)*byte(y[d*8+k/4],k);
    return out;
}
static void mma(int (&a)[32][4],int (&b)[32][2],int (&c)[32][4]) {
    for(int i=0;i<16;i++)for(int j=0;j<8;j++){
        int acc=0;
        for(int k=0;k<32;k++) {
            int s=(k%16)/4;
            int av=a[(i%8)*4+s][i/8+2*(k/16)];
            int bv=b[j*4+s][k/16];
            acc+=byte(av,k)*byte(bv,k);
        }
        c[(i%8)*4+j/2][(i/8)*2+j%2]=acc;
    }
}
static Words simulate(const Words &x,const Words &y,const Words &dst,const std::vector<Job> &jobs,int &tiles) {
    Words out(dst.size()*16,EMPTY);
    for(Job j:jobs) {
        int a[32][4];
        for(int lane=0;lane<32;lane++) fragment(x.data()+j.e*128,lane,a[lane]);
        for(int i=0;i<2;++i){
            const int live=i?j.second:j.first;
            if(!live) continue;
            const int start=j.start+i*8;
            int b[32][2],c[32][4];
            for(int lane=0;lane<32;lane++) columns(y.data()+start*8,lane,live,b[lane]);
            for(int lane=4*live;lane<32;lane++) require(b[lane][0]==0 && b[lane][1]==0);
            mma(a,b,c);
            for(int lane=0;lane<32;lane++) scatter(out.data(),dst.data()+start,lane,live,c[lane]);
            ++tiles;
        }
    }
    require(std::find(out.begin(),out.end(),EMPTY)==out.end());
    return out;
}
static void run(FILE *f,const Words &weights,int index) {
    auto head=load<int>(f,3);
    int size=head[1],nj=head[2];
    require(head[0]==index && size>0 && size%8==0 && size<=2048 && nj>0 && nj<=size);
    auto labels=load<unsigned char>(f,size);
    auto jobs=load<Job>(f,nj);
    auto dst=load<int>(f,size);
    auto y=load<int>(f,size*8);
    Words compact(y.size()),used(size);
    int offset=0,last=-1,previous_count=0;
    for(Job j:jobs){
        require(j.e>=0 && j.e<256 && j.start==offset && j.e>=last);
        require(j.first>0 && j.first<=8 && j.second>=0 && j.second<=8 && (!j.second||j.first==8));
        require(j.e!=last || previous_count==16);
        previous_count=j.first+j.second;
        int stop=offset+previous_count;
        require(stop<=size);
        for(;offset<stop;offset++){
            int d=dst[offset];
            require(d>=0 && d<size && !used[d]++ && labels[d]==j.e);
            require(offset==0 || labels[dst[offset-1]]!=j.e || dst[offset-1]<d);
            std::memcpy(&compact[offset*8],&y[d*8],32);
        }
        last=j.e;
    }
    require(offset==size);
    for(int bits:{4,5}){
        Words x=weights;
        for(int &v:x) v&=bits==4 ? 0x0f0f0f0f : 0x1f1f1f1f;
        for(int order:{0,1}){
            Words a,b,aa;
            int tiles=0,errors=0;
            if(order==0) a=direct(x,y,labels);
            b=simulate(x,compact,dst,jobs,tiles);
            if(order==1) a=direct(x,y,labels);
            aa=direct(x,y,labels);
            require(a==aa);
            for(size_t pos=0;pos<a.size();pos++) errors+=a[pos]!=b[pos];
            int stat[]={index,bits,order,size,nj,tiles,int(a.size()),errors};
            send(stat,32);
            digest(a);digest(b);digest(aa);
        }
    }
}
int main(){
    FILE *f=std::fopen("/schedule","rb");
    require(f);
    send("J8v235.\n",8);
    auto x=load<int>(f,256*128);
    for(int i=0;i<54;i++) run(f,x,i);
    require(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    require(std::fclose(f)==0);
    send("DONE235\n",8);
    require(!std::fflush(stdout));
}
