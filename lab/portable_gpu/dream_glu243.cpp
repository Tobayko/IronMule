#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
// INSERT_WRITER

static_assert(sizeof(Job)==16 && sizeof(Cell)==12 && std::endian::native==std::endian::little);
static void require(bool b){ if(!b) std::abort(); }
template<class T> static std::vector<T> load(FILE *f,size_t n) {
    std::vector<T> x(n);
    require(std::fread(x.data(),sizeof(T),n,f)==n);
    return x;
}
static void send(const void *p,size_t n){require(std::fwrite(p,1,n,stdout)==n);}
using Cells=std::vector<Cell>;
using Labels=std::vector<unsigned char>;
using Jobs=std::vector<Job>;
using Index=std::vector<int>;
static void digest(const Cells &c){
    unsigned char hash[32];
    require(SHA256((const unsigned char*)c.data(),c.size()*sizeof(Cell),hash)==hash);
    send(hash,32);
}
static unsigned bits(float v){return std::bit_cast<unsigned>(v);}
static float gate(int d,int e,int row,int salt){
    int code=(17*d+e+13*row+salt)%256;
    return float(code-128)/16.0f;
}
static float tag(int d,int row,int width){
    float value=1.0f+(float(d*width+row)+0.5f)*0x1p-21f;
    return (row+d)%2?-value:value;
}
template<bool fused>
static Cells direct(const Labels &labels,int salt){
    constexpr int width=fused?512:2048;
    Cells out(labels.size()*width);
    for(int d=0;d<int(labels.size());d++)for(int row=0;row<width;row++){
        float x=tag(d,row,width);
        if(fused){
            float g=gate(d,labels[d],row,salt);
            out[d*width+row]=Cell{g,x,x*(g/(1.0f+expf(-g)))};
        }else out[d*width+row]=Cell{x,0,x};
    }
    return out;
}
template<bool fused>
static Cells sweep(const Jobs &jobs,const Index &dst,const std::vector<float> &compact,bool fault){
    constexpr int width=fused?512:2048;
    const int routes=int(dst.size())-7, size=routes*width;
    constexpr int guard=13;
    Cell sentinel{777,-999,101};
    Cells data(size+2*guard,sentinel);
    std::vector<unsigned> seen(size+1);
    for(Job j:jobs)for(int it=0;it<(fused?8:16);it++)
        for(threadIdx.y=0;threadIdx.y<8;threadIdx.y++)
            for(threadIdx.x=0;threadIdx.x<32;threadIdx.x++){
                visit<fused>(it,j.start,j.first,routes,dst.data(),compact.data(),data.data()+guard,seen.data(),fault);
                if(j.second) visit<fused>(it,j.start+8,j.second,routes,dst.data(),compact.data(),data.data()+guard,seen.data(),fault);
            }
    require(!seen.back());
    for(int a=0;a<size;a++)require(seen[a]==1 && std::isfinite(data[a+guard].value));
    for(int i=0;i<guard;i++)for(int a:{i,size+guard+i})
        require(data[a].gate==777 && data[a].up==-999 && data[a].value==101);
    return Cells(data.begin()+guard,data.end()-guard);
}
template<bool fused>
static void run(int index,const Labels &labels,const Jobs &jobs,const Index &dst,int salt){
    constexpr int width=fused?512:2048, stride=fused?1024:2048;
    const int n=int(labels.size());
    std::vector<float> compact(n*stride);
    for(int t=0;t<n;t++)for(int r=0;r<width;r++){
        const int d=dst[t];
        if(fused) compact[t*stride+r]=gate(d,labels[d],r,salt);
        compact[t*stride+stride-width+r]=tag(d,r,width);
    }
    for(int order:{0,1}){
        Cells a;
        if(!order) a=direct<fused>(labels,salt);
        auto b=sweep<fused>(jobs,dst,compact,false);
        if(order) a=direct<fused>(labels,salt);
        auto aa=direct<fused>(labels,salt);
        auto bad=sweep<fused>(jobs,dst,compact,true);
        int errors=0,inputs=0,outputs=0;
        for(int p=0;p<n*width;p++){
            auto same=[](Cell x,Cell y){
                return bits(x.gate)==bits(y.gate) && bits(x.up)==bits(y.up);
            };
            require(same(a[p],aa[p]) && bits(a[p].value)==bits(aa[p].value));
            errors+=!same(a[p],b[p]) || bits(a[p].value)!=bits(b[p].value);
            inputs+=!same(a[p],bad[p]);
            outputs+=bits(a[p].value)!=bits(bad[p].value);
        }
        int summary[]={index,fused?4:5,order,n,width,errors,inputs,outputs};
        send(summary,32);digest(a);digest(b);digest(aa);digest(bad);
    }
}
int main(){
    FILE *f=std::fopen("/schedule","rb");
    require(f);
    auto control=load<int>(f,2);
    require(control[0]==14 && control[1]>=0 && control[1]<256);
    send("J8v243.\n",8);
    for(int i=-128;i<128;i++){float y=expf(-float(i)/16.0f);send(&y,4);}
    for(int i=0;i<control[0];i++){
        auto header=load<int>(f,3);
        int n=header[1],nj=header[2];
        require(header[0]==i && n>0 && n<=880 && n%8==0 && nj>0 && nj<=n);
        auto labels=load<unsigned char>(f,n);
        auto jobs=load<Job>(f,nj);
        auto dst=load<int>(f,n+7);
        int cursor=0,last=-1,live=0;
        Index seen(n);
        for(Job j:jobs){
            require(j.start==cursor && j.expert>=0 && j.expert<256 && j.expert>=last);
            require(j.first>0 && j.first<=8 && j.second>=0 && j.second<=8 && (!j.second||j.first==8));
            require(j.expert!=last||live==16);
            live=j.first+j.second;
            int stop=cursor+live;
            require(stop<=n);
            for(;cursor<stop;cursor++){
                int d=dst[cursor];
                require(d>=0 && d<n && !seen[d]++ && labels[d]==j.expert);
                require(!cursor || labels[dst[cursor-1]]!=j.expert || dst[cursor-1]<d);
            }
            last=j.expert;
        }
        require(cursor==n);
        for(int k=n;k<n+7;k++) require(dst[k]==n);
        run<true>(i,labels,jobs,dst,control[1]);
        run<false>(i,labels,jobs,dst,control[1]);
    }
    require(std::fgetc(f)==EOF && !std::ferror(f) && std::fclose(f)==0);
    send("DONE243\n",8);
    return std::fflush(stdout)!=0;
}
