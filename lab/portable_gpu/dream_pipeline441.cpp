// CPU projection of a Q4 staging timeline. This file is joined only to
// verified numerical and lane helpers in the isolated compiler workspace.
struct Action441 { int op,k,slot; };
#include "warp.h"

struct Scale441 {
    int row,group;
    U packed,mask;
    float2 widened;
};
struct Matrix441 {
    U q[128][8][8]{};
    Scale441 channels[256][4]{};
    U y[16][8][8]{};
    float2 ds[16][8]{};
};

struct Stage441 {
    static constexpr int limit=48*1024/4;
    U data[limit]{};
    int wrote[limit]{},used[limit]{};
    int started[8]{},closed[8]{},ready[8]{},consumed[8]{};
    int epoch=1,issued=0,committed=0,completed=0,read=0,high=0,capacity=0;
    int posted[8]{},count[8]{};
    void put(int k,int p,U value) {
        require(p>=0 && p<capacity && k==issued && committed==issued);
        if (wrote[p]) {
            const int earlier=wrote[p]-1;
            require(used[p]==wrote[p] && consumed[earlier] && consumed[earlier]<epoch);
        }
        wrote[p]=k+1;
        data[p]=value;
        ++posted[k];
    }
    U fetch(int k,int p) {
        require(p>=0 && p<capacity && k==read && k<completed);
        require(ready[k] && ready[k]<epoch && wrote[p]==k+1 && used[p]!=k+1);
        used[p]=k+1;
        ++count[k];
        return data[p];
    }
    void commit(int k) {
        require(committed==k && issued==k+1 && started[k]==epoch);
        closed[k]=epoch; ++committed;
    }
    void wait(int n) {
        require(n==committed && n==issued && n>completed);
        for (;completed<n;++completed) {
            require(closed[completed] && !ready[completed]);
            ready[completed]=epoch;
        }
    }
    void barrier(int k) {
        require(read==k && issued==committed);
        ++epoch;
    }
    void finish(int payload,int fences,int possible) const {
        require(read==8 && issued==8 && committed==8 && completed==8 && high==possible);
        require(epoch==1+fences);
        for(int k=0;k<8;++k)
            require(count[k]==posted[k] && count[k]==payload && ready[k]<consumed[k]);
        for(int p=0;p<limit;++p) require(used[p]==wrote[p]);
    }
};

template<class T> static void issue441(Stage441 &b,int cta,int k,int slot,int live) {
    require(0<=k && k<8 && slot==k%T::slots && !b.started[k]);
    b.started[k]=b.epoch;
    const int base=T::base(k);
    require(base==T::width+slot*T::span);
    const int left=base+72*T::width;
    for(int tid=0;tid<256;++tid) {
        if(tid<144) for(int panel=0;panel<T::width/8;++panel) {
            const auto v=T::send(tid,panel,k,live);
            const int plane=tid/72;
            const int j=(tid/9)%8+8*panel;
            const int local=36*j+4*(tid%9);
            require(v.dest==plane*36*T::width+local && v.valid==(j<live));
            require(v.src==36*T::width*(2*k+plane)+(j<live ? local : 0));
            require(v.src>=0 && v.src+3<16*T::width*36 && !(v.src%4));
            for(int z=0;z<4;++z) b.put(k,base+v.dest+z,v.valid ? packed_y[v.src+z] : 0);
        }
        for(int step=0;step<4;++step) {
            const int row=T::im275_writer_row(tid,step);
            const int at=T::im275_q(row,tid%8);
            require(row==tid/8+step*32 && at%4==0 && at>=0 && at+3<128*T::pitch);
            const auto &x=weight(cta,row,k);
            for(int h=0;h<4;++h) b.put(k,left+at+h,x.bytes[(tid%8)*4+h]);
        }
    }
    ++b.issued;
}

template<class T> static void left441(Matrix441 &m,Stage441 &b,int cta,int k) {
    const int base=T::base(k)+72*T::width;
    for(int tid=0;tid<256;++tid) {
        const int row=T::im418_writer(tid),h=tid%2;
        const auto z=read_im_header293_wide(weight(cta,row,k),h);
        for(int l=0;l<4;++l) {
            const float dx=lo(z.base)*float(uint8_t(z.sc>>(8*l)));
            const float mn=-hi(z.base)*float(uint8_t(z.mn>>(8*l)));
            const U word=U(_cvtss_sh(dx,0))|(U(_cvtss_sh(mn,0))<<16);
            auto &channel=m.channels[tid][l];
            require(!channel.mask);
            channel.row=row; channel.group=h*4+l;
            channel.mask=1u<<16;
            if constexpr (T::packed) channel.packed=word;
            else channel.widened=__half22float2(word);
        }
    }
    for(int warp=0;warp<8;++warp)
        for(int pair=0;pair<4;++pair)
            for(int lane=0;lane<32;++lane)
                for(int l=0;l<4;++l) {
                    const int row=warp*16+lane/4+8*(l%2);
                    const int j=lane%4+4*(l/2);
                    const int offset=T::im275_fragment(warp,lane/4+8*l,pair);
                    require(offset%4==0);
                    const U word=b.fetch(k,base+offset+lane%4);
                    require(word==weight(cta,row,k).bytes[8*pair+j]);
                    for(int half=0;half<2;++half)
                        m.q[row][2*pair+half][j]=T::im275_expand(word,half);
                }
}

template<class T> static void right441(Matrix441 &m,Stage441 &b,int live,int k) {
    const int base=T::base(k);
    for(int panel=0;panel<T::width/8;++panel)
        for(int g=0;g<8;++g) {
            for(int j=0;j<8;++j) {
                const int col=8*panel+j;
                const int p=T::factor(g,j,panel);
                require(p==(T::width*(g/4)+col)*36+g%4);
                const U word=b.fetch(k,base+p);
                require(word==(col<live ? packed_y[72*T::width*k+p] : 0));
                m.ds[col][g]=__half22float2(word);
            }
            for(int t=0;t<32;++t)
                for(int l=0;l<2;++l) {
                    const int col=8*panel+t/4;
                    const int j=4*l+t%4;
                    const int supplier=8*(2*(g%2)+l)+t/4;
                    const int p=T::right(g/2,supplier,panel);
                    require(p%4==0);
                    const int at=36*((g/4)*T::width+col)+4+8*(g%4)+j;
                    require(p+t%4==at);
                    const U word=b.fetch(k,base+p+t%4);
                    require(word==(col<live ? packed_y[72*T::width*k+at] : 0));
                    m.y[col][g][j]=word;
                }
        }
}

// IM441_PRODUCT

template<class T> static void consume441(Stage441 &b,int cta,int k,int slot,int live) {
    require(k==b.read && k<8 && slot==k%T::slots && !b.consumed[k]);
    Matrix441 m{};
    left441<T>(m,b,cta,k);
    right441<T>(m,b,live,k);
    bool wrote[16][128]{};
    for(int warp=0;warp<8;++warp)
        for(int lane=0;lane<32;++lane)
            for(int l=0;l<4;++l) {
                const int r=warp*16+lane/4+8*(l/2);
                const int dest=64*cta+8*warp+lane/4+(l<2 ? 512 : 0);
                const int j=2*(lane%4)+l%2;
                for(int g=0;g<8;++g) {
                    const int supplier=T::im433_owner(lane,l/2,g);
                    require(0<=supplier && supplier<32);
                    auto &s=m.channels[32*warp+supplier][g%4];
                    require(s.row==r && s.group==g && (s.mask&(1u<<16)));
                    const auto dm=T::packed ? __half22float2(s.packed) : s.widened;
                    for(int panel=0;panel<T::width/8;++panel) {
                        const int column=panel*8+j;
                        require(!(s.mask&(1u<<column)));
                        s.mask|=1u<<column;
                        if(!g) {
                            require(!wrote[column][r]);
                            wrote[column][r]=true;
                        }
                        auto &out=response[column][dest];
                        const int dot=product(m.q[r][g],m.y[column][g]);
                        const auto ds=m.ds[column][g];
                        const float a=dm.x*ds.x,offset=dm.y*ds.y;
                        out.split+=a*float(dot);
                        out.split+=offset;
                        out.fused=std::fma(a,float(dot),out.fused);
                        out.fused+=offset;
                        require(std::isfinite(out.split) && std::isfinite(out.fused));
                        if(column>=live) require(out.split==0 && out.fused==0);
                    }
                }
            }
    for(auto &row:m.channels) for(auto &item:row)
        require(item.mask==((1u<<16)|((1u<<T::width)-1)));
    for(int j=0;j<T::width;++j) for(bool value:wrote[j]) require(value);
    b.consumed[k]=b.epoch;
    b.high+=int(b.committed>b.completed);
    ++b.read;
}

template<class T> [[gnu::noinline]] static int project441(int sample,int original) {
    static_assert(T::width==8 || T::width==16);
    const int live=T::width==8 ? original : 1+((13*sample+7)%16);
    std::memset(response,0,sizeof(response));
    std::memset(packed_y,0xff,sizeof(packed_y));
    for(int plane=0;plane<16;++plane)
        for(int j=0;j<live;++j) {
            const int shift=j>=8 && original>1 ? 1+sample%(original-1) : 0;
            const int origin=((j%8)+shift)%original;
            std::memcpy(packed_y+(plane*T::width+j)*36,original_y+(plane*8+origin)*36,144);
        }
    for(int cta=0;cta<8;++cta) {
        Stage441 b{};
        b.capacity=T::allocation/4;
        require(b.capacity<=Stage441::limit);
        for(const auto op:T::program) {
            if(op.op==0) issue441<T>(b,cta,op.k,op.slot,live);
            else if(op.op==1) b.commit(op.k);
            else if(op.op==2) b.wait(op.k);
            else if(op.op==3) b.barrier(op.k);
            else if(op.op==4) consume441<T>(b,cta,op.k,op.slot,live);
            else require(false);
        }
        b.finish(4096+72*T::width,T::fences,T::lead);
    }
    return live;
}

int main(int argc,char **argv) {
    require(argc==2 && std::fegetround()==FE_TONEAREST);
    int (*dispatch)(int,int)=nullptr;
    // IM441_SELECT
    require(dispatch!=nullptr);
    auto *f=std::fopen("/vectors","rb");
    require(f!=nullptr);
    auto take=[&](void *p,size_t n){ require(std::fread(p,1,n,f)==n); };
    U prefix[2]{};
    take(prefix,sizeof(prefix));
    require(!std::memcmp(prefix,"IM78",4) && prefix[1]==96);
    for(int i=0;i<96;++i) {
        U live=0;
        take(&live,4);
        require(0<live && live<=8);
        take(source,sizeof(source));
        std::memset(original_y,0xff,sizeof(original_y));
        for(int slab=0;slab<16;++slab)
            take(original_y+slab*8*36,144*live);
        const auto n=size_t(dispatch(i,int(live)));
        require(std::fwrite(response,sizeof(response[0]),n,stdout)==n);
    }
    require(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    require(std::fclose(f)==0 && std::fflush(stdout)==0);
    return 0;
}
