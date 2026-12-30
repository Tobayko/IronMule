// Independent spatial oracle for the paired-J8 lowering. No device or model.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using std::min;
using u32=std::uint32_t;
using u64=std::uint64_t;
struct ggml_cuda_mm_id_tile_spec {
    int expert, col_low, col_high, padding;
    bool operator==(const ggml_cuda_mm_id_tile_spec&) const=default;
};
using Tile=ggml_cuda_mm_id_tile_spec;
static_assert(sizeof(Tile)==16);

static void require(bool good) {
    if (!good) std::abort();
}
struct Width { int z; };
struct Grid { int x; };
static int fastdiv(int n,Width width) {
    require(n>=0 && width.z>0);
    return n/width.z;
}
struct Table {
    Tile slots[512];
    int length;
    Tile &operator[](int i) {
        require(i>=0 && i<length);
        return slots[i];
    }
};
struct Input {
    Table &table;
    int refs;
    Tile operator[](int i) {
        ++refs;
        return table[i];
    }
};

#include "warp.h"

using Histogram=std::array<int,256>;
struct Stats {
    u64 tables{},cells{},active{},pairs{},tail{},unique{},ids{},probes{};
    int max_refs{};
};
static Stats totals;
static u64 addressing=0;
static u64 layout=0;

static void inspect(const Histogram &counts) {
    int cols=0;
    for (int c:counts) {
        require(c>=0 && c<=256);
        cols+=c;
    }
    const int n=cols/8;
    require(n>=2 && n<=256 && n*8==cols);
    Table table,clean;
    const int length=n+256;
    table.length=clean.length=length;
    for(int t=0;t<length;++t) table[t]=clean[t]={-1,-1,-1,-1};
    int start=0;
    for(int e=0;e<256;++e) {
        const int c=counts[e];
        require(c<=n);
        write480<8>(table,n,8,1,true,256,e,start,c);
        write480<8>(clean,n,8,1,false,256,e,start,c);
        start+=c;
    }
    require(start==cols);

    // Independent sequential partition. Partition the expert from its first
    // element, set aside the first chunk when the total is odd, pair the rest.
    bool covered[512]{};
    unsigned char rows[2048]{};
    start=0;
    for(int e=0;e<256;++e) {
        const int c=counts[e], tiles=(c+7)/8, finish=start+c;
        bool tail=false;
        for(int i=0;i<tiles;++i) {
            const int low=start+8*i, high=min(finish,low+8);
            int t=n+e;
            for(int j=low;j<high;++j) if (j%8==0) t=j/8;
            if (t==n+e) {
                require(i==tiles-1);
                ++totals.tail;
                tail=true;
            }
            require(!covered[t]);
            covered[t]=true;
            const bool paired=i>=(tiles%2);
            const bool first=paired && (i%2==tiles%2);
            const int other=first?min(8,finish-high):high-low;
            const int code=paired?other+(first?0:8):0;
            const Tile want{e,low,high,0};
            require(clean[t]==want);
            const Tile got=table[t];
            require(got==Tile{e,low,high,paired?0x4800+code:0});
            require(im480_read(got,cols)==code && im480_read(want,cols)==0);
            Input watch{table,0};
            require(im480_find(watch,got,n)==code);
            require(watch.refs>=1 && watch.refs<=2);
            totals.max_refs=std::max(totals.max_refs,watch.refs);
            totals.probes+=watch.refs;
            if (first) ++totals.pairs;
            if (!paired) ++totals.unique;

            const int from=im480_low(low,code);
            const int to=code?from+8+im480_other(code):high;
            require(from>=start && to<=finish && from==(first||!paired?low:low-8));
            // One or both half-rows. The full row proof is independent of
            // column order and includes reversed scatter as a bijection.
            const int half=im480_row(0,code)/32;
            require(half==(!paired||first?0:1));
            const unsigned char own=code?(1u<<half):3u;
            for(int k=from;k<to;++k) {
                auto &flags=rows[cols-1-k];
                require(!(flags&own));
                flags|=own;
                ++totals.ids;
            }
            ++totals.active;
        }
        if(!tail) {
            const Tile want{e,finish,finish,0};
            require(table[n+e]==want && clean[n+e]==want);
            require(!covered[n+e]);
            covered[n+e]=true;
        }
        start=finish;
    }
    for(int i=0;i<cols;++i) require(rows[i]==3);
    for(int i=0;i<length;++i) require(covered[i]);
    ++totals.tables;
    totals.cells+=length;
}

static void check_guards() {
    Table table{};
    table.length=512;
    for(int variant=0;variant<7;++variant) {
        const int n=variant==0?1:variant==1?257:40;
        if(variant==1) {
            // With n>256 the first seams are still valid, but the
            // last expert tail index would exceed a 512-element grid.
            require(n+1<512);
        }
        const int b=variant==2?4:8;
        const int g=variant==3?252:256;
        const int w=variant==4?2:1;
        const bool inv=variant!=5;
        if(variant==6) write480<0>(table,n,b,w,inv,g,1,0,16);
        else write480<8>(table,n,b,w,inv,g,1,0,16);
        require(table[0].padding==0 && table[1].padding==0);
    }
    for(int pad : {-1,0,1,8,16,0x4800,0x4811,std::numeric_limits<int>::max(),
                   std::numeric_limits<int>::min()}) {
        require(!im480_read({0,16,24,pad},48));
    }
    for(int v=1;v<=8;++v) {
        require(!im480_read({0,0,8,0x4808+v},32));
        require(!im480_read({0,0,8,0x4800+v},8));
        require(!im480_read({0,16,23,0x4800+v},32));
        require(!im480_read({0,16,16+(v%8)+1,0x4808+v},32));
    }
}

// One panel pair with all K blocks. Model global addressing and all
// live and zero-filled shared vectors including alignment and bank sets.
static void stage(int live,int k,const int cols,const int low) {
    require(low>=0 && low+8+live<=cols);
    constexpr int size=18720/4;
    int buf[size];
    std::fill_n(buf,size,-2);
    auto put=[&](int addr,int index) {
        require(addr>=0 && addr<size && buf[addr]==-2);
        buf[addr]=index;
        ++addressing;
    };
    constexpr int y=16,x=16+1152;
    for(int i=0;i<8+live;++i) put(i,low+i);
    for(int tid=0;tid<256;++tid) {
        if(tid<144) for(int p=0;p<2;++p) {
            const int h=tid/72,c=tid%72;
            const bool valid=im480_valid(live,p,c);
            const int offset=im480_right(p,h,c);
            const int src=low*36+cols*(2*k+h)*36+(valid?im480_from(p,c):0);
            require((y+offset)%4==0 && src%4==0 && src>=0 && src+4<=cols*16*36);
            for(int j=0;j<4;++j) put(y+offset+j,valid?src+j:-1);
        }
        for(int step=0;step<2;++step) {
            const int r=im275_writer_row(tid,step);
            const int offset=im275_q(r,tid%8);
            require((x+offset)%4==0 && r>=0 && r<64);
            for(int j=0;j<4;++j) put(x+offset+j,32*r+4*(tid%8)+j);
        }
    }
    for(int p=0;p<2;++p) for(int h=0;h<2;++h)
        for(int j=0;j<8;++j) for(int l=0;l<36;++l) {
            const int index=y+p*576+h*288+j*36+l;
            const int src=((2*k+h)*cols+low+p*8+j)*36+l;
            require(buf[index]==(p==0 || j<live?src:-1));
        }
    for(int j=x;j<x+2048;++j) require(buf[j]>=0 && buf[j]<2048);
    for(int j=x+2048;j<size;++j) require(buf[j]==-2);

    for(int w=0;w<8;++w) {
        const int p=im480_panel(w);
        require(p==w/4 && im480_columns(live,p)==(p?live:8));
        for(int q=0;q<4;++q) for(int part=0;part<4;++part) {
            unsigned xb=0,yb=0;
            for(int i=0;i<8;++i) {
                const int lane=8*part+i;
                const int r=(w%4)*16+(lane%16);
                const int offset=x+im275_fragment(im480_warp(w),lane,q);
                require(offset>=x && offset+3<x+2048 && offset%4==0);
                const int iy=y+p*576+address480(lane,q);
                require(iy%4==0 && iy==y+p*576+288*(q/2)+36*i+4+16*(q%2)+4*part);
                for(int l=0;l<4;++l) {
                    require(buf[offset+l]==r*32+q*8+4*(lane/16)+l);
                    xb|=1u<<((offset+l)%32);
                    yb|=1u<<((iy+l)%32);
                }
            }
            require(xb==~0u && yb==~0u);
        }
    }
}

// CUDA MMA m16n8 maps lane l to row l/4 and two adjacent columns.
// The two rows of each fused output come from different 8-row planes.
static void scatter(int live) {
    for(int grid=0;grid<8;++grid) {
        bool written[16][64]{};
        for(int code : {live,live+8}) {
            const int row=im480_row(grid,code);
            for(int w=0;w<8;++w) for(int lane=0;lane<32;++lane) {
                for(int l=0;l<2;++l) {
                    const int j=2*(lane%4)+l;
                    const int id=im480_id(w,j);
                    const int out=row+im480_out(w,lane/4);
                    require(out>=grid*64 && out<grid*64+64);
                    require(id>=0 && id<16);
                    for(int g=0;g<8;++g) for(int half=0;half<2;++half) {
                        const int owner=im433_owner(lane,half,g);
                        require(owner>=0 && owner<32 && (owner%2)==g/4);
                        const int r=im418_writer(im480_tid(w*32+owner));
                        require(r>=0 && r<64 && (r/8)%2==half);
                        require(row+(r/16)*8+r%8==out);
                    }
                    if(j>=im480_columns(im480_other(code),im480_panel(w))) {
                        require(id>=8+live);
                        continue;
                    }
                    require(id<8+live && !written[id][out%64]);
                    written[id][out%64]=true;
                    ++layout;
                }
            }
        }
        for(int j=0;j<16;++j) for(int r=0;r<64;++r)
            require(written[j][r]==(j<8+live));
    }
}

int main() {
    check_guards();
    for(int c=0;c<=256;++c) for(int prefix=0;prefix<16;++prefix) {
        Histogram counts{};
        counts[0]=prefix;
        counts[1]=c;
        int left=2048-prefix-c;
        for(int e=2;left;++e) {
            require(e<256);
            counts[e]=min(256,left);
            left-=counts[e];
        }
        inspect(counts);
    }
    for(int n=2;n<=256;++n) {
        Histogram balanced{},edges{},cycle{};
        for(int i=0;i<8*n;++i) {
            ++balanced[i%256];
            ++edges[255-i%8];
            ++cycle[(i*197+(i/8)*61)%256];
        }
        inspect(balanced);
        inspect(edges);
        inspect(cycle);
    }
    for(int live=1;live<=8;++live) {
        scatter(live);
        for(int k=0;k<8;++k) for(int offset=0;offset<16;++offset) {
            stage(live,k,2048,offset);
            stage(live,k,2048,2048-8-live-offset);
            stage(live,k,16,0);
        }
    }
    require(totals.tables==257*16+255*3);
    FILE *inputs=std::fopen("/vectors","rb");
    require(inputs!=nullptr);
    uint32_t count=0;
    require(std::fread(&count,sizeof(count),1,inputs)==1 && count>0 && count<=2048);
    for(unsigned i=0;i<count;++i) {
        Histogram items{};
        require(std::fread(items.data(),sizeof(items[0]),items.size(),inputs)==items.size());
        inspect(items);
    }
    require(std::fgetc(inputs)==EOF && std::feof(inputs) && !std::ferror(inputs));
    require(!std::fclose(inputs));
    auto number=[](u64 v) { return static_cast<unsigned long long>(v); };
    std::printf(
        "{\"tables\":%llu,\"vectors\":%u,\"cells\":%llu,\"active\":%llu,"
        "\"pairs\":%llu,\"tail\":%llu,\"unique\":%llu,\"ids\":%llu,"
        "\"probes\":%llu,\"max_refs\":%d,\"addresses\":%llu,\"scatter\":%llu}\n",
        number(totals.tables), count, number(totals.cells), number(totals.active),
        number(totals.pairs), number(totals.tail), number(totals.unique),
        number(totals.ids), number(totals.probes), totals.max_refs,
        number(addressing),number(layout));
    return 0;
}
