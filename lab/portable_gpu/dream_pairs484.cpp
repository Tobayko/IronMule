// C++20 lane projection for complete prefill graphs. The supervisor binds
// the exact descriptor producer and helpers in map.h and the scale extraction
// in scale.h. Pre-activation results never leave this private worker suite.
#include <bit>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include "map.h"

using Word=std::uint32_t;
struct alignas(16) Q4 {
    Word base,scales[3],payload[32];
};
struct Scale { float d,m; };
struct Acc { float split,fused; };
static_assert(sizeof(Q4)==144 && sizeof(Acc)==8 && std::endian::native==std::endian::little);
static float lo484(Word v) { return _cvtsh_ss(std::uint16_t(v)); }
static float hi484(Word v) { return _cvtsh_ss(std::uint16_t(v>>16)); }
static float narrow484(float value) { return _cvtsh_ss(_cvtss_sh(value,0)); }
static void coefficients484(const Q4 &item,int half_index,Scale *out) {
    const unsigned w0=item.base,w1=item.scales[0],w2=item.scales[1],w3=item.scales[2];
    #include "scale.h"
    for(int l=0;l<4;++l) {
        const auto scale=std::uint8_t(s>>(8*l)),minimum=std::uint8_t(m>>(8*l));
        out[l]={narrow484(lo484(dm293)*float(scale)),
                narrow484(-hi484(dm293)*float(minimum))};
        require(std::isfinite(out[l].d) && std::isfinite(out[l].m));
    }
}

// VPMADDUBSW is exact here. The maximum absolute sum of two products
// is 3810, safely below the signed 16-bit saturation limit.
static int dot484(const Word *x,const Word *y) {
    const __m256i a=_mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(x));
    const __m256i b=_mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(y));
    const __m256i parts=_mm256_maddubs_epi16(a,b);
    const __m256i pairs=_mm256_madd_epi16(parts,_mm256_set1_epi16(1));
    const __m128i sum=_mm_add_epi32(_mm256_extracti128_si256(pairs,0),
                                     _mm256_extracti128_si256(pairs,1));
    const __m128i half=_mm_hadd_epi32(sum,sum);
    const int value=_mm_cvtsi128_si32(_mm_hadd_epi32(half,half));
    require(value>=-60960 && value<=60960);
    return value;
}
static void check_dot() {
    Word a[8],b[8];
    for(int x=0;x<16;++x) for(int y=-127;y<=127;++y) {
        std::fill_n(a,8,unsigned(x)*0x01010101u);
        std::fill_n(b,8,unsigned(std::uint8_t(y))*0x01010101u);
        require(dot484(a,b)==32*x*y);
    }
    for(int offset=0;offset<32;++offset) {
        int direct=0;
        for(int word=0;word<8;++word) {
            a[word]=b[word]=0;
            for(int index=0;index<4;++index) {
                const int i=4*word+index;
                const int x=(offset+i*9)%16, y=(i*17+13*offset)%255-127;
                a[word]|=unsigned(x)<<(8*index);
                b[word]|=unsigned(std::uint8_t(y))<<(8*index);
                direct+=x*y;
            }
        }
        require(dot484(a,b)==direct);
    }
}

using Group=Q4[2][512][8];
constexpr int limit=8*256;
static Group data;
static Word y[limit*16*36];
static Word tokens[256][16][36];
static unsigned char ids[limit];
static int scatter[limit];
static Acc dest[limit][1024];
static bool observed[limit][1024];

struct Metrics {
    u64 pairs{},single{},blocks{},elements{},masked{},dots{},descriptors{},weights{},headers{},inputs{},index{};
};
static Metrics metrics;
static const Q4 &weight484(int row,int r,int k) {
    const int p=row+8*(r/16)+r%8;
    require(r>=0 && r<128 && p>=0 && p<512 && k>=0 && k<8);
    return data[1-(r/8)%2][p][k];
}

struct Stage {
    Word buf[18720/4];
    bool filled[18720/4]{};
    void set(int p,Word value) {
        require(p>=0 && p<int(std::size(buf)) && !filled[p]);
        filled[p]=true;
        buf[p]=value;
    }
    Word get(int p) const {
        require(p>=0 && p<int(std::size(buf)) && filled[p]);
        return buf[p];
    }
};

struct Rebuilt {
    Word x[128][8][8];
    Word b[16][8][8];
    Scale ds[16][8];
    Scale channel[256][4];
};

static void stage484(Rebuilt &dst,int row,int k,int cols,int from,int live,bool split) {
    const int width=split?16:8,rows=split?64:128;
    const int start=width;
    const int payload=start+width*72;
    const int other=live-8;
    Stage shared;
    require(live>=1 && live<=width && (live>8)==split && from>=0 && from+live<=cols);
    for(int thread=0;thread<256;++thread) {
        if(thread<144) for(int p=0;p<width/8;++p) {
            const int part=thread/72,col=thread%72;
            const bool valid=split?im480_valid(other,p,col):col<9*live;
            const int to=split?im480_right(p,part,col):part*288+4*col;
            const int at=36*((2*k+part)*cols+from)+(valid?(split?im480_from(p,col):4*col):0);
            require(at>=0 && at+3<16*cols*36 && at%4==0 && to%4==0);
            for(int l=0;l<4;++l) shared.set(start+to+l,valid?y[at+l]:0);
            if(valid) metrics.inputs+=16;
        }
        for(int step=0;step<rows/32;++step) {
            const int r=im275_writer_row(thread,step);
            const int address=im275_q(r,thread%8);
            require(r>=0 && r<rows && address%4==0 && address+3<32*rows);
            const auto &item=weight484(row,r,k);
            for(int l=0;l<4;++l) shared.set(payload+address+l,item.payload[4*(thread%8)+l]);
            metrics.weights+=16;
        }
        const int r=im418_writer(split?im480_tid(thread):thread);
        require(r>=0 && r<rows);
        coefficients484(weight484(row,r,k),thread%2,dst.channel[thread]);
        metrics.headers+=16;
    }
    for(int warp=0;warp<8;++warp) {
        const int effective=split?im480_warp(warp):warp;
        for(int pair=0;pair<4;++pair) for(int lane=0;lane<32;++lane)
            for(int l=0;l<4;++l) {
                const int r=effective*16+lane/4+8*(l%2);
                const int j=lane%4+4*(l/2);
                const int addr=im275_fragment(effective,lane/4+8*l,pair);
                const auto word=shared.get(payload+addr+lane%4);
                require(word==weight484(row,r,k).payload[8*pair+j]);
                for(int h=0;h<2;++h) {
                    const Word q=im275_expand(word,h);
                    require(!(q&0xf0f0f0f0u));
                    if(split && warp>=4) require(dst.x[r][2*pair+h][j]==q);
                    else dst.x[r][2*pair+h][j]=q;
                }
            }
    }
    for(int p=0;p<width/8;++p) for(int g=0;g<8;++g) {
        const int panel=start+576*p;
        for(int j=0;j<8;++j) {
            const int col=p*8+j;
            const int at=288*(g/4)+36*j+g%4;
            const Word word=shared.get(panel+at);
            const int orig=((2*k+g/4)*cols+from+col)*36+g%4;
            require(word==(col<live?y[orig]:0));
            dst.ds[col][g]={lo484(word),hi484(word)};
        }
        for(int lane=0;lane<32;++lane) for(int l=0;l<2;++l) {
            const int col=8*p+lane/4;
            const int j=4*l+lane%4;
            const int supplier=8*(2*(g%2)+l)+lane/4;
            const int offset=address480(supplier,g/2);
            const int q=4+8*(g%4)+j;
            require(offset+lane%4==36*((g/4)*8+lane/4)+q);
            const Word word=shared.get(panel+offset+lane%4);
            const int orig=36*((2*k+g/4)*cols+from+col)+q;
            require(word==(col<live?y[orig]:0));
            dst.b[col][g][j]=word;
        }
    }
}

static void block484(int cols,const Tile &tile,int grid,int code) {
    const bool paired=code!=0;
    const int low=im480_low(tile.col_low,code);
    const int live=paired?8+im480_other(code):tile.col_high-tile.col_low;
    const int row=im480_row(grid,code);
    Acc sums[256][4]{};
    int out_ids[16]{};
    for(int j=0;j<live;++j) {
        out_ids[j]=scatter[low+j];
        require(out_ids[j]>=0 && out_ids[j]<cols && ids[out_ids[j]]==tile.expert);
    }
    metrics.index+=4*live;
    for(int k=0;k<8;++k) {
        Rebuilt m;
        stage484(m,row,k,cols,low,live,paired);
        for(int warp=0;warp<8;++warp) for(int lane=0;lane<32;++lane) {
            const int tid=32*warp+lane;
            const int effective=paired?im480_warp(warp):warp;
            for(int l=0;l<4;++l) {
                const int r=16*effective+lane/4+8*(l/2);
                const int j=2*(lane%4)+l%2;
                const int col=paired?im480_id(warp,j):j;
                auto &acc=sums[tid][l];
                for(int g=0;g<8;++g) {
                    const int owner=im433_owner(lane,l/2,g)+32*warp;
                    const int h=paired?im480_tid(owner):owner;
                    require(im418_writer(h)==r && h%2==g/4);
                    const Scale dm=m.channel[owner][g%4],ds=m.ds[col][g];
                    const int dot=dot484(m.x[r][g],m.b[col][g]);
                    const float scale=dm.d*ds.d,offset=dm.m*ds.m;
                    acc.split+=scale*float(dot);
                    acc.split+=offset;
                    acc.fused=std::fma(scale,float(dot),acc.fused);
                    acc.fused+=offset;
                }
                metrics.dots+=8;
                require(std::isfinite(acc.split) && std::isfinite(acc.fused));
                if(col>=live) require(acc.split==0 && acc.fused==0);
            }
        }
    }
    for(int warp=0;warp<8;++warp) for(int lane=0;lane<32;++lane) for(int l=0;l<2;++l) {
        const int j=2*(lane%4)+l;
        const int col=paired?im480_id(warp,j):j;
        const int active=paired?im480_columns(im480_other(code),im480_panel(warp)):live;
        if(j>=active) {
            require(col>=live);
            metrics.masked+=2;
            continue;
        }
        const int r=row+(paired?im480_out(warp,lane/4):8*warp+lane/4);
        require(col<live && r>=0 && r<512);
        const int id=out_ids[col];
        for(int s=0;s<2;++s) {
            // Gate preactivation first. Do not approximate the device SWIGLU.
            const int target=r+512*s;
            require(!observed[id][target]);
            observed[id][target]=true;
            dest[id][target]=sums[32*warp+lane][l+2*(1-s)];
            ++metrics.elements;
        }
    }
    ++metrics.blocks;
}

template<class T> static void pull(FILE *src,T *where,std::size_t n) {
    require(src && std::fread(where,sizeof(T),n,src)==n);
}

static void graph484(FILE *weights,FILE *src,FILE *out,int layer,int n) {
    const int cols=8*n;
    pull(src,ids,cols);
    pull(src,tokens,n);
    for(int i=0;i<n;++i) {
        for(int rank=0;rank<8;++rank) for(int j=rank+1;j<8;++j)
            require(ids[8*i+rank]!=ids[8*i+j]);
        for(int p=0;p<16;++p) for(int l=4;l<36;++l)
            for(int q=0;q<32;q+=8) require(std::uint8_t(tokens[i][p][l]>>q)!=128);
    }
    Table table{};
    table.length=n+256;
    for(int t=0;t<table.length;++t) table[t].expert=-1;
    int offset=0;
    for(int e=0;e<256;++e) {
        const int start=offset;
        for(int i=0;i<cols;++i) if(ids[i]==e) {
            require(offset<cols);
            scatter[offset]=i;
            for(int g=0;g<16;++g)
                std::memcpy(&y[(g*cols+offset)*36],tokens[i/8][g],36*sizeof(Word));
            ++offset;
        }
        write480<8>(table,n,8,1,true,256,e,start,offset-start);
    }
    require(offset==cols);
    int prior=-1;
    std::memset(observed,0,sizeof(observed));
    for(int i=0;i<table.length;++i) {
        auto tile=table[i];
        require(tile.expert>=0 && tile.expert<256 && tile.col_low>=0 &&
                tile.col_low<=tile.col_high && tile.col_high<=cols);
        ++metrics.descriptors;
        if(tile.col_low==tile.col_high) continue;
        Input access{table,0};
        const int by_lane=im480_find(access,tile,n), tagged=im480_read(tile,cols);
        require(by_lane==tagged && access.refs<=2);
        if(!tagged) ++metrics.single;
        else if(tagged<=8) ++metrics.pairs;
        if(tile.expert!=prior) {
            const long index=layer*256+tile.expert;
            require(!std::fseek(weights,index*long(sizeof(Group)),SEEK_SET));
            pull(weights,&data,1);
            prior=tile.expert;
        }
        for(int g=0;g<8;++g) block484(cols,tile,g,tagged);
    }
    for(int i=0;i<cols;++i) for(bool value:observed[i]) require(value);
    require(std::fwrite(dest,sizeof(dest[0]),cols,out)==std::size_t(cols));
}

int main() {
    check_dot();
    FILE *src=std::fopen("/vectors","rb");
    FILE *weights=std::fopen("/obj","rb");
    FILE *out=std::fopen("/out/preactivation","wbx");
    require(src && weights && out && !std::fseek(weights,0,SEEK_END));
    require(std::ftell(weights)==long(3*256*sizeof(Group)));
    unsigned magic,n;
    pull(src,&magic,1);
    pull(src,&n,1);
    require(magic==0x34384d49 && n>=2 && n<=256);
    for(int l=0;l<3;++l) graph484(weights,src,out,l,n);
    require(std::fgetc(src)==EOF && std::feof(src) && !std::ferror(src));
    require(!std::fclose(src) && !std::fclose(weights) && !std::fclose(out));
    auto val=[](u64 x){return static_cast<unsigned long long>(x);};
    std::printf(
        "{\"tokens\":%u,\"layers\":3,\"pairs\":%llu,\"single\":%llu,\"blocks\":%llu,"
        "\"elements\":%llu,\"masked\":%llu,\"dots\":%llu,\"descriptors\":%llu,"
        "\"packed\":%llu,\"header\":%llu,\"right\":%llu,\"ids\":%llu}\n",
        n,val(metrics.pairs),val(metrics.single),val(metrics.blocks),val(metrics.elements),
        val(metrics.masked),val(metrics.dots),val(metrics.descriptors),
        val(metrics.weights),val(metrics.headers),val(metrics.inputs),val(metrics.index));
    return 0;
}
