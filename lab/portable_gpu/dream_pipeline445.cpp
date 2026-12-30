// Sanitized CPU check of a bounded SM86 PTX subset. This tests logical
// CTA behavior. It measures neither GPU execution nor approximate SFUs.
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

using U = uint32_t;
using S = int32_t;
using Q = uint64_t;
using H = uint16_t;
static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
constexpr int threads=256, limit=48*1024/4;
constexpr Q invalid=0x9abcedefac77d514ULL;

enum Op : H {
    Ret,Jump,Cond,Mov,Pack,Unpack,Lo16,Extend,Zero,Low,Add,Sub,Add64,Mul,Mul64,
    High,Wide,UWide,Mad,Sar,Shr,Shl,Shl64,And,Or,Xor,Eq,Ne,Ge,Uge,Gt,Ugt,Lt,
    Sel,HalfInt,HalfFloat,FloatHalf,FloatInt,HMul,FMul,FAdd,Fma,Neg,Ex2,Div,
    Trap,Global,Header,Id,Shared,Store,Issue,Fill,Commit,Wait,Barrier,Matrix,Dot,Shuffle
};
struct Instruction {
    H op,n,a[14],line,reserved;
    int32_t offset;
};
struct Layout {
    char magic[4];
    U abi,width,pitch,mask,slots,capacity,phase,count,regs,literals;
};
static_assert(sizeof(Instruction)==40 && sizeof(Layout)==44);

enum Counter : int {
    Cases,Blocks,Empty,Descriptors,MapLoads,MapStores,Headers,
    WeightVectors,RightVectors,Filled,Groups,Waits,Barriers,Tiles,
    Dots,Shuffles,Reads,IdReads,Outputs,Leads,FactorMuls,Fmas,
    CarriesX,CarriesY,CarriesId,CarriesDesc,CarriesOut,Steps,Active,
    Total
};
static Layout layout;
static Instruction ops[4096];
static Q constants[256],counters[Total],used[64];
alignas(64) static Q regs[4352][threads];
static U source[2][512][8][36];
static U original_y[16][8][36],packed[16][16][36];
static U response[16][1024];
static int sample=-1,cta=-1,current=-1,thread=-1;
static bool probe;

[[noreturn]] static void reject(const char *reason) {
    auto *dest=probe ? stdout : stderr;
    std::fprintf(dest,"rejected %s sample=%d cta=%d pc=%d t=%d line=%u\n",reason,
                 sample,cta,current,thread,
                 current>=0 && current<4096 ? unsigned(ops[current].line) : 0U);
    std::fflush(dest);
    std::_Exit(probe ? 0 : 93);
}
inline static void check(bool ok,const char *reason) {
    if(!ok) [[unlikely]] reject(reason);
}
static void take(FILE *f,void *out,size_t bytes) {
    check(std::fread(out,1,bytes,f)==bytes,"short-input");
}
static void finish(FILE *f) {
    check(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f)
          && !std::fclose(f),"input-length");
}
static void emit(const void *src,size_t bytes) {
    check(std::fwrite(src,1,bytes,stdout)==bytes,"output-length");
}
static void read_code() {
    auto *f=std::fopen("/obj","rb");
    check(f,"program");
    take(f,&layout,sizeof(layout));
    const auto &m=layout;
    check(!std::memcmp(m.magic,"IM45",4) && m.abi==1 &&
          (m.width==8 || m.width==16) && (m.pitch==32 || m.pitch==36) &&
          m.mask==(m.pitch==32 ? 7u : 0u) && m.phase<=4 &&
          (m.width==8 || m.phase==0 || m.phase==4) &&
          m.slots==(m.phase<2 ? 1u : 2u) && m.capacity<=limit &&
          m.capacity==m.width+(m.phase ? 2 : 1)*(m.width*72+m.pitch*128) &&
          m.count>128 && m.count<4096 && m.regs>=13 && m.regs<=4096 &&
          m.literals>0 && m.literals<256,"layout");
    take(f,constants,m.literals*sizeof(Q));
    take(f,ops,m.count*sizeof(Instruction));
    finish(f);
    for(U i=0;i<m.count;++i) {
        const auto &z=ops[i];
        check(z.op<=Shuffle && !z.reserved && z.line>0 && z.line<=8192 &&
              (!i || ops[i-1].line<z.line),"record");
        const auto op=Op(z.op);
        const bool branch=op==Jump || op==Cond;
        const bool address=op==Global || op==Shared || op==Header || op==Store || op==Matrix;
        check(z.offset>=0 && (branch ? U(z.offset)<m.count :
              address ? z.offset<100000 && z.offset%4==0 : z.offset==0),"offset");
        U arity=3,writes=1;
        switch(op) {
            case Ret: case Jump: case Commit: arity=0;writes=0;break;
            case Cond: case Wait: case Barrier: arity=1;writes=0;break;
            case Id: case Store: arity=2;writes=0;break;
            case Mov: case Lo16: case Extend: case Zero: case Low: case HalfInt:
            case HalfFloat: case FloatHalf: case FloatInt: case Neg: case Ex2:
            case Global: case Shared: arity=2;break;
            case Trap: check(z.n==2 || z.n==3,"trap-type");arity=z.n;break;
            case Unpack: writes=2;break;
            case Mad: case Sel: case Fma: arity=4;break;
            case Issue: writes=0;break;
            case Fill: writes=0;arity=4;break;
            case Shuffle: arity=5;break;
            case Matrix: case Header: arity=5;writes=4;break;
            case Dot: arity=14;writes=4;break;
            default: break;
        }
        check(z.n==arity,"arity");
        for(U j=0;j<14;++j) {
            check(z.a[j]<m.regs+m.literals && (j<arity || !z.a[j]),"register");
            if(j<writes) {
                check(z.a[j]>=13 && z.a[j]<m.regs,"read-only-register");
                for(U k=0;k<j;++k) check(z.a[j]!=z.a[k],"repeated-write");
            }
        }
    }
}

static U rounded(float x) {
    check(std::isfinite(x),"FP32");
    const auto bits=std::bit_cast<U>(x);
    return bits & 0x7f800000u ? bits : bits & 0x80000000u;
}
static float ftz(Q v) {
    check(v<=UINT32_MAX,"symbolic-number");
    return std::bit_cast<float>(rounded(std::bit_cast<float>(U(v))));
}
static H half(float v) {
    H h=_cvtss_sh(v,0);
    check((h&0x7c00)!=0x7c00,"FP16");
    return h;
}
static U pair_mul(U x,U y) {
    const U lo=half(_cvtsh_ss(H(x))*_cvtsh_ss(H(y)));
    const U hi=half(_cvtsh_ss(H(x>>16))*_cvtsh_ss(H(y>>16)));
    return lo|(hi<<16);
}
static Q get(H id,int t) {
    const Q v=regs[id][t];
    check(v!=invalid,"undefined");
    return v;
}
// Distinct read-only and output roots. Exercise unsigned low-half carries
// even in the descriptors and IDs. No address is converted to a pointer.
static constexpr Q root[6]={0x11fffffff0ULL,0x24ffffff00ULL,0x37fffffef0ULL,
                            0x4afffffff0ULL,0x5dffffffe0ULL,0x6ffffffc00ULL};
struct Cell { U word; int version,last; };
struct Operand { U gate,up; };
struct CTA {
    int width,pitch,span,active,columns,low,bx,expert;
    int k=0,commits=0,waits=0,epoch=1,leads=0,header=0,copies=0;
    int masks[threads]{},desc[threads]{},consumed[8]{},ready[8]{};
    bool idread[16]{},idstore[16]{},written[16][64]{};
    int id_epoch=0,stores=0,pairs=0,tile_count=0,dot_count=0,shuffle_count=0;
    Cell cells[limit]{};
    Operand values[1024]{};
    int pc[threads]{};

    explicit CTA(int live) {
        width=int(layout.width);
        pitch=int(layout.pitch);
        span=width*72+128*pitch;
        active=live;
        constexpr int lengths[]={2,26,55,110,149,256,37,83,205,127,244,65};
        columns=width==16 ? 2384 : 8*lengths[sample%12];
        int ntj=columns/width+256;
        int n=sample*8+cta;
        low=n%3==0 ? 0 : n%3==1 ? columns-live : (n*97+11)%(columns-live+1);
        bx=n%4==0 ? 0 : n%4==1 ? ntj-1 : (n*71+5)%ntj;
        expert=n%5==0 ? 255 : n%5==1 ? 0 : (103*n+57)%256;
        for(int i=0;i<6;++i) std::fill_n(regs[i],threads,root[i]);
        std::fill_n(regs[6],threads,Q(columns));
        std::fill_n(regs[7],threads,2ULL);
        std::fill_n(regs[8],threads,0ULL);
        for(int t=0;t<threads;++t) {
            regs[9][t]=t%32;
            regs[10][t]=t/32;
            regs[11][t]=bx;
            regs[12][t]=cta;
        }
        for(U i=13;i<layout.regs;++i) std::fill_n(regs[i],threads,invalid);
        for(U i=0;i<layout.literals;++i) std::fill_n(regs[layout.regs+i],threads,constants[i]);
    }
    int id(int t) const { return columns-1-low-t; }
    U global(Q addr,int t) {
        const auto p=root[4]+16*bx;
        if(addr>=p && addr<=p+8 && addr%4==0) {
            int field=int((addr-p)/4);
            check(!(desc[t]&(1<<field)) && (field || active),"descriptor");
            desc[t]|=1<<field;
            ++counters[Descriptors];
            counters[CarriesDesc]+=U(addr)<U(root[4]);
            return field==0 ? expert : field==1 ? low : low+active;
        }
        check(t<active && !idread[t] && addr==root[3]+4*(low+t),"id-address");
        idread[t]=true;
        ++counters[MapLoads];
        counters[CarriesId]+=U(addr)<U(root[3]);
        return id(t);
    }
    void map(Q addr,Q value,int t) {
        check(t<active && idread[t] && !idstore[t] && addr==4U*U(t) &&
              value==U(id(t)) && epoch==1,"id-copy");
        idstore[t]=true;
        id_epoch=epoch;
        ++counters[MapStores];
    }
    const U *weight(Q address,int row,int iter,int word) const {
        check(row>=0 && row<128 && iter>=0 && iter<8 && word>=0 && word<=32,"location");
        const int bank=(row/8)%2;
        const int i=64*cta+8*(row/16)+row%8;
        const Q correct=root[bank]+144*(8*(512*expert+i)+iter)+4*word;
        check(address==correct,"weight-address");
        counters[CarriesX]+=U(address)<U(root[bank]);
        return source[1-bank][i][iter]+word;
    }
    void load_header(const Instruction &z) {
        check(active && header<8 && header==waits,"header-order");
        for(int t=0;t<threads;++t) {
            const int row=16*(t/32)+8*((t/2)%2)+((t/4)%8);
            const U *p=weight(get(z.a[4],t)+z.offset,row,header,0);
            for(int i=0;i<4;++i) regs[z.a[i]][t]=p[i];
        }
        ++header;
        counters[Headers]+=threads;
    }

    int base(int step) const { return width+(step%int(layout.slots))*span; }
    void issue(int t,Q dst,Q addr,Q bytes,bool right,Q dead) {
        const int it=commits;
        check(active && it<8 && waits==it && bytes==16 && dead<=1 &&
              dst%16==0 && dst/4+4<=layout.capacity && addr%16==0,"issue");
        const int pos=int(dst/4);
        const int local=pos-base(it);
        check(local>=0 && local<span,"issue-slot");
        const U *src=nullptr;
        int bit=0;
        if(right) {
            check(local<72*width && t<144,"plane");
            const int plane=local/(36*width);
            const int vector=(local%(36*width))/4;
            const int col=vector/9;
            const bool valid=col<active;
            bit=4+vector/72;
            check(t==72*plane+vector%72 && bool(dead)!=valid,"zero-fill");
            const int slab=2*it+plane;
            check(addr==root[2]+144*(slab*columns+low)+(valid ? 16*vector : 0),"plane-address");
            if(valid) src=packed[slab][col]+4*(vector%9);
            ++counters[RightVectors];
            counters[Filled]+=dead;
            counters[CarriesY]+=U(addr)<U(root[2]);
        } else {
            check(local>=72*width && !dead,"weight-region");
            const int at=local-72*width;
            const int row=at/pitch;
            const int pair=((at%pitch)/4)^(row&int(layout.mask));
            check(pair<8 && t==(row%32)*8+pair,"weight-producer");
            bit=row/32;
            src=weight(addr,row,it,4+4*pair);
            ++counters[WeightVectors];
        }
        check(!(masks[t]&(1<<bit)),"duplicate-issue");
        masks[t]|=1<<bit;
        for(int i=0;i<4;++i) {
            auto &c=cells[pos+i];
            check(c.version==std::max(0,it+1-int(layout.slots)) &&
                  (!c.version || (c.last && c.last<epoch)),"overwrite");
            c={src ? src[i] : 0u,it+1,0};
        }
        ++copies;
    }
    void commit() {
        check(active && commits<8 && commits==waits && copies==1024+18*width,"incomplete-group");
        const int expected=1+commits*(layout.phase==4 ? 1 : 2);
        // Ahead issues k+1 while k is visible and before its final fence.
        check(epoch==expected-(layout.phase==3 && commits>0 ? 1 : 0),"issue-epoch");
        for(int t=0;t<threads;++t) {
            check(masks[t]==(t<144 ? (width==8 ? 31 : 63) : 15),"thread-group");
            masks[t]=0;
        }
        copies=0;
        ++commits;
        ++counters[Groups];
    }
    void wait() {
        check(active && waits<8 && commits==waits+1 && header==commits && !copies,"group-order");
        check(epoch==1+(layout.phase==4 ? 1 : 2)*waits,"wait-epoch");
        check(waits==0 || consumed[waits-1]==4096+72*width,"incomplete-stage");
        k=waits++;
        ready[k]=epoch;
        ++counters[Waits];
    }
    void barrier() {
        check(active && !copies && epoch<=16 && waits>0,"fence");
        if(epoch!=ready[k]) check(layout.phase!=4 && epoch==ready[k]+1 &&
                                  consumed[k]==4096+72*width,"extra-fence");
        ++epoch;
        ++counters[Barriers];
    }
    U shared(Q addr,bool vector=false) {
        check(addr%4==0 && addr/4<layout.capacity,"shared-address");
        int pos=int(addr/4);
        if(pos<width) {
            check(!vector && pos<active && idstore[pos] && id_epoch<epoch &&
                  waits==8 && consumed[7]==4096+72*width,"id-visibility");
            ++counters[IdReads];
            return id(pos);
        }
        auto &c=cells[pos];
        check(c.version==k+1 && ready[k] && epoch==ready[k]+1,"visibility");
        if(!consumed[k]) {
            const bool ahead=commits>waits;
            check(ahead==(layout.phase>=3 && k<7),"overlap-order");
            leads+=int(ahead);
            counters[Leads]+=int(ahead);
        }
        if(!c.last) ++consumed[k];
        c.last=epoch;
        ++counters[Reads];
        return c.word;
    }

    // One supplying lane per aligned row of each of four 8x8 .b16 tiles.
    void matrix(const Instruction &z) {
        U result[4][threads];
        for(int t=0;t<threads;++t) for(int j=0;j<4;++j) {
            const int provider=(t/32)*32+8*j+(t%32)/4;
            Q address=get(z.a[4],provider)+z.offset;
            check(address%16==0,"matrix-alignment");
            result[j][t]=shared(address+4*(t%4),true);
        }
        for(int j=0;j<4;++j) for(int t=0;t<threads;++t) regs[z.a[j]][t]=result[j][t];
        ++tile_count;
        ++counters[Tiles];
    }
    // A and B have different lane layouts. A is explicitly checked to
    // be a nibble. A pair of products cannot saturate int16 at this bound.
    static S dot_product(__m256i a,__m256i b) {
        const __m256i pair=_mm256_maddubs_epi16(a,b);
        const __m256i v=_mm256_madd_epi16(pair,_mm256_set1_epi16(1));
        const __m128i sum=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
        const __m128i s=_mm_add_epi32(sum,_mm_srli_si128(sum,8));
        return _mm_cvtsi128_si32(_mm_add_epi32(s,_mm_srli_si128(s,4)));
    }
    void dot(const Instruction &z) {
        U result[4][threads];
        for(int w=0;w<threads;w+=32) {
            alignas(32) U a[16][8],b[8][8];
            U high=0;
            for(int t=0;t<32;++t) for(int j=0;j<4;++j) {
                const int col=t%4+4*(j/2);
                const U x=U(get(z.a[4+j],w+t));
                high|=x;
                a[t/4+8*(j%2)][col]=x;
                if(j%2==0) b[t/4][col]=U(get(z.a[8+j/2],w+t));
            }
            check(!(high&0xf0f0f0f0u),"nibble");
            for(int t=0;t<32;++t) for(int i=0;i<4;++i) {
                const int row=t/4+8*(i/2);
                const int col=2*(t%4)+i%2;
                const auto x=std::bit_cast<__m256i>(a[row]);
                const auto y=std::bit_cast<__m256i>(b[col]);
                check(get(z.a[10+i],w+t)==0,"accumulator");
                result[i][w+t]=U(dot_product(x,y));
            }
        }
        for(int j=0;j<4;++j) for(int t=0;t<threads;++t) regs[z.a[j]][t]=result[j][t];
        ++dot_count;
        ++counters[Dots];
    }
    void shuffle(const Instruction &z) {
        U tmp[threads];
        for(int t=0;t<threads;++t) {
            Q lane=get(z.a[2],t);
            check(lane<32 && get(z.a[3],t)==31 && get(z.a[4],t)==UINT32_MAX,"shuffle-mask");
            tmp[t]=U(get(z.a[1],(t/32)*32+int(lane)));
        }
        for(int t=0;t<threads;++t) regs[z.a[0]][t]=tmp[t];
        ++shuffle_count;
        ++counters[Shuffles];
    }

    // Track the exact gate and up streams symbolically through the final
    // logistic expression. An approximate GPU result is never synthesized.
    Q multiply(Q a,Q b,H second) {
        check(a<=UINT32_MAX,"multiply-order");
        if(b==0xbfb8aa3bU && second>=layout.regs) {
            check(waits==8 && consumed[7]==4096+72*width,"early-activation");
            return (1ULL<<32)|a;
        }
        if((b>>32)==4) {
            check(pairs<1024,"excess-activation");
            values[pairs]={U(b),U(a)};
            return (5ULL<<32)|U(pairs++);
        }
        ++counters[FactorMuls];
        return rounded(ftz(a)*ftz(b));
    }
    void store(Q addr,Q result) {
        check(active && addr>=root[5] && addr<root[5]+2048*columns && addr%4==0 &&
              (result>>32)==5 && U(result)<U(pairs),"store");
        int j=int((addr-root[5])/4);
        const int col=columns-1-low-j/512;
        const int row=j%512-64*cta;
        check(col>=0 && col<active && row>=0 && row<64 && !written[col][row],"output-route");
        written[col][row]=true;
        const auto &v=values[U(result)];
        response[col][j%512]=v.gate;
        response[col][512+j%512]=v.up;
        ++stores;
        ++counters[Outputs];
        counters[CarriesOut]+=U(addr)<U(root[5]);
    }


    void scalar(const Instruction &z,int t) {
        const auto *r=z.a;
        // The second half of an unpack is a second destination.
        const Q a=z.op==Unpack ? 0 : get(r[1],t);
        const Q b=z.n>2 ? get(r[2],t) : 0;
        const Q c=z.n>3 ? get(r[3],t) : 0;
        const U x=U(a),y=U(b);
        const S sx=std::bit_cast<S>(x),sy=std::bit_cast<S>(y);
        auto &d=regs[r[0]][t];
        switch(z.op) {
            case Mov: d=a; break;
            case Pack: d=H(x)|(U(H(y))<<16);break;
            case Unpack: d=H(y); regs[r[1]][t]=y>>16;break;
            case Lo16: d=H(x);break;
            case Extend: d=Q(sx);break;
            case Zero: case Low: d=x;break;
            case Add: d=x+y;break;
            case Sub: d=x-y;break;
            case Add64: d=a+b;break;
            case Mul: d=x*y;break;
            case Mul64: d=a*b;break;
            case High: d=Q(int64_t(sx)*sy)>>32;break;
            case Wide: d=Q(int64_t(sx)*sy);break;
            case UWide: d=Q(x)*y;break;
            case Mad: d=x*y+U(c);break;
            case Sar: d=U(sx>>std::min(31U,y));break;
            case Shr: d=y>=32 ? 0u : x>>y;break;
            case Shl: d=y>=32 ? 0u : x<<y;break;
            case Shl64: d=y>=64 ? 0ULL : a<<y;break;
            case And: d=x&y;break;
            case Or: d=x|y;break;
            case Xor: d=x^y;break;
            case Eq: d=x==y;break;
            case Ne: d=x!=y;break;
            case Ge: d=sx>=sy;break;
            case Uge: d=x>=y;break;
            case Gt: d=sx>sy;break;
            case Ugt: d=x>y;break;
            case Lt: d=sx<sy;break;
            case Sel: check(c<=1,"select"); d=c ? a : b;break;
            case HalfInt: check(sx>=-65504 && sx<=65504,"half-conversion"); d=half(float(sx));break;
            case HalfFloat: d=half(std::bit_cast<float>(x));break;
            case FloatHalf: d=rounded(_cvtsh_ss(H(x)));break;
            case FloatInt: d=rounded(float(sx));break;
            case HMul: d=pair_mul(x,y);break;
            case FMul: d=multiply(a,b,r[2]);break;
            case FAdd:
                check((a>>32)==2 && b==0x3f800000u && r[2]>=layout.regs,"denominator");
                d=(3ULL<<32)|x; break;
            case Fma:
                d=rounded(std::fma(ftz(a),ftz(b),ftz(c)));
                ++counters[Fmas];break;
            case Neg: d=rounded(-ftz(a));break;
            case Ex2: check((a>>32)==1,"exponent");d=(2ULL<<32)|x;break;
            case Div: check((b>>32)==3 && a==y,"division");d=(4ULL<<32)|x;break;
            case Global: d=global(a+z.offset,t);break;
            case Id: map(get(r[0],t),a,t);break;
            case Shared: d=shared(a+z.offset);break;
            case Store: store(get(r[0],t)+z.offset,a);break;
            case Issue: case Fill: issue(t,get(r[0],t),a,b,z.op==Fill,c);break;
            default: reject("unsupported-path");
        }
    }

    void execute() {
        // The only back edge in these programs is uniform. Choose the
        // smallest remaining PC at split/join and demand full CTA
        // participation for every collective, even a warp-only one.
        constexpr int stop=4096;
        int visits=0;
        for(;;) {
            current=*std::min_element(pc,pc+threads);
            if(current==stop) break;
            check(current>=0 && U(current)<layout.count && ++visits<=50000,"step-limit");
            const auto &z=ops[current];
            used[current/64]|=1ULL<<(current%64);
            const auto op=Op(z.op);
            ++counters[Steps];
            thread=-1;
            if(op==Header || op==Commit || op==Wait || op==Barrier || op==Matrix || op==Dot || op==Shuffle) {
                for(int t=0;t<threads;++t) {
                    check(pc[t]==current,"nonuniform");
                    if(op==Wait || op==Barrier) check(get(z.a[0],t)==0,"fence-argument");
                    ++pc[t];
                }
                counters[Active]+=threads;
                switch(op) {
                    case Header: load_header(z);break;
                    case Commit: commit();break;
                    case Wait: wait();break;
                    case Barrier: barrier();break;
                    case Matrix: matrix(z);break;
                    case Dot: dot(z);break;
                    case Shuffle: shuffle(z);break;
                    default: reject("collective");
                }
            } else {
                int back=0;
                for(int t=0;t<threads;++t) if(pc[t]==current) {
                    thread=t;
                    ++pc[t];
                    ++counters[Active];
                    if(op==Ret) pc[t]=stop;
                    else if(op==Cond || op==Jump) {
                        Q pred=op==Jump ? 1 : get(z.a[0],t);
                        check(pred<=1,"predicate");
                        if(pred) pc[t]=z.offset;
                        // An early return can precede the loop in PTX.
                        if(pc[t]<=current && ops[pc[t]].op!=Ret) ++back;
                    } else scalar(z,t);
                }
                check(!back || back==threads,"nonuniform-backedge");
            }
        }
        for(int v:desc) check(v==(active ? 7 : 6),"descriptor-coverage");
        if(!active) {
            check(epoch==1 && !header && !waits && !commits && !copies && !pairs &&
                  !tile_count && !dot_count && !shuffle_count && !stores,"empty");
            ++counters[Empty];return;
        }
        check(epoch==(layout.phase==4 ? 9 : 17) && leads==(layout.phase>=3 ? 7 : 0)
              && commits==8 && waits==8 && header==8 && !copies,"pipeline");
        for(int n:consumed) check(n==4096+width*72,"payload");
        for(auto &c:cells) check(bool(c.version)==bool(c.last),"missing-use");
        for(int j=0;j<active;++j) {
            check(idread[j] && idstore[j],"id-coverage");
            for(bool v:written[j]) check(v,"missing-output");
        }
        check(tile_count==8*(4+width/2) && dot_count==8*width &&
              shuffle_count==128 && pairs==stores && stores==active*64,"coverage");
        ++counters[Blocks];
    }
};

int main(int argc,char **argv) {
    check(argc==2 || argc==3,"partition");
    check(std::strlen(argv[1])==1 && argv[1][0]>='0' && argv[1][0]<'4',"index");
    check(argc==2 || !std::strcmp(argv[2],"probe"),"mode");
    probe=argc==3;
    const int part=argv[1][0]-'0';
    check(std::fegetround()==FE_TONEAREST,"rounding");
    read_code();
    auto *f=std::fopen("/vectors","rb");
    check(f,"vectors");
    U prefix[2]{};
    take(f,prefix,8);
    check(!std::memcmp(prefix,"IM78",4) && prefix[1]==96,"corpus");
    for(sample=0;sample<96;++sample) {
        U live=0;
        take(f,&live,4);
        check(live>=1 && live<=8,"challenge");
        take(f,source,sizeof(source));
        for(auto &slab:original_y) take(f,slab,live*144);
        if(sample/24!=part) continue;
        const int n=layout.width==8 ? int(live) : 1+((13*sample+7)%16);
        for(int j=0;j<n;++j) {
            const int bias=j>=8 && live>1 ? 1+sample%(live-1) : 0;
            const int col=((j%8)+bias)%live;
            for(int i=0;i<16;++i) std::memcpy(packed[i][j],original_y[i][col],144);
        }
        std::memset(response,0xff,sizeof(response));
        cta=sample%8;
        CTA(0).execute();
        for(cta=0;cta<8;++cta) CTA(n).execute();
        ++counters[Cases];
        emit(response,size_t(n)*4096);
    }
    finish(f);
    emit(counters,sizeof(counters));
    emit(used,sizeof(used));
    check(!std::fflush(stdout),"flush");
    return 0;
}
