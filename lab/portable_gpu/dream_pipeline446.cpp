// Offline, bounded integer and floating simulation of selected SM86
// operations. The two replays deliberately share the data and numerical
// primitives so their agreement is not a second experimental replicate.
#define main unused_ptx_driver
#include "ptx.hpp"
#undef main

namespace sm86 {
enum SOp : H {
    Exit,Jump,Escape,Mark,Join,Halt,Null,Read,Clear,Set,Select,NeAnd,NeOr,Ge,Uge,Gt,Ugt,
    Lop,LopPred,Add,AddC,AddCC,AddX,Lea,LeaC,Hi,HiX,HiS,HiSX,ShiftR,ShiftRS,ShiftL,
    Product,ProductHi,ProductX,Wide,WideU,Permute,Half,HalfPair,HalfSigns,Extract,
    IntFloat,Scale,Fused,Exp,Denominator,Reciprocal,Global,Header,Map,Store,Copy,
    Fill,Commit,Wait,Fence,Scalar,Shared4,Matrix,Shuffle,Dot
};
struct Row { H op,pred,arity,empty,a[12]; U imm,aux; };
struct Trace { U visits,lanes,warps; };
struct Descriptor { U n,live,low,bx,y,expert,mode; };
static_assert(sizeof(Row)==40 && sizeof(Trace)==12 && sizeof(Descriptor)==28);
static Row program[1200];
static Trace stats[1200];
static int loop_entry,escape;
static constexpr int inv=4096,neg=8192,root_lo=336;
static constexpr H pt=327,rz=328,first_constant=512,temp=480;
static U header_after_wait;
static bool flag(H r) {
    return (r&~inv)>=320 && (r&~inv)<=pt;
}
static void read_image() {
    auto *f=std::fopen("/obj","rb");
    check(f,"image");
    take(f,&layout,sizeof(layout));
    const auto &m=layout;
    check(!std::memcmp(m.magic,"IM46",4) && m.abi==1 &&
          (m.width==8 || m.width==16) && (m.pitch==32 || m.pitch==36) &&
          m.mask==(m.pitch==32 ? 7u : 0u) && m.phase<=4 &&
          (m.width==8 || m.phase==0 || m.phase==4) &&
          m.slots==(m.phase<2 ? 1u : 2u) && m.capacity<=limit &&
          m.capacity==m.width+(m.phase ? 2 : 1)*(m.width*72+m.pitch*128) &&
          m.count>128 && m.count<=1200 && m.regs==first_constant &&
          m.literals>0 && m.literals<256,"layout");
    take(f,constants,m.literals*sizeof(Q));
    take(f,program,m.count*sizeof(Row));
    finish(f);
    for(U i=0;i<m.literals;++i) check(constants[i]<=UINT32_MAX,"literal");
    for(U i=0;i<m.count;++i) {
        const auto &z=program[i];
        check(!z.empty && z.op<=Dot && flag(z.pred) && z.arity<=6,"instruction");
        // Even mutated records are constrained to the same register file.
        for(int j=0;j<12;++j) {
            const H r=z.a[j];
            check((r<353 || (r>=first_constant && r<first_constant+m.literals)
                   || (r>=inv && flag(r)) ||
                  (r>=neg && (r-neg<353 || (r-neg>=first_constant && U(r-neg)<first_constant+m.literals))))
                  && (j<z.arity || !r),"register-range");
        }
        check(z.imm<65536 && z.aux<65536,"offset");
        if(z.op==Jump || z.op==Escape || z.op==Mark) check(z.imm<m.count,"target");
        if(z.op==Join || z.op==Mark) check(z.aux<=1,"join-register");
        if(z.op==Escape) {
            check(!escape && i>0 && i+2<m.count && z.imm==i+2 && program[i+1].op==Jump &&
                  program[i+1].pred==pt && program[i+1].imm>0 && program[i+1].imm<i,"escape");
            loop_entry=int(program[i+1].imm);
            escape=int(i);
        }
        if(z.op>=Lea && z.op<=ShiftL) check(z.imm<32 && (z.op<Hi || z.op>HiSX || z.imm>0),"shift");
        if(z.op==Matrix || z.op==Header || z.op==Dot || z.op==Shared4)
            check(z.a[0]<252 && !(z.a[0]%4),"vector-destination");
        if(z.op==Dot) check(z.a[1]<252 && !(z.a[1]%4) && z.a[2]<254 && !(z.a[2]%2),"dot-operands");
        if(z.op==Select || z.op==Fill) check(flag(z.a[z.op==Select ? 3 : 2]),"condition");
        if(z.op==Copy || z.op==Fill) check(z.imm%16==0 && z.aux%16==0,"copy-offset");
        if(z.op==Shared4 || z.op==Scalar || z.op==Matrix || z.op==Map)
            check((z.aux==1 || z.aux==2 || z.aux==4) && z.imm%4==0,"shared-scale");
        if(z.op==Wide || z.op==WideU || z.op==Set)check(z.a[0]<254 && z.a[0]%2==0,"double-word");
        if(z.op==Clear)check(z.a[0]>=256 && z.a[0]<318,"uniform");
        if(z.op==Shuffle)check(z.imm==31 && z.a[0]<255 && z.a[1]<255 && z.a[2]<255,"shuffle-mask");
        if(z.op==Scalar)check(z.a[0]<255,"scalar-destination");
        ops[i].line=H(i+1);
        if(z.op>=Read && z.op<=Global) check(z.a[0]<pt,"destination");
        if(z.op==AddC || z.op==AddCC || z.op==LeaC) {
            H a=z.a[z.op==LeaC ? 3 : 4];
            check(a>=320 && a<pt,"carry-flag");
            if(z.op==AddCC) check(z.a[5]>=320 && z.a[5]<pt && z.a[5]!=a,"second-carry");
        }
    }
    check(escape>0 && loop_entry>0,"loop");
}

static Q word(H r,int t) {
    Q val=get(r&4095,t);
    if(r&inv) {
        check(val<=1,"predicate");
        return 1-val;
    }
    return r&neg ? U(-U(val)) : val;
}
static bool enabled(H r,int t) {
    Q value=word(r,t);
    check(value<=1,"flag");
    return bool(value);
}
static Q pair(H r,int t) {
    if(r==rz) return 0;
    check((r<254 || (r>=root_lo && r<=root_lo+10)) && !(r%2),"pointer-pair");
    const Q lo=get(r,t),hi=get(r+1,t);
    check(lo<=UINT32_MAX && hi<=UINT32_MAX,"pointer-bits");
    return lo|(hi<<32);
}
static Q smem(const Row &z,int t,int i=1) {
    const Q base=word(z.a[i],t);
    check(base<=UINT32_MAX,"shared-base");
    return z.aux*base+z.imm;
}

struct Warp : CTA {
    int mode=0,steps=0,jumps=0;
    explicit Warp(int live,const Descriptor *challenge=nullptr):CTA(live) {
        if(challenge) {
            const auto &q=*challenge;
            columns=int(q.n); low=int(q.low); bx=int(q.bx); expert=int(q.expert); mode=int(q.mode);
        }
        for(int i=0;i<13;++i) std::fill_n(regs[i],threads,invalid);
        std::fill_n(regs[pt],threads,1ULL);
        std::fill_n(regs[rz],threads,0ULL);
        for(int t=0;t<threads;++t) {
            regs[329][t]=t%32;
            regs[330][t]=t/32;
            regs[331][t]=bx;
            regs[332][t]=cta;
            for(int i=0;i<6;++i) {
                regs[root_lo+2*i][t]=U(root[i]);
                regs[root_lo+2*i+1][t]=U(root[i]>>32);
            }
            regs[348][t]=columns;
            regs[349][t]=2;
            regs[350][t]=0;
            regs[351][t]=0x812400;
            regs[352][t]=0x100000;
            regs[temp+1][t]=31;
            regs[temp+2][t]=UINT32_MAX;
        }
    }
    int number(int t) const {
        return mode==1 ? low+t+0x200000 : mode==2 ? (low+t+37)%columns : id(t);
    }
    // ID translation changes no address condition. Check the original
    // global address first, then normalize the label for the shared oracle.
    void publish(const Row &z,int t) {
        check(t<active && word(z.a[1],t)==U(number(t)),"id-payload");
        map(smem(z,t,0),id(t),t);
    }
    void deliver(Q addr,Q result) {
        if(mode) {
            check(addr>=root[5] && addr%4==0 && addr-root[5]<Q(2048)*0x202000,"stress-address");
            int j=int((addr-root[5])/2048);
            int found=-1;
            for(int col=0;col<active;++col) if(number(col)==j) found=col;
            check(found>=0,"stress-column");
            addr=root[5]+2048*id(found)+(addr-root[5])%2048;
        }
        store(addr,result);
    }
    void header_words(const Row &z) {
        check(header==steps-1 && steps<=8 && (waits==header || waits==header+1),"header-order");
        header_after_wait+=U(waits==header+1);
        for(int t=0;t<threads;++t) {
            const int row=16*(t/32)+8*((t/2)%2)+((t/4)%8);
            const U *p=weight(pair(z.a[1],t)+z.imm,row,header,0);
            for(int i=0;i<4;++i) regs[z.a[0]+i][t]=p[i];
        }
        ++header;
        counters[Headers]+=threads;
    }
    void wait_for_group() {
        check(active && waits==steps-1 && waits<8 && commits==waits+1 && !copies,"group-order");
        check(epoch==1+(layout.phase==4 ? 1 : 2)*waits,"wait-epoch");
        check(!waits || consumed[waits-1]==4096+72*width,"incomplete-stage");
        k=waits++;
        ready[k]=epoch;
        ++counters[Waits];
    }
    void collective(const Row &z) {
        Instruction u{};
        switch(z.op) {
            case Header:header_words(z);break;
            case Commit:commit();break;
            case Wait:wait_for_group();break;
            case Fence:
                check(header==steps && waits==steps,"header-before-use");
                barrier();
                break;
            case Matrix:
                for(int t=0;t<threads;++t) regs[temp][t]=smem(z,t);
                for(int i=0;i<4;++i) u.a[i]=z.a[0]+i;
                u.a[4]=temp;
                matrix(u);
                break;
            case Dot:
                for(int i=0;i<4;++i) {
                    u.a[i]=z.a[0]+i;
                    u.a[4+i]=z.a[1]+i;
                    u.a[10+i]=rz;
                }
                u.a[8]=z.a[2];u.a[9]=z.a[2]+1;
                dot(u);
                break;
            case Shuffle:
                for(int i=0;i<3;++i) u.a[i]=z.a[i];
                u.a[3]=temp+1;u.a[4]=temp+2;
                shuffle(u);
                break;
            default:reject("collective");
        }
    }

    static U table(U a,U b,U c,U lut) {
        switch(lut) {
            case 0xc0:return a&b;
            case 0xfc:return a|b;
            case 0xf8:return a|(b&c);
            case 0x78:return a^(b&c);
            default:reject("unknown-logic");
        }
    }
    void instruction(const Row &z,int t) {
        const auto *r=z.a;
        auto src=[&](int i) {return word(r[i],t);};
        auto read=[&](int i) {
            Q value=src(i);
            check(value<=UINT32_MAX,"unexpected-tag");
            return U(value);
        };
        auto pred=[&](int i) {return enabled(r[i],t);};
        auto s32=[&](int i) {return std::bit_cast<S>(read(i));};
        const U op=z.op;
        // The memory instructions have different destination operands.
        switch(op) {
            case Global: {
                const bool ids=desc[t]==7;
                const U v=global(pair(r[1],t)+z.imm,t);
                regs[r[0]][t]=ids ? number(t) : v;
                return;
            }
            case Map: publish(z,t);return;
            case Store: deliver(pair(r[0],t)+z.imm,src(1));return;
            case Copy: case Fill:
                issue(t,Q(read(0))+z.imm,pair(r[1],t)+z.aux,16,op==Fill,op==Fill && !pred(2));
                return;
            case Scalar: case Shared4: {
                const Q address=smem(z,t);
                int words=op==Scalar ? 1 : 4;
                check(address%(words*4)==0,"shared-alignment");
                for(int i=0;i<words;++i) {
                    const Q pos=address+4*i;
                    const U v=shared(pos);
                    regs[r[0]+i][t]=pos<layout.width*4 ? number(int(pos/4)) : v;
                }
                return;
            }
            default:break;
        }
        check(r[0]<pt,"result-register");
        auto &d=regs[r[0]][t];
        switch(op) {
            case Read: d=read(1);break;
            case Clear: d=regs[r[0]+1][t]=invalid;break;
            case Set: d=regs[r[0]+1][t]=0;break;
            case Select: d=pred(3) ? src(1) : src(2);break;
            case NeAnd: d=read(1)!=read(2) && pred(3);break;
            case NeOr: d=read(1)!=read(2) || pred(3);break;
            case Ge: d=s32(1)>=s32(2) && pred(3);break;
            case Uge: d=read(1)>=read(2) && pred(3);break;
            case Gt: d=s32(1)>s32(2) && pred(3);break;
            case Ugt: d=read(1)>read(2) && pred(3);break;
            case Lop: case LopPred: {
                const U v=table(read(1),read(2),read(3),z.imm);
                d=op==LopPred ? U(v!=0) : v;
                break;
            }
            case Add:case AddC:case AddCC:case AddX: {
                const Q a=Q(read(1))+read(2);
                const Q b=Q(U(a))+read(3);
                const U extra=op==AddX ? U(pred(4))+U(pred(5)) : 0;
                if(op==AddC) {
                    check((a>>32)+(b>>32)<=1,"carry-range");
                    regs[r[4]][t]=(a>>32)+(b>>32);
                }
                if(op==AddCC) {
                    regs[r[4]][t]=a>>32;
                    regs[r[5]][t]=b>>32;
                }
                d=U(b+extra);
                break;
            }
            case Lea:case LeaC: {
                const Q val=Q(U(read(1)<<z.imm))+read(2);
                if(op==LeaC) regs[r[3]][t]=val>>32;
                d=U(val);
                break;
            }
            case Hi:case HiX: d=(read(1)>>(32-z.imm))+read(2)+(read(3)<<z.imm)+U(op==HiX && pred(4));break;
            case HiS:case HiSX:d=U(s32(1)>>(32-z.imm))+read(2)+U(op==HiSX && pred(3));break;
            case ShiftR: d=read(1)>>z.imm;break;
            case ShiftRS: d=U(s32(1)>>z.imm);break;
            case ShiftL: d=read(1)<<z.imm;break;
            case Product: case ProductX:d=read(1)*read(2)+read(3)+U(op==ProductX && pred(4));break;
            case ProductHi: d=U((int64_t(s32(1))*s32(2))>>32)+read(3);break;
            case Wide: case WideU: {
                const Q a=op==Wide ? Q(int64_t(s32(1))*s32(2)) : Q(read(1))*read(2);
                const Q v=a+pair(r[3],t);
                d=U(v);
                regs[r[0]+1][t]=U(v>>32);
                break;
            }
            case Permute:d=H(read(1))|(read(2)<<16);break;
            case Half: check(read(1)<64,"quantized-scale");d=half(float(read(1)));break;
            case HalfPair: d=pair_mul(read(1),read(2));break;
            case HalfSigns: d=pair_mul(read(1),0xbc003c00u);break;
            case Extract:check(z.imm<=1,"half-selector");d=rounded(_cvtsh_ss(H(read(1)>>(16*z.imm))));break;
            case IntFloat:d=rounded(float(s32(1)));break;
            case Scale: {
                const auto a=src(1),b=src(2);
                if((b>>32)==6) {
                    check(a==U(b),"activation-numerator");
                    d=(4ULL<<32)|a;
                } else d=multiply(a,b,r[2]);
                break;
            }
            case Fused:
                d=rounded(std::fma(ftz(src(1)),ftz(src(2)),ftz(src(3))));
                ++counters[Fmas];
                break;
            case Exp:check(src(1)>>32==1,"exponent");d=(2ULL<<32)|U(src(1));break;
            case Denominator:
                check(src(1)>>32==2 && src(2)==0x3f800000 && r[2]>=first_constant,"denominator");
                d=(3ULL<<32)|U(src(1));
                break;
            case Reciprocal:check(src(1)>>32==3,"reciprocal");d=(6ULL<<32)|U(src(1));break;
            default:reject("unimplemented");
        }
    }


    void execute() {
        constexpr int stop=4096;
        int visits=0;
        int marks[threads][2]{};
        for(;;) {
            current=*std::min_element(pc,pc+threads);
            if(current==stop) break;
            thread=-1;
            check(current>=0 && U(current)<layout.count && ++visits<=50000,"step-limit");
            const auto &z=program[current];
            const auto op=SOp(z.op);
            auto &trace=stats[current];
            ++trace.visits;
            ++counters[Steps];
            if(current==loop_entry) check(++steps<=8,"depth");
            const bool special=op==Matrix || op==Dot || op==Shuffle || op==Header ||
                               op==Commit || op==Wait || op==Fence;
            if(special || current==loop_entry || op==Escape || current==escape+1) {
                for(int here:pc) check(here==current,"nonuniform");
            }
            if(special) {
                check(z.pred==pt,"guarded-collective");
                for(int &here:pc) ++here;
                trace.lanes+=threads;
                trace.warps+=8;
                counters[Active]+=threads;
                used[current/64]|=1ULL<<(current%64);
                collective(z);
                continue;
            }
            U mask=0,count=0;
            if(current==escape+1) ++jumps;
            for(int t=0;t<threads;++t) if(pc[t]==current) {
                thread=t;
                ++pc[t];
                bool take=enabled(z.pred,t);
                if(op==Escape) check(take==(steps==8),"exit-depth");
                if(!take) continue;
                mask|=1U<<(t/32);
                ++count;
                switch(op) {
                    case Exit: pc[t]=stop;break;
                    case Escape:case Jump:
                        check(z.imm>U(current) || (current==escape+1 && int(z.imm)==loop_entry),"back-edge");
                        pc[t]=int(z.imm);break;
                    case Mark:
                        check(!marks[t][z.aux] && z.imm>U(current),"join-open");
                        marks[t][z.aux]=int(z.imm);break;
                    case Join:
                        check(marks[t][z.aux]==current+1,"join-close");
                        marks[t][z.aux]=0;break;
                    case Null:break;
                    case Halt:reject("unsupported-path");
                    default:instruction(z,t);
                }
            }
            if(count) used[current/64]|=1ULL<<(current%64);
            trace.lanes+=count;
            trace.warps+=std::popcount(mask);
            counters[Active]+=count;
        }
        for(int v:desc) check(v==(active ? 7 : 6),"descriptor-coverage");
        if(!active) {
            check(!steps && !jumps && epoch==1 && !header && !waits && !commits &&
                  !copies && !pairs && !tile_count && !dot_count && !shuffle_count && !stores,"empty");
            ++counters[Empty];return;
        }
        check(steps==8 && jumps==7 && epoch==(layout.phase==4 ? 9 : 17) &&
              leads==(layout.phase>=3 ? 7 : 0) && commits==8 && waits==8 &&
              header==8 && !copies,"pipeline");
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

static void corpus(FILE *f,int part) {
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
        Warp(0).execute();
        for(cta=0;cta<8;++cta) Warp(n).execute();
        ++counters[Cases];
        emit(response,size_t(n)*4096);
    }
}

// Synthetic data with a closed-form result per bank, row and column.
// Only the addressed CTA is populated. Header and weight lookups still
// validate every absolute global address against the descriptor.
static void stress(FILE *f) {
    U prefix[2]{};
    take(f,prefix,8);
    check(!std::memcmp(prefix,"AD46",4) && prefix[1]==(layout.width==8 ? 108 : 102),"stress-count");
    for(sample=0;sample<int(prefix[1]);++sample) {
        Descriptor d{};
        take(f,&d,sizeof(d));
        check(d.n>=8 && d.n<=2384 && d.n%layout.width==0 &&
              d.live<=layout.width && d.low<=d.n-d.live && d.bx<d.n/layout.width+256 &&
              d.y<8 && d.expert<256 && d.mode<3,"descriptor");
        cta=int(d.y);
        for(int side=0;side<2;++side) for(int row=64*cta;row<64*cta+64;++row) {
            const int v=1+(11*(row+512*side)+4*sample)%15;
            for(auto &q:source[side][row]) {
                q[0]=0x3c003c00u;
                q[1]=q[2]=0x01010101u;
                q[3]=0x11111111u;
                std::memset(q+4,v*17,128);
            }
        }
        for(U j=0;j<d.live;++j) for(auto &slab:packed) {
            std::fill_n(slab[j],4,0x3c003c00u);
            std::memset(slab[j]+4,int(j)-8,128);
        }
        std::memset(response,0xff,sizeof(response));
        Warp(int(d.live),&d).execute();
        ++counters[Cases];
        for(U col=0;col<d.live;++col) for(int bank=0;bank<2;++bank)
            emit(response[col]+bank*512+64*cta,64*4);
    }
}
} // namespace sm86

int main(int argc,char **argv) {
    check(argc==2 || argc==3,"partition");
    check(std::strlen(argv[1])==1 && argv[1][0]>='0' && argv[1][0]<='4',"index");
    check(argc==2 || !std::strcmp(argv[2],"probe"),"mode");
    probe=argc==3;
    const int part=argv[1][0]-'0';
    check(std::fegetround()==FE_TONEAREST,"rounding");
    sm86::read_image();
    auto *f=std::fopen("/vectors","rb");
    check(f,"vectors");
    if(part==4) sm86::stress(f);
    else sm86::corpus(f,part);
    finish(f);
    emit(counters,sizeof(counters));
    emit(used,sizeof(used));
    emit(&sm86::header_after_wait,sizeof(U));
    emit(sm86::stats,layout.count*sizeof(sm86::Trace));
    check(!std::fflush(stdout),"flush");
    return 0;
}
