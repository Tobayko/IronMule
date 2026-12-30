// Diagnostic calls on identical Q4_Kx8 weights in two disjoint stores.
// The worker and its inputs are disposable. No serving dispatch is defined.
@PRELUDE@

struct Counts {
    int width[4]{};
    int used[2]{};
    int changes=0, unique=0;
};
static_assert(sizeof(Counts)==8*sizeof(int));

@FUNCTION@

constexpr size_t sweep_words=(64ull<<20)/sizeof(uint64_t);
static std::vector<uint64_t> scratch;
static uint64_t expected_sum;
[[gnu::noipa]] static uint64_t pressure(){
    const volatile uint64_t *p=scratch.data();
    uint64_t sum=0;
    for(size_t i=0;i<sweep_words;i+=8)sum+=p[i];
    return sum;
}

static int serial=0;
static void test(Panel& p,int arm,int order,int step,int role,int variant,int base){
    std::fill(p.output.begin(),p.output.end(),std::bit_cast<float>(uint32_t(0x7fc00000)));
    const int first=sched_getcpu();
    const int mask=variant&1, initial=base^(variant>>1);
    Clock tick[4]{};
    if(order>=0){
        const auto w=now(CLOCK_MONOTONIC_RAW), c=now(CLOCK_THREAD_CPUTIME_ID);
        const auto sum=pressure();
        tick[3]=now(CLOCK_THREAD_CPUTIME_ID)-c;
        tick[2]=now(CLOCK_MONOTONIC_RAW)-w;
        check(sum==expected_sum);
    }
    Clock wall=0,cpu=0;
    if(order>=0){wall=now(CLOCK_MONOTONIC_RAW);cpu=now(CLOCK_THREAD_CPUTIME_ID);}
    const Counts result=execute(p,mask,initial);
    if(order>=0){tick[1]=now(CLOCK_THREAD_CPUTIME_ID)-cpu;tick[0]=now(CLOCK_MONOTONIC_RAW)-wall;}
    const int last=sched_getcpu();
    check(result.used[0]+result.used[1]==p.packets && first==last && first>=0);
    check(std::memcmp(p.output.data(),p.golden.data(),p.output.size()*sizeof(float))==0);
    int h[]={serial++,p.index,p.n,p.projection,arm,order,step,role,variant,base,first,last};
    writeout(h,sizeof h);
    writeout(&result,sizeof result);
    writeout(tick,sizeof tick);
    send(digest(p.output.data(),p.output.size()*sizeof(float)));
}

@MAIN@
    scratch.resize(sweep_words);
    for(size_t i=0;i<sweep_words;i+=8){
        scratch[i]=i+1;
        expected_sum+=i+1;
    }
    check(pressure()==expected_sum);
    for(int pos=0;pos<32;pos++){
        auto &input=batch[(5*pos+13*trial)%32];
        for(int variant=0;variant<=2;variant++)test(input,variant,-1,-1,-1,variant,0);
        if(!trial)continue;
        const int bits=((trial-1)^input.index)&7;
        for(int a=0;a<2;a++){
            const int arm=1+(a^((bits>>1)&1));
            for(int j=0;j<2;j++){
                const int order=j^(bits>>2);
                for(int step=0;step<3;step++){
                    const int role=order && step<2?1-step:step;
                    test(input,arm,order,step,role,role==1?arm:0,bits&1);
                }
            }
        }
    }
    check(serial==32*(trial?15:3));
    int tail[]={serial,326,sched_getcpu()};
    writeout(tail,sizeof tail);
    check(!std::fflush(stdout));
}
