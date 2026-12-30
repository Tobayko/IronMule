// Driver for the two bounded views. A sample is a real or predeclared
// synthetic assignment. Never materialize or execute a GPU instruction.
struct Problem {
    U n,expert,low,first,second,live,legacy,id[16];
};
static_assert(sizeof(Problem)==23*4);
static U label[16];
static unsigned used_page;
static int row_bias, start_column, descriptor_start, descriptor_end;
static unsigned private_word;
static unsigned code493;
static unsigned expected_mask;

// --- launch ---

static void replay493(FILE *f) {
    U intro[2]{};
    take(f,intro,sizeof(intro));
    check(!std::memcmp(intro,"PG93",4) && intro[1]>0 && intro[1]<=12,"batch");
    for(sample=0;sample<int(intro[1]);++sample) {
        Problem d{};
        take(f,&d,sizeof(d));
        check(d.n>=16 && d.n<=2048 && d.n%8==0 && d.expert<256 &&
              d.low<=d.n && d.live<=16 && d.live<=d.n-d.low &&
              d.first<d.n/8+256 && d.legacy<=1,"input");
        const bool pair=d.live>8;
        check((pair ? d.second<d.n/8+256 && d.second!=d.first : d.second==~U(0)) &&
              (!used_page || pair==(used_page==2)) &&
              !(pair && d.legacy) && !(used_page==0 && d.legacy),"mode");
        for(int i=0;i<16;++i) {
            if(i<int(d.live)) {
                check(d.id[i]<d.n,"output-label");
                for(int j=0;j<i;++j) check(d.id[i]!=d.id[j],"duplicate-label");
            } else check(d.id[i]==~U(0),"nonempty-padding");
        }
        if(d.live) {
            take(f,source,sizeof(source));
            for(auto &slab:original_y) take(f,slab,144*d.live);
        }
        std::memset(response,0xff,sizeof(response));
        for(int side=0;side<=int(pair);++side) {
            const bool grouped=used_page==2;
            const int count=grouped ? int(d.live) :
                (side ? int(d.live)-8 : std::min(int(d.live),8));
            start_column=grouped ? 0 : 8*side;
            descriptor_start=int(d.low)+8*side;
            descriptor_end=descriptor_start+(side ? int(d.live)-8 : std::min(int(d.live),8));
            row_bias=grouped ? side*32 : 0;
            code493=grouped ? (d.live-8+8*side) : 0;
            const unsigned payload=d.expert+256u*code493;
            private_word=used_page && !d.legacy ? (8191u-payload)*8192u+payload : 0u;
            expected_mask=d.live ? (!used_page ? 7u : d.legacy ? 15u : 14u) : 6u;
            for(int j=0;j<count;++j) {
                label[j]=d.id[j+start_column];
                for(int g=0;g<16;++g) std::memcpy(packed[g][j],original_y[g][j+start_column],144);
            }
            for(cta=0;cta<8;++cta) {
                Descriptor instance{d.n,U(count),d.low+U(start_column),
                    side ? d.second : d.first,U(cta),d.expert,3};
                std::memset(counters,0,sizeof(counters));
                std::memset(stats,0,sizeof(stats));
                std::memset(used,0,sizeof(used));
                header_after_wait=0;
                Warp(count,&instance).execute();
                ++counters[Cases];
                emit(counters,sizeof(counters));
                emit(used,sizeof(used));
                emit(&header_after_wait,sizeof(U));
                emit(stats,layout.count*sizeof(Trace));
            }
        }
        for(unsigned i=0;i<d.live;++i)for(auto v:response[i]) check(v!=~U(0),"missing-scalar");
        emit(response,4096*d.live);
    }
}
} // namespace sm86

int main(int argc,char **argv) {
    check(argc==1 || (argc==2 && !std::strcmp(argv[1],"probe")),"arguments");
    probe=argc==2;
    check(std::fegetround()==FE_TONEAREST,"rounding");
    sm86::read_image();
    auto *f=std::fopen("/vectors","rb");
    check(f,"vectors");
    sm86::replay493(f);
    finish(f);
    check(!std::fflush(stdout),"flush");
    return 0;
}
