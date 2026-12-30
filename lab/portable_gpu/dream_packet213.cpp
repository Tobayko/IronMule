// V213 offline diagnostic body appended to the pinned V169 scalar generator.
// Two private panels. Every worker covers its own half of every destination.
struct alignas(64) Panel {
    block_q8_Kx4 packed[8];
    float result[4][256];
    void gather(const Y *input, const int *index) {
        for(int b=0;b<8;++b) {
            auto &dst=packed[b];
            for(int j=0;j<4;++j) {
                const auto &src=input[index[j]/8][b];
                dst.d[j]=src.d;
                for(int l=0;l<32;++l)
                    std::memcpy(&dst.qs[32*l+8*j],&src.qs[8*l],8);
                for(int l=0;l<16;++l)
                    dst.bsums[16*(l/4)+4*j+l%4]=src.bsums[l];
            }
        }
        // Keep the entire pack in the GEMV ablation, too.
        asm volatile("" : : "m"(packed) : "memory");
    }
};
static_assert(sizeof(Panel::packed)==4*sizeof(Y));

struct Proof {
    int packets=0, singles=0, calls=0;
    uint64_t route=0;
};

template<char mode>
Proof compute(const W *weights, const Y *input, Output *output, const int *starts,
              const int *index, int lane) {
    Panel temp;
    Proof proof{};
    int half=lane*256;
    for(int e=0;e<256;++e) {
        const auto *w=weights+512*e+half;
        int i=starts[e],stop=starts[e+1];
        // The same ordered expert and destination stream for all arms.
        for(int j=i;j<stop;++j)
            proof.route=mix(proof.route,uint64_t(e)*4096+index[j]);
        if constexpr(mode!='A') {
            for(;i+4<=stop;i+=4) {
                temp.gather(input,index+i);
                if constexpr(mode=='B') {
                    ggml_gemm_q4_K_8x8_q8_K(2048,&temp.result[0][0],256,w,
                                           temp.packed,4,256);
                    ++proof.calls;
                } else {
                    for(int t=0;t<4;++t)
                        ggml_gemv_q4_K_8x8_q8_K(2048,temp.result[t],256,w,
                            input[index[i+t]/8].data(),1,256);
                    proof.calls+=4;
                }
                for(int t=0;t<4;++t)
                    std::memcpy(output[index[i+t]].f+half,temp.result[t],256*sizeof(float));
                ++proof.packets;
            }
        }
        for(;i<stop;++i) {
            int k=index[i];
            ggml_gemv_q4_K_8x8_q8_K(2048,output[k].f+half,512,w,input[k/8].data(),1,256);
            ++proof.calls;
            ++proof.singles;
        }
    }
    return proof;
}

struct Fixture {
    // All values are integral. Three distinct signed basis vectors per
    // activation bound Q8 magnitudes by 24 and dot sums below 2^24.
    std::unique_ptr<W[]> weights=std::make_unique<W[]>(256*512);
    Y basis[8]{};
    Output oracle[8]{};
    Fixture(int seed) {
        auto base=std::make_unique<W[]>(512);
        inputs(seed,base.get(),basis,oracle);
        for(int e=0;e<256;++e) for(int g=0;g<64;++g)
            std::memcpy(weights.get()+e*512+g*8,&base[permute(e,g)*8],8*sizeof(W));
    }
    void row(int number,Y &y,Output &expected) const {
        int triplet=number/8;
        for(int a=0;a<6;++a) for(int b=a+1;b<7;++b) for(int c=b+1;c<8;++c) {
            if(triplet--!=0) continue;
            int bit=1;
            for(int k:{a,b,c}) {
                int sign=(number&bit)?-1:1;
                bit*=2;
                for(int i=0;i<8;++i) {
                    auto &dst=y[i];
                    dst.d=1.f;
                    for(int j=0;j<256;++j) dst.qs[j]+=sign*basis[k][i].qs[j];
                    for(int j=0;j<16;++j) dst.bsums[j]+=sign*basis[k][i].bsums[j];
                }
                for(int g=0;g<512;++g) expected.f[g]+=sign*oracle[k].f[g];
            }
            return;
        }
        require(false);
    }
};
void run(const Fixture &fixture,int caseid,int n,int slot,const char *arms,const int *cores,FILE *f) {
    require((n==52||n==110||n==298) && caseid>=0 && caseid<72 && (slot==0 || slot==1));
    int jobs=n*8;
    std::array<int,257> start{};
    std::vector<int> index(jobs),expert(jobs);
    std::vector<Y> y(n);
    std::vector<Output> out(jobs),expected(jobs);
    for(int row=0;row<n;++row) {
        Output ref{};
        fixture.row((row+slot*(n/2))%n,y[row],ref);
        bool seen[256]{};
        for(int rank=0;rank<8;++rank) {
            int e=-1,pos=row*8+rank;
            require(fscanf(f,"%d",&e)==1 && e>=0 && e<256 && !seen[e]);
            seen[e]=true;
            expert[pos]=e;
            ++start[e+1];
            for(int g=0;g<64;++g)
                std::memcpy(expected[pos].f+8*g,ref.f+8*permute(e,g),8*sizeof(float));
        }
    }
    for(int e=0;e<256;++e) start[e+1]+=start[e];
    auto cursor=start;
    for(int j=0;j<jobs;++j) index[cursor[expert[j]]++]=j;
    for(int trial=0;arms[trial];++trial) {
        char mode=arms[trial];
        require(mode=='A'||mode=='B'||mode=='P');
        std::memset(out.data(),0xff,out.size()*sizeof(Output));
        Trace trace[2]{};
        Proof proof[2]{};
        const ns begin=clock_ns(CLOCK_MONOTONIC);
        #pragma omp parallel num_threads(2)
        {
            int lane=omp_get_thread_num();
            require(omp_get_num_threads()==2 && lane>=0 && lane<2);
            auto &x=trace[lane];
            x.tid=gettid(); x.core=sched_getcpu();
            require(x.core==cores[lane]);
            #pragma omp barrier
            x.a=sample();
            auto perform=[&]<char m>(){
                return compute<m>(fixture.weights.get(),y.data(),out.data(),start.data(),index.data(),lane);
            };
            proof[lane]=mode=='B'?perform.template operator()<'B'>():
                mode=='P'?perform.template operator()<'P'>():perform.template operator()<'A'>();
            x.b=sample();
            require(sched_getcpu()==x.core && gettid()==x.tid);
        }
        const ns end=clock_ns(CLOCK_MONOTONIC);
        require(std::memcmp(out.data(),expected.data(),out.size()*sizeof(Output))==0);
        uint64_t checksum=0;
        for(const auto &row:out) for(float v:row.f) {
            require(std::isfinite(v) && std::fabs(v)<12000000.f);
            checksum=mix(checksum,uint64_t(int(v)+12000000));
        }
        printf("T %d %d %d %d %d %llu %lld %lld",caseid,n,slot,trial,int(mode),
               (unsigned long long)checksum,(long long)begin,(long long)end);
        for(int j=0;j<2;++j) {
            const auto &p=proof[j];const auto &x=trace[j];
            printf(" %d %d %d %d %d %llu",x.tid,x.core,p.packets,p.singles,p.calls,
                (unsigned long long)p.route);
            emit(x.a); emit(x.b);
        }
        require(puts("")>=0 && fflush(stdout)==0);
    }
}
} // namespace
