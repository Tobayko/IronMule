// Scalar instrument for the generated CUDA wrapper. No GPU execution.
// PRELUDE
#include <cassert>
#include <cstring>

struct alignas(16) int4 { int a,b,c,d; };
static int4 make_int4(int a,int b,int c,int d) { return {a,b,c,d}; }
static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
constexpr int warp_size=32, qk=256, ne_block=128, sz=36;
static int wanted, low, expert_id, stride, lanes;
static uint64_t calls=0, empty=0, shared_words=0, logits=0, zeros=0, queries=0;
alignas(16) static int slice[2][16*36 + 4];
static std::vector<int> input, destinations;
static std::vector<float> output;
static char up, gate;
static std::array<int,16> expected{};
static int32_t pairs[16][2];

// A 2048-element integer dot over tagged Q4 nibbles and signed Q8 lanes.
// Fixed factors are synthetic. The two paths decode and sum separately.
static int dot(const int *block, int packed_row, int k, int spacing, bool staged) {
    const auto *a = reinterpret_cast<const signed char *>(block) + 16;
    int sum=0;
    for (int g=0;g<4;++g) {
        const auto group=mix(packed_row+uint32_t(4*k+g)*0x97e85715u);
        const int mult=1+(group&15), bias=(group>>4)&31;
        int xsum=0, ysum=0;
        for (int l=0;l<32;++l) {
            unsigned w=mix((group&~1u)+spacing*l);
            int x=(w>>(4*(g%2)))&15;
            int y=a[g*32+l];
            if (staged) {
                xsum += x*y;
                ysum += y;
            } else {
                sum += (mult*x-bias)*y;
            }
        }
        if (staged) sum += mult*xsum - bias*ysum;
    }
    return sum;
}

// DECLARATION
    static_assert(!fallback && !fixup && has_fusion && type == GGML_TYPE_Q4_K && prec_src1 == GGML_PREC_Q8);
    int line = blockIdx.y * 64;
    assert(x == &up && x_gate == &gate && offset_x == (expert_id * 512 + line)*8);
    assert(stride_row_x == 8 && stride_col_dst == 512 && tile_x_i_max == 511-line);
    assert(y == input.data()+36*low && ncols_y == stride && ids_dst == im_dst && dst == output.data()+line);
    assert(kb0_start == 0 && kb0_stop == 8 && glu_op == GGML_GLU_OP_SWIGLU && glu_limit == 0);
    assert(!x_scale && !gate_scale && !y_scale && !tmp_fixup);
    assert(tile_y_j_sup == wanted && J == lanes);
    ++calls;
    // Simulate each individual copy into a guarded shared slice.
    int *tile_y = slice[0];
    const int kb0 = blockIdx.z;
    // FIRST
    tile_y = slice[1];
    // SECOND
}

// WRAPPER

static void verify(int n, int first, int live, int e, int row) {
    stride=8*n;
    low=first;
    wanted=live;
    expert_id=e;
    lanes=live<=8 ? 8 : 16;
    const ggml_cuda_mm_id_tile_spec table[2]={{0,-1,-1,0},{e,first,first+live,0}};
    for (int j=0;j<16;++j) {
        pairs[j][0]=pairs[j][1]=0;
        expected[j]=j<live ? destinations.at(first+j) : -1;
    }
    for (int part=0;part<8;++part) {
        uint64_t before=calls;
        for (auto &buf:slice) std::fill(std::begin(buf),std::end(buf),-41);
        std::fill_n(im_dst,18,-1);
        // z is a harness-only K selector. The real wrapper uses x and y.
        blockIdx={1u,unsigned(row),unsigned(part)};
        for (unsigned tid=0;tid<256;++tid) {
            threadIdx={tid%32,tid/32,0};
            im_expert_fold<16>(&up,&gate,input.data(),destinations.data(),table,output.data(),
                               stride,GGML_GLU_OP_SWIGLU,0.0f);
        }
        assert(calls-before == (live?256:0));
        assert(std::equal(expected.begin(),expected.end(),im_dst));
        assert(im_dst[16]==-1 && im_dst[17]==-1);
        for (int h=0;h<2;++h) {
            int k=2*part+h;
            for (int j=0;j<16*36+4;++j) {
                int value = -41;
                if (j<live*36) {
                    value=input.at((k*stride+first)*36+j);
                    ++shared_words;
                } else if (live && j<lanes*36) {
                    value=0;
                    ++zeros;
                }
                assert(slice[h][j]==value);
            }
            for (int j=0;j<live;++j) for (int f=0;f<2;++f) {
                int id = (e*512 + row*64 + (im_dst[j]&63))*2 + f;
                const int m = dot(&slice[h][36*j],id,k,11,true);
                const int direct = dot(&input.at(36*(stride*k + first+j)),id,k,11,false);
                assert(m == direct);
                pairs[j][f]+=m-direct;
            }
        }
    }
    for (int j=0;j<live;++j) for (int f=0;f<2;++f) {
        assert(pairs[j][f]==0);
        ++logits;
    }
    empty+=live==0;
    ++queries;
}

int main() {
    for (int n: {9,13,16,26,52,55,81,110,149,211,255,256}) {
        // No read slop at the last live destination or the last Q8 block.
        std::vector<int>(16*36*8*n).swap(input);
        std::vector<int>(8*n).swap(destinations);
        std::vector<float>(512*8*n).swap(output);
        for (unsigned i=0;i<input.size();++i) input[i]=int(mix(i+n));
        for (int i=0;i<n*8;++i) destinations[i]=(n*8+5-i)%(n*8);
        for (int live=0;live<=std::min(n,16);++live) {
            for (int start: {0,13,8*n-live}) for (int r=0;r<8;++r) {
                verify(n,start,live,(r*73+17*live+start)&255,r);
            }
        }
    }
    for (uint64_t x: {queries,empty,calls,shared_words,zeros}) std::printf("%llu ",(unsigned long long)x);
    std::printf("%llu\n",(unsigned long long)logits);
}
