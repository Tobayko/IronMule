"""Generate one diagnostic kernel and its checked CPU projection."""

import re
from pathlib import Path

from . import dream_full238 as plan
from . import dream_mma235 as old
from .dream_match import need

ENTRIES = ("im_full",)
DEVICE = r"""
#define FN static __device__ __forceinline__
FN float from16(unsigned short h) {
    float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h)); return x;
}
FN float round16(float x){
    unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return from16(h);
}
FN float separate(float a,float b,float c){return __fadd_rn(__fmul_rn(a,b),c);}
FN float joined(float a,float b,float c){return __fmaf_rn(a,b,c);}
"""

SHARED = r"""
typedef unsigned char U;
struct Job {int e,start,first,second;};
struct Acc {float fma,split;};
FN float half_at(const U *p){return from16((unsigned short)(p[0]+256*p[1]));}
FN int row_arg(int bits,int row){return bits==4 ? (row^8):row;}
FN const U *block(const U *w,int bits,int e,int row,int k){
    return w+((16*e+row_arg(bits,row))*(bits==4 ? 8:2)+k/8)*(bits==4 ? 144:176);
}
FN const U *activation(const U *y,int bits,int d,int k){
    return y+((bits==4?d/8:d)*(bits==4?16:4)+k/4)*144;
}
FN unsigned weight(const U *p,int bits,int g,int t){
    unsigned q=(p[(bits==4?16:48)+32*(g/2)+t]>>(4*(g%2)))&15;
    return bits==4?q:q+16*((p[16+t]>>g)&1);
}
FN void make_a(const U *w,int bits,int e,int k,int lane,int *a){
    for(int l=0;l<4;l++){
        const U *p=block(w,bits,e,lane/4+8*(l%2),k);
        unsigned v=0;
        for(int t=0;t<4;t++)
            v|=weight(p,bits,k%8,4*(lane%4)+16*(l/2)+t)<<(8*t);
        a[l]=int(v);
    }
}
FN void make_b(const U *y,int bits,const int *dst,int k,int lane,int live,int *b){
    for(int l=0;l<2;l++){
        unsigned v=0;
        if(lane/4<live){
            const U *p=activation(y,bits,dst[lane/4],k)+16+32*(k%4)+4*(lane%4)+16*l;
            for(int t=0;t<4;t++) v|=unsigned(p[t])<<(8*t);
        }
        b[l]=int(v);
    }
}
FN void advance(Acc &a,const U *p,const U *b,int bits,int k,int c){
    (void)bits;
    int g=k%8, lo=p[4+g%4], mi=p[8+g%4], hi=p[12+g%4];
    int scale=g<4?lo&63:(lo>>6)*16+(hi&15);
    int minimum=g<4?mi&63:(mi>>6)*16+(hi>>4);
    float d=round16(half_at(p)*scale), m=round16(-half_at(p+2)*minimum);
    float dy=half_at(b+4*(g%4)), sy=half_at(b+4*(g%4)+2);
    float product=d*dy;
    a.fma=joined(m,sy,joined(product,float(c),a.fma));
    a.split=separate(m,sy,separate(product,float(c),a.split));
}
FN void reduce(const U *w,const U *y,int bits,int e,const int *dst,int k,int lane,int live,
               const int *c,Acc *s){
    for(int l=0;l<4;l++){
        int col=2*(lane%4)+l%2;
        if(col<live) advance(s[l],block(w,bits,e,lane/4+8*(l/2),k),
                            activation(y,bits,dst[col],k),bits,k,c[l]);
    }
}
"""


def generate(sections):
    need(
        set(sections) == set(plan.RANGES)
        and "GGML_CUDA_MMQ_FUSION_ROWS = 8;" in sections["mmq.cuh"][0]
        and "glu_op, gate, up," in sections["mmq.cuh"][1]
        and "dm*make_half2(sc8[l], m8[l])" in sections["mmq-load-tiles.cuh"][2]
        and old.OP in sections["mma.cuh"][1]
        and "-use_fast_math" in sections["CMakeLists.txt"][0],
        "stock contract",
    )
    gpu = (
        DEVICE
        + SHARED
        + r"""
// Host binds the packed panel, complete job partition and destination permutation.
extern "C" __global__ void im_full(const U *w,const U *y,const Job *jobs,
        const int *dst,Acc *out,int n,int count,int bits){
    if(blockDim.x!=32||blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1||
       (bits!=4&&bits!=5)||n<=0||n>880||n%8||count<=0||count>n||blockIdx.x>=count) return;
    Job j=jobs[blockIdx.x];
    if(j.e<0||j.e>=256||j.first<=0||j.first>8||j.second<0||j.second>8||
       (j.second&&j.first!=8)||j.start<0||j.start>n-j.first-j.second) return;
    const int *ids=dst+j.start;
    int lane=threadIdx.x;
    if(__any_sync(0xffffffffu,lane<j.first+j.second&&(ids[lane]<0||ids[lane]>=n))) return;
    Acc total[2][4]={};
    #pragma unroll 1
    for(int k=0;k<(bits==4?64:16);k++){
        int a[4];
        make_a(w,bits,j.e,k,lane,a);
"""
    )
    for h, field in enumerate(("first", "second")):
        gpu += f"""        if(j.{field}) {{
            int b[2],c[4]={{0,0,0,0}};
            make_b(y,bits,ids+{8 * h},k,lane,j.{field},b);
            asm volatile("{old.OP} {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};"
                : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            reduce(w,y,bits,j.e,ids+{8 * h},k,lane,j.{field},c,total[{h}]);
        }}
"""
    gpu += r"""
    }
    for(int h=0;h<2;h++)for(int l=0;l<4;l++){
        int col=2*(lane%4)+l%2;
        if(col<(h?j.second:j.first))
            out[16*ids[8*h+col]+row_arg(bits,lane/4+8*(l/2))]=total[h][l];
    }
}
"""
    src = Path(old.__file__).with_suffix(".cpp").read_text()
    mma = src[src.index("static int byte(") : src.index("static Words direct(")]
    mma += src[src.index("static void mma(") : src.index("static Words simulate(")]
    host = Path(__file__).with_suffix(".cpp").read_text()
    need(
        host.count("// INSERT_ARITHMETIC") == host.count("// INSERT_MMA") == 1,
        "simulator source",
    )
    return gpu.encode(), host.replace("// INSERT_ARITHMETIC", SHARED).replace(
        "// INSERT_MMA", mma
    ).encode()


def inspect_ptx(ptx):
    text = ptx.decode("ascii")
    need(
        re.findall(r"^\.target (\S+)", text, re.MULTILINE) == ["sm_86"]
        and re.findall(r"\.entry (\w+)\(", text) == list(ENTRIES),
        "wrong target",
    )
    matches = re.findall(
        re.escape(old.OP)
        + r"\s+\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\};",
        text,
    )
    regs = [[re.findall(r"%r[0-9]+", s) for s in group] for group in matches]
    need(
        len(matches) == text.count("mma.sync") == 2
        and all(
            [len(set(v)) for v in group] == [4, 4, 2, 4] and group[0] == group[3]
            for group in regs
        ),
        "different MMA",
    )
    counts = {
        op: text.count(op)
        for op in ("fma.rn.f32", "mul.rn.f32", "add.rn.f32", "cvt.rn.f16.f32")
    }
    need(min(counts.values()) > 0 and ".ftz." not in text, "missing arithmetic path")
    return {
        "a_operands": [group[1] for group in regs],
        "static_ops": counts,
        "device_execution": False,
    }
