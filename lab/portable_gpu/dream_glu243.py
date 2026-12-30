"""Instrument a stock J8 writer at the GLU boundary, separately from output stores."""

import re
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_full239 as packed
from . import dream_glu242 as plan
from . import dream_store185 as writer
from .dream_match import need

ENTRIES = ("im_glu243", "im_down243")

SHARED = r"""
struct Job {int expert, start, first, second;};
struct Cell {
    float gate, up, value;
    __device__ void operator=(float x){gate=x; up=0; value=x;}
};
struct Sink {
    Cell *cells;
    unsigned *counts;
    int offset,size;
    bool fault;
    Cell discard;
    __device__ Cell &operator[](int index) {
        bool ok=index>=0 && index<size-offset;
        int target=ok?offset+index:size;
#ifdef IM185_HOST
        unsigned seen=counts[target]++;
#else
        unsigned seen=atomicAdd(counts+target,1u);
#endif
        return ok&&!seen?cells[target]:discard;
    }
};
__device__ static Cell observe(ggml_glu_op op,float gate,float up,float,bool undo) {
    // Capture arguments *before* any correction. The negative control
    // compensates its bad accumulator order only inside the computation.
    Cell sample={gate,up,0};
    float g=undo?up:gate;
    float u=undo?gate:up;
    sample.value=op==GGML_GLU_OP_SWIGLU ? u*ggml_cuda_op_silu_single(g) : 1e30f;
    return sample;
}
"""

LANE = r"""
template<bool fused>
__device__ static void visit(int it,int lo,int live,int routes,const int *dst,
                             const float *compact,Cell *cells,unsigned *counts,bool fault){
    constexpr int width=fused?512:2048;
    constexpr int rows=fused?64:128;
    int y=threadIdx.y, x=threadIdx.x;
    float sum[4]={};
    for(int l=0;l<4;l++){
        int col=(x%4)*2+l%2;
        if(col>=live) continue;
        int src=row_arg(fused?4:5,x/4+8*(l/2));
        if(fault) src^=8;
        int row=it*rows+y*(fused?8:16)+(fused?src%8:src);
        int index=fused ? row+512*(src/8):row;
        sum[l]=compact[(lo+col)*(fused?1024:2048)+index];
    }
    Sink sink{cells,counts,it*rows,routes*width,fault,{}};
    im_write<fused?GGML_TYPE_Q4_K:GGML_TYPE_Q5_K,8,false,GGML_PREC_Q8,fused>(
        sum,dst+lo,sink,nullptr,width,width-1-it*rows,live,GGML_GLU_OP_SWIGLU,0.0f,nullptr,nullptr);
}
"""


def generate(files):
    plan.contract(files)
    # Pinned specialization, independent of any deployed backend. Keep the
    # actual register expressions, row strides, source op and expf argument.
    op = files[plan.ROOT + "unary.cuh"][0]
    body = files[plan.ROOT + "mmq.cuh"][1]
    lanes = files[plan.ROOT + "mma.cuh"][0]
    for old, new in (
        ("ggml_cuda_mmq_write_back_mma", "im_write"),
        ("float * __restrict__ dst,", "Sink dst,"),
        (
            "ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit)",
            "observe(glu_op, gate, up, glu_limit, dst.fault)",
        ),
    ):
        need(body.count(old) == 1, "unknown stock writer")
        body = body.replace(old, new)
    need(
        body.count("dst[ids_dst[j]*stride + i] = ") == 2
        and "sum[sum_index + tile_C::ne/2]" in body
        and "((threadIdx.x % 4) * 2)" in lanes,
        "writer shape",
    )
    stub = writer.HOST.decode().replace(
        "GGML_GLU_OP_SWIGLU };", "GGML_GLU_OP_SWIGLU=2 };"
    )
    need("GGML_GLU_OP_SWIGLU=2" in stub, "wrong ABI")
    cpu, defs = stub.split("enum ggml_type", 1)
    defs = "enum ggml_type" + defs
    header = defs + lanes + "\n};\n"
    arg = next(x for x in packed.SHARED.splitlines() if x.startswith("FN int row_arg"))
    arg = arg.replace("FN ", "static __device__ __forceinline__ ")
    shared = f"{header}\n{op}\n{SHARED}\n{body}\n{arg}\n{LANE}"
    gpu = r"""
#define GGML_UNUSED(x) (void)(x)
#define GGML_UNUSED_VARS(...) ((void)0)
#define NO_DEVICE_CODE asm("trap;")
""" + shared.replace(
        "constexpr int ggml_cuda_mmq_get_rows_per_warp",
        "__device__ constexpr int ggml_cuda_mmq_get_rows_per_warp",
    )
    for idx, entry in enumerate(ENTRIES):
        gpu += f"""
extern "C" __global__ void {entry}(const Job *jobs,const int *dst,const float *compact,
                                    Cell *cells,unsigned *counts,int routes,int nj){{
    if(blockDim.x!=32||blockDim.y!=8||blockDim.z!=1||gridDim.z!=1||
       routes<=0||routes>880||routes%8!=0||nj<=0||nj>routes||gridDim.x!=nj||
       gridDim.y!={8 if idx == 0 else 16}) return;
    const Job j=jobs[blockIdx.x];
    if(j.expert<0||j.expert>=256||j.start<0||j.first<=0||j.first>8||j.second<0||
       j.second>8||(j.second&&j.first!=8)||j.start>routes-j.first-j.second) return;
    for(int k=0;k<j.first+j.second;k++) if(dst[j.start+k]<0||dst[j.start+k]>=routes) return;
    visit<{str(idx == 0).lower()}>(blockIdx.y,j.start,j.first,routes,dst,compact,cells,counts,false);
    if(j.second) visit<{str(idx == 0).lower()}>(blockIdx.y,j.start+8,j.second,routes,dst,compact,cells,counts,false);
}}
"""
    host = Path(__file__).with_suffix(".cpp").read_text()
    need(host.count("// INSERT_WRITER") == 1, "missing CPU driver")
    return gpu.encode(), host.replace("// INSERT_WRITER", cpu + shared).encode()


def inspect_ptx(ptx):
    text = ptx.decode("ascii")
    need(
        re.findall(r"^\.target (\S+)", text, re.MULTILINE) == ["sm_86"]
        and re.findall(r"\.entry (\w+)\(", text) == list(ENTRIES),
        "wrong entries",
    )
    bodies = text.split(".entry ")[1:]
    proof = {}
    for i, body in enumerate(bodies):
        exp = len(re.findall(r"\bex2\.", body))
        atomic = len(re.findall(r"\batom\.", body))
        need(
            atomic >= 1 and (exp > 0 if i == 0 else exp == 0), "missing monitored path"
        )
        proof[ENTRIES[i]] = {"exp2": exp, "atomic": atomic}
    return {
        "instructions": proof,
        "source_row": sha(packed.SHARED.encode()),
        "device_execution": False,
    }
