"""Materialize a lockstep CPU check from the same eight source bodies.

Keep the generated arithmetic, placement, owner and output expressions.
Replace device primitives with bounded CPU operations. A separate observer
checks global and shared addresses and multiplicities. Only the two inputs
to GLU are returned. This checks source semantics, not an assembled image.
"""

import re

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import sha

from . import dream_sparse599_cuda as cu
from . import dream_sparse600_frame as fixed
from .dream_match import need


def change(value, left, right, n=1):
    need(value.count(left) == n, "unrecognized sparse source")
    return value.replace(left, right)


def region(source, begin, end):
    need(source.count(begin) == source.count(end) == 1, "foreign projection")
    a = source.index(begin)
    b = source.index(end)
    need(a < b, "inverted projection")
    return source[a:b]


def _primitives(p):
    key = "599_" + p.key
    result = f"""
IM599_FN int dp{key}(unsigned a,unsigned b,int prior) {{ return integer_dot(a,b,prior); }}
IM599_FN float2 scale{key}(unsigned p,unsigned s,unsigned m) {{ return scale_pair(p,s,m); }}
IM599_FN float2 pair{key}(unsigned p) {{ return metadata(p); }}
"""
    functions = cu.transfers(p)
    result += region(functions, "IM599_FN int head", "IM599_FN uint4 pull")
    shares = region(functions, "template<int pick>", "IM599_FN const char *weight")
    shares = change(shares, "(uint4 q)", "(const uint4 *q)")
    for field in "xyzw":
        shares = change(
            shares, f"__shfl_sync(0xffffffffu,q.{field},pick)", f"q[pick].{field}"
        )
    result += shares
    src = functions[functions.index("IM599_FN const char *weight") :]
    src = change(src, "int column,int live)", "int column,int live,int lane)")
    src = change(src, "    const int lane=threadIdx.x;\n", "")
    code = region(
        src, '        asm volatile("ld.global.v4.u32', "\n    }\n    return val;"
    )
    src = change(src, code, "        val=fetch(src,lane,low,ncols,kb,column,live);")
    return result + src + cu.lower.core(p)


def _copies(p, body):
    key = "599_" + p.key
    stage = region(
        body, "        if (tid<128)", '        asm volatile("cp.async.commit_group;'
    )
    stage = change(stage, "#pragma unroll\n", "")
    stage = change(stage, "send" + key + "(", "transfer(", 2)
    stage = change(stage, "off+kb,tid));", "off+kb,tid),tid,0);")
    return change(stage, "off+kb,r)+16*(1+v));", "off+kb,r)+16*(1+v),r,1+v);")


def _calculation(p):
    key = "599_" + p.key
    body = cu.lower.iteration(p)
    body, n = re.subn(
        r"__shfl_sync\(0xffffffffu,source\.([xyzw]),([0-9]+)\)",
        lambda m: f"source[{m[2]}].{m[1]}",
        body,
    )
    need(n == 8, "wrong scale distribution")
    # The observer supplies the expected *source* row from the logical lane.
    # The actual address still comes from the chosen layout.
    for i in range(p.planes):
        head = f"head{key}(r{i})"
        body = change(
            body, f"pull{key}(slab,{head})", f"consume(slab,{head},expect{i},0)"
        )
        for j in range(8):
            pos = f"pos{key}(r{i},{j})"
            body = change(
                body, f"pull{key}(slab,{pos})", f"consume(slab,{pos},expect{i},{j + 1})"
            )
    return body


def _setup(p):
    if p.planes == 1:
        expected = """const int expect0=(tid/32%4)*16+tid%16+64*(tid/16%2);
        require(r0==expect0);"""
        decl = "float sum0=0.0f;"
        ref = "float &sum0=acc[0][tid];"
    else:
        expected = """const int expect0=tid%64, expect1=expect0+64;
        require(r0==expect0 && r1==expect1);"""
        decl = "float sum0=0.0f, sum1=0.0f;"
        ref = "float &sum0=acc[0][tid], &sum1=acc[1][tid];"
    return change(cu.SETUP[p.planes - 1], decl, ref) + "\n        " + expected


def observe(p):
    need(type(p) is warp.Program, "invalid candidate")
    body = cu.functions(p)
    key = "599_" + p.key
    active = p.workers.owners
    owner = f"const int column=tid/{active};"
    end = cu.END[p.planes - 1]
    need(
        all(
            body.count(s) == 1
            for s in (
                owner,
                cu.SETUP[p.planes - 1],
                end,
                cu.transfers(p),
                cu.lower.core(p),
                cu.lower.iteration(p),
            )
        ),
        "mismatched source",
    )
    if p.planes == 1:
        end = change(
            end,
            "__shfl_xor_sync(0xffffffffu,sum0,16)",
            f"exchange(acc[0],tid,{active}*live)",
        )
    text = r"""
static void replay@K@(Frame f,int block) {
    const int op=1, ncols=static_cast<int>(f.ncols), live=static_cast<int>(f.width);
    const int low=static_cast<int>(f.low);
    const float limit=0;
    block_row=block*64;
    const int off=(origin*512+block_row)*8;
    const char *x=weights[0], *gate=weights[1];
    const int *y=activation;
    alignas(16) int ids[4680];
    for(int k=0;k<live;++k) ids[k]=static_cast<int>(f.labels[k]);
    int *const slab=ids+4;
    float acc[@PLANES@][256]={};
    for (int kb=0; kb<8; ++kb) {
        depth=kb;
        std::memset(fetched,0,sizeof(fetched));
        std::memset(visits,0,sizeof(visits));
        sends=reads=words=0;
        uint4 outputs[256];
        for(int tid=0;tid<256;++tid) {
            @OWNER@
@COPIES@
            outputs[tid]=input@K@(y,low,ncols,kb,column,live,tid%32);
        }
        require(sends==1152 && words==18u*(@ACTIVE@/32)*live);
        for(int tid=0;tid<256;++tid) {
            @OWNER@
            if (column>=live) continue;
            @SETUP@
            const uint4 *source=outputs+32*(tid/32);
@COMPUTE@
        }
        for(unsigned v:visits) require(v==f.width);
        require(reads==1152*f.width);
    }
    Answer *dst=answer+block_row;
    for(int tid=0;tid<256;++tid) {
        @OWNER@
        if (column>=live) continue;
        @SETUP@
        @END@
    }
}
"""
    for name, value, n in [
        ("OWNER", owner, 3),
        ("PLANES", str(p.planes), 1),
        ("ACTIVE", str(active), 1),
        ("SETUP", _setup(p), 2),
        ("COPIES", _copies(p, body), 1),
        ("COMPUTE", _calculation(p), 1),
        ("END", end, 1),
        ("K", key, 2),
    ]:
        text = change(text, "@" + name + "@", value, n)
    out = _primitives(p) + text
    need(
        all(
            v not in out
            for v in (
                "@",
                "__shfl",
                "__syncthreads",
                "asm ",
                "#pragma",
                "threadIdx",
                "__CUDA",
            )
        )
        and out.count("consume(") == 9 * p.planes
        and out.count("transfer(") == 2
        and out.count(cu.lower.core(p)) == 1,
        "incomplete translation",
    )
    return out


def source():
    bodies = [observe(v) for v in warp.programs()]
    need(len(set(bodies)) == 8, "missing program")
    jobs = ", ".join("replay599_" + v.key for v in warp.programs())
    content = fixed.HARNESS + "\n".join(bodies) + change(fixed.ENTRY, "@JOBS@", jobs)
    plans = {
        p.key: {
            "source": sha(cu.functions(p).encode()),
            "host": sha(body.encode()),
            "shared": sha(cu.lower.core(p).encode()),
        }
        for p, body in zip(warp.programs(), bodies, strict=True)
    }
    return content.encode(), plans
