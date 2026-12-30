"""Join two exact Q8_0 and Q5_K research routes with the unchanged CPU parent.

Only a bounded, previously compiled arithmetic vocabulary is available.
No arbitrary source input and no production entry point.
"""

from ironmule._experience_store import encode, sha

from . import dream_dense_cpu as dense
from . import dream_sparse_cpu as sparse
from .dream_match import need

DENSE = "a2292928ffe2f5c45ccd4a71091d68eb5724b29c856677f2c545352b9c8a802e"
SPARSE = "f0cdef14c23ee2da5d30673a135cc6208e8180037351d78c5508f19334e4d186"
SOURCE = "17d81f82c0333d67f0951e43ffc0d42ebb71ef0c22b2c334a69f64522ccc180d"
ROUTE = "f7343a857fb5954d8cf97a4da5efa3362fab7663b3cc401da1746ac08c6e7a6a"
inject = sparse.inject


def selection(cpu, expert, isa):
    """Select separately for full prompt rows and final output rows."""
    need(
        sha(encode(cpu) + b"\n") == ROUTE
        and sha(encode(expert) + b"\n") == SOURCE
        and not cpu["automatic_adoption"]
        and not expert["adopt"]
        and not expert["g2"],
        "untrusted research selection",
    )
    if not sparse.ir.ISA | dense.ir.REQUIRES <= set(isa):
        return {"action": "pause", "reason": "local_isa", "adopt": False}
    arms = [expert["domains"][k]["research_arm"] for k in ("full", "last")]
    for domain, arm, n in zip(("full", "last"), arms, (36, 12), strict=True):
        facts = expert["domains"][domain]["reasons"][str(arm)]
        scores = expert["reports"][domain][str(arm)]["overall"]
        need(
            type(arm) is int
            and 1 <= arm <= 8
            and not facts["failures"]
            and facts["minimum_median"] >= 0.04
            and facts["order_floor"] > scores["drift"]["median"]
            and n == scores["n"] == scores["passed"],
            "unqualified expert intervention",
        )
    return {
        "action": "measure_local_interaction",
        "matrix": cpu["program"],
        "small": [arms[0]] * 3 + [arms[1]],
        "tiled": "unchanged",
        "decode": "unchanged",
        "dense_record": ROUTE,
        "expert_record": SOURCE,
        "adopt": False,
        "g2": False,
        "gpu_transfer": None,
        "usd": 0,
    }


def generate(unit, route):
    """Expose the restricted routing only in the laboratory worker."""
    need(
        type(unit) is bytes
        and sha(unit) == SPARSE
        and route["action"] == "measure_local_interaction"
        and route["matrix"] == 3
        and type(route["matrix"]) is int
        and encode(route["small"]) == encode([5, 5, 5, 6])
        and route["dense_record"] == ROUTE
        and route["expert_record"] == SOURCE
        and route["adopt"] is route["g2"] is False,
        "unknown linked program",
    )
    text = unit.decode()
    code = ",".join(str(k) for k in route["small"])
    # The existing probe and open APIs retain their exact argument domains.
    # A separate mode selects the compiled route and records the actual arm.
    extra = f"""
static const int im_joint_route[4]={{{code}}};
int im_joint_open(int rows,int outputs){{
    if(!im_sparse_open(0,rows,outputs)) return 0;
    im_sparse_mode=IM_S_PROGRAMS+1;
    return 1;
}}
"""
    anchor = "int im_sparse_close(int64_t *out){"
    text = inject(text, anchor, extra + anchor)
    text = inject(
        text,
        "im_trial->arm=im_sparse_mode<0?0:im_sparse_mode;",
        "im_trial->arm=im_sparse_mode==IM_S_PROGRAMS+1?im_joint_route[im_layer]:(im_sparse_mode<0?0:im_sparse_mode);",
    )
    text = inject(
        text,
        "im_sparse_functions[im_sparse_mode](",
        "im_sparse_functions[im_trial->arm](",
    )
    return text.encode()


PROGRAM = r"""import json,subprocess,sys
from pathlib import Path
from ironmule._experience_store import sha
from lab.portable_gpu.dream_native_cpu import _compile
from lab.portable_gpu.dream_census336 import PARENT,PARENT_DSO
from lab.portable_gpu.dream_joint_cpu import DENSE
from lab.portable_gpu.dream_dense_verify import BINARY
native,build,base,inputs=map(Path,('/native','/build','/out','/input'))
out=base/'measure'
both=base/'joint'
for directory in (out,both): directory.mkdir(mode=0o700)
run=subprocess.run
if sys.argv[1] not in ('release','checked'): raise ValueError('bad build')
checked=sys.argv[1]=='checked'
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if checked else []
objects=build/'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu'
link=[]
def compiler(args, **kw):
    tool={'/usr/bin/cc':'/usr/bin/gcc','/usr/bin/c++':'/usr/bin/g++'}[args[0]]
    args=[tool,*['-std=gnu++20' if t=='-std=gnu++17' else str(t) for t in args[1:]]]
    if kw['cwd'] in (out,both):
        if '-shared' in args:
            replace={'repack.cpp.o':base/'changed.o'}
            if kw['cwd']==both: replace['llamafile/sgemm.cpp.o']=out/'changed.o'
            for name,obj in replace.items():
                original=str(objects/name)
                if args.count(original)!=1: raise ValueError('missing object')
                args[args.index(original)]=str(obj)
                link.append(sha(obj.read_bytes()))
        args.extend(san)
    return run(args,**kw)
subprocess.run=compiler
cpp=(inputs/'repack.cpp').read_bytes()
unit=(inputs/'sgemm.cpp').read_bytes()
if sha(cpp)!=PARENT or sha(unit)!=DENSE: raise ValueError('unrecognized source')
parent=_compile(native,build,base,'repack.cpp',cpp)
if parent['binary']!=PARENT_DSO: raise ValueError('predecessor drift')
matrix=_compile(native,build,out,'llamafile/sgemm.cpp',unit)
if matrix['binary']!=BINARY['checked' if checked else 'exact']: raise ValueError('matrix drift')
doc=_compile(native,build,both,'ggml-cpu.c',(inputs/'ggml-cpu.c').read_bytes())
if len(link)!=3 or link[0]!=link[1] or link[2]!=sha((out/'changed.o').read_bytes()): raise ValueError('linkage')
print(json.dumps(dict(doc,parent=parent,matrix=matrix,linked=link,object=sha((both/'changed.o').read_bytes()))))"""
