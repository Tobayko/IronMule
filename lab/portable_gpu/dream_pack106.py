"""One isolated integration, derived from the verified hoisting ablation."""

import json
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_inner105_ablation as abl
from . import dream_inner105_codegen as gen
from . import dream_inner105_memory as parent
from . import dream_inner105_run as runner
from .dream_match import need

p = parent.p
PARENT = "7146d724e277d5acb702389ff27106df9bb269bd66375ab8f5566708d174eb17"
CASES = ((10613, 55, 0), (10627, 55, 10), (10631, 55, 7), (10639, 57, 2))
EXTRA = {7: {8: 32, 9: 46}, 2: {2: 28, 13: 57, 15: 57}}


def forecast(d):
    summary = parent.diagnose(d)
    need(
        sha(encode(summary)) == PARENT
        and summary["next"] == "test_hoisted_inputs_on_fresh_cpu_pairs",
        "missing materialization evidence",
    )
    raw = d["materialized"]["rows"]
    savings = []
    for i in range(0, len(raw), 3):
        part = raw[i : i + 3]
        if part[0][1] == 0:
            a, b, aa = part if part[0][2] == "A" else (part[1], part[0], part[2])
            savings.append(1 - sum(b[4:6]) / min(sum(a[4:6]), sum(aa[4:6])))
    need(len(savings) == 8 and min(savings) > 0, "unsupported projection")
    share = median(
        c["ops"]["MUL_MAT/q8_0/2048/8192/110/1"] / c["pair_ns"]
        for c in d["profile"]["diagnosis"]["clocks"]
    )
    return {
        "prior": PARENT,
        "assumption": "single-thread cached operands transfer to a two-worker call",
        "projection_saving": median(savings),
        "share": share,
        "pair_saving": median(savings) * share,
        "wave_saving": None,
        "reserved_bytes_per_thread": 96 * 64 * 192,
        "trials": 1,
        "tests": list(map(list, CASES)),
        **p.plan.DENY,
    }


def emit(raw, d):
    forecast(d)
    inline = gen.generate(raw, d["pairs"]["records"], d["layout"]["isa"])
    need(sha(inline) == d["opt1"]["source"], "changed original")
    experiment = abl.materialize(inline.decode())
    need(sha(experiment) == d["ab2"]["source"], "changed ablation")
    text = experiment.decode()
    staged = text[text.index("struct alignas(64) im105_input") : text.index(abl.PROBE)]
    staged = staged.replace(
        "im105_input *dest)", "im105_input *dest,int prompts)"
    ).replace("steps", "64")
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    source = gen.base.build.inject(inline.decode(), anchor, staged + "\n" + anchor)
    source = gen.base.build.inject(
        source,
        "if(!mode || params->nth!=2",
        "if(!mode || m!=8192 || k!=64 || params->nth!=2",
    )
    old = "im105_run(a,b,dest,lda,ldb,ldc,k,n,lo,hi);"
    new = """static thread_local im105_input scratchpad[96*64];
            im105_pack(b,scratchpad,n);
            im105_packed(a,scratchpad,dest,lda,ldb,ldc,k,n,lo,hi);"""
    return gen.base.build.inject(source, old, new).encode()


def compile_one(src, native, stock, out, d, sanitized):
    raw = (native / "ggml/src/ggml-cpu" / gen.UNIT).read_bytes()
    source = emit(raw, d)
    unit = out.with_suffix(".source")
    with unit.open("xb") as f:
        f.write(source)
    out.mkdir(mode=0o700)
    program = """import sys,subprocess,json
from pathlib import Path
from lab.portable_gpu.dream_native_cpu import _compile
original=subprocess.run
def compiler(args,**kwargs):
    if args[0]!='/usr/bin/c++': raise ValueError('toolchain')
    flags=['-std=gnu++20' if x=='-std=gnu++17' else x for x in args[1:]]
    if sys.argv[1]=='checked':
        flags+=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all']
    return original(['/usr/bin/g++',*flags],**kwargs)
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),Path('/out'),'llamafile/sgemm.cpp',Path('/input').read_bytes())))"""
    before = gen.base.clock()
    run = runner.execute(
        src,
        {"/native": native, "/build": stock, "/input": unit},
        ["-c", program, "checked" if sanitized else "plain"],
        out,
    )
    info = json.loads(run.stdout)
    elapsed = gen.base.clock() - before
    binary = out / "bin/libggml-cpu.so.1"
    need(
        binary.resolve() == binary
        and info["source"] == sha(source)
        and info["unit"] == gen.UNIT
        and info["objects"] == gen.base.build.OBJ_HASH
        and sha(binary.read_bytes()) == info["binary"],
        "packed binary",
    )
    return {**info, "elapsed_ns": elapsed, "sanitizer": sanitized}
