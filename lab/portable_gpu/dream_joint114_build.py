"""One isolated SGEMM intervention linked with the frozen grouped expert object."""

import json
import time

from ironmule._experience_store import sha

from . import dream_inner105_run as box
from . import dream_joint114_codegen as gen
from . import dream_tail113_build as parent
from .dream_match import need

HOOKS = r"""
static int im114_mode,im114_n,im114_reverse;
static float im114_ref[8192*128];
struct alignas(64) im114_log { int count; int64_t data[12][10]; };
static im114_log im114_obs[2];
extern "C" int im114_open(int mode,int n,int reverse){
    if(im114_mode || mode<1 || mode>5 || n<32 || n>128 || n%2 || (reverse!=0 && reverse!=1)) return -1;
    im114_mode=mode; im114_n=n; im114_reverse=reverse;
    for(auto &s:im114_obs) s={};
    return 0;
}
extern "C" int im114_end(int64_t *out){
    if(!im114_mode) return -1;
    im114_mode=0;
    for(auto &s:im114_obs){
        if(s.count!=4) return -1;
        memcpy(out,s.data,sizeof(s.data));
        out+=120;
    }
    return 4;
}
"""
DISPATCH = r"""
        if(!im114_mode || m!=8192 || k!=64){ tb.matmul(m,n); return true; }
        GGML_ASSERT(n==im114_n && params->nth==2 && (unsigned)params->ith<2 && lda==k && ldb==k && ldc==m);
        const int id=params->ith;
        auto &log=im114_obs[id];
        GGML_ASSERT(log.count<4);
        ++log.count;
        if(log.count<4){ tb.matmul(m,n); return true; }
        const int mode=im114_mode,total=n*8192;
        const auto *a=static_cast<const block_q8_0 *>(A);
        const auto *b=static_cast<const block_q8_0 *>(B);
        float *out=static_cast<float *>(C);
        const int start=id*(total/2),stop=start+total/2;
        const bool verify=mode==1 || mode==4;
        if(verify){
            tb.matmul(m,n);
            ggml_barrier(params->threadpool);
            memcpy(im114_ref+start,out+start,total/2*sizeof(float));
            ggml_barrier(params->threadpool);
        }
        const int runs=mode==4?12:mode==1?2:1;
        for(int i=0;i<runs;i++){
            const int arm=mode==4?((i%6==1 || i%6==3)?2+((i/6)^im114_reverse):1)
                         :mode==1?2+i:mode==5?1:mode;
            auto &record=log.data[i];
            if(verify) memset(out+start,255,total/2*sizeof(float));
            ggml_barrier(params->threadpool);
            const auto begin=im105_clock();
            ggml_barrier(params->threadpool);
            const auto active=im105_clock();
            int64_t mid=active;
            if(arm==1){
                tb.matmul(m,n);
            } else {
                GGML_ASSERT(im105_supported(b,64,64,n));
                if(arm==2){
                    static thread_local im105_input oldbuf[96*64];
                    im105_pack(b,oldbuf,n);
                    mid=im105_clock();
                    im105_packed(a,oldbuf,out,64,64,8192,64,n,id*4096,(id+1)*4096);
                } else {
                    static thread_local im114_panel panel;
                    im114_pack(b,panel,n);
                    mid=im105_clock();
                    im114_run(a,panel,out,n,id*4096);
                }
            }
            const auto finish=im105_clock();
            ggml_barrier(params->threadpool);
            record[0]=arm;record[1]=begin;record[2]=active;record[3]=mid;record[4]=finish;
            record[5]=arm==1?0:(arm==2?192:72)*64*(n/2);
            record[6]=total/2;
            if(verify){
                record[7]=total/2;
                for(int j=start;j<stop;++j){
                    record[8]+=std::bit_cast<uint32_t>(im114_ref[j])!=std::bit_cast<uint32_t>(out[j]);
                    record[9]+=!std::isfinite(out[j]) || !std::isfinite(im114_ref[j]);
                }
            }
            ggml_barrier(params->threadpool);
        }
        return true;
"""

PROGRAM = """import json,subprocess,sys
from pathlib import Path
from lab.portable_gpu.dream_native_cpu import _compile
run=subprocess.run
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if sys.argv[1]=='checked' else []
def compiler(args, **kw):
    if args[0]!='/usr/bin/c++': raise ValueError('compiler')
    if '-shared' in args:
        original='/build/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o'
        if args.count(original)!=1: raise ValueError('repack')
        args=['/repack.o' if t==original else t for t in args]
    elif '-c' not in args: raise ValueError('command')
    return run(['/usr/bin/g++',*['-std=gnu++20' if t=='-std=gnu++17' else t for t in args[1:]],*san],**kw)
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),Path('/out'),'llamafile/sgemm.cpp',Path('/input').read_bytes())))"""


def compile_one(src, tree, stock, out, repack, prior, recipe, checked):
    need(
        type(checked) is bool and sha(repack.read_bytes()) == parent.OBJECTS[checked],
        "changed repack",
    )
    code = gen.generate(prior, recipe, HOOKS, DISPATCH)
    unit = out.with_suffix(".source")
    with unit.open("xb") as f:
        f.write(code)
    out.mkdir(mode=0o700)
    then = time.monotonic_ns()
    run = box.execute(
        src,
        {"/native": tree, "/build": stock, "/input": unit, "/repack.o": repack},
        ["-c", PROGRAM, "checked" if checked else "release"],
        out,
        timeout=160,
    )
    elapsed = time.monotonic_ns() - then
    doc = json.loads(run.stdout)
    lib = out / "bin/libggml-cpu.so.1"
    need(
        lib.resolve() == lib
        and sha(lib.read_bytes()) == doc["binary"]
        and doc["source"] == sha(code)
        and doc["objects"] == parent.native.OBJ_HASH
        and sha(repack.read_bytes()) == parent.OBJECTS[checked],
        "foreign image",
    )
    return {
        **doc,
        "repack": parent.OBJECTS[checked],
        "cpp": sha(gen.emit(recipe)),
        "sanitizer": checked,
        "compile_ns": elapsed,
    }
