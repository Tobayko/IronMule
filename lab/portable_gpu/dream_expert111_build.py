"""Instrument one immutable translation unit in a disposable two-thread worker."""

import json
import time

from ironmule._experience_store import sha

from . import dream_expert110_profile as build
from . import dream_expert110_split as split
from . import dream_expert111_codegen as recipe
from . import dream_inner105_run as box
from .dream_match import need

HEADER = r"""
#include <immintrin.h>
#include <time.h>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <cstdlib>
static inline int64_t im110_ns() {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
static int im110_rows=0, im111_mode=0;
static float im111_ref[128*8*512];
struct alignas(64) im111_stats { int64_t count, ops[6][12][10]; };
static im111_stats im110_workers[2];
extern "C" int im110_open(int mode,int rows){
    if(mode<1 || mode>5 || im110_rows || rows<4 || rows>128) return 0;
    im110_rows=rows; im111_mode=mode;
    for(auto &s:im110_workers) s={};
    return 1;
}
extern "C" int im110_close(int64_t *out){
    if(!im110_rows) return -1;
    im110_rows=im111_mode=0;
    for(auto &s:im110_workers){
        if(s.count!=8) return -1;
        memcpy(out,s.ops,sizeof(s.ops)); out+=6*12*10;
    }
    return 8;
}
"""

REUSE = r"""
            if(arm!=1){
                GGML_ASSERT(src0_cur_start==ith*256 && src0_cur_end==ith*256+256 && nr1<=ne12);
                const auto *tile=(const block_q4_Kx8 *)(src0_cur+src0_cur_start*nb01);
                for(int pos=0;pos<nr1;){
                    const int take=arm==2 ? 1 : im111_sizes[nr1-pos];
                    GGML_ASSERT(take>0 && take<=nr1-pos && take<=3);
                    const block_q8_K *y[3];
                    float *out[3];
                    for(int j=0;j<take;++j){
                        auto map=MMID_MATRIX_ROW(cur_a,pos+j);
                        GGML_ASSERT(map.i1>=0 && map.i1<8 && map.i2>=0 && map.i2<ne12);
                        y[j]=(const block_q8_K *)(wdata+map.i2*nbw2);
                        out[j]=(float *)((char *)dst->data+map.i1*nb1+map.i2*nb2)+src0_cur_start;
                    }
                    im111_dispatch(take,tile,y,out);
                    counts[take]++;
                    pos+=take;
                }
                continue;
            }
"""

MEASURE = r"""
        if(!observe){evaluate(1,nullptr); return;}
        auto &s=im110_workers[ith];
        const int node=s.count++;
        GGML_ASSERT(node<8);
        if(node>=6){evaluate(1,nullptr); return;}
        const int total=ne12*8*512;
        float *result=(float *)dst->data;
        const bool verify=im111_mode==1 || im111_mode==4;
        if(verify){
            evaluate(1,nullptr);
            ggml_barrier(params->threadpool);
            memcpy(im111_ref+ith*(total/2),result+ith*(total/2),total/2*sizeof(float));
            ggml_barrier(params->threadpool);
        }
        const int runs=im111_mode==1?2:im111_mode==4?12:1;
        for(int i=0;i<runs;++i){
            const int which=(i/6)^(node%2);
            const int arm=im111_mode==4?((i%6==1 || i%6==3)?2+which:1):
                          im111_mode==1?2+i:im111_mode==5?1:im111_mode;
            auto &record=s.ops[node][i];
            int counts[4]={};
            if(verify) memset(result+ith*(total/2),255,total/2*sizeof(float));
            ggml_barrier(params->threadpool);
            const int64_t begin=im110_ns();
            ggml_barrier(params->threadpool);
            const int64_t active=im110_ns();
            evaluate(arm,counts);
            const int64_t finish=im110_ns();
            ggml_barrier(params->threadpool);
            record[0]=arm;record[1]=begin;record[2]=active;record[3]=finish;
            for(int j=1;j<=3;++j) record[j+3]=counts[j];
            if(verify){
                record[7]=total/2;
                for(int j=ith*(total/2);j<(ith+1)*(total/2);j++){
                    record[8]+=memcmp(im111_ref+j,result+j,sizeof(float))!=0;
                    record[9]+=!std::isfinite(result[j]) || !std::isfinite(im111_ref[j]);
                }
            }
            ggml_barrier(params->threadpool);
        }
"""


def generate(raw, plan):
    helpers = recipe.emit(plan).decode()

    def inject(text):
        text = build.native.inject(text, build.QUANT, split.guard() + build.QUANT)
        key = "        // compute each matrix multiplication in sequence"
        text = build.native.inject(
            text, key, "        auto evaluate = [&](int arm,int *counts){\n" + key
        )
        mark = "            for (int ir1 = 0; ir1 < nr1; ir1++) {"
        return (
            build.native.inject(text, mark, REUSE + mark) + "\n        };\n" + MEASURE
        )

    output = build.patch(raw, HEADER, inject).decode()
    anchor = "class tensor_traits_base : public ggml::cpu::tensor_traits {"
    return build.native.inject(output, anchor, helpers + anchor).encode()


PROGRAM = """import json,subprocess,sys
from pathlib import Path
from lab.portable_gpu.dream_native_cpu import _compile
run=subprocess.run
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if sys.argv[1]=='checked' else []
def compiler(args, **kw):
    if args[0]!='/usr/bin/c++': raise ValueError('bad compiler')
    args=['/usr/bin/g++',*['-std=gnu++20' if t=='-std=gnu++17' else t for t in args[1:]],*san]
    return run(args,**kw)
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),Path('/out'),'repack.cpp',Path('/input').read_bytes())))"""


def compile_one(src, native, stock, out, plan, checked):
    unit = out.with_suffix(".source")
    code = generate((native / "ggml/src/ggml-cpu/repack.cpp").read_bytes(), plan)
    with unit.open("xb") as f:
        f.write(code)
    out.mkdir(mode=0o700)
    then = time.monotonic_ns()
    run = box.execute(
        src,
        {"/native": native, "/build": stock, "/input": unit},
        ["-c", PROGRAM, "checked" if checked else "release"],
        out,
        timeout=210,
    )
    elapsed = time.monotonic_ns() - then
    doc = json.loads(run.stdout)
    lib = out / "bin/libggml-cpu.so.1"
    need(
        lib.resolve() == lib
        and sha(lib.read_bytes()) == doc["binary"]
        and doc["objects"] == build.native.OBJ_HASH
        and doc["source"] == sha(code),
        "unbound build",
    )
    return {
        **doc,
        "elapsed_ns": elapsed,
        "sanitizer": checked,
        "cpp": sha(recipe.emit(plan)),
    }
