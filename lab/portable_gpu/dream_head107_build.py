"""Instrument one actual GGML operation. Only build inside the private runner."""

import json
import time

from ironmule._experience_store import sha

from . import dream_head107_codegen as gen
from . import dream_inner105_run as box
from .dream_match import need

native = box.profile.build
HARNESS = r"""
extern void im107_project(int,int,int,const void*,const void*,float*);
static int im107_mode=0, im107_width=0, im107_count=0;
static int64_t im107_log[6][6];
static float im107_ref[248320*16];
static int64_t im107_clock(void){
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) abort();
    return t.tv_sec*(int64_t)1000000000+t.tv_nsec;
}
int im107_open(int mode,int n){
    if(im107_mode || mode<1 || mode>4 || n<2 || n>16) return 0;
    im107_width=n; im107_count=0;
    memset(im107_log,0,sizeof(im107_log));
    im107_mode=mode;
    return 1;
}
int im107_close(int64_t *out){
    if(!im107_mode) return -1;
    im107_mode=0;
    memcpy(out,im107_log,sizeof(im107_log));
    return im107_count;
}
static void im107_new(const struct ggml_compute_params *p,struct ggml_tensor *dst){
    const int n=im107_width, id=p->ith;
    block_q8_K *y=(block_q8_K*)p->wdata;
    GGML_ASSERT(p->wsize>=n*8*sizeof(block_q8_K));
    for(int j=id;j<n;j+=2){
        const float *row=(const float*)((const char*)dst->src[1]->data+j*dst->src[1]->nb[1]);
        quantize_row_q8_K(row,y+j*8,2048);
    }
    ggml_barrier(p->threadpool);
    im107_project(n,id*124160,(id+1)*124160,dst->src[0]->data,y,dst->data);
}
void ggml_compute_forward_mul_mat(const struct ggml_compute_params *p,struct ggml_tensor *dst) {
    const struct ggml_tensor *a=dst->src[0], *b=dst->src[1];
    if(!im107_mode || a->type!=GGML_TYPE_Q6_K || a->ne[1]!=248320){
        im107_stock(p,dst);
        return;
    }
    const int n=im107_width;
    GGML_ASSERT(p->nth==2 && (p->ith==0 || p->ith==1) && !p->use_ref &&
        !a->extra && a->ne[0]==2048 && ggml_is_contiguous(a) && ggml_is_matrix(a) &&
        b->type==GGML_TYPE_F32 && b->ne[0]==2048 && b->ne[1]==n && b->nb[0]==sizeof(float) && ggml_is_matrix(b) &&
        dst->type==GGML_TYPE_F32 && dst->ne[0]==248320 && dst->ne[1]==n && ggml_is_contiguous(dst) && ggml_is_matrix(dst));
    const int id=p->ith, total=n*248320;
    const int verify=im107_mode==1 || im107_mode==3;
    float *result=(float*)dst->data;
    if(verify){
        im107_stock(p,dst);
        ggml_barrier(p->threadpool);
        if(id==0) memcpy(im107_ref,result,total*sizeof(float));
        ggml_barrier(p->threadpool);
    }
    const int trials=im107_mode==3?6:1;
    const int arms[6]={1,2,1,2,1,1};
    for(int i=0;i<trials;i++){
        const int arm=im107_mode==3 ? arms[i] : (im107_mode==4?1:2);
        // Poison each output before the isolated measurement. Check all writes.
        if(verify) memset(result+id*(total/2),255,(total/2)*sizeof(float));
        ggml_barrier(p->threadpool);
        int64_t before=id==0 ? im107_clock() : 0;
        ggml_barrier(p->threadpool);
        if(arm==1) im107_stock(p,dst);
        else im107_new(p,dst);
        ggml_barrier(p->threadpool);
        if(id==0){
            int64_t *out=im107_log[i];
            out[0]=arm; out[1]=im107_clock()-before;
            out[2]=total;
            if(verify){
                out[3]=total;
                for(int j=0;j<total;j++){
                    out[4]+=memcmp(result+j,im107_ref+j,sizeof(float))!=0;
                    out[5]+=!isfinite(result[j]) || !isfinite(im107_ref[j]);
                }
            }
            im107_count++;
        }
        ggml_barrier(p->threadpool);
    }
}
"""


def inject(raw):
    need(sha(raw) == native.CPU, "unverified GGML")
    original = "void ggml_compute_forward_mul_mat(\n"
    text = native.inject(raw.decode(), original, "static void im107_stock(\n")
    return (text + HARNESS).encode()


PROGRAM = """import json,subprocess,sys
from pathlib import Path
from lab.portable_gpu.dream_native_cpu import _compile, FLAGS
root=Path('/native/ggml/src')
out=Path('/out')
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if sys.argv[1]=='check' else []
run=subprocess.run
run(['/usr/bin/g++','-std=gnu++20','-I'+str(root),*FLAGS,*san,'-c','/candidate.cpp','-o','/out/candidate.o'],check=True,timeout=90)
def compiler(args,**kw):
    if args[0]=='/usr/bin/cc':
        return run(['/usr/bin/gcc',*args[1:],*san],**kw)
    if args[0]=='/usr/bin/c++' and '-shared' in args:
        return run(['/usr/bin/g++',*args[1:],'/out/candidate.o',*san],**kw)
    raise ValueError('bad stage')
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),out,'ggml-cpu.c',Path('/harness.c').read_bytes())))"""


def compile_one(src, root, build, folder, recipe, sanitize):
    harness = inject((root / "ggml/src/ggml-cpu/ggml-cpu.c").read_bytes())
    candidate = gen.emit(recipe)
    for ext, data in ((".c", harness), (".cpp", candidate)):
        with folder.with_suffix(ext).open("xb") as file:
            file.write(data)
    folder.mkdir(mode=0o700)
    before = time.monotonic_ns()
    run = box.execute(
        src,
        {
            "/native": root,
            "/build": build,
            "/candidate.cpp": folder.with_suffix(".cpp"),
            "/harness.c": folder.with_suffix(".c"),
        },
        ["-c", PROGRAM, "check" if sanitize else "plain"],
        folder,
        timeout=200,
    )
    elapsed = time.monotonic_ns() - before
    info = json.loads(run.stdout)
    lib = folder / "bin/libggml-cpu.so.1"
    need(
        lib.resolve() == lib
        and info["source"] == sha(harness)
        and info["objects"] == native.OBJ_HASH
        and sha(lib.read_bytes()) == info["binary"],
        "build provenance",
    )
    return {**info, "cpp": sha(candidate), "elapsed_ns": elapsed, "sanitizer": sanitize}
