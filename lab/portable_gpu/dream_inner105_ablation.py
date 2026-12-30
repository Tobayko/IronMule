"""One bounded operand materialization diagnostic after the live-pair veto."""

import ctypes as C
import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_inner105_codegen as gen
from . import dream_inner105_family as family
from . import dream_inner105_profile as base
from . import dream_inner105_run as runner
from .dream_match import need

SEED = 10597
# Each projection gets both controls and both orders against both references.
ORDER = ("ABA", "BAA")
ROWS = 8192
TOKENS = 110
BLOCKS = 64
CAPTURE = r"""
static constexpr int columns=8192, steps=64, prompts=110;
struct im105_data {
    std::vector<block_q8_0> a,b;
    std::vector<float> reference;
};
static im105_data im105_saved[4];
static int im105_captures=0;
struct alignas(64) im105_input {
    __m512i v;
    __m512 delta;
    __m512i bias;
};
static_assert(sizeof(im105_input)==192);
static NOINLINE void im105_pack(const block_q8_0 *b,im105_input *dest) {
    for(int j=0;j<prompts;j+=2) for(int l=0;l<steps;++l) {
        const auto &x=b[j*steps+l], &y=b[(j+1)*steps+l];
        const auto v=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)x.qs)),_mm256_loadu_si256((const __m256i*)y.qs),1);
        const auto delta=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(unhalf(x.d)),_mm512_set1_ps(unhalf(y.d)));
        const auto bias=_mm512_sub_epi32(_mm512_setzero_si512(),_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_set1_epi8(-128),v));
        dest[(j/2)*steps+l]={v,delta,bias};
    }
}
"""

TAP = r"""
        if(mode==0 && params->nth==2 && lda==steps && ldb==steps && ldc==columns &&
           m==columns && k==steps && n==prompts) {
            tb.matmul(m,n);
            ggml_barrier(params->threadpool);
            if(params->ith==0) {
                GGML_ASSERT(im105_captures<4);
                auto &snap=im105_saved[im105_captures++];
                auto left=static_cast<const block_q8_0*>(A);
                auto right=static_cast<const block_q8_0*>(B);
                auto gold=static_cast<const float*>(C);
                snap.a.assign(left,left+m*k);
                snap.b.assign(right,right+n*k);
                snap.reference.assign(gold,gold+m*n);
            }
            ggml_barrier(params->threadpool);
            return true;
        }
"""

PROBE = r"""
extern "C" int im105_count() { return im105_captures; }
extern "C" int im105_probe(int index,int mode,int64_t *report) {
    if(im105_captures!=4 || index<0 || index>=4 || mode<0 || mode>2) return -1;
    auto &source=im105_saved[index];
    auto *a=source.a.data(), *b=source.b.data();
    std::vector<float> tmp(columns*prompts,NAN);
    std::vector<im105_input> packed((prompts/2)*steps);
    float *c=tmp.data();
    const auto t=im105_clock();
    if(mode==0) {
        tinyBLAS_Q0_AVX<block_q8_0,block_q8_0,float> stock{
            steps,a,steps,b,steps,c,columns,0,1};
        stock.matmul(columns,prompts);
    } else {
        if(!im105_supported(b,steps,steps,prompts)) return -2;
        if(mode==2) im105_pack(b,packed.data());
    }
    const auto mid=im105_clock();
    if(mode==1) im105_run(a,b,c,steps,steps,columns,steps,prompts,0,columns);
    if(mode==2) im105_packed(a,packed.data(),c,steps,steps,columns,steps,prompts,0,columns);
    const auto end=im105_clock();
    report[0]=mode==0?0:mid-t;
    report[1]=mode==0?end-t:end-mid;
    for(int i=0;i<columns*prompts;i++)
        if(!std::isfinite(c[i]) || std::bit_cast<uint32_t>(c[i])!=std::bit_cast<uint32_t>(source.reference[i])) return -3;
    return columns*prompts;
}
"""


def materialize(text):
    # Reuse the exact emitted arithmetic graph. Hoist only the input loads,
    # conversion of the two scales and signed-byte correction.
    start = text.index("static inline void im105_tile_1")
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    body = text[start : text.index(anchor)]
    body = body.replace("im105_run(", "im105_packed(").replace(
        "im105_tile_", "im105_staged_"
    )
    body = body.replace("const block_q8_0 *b,", "const im105_input *b,").replace(
        "b+j*ldb", "b+(j/2)*ldb"
    )
    changed = []
    count = 0
    lines = iter(body.splitlines())
    for line in lines:
        if line.startswith("const auto &x=b["):
            j = int(line.split("[")[1].split("*")[0])
            need(j % 2 == 0, "unaligned paired input")
            for key in ("v", "delta", "bias"):
                need(
                    next(lines).startswith(f"const auto {key}="),
                    "unexpected input flow",
                )
            changed.append(f"const auto &[v,delta,bias]=b[{j // 2}*ldb+l];")
            count += 1
        else:
            changed.append(line)
    need(count == 10 and body.count("im105_staged_") == 8, "wrong microtile census")
    joined = "\n".join(changed)
    text = base.build.inject(text, anchor, CAPTURE + joined + PROBE + anchor)
    mode = "        const int mode=im105_mode;"
    return base.build.inject(text, mode, mode + TAP).encode()


def compile_probe(src, native, stock, out, records, flags, expected):
    raw = (native / "ggml/src/ggml-cpu" / gen.UNIT).read_bytes()
    source = gen.generate(raw, records, flags)
    need(sha(source) == expected, "different baseline")
    data = materialize(source.decode())
    with out.with_suffix(".source").open("xb") as file:
        file.write(data)
    out.mkdir(mode=0o700)
    program = """import sys,subprocess,json
from pathlib import Path
from lab.portable_gpu.dream_native_cpu import _compile
original=subprocess.run
def compiler(args,**kwargs):
    if args[0]!='/usr/bin/c++': raise ValueError('toolchain')
    flags=['-std=gnu++20' if x=='-std=gnu++17' else x for x in args[1:]]
    return original(['/usr/bin/g++',*flags],**kwargs)
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),Path('/out'),'llamafile/sgemm.cpp',Path('/input').read_bytes())))"""
    before = base.clock()
    run = runner.execute(
        src,
        {"/native": native, "/build": stock, "/input": out.with_suffix(".source")},
        ["-c", program],
        out,
    )
    info = json.loads(run.stdout)
    elapsed = base.clock() - before
    binary = out / "bin/libggml-cpu.so.1"
    need(
        binary.resolve() == binary
        and info["source"] == sha(data)
        and info["unit"] == gen.UNIT
        and info["objects"] == base.build.OBJ_HASH
        and sha(binary.read_bytes()) == info["binary"],
        "ablation binary",
    )
    return {**info, "elapsed_ns": elapsed}


def schedule():
    for layer in range(4):
        for ref in (0, 1) if layer % 2 == 0 else (1, 0):
            for order in ORDER:
                for arm in order:
                    yield layer, ref, arm, ref if arm == "A" else 2


def assess(rows):
    result = []
    for row, item in zip(rows, schedule(), strict=True):
        need(
            encode(row[:4]) == encode(list(item)) and len(row) == 7,
            "wrong ablation schedule",
        )
        _, _, _, mode, pre, dot, count = row
        need(
            all(type(v) is int for v in (pre, dot, count))
            and (pre == 0 if mode == 0 else pre > 0)
            and dot > 0
            and pre + dot < 120_000_000_000
            and count == ROWS * TOKENS,
            "incomplete comparison",
        )
    for offset in range(0, len(rows), 3):
        triple = rows[offset : offset + 3]
        a, b, aa = triple if triple[0][2] == "A" else [triple[1], triple[0], triple[2]]
        result.append(
            {
                "layer": a[0],
                "reference": a[1],
                "net_faster": sum(b[4:6]) < min(sum(a[4:6]), sum(aa[4:6])),
                "compute_faster": b[5] < min(a[5], aa[5]),
            }
        )
    return {
        "contrasts": result,
        "all_net": all(v["net_faster"] for v in result),
        "verified_values": sum(r[6] for r in rows),
        "packed_bytes": TOKENS // 2 * BLOCKS * 192,
        "inference_gain": None,
        "adopt": False,
    }


def measure(binary):
    model, identity = base.setup(binary)
    impl = C.CDLL("/libexec/libggml-cpu.so.1")
    impl.im105_probe.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_int64)]
    impl.im105_probe.restype = C.c_int
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        e.prefill_batch = True
        base.prior.old.check(e)
        ids = family.pair(tok, SEED, 55)
        jobs = [base.trace.gg.Job(x.copy(), 1) for x in ids]
        served = e.run(jobs, admit=None)
        need(
            len(served) == 2
            and all(j.reason == "length" and len(j.tokens) == 1 for j in served)
            and impl.im105_count() == 4,
            "activation capture",
        )
    # Release the engine before replay. Work on one CPU thread from private
    # copies. Neither weights nor activations leave this process.
    import os

    os.sched_setaffinity(0, {0})
    measurements = []
    for layer, ref, arm, mode in schedule():
        stats = (C.c_int64 * 2)()
        checked = impl.im105_probe(layer, mode, stats)
        need(checked == ROWS * TOKENS, "reference mismatch")
        measurements.append([layer, ref, arm, mode, *stats, checked])
    return {
        "identity": identity,
        "seed": SEED,
        "replay_cores": [0],
        "inputs": base.prior.panel.receipt(ids),
        "rows": measurements,
        "assessment": assess(measurements),
    }


if __name__ == "__main__":
    print(encode(measure(sys.argv[1])).decode())
