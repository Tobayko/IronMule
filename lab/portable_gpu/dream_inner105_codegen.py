"""Generate an x86 Q8_0 microkernel for the replicated CPU bottleneck only."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_inner105_family as family
from . import dream_inner105_profile as base
from . import dream_inner105_run as controller
from .dream_match import need

UNIT = "llamafile/sgemm.cpp"
PIN = "3495de6808f67be3aba178788399c142cfc18e8f15822038dae1c54044bd58e2"


def plan(records, flags):
    diagnosis = family.decide(records)
    need(diagnosis["candidate_family"] == family.FAMILY, "family unresolved")
    isa = {
        "avx512_vnni",
        "avx512f",
        "avx512bw",
        "avx512dq",
        "avx512vl",
        "f16c",
        "fma",
        "avx2",
    }
    need(isa <= set(flags), "no exact SIMD path")
    shapes = diagnosis["profiles"][0]["shapes"]

    # One register holds two independent eight-lane reductions. Reserve
    # temporaries for broadcasts, correction, scale and converted products.
    def cost(i, j):
        return (i + 2 * j) / (i * 2 * j), -i * j, -i

    choices = [
        (i, j)
        for i in range(1, 9)
        for j in range(1, 9)
        if i * j + 2 * i + 8 <= 32 and all(m % (2 * i) == 0 for k, m, c in shapes)
    ]
    rows, pairs = min(choices, key=lambda args: cost(*args))
    share = median(x["pair_share"] for x in diagnosis["profiles"])
    # Estimate only the component affected by the new dot-product layout.
    # Sign handling, packing cost and memory stalls are not identified here.
    return {
        "rows": rows,
        "pairs": pairs,
        "register_budget": 32,
        "evaluated_layouts": len(choices),
        "target_shapes": shapes,
        "isa": sorted(isa),
        "input_digest": sha(encode(records)),
        "source_pin": PIN,
        "language": "C++20",
        "model": "assume 20 percent less time in eligible operations",
        "predicted_pair_fraction_saved": share * 0.20,
        "independent_transfer": None,
        "adopt": False,
        "launch_authorized": False,
    }


def _tile(rows, pairs):
    """Emit the data flow, with no numerical reassociation across blocks."""
    lines = []

    def add(text):
        lines.append(text)

    add(
        f"static inline void im105_tile_{pairs}(const block_q8_0 *a,const block_q8_0 *b,float *c,int lda,int ldb,int ldc,int k) {{"
    )
    for j in range(pairs):
        for i in range(rows):
            add(f"__m512 z{i}_{j}=_mm512_setzero_ps();")
    add("for (int l=0;l<k;++l) {")
    for i in range(rows):
        add(f"const auto &w{i}=a[{i}*lda+l];")
        add(
            f"const __m512i a{i}=_mm512_xor_si512(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)w{i}.qs)),_mm512_set1_epi8(-128));"
        )
        add(f"const __m512 d{i}=_mm512_set1_ps(unhalf(w{i}.d));")
    for j in range(pairs):
        add("{")
        add(f"const auto &x=b[{2 * j}*ldb+l], &y=b[{2 * j + 1}*ldb+l];")
        add(
            "const auto v=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)x.qs)),_mm256_loadu_si256((const __m256i*)y.qs),1);"
        )
        add(
            "const auto delta=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(unhalf(x.d)),_mm512_set1_ps(unhalf(y.d)));"
        )
        add(
            "const auto bias=_mm512_sub_epi32(_mm512_setzero_si512(),_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_set1_epi8(-128),v));"
        )
        for i in range(rows):
            add(
                f"z{i}_{j}=_mm512_fmadd_ps(_mm512_mul_ps(d{i},delta),_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias,a{i},v)),z{i}_{j});"
            )
        add("}")
    add("}")
    for j in range(pairs):
        for i in range(rows):
            add(f"c[{2 * j}*ldc+{i}]=hsum(_mm512_castps512_ps256(z{i}_{j}));")
            add(f"c[{2 * j + 1}*ldc+{i}]=hsum(_mm512_extractf32x8_ps(z{i}_{j},1));")
    add("}")
    return "\n".join(lines)


HEADER = r"""
#include <bit>
#include <vector>
#include <ctime>
#include <cmath>
#if !defined(__AVX512VNNI__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__)
#error Missing VNNI
#endif
struct alignas(64) im105_log {
    int64_t calls, changed, verified, mismatch, fallback, ns, values, nonfinite;
};
static im105_log im105_stats[2];
static int im105_mode=0;
extern "C" int im105_begin(int mode) {
    if(im105_mode || mode<1 || mode>3) return 0;
    for(auto &x : im105_stats) x={};
    im105_mode=mode;
    return 1;
}
extern "C" const im105_log *im105_end() {
    im105_mode=0;
    return im105_stats;
}
static inline int64_t im105_clock() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
// The old signed-byte negate wraps at -128. Preserve that path intact.
static bool im105_supported(const block_q8_0 *b,int ldb,int k,int n) {
    for(int j=0;j<n;++j) for(int l=0;l<k;++l)
        if(_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256((const __m256i*)b[j*ldb+l].qs),_mm256_set1_epi8(-128)))) return false;
    return true;
}
"""

DISPATCH = r"""
        const int mode=im105_mode;
        if(!mode || params->nth!=2 || n<32 || n>192 || n%2 ||
           !(SHAPES) || lda!=k || ldb!=k || ldc!=m) {
            tb.matmul(m,n);
            return true;
        }
        auto &report=im105_stats[params->ith];
        report.calls++;
        const auto start=im105_clock();
        auto a=static_cast<const block_q8_0 *>(A);
        auto b=static_cast<const block_q8_0 *>(B);
        auto c=static_cast<float *>(C);
        const int lo=params->ith*(m/2), hi=lo+m/2;
        report.values+=(hi-lo)*n;
        if(mode==1) {
            tb.matmul(m,n);
        } else if(!im105_supported(b,ldb,k,n)) {
            report.fallback++;
            tb.matmul(m,n);
        } else {
            // In verification mode, compare with every stock output, in
            // private storage. Never consume a candidate result in this mode.
            std::vector<float> scratch;
            if(mode==3) {
                tb.matmul(m,n);
                ggml_barrier(params->threadpool);
                scratch.assign(m*n,NAN);
            }
            float *dest=mode==3?scratch.data():c;
            im105_run(a,b,dest,lda,ldb,ldc,k,n,lo,hi);
            report.changed++;
            if(mode==3) {
                for(int j=0;j<n;++j) for(int i=lo;i<hi;++i) {
                    const int x=j*ldc+i;
                    report.verified++;
                    report.nonfinite+=!std::isfinite(dest[x]) || !std::isfinite(c[x]);
                    report.mismatch+=std::bit_cast<uint32_t>(c[x])!=std::bit_cast<uint32_t>(dest[x]);
                }
            }
        }
        report.ns+=im105_clock()-start;
        return true;
"""


def generate(raw, records, flags):
    need(sha(raw) == PIN, "changed SGEMM source")
    choice = plan(records, flags)
    rows = choice["rows"]
    pairs = choice["pairs"]
    functions = [_tile(rows, j) for j in range(1, pairs + 1)]
    body = [
        "static NOINLINE void im105_run(const block_q8_0 *a,const block_q8_0 *b,float *c,int lda,int ldb,int ldc,int k,int n,int lo,int hi) {",
        f"for(int i=lo;i<hi;i+={rows}) {{",
        "int j=0;",
        f"for(;j+{2 * pairs}<=n;j+={2 * pairs}) im105_tile_{pairs}(a+i*lda,b+j*ldb,c+j*ldc+i,lda,ldb,ldc,k);",
        "switch(n-j) {",
    ]
    for j in range(1, pairs):
        body.append(
            f"case {2 * j}: im105_tile_{j}(a+i*lda,b+j*ldb,c+j*ldc+i,lda,ldb,ldc,k); break;"
        )
    body.append('case 0: break; default: GGML_ABORT("invalid tail"); } } }')
    definitions = "\n".join([HEADER, *functions, *body])
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    text = base.build.inject(raw.decode(), anchor, definitions + "\n" + anchor)
    dispatch = "tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float> tb{"
    need(text.count(dispatch) == 1, "unknown Q8 dispatch")
    prefix, suffix = text.split(dispatch)
    call = "        tb.matmul(m, n);\n        return true;"
    need(call in suffix[:215], "wrong specialization")
    shapes = " || ".join(
        f"(m=={m} && k=={k // 32})" for k, m, _ in choice["target_shapes"]
    )
    return (
        prefix + dispatch + suffix.replace(call, DISPATCH.replace("SHAPES", shapes), 1)
    ).encode()


def compile_candidate(src, native, stock, out, records, flags, *, sanitize=False):
    """Compile the selected change in a separate mount namespace."""
    raw = (native / "ggml/src/ggml-cpu" / UNIT).read_bytes()
    data = generate(raw, records, flags)
    input_file = out.with_suffix(".source")
    with input_file.open("xb") as f:
        f.write(data)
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
    before = base.clock()
    run = controller.execute(
        src,
        {"/native": native, "/build": stock, "/input": input_file},
        ["-c", program, "checked" if sanitize else "plain"],
        out,
    )
    info = controller.json.loads(run.stdout)
    elapsed = base.clock() - before
    binary = out / "bin/libggml-cpu.so.1"
    need(
        binary.resolve() == binary
        and info["source"] == sha(data)
        and info["unit"] == UNIT
        and info["objects"] == base.build.OBJ_HASH
        and sha(binary.read_bytes()) == info["binary"],
        "candidate build",
    )
    return {**info, "elapsed_ns": elapsed, "sanitizer": sanitize}
