"""Synthesize paired-output Q8_0 programs from a checked CPU attribution.

This is a finite integer and FP32 lowering. It has no compiler, driver,
network, storage or adoption authority. It never accepts source fragments.
"""

import itertools
from dataclasses import asdict, dataclass

from ironmule._experience_store import encode, sha

from .dream_match import need

REQUIRES = frozenset(
    [
        "avx512f",
        "avx512bw",
        "avx512dq",
        "avx512vl",
        "avx512_vnni",
        "avx2",
        "f16c",
        "fma",
    ]
)
PARENT = "1a558052df12bb13fb2dd931408373200d6c728991a2397666cf940ca2de1fbf"
TARGET = "dense_2048_8192"
UNIT = "llamafile/sgemm.cpp"


@dataclass(frozen=True, order=True)
class Program:
    pairs: int
    columns: int
    interleave: bool
    offset_weights: bool
    preload: bool = True

    def __post_init__(self):
        need(
            type(self.pairs) is int
            and self.pairs in (1, 2, 4)
            and type(self.columns) is int
            and 2 <= self.columns <= 10
            and all(
                type(v) is bool
                for v in (self.interleave, self.offset_weights, self.preload)
            )
            and self.accumulators >= 6
            and self.registers <= 32,
            "unsupported or spilling dataflow",
        )

    @property
    def accumulators(self):
        return self.pairs * self.columns

    @property
    def registers(self):
        # Keep the entire partial sum across depth. Reserve two temporaries.
        left = 2 if self.offset_weights else 3
        right = 5 - left
        return self.accumulators + self.pairs * left + right + 2

    @property
    def name(self):
        return "d_" + sha(encode(asdict(self)))[:16]

    def footprint(self):
        """Useful bytes of the streams consumed by a tile, excluding padding."""
        vector = 64 if self.interleave and self.preload else 32
        weights = 72 if self.offset_weights else 136
        activation = 4 + vector * (1 + int(self.offset_weights))
        return 64 * (self.pairs * weights + self.columns * activation)

    def changes(self, other):
        return tuple(k for k in asdict(self) if getattr(self, k) != getattr(other, k))


def universe():
    values = []
    for args in itertools.product(
        (1, 2, 4), range(2, 11), (False, True), (False, True), (False, True)
    ):
        if not args[2] and not args[4]:
            continue  # half-vector loads already broadcast directly from 32 bytes
        try:
            values.append(Program(*args))
        except ValueError:
            continue
    return tuple(values)


def propose(memory, report, isa):
    need(
        sha(encode(memory)) == PARENT
        and sha(encode(report) + b"\n") == memory["trial"]
        and report["next"] == TARGET
        and report["confirmed_on_other_workloads"]
        and not any(
            report[k] for k in ("adopt", "hardware_limit", "g2", "cause_confirmed")
        ),
        "untrusted target",
    )
    room = report["groups"]
    if not REQUIRES <= set(isa):
        return {"action": "pause", "reason": "local_isa", "adopt": False}
    # Require two different aspect ratios with a full 2 x 2 layout/correction
    # ablation, matched accumulator counts, and two free registers for spills.
    sets = {}
    for candidate in universe():
        if candidate.preload and candidate.registers <= 30:
            key = (candidate.pairs, candidate.columns)
            sets.setdefault(key, []).append(candidate)
    valid = {k: v for k, v in sets.items() if len(v) == 4}
    pairs = [
        (x, y)
        for x, y in itertools.combinations(sorted(valid), 2)
        if x[0] * x[1] == y[0] * y[1]
    ]
    need(bool(pairs), "no matched interventions")
    x, y = max(pairs, key=lambda v: (v[0][0] * v[0][1], v[1][0], v[0]))
    plans = valid[x] + valid[y]
    return {
        "action": "isolated_factorial",
        "from": PARENT,
        "required_isa": sorted(REQUIRES),
        "programs": [asdict(v) for v in plans],
        "footprints": [v.footprint() for v in plans],
        "origin": "paired_output_integer_and_scale_dataflow",
        "hypothesis": "sharing_signed_inputs_between_output_rows_beats_upstream",
        "matched_registers": plans[0].accumulators,
        "opportunity": {
            k: room[k]["scenario"][TARGET] for k in ("55", "55_26", "149", "sixteen")
        },
        "training_labels": 0,
        "adopt": False,
    }


def tile(p):
    """Emit the register schedule and preserve the original eight-lane fold."""
    need(type(p) is Program, "untrusted program")
    lines = []
    add = lines.append
    add(
        f"static NOINLINE void {p.name}_tile(const Left &x,const Data &y,float *c,int base,int j,int n){{"
    )
    for a, b in itertools.product(range(p.pairs), range(p.columns)):
        add(f"__m512 z{a}_{b}=_mm512_setzero_ps();")
    add("for(int l=0;l<K;++l){")
    for a in range(p.pairs):
        i = f"l*{p.pairs}+{a}"
        add(f"const auto x{a}=x.q[{i}];")
        if p.interleave:
            add(
                f"const auto dx{a}=_mm512_castsi512_ps(_mm512_set1_epi64(std::bit_cast<int64_t>(x.d[{i}])));"
            )
        else:
            add(
                f"const auto dx{a}=_mm512_mask_blend_ps(0xff00,_mm512_set1_ps(x.d[{i}][0]),_mm512_set1_ps(x.d[{i}][1]));"
            )
        if not p.offset_weights:
            add(f"const auto bx{a}=x.bias[{i}];")
    for b in range(p.columns):
        add("{")
        add(f"const int i=j*K+l*{p.columns}+{b};")
        expanded = p.interleave and p.preload

        def read(k, expanded=expanded):
            if expanded:
                return f"y.wide_{k}[i]"
            value = f"y.{k}[i]"
            return (
                f"duplicate({value})"
                if p.interleave
                else f"_mm512_broadcast_i64x4({value})"
            )

        add("const auto q=" + read("q") + ";")
        add("const auto dy=_mm512_set1_ps(y.d[i]);")
        if p.offset_weights:
            add("const auto by=" + read("bias") + ";")
        for a in range(p.pairs):
            args = f"by,x{a},q" if p.offset_weights else f"bx{a},q,x{a}"
            add(f"const auto v{a}=_mm512_cvtepi32_ps(_mm512_dpbusd_epi32({args}));")
            add(f"z{a}_{b}=_mm512_fmadd_ps(_mm512_mul_ps(dx{a},dy),v{a},z{a}_{b});")
        add("}")
    add("}")
    for b in range(p.columns):
        add(f"if(j+{b}<n){{")
        for a in range(p.pairs):
            add(
                f"write_pair<{str(p.interleave).lower()}>(c+(j+{b})*M+base+{2 * a},z{a}_{b});"
            )
        add("}")
    add("}")
    return "\n".join(lines)


def emit(p):
    need(type(p) is Program and p in universe(), "unsupported plan")
    a, b = p.pairs, p.columns
    lines = [
        tile(p),
        f"static NOINLINE void {p.name}(const block_q8_0 *w,const block_q8_0 *input,float *out,int n,int t,Times &cost){{",
        "Data &y=storage[t]; Left &x=y.left;",
        f"for(int j=0;j<n;j+={b}) for(int l=0;l<K;++l) for(int col=0;col<{b};++col){{",
        f"const int i=j*K+l*{b}+col;",
        "const auto &v=input[(j+col<n?j+col:n-1)*K+l];",
        "const auto q=_mm256_loadu_si256((const __m256i*)v.qs);",
        "y.d[i]=unhalf(v.d);",
    ]
    add = lines.append
    wide = p.interleave and p.preload
    prefix = "y.wide_" if wide else "y."

    def store(key, expr):
        val = f"duplicate({expr})" if wide else expr
        add(prefix + key + f"[i]={val};")

    if p.offset_weights:
        store("q", "q")
        store("bias", "bias256(q)")
    else:
        store("q", "_mm256_xor_si256(q,_mm256_set1_epi8(-128))")
    add("}")
    add("cost.prepared=mono();")
    add(f"for(int i=t*(M/2); i<(t+1)*(M/2); i+={2 * a}){{")
    add(f"for(int l=0;l<K;++l) for(int row=0;row<{a};++row){{")
    add(f"const int dst=l*{a}+row;")
    add("const auto &u=w[(i+2*row)*K+l],&v=w[(i+2*row+1)*K+l];")
    add(
        "const auto raw=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)u.qs)),_mm256_loadu_si256((const __m256i*)v.qs),1);"
    )
    add("const auto q=" + ("alternate(raw)" if p.interleave else "raw") + ";")
    add("x.d[dst][0]=unhalf(u.d);x.d[dst][1]=unhalf(v.d);")
    if p.offset_weights:
        add("x.q[dst]=_mm512_xor_si512(q,_mm512_set1_epi8(-128));")
    else:
        add("x.q[dst]=q; x.bias[dst]=bias512(q);")
    add("}")
    add(f"for(int j=0;j<n;j+={b}) {p.name}_tile(x,y,out,i,j,n);")
    add(f"cost.rows+={2 * a}; cost.tiles+=(n+{b - 1})/{b};")
    add("}")
    add("}")
    return "\n".join(lines)
