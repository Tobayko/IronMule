"""Generate and validate the bounded CPU intervention from the preceding study.

The scalar side of the control and the timing loop come from V267. Only the
generated functions receive additional ISA flags. Pack once outside steady
state and return the allocation, transpose and verification times separately.
"""

from itertools import product
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_header292 as header
from . import dream_vertical298 as data
from .dream_match import need

CONTROL = "5d3d88920e8a52acd92ee9d883f913257dfa8009e91af25dae2d9d2873fd3d08"
MANIFEST = "1142607ee8d11e1270e2674467dd1da57a28f8d496b9392530f4065a7d7ab6fa"
PARAMS = tuple(product((8, 16), ("madd", "dot"), (1, 4)))
LABELS = tuple(f"x{x}_{op}_{w}" for x, op, w in PARAMS)
ROUNDS = tuple(range(1, 10))
REQUIRED = frozenset(("avx2", "f16c", "avx512f", "avx512vl", "avx512bw", "avx512_vnni"))


def strategy(flags, previous, book):
    need(
        sha(encode(previous) + b"\n") == data.PRIOR
        and sha(encode(book) + b"\n") == MANIFEST
        and previous["groups"]["equal"]["M_vs_A"]["strict"] == 24
        and previous["groups"]["equal"]["PM_vs_M"]["any_loss"] > 0
        and previous["adopt"] is False,
        "unproven starting point",
    )
    if not REQUIRED.issubset(flags):
        return {"action": "pause", "reason": "missing_cpu_features", "permit": False}
    hist = [0] * 8
    for i in data.TRAIN:
        row = book["panels"][i]
        if row["tag"].startswith("equal-"):
            hist = [a + b for a, b in zip(hist, row["live"], strict=True)]
    occurrences = sum(i * n for i, n in enumerate(hist, 1))
    groups = sum(len(cover(i, 4)) * n for i, n in enumerate(hist, 1))
    need(occurrences == 18 * 110 * 8 and 0 < groups < occurrences, "no reuse")
    return {
        "action": "compare_isolated_only",
        "control": "M",
        "hypothesis": LABELS[-1],
        "arms": list(LABELS),
        "counts_by_tile_size": hist,
        "one_at_a_time": occurrences,
        "groups_of_up_to_four": groups,
        "horizontal_dot_reductions": 0,
        "horizontal_dot_reductions_control": 32 * 64 * occurrences,
        "adopt": False,
        "permit": False,
    }


def cover(n, bound):
    """Minimum number of full, power-of-two strips; prefer larger first."""
    need(
        type(n) is int and 0 <= n <= 8 and type(bound) is int and bound in (1, 4),
        "tail",
    )
    path = [[]]
    for size in range(1, n + 1):
        choices = [[w] + path[size - w] for w in (1, 2, 4) if w <= min(size, bound)]
        path.append(min(choices, key=lambda a: (len(a), -a[0])))
    return path[-1]


def lower_cover():
    lines = []
    for size in (4, 2, 1):
        for limit in (4, 1):
            for n in range(1, 9):
                tail = cover(n, limit)
                need(sum(tail) == n and all(0 < x <= limit for x in tail), "slot loss")
                if size <= limit:
                    left = n - sum(x for x in tail if x > size)
                    need(tail.count(size) == left // size, "unexpected order")
        lines.append(
            f"if constexpr(limit>={size})while(pos+{size}<=live){{"
            f"strip<{size}>(bank,ys+pos,dst+pos,out);pos+={size};}}"
        )
    return "\n        ".join(lines)


def gather():
    def expr(group):
        pieces = []
        for src, offset, mask in group:
            need(-31 <= offset <= 0, "unsupported basis vector")
            reader = f"h{src}" if not offset else f"shift(h{src},{-offset})"
            pieces.append(f"mask({reader},0x{mask:08x})")
        while len(pieces) > 1:
            pieces[:2] = [f"merge({pieces[0]},{pieces[1]})"]
        return pieces[0]

    terms = header.lower(header.decoder.derive()["ops"])
    return "\n            ".join(
        f"const I {name}={expr(group)};"
        for name, group in zip(("s0", "s1", "m0", "m1"), terms, strict=True)
    )


def emit(rows, op, coefficients):
    need((rows, op, 1) in PARAMS, "unsupported CPU program")
    bits = 32 * rows
    prefix = f"_mm{bits}"
    isa = ["avx2", "f16c"]
    if rows == 16 or op == "dot":
        isa.extend(("avx512f", "avx512vl", "avx512bw"))
    if op == "dot":
        isa.append("avx512vnni")
        mac = f"{prefix}_dpbusd_epi32(acc,x,y)"
    else:
        mac = (
            f"{prefix}_add_epi32(acc,{prefix}_madd_epi16("
            f"{prefix}_maddubs_epi16(x,y),{prefix}_set1_epi16(1)))"
        )
    if rows == 16:
        casts = {
            "SHR": "_mm512_maskz_srli_epi32(0xffff,v,bits)",
            "FLOAT": "_mm512_maskz_cvtepi32_ps(0xffff,v)",
            "BASE": "_mm512_maskz_cvtph_ps(0xffff,_mm512_maskz_cvtepi32_epi16(0xffff,v))",
            "ROUND": "_mm512_maskz_cvtph_ps(0xffff,_mm512_maskz_cvtps_ph(0xffff,v,0))",
        }
    else:
        casts = {
            "SHR": "_mm256_srli_epi32(v,bits)",
            "FLOAT": "_mm256_cvtepi32_ps(v)",
            "BASE": "_mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_permute4x64_epi64("
            "_mm256_packus_epi32(v,v),0xd8)))",
            "ROUND": "_mm256_cvtph_ps(_mm256_cvtps_ph(v,0))",
        }
    dots = []
    for j in range(4):
        dots.append(f"if constexpr(count>{j}){{")
        dots.append(f"const U *b{j}=ys[{j}]+yoff+16+64*(pair%2)+4*piece;")
        for variable, nibble, offset in (("lo", "a", 0), ("hi", "b", 32)):
            dest = f"{variable}[{j}]"
            dots.append(f"{dest}=add({dest},{nibble},broadcast(b{j}+{offset}));")
        dots.append("}")
    program = Path(__file__).with_suffix(".cpp").read_text()
    for name, value in {
        **casts,
        "ISA": ",".join(isa),
        "SPACE": f"v{rows}_{op}",
        "BITS": str(bits),
        "ROWS": str(rows),
        "MAC": mac,
        "GATHER": coefficients,
        "DOTS": "\n                    ".join(dots),
        "COVER": lower_cover(),
    }.items():
        marker = f"@{name}@"
        need(marker in program, "missing lowering slot")
        program = program.replace(marker, value)
    need("@" not in program, "unresolved template")
    return program


PACK = r"""
    Bytes transposed;
    void prepare(int round) {
        const int before=sched_getcpu();
        Clock values[3][2]{};
        Clock wall=0,cpu=0;
        auto start=[&](){
            if(round){wall=ticks(CLOCK_MONOTONIC_RAW);cpu=ticks(CLOCK_THREAD_CPUTIME_ID);}
        };
        auto stop=[&](int slot){
            if(round){
                values[slot][1]=ticks(CLOCK_THREAD_CPUTIME_ID)-cpu;
                values[slot][0]=ticks(CLOCK_MONOTONIC_RAW)-wall;
            }
        };
        start();
        transposed.resize(weights.size());
        stop(0);
        start();
        for(size_t base=0;base<weights.size();base+=16*ROW)
            for(int w=0;w<ROW/4;w++)
                for(int r=0;r<16;r++)
                    std::memcpy(transposed.data()+base+64*w+r*4,
                                weights.data()+base+r*ROW+4*w,4);
        stop(1);
        start();
        for(size_t off=0;off<weights.size();off+=4){
            const auto group=off/(ROW*16),r=off/ROW%16,word=off%ROW/4;
            const size_t dst=((group*(ROW/4)+word)*16+r)*4;
            require(!std::memcmp(weights.data()+off,transposed.data()+dst,4));
        }
        Digest h;
        require(SHA256(transposed.data(),transposed.size(),h.data())==h.data());
        stop(2);
        const int after=sched_getcpu();
        int meta[]={before,after,int(weights.size()),int(transposed.size())};
        require(before>=0 && before==after);
        send(meta,sizeof meta);send(values,sizeof values);send(h.data(),h.size());
    }
"""


def generate():
    prior = header.decoder.generate()
    need(sha(prior) == CONTROL, "changed M")
    program = prior.decode()
    code = gather()
    variants = "\n".join(emit(rows, op, code) for rows, op, n in PARAMS if n == 1)
    kernels = ["execute<false,true,true>"] + [
        f"v{x}_{op}::compute<{w}>" for x, op, w in PARAMS
    ]
    # Keep the control implementation, clock, permutation and guards intact.
    begin = program.index("static constexpr Kernel kernels[]")
    end = program.index("static Clock ticks", begin)
    program = (
        program[:begin]
        + variants
        + "\nstatic constexpr Kernel kernels[]={"
        + ",".join(kernels)
        + "};\n"
        + program[end:]
    )
    start = program.index("constexpr int policy[5][2]")
    finish = (
        program.index(";", program.index("test(i,arm,order,step,role,policy", start))
        + 1
    )
    program = (
        program[:start]
        + "test(i,arm,order,step,role,role==1?arm:0);"
        + program[finish:]
    )
    for k, v in (
        ("COUNT=72", "COUNT=96"),
        ("prefix[0]==267", "prefix[0]==298"),
        (
            "int calls=0;\n    void read()",
            "int calls=0;\n" + PACK + "\n    void read()",
        ),
        (
            "kernel(p,weights.data(),",
            "kernel(p,variant?transposed.data():weights.data(),",
        ),
        ("variant%2?p.merged:p.active", "p.active"),
        ("IMT268.", "IMT299."),
        (
            "constexpr int multipliers[]={1,1,5,7,11,13}",
            "prepare(round);\n        constexpr int multipliers[]={1,1,5,7,11,13,17,19,23,25}",
        ),
        ("arm<6;arm++", "arm<9;arm++"),
        ("for(int j=0;j<5;j++){", "for(int j=0;j<8;j++){"),
        ("(j+round+pos)%5", "(j+round+pos)%8"),
        ("round?36:6", "round?57:9"),
        ("end[]={calls,268}", "end[]={calls,299}"),
        ("round<=5", "round<=9"),
    ):
        need(program.count(k) == 1, "worker drift")
        program = program.replace(k, v)
    return program.encode()
