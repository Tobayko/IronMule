"""Synthesize a Q4_K metadata gather by probing the pinned decoder on basis vectors.

Only the packed metadata mapping is inferred. Floating-point scale application
and half rounding are explicit parts of the fixed contract. This is bounded
program synthesis over shifts, masks and disjoint unions.
"""

from collections import defaultdict

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_tiles264 as old
from .dream_match import need

ROOT = "e741020f9090cbff77eef3daa680e952930c330de9480a3dd17238267049df60"
PANELS = 72
ARMS = ((0, 4), (0, 5), (3, 5), (2, 4), (4, 5))
LABELS = ("M_vs_A", "PM_vs_A", "PM_vs_PK", "M_vs_K", "PM_vs_M")
ROUNDS = (1, 2, 3, 4, 5)


def evidence(summary, assembly):
    equal = summary["groups"]["equal"]
    sparse = summary["groups"]["mixed_none"]
    need(
        sha(encode(summary) + b"\n") == ROOT
        and summary["counts"]["measured"] == 3240
        and sparse["count"] == 8
        and sparse["K"]["strict"] == 0
        and equal["PK"]["strict"] > equal["P"]["strict"],
        "different predecessor",
    )
    body = assembly.split(b"_ZL8togetherPKhPKS0_iPfi:\n")
    need(len(body) == 2, "missing grouped program")
    block = body[1].split(b"\t.cfi_endproc", 1)[0]
    head = block.split(b"\tvpmaddubsw", 1)[0]
    need(
        head.count(b"\tvcvtps2ph") == 2
        and head.count(b"\tvpextrw") == 2
        and head.count(b"\tvcvtsi2ssl") == 2
        and b"cmpq\t$8" in head,
        "incompatible metadata loop",
    )
    return {
        "predecessor": ROOT,
        "scalar_half_rounds_per_block": 16,
        "instruction_region": sha(head),
        "equal_PK": equal["PK"]["worst_ppm"]["median"],
        "sparse_K": sparse["K"]["worst_ppm"]["median"],
        "forecast": "M_reduces_median_worst_case_time_over_A_and_K_on_sparse_mixed_routes",
        "competing_explanations": [
            "register_spill",
            "low_fanout",
            "CPU_preemption",
            "order_sensitivity",
        ],
        "hardware_transfer": False,
    }


def target(data):
    """Ask the independent reader to decode many packed 96-bit inputs with unit factors."""
    need(
        type(data) is bytes and 0 < len(data) <= 4096 * 12 and not len(data) % 12,
        "bad probes",
    )
    probes = len(data) // 12
    raw = np.zeros((4096, 144), dtype=np.uint8)
    raw[:, :4] = [0, 60, 0, 60]
    raw[:probes, 4:16] = np.frombuffer(data, "u1").reshape(probes, 12)
    _, scales, mins = old.panels.oracle.decode(raw.tobytes(), 4)
    output = np.concatenate(
        [scales.reshape(-1, 8)[:probes], -mins.reshape(-1, 8)[:probes]], axis=1
    )
    need(
        np.all(output == output.astype("u1")) and np.max(output) < 64,
        "non-integer coefficient",
    )
    return output.astype("u1").tobytes()


def discover(outputs):
    """Group bits by word and displacement, using only the observed output map."""
    need(type(outputs) is bytes and len(outputs) == 96 * 16, "incomplete basis")
    groups = defaultdict(int)
    used = set()
    for i in range(96):
        bits = int.from_bytes(outputs[16 * i : 16 * (i + 1)], "little")
        need(bits.bit_count() == 1 and bits not in used, "probe is not a permutation")
        used.add(bits)
        tag = bits.bit_length() - 1
        need(tag % 8 < 6, "unexpected high coefficient")
        field, idx = divmod(tag, 64)
        word, pos = divmod(i, 32)
        groups[field, word, idx - pos] |= 1 << pos
    need(
        len(used) == 96
        and all(
            sum(mask.bit_count() for (_, k, _), mask in groups.items() if k == word)
            == 32
            for word in range(3)
        ),
        "input not covered",
    )
    return [
        [field, word, offset, mask]
        for (field, word, offset), mask in sorted(groups.items())
    ]


def evaluate(ops, data):
    need(type(data) is bytes and len(data) == 12, "metadata length")
    parts = [int.from_bytes(data[v : v + 4], "little") for v in range(0, 12, 4)]
    values = [0, 0]
    for field, index, offset, mask in ops:
        need(
            type(field) is type(index) is type(offset) is type(mask) is int
            and 0 <= field < 2
            and 0 <= index < 3
            and -31 <= offset < 64
            and 0 < mask < 1 << 32,
            "unsafe shift",
        )
        pre = parts[index] & mask
        x = pre << offset if offset >= 0 else pre >> (-offset)
        need(
            x.bit_count() == pre.bit_count()
            and not values[field] & x
            and x.bit_length() <= 64,
            "dropped or duplicated bit",
        )
        values[field] |= x
    return b"".join(v.to_bytes(8, "little") for v in values)


def derive():
    basis = b"".join((1 << i).to_bytes(12, "little") for i in range(96))
    mapping = target(basis)
    ops = discover(mapping)
    # Probe every possible byte at each address independently of the discovery set.
    extra = b"".join(
        bytes(i) + bytes([v]) + bytes(11 - i) for i in range(12) for v in range(256)
    )
    extra += bytes(range(256)) * 12 + bytes([255]) * 12
    truth = target(extra)
    need(
        b"".join(evaluate(ops, extra[i : i + 12]) for i in range(0, len(extra), 12))
        == truth,
        "probe cross-check failed",
    )
    return {
        "ops": ops,
        "basis": sha(mapping),
        "crosscheck": sha(truth),
        "probes": len(extra) // 12,
    }


def decoder():
    ops = derive()["ops"]
    lines = [
        "    uint32_t words[3];",
        "    std::memcpy(words,p+4,sizeof words);",
    ]
    for field, name in enumerate(("sd", "sm")):
        pieces = []
        for which, index, offset, mask in ops:
            if which != field:
                continue
            expr = f"uint64_t(words[{index}] & 0x{mask:08x}u)"
            if offset:
                expr = f"({expr} {'<<' if offset > 0 else '>>'} {abs(offset)})"
            pieces.append(expr)
        factor = ("-" if field else "") + f"half(p+{2 * field})"
        lines.extend(
            (
                f"    const uint64_t bits_{name} = " + " | ".join(pieces) + ";",
                f"    const auto lanes_{name} = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(bits_{name})));",
                f"    const auto coeff_{name} = _mm256_mul_ps(_mm256_cvtepi32_ps(lanes_{name}),_mm256_set1_ps({factor}));",
                f"    const auto {name} = _mm256_cvtph_ps(_mm256_cvtps_ph(coeff_{name},0));",
            )
        )
    return "\n".join(lines) + "\n"


def generate():
    program = old.generate().decode()

    def once(start, end):
        nonlocal program
        need(program.count(start) == 1, "changed CPU worker")
        program = program.replace(start, end)

    first = program.index("static inline void together(")
    next_fn = program.index("template<bool pair,bool simd>", first)
    baseline = program[first:next_fn]
    fast = baseline.replace("void together(", "void gathered(")
    a = fast.index("    alignas(32) float d[")
    b = fast.index("    const auto mask=")
    fast = (
        fast[:a] + "    for(int g=0;g<8;g++)x[g]=unpack(p,g);\n" + decoder() + fast[b:]
    )
    fast = fast.replace(
        "    const auto sd=_mm256_load_ps(d), sm=_mm256_load_ps(m);\n", ""
    )
    once(
        "template<bool pair,bool simd>",
        fast + "template<bool pair,bool simd,bool metadata=false>",
    )
    once(
        "if constexpr(simd)together(",
        "if constexpr(metadata)gathered(p,ys,live,acc,k*288);\n                else if constexpr(simd)together(",
    )
    once(
        "execute<true,true>};",
        "execute<true,true>,execute<false,true,true>,execute<true,true,true>};",
    )
    once("COUNT=60", "COUNT=72")
    once("prefix[0]==263", "prefix[0]==267")
    once("IMT264.", "IMT268.")
    once("multipliers[]={1,1,7,11}", "multipliers[]={1,1,5,7,11,13}")
    once("arm<4;arm++", "arm<6;arm++")
    once("for(int j=0;j<3;j++){", "for(int j=0;j<5;j++){")
    once("(j+round+pos)%3", "(j+round+pos)%5")
    once(
        "test(i,arm,order,step,role,role==1?arm:0);",
        "constexpr int policy[5][2]={"
        + ",".join("{" + str(a) + "," + str(b) + "}" for a, b in ARMS)
        + "};\n"
        "                        test(i,arm,order,step,role,policy[arm-1][role==1]);",
    )
    once("round?22:4", "round?36:6")
    once("end[]={calls,264}", "end[]={calls,268}")
    once("round<=3", "round<=5")
    need(program.count(baseline) == 1 and "INSERT_" not in program, "corrupted control")
    return program.encode()
