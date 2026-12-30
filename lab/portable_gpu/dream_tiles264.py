"""Lower integer groups to AVX2. Keep the 64 floating-point contributions ordered."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_tail259 as rules
from . import dream_tail260 as device
from . import dream_tiles263 as panels
from .dream_match import need

MASK = tuple(
    (lane * 4 + side * 2 + byte)
    for side in range(2)
    for lane in range(4)
    for byte in range(2)
)


def _hadd(a, b):
    # AVX2 horizontal add never crosses a 128-bit lane.
    return [
        v[offset + j] + v[offset + j + 1]
        for offset in (0, 4)
        for v in (a, b)
        for j in (0, 2)
    ]


def synthesize(width=8):
    """Build and prove a complete lane reduction from the ordered output contract.

    A vector holds eight int32 partial dots. The first two levels reduce
    within lanes. Crossing the lane boundary once yields four independent
    dots. Unmatched input groups or reversed contributions are rejected.
    """
    need(
        type(width) is int and width == 8 and panels.GROUPS % width == 0,
        "unsupported reduction",
    )
    current = {f"d{i}": [[(i, j)] for j in range(8)] for i in range(width)}
    statements = []
    while len(current) > 2:
        paired = {}
        args = list(current)
        for i in range(0, len(args), 2):
            a, b = args[i : i + 2]
            key = "r" + str(len(statements))
            statements.append(f"const __m256i {key} = _mm256_hadd_epi32({a}, {b});")
            paired[key] = _hadd(current[a], current[b])
        current = paired
    covered = []
    for i, (name, lanes) in enumerate(current.items()):
        statements.append(
            f"const __m128i half{i} = _mm_add_epi32(_mm256_castsi256_si128({name}), _mm256_extracti128_si256({name},1));"
        )
        covered.extend([lanes[j] + lanes[4 + j] for j in range(4)])
    need(
        covered == [[(i, j) for j in range(8)] for i in range(8)]
        and 32 * 15 * 127 < 2**31
        and 2 * 15 * 127 < 2**15,
        "lane, order or saturation error",
    )
    statements.append(
        "return _mm256_inserti128_si256(_mm256_castsi128_si256(half0),half1,1);"
    )
    return statements


def reduction():
    dots = [
        f"const __m256i d{i} = partials(x[{i}], y + {144 * (i // 4) + 16 + 32 * (i % 4)});"
        for i in range(8)
    ]
    return "\n    ".join([*dots, *synthesize()])


def lower():
    return {
        "rule": rules.lower(),
        "activation_shuffle": list(MASK),
        "reduction": synthesize(),
        "layout": [panels.ROWS, panels.WIDTH, panels.GROUPS, 144],
        "max_saturating_pair": 2 * 15 * 127,
        "max_dot": 32 * 15 * 127,
        "ordered_additions": panels.GROUPS * 2,
        "contraction": False,
        "executable_scope": "private_cpu_only",
    }


def generate():
    src = Path(__file__).with_suffix(".cpp").read_text()
    params = lower()
    need(
        params["layout"] == [16, 32, 64, 144] and sorted(MASK) == list(range(16)),
        "wrong SIMD layout",
    )
    for marker, body in (
        ("// INSERT_OWNER", device.program(params["rule"])),
        ("// INSERT_REDUCE", reduction()),
        ("/* INSERT_MASK */", ",".join(map(str, MASK))),
    ):
        need(src.count(marker) == 1, "source boundary")
        src = src.replace(marker, body)
    need(
        "INSERT_" not in src and "asm(" not in src and "system(" not in src,
        "bad emission",
    )
    return src.encode()


def commands(control, checked):
    need(
        type(checked) is bool and type(control) is list and len(control) == 4,
        "unknown toolchain",
    )
    compile_, assemble, link, call = (list(row) for row in control)
    need(
        compile_[0] == "/usr/libexec/gcc/x86_64-linux-gnu/14/cc1plus"
        and "-std=c++20" in compile_
        and "-Werror" in compile_
        and assemble[0] == "/usr/bin/as"
        and link[0] == "/usr/bin/ld"
        and "-pie" in link
        and call == ["/bin198/host"],
        "unsupported compiler",
    )
    extra = [
        "-mavx2",
        "-mf16c",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-fstack-protector-strong",
    ]
    if checked:
        extra += ["-DCHECKED=1"]
    else:
        compile_.remove("-fsanitize=undefined,bounds")
        compile_.remove("-fno-sanitize-recover=all")
        link.remove("-lubsan")
        extra += ["-DCHECKED=0"]
    compile_[-2:-2] = extra
    link[1:1] = ["-z", "relro", "-z", "now", "-z", "noexecstack"]
    link.insert(link.index("-lm"), "-lcrypto")
    return [compile_, assemble, link, call]


def provenance():
    return {"lowering": sha(encode(lower())), "program": sha(generate())}
