"""Generate ablations for the native ggml Q4_Kx8 by Q8_K contract.

The metadata program comes from the earlier bit-origin solver. The second
lowering derives a signed packing and permutation from the integer range of
each partial dot. The two FP32 recurrences are never combined or reordered.
"""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_expert111_codegen as baseline
from . import dream_packed307 as data
from .dream_match import need

BOOK = "008cbafb5ee2951d04658dfb765dddafc8a3eece15afe0dd374a576ce1fd1e81"
LEGACY = "007c710b03c6da1e4d74bc129c4c1b9e542fb6a8538edc6fba0fd8a77f70f35f"
PACKET = "336e8432b2c7b66bcb95bc56eb9820762fc80db314b29a564a788702e59e6f92"
SCOPE = "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6"
LABELS = ("M", "X", "Y", "XY", "Z", "XZ", "YZ", "XYZ")
ROUNDS = tuple(range(1, 8))
SECTIONS = 4


def metadata():
    """Lower two 12-byte headers to two 8-lane shift-and-mask programs."""
    decoder = data.old.header
    basis = decoder.lower(decoder.decoder.derive()["ops"])
    plan = []
    for field in range(2):
        for packet in range(2):
            for high in range(2):
                terms = basis[2 * field + high]
                row = []
                for word, shift, mask in terms:
                    need(
                        -31 <= shift <= 0 and word in (1, 2, 3) and mask < 2**31,
                        "unsupported bit mapping",
                    )
                    row.append([word - 1 + 3 * packet, -shift, mask])
                need(len(row) in (1, 2), "unexpected coefficient density")
                plan.append(row + [[0, 0, 0]] * (2 - len(row)))
    return plan


def reduction():
    """AVX512 packs two local 4x32 rows within each 128-bit lane."""
    partial = 16 * 15 * 128
    bound = 256 * 15 * 128 * 63
    need(
        partial < 2**15 and bound < 2**31 and 32 * 128 < 2**15,
        "unsafe signed arithmetic",
    )
    # packs produces [l0a,l0b,l1a,l1b,h0a,h0b,h1a,h1b] four times.
    labels = [
        (nibble, 2 * lane + pair)
        for lane in range(4)
        for nibble in range(2)
        for pair in range(2)
    ]
    collapse = [
        labels.index((nibble, channel)) for nibble in range(2) for channel in range(8)
    ]
    selectors = [8 * nibble + channel for nibble, channel in labels for _ in range(2)]
    need(
        sorted(collapse) == list(range(16))
        and all(
            selectors[2 * collapse[i] : 2 * collapse[i] + 2] == [i, i]
            for i in range(16)
        ),
        "unmatched packed products",
    )
    return {
        "shuffle": selectors,
        "collapse": collapse,
        "partial_bound": partial,
        "block_bound": bound,
    }


def provision(assessment, packet, flags):
    need(
        sha(encode(assessment) + b"\n") == SCOPE
        and sha(encode(packet) + b"\n") == PACKET
        and sha(baseline.emit(packet)) == LEGACY,
        "different predecessor",
    )
    if not baseline.cpu.ISA.issubset(flags):
        return {"action": "pause", "permit": False}
    need(
        encode(packet) == encode(baseline.plan(assessment, flags)),
        "unbound grouped predecessor",
    )
    return {
        "action": "isolated_factorial",
        "arms": list(LABELS),
        "metadata": metadata(),
        "reduction": reduction(),
        "max_columns": packet["width"],
        "reuse": sum(len(baseline.groups(k, 3)) for k in range(1, 129)),
        "prior_matrix_ns": assessment["cases"][0]["matrix_ns"],
        "prior_prefill_ns": assessment["cases"][0]["span_ns"],
        "permit": False,
    }


def vector(shortcut, items):
    return shortcut + "(" + ",".join(str(x) for x in items) + ")"


def decode():
    plan = metadata()
    out = ["const auto src=_mm256_maskz_loadu_epi8(0x00ffffff,p);"]
    for i in range(2):
        words, shifts, masks = zip(*(r[i] for r in plan), strict=True)
        a, b, c = [vector("_mm256_setr_epi32", v) for v in (words, shifts, masks)]
        out.append(
            f"const auto s{i}=_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(src,{a}),{b});"
        )
        out.append(f"const auto t{i}=_mm256_and_si256(s{i},{c});")
    out.append("return _mm256_or_si256(t0,t1);")
    return "\n    ".join(out)


def body(arm, n):
    need(
        type(arm) is int and 1 <= arm <= 7 and type(n) is int and n in (1, 2, 3),
        "arm or packet",
    )
    x, y, z = arm & 1, arm & 2, arm & 4
    src = baseline.TILE.replace("im111_packWIDTH", f"im308_{arm}_{n}")
    src = src.replace("float *const *dst)", "float *const *dst,const Pre *const *aux)")
    codes = dict(baseline.SNIPPETS)
    if x:
        start = src.index("const __m128i a=")
        end = src.index("                PARTIAL", start)
        src = (
            src[:start]
            + """const __m256i decoded=im308_header(w.scales+24*g);
                const __m128i ab=_mm256_castsi256_si128(decoded);
                const __m128i mm=_mm256_extracti128_si256(decoded,1);
                const __m256i mins=_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mm,_mm_srli_si128(mm,8)));
                """
            + (
                ""
                if z
                else """const __m256i sl=_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(ab,ab));
                const __m256i sh=_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(ab,ab));
                """
            )
            + src[end:]
        )
    elif z:
        start = src.index("const __m256i sl=")
        end = src.index("const __m256i mins=", start)
        src = (
            src[:start]
            + "const __m128i ab=_mm_unpacklo_epi64(a,b);\n                "
            + src[end:]
        )
    if y:
        i = codes["REDUCE"].index("const int16_t *bsI")
        codes["REDUCE"] = (
            codes["REDUCE"][:i]
            + "zI=_mm256_dpwssd_epi32(zI,mins,_mm256_set1_epi32(aux[I]->s[k][g]));"
        )
    else:
        src = src.replace("for(int col=0;", "(void)aux;\n    for(int col=0;")
    if z:
        r = reduction()
        shuffle = vector("_mm256_setr_epi8", r["shuffle"])
        src = src.replace(
            "PARTIAL",
            f"""const auto scatter=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ab),{shuffle});
                const __m512i factor=_mm512_maskz_cvtepu8_epi16(0xffffffffu,scatter);
                PARTIAL""",
        )
        codes["BLOCK"] = codes["BLOCK"].replace(
            "__m256i qI=_mm256_setzero_si256(),",
            "__m512i wideI=_mm512_setzero_si512();\n            __m256i ",
        )
        i = codes["REDUCE"].index("zI=" if y else "const int16_t *bsI")
        codes["REDUCE"] = (
            "wideI=_mm512_dpwssd_epi32(wideI,_mm512_packs_epi32(lI,rI),factor);\n                "
            + codes["REDUCE"][i:]
        )
        collapse = vector("_mm512_setr_epi32", r["collapse"])
        codes[
            "ACC"
        ] = f"""const auto byI=_mm512_maskz_permutexvar_epi32(0xffff,{collapse},wideI);
            const auto qI=_mm256_add_epi32(_mm512_maskz_extracti64x4_epi64(15,byI,0),_mm512_maskz_extracti64x4_epi64(15,byI,1));
            """ + codes["ACC"]
    for key, snippet in codes.items():
        need(src.count(key) == 1, "unknown legacy slot")
        src = src.replace(
            key, "\n".join(snippet.replace("I", str(i)) for i in range(n))
        )
    return src


def generate(packet):
    original = baseline.emit(packet)
    need(sha(original) == LEGACY, "not the measured predecessor")
    base = Path(__file__).with_suffix(".cpp").read_text()
    functions = [original.decode()]
    dispatch = []
    for arm in range(1, 8):
        functions.extend(body(arm, n) for n in range(1, 4))
        clauses = "".join(
            f"case {n}: im308_{arm}_{n}(x,y,dst,aux); break;" for n in (1, 2, 3)
        )
        dispatch.append(
            f"if constexpr(arm=={arm})switch(take){{{clauses} default: std::abort();}}"
        )
    for marker, part in (
        ("@SOURCE@", "\n".join(functions)),
        ("@HEADER@", decode()),
        ("@DISPATCH@", "\n            ".join(dispatch)),
        ("@OFFSETS@", ",".join(map(str, data.PROJECTIONS))),
    ):
        need(base.count(marker) == 1, "incomplete C++")
        base = base.replace(marker, part)
    need(
        "@" not in base and original.decode() in base and "system(" not in base,
        "source boundary",
    )
    return base.encode()


def commands(control, checked):
    cc, assembler, link, call = data.old.data.old.emit.old.commands(control, checked)
    cc[-2:-2] = ["-mfma", "-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512vnni"]
    link[1:1] = ["--disable-new-dtags", "-rpath", "/kit", "-L/kit"]
    link[link.index("-lstdc++") : link.index("-lstdc++")] = [
        "-l:libggml-cpu.so.1",
        "-l:libggml-base.so.1",
    ]
    return [cc, assembler, link, call]
