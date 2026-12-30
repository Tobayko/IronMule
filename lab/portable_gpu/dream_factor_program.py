"""Synthesize a SIMD map for the scale and minimum fields of two Q4_K banks.

The compiler accepts only the resulting closed recipe and the original
projection scheduler. Decoding the 96-bit permutation does not change the
dot-product reduction, the scale precision or the order of the FMA chain.
"""

from __future__ import annotations

from pathlib import Path

from . import dream_column_review as old

race, need = old.race, old.need
ACTIONS = ("legacy", "blocked", "shuffle", "packed", "joint")
PLAN = "682e1f3dcd340055af43dd3ebebe03260d00327f359cad68a658311cfea8f13e"


def unpack(header):
    """Reference layout. Return eight six-bit scales then eight minima."""
    need(type(header) is bytes and len(header) == 16, "expected one header")
    lo, mid, hi = header[4:8], header[8:12], header[12:16]
    return bytes(
        [x & 63 for x in lo]
        + [((u >> 6) << 4) + (v & 15) for u, v in zip(lo, hi, strict=True)]
        + [x & 63 for x in mid]
        + [((u >> 6) << 4) + (v >> 4) for u, v in zip(mid, hi, strict=True)]
    )


def recipe():
    """Find the smallest number of parallel fixed-shift byte shuffles.

    Each such shuffle can use one source byte per output byte and a
    single shift amount. Each distinct bit displacement needs a separate
    instruction group. Construct that lower bound and prove all 96 links.
    """
    shifts = {}
    seen = set()
    for bit in range(32, 128):
        r = unpack((1 << bit).to_bytes(16, "little"))
        packed = int.from_bytes(r, "little")
        need(packed.bit_count() == 1, "non-permutation")
        dst, lane = divmod(packed.bit_length() - 1, 8)
        src, t = divmod(bit, 8)
        shift = t - lane
        need(
            lane < 6 and 0 <= shift < 8 and (dst, lane) not in seen,
            "invalid bit assignment",
        )
        seen.add((dst, lane))
        perm, mask = shifts.setdefault(shift, ([-1] * 16, [0] * 16))
        need(perm[dst] in (-1, src) and lane + shift < 8, "cross-byte ambiguity")
        perm[dst] = src
        mask[dst] |= 1 << lane
    need(len(seen) == 96, "incomplete mapping")
    return tuple((s, tuple(p), tuple(m)) for s, (p, m) in sorted(shifts.items()))


def decoder():
    lines = ["    const auto x=load<__m128i>(w);", "    auto z=_mm_setzero_si128();"]
    for k, (shift, indices, masks) in enumerate(recipe()):
        source = f"_mm_srli_epi16(x,{shift})" if shift else "x"

        def literal(v):
            return "_mm_setr_epi8(" + ",".join(map(str, v)) + ")"

        lines.extend(
            (
                f"    const auto y{k}=_mm_shuffle_epi8({source},{literal(indices)});",
                f"    z=_mm_or_si128(z,_mm_and_si128(y{k},{literal(masks)}));",
            )
        )
    return "\n".join(
        [*lines, "    _mm_store_si128(reinterpret_cast<__m128i*>(out),z);"]
    )


def replace(text, old_value, new):
    need(text.count(old_value) == 1, "unrecognized arithmetic boundary")
    return text.replace(old_value, new)


def source():
    """Compose the projection inside the validated VNNI harness."""
    raw = race.source()
    need(old.d.digest(raw) == old.SOURCE, "different projection program")
    original = raw.decode("ascii")
    parts = Path(__file__).with_name("dream_factor_block.cpp").read_text("ascii")
    header, route = replace(parts, "/* SHUFFLE */", decoder()).split("/* DISPATCH */")
    reduction = race.host.synth
    lane = reduction._lane(8, reduction.program())
    start = lane.index("            const auto q =")
    boundary = lane.index("            const int t =")
    end = lane.index("            const auto s =")
    tail = lane.index("        }\n        _mm256_store_ps")
    need(start < boundary < end < tail and lane in original, "missing reduction")
    header = replace(header, "/* DOT */", lane[start:boundary].rstrip())
    header = replace(header, "/* FMA */", lane[end:tail].rstrip())
    text = replace(original, "struct Panel {", header + "\nstruct Panel {")
    text = replace(
        text, "template<int W> void tile", "template<int W, int Mode=0> void tile"
    )
    hit = "Lane<W>::project(weights[bank_id] + base, x, f);"
    text = replace(
        text,
        hit,
        "if constexpr (Mode==0) "
        + hit
        + "\n                else factors<Mode>(weights[bank_id]+base,x,f);",
    )
    lo = text.index("static Tally apply(")
    hi = text.index("// Do not expose a successful prefix", lo)
    text = replace(text, text[lo:hi], route + "\n")
    text = replace(text, "int main() {", "int main() {\n    prove_decode();")
    text = replace(
        text,
        "cfg[0] <= i && cfg[1] <= 1 && (!cfg[1] || i == 4)",
        "cfg[0] == i && cfg[1] == 0",
    )
    text = replace(
        text,
        "action.selector == label && actions[requested].table == action.table",
        "label == requested && actions[0].table == action.table",
    )
    return text.encode("ascii")
