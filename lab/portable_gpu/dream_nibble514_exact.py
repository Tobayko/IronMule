"""Independent arithmetic checks before an unsigned A fragment can be built."""

import struct

from ironmule import expert_nibble as nibble
from ironmule._experience_store import encode, sha

from .dream_match import need

PLAN = "a3ef00b2cf9a7462e8c02099e315a38914bb73a25afaef5e73594ca5b1c68175"
CODE = "629d52a93438b91f2a6f700748b369aa552e6bbc8cd44ca684860178c97a8f45"
BUILDER = "567de244e9ae88a3d3ab9d8ec533c615b047c13a2d3c33ba730af11a5bf54e72"
FIELDS = (
    "finite_half",
    "products",
    "positions",
    "ordered",
    "zeros",
    "accumulations",
    "rounding_gap",
    "cancellation",
)
WITNESS = (
    "signed_a",
    "unsigned_b",
    "wrong_mask",
    "no_correction",
    "wrong_factor",
    "post_accumulator",
    "premature_half",
    "changed_minimum",
)
REPORT = struct.Struct("<16Q")


def prepare(analysis):
    low, high = (nibble.identities(x)[0] for x in (False, True))
    need(
        encode(analysis) == encode(nibble.propose())
        and low.rule.signed
        and not high.rule.signed
        and low.exponent == 0
        and high.exponent == 4
        and not (high.rule.shift or low.rule.shift),
        "different derivation",
    )
    # Two masks with no request-supplied source.
    text = f"""#pragma once
namespace candidate {{
constexpr int factor={high.denominator};
constexpr float inverse=0x1p-{high.exponent}f;
inline int value(unsigned int word,bool upper,unsigned shift) {{
    auto m=upper ? 0x{high.word:08x}u : 0x{low.word:08x}u;
    return int(((word&m)>>shift)&255u);
}}
inline float correct(float v) {{return v*inverse;}}
}} // namespace candidate
"""
    return text.encode("ascii")


def audit(raw):
    need(type(raw) is bytes and len(raw) == REPORT.size, "missing scalar evidence")
    row = dict(zip((*FIELDS, *WITNESS), REPORT.unpack(raw), strict=True))
    ordered = 63488 * 16 * 2
    n = 54 * ordered
    need(
        row["finite_half"] == 63488
        and row["products"] == 256 * 256 * 2
        and row["positions"] == 256 * 256 * 32
        and row["ordered"] == ordered
        and row["accumulations"] == n
        and row["zeros"] == 2 * (63488 * 2 + 2 * 14)
        and 0 < row["rounding_gap"] <= n
        and 0 < row["cancellation"] <= 2 * n // 6,
        "incorrect scalar coverage",
    )
    need(
        all(
            0 < row[k] <= (65536 if i < 3 else ordered * 9)
            for i, k in enumerate(WITNESS)
        ),
        "insensitive test",
    )
    return {
        "coverage": {k: row[k] for k in FIELDS},
        "counterexamples": {k: row[k] for k in WITNESS},
        "digest": sha(raw),
        "device": False,
        "service": False,
        "grant": False,
    }
