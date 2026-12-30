"""Checked extension of the CPU verifier for the isolated unsigned A study."""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_lanes505_host as original
from .dream_match import need

BASE = "13829ce7368084f38c22e49c83f2a46441757e703ed3fb2a4921450f310ce0dd"
WIDE = "472e244fb3e0d21b77db4308046dae4e2b29ade9ca8d5ab0e6f581fcb0b58e75"
change = original.prior.origin.change
between = original.prior.origin.between


def wide():
    stock = original.sources()
    simd = Path(__file__).with_name("dream_nibble524.hpp").read_bytes()
    need(
        sha(stock["main.cpp"]) == BASE
        and sha(stock["ptx.hpp"]) == original.prior.BASE["ptx.hpp"]
        and sha(simd) == WIDE,
        "host or SIMD identity",
    )
    ptx = stock["ptx.hpp"].decode("ascii")
    ptx = between(
        ptx,
        "    // A and B have different lane layouts.",
        "    void dot(const Instruction &z) {",
        """    // Keep all 32 products in signed dwords. The unsigned A range
    // of an upper fragment can exceed the old packed int16 limit.
    static S dot_product(__m256i a,__m256i b) {
        return im524::dot32(a,b);
    }
""",
    )
    ptx = change(
        ptx,
        "    void dot(const Instruction &z) {",
        "    void dot(const Instruction &z, bool upper=false) {",
    )
    ptx = change(
        ptx,
        'check(!(high&0xf0f0f0f0u),"nibble");',
        'check(!(high&(upper?0x0f0f0f0fu:0xf0f0f0f0u)),"nibble");',
    )
    raw = stock["main.cpp"].decode("ascii")
    raw = change(raw, '#include "ptx.hpp"', '#include "wide.hpp"\n#include "ptx.hpp"')
    raw = change(raw, "                dot(u);", "                dot(u,z.imm==1);")
    raw = change(
        raw,
        "if(z.op==Dot) check(z.a[1]<252",
        "if(z.op==Dot) check(z.pred==pt && z.arity==3 && !z.aux && z.imm<=1 && z.a[1]<252",
    )
    return {
        "main.cpp": raw.encode("ascii"),
        "ptx.hpp": ptx.encode("ascii"),
        "wide.hpp": simd,
    }


def sources():
    stock = wide()
    raw = stock["main.cpp"].decode("ascii")
    for before, after in (
        ('"IL05"', '"IN27"'),
        ("m.phase<=2", "m.phase==0"),
        ("m.count==(m.phase==2 ? 1068u : m.phase==1 ? 1087u : 1056u)", "m.count==1032"),
        (
            "z.a[0]<(used_page?122:121) && z.a[1]<(used_page?122:121)",
            "z.a[0]<120 && z.a[1]<120",
        ),
        ("shuffle_count==(used_page==2?224:192)", "shuffle_count==192"),
        (
            "z.imm<=1 && z.a[1]<252 && !(z.a[1]%4) && z.a[2]<254",
            "z.imm<=1 && z.a[0]<=116 && z.a[1]<=116 && !(z.a[1]%4) && z.a[2]<=118",
        ),
    ):
        raw = change(raw, before, after)
    return stock | {"main.cpp": raw.encode("ascii")}
