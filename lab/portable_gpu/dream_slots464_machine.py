"""Derive the bounded two-step SM86 verifier without changing V446.

The ISA interpreter receives a closed binary alphabet. It never reads
CUDA pointers, executable code, directory paths or user arguments from
the generated translation unit. Every transformation is applied to an
exact source digest and keeps the original eight-step obligations.
"""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_pipeline446_ir as previous
from . import dream_slots461_receipts as source
from .dream_match import need

BASE = "b1ab5de60c47ce52113cf57176ff999218c8be7d67ad4dc6de481607bba33fb5"
PTX = "fb258dd4ed60e937f1f9cafa6817d78bf537a4610793c30a236e799101e14916"
gen = source.gen
once = gen.once


def sources():
    base = Path(previous.__file__).parent
    core = (base / "dream_pipeline445.cpp").read_bytes()
    parent = (base / "dream_pipeline446.cpp").read_bytes()
    need(sha(parent) == BASE and sha(core) == PTX, "unknown host readers")
    text = parent.decode("ascii")
    text = once(
        text,
        '!std::memcmp(m.magic,"IM46",4) && m.abi==1',
        '!std::memcmp(m.magic,"IM64",4) && (m.abi==1 || m.abi==2) && m.width==8',
    )
    text = once(
        text,
        '    check(escape>0 && loop_entry>0,"loop");',
        r"""
    check(escape>0 && loop_entry>0,"loop");
    U headers=0,waits=0,fences=0;
    for(U i=0;i<m.count;++i) {
        const auto op=program[i].op;
        if(op==Header || op==Wait || op==Fence) {
            check(int(i)>=loop_entry && int(i)<escape,"outside-loop");
            headers+=op==Header;
            waits+=op==Wait;
            fences+=op==Fence;
        }
    }
    check(headers==m.abi && waits==m.abi && fences==m.abi*(m.phase==4 ? 1u : 2u),"body-count");""",
    )
    text = once(
        text, "int mode=0,steps=0,jumps=0;", "int mode=0,steps=0,jumps=0,rounds=0;"
    )
    # A logical step begins when either header or wait is observed.
    # Both still have to complete before the corresponding fence.
    text = once(
        text,
        'if(current==loop_entry) check(++steps<=8,"depth");',
        r"""
            if(current==loop_entry) {
                check(rounds==jumps && waits==steps && header==steps &&
                      steps==rounds*int(layout.abi) && steps<8,"loop-entry");
                ++rounds;
            }
            if((op==Header || op==Wait) && waits==steps && header==steps) {
                ++steps;
                check(steps<=8 && steps<=rounds*int(layout.abi),"depth");
            }
            if(op==Escape)
                check(steps==rounds*int(layout.abi) && header==steps && waits==steps &&
                      epoch==1+steps*(layout.phase==4 ? 1 : 2),"period-exit");""",
    )
    text = once(
        text,
        "check(!steps && !jumps && epoch==1",
        "check(!steps && !jumps && !rounds && epoch==1",
    )
    text = once(
        text,
        "steps==8 && jumps==7 && epoch==",
        "steps==8 && rounds*int(layout.abi)==8 && jumps==rounds-1 && epoch==",
    )
    return {"main.cpp": text.encode("ascii"), "ptx.hpp": core}
