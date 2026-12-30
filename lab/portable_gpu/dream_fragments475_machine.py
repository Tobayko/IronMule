"""Verify the J16 window in the bounded V446 simulator.

Read an unchanged direct program, or a program with exactly one two-trip
loop inside each of the eight outer trips. Keep physical PCs unchanged,
including the exit tests and backward transfers. This lab-only observer
accepts fixed-width records and never executes input machine code.
"""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_fragments474_checks as authorized
from . import dream_slots464_machine as baseline
from .dream_match import need

gen = authorized.gen
once = gen.once
si = baseline.previous


def sources():
    base = Path(si.__file__).parent
    core = (base / "dream_pipeline445.cpp").read_bytes()
    code = (base / "dream_pipeline446.cpp").read_bytes()
    need(sha(core) == baseline.PTX and sha(code) == baseline.BASE, "changed verifier")
    text = code.decode("ascii")
    text = once(
        text,
        "static int loop_entry,escape;",
        "static int loop_entry,escape,window_start,window_exit;",
    )
    text = once(
        text,
        '!std::memcmp(m.magic,"IM46",4) && m.abi==1',
        'm.width==16 && ((!std::memcmp(m.magic,"IM46",4) && m.abi==1) || (!std::memcmp(m.magic,"IM75",4) && m.abi==2))',
    )
    text = once(
        text,
        "if(z.op==Escape) {",
        r"""if(z.op==Escape) {
            if(escape) {
                check(!window_exit && m.abi==2,"extra-escape");
                window_start=loop_entry;
                window_exit=escape;
                escape=0;
            }""",
    )
    text = once(
        text,
        '    check(escape>0 && loop_entry>0,"loop");',
        r"""    check(escape>0 && loop_entry>0,"loop");
    check((m.abi==1 && !window_start && !window_exit) ||
          (m.abi==2 && loop_entry<window_start && window_start<window_exit &&
           window_exit+1<escape),"window-shape");
    U headers=0,waits=0,fences=0,dots=0,loads=0,moves=0;
    for(U i=0;i<m.count;++i) {
        const auto &z=program[i];
        const bool inside=window_start && int(i)>=window_start && int(i)<window_exit;
        const bool outer=int(i)>=loop_entry && int(i)<escape;
        if(z.op==Header || z.op==Wait || z.op==Fence) {
            check(outer && !inside,"misplaced-barrier");
            headers+=z.op==Header;
            waits+=z.op==Wait;
            fences+=z.op==Fence;
        }
        if(z.op==Dot || z.op==Matrix || z.op==Shuffle) {
            check(outer && (m.abi==1 || inside),"collective-outside");
            dots+=z.op==Dot;
            loads+=z.op==Matrix;
            moves+=z.op==Shuffle;
        }
    }
    check(headers==1 && waits==1 && fences==(m.phase==4 ? 1u : 2u) &&
          dots*m.abi==16 && loads*m.abi==12 && moves*m.abi==16,"body-count");""",
    )
    text = once(
        text,
        "int mode=0,steps=0,jumps=0;",
        "int mode=0,steps=0,jumps=0,windows=0,returns=0;",
    )
    text = once(
        text,
        'if(current==loop_entry) check(++steps<=8,"depth");',
        r"""if(current==loop_entry) {
                check(!window_start || (windows==2*steps && returns==steps),"missing-window");
                check(++steps<=8,"depth");
            }
            if(window_start && current==window_start) {
                check(steps>=1 && steps<=8 && waits==steps && header==steps &&
                      windows==steps-1+returns && (returns==steps-1 || returns==steps),"window-entry");
                ++windows;
            }
            if(window_exit && current==window_exit+1) {
                check(windows==2*steps-1 && returns==steps-1,"extra-window");
                ++returns;
            }
            if(current==escape)
                check(!window_start || (windows==2*steps && returns==steps),"incomplete-window");""",
    )
    text = once(
        text,
        "op==Escape || current==escape+1) {",
        """op==Escape || current==escape+1 ||
               (window_start && (current==window_start || current==window_exit+1))) {""",
    )
    text = once(
        text,
        'if(op==Escape) check(take==(steps==8),"exit-depth");',
        r"""if(op==Escape) {
                    if(current==escape) check(take==(steps==8),"exit-depth");
                    else check(current==window_exit && take==(windows==2*steps),"window-depth");
                }""",
    )
    text = once(
        text,
        '(current==escape+1 && int(z.imm)==loop_entry),"back-edge");',
        r"""(current==escape+1 && int(z.imm)==loop_entry) ||
                              (window_exit && current==window_exit+1 && int(z.imm)==window_start),"back-edge");""",
    )
    text = once(
        text,
        "check(!steps && !jumps && epoch==1",
        "check(!steps && !jumps && !windows && !returns && epoch==1",
    )
    text = once(
        text,
        "check(steps==8 && jumps==7 && epoch==",
        """check(windows==(window_start ? 16 : 0) && returns==(window_start ? 8 : 0),"window-count");
        check(steps==8 && jumps==7 && epoch==""",
    )
    text = once(
        text,
        "static U header_after_wait;",
        r"""static U header_after_wait;
struct Route { H site,group,values[threads]; };
static_assert(sizeof(Route)==516);
static Route library[1024];
static U route_count;""",
    )
    text = once(
        text,
        "    void header_words(const Row &z) {",
        r"""    U cursor=0;
    int participant=0;
    void witness(int t,Q value) {
        check(t==participant && cursor<1024 && value<65536 &&
              steps>=1 && steps<=8 && current>=loop_entry && current<escape,"lane-witness");
        auto &row=library[cursor];
        if(route_count) {
            check(cursor<route_count && int(row.site)==current && int(row.group)==steps &&
                  row.values[t]==value,"variable-route");
        } else {
            if(!t) {
                row.site=H(current);
                row.group=H(steps);
            }
            check(int(row.site)==current && int(row.group)==steps,"split-route");
            row.values[t]=H(value);
        }
        if(++participant==threads) {
            ++cursor;
            participant=0;
        }
    }
    void header_words(const Row &z) {""",
    )
    text = once(
        text,
        "for(int t=0;t<threads;++t) regs[temp][t]=smem(z,t);",
        """for(int t=0;t<threads;++t) {
                    regs[temp][t]=smem(z,t);
                    witness(t,regs[temp][t]);
                }""",
    )
    text = once(
        text,
        "                shuffle(u);",
        """                for(int t=0;t<threads;++t) witness(t,get(u.a[2],t));
                shuffle(u);""",
    )
    text = once(
        text,
        "                const Q address=smem(z,t);",
        """                const Q address=smem(z,t);
                if(current>=loop_entry && current<escape) witness(t,address);""",
    )
    text = once(
        text,
        "check(!steps && !jumps && !windows",
        "check(!cursor && !participant && !steps && !jumps && !windows",
    )
    text = once(
        text,
        "        ++counters[Blocks];",
        r"""        check(!participant && cursor>0 && (!route_count || route_count==cursor),"route-count");
        route_count=cursor;
        ++counters[Blocks];""",
    )
    text = once(
        text,
        "    emit(sm86::stats,layout.count*sizeof(sm86::Trace));",
        r"""    emit(sm86::stats,layout.count*sizeof(sm86::Trace));
    check(sm86::route_count>0 && sm86::route_count<=1024,"routes");
    emit(&sm86::route_count,sizeof(U));
    emit(sm86::library,sm86::route_count*sizeof(sm86::Route));""",
    )
    text = once(
        text,
        "Fence,Scalar,Shared4,Matrix,Shuffle,Dot",
        "Fence,Scalar,Shared4,Matrix,Shuffle,Dot,Spill,Reload",
    )
    text = once(text, "z.op<=Dot", "z.op<=Reload")
    text = once(
        text,
        '        if(z.op==Copy || z.op==Fill) check(z.imm%16==0 && z.aux%16==0,"copy-offset");',
        r"""        if(z.op==Copy || z.op==Fill) {
            check(z.imm%16==0 && z.aux%16==0,"copy-offset");
            check(z.imm<49152 || (z.op==Fill && z.imm==0xfbc0 && z.a[0]==33),"signed-fill");
        }
        if(z.op==Spill || z.op==Reload) {
            check(z.pred==pt && z.arity==2 && !z.imm,"private-form");
            if(z.op==Spill) check(!z.aux && z.a[0]==1 && z.a[1]==25,"private-issuer");
            else check(z.aux<=1 && z.a[1]==1 && (z.a[0]==69 || z.a[0]==5 || z.a[0]==9),"private-reader");
        }""",
    )
    text = once(
        text,
        "    U cursor=0;",
        r"""    U saved[threads]{};
    bool restored[threads]{};
    U cursor=0;""",
    )
    text = once(
        text,
        "            case Copy: case Fill:\n                issue(t,Q(read(0))+z.imm,pair(r[1],t)+z.aux,16,op==Fill,op==Fill && !pred(2));\n                return;",
        r"""            case Spill:
                check(!saved[t] && active>0 && read(0)==0x100000-8 &&
                      read(1)==U(active) && !steps,"private-push");
                saved[t]=read(1);
                return;
            case Reload:
                check(saved[t] && saved[t]==U(active) && read(1)==0x100000-8 && steps==8,"private-pop");
                restored[t]=true;
                regs[r[0]][t]=saved[t];
                return;
            case Copy: case Fill: {
                const Q base=read(0);
                if(z.imm==0xfbc0) check(base>=0x440,"fill-underflow");
                const Q offset=z.imm==0xfbc0 ? base-0x440 : base+z.imm;
                issue(t,offset,pair(r[1],t)+z.aux,16,op==Fill,op==Fill && !pred(2));
                return;
            }""",
    )
    text = once(
        text,
        '        for(int v:desc) check(v==(active ? 7 : 6),"descriptor-coverage");',
        r"""        for(int v:desc) check(v==(active ? 7 : 6),"descriptor-coverage");
        for(int t=0;t<threads;++t)
            check(bool(saved[t])==restored[t],"private-coverage");""",
    )
    return {"main.cpp": text.encode("ascii"), "ptx.hpp": core}
