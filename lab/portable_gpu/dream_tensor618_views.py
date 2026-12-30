"""Instrument the compact branch against the immutable V585 arithmetic observer.

Decode the selected 16-byte instructions first. Input and output never
alias. Only the Y panel shrinks in the additional view. A misplaced
transfer, incomplete stage, wrong route, missing use or unaudited
operator must still terminate the replay.
"""

from ironmule._experience_store import sha

from . import dream_tensor617_ir as ir
from .dream_match import need

BASE = {
    "main.cpp": "1d955d1dc85b0eeaedf3799d00cbc4076e647d64a055c1a75d3c083482445d1b",
    "ptx.hpp": "e858c080bd3eb09b40fa20578988e7c30b37dcce213a0103735ca83383c3c2fa",
    "wide.hpp": "472e244fb3e0d21b77db4308046dae4e2b29ade9ca8d5ab0e6f581fcb0b58e75",
}
ORIGINAL = '    const U dead = used_page==1 ? 41u : 1033u;\n    check(used_page && dead<m.count && (used_page==1 || dead+1==m.count) &&\n          program[dead].op==Halt && program[dead].pred==pt &&\n          !program[dead].arity && !program[dead].imm && !program[dead].aux,\n                        "missing-page-sentinel");\n'
GUARD = """    auto sentinel=[&](U dead) {
        check(dead<m.count && program[dead].op==Halt && program[dead].pred==pt &&
              !program[dead].arity && !program[dead].imm && !program[dead].aux,
              "missing-page-sentinel");
    };
    sentinel(used_page==2 ? 1033u : 41u);
    if(used_page!=2) sentinel(used_page==1 ? 1045u : 54u);
    check(program[40].op==Jump && program[40].pred==(inv|320) &&
          program[40].imm==(used_page==2 ? 1033u : 42u),"missing-pair-gate");
    if(used_page!=2)
        check(program[53].op==JumpWhen && program[53].pred==(inv|321) &&
              program[53].a[0]==322 && program[53].imm==(used_page==3 ? 55u : 1045u),
              "missing-width-gate");
"""
ROUTE = """            if(used_page!=2 && current==53) {
                for(int t=0;t<threads;++t) {
                    check(pc[t]==53 && op==JumpWhen && get(0,t)==U(active) &&
                          get(4,t)==private_word && get(6,t)==U(descriptor_start) &&
                          get(7,t)==U(expert) &&
                          enabled(322,t)==bool(private_word) &&
                          enabled(321,t)==(active>=3) &&
                          enabled(320,t)==(t<active) &&
                          (enabled(z.pred,t) && enabled(z.a[0],t))==(used_page==3),
                          "wrong-width-route");
                }
            }
"""


def redirect(data, edits):
    original = data.decode("ascii")
    text = original
    history = []
    for src, dst, n in edits:
        need(src != dst and text.count(src) == n, "unrecognized observer")
        start = 0
        for _ in range(n):
            pos = text.index(src, start)
            history.append((pos, src, dst))
            text = text[:pos] + dst + text[pos + len(src) :]
            start = pos + len(dst)
    check = text
    for pos, src, dst in reversed(history):
        need(check[pos : pos + len(dst)] == dst, "missing observer replacement")
        check = check[:pos] + src + check[pos + len(dst) :]
    need(check == original, "inconsistent observer")
    return text.encode("ascii")


def sources(stock, pages):
    need(
        {k: sha(v) for k, v in stock.items()} == BASE
        and set(pages) == set(ir.PINS)
        and all(
            p.kind == k and sha(p.program.code) == ir.PINS[k] for k, p in pages.items()
        ),
        "unverified verifier inputs",
    )
    ptx = [
        (
            "int width,pitch,span,active,columns,low,bx,expert;",
            "int width,pitch,span,active,columns,low,bx,expert,physical,packets;",
            1,
        ),
        (
            "        pitch=int(layout.pitch);",
            """        pitch=int(layout.pitch);
        physical=used_page==3 ? 4 : width;
        packets=used_page==3 ? 36 : 72;
        check((used_page==3 && width==8 && live>=1 && live<=2) ||
              (used_page!=3 && physical==width),"physical-panel");""",
            1,
        ),
        ("span=width*72+", "span=physical*72+", 1),
        ("72*width", "72*physical", 7),
        ("+width*72,", " +physical*72,", 1),
        ("18*width", "18*physical", 1),
        ("t<144", "t<2*packets", 2),
        ("local/576", "local/(8*packets)", 1),
        ("(local%576)/288", "(local%(8*packets))/(4*packets)", 1),
        ("((local%576)%288)/4", "((local%(8*packets))%(4*packets))/4", 1),
        ("t==72*plane", "t==packets*plane", 1),
        ("panel*8+vector/9", "panel*(packets/9)+vector/9", 1),
        ("16*(72*panel+vector)", "16*(packets*panel+vector)", 1),
    ]
    main = [
        ('"IP64"', '"IF17"', 1),
        ("(m.phase==1 || m.phase==2)", "(m.phase==1 || m.phase==2 || m.phase==3)", 1),
        ("(m.phase==2?1034u:1049u)", "(m.phase==2?1034u:m.phase==3?803u:1046u)", 1),
        (ORIGINAL, GUARD, 1),
        ("72*width", "72*physical", 1),
        ("width*72", "physical*72", 1),
        ('get(9,t)==U(expert),"wrong-route"', 'get(7,t)==U(expert),"wrong-route"', 1),
        (
            "            if(used_page && current==40) {",
            ROUTE + "            if(used_page && current==40) {",
            1,
        ),
        (
            "(!used_page || pair==(used_page==2)) &&",
            """(used_page>=1 && used_page<=3 && pair==(used_page==2)) &&
              (bool(d.live && d.live<=2 && !d.legacy)==(used_page==3)) &&""",
            1,
        ),
    ]
    out = {
        **stock,
        "ptx.hpp": redirect(stock["ptx.hpp"], ptx),
        "main.cpp": redirect(stock["main.cpp"], main),
    }
    need(
        all(out[k].count(b'"wrong-width-route"') == int(k == "main.cpp") for k in out),
        "missing gate",
    )
    return out
