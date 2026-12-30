"""Verify the frozen asynchronous order before issuing any arithmetic."""

from ironmule._experience_store import sha

from . import dream_tensor620_logic as lut
from .dream_match import need

ir = lut.ir
LABELS = ("Header", "Commit", "Wait", "Fence", "Fence") * 2
LAYOUT = {
    "single": (211, 230, 236, 240, 262, 267, 283, 297, 506, 864),
    "pair": (196, 214, 220, 224, 243, 244, 270, 285, 484, 860),
    "fold": (208, 230, 236, 242, 262, 272, 300, 302, 413, 707),
}
SOURCE = "a1b2d3cf07db4227edcc3e13c79cfd704e67c5415addd1ea524121905cb64a6e"
STOP = '    check(headers==m.abi && waits==m.abi && fences==m.abi*(m.phase==4 ? 1u : 2u),"body-count");'
VERIFY = """
    constexpr U expected[3][10]={POSITIONS};
    constexpr H roles[10]={Header,Commit,Wait,Fence,Fence,Header,Commit,Wait,Fence,Fence};
    U seen=0,h=0,waited=0;
    for(U i=0;i<m.count;++i) {
        const auto &cmd=program[i];
        if(cmd.op==Header) ++h;
        if(cmd.op==Wait) check(++waited<=h,"late-header");
    }
    for(U i=0;i<m.count;++i) {
        const auto &cmd=program[i];
        if(cmd.op!=Header && cmd.op!=Commit && cmd.op!=Wait && cmd.op!=Fence) continue;
        check(cmd.pred==pt,"timing-predicate");
        check(seen<10 && cmd.op==roles[seen] && i==expected[used_page-1][seen],"timing-position");
        ++seen;
    }
    check(seen==10 && h==2 && waited==2,"timing-count");"""


def schedule(kind, entries):
    need(kind in LAYOUT, "unknown view")
    at = tuple(i for i, v in enumerate(entries) if v in LABELS)
    need(
        at == LAYOUT[kind] and tuple(entries[i] for i in at) == LABELS,
        "unapproved delivery",
    )
    gaps = tuple(at[i + 2] - at[i] for i in (0, 5))
    need(
        gaps == ir.TIMING[kind] and min(gaps) >= (24 if kind == "pair" else 25),
        "insufficient lead",
    )
    return at


def sources(stock, pages):
    need(
        set(pages) == set(ir.PINS)
        and sha(stock["main.cpp"]) == SOURCE
        and all(
            sha(p.program.code) == ir.PINS[k] and p.kind == k for k, p in pages.items()
        ),
        "unapproved observer",
    )
    blocks = []
    for label in ir.KINDS[1:]:
        p = pages[label].program
        at = schedule(label, p.entries)
        need(all(p.row(i)[1] == ir.si.TRUE for i in at), "predicated delivery")
        blocks.append("{" + ",".join(map(str, at)) + "}")
    insert = VERIFY.replace("POSITIONS", ",".join(blocks))
    src = lut.prior.redirect(stock["main.cpp"], [(STOP, STOP + insert, 1)])
    need(
        src.count(b'"late-header"') == 2 and src.count(b'"compact-logic"') == 1,
        "lost at-issue checks",
    )
    return stock | {"main.cpp": src}


def faults(page):
    p = page.program
    role = page.kind
    need(sha(p.code) == ir.PINS[role], "unknown fault basis")
    at = schedule(role, p.entries)
    size = ir.si.INST.size
    off = len(p.code) - len(p.entries) * size
    cells = [
        p.code[off + i * size : off + (i + 1) * size] for i in range(len(p.entries))
    ]

    def move(i, j):
        new = cells.copy()
        new.insert(j, new.pop(i))
        need(new != cells, "inactive timing test")
        return p.code[:off] + b"".join(new)

    yield "secondlate", move(at[5], at[7]), "late-header", at[5]
    yield "early", move(at[0], at[0] - 1), "timing-position", at[0]
    for j in (0, 5):
        h = at[j]
        loc = at[j + 2] - (24 if role == "pair" else 25) + 1
        need(h < loc < at[j + 1], "unverified insertion")
        yield f"shortlead{j}", move(h, loc), "timing-position", h
        item = list(p.row(h))
        need(item[1] == ir.si.TRUE, "inactive predicate")
        item[1] = 320
        body = bytearray(p.code)
        ir.si.INST.pack_into(body, off + size * h, *item)
        yield f"conditional{j}", bytes(body), "timing-predicate", h
