"""Adapt only the isolated canonical observer to the decoded scale phases."""

from ironmule._experience_store import sha

from .dream_match import need

PAGES = {
    "single": "4996ba663bf0bb1727b344255a0a4ddc6c9548f9cacdbacd45afb76a05064cba",
    "pair": "ceb17f08c53bb0c9fd8df64a83e413af7829f98df8524547b51f1c05e36c2766",
    "fold": "5314af88128dc5661e770c366d8180d6b5939b1384ff1d0f601465f9d75d082c",
}
EXECUTE = """            case Permute:
                if(z.imm) {
                    const U word=read(1);
                    const U scale=z.imm==1 ? 256u : 65536u;
                    d=U(word/scale)%256u;
                    check(read(2)==0 && d==((word>>(8*z.imm))&255u),"scale-result");
                } else d=H(read(1))|(read(2)<<16);
                break;"""


def _selector(sites):
    # Recheck the operands at every slot, even if an empty group takes
    # an early exit or a damaged program replaces the opcode entirely.
    spec = ",".join(
        "{" + ",".join(map(str, (index, *r))) + "}"
        for index, name in enumerate(PAGES, 1)
        for r in sites[name]
    )
    return """        constexpr U selectors[][5]={SPEC};
        bool matched=false;
        for(const auto &s:selectors) if(s[0]==used_page && s[1]==i) {
            check(!matched && z.op==Permute && z.pred==pt && z.arity==3 &&
                  z.a[0]==s[2] && z.a[1]==s[3] && z.a[2]==rz &&
                  z.imm==s[4] && !z.aux,"scale-site");
            matched=true;
        }
        if(!matched && z.op==Permute) {
            check(z.pred==pt && z.arity==3 && !z.imm && !z.aux &&
                  z.a[0]<118 && z.a[1]<118 && z.a[2]<118,"scale-extra");
        }""".replace("SPEC", spec)


def _schedule(pages, view):
    def render(table):
        return (
            "{"
            + ",".join("{" + ",".join(map(str, table[k])) + "}" for k in PAGES)
            + "}"
        )

    need(set(pages) == set(PAGES), "missing mode")
    for kind, expected in PAGES.items():
        page = pages[kind]
        code = page.program
        need(
            kind == page.kind
            and sha(code.code) == expected
            and code.code[:4] == view.MAGIC
            and len(page.physical) == len(code.entries) == view.VIEW[kind],
            "foreign view",
        )
        view._bounds(kind, code)
        for i, dst, src, byte in view.SITES[kind]:
            row = code.row(i)
            need(
                code.entries[i] == "Permute"
                and row[1:]
                == (view.si.TRUE, 3, 0, dst, src, view.si.ZERO, *([0] * 9), byte, 0),
                "incorrect scale extraction",
            )
    return render(view.timing.LAYOUT), render(view.LAYOUT), 1


def sources(stock, pages):
    from . import dream_period719_host as parent
    from . import dream_scale_views as view

    need({k: sha(v) for k, v in stock.items()} == parent.SOURCE, "foreign control")
    change = view.timing.previous.lut.prior.redirect
    guard = '        check(z.imm<65536 && z.aux<65536,"offset");'
    changes = [
        ('"IF17"', '"IS97"', 1),
        ("1034u:m.phase==3?797u:1028u", "1030u:m.phase==3?797u:1024u", 1),
        ("1033u : 41u", "1029u : 41u", 1),
        ("1033u : 42u", "1029u : 42u", 1),
        ("1027u : 54u", "1023u : 54u", 1),
        ("55u : 1027u", "55u : 1023u", 1),
        ("r[2]==521 && r[3]==25", "r[2]==521 && r[3]==29", 1),
        _schedule(pages, view),
        (guard, guard + "\n" + _selector(view.SITES), 1),
        ("            case Permute:d=H(read(1))|(read(2)<<16);break;", EXECUTE, 1),
    ]
    return stock | {"main.cpp": change(stock["main.cpp"], changes)}
