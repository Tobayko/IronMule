"""Bind a single ternary predicate to the observed IMMA operand permutation."""

from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_tensor618_views as prior
from .dream_match import need

ir = prior.ir
BEFORE = "24621c3ad83787db78e0ae2d22d95cc0537b6dc57642c038c008e02dec4b60de"
READ = "                const U v=table(read(1),read(2),read(3),z.imm);"
CALC = """                U v;
                if(used_page==3 && current==233) {
                    const U a=read(1),b=read(2),c=read(3);
                    check(z.op==Lop && z.imm==0x2e && !z.aux && z.arity==4 &&
                          z.pred==pt && r[0]==20 && r[1]==2 && r[2]==521 && r[3]==25 &&
                          a==U((t%32)*4) && b==4 && c==U((t%32)/8),"compact-logic");
                    v=(~a & b) | (c & ~b);
                    check(v==U((t%32)/8+4*(1-t%2)),"compact-packet");
                } else v=table(read(1),read(2),read(3),z.imm);"""
MARK = "            case Lop: case LopPred: {\n"
LINE = ("", "LOP3.LUT", ["R20", "R2", "0x4", "R25", "0x2e", "!PT"])


def ternary(lut, a, b, c):
    need(
        type(lut) is int
        and lut in range(256)
        and all(type(q) is int and 0 <= q < 1 << 32 for q in (a, b, c)),
        "unrecognized boolean operation",
    )
    return sum(
        ((lut >> (((a >> j & 1) << 2) | ((b >> j & 1) << 1) | (c >> j & 1))) & 1) << j
        for j in range(32)
    )


def proof(lut):
    table = []
    for a, b, c in product(range(2), repeat=3):
        q = ternary(lut, a, b, c)
        need(q == ((~a & b) | (c & ~b)), "unknown truth table")
        table.append(q)
    lanes = []
    for t in range(32):
        a, b, c = 4 * t, 4, t // 8
        q = ternary(lut, a, b, c)
        need(
            q == ((~a & b) | (c & ~b)) == ((c | 4) ^ ((t & 1) << 2)),
            "unknown packet address",
        )
        need(q < 8 and (t % 2 or q == c + 4), "wrong retained column")
        lanes.append(q)
    return {"bits": table, "lanes": lanes, "truth": sha(encode([table, lanes]))}


def sources(stock, rows, pages):
    need(
        sha(encode(rows)) == ir.route.full.WORDS
        and rows[2214] == LINE
        and rows[1041] == ("", "IMAD.SHL.U32", ["R2", "R3", "0x4", "RZ"])
        and rows[2188] == ("", "SHF.R.U32.HI", ["R25", "RZ", "0x3", "R3"]),
        "changed packet selection",
    )
    p = pages["fold"]
    need(
        set(pages) == set(ir.PINS)
        and all(sha(pg.program.code) == ir.PINS[k] for k, pg in pages.items())
        and p.physical[233] == 2214
        and p.program.entries[233] == "Lop"
        and p.program.row(233) == (17, 327, 4, 0, 20, 2, 521, 25, *([0] * 8), 46, 0)
        and p.program.constants[9] == 4,
        "unbound literal",
    )
    need(
        sha(stock["main.cpp"]) == BEFORE and set(stock) == set(prior.BASE),
        "foreign observer",
    )
    record = proof(p.program.row(233)[16])
    body = prior.redirect(stock["main.cpp"], [(MARK + READ, MARK + CALC, 1)])
    need(
        body.count(b"case 0x2e") == 0 and body.count(b'reject("unknown-logic")') == 1,
        "escaped literal",
    )
    return stock | {"main.cpp": body}, record


def mutations(page):
    need(
        page.kind == "fold" and sha(page.program.code) == ir.PINS["fold"],
        "different image",
    )
    op = ir.si.INST
    offset = len(page.program.code) - (len(page.physical) - 233) * op.size
    for name, i, x in (
        ("table", 16, 0x78),
        ("invert", 16, 0xD1),
        ("lhs", 5, 25),
        ("rhs", 7, 2),
        ("lane", 4, 21),
        ("mask", 6, 328),
    ):
        src = bytearray(page.program.code)
        row = list(op.unpack_from(src, offset))
        need(row[i] != x, "inactive mutation")
        row[i] = x
        op.pack_into(src, offset, *row)
        yield "logic" + name, bytes(src), "compact-logic", 233
