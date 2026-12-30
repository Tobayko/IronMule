"""Adapt only the observer's view sizes and frozen instruction positions."""

from ironmule._experience_store import encode, sha

from . import dream_tensor623_order as previous
from . import dream_tensor633_ir as ir
from .dream_match import need

LABELS = previous.LABELS
LAYOUT = previous.LAYOUT | {"single": tuple(v - 18 for v in previous.LAYOUT["single"])}
SOURCE = {
    "main.cpp": "799dc7100a07eda0364d35cfe730e2e115d4ee56eb96ce10657721e69af4513b",
    "ptx.hpp": "100a9fd5338bd29a66b883a2838967b64c5c2c5fa4e668e25f712dc0e2746e8d",
    "wide.hpp": "472e244fb3e0d21b77db4308046dae4e2b29ade9ca8d5ab0e6f581fcb0b58e75",
}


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


def sources(stock, rows, pages):
    need(
        sha(encode(rows)) == ir.route.full.WORDS
        and rows[2196] == previous.lut.LINE
        and rows[1041] == ("", "IMAD.SHL.U32", ["R2", "R3", "0x4", "RZ"])
        and rows[2170] == ("", "SHF.R.U32.HI", ["R25", "RZ", "0x3", "R3"]),
        "changed packet selection",
    )
    p = pages["fold"]
    need(
        set(pages) == set(ir.PINS)
        and all(sha(pg.program.code) == ir.PINS[k] for k, pg in pages.items())
        and p.physical[233] == 2196
        and p.program.entries[233] == "Lop"
        and p.program.row(233) == (17, 327, 4, 0, 20, 2, 521, 25, *([0] * 8), 46, 0)
        and p.program.constants[9] == 4,
        "unbound literal",
    )
    need({k: sha(v) for k, v in stock.items()} == SOURCE, "changed arithmetic observer")
    record = previous.lut.proof(p.program.row(233)[16])
    for name, obj in pages.items():
        at = schedule(name, obj.program.entries)
        need(
            obj.kind == name
            and all(obj.program.row(i)[1] == ir.si.TRUE for i in at)
            and len(obj.program.entries) == ir.VIEW[name],
            "unapproved delivery",
        )

    def table(labels):
        return "{" + ",".join(map(str, labels["single"])) + "}"

    edits = [
        ("m.phase==3?803u:1046u", "m.phase==3?797u:1028u", 1),
        ("1045u", "1027u", 2),
        (table(previous.LAYOUT), table(LAYOUT), 1),
    ]
    body = previous.lut.prior.redirect(stock["main.cpp"], edits)
    need(
        body.count(previous.lut.CALC.encode()) == 1
        and body.count(b"case 0x2e") == 0
        and body.count(b'reject("unknown-logic")') == 1,
        "lost logic predicate",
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
