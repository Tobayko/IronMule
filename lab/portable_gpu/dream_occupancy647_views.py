"""Re-decode every page and prove byte identity off the one selected operand."""

import struct
from dataclasses import replace

from ironmule._experience_store import sha

from . import dream_occupancy647_route as route
from . import dream_tensor634_boundary as timing
from .dream_match import need

ir = route.ir
si = ir.si
SOURCE = {
    "main.cpp": "434961aedcf48bd10378548369453f2c0fffb9041a51dffc71ed3ccd1dc34c02",
    "ptx.hpp": "100a9fd5338bd29a66b883a2838967b64c5c2c5fa4e668e25f712dc0e2746e8d",
    "wide.hpp": "472e244fb3e0d21b77db4308046dae4e2b29ade9ca8d5ab0e6f581fcb0b58e75",
}


def _local(rows, position, physical, kind):
    if physical < 0:
        need(physical in (-1, -2), "unexpected sentinel")
        return ir.old.prefix.TRAP
    pred, op, args = rows[physical]
    if op in ("BRA", "BSSY", "CALL.REL.NOINC"):
        address = si._hex(args[-1])
        need(address % 16 == 0, "unaligned edge")
        target = address // 16
        if physical == 40 and kind == "pair" and target == 1033:
            target = -1
        if physical == 1044 and kind == "single" and target == 2018:
            target = -2
        need(target in position, "cross-page edge")
        args = [*args[:-1], hex(16 * position[target])]
    return pred, op, args


def _translate(rows, page):
    """Keep the original constant *numbering*. Operands come from the new stream."""
    kind = page.kind
    before = page.program
    need(sha(before.code) == ir.PINS[kind] and len(rows) == ir.WORDS, "unknown page")
    index = {v: i for i, v in enumerate(page.physical)}
    need(len(index) == ir.VIEW[kind], "missing positions")
    dec = ir.Decoder(len(index), 118)
    dec.constants = {v: i for i, v in enumerate(before.constants)}
    for logical, physical in enumerate(page.physical):
        dec.decode(_local(rows, index, physical, kind))
        need(len(dec.data) == logical + 1, "not one instruction")
    need(
        tuple(dec.constants) == before.constants
        and tuple(dec.names) == before.entries
        and tuple(dec.constants.values()) == tuple(range(len(dec.constants))),
        "changed literal table or operators",
    )
    start = si.ir.HEADER.size
    table = struct.pack(f"<{len(dec.constants)}Q", *dec.constants)
    body = before.code[:start] + table + b"".join(dec.data)
    updated = replace(before, code=body)
    if kind == "pair":
        need(updated == before and route.SITE not in index, "changed paired path")
    else:
        at = index[route.SITE]
        need(
            at == 47 and dec.names[at] == "Uge" and before.constants[9:11] == (4, 2),
            "unknown width site",
        )
        old = before.row(at)
        actual = updated.row(at)
        need(
            old[4:8] == (321, 2, 522, 327) and actual == (*old[:6], 521, *old[7:]),
            "different width operand",
        )
        # Require byte identity before and after the instruction including
        # padding and all sentinels. Check the packed instruction separately.
        off = start + len(table) + at * si.INST.size
        need(
            body[:off] == before.code[:off]
            and body[off + si.INST.size :] == before.code[off + si.INST.size :]
            and body[off : off + si.INST.size] == si.INST.pack(*actual),
            "other operand changed",
        )
    timing.schedule(kind, updated.entries)
    return replace(page, program=updated)


def translate(old, rows):
    need(route.predicate(old, rows) == 4, "unapproved threshold")
    pages = ir.inspect(old)
    return {k: _translate(rows, p) for k, p in pages.items()}


def sources(stock):
    """Widen exactly the three independent read-only diagnostic checks."""
    need({k: sha(v) for k, v in stock.items()} == SOURCE, "unknown observer")
    change = timing.previous.lut.prior.redirect
    return {
        "wide.hpp": stock["wide.hpp"],
        "ptx.hpp": change(
            stock["ptx.hpp"], [("live>=1 && live<=2", "live>=1 && live<=4", 1)]
        ),
        "main.cpp": change(
            stock["main.cpp"],
            [
                ("enabled(321,t)==(active>=3)", "enabled(321,t)==(active>=5)", 1),
                (
                    "d.live && d.live<=2 && !d.legacy",
                    "d.live && d.live<=4 && !d.legacy",
                    1,
                ),
            ],
        ),
    }
