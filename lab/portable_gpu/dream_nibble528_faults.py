"""Single-site interventions against a fully bound CPU interpretation."""

import struct

from ironmule._experience_store import sha

from . import dream_nibble527_ir as core
from .dream_match import need

si = core.si


def mutations(page, sites):
    p = page.program
    n = len(p.entries)
    at = len(p.code) - n * si.INST.size
    need(
        at == si.ir.HEADER.size + 8 * len(p.constants) and 0 < len(p.constants) < 255,
        "invalid literals",
    )

    def get(i):
        return list(si.INST.unpack_from(p.code, at + i * si.INST.size))

    def edit(i, values, extra=None):
        data = bytearray(p.code)
        row = get(i)
        for k, v in values.items():
            row[k] = v
        si.INST.pack_into(data, at + i * si.INST.size, *row)
        if extra is not None:
            header = list(si.ir.HEADER.unpack_from(data))
            need(header[-1] == len(p.constants), "missing literal")
            header[-1] += 1
            si.ir.HEADER.pack_into(data, 0, *header)
            data[at:at] = struct.pack("<Q", extra)
        return bytes(data)

    next_word = si.REGISTERS + len(p.constants)
    for k in ("low", "high", "exchange", "inverse", "upper_mask"):
        for j, i in enumerate(sites[k]):
            row = get(i)
            error = "different"
            if k in ("low", "high"):
                body = edit(i, {16: 1 - row[16]})
                error = "nibble"
            elif k == "exchange":
                need(row[16] == 0x1C1F and row[6] < 4, "unknown exchange")
                body = edit(i, {6: (row[6] + 1) % 4})
            elif k == "inverse":
                need(
                    row[6] == si.REGISTERS + p.constants.index(core.INVERSE),
                    "wrong factor",
                )
                body = edit(i, {6: next_word}, core.BAD)
            else:
                index = si.REGISTERS + p.constants.index(0xF0F0F0F0)
                need(row[5:8].count(index) == 1, "unknown mask")
                body = edit(i, {row[5:8].index(index) + 5: next_word}, 0xE0E0E0E0)
            yield k.replace("_", "") + f"{j:02}", body, error, i

    ix = sites["exchange"][0]
    yield "mask", edit(ix, {16: 31}), "shuffle-mask", ix
    yield "index", edit(ix, {6: 4}), "shuffle-mask", ix
    yield "predicate", edit(ix, {1: 320}), "shuffle-mask", ix
    ix = sites["high"][0]
    yield "invaliddot", edit(ix, {16: 2}), "dot-operands", ix
    yield "dotbase", edit(ix, {5: 1}), "dot-operands", ix
    a, b = p.entries.index("Header"), p.entries.index("Wait")
    need(0 < a < b, "unverified header order")
    first, last = at + a * si.INST.size, at + (b + 1) * si.INST.size
    bad = (
        p.code[:first]
        + p.code[first + si.INST.size : last]
        + p.code[first : first + si.INST.size]
        + p.code[last:]
    )
    yield "late", bad, "late-header", a
    yield "address", edit(a, {16: get(a)[16] ^ 16}), "weight-address", a
    yield "layout", b"OLD!" + p.code[4:], "layout", None
    yield "truncated", p.code[:-1], "short-input", None
    yield "long", p.code + b"\x00", "input-length", None


def cases(page):
    need(
        sha(page.program.code)
        == "a4e7cc367799c7c54b7bd7294804bd5a5bfff872fa3c1681e6b35616be08d553",
        "unknown scalar verifier",
    )
    changes = core.changes(page)
    return list(mutations(page, changes))
