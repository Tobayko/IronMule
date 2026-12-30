"""Prove sensitivity of the two frozen paths, including both headers."""

from ironmule._experience_store import sha

from . import dream_address544_ir as ir
from . import dream_nibble528_faults as inherited
from .dream_match import need


def cases(page):
    need(
        page.kind in ir.PINS and sha(page.program.code) == ir.PINS[page.kind],
        "unexpected interpreter",
    )
    slots = ir.core.changes(page)
    old = list(inherited.mutations(page, slots))
    entries = page.program.entries
    first, second = [i for i, op in enumerate(entries) if op == "Header"]
    need(len(old) == 116 and first < second, "incomplete sensitivity")
    code = bytearray(page.program.code)
    instruction = ir.si.INST
    offset = len(code) - (len(entries) - second) * instruction.size
    item = list(instruction.unpack_from(code, offset))
    expected = 144
    need(item[-2] == expected, "unexpected header displacement")
    item[-2] ^= 16
    instruction.pack_into(code, offset, *item)
    return [*old, ("nextheader", bytes(code), "weight-address", second)]
