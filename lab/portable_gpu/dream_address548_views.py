"""Bounds-check inactive-view protection using the actual two path maps."""

from ironmule._experience_store import sha

from . import dream_address544_ir as ir
from . import dream_address545_faults as previous
from .dream_match import need


def slot(page):
    need(
        page.kind in ir.PINS and sha(page.program.code) == ir.PINS[page.kind],
        "unexpected interpreter",
    )
    physical = page.physical
    n = len(page.program.entries)
    at = page.sentinel
    need(
        n == len(physical) == ir.VIEW[page.kind]
        and physical.count(-1) == 1
        and physical.index(-1) == at
        and 0 <= at < n
        and page.program.entries[at] == "Halt"
        and at == (ir.STOP if page.kind == "single" else n - 1),
        "unbound inactive branch",
    )
    return at


def build(stock, pages):
    need(
        set(pages) == set(ir.PINS) and all(k == p.kind for k, p in pages.items()),
        "incomplete views",
    )
    text = stock["main.cpp"].decode("ascii")
    old = "if(used_page) check(program[used_page==1 ? 41 : 1067].op==Halt,"
    first = slot(pages["single"])
    last = slot(pages["pair"])
    new = f"""const U dead = used_page==1 ? {first}u : {last}u;
    check(used_page && dead<m.count && (used_page==1 || dead+1==m.count) &&
          program[dead].op==Halt && program[dead].pred==pt &&
          !program[dead].arity && !program[dead].imm && !program[dead].aux,"""
    need(
        text.count(old) == text.count('"missing-page-sentinel"') == 1,
        "missing former observer",
    )
    change = ir.audit.generation.g.CHANGE
    after = change(text, old, new)
    need(
        change(after, new, old) == text and after.count('"wrong-route"') == 1,
        "unbound dispatch",
    )
    return stock | {"main.cpp": after.encode("ascii")}


def cases(page):
    at = slot(page)
    rows = page.program
    op = ir.si.INST
    base = len(rows.code) - op.size * len(rows.entries)

    def offset(i):
        return base + i * op.size

    def load(i):
        return list(op.unpack_from(rows.code, offset(i)))

    def replace(i, values):
        out = bytearray(rows.code)
        op.pack_into(out, offset(i), *values)
        return bytes(out)

    block = load(at)
    need(block[1] == ir.si.TRUE and not any(block[2:]), "trap arguments")
    block[-2] = 1
    expert = load(20)
    need(
        expert[4:7] == [7, 4, ir.si.REGISTERS + rows.constants.index(255)]
        and expert[-2] == 192,
        "unknown expert extraction",
    )
    omitted = replace(at, expert)
    expert[6] = ir.si.REGISTERS + rows.constants.index(1)
    return [
        *previous.cases(page),
        ("nosentinel", omitted, "missing-page-sentinel", at),
        ("sentinelarg", replace(at, block), "missing-page-sentinel", at),
        ("expertbits", replace(20, expert), "wrong-route", 20),
    ]
