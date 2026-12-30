"""Bounds-check inactive-view protection using the actual two path maps."""

from ironmule._experience_store import sha

from . import dream_address544_host as host
from . import dream_dispatch546_binding as route
from . import dream_frontier584_ir as ir
from . import dream_nibble528_faults as inherited
from .dream_match import need


def base_cases(page):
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
    change = ir.audit.code.g.CHANGE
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
        expert[4:7] == [9, 5, ir.si.REGISTERS + rows.constants.index(255)]
        and expert[-2] == 192,
        "unknown expert extraction",
    )
    omitted = replace(at, expert)
    expert[6] = ir.si.REGISTERS + rows.constants.index(1)
    attacks = []
    for i, opname in enumerate(rows.entries):
        if opname != "Copy":
            continue
        record = load(i)
        need(
            record[-1] in (0, 144) and record[-2] % 16 == 0, "unrecognized weight copy"
        )
        record[-1] ^= 16
        attacks.append((f"wrongcopy{i}", replace(i, record), "weight-address", i))
    need(len(attacks) == (8 if page.kind == "single" else 4), "not all source copies")
    fill = load(rows.entries.index("Fill"))[0]
    for i, opname in enumerate(rows.entries):
        if opname not in ("Panel", "Fill"):
            continue
        record = load(i)
        need(
            record[-1] == 0 and 0 <= record[5] < 118 and record[5] % 2 == 0,
            "unbound Y vector",
        )
        if opname == "Panel":
            need(record[2] == 2 and record[6] == 0, "unmasked panel")
            record[0], record[2], record[6] = fill, 3, ir.si.TRUE
        else:
            need(record[2] == 3 and record[6] in (321, 4417), "unknown mask")
            flipped = record.copy()
            flipped[6] ^= 4096
            attacks.append((f"wrongmask{i}", replace(i, flipped), "zero-fill", i))
        record[-1] = 16
        attacks.append((f"wrongplane{i}", replace(i, record), "plane-address", i))
    need(len(attacks) == (12 if page.kind == "single" else 10), "missing packet")
    return [
        *base_cases(page),
        *attacks,
        ("nosentinel", omitted, "missing-page-sentinel", at),
        ("sentinelarg", replace(at, block), "missing-page-sentinel", at),
        ("expertbits", replace(20, expert), "wrong-route", 20),
    ]


def sources(rows, pages):
    prefix = ir.route.decode(rows)
    decision, expert = (int(q[1:]) for q in (prefix.decision, prefix.expert))
    need(
        prefix.operations
        and len(prefix.operations) == ir.STOP
        and 0 <= decision < 120
        and 0 <= expert < 120
        and decision != expert
        and rows[ir.STOP - 2]
        == ("", "ISETP.NE.AND", ["P0", "PT", prefix.decision, "RZ", "PT"]),
        "unverified route",
    )
    scope = dict(
        decision=decision, expert=expert, at=ir.STOP - 1, **route.observe(prefix)
    )
    old = host.sources()
    text = old["main.cpp"].decode("ascii")
    edits = [
        (route.guard(40, 92, 7), route.guard(scope["at"], decision, expert)),
        (
            "m.count==(m.phase==2?1037u:1070u)",
            f"m.count==(m.phase==2?{ir.VIEW['pair']}u:{ir.VIEW['single']}u)",
        ),
        ('"IA44"', '"IP64"'),
    ]
    revised = text
    for a, b in edits:
        revised = host.parent.change(revised, a, b)
    restore = revised
    for a, b in reversed(edits):
        restore = host.parent.change(restore, b, a)
    need(
        restore == text
        and revised.count('"wrong-route"') == 1
        and revised.count("if(used_page && current==40)") == 1,
        "observer drift",
    )
    return build(old | {"main.cpp": revised.encode("ascii")}, pages), scope
