"""Use the same arithmetic fault controls on each view plus new gate faults."""

from ironmule._experience_store import sha

from . import dream_nibble528_faults as inherited
from . import dream_tensor633_ir as ir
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


def cases(page):
    need(
        page.kind in ir.PINS and sha(page.program.code) == ir.PINS[page.kind],
        "unbound observer",
    )
    at = page.physical.index(-1)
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
    need(len(attacks) == (8 if page.kind != "pair" else 4), "not all source copies")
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
    need(len(attacks) == (12 if page.kind != "pair" else 10), "missing packet")
    attacks.extend(
        [
            ("nosentinel", omitted, "missing-page-sentinel", at),
            ("sentinelarg", replace(at, block), "missing-page-sentinel", at),
            ("expertbits", replace(20, expert), "wrong-route", 20),
        ]
    )
    gate = load(40)
    gate[-2] = 41 if page.kind != "pair" else 42
    attacks.append(("pairgate", replace(40, gate), "missing-pair-gate", 40))
    if page.kind != "pair":
        second = page.physical.index(-2)
        need(load(second) == load(at) and second in (54, 1027), "wrong width trap")
        attacks.extend(
            [
                (
                    "nowidthsentinel",
                    replace(second, expert),
                    "missing-page-sentinel",
                    second,
                ),
                (
                    "widthsentinelarg",
                    replace(second, block),
                    "missing-page-sentinel",
                    second,
                ),
            ]
        )
        for name, slot, value in (
            ("predicate", 1, 321),
            ("source", 4, 321),
            ("target", 16, 54),
        ):
            gate = load(53)
            need(gate[slot] != value, "inactive fault")
            gate[slot] = value
            attacks.append(
                ("widthgate" + name, replace(53, gate), "missing-width-gate", 53)
            )
        tag = load(45)
        need(tag[4:7] == [322, 4, 328], "unknown tag lookup")
        # Always broadcast false. Every clean batch begins with a tagged row.
        tag[5] = 328
        attacks.append(("widthtag", replace(45, tag), "wrong-width-route", 45))
        cutoff = load(47)
        need(
            cutoff[4:7] == [321, 2, ir.si.REGISTERS + rows.constants.index(2)],
            "wrong width test",
        )
        # Block both real lengths on the fold view. Admit all on single.
        cutoff[6] = (
            328 if page.kind == "fold" else ir.si.REGISTERS + rows.constants.index(255)
        )
        attacks.append(("widthcutoff", replace(47, cutoff), "wrong-width-route", 47))
    return [*base_cases(page), *attacks]


def cover_faults(page):
    """Challenge every actually emitted select bit, row bank and inner index."""
    need(
        page.kind == "single" and sha(page.program.code) == ir.PINS["single"],
        "different row calculation",
    )
    p = page.program
    for tag, at, before, after in (
        ("bank1", 1104, 48, 16),
        ("bank2", 1101, 80, 16),
        ("bank3", 1088, 112, 48),
        ("inner1", 1106, 7, 6),
        ("inner2", 1102, 7, 6),
        ("inner3", 1089, 7, 6),
        ("gate1", 1122, 8, 4),
        ("gate2", 1132, 8, 4),
        ("gate3", 1128, 8, 4),
    ):
        pos = page.physical.index(at)
        row = list(p.row(pos))
        need(
            p.entries[pos] == ("LopPred" if tag.startswith("gate") else "Lop")
            and row[6] == ir.si.REGISTERS + p.constants.index(before)
            and row[-2] == 192,
            "different row selection",
        )
        row[6] = ir.si.REGISTERS + p.constants.index(after)
        src = bytearray(p.code)
        opcode = ir.si.INST
        opcode.pack_into(src, len(src) - (len(p.entries) - pos) * opcode.size, *row)
        yield "cover" + tag, bytes(src), "weight-address", pos
