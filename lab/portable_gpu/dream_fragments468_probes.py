"""Independent negative controls for operand liveness and reaching guards."""

from dataclasses import replace

from . import dream_fragments468_flow as analyzer
from . import dream_fragments471_receipts as proof
from .dream_match import need

ir = analyzer.ir
get = proof.get


def replace_row(program, i, j, value):
    raw = bytearray(program.code)
    item = list(program.row(i))
    need(item[j] != value, "unchanged operand")
    item[j] = value
    start = ir.ir.HEADER.size + 8 * len(program.constants) + ir.INST.size * i
    ir.INST.pack_into(raw, start, *item)
    return replace(program, code=bytes(raw))


def faults(text, image, arm):
    limit = image["registers"]
    instructions = ir.listing.parse(text, image, arm)
    p = ir.decode(text, image, arm)
    report = analyzer.analyze(instructions, p, limit)
    m = p.entries.index("Matrix")
    dot = p.entries.index("Dot")
    ld = p.entries.index("Header")
    checks = {}

    def reject(k, op, terms):
        try:
            op()
        except ValueError as exc:
            why = str(exc)
            need(any(word in why for word in terms), f"unrelated failure in {k}")
            checks[k] = why
        else:
            raise ValueError(f"unnoticed mutation in {k}")

    def change(site, offset, new):
        return analyzer.analyze(instructions, replace_row(p, site, offset, new), limit)

    shape = ("span", "width disagreement")
    reject("mma_source", lambda: change(dot, 5, p.row(dot)[5] ^ 4), shape)
    reject("mma_second", lambda: change(dot, 6, p.row(dot)[6] ^ 1), ("span",))
    reject("header_width", lambda: change(ld, 4, limit - 1), ("span",))
    reject("matrix_dest", lambda: change(m, 4, p.row(m)[4] ^ 4), shape)
    reject("back_edge", lambda: change(p.leave + 1, -2, p.begin + 1), ("branch",))
    reject("guard", lambda: change(p.leave, 1, ir.TRUE), ("different IR",))
    reject(
        "typed_link", lambda: change(dot, 0, ir.OPS.index("Scale")), ("different IR",)
    )
    reject("extra_operand", lambda: change(m, 15, 4), ("invalid operands",))

    # Amend both instruction and translation for these controls. A transcript
    # identity check would already catch these in real use. Here the independent
    # path proof must fail on an actual read before a reaching definition.
    first = next(
        i
        for i, (pred, op, _) in enumerate(instructions)
        if op == "LDG.E.CONSTANT" and pred == "@!P0"
    )
    label = next(
        i
        for i, (pred, op, _) in enumerate(instructions)
        if op == "STS" and pred == "@!P0"
    )

    def swap(i):
        inp = list(instructions)
        inp[i] = ("@P0", *instructions[i][1:])
        return analyzer.analyze(inp, replace_row(p, i, 1, ir._pred("P0")), limit)

    reject("changed_guard", lambda: swap(first), ("uninitialized register",))
    reject("guard_read", lambda: swap(label), ("uninitialized register",))
    trigger = next(
        i
        for i in range(first + 1, label)
        if p.entries[i] in ("Ge", "Uge", "Gt", "Ugt", "NeAnd", "NeOr")
        and p.row(i)[4] != 320
    )

    def alter():
        inp = list(instructions)
        pred, op, args = inp[trigger]
        inp[trigger] = (pred, op, ["P0", *args[1:]])
        return analyzer.analyze(inp, replace_row(p, trigger, 4, 320), limit)

    reject("reassigned_flag", alter, ("uninitialized register",))
    need(len(checks) == 11, "missing negative check")
    return report, checks


def all_parents(raw):
    before = get(raw, "before468")
    measured = get(raw, "exposure437")
    need(
        before["measured_exposure"] == measured["exposures"]["q4_j16"]
        and not before["device_execution"]
        and not before["qualified"],
        "wrong family",
    )
    checks = {}
    for k in proof.gen.PARENTS:
        doc = get(raw, "asm-" + k)
        text = proof.text(raw["sass-" + k + ".z"], 512 << 10)
        need(proof.sha(text) == doc["step"]["stdout"], "unbound listing")
        data, checks[k] = faults(text, doc["image"], k)
        proof.same(before["arms"][k], data)
    need(len(set(before["arms"])) == len(checks) == 4, "missing controls")
    return checks
