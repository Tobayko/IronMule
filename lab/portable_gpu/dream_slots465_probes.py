"""Adversarial operands, generation boundaries and store masks after decoding."""

from . import dream_pipeline447_probes as adversary
from . import dream_slots465_pipeline as flow
from .dream_match import need

check = flow.retirement
data = flow.data
m = data.m
fault = adversary.reject


def check_stream(p, body, regs, path, period, traces, positive):
    """Only alter decoded values. Never run modified machine instructions."""
    allowed = [i for i in range(p.leave + 2, len(body)) if traces[4][i][1]]
    registers = positive["roots"]["registers"]
    roots = positive["exits"]
    audit = {}

    def change(name, pc, arg, source, tail=False):
        q, code = adversary.alter(p, body, regs, pc, arg, source)

        def run():
            v = data.Sequence(code, q, path, period)
            if tail:
                rows = check.check_exit(q, code, v, registers, allowed)
                check.stores.audit(q, v, rows)
            else:
                flow.fold.Trace(v, q, v.operands()).finish()

        fault(audit, name, run)

    def sites(op):
        return [i for i in range(p.begin, p.leave) if body[i][1] == op]

    def substitute(name, op, index, different=False):
        table = sites(op)
        first = table[-1] if different else table[0]
        peer = next(i for i in table if body[i][2][index] != body[first][2][index])
        change(name, first, index, body[peer][2][index])

    for key, op, j in (
        ("broadcast", "SHFL.IDX", 3),
        ("supplier", "SHFL.IDX", 2),
        ("fragment", m.LD, 1),
        ("matrix_column", m.MMA, 2),
    ):
        substitute(key, op, j)
        if period == 2:
            substitute("late_" + key, op, j, True)
    scope = sites("LOP3.LUT")
    frame = data.Sequence(body, p, path, period)
    parity = frame.static[min(frame.selectors())]
    change("parity", parity, 3, "0x2")
    nibble = next(i for i in scope if body[i][2][2] == "0xf0f0f0f")
    change("nibble", nibble, 2, "0xf0f0f0e")
    pos = sites(m.HALF)[-1]
    value = body[pos][2][-1]
    need(value.endswith((".H1_H1", ".H0_H0")), "unknown high half")
    change(
        "negative",
        pos,
        -1,
        value[:-6] + (".H0_H0" if value.endswith("1") else ".H1_H1"),
    )
    terms = sites(m.FUSED)
    for name, i in [
        ("initial", terms[0]),
        ("carry", terms[len(terms) // 2]),
        ("retired", terms[-1]),
    ]:
        other = next(f"R{n}" for n in registers if f"R{n}" != body[i][2][3])
        change(name, i, 3, other)
    change("weight", terms[0], 2, body[terms[0]][2][1])
    points = roots[0]["sites"]
    for name, offset, col, new in (
        ("paired_id", 0, 1, body[roots[-1]["sites"][0]][2][1]),
        ("gate", 1, 1, "R" + str(roots[0]["up"])),
        ("coefficient", 1, 2, "0.5"),
        ("sum", 3, 2, "0.5"),
        ("mixed", 5, 1, "R" + str(roots[1]["gate"])),
        ("stripe", 6, 1, "R" + str(roots[-1]["up"])),
        ("result", 7, 1, "R" + str(roots[-1]["gate"])),
    ):
        change(name, points[offset], col, new, True)

    def link(op):
        return next(i for i in range(points[0], points[-1]) if p.entries[i] == op)

    for name, op, col, new in (
        ("pitch", "Product", 2, "0x100"),
        ("row", "Product", 3, "RZ"),
        ("scale", "LeaC", -1, "0x3"),
        ("base", "HiX", 2, "c[0x0][0x188]"),
    ):
        change(name, link(op), col, new, True)
    return audit


def generations(p, body, path, period):
    """Exchange like-shaped operands across owners without changing their counts."""
    v = data.Sequence(body, p, path, period)
    base = v.operands()
    slots = base[0]
    output = {}
    for role in ("A", "B", "ds"):
        values = [ix for ix, t in slots.items() if t[0] == role]
        first = values[0]
        a = slots[first]
        stride = 8 if role == "ds" else 4
        for n in (1, 2, 7):
            other = (a[0], a[1] + stride * n, *a[2:])
            j = next(idx for idx in values if slots[idx] == other)
            crossed = {**slots, first: other, j: a}

            def run(modified=crossed):
                flow.fold.Trace(v, p, (modified, *base[1:])).finish()

            fault(output, role + str(n), run)
    return output
