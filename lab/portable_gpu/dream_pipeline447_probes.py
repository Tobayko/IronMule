"""Operand mutations after binary verification. No modified code executes.

Use the same bounded decoder for the replacement instruction. Require
an unchanged opcode, a changed record, and a semantic failure in the
targeted phase. An error in the decoder itself does not count.
"""

import struct
from dataclasses import replace

from . import dream_pipeline447_finish as finish
from . import dream_warp437_faults as faults
from .dream_match import need

si = finish.si
data = finish.data
reject = faults._reject


def alter(p, code, regs, pc, column, replacement):
    body = faults.replace(code, pc, column, replacement)
    decoder = si.Decoder(len(code), regs)
    decoder.constants = dict(zip(p.constants, range(len(p.constants)), strict=True))
    decoder.decode(body[pc])
    need(decoder.names == [p.entries[pc]], "altered opcode")
    table = tuple(decoder.constants)
    head = si.ir.HEADER
    items = head.unpack_from(p.code)
    prefix = head.pack(*items[:-1], len(table)) + struct.pack(f"<{len(table)}Q", *table)
    offset = head.size + len(p.constants) * 8
    begin = offset + si.INST.size * pc
    chunk = decoder.data[0]
    q = replace(
        p,
        constants=table,
        code=prefix + p.code[offset:begin] + chunk + p.code[begin + si.INST.size :],
    )
    need(q.row(pc) != p.row(pc), "identical operand")
    return q, body


def path(arm, p, code, regs, traces, positive):
    table = {}
    layout = si.ir.gen.path(arm)
    width = layout.local.width
    active = [i for i in range(p.leave + 2, len(code)) if traces[4][i][1]]
    registers = positive["operands"]["registers"]
    branches = positive["outputs"]
    term = branches[0]["sites"]

    def first(op, match=lambda _: True):
        return next(
            i for i in range(p.begin, p.leave) if code[i][1] == op and match(code[i][2])
        )

    def reduce(op, pc, column, x):
        q, body = alter(p, code, regs, pc, column, x)

        def run():
            view = data.View(body, q, layout)
            finish.upper.Fold(view, q, 0, view.obligations(0, arm)).finish()

        reject(table, op, run)

    def tail(op, pc, column, x):
        q, body = alter(p, code, regs, pc, column, x)

        def run():
            view = data.View(body, q, layout)
            outs = finish.check_exit(q, body, view, registers, active)
            finish.stores.audit(q, view, outs)

        reject(table, op, run)

    def link(op):
        return next(i for i in range(term[0], term[-1]) if p.entries[i] == op)

    # Mutations change real operands. They are never reassembled as plausible binaries.
    reduce(
        "header_parity", first("LOP3.LUT", lambda t: t[:2] == ["P0", "RZ"]), 3, "0x2"
    )
    reduce(
        "q4_nibble", first("LOP3.LUT", lambda t: t[2] == "0xf0f0f0f"), 2, "0xf0f0f0e"
    )
    transfer = first("SHFL.IDX")
    route = code[transfer][2][3]
    alternate = first("SHFL.IDX", lambda t: t[3] != route)
    reduce("source_index", transfer, 3, code[alternate][2][3])
    carrier = first("SHFL.IDX", lambda t: t[2] != code[transfer][2][2])
    reduce("carrier", transfer, 2, code[carrier][2][2])
    unpack = first("HADD2.F32")
    val = code[unpack][2][-1]
    reduce(
        "scale_half",
        unpack,
        -1,
        val[:-6] + (".H0_H0" if val.endswith("1") else ".H1_H1"),
    )
    dot = first(data.m.MMA)
    other = first(data.m.MMA, lambda t: t[2] != code[dot][2][2])
    reduce("wrong_column_pair", dot, 2, code[other][2][2])
    matrix = first(data.m.LD)
    alt = first(data.m.LD, lambda t: t[1] != code[matrix][2][1])
    reduce("fragment_base", matrix, 1, code[alt][2][1])
    fma = first(data.m.FUSED)
    crossed = next("R" + str(x) for x in registers if "R" + str(x) != code[fma][2][3])
    reduce("loop_carry", fma, 3, crossed)
    reduce("dot_factor", fma, 2, code[fma][2][1])
    tail("id_offset", term[0], 1, code[branches[-1]["sites"][0]][2][1])
    tail("wrong_gate", term[1], 1, "R" + str(branches[0]["up"]))
    tail("activation_factor", term[1], 2, "0.5")
    tail("denominator", term[3], 2, "0.5")
    tail("mixed_gate", term[5], 1, "R" + str(branches[1]["gate"]))
    tail("mixed_up", term[6], 1, "R" + str(branches[-1]["up"]))
    tail("store_operand", term[7], 1, "R" + str(branches[-1]["gate"]))
    tail("stride", link("Product"), 2, "0x100")
    tail("row", link("Product"), 3, "RZ")
    tail("scale", link("LeaC"), -1, "0x3")
    tail("base", link("HiX"), 2, "c[0x0][0x188]")
    tail("carry", link("HiX"), -1, "P6")
    if width == 16:
        tail("cross_stripe", branches[2]["sites"][6], 1, "R" + str(branches[0]["up"]))
    return table


def coverage(p, traces, columns, arm):
    width = si.ir.gen.path(arm).local.width
    cases = [columns[i : i + 24] * 8 for i in range(0, 96, 24)]
    cases.append([x[1] for x in finish.activity.descriptors(width)])
    table = {}
    for part in range(5):
        row = traces[part]
        cohort = [
            i
            for i in range(p.leave + 2, len(row))
            if row[i][1] and p.entries[i] == "Store"
        ]
        a, b = cohort[0], cohort[-1]
        bad = [r.copy() for r in traces]
        for position, delta in ((a, -1), (b, 1)):
            n, m, w = row[position]
            bad[part][position] = n, m + delta, w
        reject(
            table,
            "one_lane_" + str(part),
            lambda bad=bad: finish.check_trace(p, bad, cases, width),
        )
    return table
