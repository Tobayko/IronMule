"""Trace selected SASS epilogues to their two reduction roots.

This proof is path-local. It checks ordered register dependencies and
the sink at every store. Linking those roots to physical model planes,
branch coverage, store addresses and numerical agreement are separate
obligations. No approximate host exponential is used as a device oracle.
"""

import re
from dataclasses import dataclass

from .trial_history import require

REG = re.compile(r"R(?:0|[1-9][0-9]{0,2})")
COEFFICIENT = "-1.4426950216293334961"
UNARY = {
    "MUFU.EX2": ("scaled", "power"),
    "FADD.FTZ": ("power", "added"),
    "MUFU.RCP": ("added", "inverse"),
}
ALU = (*UNARY, "FMUL.FTZ", "STG.E")
DEF = (
    "LDS",
    "S2R",
    "SHF.R.S32.HI",
    "SHF.R.U32.HI",
    "IMAD",
    "IMAD.SHL.U32",
    "IMAD.MOV.U32",
    "LOP3.LUT",
    "LEA.HI",
    "LEA",
    "LEA.HI.X",
    "LEA.HI.X.SX32",
    "IADD3",
    "SEL",
    "IMAD.X",
    "IMAD.IADD",
    "IMAD.WIDE",
    "IMAD.WIDE.U32",
)
CONTROL = (
    "BRA",
    "EXIT",
    "BSSY",
    "BSYNC",
    "S2UR",
    "USHF.L.U32",
    "USHF.R.S32.HI",
    "UIMAD",
    "ULDC",
    "ULDC.64",
    "NOP",
)


def _reg(value):
    require(type(value) is str and REG.fullmatch(value) and int(value[1:]) < 255)
    return value


@dataclass(frozen=True, slots=True)
class Product:
    stage: str
    gate: str
    up: str | None
    chain: tuple


def _writes(op, terms):
    if op in CONTROL or op.startswith("ISETP."):
        return ()
    require(op in DEF)
    dest = _reg(terms[0])
    if op.startswith("IMAD.WIDE"):
        return dest, _reg("R" + str(1 + int(dest[1:])))
    return (dest,)


def trace(block, outputs):
    """Recognize up * (gate * reciprocal(1 + exp2(gate * -log2(e))))."""
    require(
        type(block) is list
        and 7 <= len(block) <= 256
        and type(outputs) is int
        and outputs in (1, 2)
    )
    state = {}
    inputs = set()
    writes = set()
    sinks = []
    executed = []

    def live(reg):
        _reg(reg)
        require(reg not in writes and reg not in inputs)
        inputs.add(reg)
        return reg

    for pc, row in enumerate(block):
        require(
            type(row) is tuple and len(row) == 3 and type(row[2]) is list and row[2]
        )
        guard, op, terms = row
        require(
            type(guard) is str
            and type(op) is str
            and all(type(v) is str for v in terms)
        )
        if op not in ALU:
            for dest in _writes(op, terms):
                state.pop(dest, None)
                writes.add(dest)
            continue
        require(guard == "")
        executed.append(pc)
        if op == "STG.E":
            require(len(terms) == 2 and re.fullmatch(r"\[R[0-9]+\.64\]", terms[0]))
            value = state.get(_reg(terms[1]))
            require(value and value.stage == "result")
            sinks.append(Product("store", value.gate, value.up, value.chain + (pc,)))
            continue
        dest = _reg(terms[0])
        if op in UNARY:
            require(
                len(terms) == (3 if op == "FADD.FTZ" else 2)
                and (op != "FADD.FTZ" or terms[-1] == "1")
            )
            value = state.get(_reg(terms[1]))
            source, target = UNARY[op]
            require(value and value.stage == source)
            item = Product(target, value.gate, None, value.chain + (pc,))
        else:
            require(len(terms) == 3)
            x, y = terms[1:]
            if y == COEFFICIENT:
                item = Product("scaled", live(x), None, (pc,))
            else:
                _reg(x)
                _reg(y)
                pairs = [
                    (state[reg], other)
                    for reg, other in ((x, y), (y, x))
                    if reg in state
                ]
                require(len(pairs) == 1)
                value, other = pairs[0]
                if value.stage == "inverse":
                    require(other == value.gate and other not in writes)
                    item = Product("silu", other, None, value.chain + (pc,))
                else:
                    require(value.stage == "silu")
                    item = Product(
                        "result", value.gate, live(other), value.chain + (pc,)
                    )
        writes.add(dest)
        state[dest] = item
    used = sorted(pc for result in sinks for pc in result.chain)
    require(
        len(sinks) == outputs
        and len(inputs) == 2 * outputs
        and len(used) == 7 * outputs
        and used == executed
    )
    return tuple(sinks)


def producers(loop, sinks):
    """Require each root's last definition to be an unguarded fused update."""
    require(
        type(loop) is list
        and 1 <= len(loop) <= 1024
        and type(sinks) is tuple
        and len(sinks) in (1, 2)
    )
    require(
        all(
            type(s) is Product and s.stage == "store" and _reg(s.gate) and _reg(s.up)
            for s in sinks
        )
    )
    needs = {v for pair in sinks for v in (pair.gate, pair.up)}
    require(len(needs) == 2 * len(sinks))
    sources = {}
    for i, (guard, op, fields) in enumerate(loop):
        require(type(fields) is list and fields and type(op) is str)
        if op.startswith("ST"):
            continue
        if op == "SHFL.IDX":
            require(len(fields) == 5 and fields[0] == "PT")
            dest = _reg(fields[1])
        else:
            dest = fields[0]
        if op == "FFMA.FTZ":
            require(len(fields) == 4)
        if not REG.fullmatch(dest):
            continue
        n = (
            4
            if op.startswith(("LDSM.16.M88.4", "IMMA.", "LDG.E.128", "LDS.128"))
            else 2
            if op.startswith(("IMAD.WIDE", "LDS.64", "LDG.E.64", "CS2R"))
            else 1
        )
        for offset in range(n):
            reg = f"R{int(dest[1:]) + offset}"
            if reg in needs:
                sources[reg] = (i, guard, op)
    require(
        set(sources) == needs
        and all((g, op) == ("", "FFMA.FTZ") for _, g, op in sources.values())
    )
    return tuple((sources[pair.gate][0], sources[pair.up][0]) for pair in sinks)
