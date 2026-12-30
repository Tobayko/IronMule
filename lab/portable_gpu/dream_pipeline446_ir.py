"""Strict operand decoder for the V440 physical SM86 instruction streams.

The caller supplies the complete original transcript. The binary-format
reader verifies every encoded word before this bounded translation. The
result contains only fixed-width indices. No mnemonic becomes host code.
"""

from __future__ import annotations

import re
import struct
from collections import Counter
from dataclasses import dataclass

from ironmule._experience_store import sha

from . import dream_pipeline443 as listing
from . import dream_pipeline445_ir as ir
from .dream_match import need

OPS = [
    "Exit",
    "Jump",
    "Escape",
    "Mark",
    "Join",
    "Halt",
    "Null",
    "Read",
    "Clear",
    "Set",
    "Select",
    "NeAnd",
    "NeOr",
    "Ge",
    "Uge",
    "Gt",
    "Ugt",
    "Lop",
    "LopPred",
    "Add",
    "AddC",
    "AddCC",
    "AddX",
    "Lea",
    "LeaC",
    "Hi",
    "HiX",
    "HiS",
    "HiSX",
    "ShiftR",
    "ShiftRS",
    "ShiftL",
    "Product",
    "ProductHi",
    "ProductX",
    "Wide",
    "WideU",
    "Permute",
    "Half",
    "HalfPair",
    "HalfSigns",
    "Extract",
    "IntFloat",
    "Scale",
    "Fused",
    "Exp",
    "Denominator",
    "Reciprocal",
    "Global",
    "Header",
    "Map",
    "Store",
    "Copy",
    "Fill",
    "Commit",
    "Wait",
    "Fence",
    "Scalar",
    "Shared4",
    "Matrix",
    "Shuffle",
    "Dot",
]
INST = struct.Struct("<16H2I")
REGISTERS = 512
TRUE = 327
ZERO = 328
INVERT = 4096
NEGATE = 8192
BASE = 336
SPECIAL = {"SR_TID.X": 329, "SR_TID.Y": 330, "SR_CTAID.X": 331, "SR_CTAID.Y": 332}
REG = re.compile(r"(U?R)(0|[1-9][0-9]{0,2})")
SHARED = re.compile(r"\[(R[0-9]{1,3}|RZ)(?:\.X([24]))?(?:\+(0x[0-9a-f]{1,4}))?\]")
GLOBAL = re.compile(r"\[(R[0-9]{1,3})\.64(?:\+(0x[0-9a-f]{1,4}))?\]")
CONST = re.compile(r"c\[0x0\]\[(0x[0-9a-f]{2,3})\]")
FLOATS = {
    "-1.4426950216293334961",
    "0.044714998453855514526",
    "0.79788458347320556641",
    "1.7020000219345092773",
    "0.5",
    "1",
}
COMPARE = {
    "ISETP.NE.AND": "NeAnd",
    "ISETP.NE.U32.AND": "NeAnd",
    "ISETP.NE.OR": "NeOr",
    "ISETP.GE.AND": "Ge",
    "ISETP.GE.U32.AND": "Uge",
    "ISETP.GT.AND": "Gt",
    "ISETP.GT.U32.AND": "Ugt",
}
MUL = {
    "IMAD": "Product",
    "IMAD.SHL.U32": "Product",
    "IMAD.IADD": "Product",
    "IMAD.MOV.U32": "Product",
    "IMAD.HI": "ProductHi",
    "IMAD.X": "ProductX",
    "IMAD.WIDE": "Wide",
    "IMAD.WIDE.U32": "WideU",
}
LEA = {"LEA.HI": "Hi", "LEA.HI.X": "HiX", "LEA.HI.SX32": "HiS", "LEA.HI.X.SX32": "HiSX"}
SHIFT = {
    "SHF.R.S32.HI": "ShiftRS",
    "SHF.R.U32.HI": "ShiftR",
    "USHF.R.S32.HI": "ShiftRS",
    "SHF.L.U32": "ShiftL",
    "USHF.L.U32": "ShiftL",
}
SIMPLE = {
    "EXIT": ("Exit", []),
    "NOP": ("Null", []),
    "LDGDEPBAR": ("Commit", []),
    "DEPBAR.LE": ("Wait", ["SB0", "0x0"]),
    "BAR.SYNC.DEFER_BLOCKING": ("Fence", ["0x0"]),
}


def _hex(token):
    need(re.fullmatch("0x[0-9a-f]{1,8}", token), "expected immediate")
    return int(token, 16)


def _float(token):
    need(token in FLOATS, "noncanonical float")
    return struct.unpack("<I", struct.pack("<f", float(token)))[0]


def _pred(s):
    if s.startswith("!"):
        return INVERT + _pred_base(s[1:])
    return _pred_base(s)


def _pred_base(s):
    need(re.fullmatch("P[T0-6]", s), "invalid predicate")
    return TRUE if s == "PT" else 320 + int(s[-1])


def _flag(s):
    need(re.fullmatch("P[0-6]", s), "predicate destination")
    return _pred_base(s)


@dataclass(frozen=True)
class Program:
    code: bytes
    entries: tuple[str, ...]
    constants: tuple[int, ...]
    begin: int
    leave: int

    def report(self):
        return {
            "sha256": sha(self.code),
            "bytes": len(self.code),
            "begin": self.begin,
            "leave": self.leave,
            "constants": len(self.constants),
            "instructions": len(self.entries),
            "opcodes": dict(Counter(self.entries)),
        }

    def row(self, i):
        need(type(i) is int and 0 <= i < len(self.entries), "invalid index")
        return INST.unpack_from(
            self.code, ir.HEADER.size + 8 * len(self.constants) + INST.size * i
        )


class Decoder:
    def __init__(self, count, registers):
        need(
            type(registers) is int and 1 <= registers < 255 and 0 < count <= 1200,
            "physical bounds",
        )
        self.regs = registers
        self.count = count
        self.names = []
        self.constants = {}
        self.data = []

    def register(self, s, n=1, uniform=False):
        match = REG.fullmatch(s)
        need(match and (match[1] == "UR") == uniform, "bad register")
        index = int(match[2])
        need(
            index + n <= (63 if uniform else self.regs) and index % n == 0,
            "misaligned register",
        )
        return index + 256 * int(uniform)

    def lit(self, n):
        return REGISTERS + self.constants.setdefault(n, len(self.constants))

    def word(self, s, *, wide=False, fp=False):
        if s in ("RZ", "URZ"):
            return ZERO
        if fp and s in FLOATS:
            return self.lit(_float(s))
        if not wide and not fp and s.startswith("-"):
            need(not s.startswith("--"), "sign")
            return NEGATE + self.word(s[1:])
        if not wide and not fp and s.startswith("0x"):
            return self.lit(_hex(s))
        m = CONST.fullmatch(s)
        if m:
            index = _hex(m[1])
            if not wide and index in (24, 40):
                return 351 + int(index == 40)
            need(
                0x160 <= index <= (0x188 if wide else 0x198)
                and index % (8 if wide else 4) == 0,
                "constant ABI",
            )
            return BASE + (index - 0x160) // 4
        return self.register(s, 2 if wide else 1, s.startswith("U"))

    def global_pair(self, s):
        match = GLOBAL.fullmatch(s)
        need(match, "indirect global operand")
        return self.register(match[1], 2), _hex(match[2] or "0x0")

    def shared(self, s):
        m = SHARED.fullmatch(s)
        need(m, "shared operand")
        return self.word(m[1]), int(m[2] or "1"), _hex(m[3] or "0x0")

    def put(self, op, *args, imm=0, aux=0):
        need(
            op in OPS
            and len(args) <= 12
            and all(type(n) is int and 0 <= n < 16384 for n in args),
            "record",
        )
        self.data.append(
            INST.pack(
                OPS.index(op),
                self.guard,
                len(args),
                0,
                *args,
                *([0] * (12 - len(args))),
                imm,
                aux,
            )
        )
        self.names.append(op)

    def decode(self, ins):
        p, o, t = ins
        put, r, w = self.put, self.register, self.word
        need(not p or p.startswith("@"), "instruction predicate")
        self.guard = _pred(p[1:]) if p else TRUE
        if t == [""]:
            t = []
        if o in SIMPLE:
            name, expected = SIMPLE[o]
            need(t == expected and (o == "EXIT" or not p), "malformed control")
            put(name)
        elif o in ("BRA", "CALL.REL.NOINC", "BSSY", "BSYNC"):
            if o in ("BSSY", "BSYNC"):
                need(not p and t[0] in ("B0", "B1"), "unsupported join")
            if o == "BSYNC":
                need(len(t) == 1, "join arity")
                put("Join", aux=int(t[0][1]))
            else:
                branch = _hex(t[-1])
                need(
                    len(t) == 1 + int(o == "BSSY")
                    and branch % 16 == 0
                    and branch // 16 < self.count,
                    "branch target",
                )
                put(
                    {"BSSY": "Mark", "BRA": "Jump", "CALL.REL.NOINC": "Escape"}[o],
                    imm=branch // 16,
                    aux=int(t[0][1]) if o == "BSSY" else 0,
                )
        elif o in ("S2R", "S2UR"):
            d, s = t
            need(s in SPECIAL and not p, "coordinate")
            put("Read", r(d, uniform=o == "S2UR"), SPECIAL[s])
        elif o == "ULDC.64":
            need(not p and t[1:] == ["c[0x0][0x118]"], "unresolved descriptor register")
            put("Clear", r(t[0], 2, True))
        elif o == "CS2R":
            need(not p and t[1:] == ["SRZ"], "clear")
            put("Set", r(t[0], 2))
        elif o == "SEL":
            d, a, b, f = t
            put("Select", r(d), w(a), w(b), _pred(f))
        elif o in COMPARE:
            d, x, a, b, f = t
            need(x == "PT", "secondary compare destination")
            put(COMPARE[o], _flag(d), w(a), w(b), _pred(f))
        elif o == "LOP3.LUT":
            pred = t[0].startswith("P")
            if pred:
                need(t[1] == "RZ", "second lookup destination")
            a, b, c, lut, f = t[1 + int(pred) :]
            need(f == "!PT" and _hex(lut) <= 255, "truth table")
            put(
                "LopPred" if pred else "Lop",
                (_flag if pred else r)(t[0]),
                w(a),
                w(b),
                w(c),
                imm=_hex(lut),
            )
        elif o == "IADD3":
            d, *flags, a, b, c = t
            need(
                len(flags) <= 2 and len(flags) == len(set(flags)), "carry destinations"
            )
            put(
                ("Add", "AddC", "AddCC")[len(flags)],
                r(d),
                w(a),
                w(b),
                w(c),
                *map(_flag, flags),
            )
        elif o == "IADD3.X":
            d, a, b, c, p1, p2 = t
            put("AddX", r(d), w(a), w(b), w(c), _pred(p1), _pred(p2))
        elif o == "LEA":
            d, *flags, a, b, shift = t
            need(len(flags) <= 1 and _hex(shift) < 32, "address scale")
            put(
                "LeaC" if flags else "Lea",
                r(d),
                w(a),
                w(b),
                *map(_flag, flags),
                imm=_hex(shift),
            )
        elif o in LEA:
            d, a, b, *rest = t
            args = []
            if not o.endswith(".SX32"):
                args.append(w(rest.pop(0)))
            shift = _hex(rest.pop(0))
            need(0 < shift < 32 and len(rest) == int(".X" in o), "high shift")
            put(LEA[o], r(d), w(a), w(b), *args, *map(_pred, rest), imm=shift)
        elif o in SHIFT:
            d, a, shift, b = t
            left = SHIFT[o] == "ShiftL"
            need((b if left else a) in ("RZ", "URZ") and _hex(shift) < 32, "funnel")
            put(
                SHIFT[o],
                r(d, uniform=o.startswith("U")),
                w(a if left else b),
                imm=_hex(shift),
            )
        elif o in MUL:
            d, a, b, c, *carry = t
            wide = o.startswith("IMAD.WIDE")
            need(len(carry) == int(o == "IMAD.X"), "multiply carry")
            put(
                MUL[o],
                r(d, 1 + int(wide)),
                w(a),
                w(b),
                w(c, wide=wide),
                *map(_pred, carry),
            )
        elif o == "PRMT":
            d, a, selector, b = t
            need(selector == "0x5410", "byte selector")
            put("Permute", r(d), r(a), r(b))
        elif o == "HMUL2":
            if len(t) == 4:
                need(t[2:] == ["-1", "1"], "scale signs")
                put("HalfSigns", r(t[0]), r(t[1]))
            else:
                d, a, b = t
                put("HalfPair", r(d), r(a), r(b))
        elif o == "HADD2.F32":
            d, zero, s = t
            need(
                zero == "-RZ" and s.endswith((".H0_H0", ".H1_H1")),
                "unsupported widening",
            )
            put("Extract", r(d), r(s[:-6]), imm=int(s[-1]))
        elif o in ("I2F.F16", "I2FP.F32.S32", "MUFU.EX2", "MUFU.RCP"):
            d, a = t
            put(
                {
                    "I2F.F16": "Half",
                    "I2FP.F32.S32": "IntFloat",
                    "MUFU.EX2": "Exp",
                    "MUFU.RCP": "Reciprocal",
                }[o],
                r(d),
                r(a),
            )
        elif o in ("FMUL.FTZ", "FFMA.FTZ", "FADD.FTZ"):
            d, *args = t
            need(len(args) == 2 + int(o == "FFMA.FTZ"), "floating arity")
            put(
                {"FMUL.FTZ": "Scale", "FFMA.FTZ": "Fused", "FADD.FTZ": "Denominator"}[
                    o
                ],
                r(d),
                *(w(s, fp=True) for s in args),
            )
        elif o in ("FMNMX.FTZ", "MUFU.TANH"):
            # Other GLU branches are outside this specialization.
            need(len(t) == (4 if o == "FMNMX.FTZ" else 2), "unexpected GLU")
            put("Halt")

        elif o in ("LDG.E.CONSTANT", "LDG.E.128"):
            d, address = t
            ptr, off = self.global_pair(address)
            header = o == "LDG.E.128"
            put(
                "Header" if header else "Global", r(d, 4 if header else 1), ptr, imm=off
            )
        elif o == "STS":
            address, v = t
            ptr, scale, off = self.shared(address)
            put("Map", ptr, r(v), imm=off, aux=scale)
        elif o == "STG.E":
            address, v = t
            ptr, off = self.global_pair(address)
            put("Store", ptr, r(v), imm=off)
        elif o == "LDGSTS.E.BYPASS.128":
            dst, src, *flag = t
            ptr, scale, off = self.shared(dst)
            base, displacement = self.global_pair(src)
            need(
                scale == 1 and len(flag) <= 1 and off % 16 == displacement % 16 == 0,
                "copy form",
            )
            put(
                "Fill" if flag else "Copy",
                ptr,
                base,
                *map(_pred, flag),
                imm=off,
                aux=displacement,
            )
        elif o in ("LDS", "LDS.128", "LDSM.16.M88.4"):
            d, address = t
            ptr, scale, off = self.shared(address)
            if d == "RZ":
                need(
                    o == "LDS" and p == "@!PT" and address == "[RZ]",
                    "unknown inactive load",
                )
                put("Null")
            else:
                put(
                    {"LDS": "Scalar", "LDS.128": "Shared4", "LDSM.16.M88.4": "Matrix"}[
                        o
                    ],
                    r(d, 1 if o == "LDS" else 4),
                    ptr,
                    imm=off,
                    aux=scale,
                )
        elif o == "SHFL.IDX":
            dest, d, v, lane, clamp = t
            need(not p and dest == "PT" and clamp == "0x1f", "shuffle")
            put("Shuffle", r(d), r(v), r(lane), imm=_hex(clamp))
        elif o == "IMMA.16832.S8.S8":
            d, a, b, c = t
            need(
                not p and a.endswith(".ROW") and b.endswith(".COL") and c == "RZ",
                "matrix ABI",
            )
            put("Dot", r(d, 4), r(a[:-4], 4), r(b[:-4], 2))
        else:
            raise ValueError(f"unmodeled instruction {o}")


def decode(text, image, arm):
    code = listing.parse(text, image, arm)
    decoder = Decoder(len(code), image["registers"])
    for i, ins in enumerate(code):
        try:
            decoder.decode(ins)
        except (ValueError, TypeError, IndexError) as e:
            raise ValueError(f"SM86 site {i} {ins}: {e}") from e
    entries = tuple(decoder.names)
    need(entries.count("Escape") == 1, "loop exit")
    leave = entries.index("Escape")

    def record(i):
        return INST.unpack(decoder.data[i])

    need(
        entries[leave + 1] == "Jump"
        and record(leave + 1)[1] == TRUE
        and record(leave)[-2] == leave + 2,
        "unknown loop",
    )
    start = record(leave + 1)[-2]
    need(
        0 < start < leave
        and entries.count("Header") == 1
        and start <= entries.index("Header") < leave,
        "loop span",
    )
    constants = tuple(decoder.constants)
    need(1 <= len(constants) < 256, "literal limit")
    plan = ir.gen.path(arm)
    layout = plan.local
    head = ir.HEADER.pack(
        b"IM46",
        1,
        layout.width,
        layout.pitch,
        layout.mask,
        layout.slots,
        plan.allocation // 4,
        int(arm[-1]),
        len(entries),
        REGISTERS,
        len(constants),
    )
    blob = (
        head + struct.pack(f"<{len(constants)}Q", *constants) + b"".join(decoder.data)
    )
    return Program(blob, entries, constants, start, leave)
