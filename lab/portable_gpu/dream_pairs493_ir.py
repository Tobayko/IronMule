"""Checked views of the complete h130101 consumer and its pj8x0 parent.

Only a single uniform dispatch can separate the two long instruction
sequences. Both include the exact same prefix. A synthetic rejection
guards the missing arm of each view and is never part of the work count.
"""

import struct
from dataclasses import dataclass

from ironmule._experience_store import sha

from . import dream_pairs487_image as audit
from . import dream_pairs490_machine as prefix
from . import dream_slots464_trace as prior
from .dream_match import need

si = prior.si
KINDS = ("parent", "single", "pair")
PLAN = "bbee77667309456a9624891deb6478daa50d4c1bff7c19a84319275818da125e"
CLAIM = "cabb11f8a38253524f749d127a53ce76da81164d02e5a057c10e00b837b00e2c"
DEVICE = "4bb3bb74aa75085f6999c4e71127956b0015f6287b4407354c11d9d53c043173"
TEXT = "6facc86cebfa53c87de6e22e6b2df028538078bdf336db9b7363bf387243689e"
OLD = "541c6b46b4b8091f7e16d68b5c2bb1ed6e5403ffff26d9a58aa190ce54f37a96"
EXTRA = ("UgtOr", "Equal", "LopBoth", "JumpWhen", "Strong", "Panel")
STOP = 41
ALTERNATE = 1083
WORDS = 2144


@dataclass(frozen=True)
class Page:
    kind: str
    program: si.Program
    physical: tuple
    sentinel: int

    def document(self):
        return self.program.report() | {
            "kind": self.kind,
            "sentinel": self.sentinel,
            "mapping": list(self.physical),
        }


class Decoder(prior.Decoder):
    def extended(self, kind, *args, imm=0):
        need(
            kind in EXTRA
            and len(args) <= 6
            and type(imm) is int
            and 0 <= imm < 65536
            and all(type(n) is int and 0 <= n < 16384 for n in args),
            "invalid extension",
        )
        self.data.append(
            si.INST.pack(
                len(si.OPS) + EXTRA.index(kind),
                self.guard,
                len(args),
                0,
                *args,
                *([0] * (12 - len(args))),
                imm,
                0,
            )
        )
        self.names.append(kind)

    def decode(self, ins):
        p, op, a = ins
        self.guard = si._pred(p[1:]) if p else si.TRUE
        if op in ("ISETP.GT.U32.OR", "ISETP.EQ.AND"):
            d, pt, x, y, z = a
            need(not p and pt == "PT", "unknown test")
            self.extended(
                "UgtOr" if op == "ISETP.GT.U32.OR" else "Equal",
                si._flag(d),
                self.word(x),
                self.word(y),
                si._pred(z),
            )
        elif op == "LOP3.LUT" and len(a) == 7 and a[1] != "RZ":
            flag, d, x, y, z, lut, cond = a
            need(
                not p and lut == "0xc0" and cond == "!PT" and z == "RZ",
                "unknown double write",
            )
            self.extended(
                "LopBoth",
                self.register(d),
                self.word(x),
                self.word(y),
                self.word(z),
                si._flag(flag),
                imm=0xC0,
            )
        elif op == "BRA" and len(a) == 2:
            offset = si._hex(a[1])
            need(
                p in ("@P0", "@!P0")
                and a[0] == "P1"
                and offset % 16 == 0
                and len(self.data) < offset // 16 < self.count,
                "unknown conjunctive branch",
            )
            self.extended("JumpWhen", si._pred(a[0]), imm=offset // 16)
        elif op == "LDG.E.STRONG.SYS":
            need(not p and a[1] == "[R2.64]", "unknown volatile load")
            self.extended("Strong", self.register(a[0]), self.register("R2", 2))
        elif op == "LDGSTS.E.BYPASS.128" and p and len(a) == 2:
            # The first eight columns of a pair are always present. The compiler
            # removes only the per-column zero-fill operand for this panel.
            ptr, scale, off = self.shared(a[0])
            src, delta = self.global_pair(a[1])
            need(
                p == "@!P0" and scale == 1 and off == delta == 0,
                "invalid full-panel copy",
            )
            self.extended("Panel", ptr, src)
        elif op == "BPT.TRAP":
            need(ins == prefix.TRAP, "unknown trap")
            self.put("Halt")
        else:
            super().decode(ins)


def view(all_rows, kind):
    need(type(kind) is str and kind in KINDS, "unknown view")
    if kind == "parent":
        need(len(all_rows) == 1072, "different parent")
        return tuple(range(len(all_rows)))
    scope = prefix.decode(all_rows)
    need(
        len(all_rows) == WORDS
        and len(scope.operations) == STOP
        and all_rows[STOP - 1] == ("@!P0", "BRA", [hex(16 * ALTERNATE)])
        and all_rows[ALTERNATE - 1] == ("", "EXIT", [""]),
        "changed dispatch boundary",
    )
    front = list(range(STOP))
    return tuple(
        front
        + (
            [-1] + list(range(ALTERNATE, WORDS))
            if kind == "single"
            else list(range(STOP, ALTERNATE)) + [-1]
        )
    )


def translate(all_rows, kind, registers):
    index = view(all_rows, kind)
    positions = {v: i for i, v in enumerate(index)}
    need(len(positions) == len(index), "duplicate physical index")
    decoder = Decoder(len(index), registers)
    for logical, physical in enumerate(index):
        if physical < 0:
            ins = prefix.TRAP
        else:
            pred, op, a = all_rows[physical]
            if op in ("BRA", "BSSY", "CALL.REL.NOINC"):
                target = si._hex(a[-1])
                need(
                    target % 16 == 0 and target // 16 < len(all_rows),
                    "bad original edge",
                )
                destination = target // 16
                if kind == "pair" and physical == STOP - 1 and destination == ALTERNATE:
                    destination = -1
                need(destination in positions, "cross-view reference")
                a = [*a[:-1], hex(16 * positions[destination])]
            ins = pred, op, a
        decoder.decode(ins)
        need(len(decoder.names) == logical + 1, "missing physical instruction")
    ops = tuple(decoder.names)
    need(ops.count("Escape") == 1, "wrong reduction count")
    last = ops.index("Escape")
    jump = si.INST.unpack(decoder.data[last + 1])
    first = jump[-2]
    need(
        ops[last + 1] == "Jump"
        and jump[1] == si.TRUE
        and 0 < first < last
        and si.INST.unpack(decoder.data[last])[-2] == last + 2,
        "wrong loop shape",
    )
    paired = kind == "pair"
    for op, n in (
        ("Dot", 16),
        ("Matrix", 16),
        ("Shuffle", 32),
        ("Fence", 4),
        ("Wait", 2),
        ("Header", 2),
        ("Commit", 2),
        ("Fill", 2),
        ("Panel", 2 if paired else 0),
        ("Copy", 4 if paired else 8),
    ):
        need(ops.count(op) == ops[first:last].count(op) == n, "unverified issue: " + op)
    literals = tuple(decoder.constants)
    need(0 < len(literals) < 256, "literal capacity")
    header = si.ir.HEADER.pack(
        b"IM93",
        2,
        16 if paired else 8,
        32,
        7,
        1,
        4680,
        KINDS.index(kind),
        len(index),
        si.REGISTERS,
        len(literals),
    )
    body = (
        header + struct.pack(f"<{len(literals)}Q", *literals) + b"".join(decoder.data)
    )
    return Page(
        kind, si.Program(body, ops, literals, first, last), index, positions.get(-1, -1)
    )


def pages(parent, ref, text, record):
    need(
        sha(text) == TEXT == record["listing"]
        and record["image"]["code"] == DEVICE
        and sha(parent) == OLD == ref["listing"]
        and ref["image"]["code"] == audit.im.HISTORICAL,
        "untrusted assembler output",
    )
    new = audit.instructions(text, record["image"])
    old = audit.im.parse(parent, ref["image"])
    block = {"parent": translate(old, "parent", 122)}
    for kind in KINDS[1:]:
        block[kind] = translate(new, kind, 124)
    a, b = (set(block[k].physical) for k in KINDS[1:])
    need(
        a | b == set(range(WORDS)) | {-1} and a & b == set(range(STOP)) | {-1},
        "overlap beyond prefix",
    )
    return block
