"""Narrow SM86 decoder for the two complete 8-expert routing producers.

Every physical word is authenticated. Unsupported paths are traps, never
free work. The CPU worker has no loader for external executable code.
"""

import re
import struct
from collections import Counter

from ironmule._experience_store import sha

from . import dream_lanes497_elf as elf
from .dream_match import need

PLAN = "19aa9af420d0278d2a93b468f2728fde36813aeb95973c7f5e93f6ada93f066a"
CONTRACTS = {
    "plain": (
        "482-untagged",
        "95c3532bc0f981e0409e639434a1232385e516dfc7ff065dec637f7f2382311d",
        "433a72e9a15237a1243f6a078383bb135354f8b8cfb3ea59905e1e8269641766",
        2176,
        2163,
    ),
    "tagged": (
        "487-write02",
        "97433a3a6f9e7cd40b04aec52e560114888ea0d487114a9aada94582be3824cb",
        "280f933fd3ab9d885a5e39244859720c28a902341cf695db637caf6b0deb61c2",
        2256,
        2244,
    ),
}
HEADER = struct.Struct("<4s4I")
INST = struct.Struct("<9I")
OPS = (
    "Trap",
    "Null",
    "Exit",
    "Jump",
    "Mark",
    "Join",
    "Tid",
    "Block",
    "Copy",
    "Pair",
    "Wide",
    "High",
    "Mad",
    "Add",
    "Scale",
    "Extract",
    "Shift",
    "Signed",
    "ShiftLeft",
    "Mask",
    "Choose",
    "Min",
    "Compare",
    "Vote",
    "Sum",
    "Count",
    "Load",
    "Store",
    "Shared",
    "Publish",
)
PT = 87
NEGATIVE = 1024
INVERSE = 2048
CONST = 256
LITERAL = 128
BASE = {"R": 0, "UR": 64, "P": 80}
LIMIT = {"R": 48, "UR": 16, "P": 7}
CONTROL = {"BRA", "BSSY", "BSYNC"}
TRANSFERS = {
    "LDG.E.CONSTANT": "Load",
    "STG.E": "Store",
    "LDS": "Shared",
    "STS": "Publish",
}
MOVES = {"MOV", "UMOV", "ULDC", "LDC.S8", "ULDC.S8"}
PROJECT = {"IMAD", "IMAD.U32", "IMAD.SHL.U32", "IMAD.IADD", "IMAD.MOV", "IMAD.MOV.U32"}
CONDITIONS = ("EQ", "NE", "GE", "GT", "LT")
MEMORY = re.compile(r"\[(R[0-9]+)(\.64|\.X4)?(?:\+(0x[0-9a-f]+))?\]")
LIT = re.compile("-?0x[0-9a-f]{1,8}")
IMM = re.compile(r"c\[0x0\]\[(0x[0-9a-f]{1,3})\]")
REG = re.compile("(-|!)?(UR|R|P)([0-9]+|Z|T)")


def cover(count, stop):
    need((count, stop) in {(2176, 2163), (2256, 2244)}, "wrong alignment")
    # n<=256, n+128 scratch words, write_inverse and eight distinct
    # experts per token make the slow flush and noninverse paths dead.
    return (
        set(range(110))
        | set(range(327, 402))
        | {560, 561, 562, 1846, 1847}
        | set(range(2117, stop + 1))
    )


def literal(text):
    need(LIT.fullmatch(text), "invalid immediate")
    return int(text, 16) & 0xFFFFFFFF


class Decoder:
    def __init__(self, length, stop):
        self.live = cover(length, stop)
        self.count = length
        self.literals = []
        self.edges = []
        self.stats = Counter()

    def word(self, arg):
        if m := REG.fullmatch(arg):
            sign, bank, index = m.groups()
            neg = 0
            if sign:
                need((sign == "!") == (bank == "P"), "invalid sign")
                neg = INVERSE if sign == "!" else NEGATIVE
            if index == "T":
                need(bank == "P", "invalid source predicate")
                return PT | neg
            if index == "Z":
                need(bank != "P" and not sign, "invalid zero")
                return LITERAL
            n = int(index)
            need(n < LIMIT[bank], "source outside register file")
            return (BASE[bank] + n) | neg
        if m := IMM.fullmatch(arg):
            offset = literal(m[1])
            need(
                offset
                in {
                    12,
                    40,
                    280,
                    352,
                    360,
                    364,
                    368,
                    372,
                    376,
                    384,
                    392,
                    396,
                    400,
                    404,
                    408,
                    416,
                    420,
                },
                "unknown launch parameter",
            )
            return CONST + offset // 4
        value = literal(arg)
        if value not in self.literals:
            self.literals.append(value)
        need(len(self.literals) < 128, "immediate overflow")
        return LITERAL + self.literals.index(value)

    def inst(self, i, record):
        if i not in self.live:
            return bytes(INST.size)
        pred, op, a = record
        guard = self.word(pred[1:]) if pred else PT
        need(
            not pred or pred.startswith("@") and 80 <= guard & ~INVERSE < PT,
            "unsupported predicate",
        )
        self.stats[op] += 1

        def emit(key, *args):
            need(len(args) <= 6 and key in OPS, "oversize")
            return INST.pack(
                OPS.index(key), guard, len(args), *args, *([0] * (6 - len(args)))
            )

        def call(key, *args):
            return emit(key, *(self.word(x) for x in args))

        if op in ("EXIT", "NOP"):
            need(a == [""], "exit arguments")
            return emit("Exit" if op == "EXIT" else "Null")
        if op == "S2R":
            need(a[1] in ("SR_TID.X", "SR_CTAID.X"), "unknown axis")
            return call("Tid" if a[1] == "SR_TID.X" else "Block", a[0])
        if op in CONTROL:
            if op != "BRA":
                need(not pred and a[0] in ("B0", "B1"), "invalid join")
                if op == "BSYNC":
                    need(len(a) == 1, "join operands")
                    return emit("Join", int(a[0][1]))
            offset = literal(a[-1])
            need(offset % 16 == 0 and offset // 16 < self.count, "invalid jump")
            target = offset // 16
            self.edges.append((i, target))
            if op == "BSSY":
                need(len(a) == 2 and target in self.live and target > i, "unknown mark")
                return emit("Mark", int(a[0][1]), target)
            need(
                len(a) == 1 or (i == 103 and a[0] == "P2" and len(a) == 2),
                "branch test",
            )
            return emit("Jump", target, PT if len(a) == 1 else self.word(a[0]))
        if op in MOVES:
            return call("Copy", *a)
        if op == "ULDC.64":
            return call("Pair", *a)
        if op in PROJECT:
            return call("Mad", *a)
        if op in ("IMAD.WIDE", "IMAD.WIDE.U32", "UIMAD.WIDE.U32"):
            return call("Wide", *a)
        if op == "IMAD.HI.U32":
            return call("High", *a)
        if op in ("IADD3", "UIADD3"):
            return call("Add", *a)
        if op == "ULEA":
            return call("Scale", *a)
        if op == "LEA.HI":
            need(a[3] == "RZ", "upper addend")
            return call("Extract", a[0], a[1], a[2], a[4])
        if op == "SHF.L.U32":
            need(a[3] == "RZ", "shift additive")
            return call("ShiftLeft", *a[:3])
        if op in ("SHF.R.S32.HI", "SHF.R.U32.HI", "USHF.R.U32.HI"):
            need(a[1] in ("RZ", "URZ"), "shift operand")
            return call("Signed" if ".S32." in op else "Shift", a[0], a[3], a[2])
        if op == "LOP3.LUT":
            need(
                len(a) == 6
                and a[5] == "!PT"
                and literal(a[4]) in (0x30, 0x33, 0xC0, 0xF6, 0xF8, 0xFC),
                "unsupported logic",
            )
            return call("Mask", *a[:5])
        if op == "SEL":
            return call("Choose", *a)
        if op == "IMNMX":
            need(a[-1] == "PT", "maximum")
            return call("Min", *a[:3])
        if op.startswith("ISETP."):
            d, pt, x, y, z = a
            parts = op.split(".")
            need(
                pt == "PT"
                and parts[1] in CONDITIONS
                and parts[2:-1] in ([], ["U32"])
                and parts[-1] in ("AND", "OR"),
                "unsigned comparison",
            )
            mode = (
                CONDITIONS.index(parts[1])
                + 8 * ("U32" in parts)
                + 16 * (parts[-1] == "OR")
            )
            return emit(
                "Compare", self.word(d), self.word(x), self.word(y), self.word(z), mode
            )
        if op == "VOTE.ANY":
            need(not pred and a[1] == "PT", "partial ballot")
            return call("Vote", a[0], a[2])
        if op == "REDUX.SUM.S32":
            need(not pred, "partial reduction")
            return call("Sum", *a)
        if op == "POPC":
            return call("Count", *a)
        if op in TRANSFERS:
            arg, value = a if op in ("STS", "STG.E") else a[::-1]
            m = MEMORY.fullmatch(arg)
            need(m and (m[2] == ".64") == (".E" in op), "address")
            return emit(
                TRANSFERS[op],
                self.word(value),
                self.word(m[1]),
                4 if m[2] == ".X4" else 1,
                literal(m[3] or "0x0"),
            )
        raise ValueError(f"unmodeled active instruction {op}")


def program(key, raw, record, full):
    need(
        type(key) is str and key in CONTRACTS and type(raw) is bytes, "unknown producer"
    )
    _, listing, code, length, last = CONTRACTS[key]
    meta = record["image"]
    section = elf.im.WRITER
    if key == "tagged":
        section = section.replace("13mm_ids_helper", "19im_words487_write02")
        need(
            full["same_body"] is True
            and full["specializations"] == 7
            and full["unit"] == "write02"
            and full["image"]
            == "57194109cd5697b7977da02b368d908e44ab46a9454c968f1d52086f87b97b4e",
            "no full producer",
        )
    else:
        need(
            full == meta
            and full["unit"] == "untagged"
            and full["image"]
            == "b8cefbd4bd4b89581b3b373294be740319c97c17ecb5f1521b1d621942aaa9e2",
            "no full baseline",
        )
    need(
        full["section"] == elf.im.WRITER
        and all(
            meta[k] == full[k]
            for k in ("code", "registers", "bytes", "parameters", "extent", "unit")
        ),
        "different producer specialization",
    )
    need(
        sha(raw)
        == listing
        == record["listing"]
        == record["inspection"]["step"]["stdout"]
        and meta["code"] == code
        and meta["section"] == section
        and meta["registers"] == 48
        and meta["extent"] == 72
        and meta["parameters"] == 12
        and meta["bytes"] == 16 * length,
        "wrong producer",
    )
    lines = raw.splitlines(keepends=True)
    need(
        lines[0] == elf.im.machine.HEAD.encode() + b"\n"
        and len(lines) == 2 * length + 1,
        "missing producer line",
    )
    parsed = elf.short._extended(lines, meta)
    need(
        len(parsed) == length
        and parsed[2118] == ("@P0", "EXIT", [""])
        and parsed[last] == ("", "EXIT", [""]),
        "unexpected completion",
    )
    dec = Decoder(length, last)
    dec.literals.append(0)
    body = b"".join(dec.inst(i, line) for i, line in enumerate(parsed))
    missing = [list(edge) for edge in dec.edges if edge[1] not in dec.live]
    need(missing == [[339, 402]], "unexpected noninverse edge")
    need(len(dec.live) == (237 if key == "plain" else 318), "unexpected coverage")
    numbers = struct.pack(f"<{len(dec.literals)}I", *dec.literals)
    header = HEADER.pack(b"IW08", length, last, int(key == "tagged"), len(dec.literals))
    data = header + numbers + body
    return data, {
        "code": code,
        "listing": listing,
        "ir": sha(data),
        "size": len(data),
        "words": length,
        "stop": last,
        "live": len(dec.live),
        "opcodes": dict(dec.stats),
        "literals": dec.literals,
        "edges": [list(v) for v in dec.edges],
    }
