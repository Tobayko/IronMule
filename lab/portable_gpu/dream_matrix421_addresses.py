"""Finite address replay of straight SM86 K loops.

The arrays are integers. They never point at process memory. Arithmetic
payloads become unknown. An unknown address, guard or carry cannot pass.
This is a CPU model of selected address instructions, not a CUDA executor.
"""

import re

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_matrix416_addresses as memory
from .dream_match import need

PROTOCOL = "45dbe4007eddc191473dcd5730a9323828398e9b369e2a41db857922ed8b7302"
M = (1 << 32) - 1
INDIRECT = re.compile(r"\[(R[0-9]{1,3})\.64(?:\+(0x[0-9a-f]+))?\]")
SIGNED = 1 << 31
UNKNOWN = -1
machine = memory.m


def cases():
    rows = []
    for group, length in enumerate((1, 55, 61)):
        n = 8 * length
        for live in range(9):
            low = (0, (19 * live + 13) % (n - live + 1), n - live)[group]
            rows.append(
                [
                    n,
                    live,
                    low,
                    (17 * live + group * 97) % (length + 256),
                    (group * 3 + live) % 8,
                    (0, 255, (live * 29 + 23) % 256)[group],
                ]
            )
    return rows


def _signed(x):
    return ((x & M) ^ SIGNED) - SIGNED


def _next(name):
    if name.startswith("c[0x0]["):
        return f"c[0x0][{hex(int(name[7:-1], 16) + 4)}]"
    return f"R{machine.reg(name) + 1}"


class Replay:
    def __init__(self, view, config):
        self.v = view
        self.c = config
        need(
            not config["y"]
            and all(o.split(".")[0] not in ("STL", "LDL") for _, o, t in view.code),
            "outside address challenge",
        )
        self.writes = memory.shared_writes(view, config)
        self.cases = cases()
        table = np.repeat(np.asarray(self.cases, dtype=np.int64), 256, axis=0)
        self.n, self.live, self.low, self.x, self.y, self.expert = table.T
        self.lane = np.arange(len(table), dtype=np.int64) % 256
        self.active = np.ones_like(self.lane, dtype=bool)
        self.empty = np.full_like(self.lane, UNKNOWN)
        self.routes = 0
        self.fetches = 0
        self.carries = 0
        self.headers = 0
        self.ids = 0
        self.checks = 0
        self.nulls = 0
        self.variables = {
            "PT": self.full(1),
            "RZ": self.full(0),
            "c[0x0][0x18]": self.full(0x812400),
            "c[0x0][0x190]": self.n,
            "SR_TID.X": self.lane % 32,
            "SR_TID.Y": self.lane // 32,
            "SR_CTAID.X": self.x,
            "SR_CTAID.Y": self.y,
        }
        # Synthetic disjoint, aligned addresses that require explicit carry.
        index = np.arange(len(table), dtype=np.int64) // 256
        self.roots = []
        for i in range(6):
            offset = 0x160 + 8 * i
            ptr = ((0x108 + 29 * i + index) << 32) + (1 << 32) - 16 * (i + 3 + index)
            self.roots.append(ptr)
            self.variables[f"c[0x0][{hex(offset)}]"] = ptr & M
            self.variables[f"c[0x0][{hex(offset + 4)}]"] = ptr >> 32

    def full(self, n):
        return np.full_like(self.lane, n)

    def word(self, name):
        if name.startswith("-"):
            v = self.word(name[1:])
            return np.where(v < 0, UNKNOWN, (-v) & M)
        if name.startswith("!"):
            v = self.word(name[1:])
            return np.where(v < 0, UNKNOWN, 1 - v)
        if name.startswith("0x"):
            need(re.fullmatch(r"0x[0-9a-f]{1,8}", name), "immediate")
            return self.full(int(name, 16))
        return self.variables.get(name, self.empty)

    def pair(self, name):
        if name == "RZ":
            return self.full(0)
        lo, hi = self.word(name), self.word(_next(name))
        return np.where((lo < 0) | (hi < 0), UNKNOWN, (hi << 32) | lo)

    def put(self, name, value, mask):
        need(re.fullmatch(r"(?:U?R[0-9]{1,3}|P[0-6])", name), "bad destination")
        self.variables[name] = np.where(mask, value, self.word(name))

    def use(self, value, mask, why):
        need(np.all((value >= 0) | ~mask), why)
        return value

    def guard(self, flag):
        if not flag:
            return self.active
        need(re.fullmatch(r"@!?P(?:T|[0-6])", flag), "predication")
        v = self.use(self.word(flag[1:]), self.active, "unknown active predicate")
        need(np.all((v <= 1) | ~self.active), "invalid predicate")
        return self.active & (v == 1)

    def address(self, name, mask):
        m = INDIRECT.fullmatch(name)
        need(m and machine.reg(m[1]) % 2 == 0, "global address operand")
        return self.use(self.pair(m[1]), mask, "invalid global pointer") + int(
            m[2] or "0", 16
        )

    def check(self, actual, expected, mask, reason):
        need(np.all((actual == expected) | ~mask), reason)
        self.checks += int(mask.sum())

    def shared(self, name):
        m = memory.MEM.fullmatch(name)
        need(m, "shared operand")
        val = self.word(m[1])
        return np.where(val < 0, UNKNOWN, int(m[2] or "1") * val + int(m[3] or "0", 16))

    def descriptor(self, terms, mask):
        ptr = self.address(terms[1], mask)
        base = self.roots[4] + 16 * self.x
        at = self.routes
        if at < 3:
            need(np.array_equal(mask, self.active), "descriptor mask")
            self.check(ptr, base + (8, 4, 0)[at], mask, "tile descriptor")
            value = (self.low + self.live, self.low, self.expert)[at]
        else:
            need(
                at == 3 and np.array_equal(mask, self.active & (self.lane < self.live)),
                "IDs mask",
            )
            self.check(
                ptr, self.roots[3] + 4 * (self.low + self.lane), mask, "wrong row IDs"
            )
            value = self.low + self.lane + 0x200000
        self.put(terms[0], value, mask)
        self.routes += 1

    def weight(self, row, k):
        root = np.where(row % 16 < 8, self.roots[0], self.roots[1])
        absolute = self.expert * 512 + self.y * 64 + 8 * (row // 16) + row % 8
        return root + 144 * (8 * absolute + k)

    def transfers(self, i, op, t, mask, k):
        tid = self.lane
        if op == "STS":
            need(
                np.array_equal(mask, self.active & (tid < self.live)),
                "wrong ID publication",
            )
            self.check(self.shared(t[0]), 4 * tid, mask, "wrong ID destination")
            self.check(
                self.word(t[1]), self.low + tid + 0x200000, mask, "wrong ID contents"
            )
            self.ids += int(mask.sum())
            return
        if op == "LDG.E.128":
            need(np.array_equal(mask, self.active), "missing header")
            order = np.asarray(self.c.get("row_order", list(range(16))), dtype=np.int64)
            row = 16 * (tid // 32) + order[(tid // 2) % 16]
            ptr = self.address(t[1], mask)
            self.check(ptr, self.weight(row, k), mask, "wrong header row")
            self.headers += int(mask.sum())
            for j in range(4):
                self.put("R" + str(machine.reg(t[0]) + j), self.empty, mask)
            return
        tag, index = self.writes[i]
        active = self.active if tag != "Y" else self.active & (tid < 144)
        need(np.array_equal(active, mask), "different transfer mask")
        expected = self.v.address(t[0], i)
        self.check(
            self.shared(t[0]),
            np.asarray(expected)[tid],
            mask,
            "shared address disagreement",
        )
        if tag == "D":
            return
        ptr = self.address(t[1], mask)
        if tag == "Y":
            valid = tid % 72 < self.live * 9
            self.check(self.word(t[2]), valid, mask, "invalid zero-fill predicate")
            root = self.roots[2]
            correct = (
                root
                + 144 * ((2 * k + tid // 72) * self.n + self.low)
                + np.where(valid, 16 * (tid % 72), 0)
            )
        else:
            need(tag == "Q" and len(t) == 2, "extra Q4 mask")
            row = tid // 8 + index * 32
            root = np.where(row % 16 < 8, self.roots[0], self.roots[1])
            correct = self.weight(row, k) + 16 + 16 * (tid % 8)
        self.check(ptr, correct, mask, "global source disagreement")
        self.carries += int(((ptr >> 32 != root >> 32) & mask).sum())
        self.fetches += int(mask.sum())

    def operation(self, op, t, mask):
        dest, *args = t
        if op in ("S2R", "S2UR"):
            need(
                len(args) == 1
                and args[0] in ("SR_TID.X", "SR_TID.Y", "SR_CTAID.X", "SR_CTAID.Y"),
                "thread or block origin",
            )
            self.put(dest, self.word(args[0]), mask)
            return
        if op == "SEL":
            a, b, p = map(self.word, args)
            self.put(dest, np.where(p < 0, UNKNOWN, np.where(p > 0, a, b)), mask)
            return
        if op.startswith("ISETP."):
            need(len(args) == 4 and args[0] == "PT", "condition form")
            a, b, other = map(self.word, args[1:])
            if ".U32." not in op:
                x, y = _signed(a), _signed(b)
            else:
                x, y = a, b
            comp = {"NE": x != y, "GE": x >= y, "GT": x > y}[op.split(".")[1]]
            need(op.endswith((".AND", ".OR")), "predicate merge")
            output = comp & (other == 1) if op.endswith(".AND") else comp | (other == 1)
            self.put(
                dest,
                np.where(
                    (a < 0) | (b < 0) | (other < 0), UNKNOWN, output.astype(np.int64)
                ),
                mask,
            )
            return
        if op == "LOP3.LUT":
            pred = dest.startswith("P")
            if pred:
                need(args.pop(0) == "RZ", "predicate-only operation")
            need(len(args) == 5 and args[-1] == "!PT", "lookup form")
            a, b, c = map(self.word, args[:3])
            # c0 = AND, e2 = select by mask, f8 = (a & b) | c.
            if args[3] == "0xc0":
                value = a & b
            elif args[3] == "0xe2":
                value = (a & b) | (c & ~b)
            elif args[3] == "0xf8":
                value = (a & b) | c
            else:
                raise ValueError("unverified truth table")
            out = (value != 0).astype(np.int64) if pred else value
            self.put(dest, np.where((a < 0) | (b < 0) | (c < 0), UNKNOWN, out), mask)
            return
        wide = op in ("IMAD.WIDE", "IMAD.WIDE.U32")
        carry_out = None
        if op in ("IADD3", "LEA") and args[0].startswith("P"):
            carry_out = args.pop(0)
        values = [self.word(x) for x in args]
        if wide:
            need(len(values) == 3 and machine.reg(dest) % 2 == 0, "wide arithmetic")
            values[2] = self.pair(args[2])
        invalid = np.logical_or.reduce([v < 0 for v in values])
        if op in (
            "IMAD",
            "IMAD.WIDE",
            "IMAD.WIDE.U32",
            "IMAD.MOV.U32",
            "IMAD.IADD",
            "IMAD.SHL.U32",
            "IMAD.HI",
            "IMAD.X",
        ):
            a, b, c = values[:3]
            need(len(values) == 3 + int(op == "IMAD.X"), "bad multiply operands")
            if op in ("IMAD.HI", "IMAD.WIDE"):
                res = _signed(a) * _signed(b)
            else:
                res = a * b
            if op == "IMAD.HI":
                res = res >> 32
            res += c
            if op == "IMAD.X":
                res += values[3]
        elif op in ("IADD3", "IADD3.X"):
            need(len(values) == (5 if op == "IADD3.X" else 3), "sum form")
            res = sum(values)
        elif op.startswith("LEA"):
            a, b = values[:2]
            if op == "LEA":
                shift = values[2]
                need(len(values) == 3 and np.all((shift >= 0) & (shift < 32)), "scale")
                res = (a << shift) + b
            elif op in ("LEA.HI", "LEA.HI.X"):
                shift = values[3]
                need(
                    len(values) == 4 + int(op == "LEA.HI.X")
                    and np.all((shift >= 0) & (shift < 32)),
                    "high scale",
                )
                res = (a >> (32 - shift)) + (values[2] << shift) + b
                if op.endswith(".X"):
                    res += values[-1]
            elif op in ("LEA.HI.SX32", "LEA.HI.X.SX32"):
                shift = values[2]
                need(
                    len(values) == 3 + int(".X." in op)
                    and np.all((shift >= 0) & (shift < 32)),
                    "signed high scale",
                )
                res = (_signed(a) >> (32 - shift)) + b
                if ".X." in op:
                    res += values[3]
            else:
                raise ValueError("unverified address")
        elif op in ("SHF.R.S32.HI", "SHF.R.U32.HI"):
            need(
                args[0] == "RZ"
                and len(args) == 3
                and np.all((values[1] >= 0) & (values[1] < 32)),
                "funnel shift",
            )
            res = (_signed(values[2]) if ".S32." in op else values[2]) >> values[1]
        else:
            raise ValueError(f"unverified integer operation {op}")
        if carry_out is not None:
            need(np.all(((res >> 32) <= 1) | invalid | ~mask), "carry overflow")
            self.put(carry_out, np.where(invalid, UNKNOWN, res >> 32), mask)
        if wide:
            self.put(_next(dest), np.where(invalid, UNKNOWN, (res >> 32) & M), mask)
        self.put(dest, np.where(invalid, UNKNOWN, res & M), mask)

    def visit(self, i, k):
        p, op, t = self.v.code[i]
        mask = self.guard(p)
        if op == "EXIT":
            need(
                i < self.v.start and np.array_equal(mask, self.live == 0),
                "wrong null guard",
            )
            self.nulls += int(mask.sum())
            self.active &= ~mask
        elif op == "LDG.E.CONSTANT":
            need(i < self.v.start, "unexpected descriptor fetch")
            self.descriptor(t, mask)
        elif op in ("STS", "STS.128", machine.COPY, "LDG.E.128"):
            need((op == "STS") == (i < self.v.start), "wrong transfer phase")
            self.transfers(i, op, t, mask, k)
        elif op in (machine.BAR, "LDGDEPBAR", "DEPBAR.LE"):
            need(not p, "conditional fence")
        elif op == "ULDC.64":
            need(not p and t[1:] == ["c[0x0][0x118]"], "unknown uniform")
            self.put(t[0], self.empty, mask)
            self.put("UR" + str(int(t[0][2:]) + 1), self.empty, mask)
        elif op == "CALL.REL.NOINC":
            need(
                i == self.v.last - 1 and np.array_equal(mask, self.active & (k == 7)),
                "incorrect exit depth",
            )
        elif op == "LDS" and p == "@!PT":
            need(t == ["RZ", "[RZ]"] and not mask.any(), "dead load")
        elif op in (
            "CS2R",
            "PRMT",
            "I2F.F16",
            "HMUL2",
            "LDS",
            "LDS.64",
            "LDS.128",
            machine.LD,
            machine.MMA,
            machine.CAST,
            machine.SCALE,
            machine.FUSED,
            machine.HALF,
        ):
            for j in range(memory.width(op)):
                self.put("R" + str(machine.reg(t[0]) + j), self.empty, mask)
        else:
            self.operation(op, t, mask)

    def run(self):
        for i in range(self.v.start):
            self.visit(i, 0)
        need(
            self.nulls == 3 * 256 and self.routes == 4 and self.ids == 3 * 36,
            "descriptor coverage",
        )
        for k in range(8):
            for i in range(self.v.start, self.v.last):
                self.visit(i, k)
        need(
            self.headers == 24 * 8 * 256
            and self.fetches == 24 * 8 * (144 + 1024)
            and self.carries > 0,
            "global load coverage",
        )
        return {
            "cases": sha(encode(self.cases)),
            "descriptors": len(self.cases),
            "empty": self.nulls // 256,
            "ID_words": self.ids,
            "headers": self.headers,
            "vectors": self.fetches,
            "higher_word_changes": self.carries,
            "checks": self.checks,
            "model": "sm86_integer_cpu_subset",
            "device_execution": False,
            "physical_addresses_proven": False,
            "payload_executed": False,
            "qualified": False,
        }


def rematerialized(view, c):
    """Check the constrained scalar loop which recomputes pointers in K.

    Bind a narrowly specified prelude, validate actual addresses, then start
    tracing the header payload exactly at its only possible source.
    """
    need(
        c.get("bounds") == 3 and c["x"] and not c["rhs"] and not c["y"],
        "different resource path",
    )
    seq = view.code[view.start : view.first]
    first = [i for i, (_, op, _) in enumerate(seq) if op == "LDG.E.128"]
    need(first == ([20] if c["mapping"] else [7]), "unrecognized header scope")
    t = first[0]
    for pred, op, args in seq[:t]:
        need(
            not pred
            and op
            in (
                "IMAD",
                "IMAD.WIDE.U32",
                "IMAD.IADD",
                "IMAD.MOV.U32",
                "IMAD.SHL.U32",
                "IMAD.X",
                "IADD3",
                "LEA.HI",
                "LEA",
                "LEA.HI.X.SX32",
                "SHF.R.S32.HI",
                "SHF.R.U32.HI",
                "SEL",
                "LOP3.LUT",
            ),
            "unmodeled memory or conversion before load",
        )
    counts = []
    for i, (pred, op, args) in enumerate(seq, view.start):
        if i in view.live:
            continue
        if op == "IMAD":
            counts.append((pred, args[2]))
        if op == "IMAD.WIDE.U32":
            need(not pred and args[2] == "0x90", "wrong block width")
        if op in ("SEL", "SHF.R.S32.HI", "IMAD.MOV.U32"):
            need(i < view.start + t, "extra gate selector")
    need(
        sorted(counts)
        == sorted(
            [("", "0x8")]
            + [("", "0x90")] * 5
            + [("@!P0", k) for k in ("0x2", "0x24", "c[0x0][0x190]")]
        ),
        "unexpected producer stride",
    )
    need(sum(op == "IMAD.WIDE.U32" for _, op, _ in seq) == 5, "wrong pointer count")
    result = Replay(view, c).run()
    need(
        result["headers"] == 49152 and result["vectors"] == 224256, "pointer validation"
    )
    return view.start + t
