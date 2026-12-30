"""Extend the finite SM86 address replay through the guarded SwiGLU stores.

No device data or generated binary is used. Numerical values are replaced
by opaque labels for the four verified accumulator traces. The old address
stress deliberately uses large synthetic ID offsets. The second panel uses
valid in-range, reverse-ordered IDs and additional descriptor widths.
"""

import re

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_matrix421_addresses as base
from . import dream_warp435_addresses as links
from .dream_match import need

M = base.M
UNKNOWN = base.UNKNOWN
machine = base.machine
LOG2E = "-1.4426950216293334961"


def shifted_low(x, y):
    """LEA scales a 32-bit element index before adding the base low word.

    The LEA.HI.X partner already adds the shifted-out bits. Only overflow
    from adding the two low words feeds its predicate.
    """
    total = ((x << 2) & M) + y
    return total & M, total >> 32


def holdout():
    records = []
    for group, length in enumerate((2, 4, 7, 9, 16, 26, 47, 73, 117)):
        n = 8 * length
        for live in range(9):
            low = (31 * group + 13 * live + 5) % (n - live + 1)
            records.append(
                [
                    n,
                    live,
                    low,
                    (5 * live + 7 * group) % (length + 256),
                    (3 * group + live) % 8,
                    (59 * group + 17 * live + 1) % 256,
                ]
            )
    return records


class IntegerReplay(base.Replay):
    def operation(self, op, t, mask):
        if op != "LOP3.LUT":
            return super().operation(op, t, mask)
        # Truth tables index 4a + 2b + c. In particular 0xf8 is a|(b&c).
        dest, *args = t
        predicate = dest.startswith("P")
        if predicate:
            need(args[0] == "RZ", "unmodeled second lookup destination")
            args = args[1:]
        need(
            len(args) == 5
            and args[-1] == "!PT"
            and re.fullmatch(r"0x[0-9a-f]{1,2}", args[3]),
            "malformed lookup",
        )
        x, y, z = map(self.word, args[:3])
        table = int(args[3], 16)
        raw = links._table(x, y, z, table)
        val = (raw != 0).astype(np.int64) if predicate else raw
        self.put(dest, np.where((x < 0) | (y < 0) | (z < 0), UNKNOWN, val), mask)

    def visit(self, i, k):
        pred, op, t = self.v.code[i]
        if op == "CS2R":
            need(
                i < self.v.start
                and not pred
                and len(t) == 2
                and t[1] == "SRZ"
                and machine.reg(t[0]) % 2 == 0,
                "unsupported special register",
            )
            self.put(t[0], self.full(0), self.active)
            self.put(base._next(t[0]), self.full(0), self.active)
            return
        super().visit(i, k)


class Output(IntegerReplay):
    def __init__(self, view, config, writes, results, routes, *, bounded):
        # The previous constructor accepts shared coefficient stores only.
        # Bind the actual verified producer list, including register-only variants.
        self.v = view
        self.c = config
        need(
            not config["y"]
            and all(o.split(".")[0] not in ("STL", "LDL") for _, o, _ in view.code)
            and type(bounded) is bool,
            "unsupported store model",
        )
        self.bounded = bounded
        self.writes = writes
        self.sources = routes
        self.result_regs = results
        self.cases = holdout() if bounded else base.cases()
        table = np.repeat(np.asarray(self.cases, dtype=np.int64), 256, axis=0)
        self.n, self.live, self.low, self.x, self.y, self.expert = table.T
        self.lane = np.arange(len(table), dtype=np.int64) % 256
        self.active = np.ones_like(self.lane, dtype=bool)
        self.empty = np.full_like(self.lane, UNKNOWN)
        self.routes = self.fetches = self.carries = self.headers = self.ids = (
            self.checks
        ) = self.nulls = 0
        self.variables = {
            "PT": self.full(1),
            "RZ": self.full(0),
            "URZ": self.full(0),
            "c[0x0][0x18]": self.full(0x812400),
            "c[0x0][0x190]": self.n,
            "c[0x0][0x194]": self.full(2),
            "SR_TID.X": self.lane % 32,
            "SR_TID.Y": self.lane // 32,
            "SR_CTAID.X": self.x,
            "SR_CTAID.Y": self.y,
        }
        index = np.arange(len(table), dtype=np.int64) // 256
        self.roots = []
        for i in range(6):
            offset = 0x160 + 8 * i
            ptr = ((0x108 + 29 * i + index) << 32) + (1 << 32) - 16 * (i + 3 + index)
            self.roots.append(ptr)
            self.variables[f"c[0x0][{hex(offset)}]"] = ptr & M
            self.variables[f"c[0x0][{hex(offset + 4)}]"] = ptr >> 32
        self.tags = None
        self.received = self.full(0)
        self.stored = self.full(0)
        self.sites = []
        self.broadcasts = 0

    def descriptor(self, t, mask):
        super().descriptor(t, mask)
        if self.routes == 4 and self.bounded:
            self.put(t[0], self.n - 1 - self.low - self.lane, mask)

    def number(self, column):
        return (
            self.n - (self.low + column + 1)
            if self.bounded
            else self.low + column + 0x200000
        )

    def transfers(self, i, op, t, mask, k):
        if self.bounded and op == "STS":
            need(
                np.array_equal(mask, self.active & (self.lane < self.live)),
                "bad publication",
            )
            self.check(self.shared(t[0]), 4 * self.lane, mask, "wrong ID slot")
            self.check(self.word(t[1]), self.number(self.lane), mask, "wrong ID value")
            self.ids += int(mask.sum())
            return
        super().transfers(i, op, t, mask, k)

    def visit(self, i, k):
        _, op, _ = self.v.code[i]
        if op == links.INDEX:
            output, _, source = links.unpack(self.v.code[i])
            ids = np.asarray(self.sources[i], dtype=np.int64)[self.lane]
            self.check(
                self.word(source), ids, self.active, "inconsistent broadcast route"
            )
            self.put(output, self.empty, self.active)
            self.broadcasts += int(self.active.sum())
            return
        super().visit(i, k)

    def put(self, name, value, mask):
        super().put(name, value, mask)
        if self.tags is not None and name in self.tags:
            self.tags[name] = np.where(mask, UNKNOWN, self.tags[name])

    def tag(self, name, mask):
        need(name in self.tags and mask.any(), "unbound SwiGLU input")
        selected = self.tags[name][mask]
        need(
            selected[0] >= 0 and (selected == selected[0]).all(),
            "inconsistent value lineage",
        )
        return int(selected[0])

    def symbolic(self, op, t, mask):
        # Each pair of codes represents low and high columns of the same lane.
        # Codes 0..1 are up, 2..3 are gate.
        x = self.tag(t[1], mask)
        col = x % 2
        if op == "FMUL.FTZ" and t[2:] == [LOG2E]:
            need(x == 2 + col, "wrong gate")
            z = 4 + col
        elif op == "MUFU.EX2":
            need(x == 4 + col and len(t) == 2, "wrong exponential")
            z = 6 + col
        elif op == "FADD.FTZ":
            need(x == 6 + col and t[2:] == ["1"], "different denominator")
            z = 8 + col
        elif op == "MUFU.RCP":
            need(x == 8 + col and len(t) == 2, "different reciprocal")
            z = 10 + col
        else:
            need(op == "FMUL.FTZ" and len(t) == 3, "unknown activation")
            y = self.tag(t[2], mask)
            if {x, y} == {2 + col, 10 + col}:
                z = 12 + col
            else:
                need({x, y} == {col, 12 + col}, "wrong up/gate pair")
                z = 14 + col
        self.put(t[0], self.empty, mask)
        self.tags[t[0]] = np.where(mask, z, self.tags.get(t[0], self.empty))

    def load_id(self, t, mask):
        ptr = self.shared(t[1])
        origin = 2 * (self.lane % 4)
        delta = ptr - 4 * origin
        need(
            len(t) == 2 and np.all(~mask | ((delta == 0) | (delta == 4))),
            "wrong output ID source",
        )
        column = origin + (delta == 4)
        bit = 1 + (delta == 4).astype(np.int64)
        need(
            np.all(~mask | ((column < self.live) & ((self.received & bit) == 0))),
            "unpublished or repeated ID",
        )
        self.received |= np.where(mask, bit, 0)
        self.put(t[0], self.number(column), mask)

    def store(self, t, mask):
        value = self.tag(t[1], mask)
        need(len(t) == 2 and value in (14, 15), "unverified store")
        side = value - 14
        col = 2 * (self.lane % 4) + side
        row = 64 * self.y + self.lane // 4
        idx = self.number(col)
        need(np.array_equal(mask, col < self.live), "wrong output mask")
        need(
            np.all(~mask | (((self.received >> side) & 1) == 1))
            and not ((self.stored >> side) & mask).any(),
            "unread ID or duplicate output",
        )
        if self.bounded:
            need(
                np.all(~mask | ((idx >= 0) & (idx < self.n) & (row < 512))),
                "output out of bounds",
            )
        self.check(
            self.address(t[0], mask),
            self.roots[5] + 4 * (512 * idx + row),
            mask,
            "wrong output pointer",
        )
        self.stored |= mask.astype(np.int64) << side
        self.sites.append(int(mask.sum()))

    def controls(self, op, t, mask):
        if op == "LEA" and len(t) == 5 and t[1].startswith("P"):
            need(t[4] == "0x2" and t[3] == "c[0x0][0x188]", "unknown store scale")
            index = self.use(self.word(t[2]), mask, "invalid element index")
            offset = self.use(self.word(t[3]), mask, "invalid destination")
            value, c = shifted_low(index, offset)
            self.put(t[0], value, mask)
            self.put(t[1], c, mask)
        elif op in ("USHF.L.U32", "USHF.R.S32.HI"):
            need(len(t) == 4 and re.fullmatch(r"UR[0-9]+", t[0]), "bad uniform shift")
            if op == "USHF.L.U32":
                need(t[2:] == ["0x6", "URZ"], "tile pitch")
                x = self.use(self.word(t[1]), mask, "missing block row")
                y = (x << 6) & M
            else:
                need(t[1:3] == ["URZ", "0x1f"], "row sign")
                x = self.use(self.word(t[3]), mask, "missing uniform value")
                y = (base._signed(x) >> 31) & M
            self.put(t[0], y, mask)
        elif op == "LDS":
            self.load_id(t, mask)
        elif op == "STG.E":
            self.store(t, mask)
        elif op in ("FMUL.FTZ", "MUFU.EX2", "FADD.FTZ", "MUFU.RCP"):
            self.symbolic(op, t, mask)
        else:
            self.operation(op, t, mask)

    def tail(self):
        start = self.v.last + 1
        self.tags = {f"R{n}": self.full(j) for j, n in enumerate(self.result_regs)}
        need(len(self.tags) == 4, "overlapping result registers")
        join = None
        sleeping = None
        ip = start
        code = self.v.code
        visited = 0
        while self.active.any():
            need(start <= ip < len(code) and visited < 256, "unverified store exit")
            visited += 1
            pred, op, t = code[ip]
            mask = self.guard(pred)
            if op == "BRA":
                dest = int(t[0], 16)
                need(
                    len(t) == 1 and dest % 16 == 0 and ip < dest // 16 < len(code),
                    "invalid tail jump",
                )
                if mask.any():
                    if np.array_equal(mask, self.active):
                        ip = dest // 16
                        continue
                    need(
                        join is not None and dest // 16 == join[1] and sleeping is None,
                        "unrecognized reconvergence",
                    )
                    sleeping = mask.copy()
                    self.active &= ~mask
            elif op == "BSSY":
                dest = int(t[1], 16)
                need(
                    not pred
                    and join is None
                    and len(t) == 2
                    and dest % 16 == 0
                    and ip < dest // 16 <= len(code)
                    and code[dest // 16 - 1] == ("", "BSYNC", [t[0]]),
                    "bad reconvergence token",
                )
                join = (t[0], dest // 16 - 1)
            elif op == "BSYNC":
                need(not pred and join == (t[0], ip), "unmatched barrier")
                if sleeping is not None:
                    self.active |= sleeping
                    sleeping = None
                join = None
            elif op == "EXIT":
                need(t == [""] and join is None, "unjoined exit")
                self.active &= ~mask
            elif mask.any():
                self.controls(op, t, mask)
            ip += 1
        even = 2 * (self.lane % 4)
        expected = (even < self.live).astype(np.int64) + 2 * ((even + 1) < self.live)
        need(
            join is None
            and sleeping is None
            and np.array_equal(self.received, expected)
            and np.array_equal(self.stored, expected)
            and len(self.sites) == 2,
            "incomplete output",
        )
        return visited

    def execute(self):
        for i in range(self.v.start):
            self.visit(i, 0)
        empty = sum(live == 0 for n, live, *_ in self.cases)
        live_count = sum(live for n, live, *_ in self.cases)
        loops = (len(self.cases) - empty) * 8
        need(
            self.nulls == 256 * empty and self.routes == 4 and self.ids == live_count,
            "descriptor coverage",
        )
        for k in range(8):
            for i in range(self.v.start, self.v.last):
                self.visit(i, k)
        need(
            self.headers == 256 * loops
            and self.fetches == loops * 1168
            and self.carries > 0
            and self.broadcasts == 256 * loops * len(self.sources),
            "missing transfer",
        )
        steps = self.tail()
        need(sum(self.sites) == 64 * live_count, "miscounted stores")
        return {
            "cases": sha(encode(self.cases)),
            "descriptors": len(self.cases),
            "empty": empty,
            "headers": self.headers,
            "vectors": self.fetches,
            "higher_word_changes": self.carries,
            "broadcasts": self.broadcasts,
            "checks": self.checks,
            "ID_words": self.ids,
            "elements": sum(self.sites),
            "active_tail_sites": steps,
            "columns": "bounded_reverse" if self.bounded else "synthetic_high_offset",
            "model": "sm86_guarded_swiglu",
            "numeric_activation_executed": False,
            "physical_addresses_proven": False,
            "device_execution": False,
            "qualified": False,
        }
