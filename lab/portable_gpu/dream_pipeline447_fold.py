"""Bind SASS load and shuffle routes to the exact ordered FMA expressions.

Coordinates 0..3 and 8..11 denote independent accumulator registers per
thread for the first and second eight-column stripes. The marker proof
checks finite values. This pass tracks bit and operand provenance instead.
"""

from ironmule._experience_store import encode, sha

from . import dream_pipeline447_operands as data
from . import dream_warp435_fold as prior
from .dream_match import need

m = data.m
source = prior.scale.header
CARRIER_OPS = frozenset(("LOP3.LUT", "SHF.R.U32.HI", "PRMT", "I2F.F16", "HMUL2"))
PAIRS = [8 * (i % 2) + i // 2 for i in range(16)]


class Fold(prior.Fold):
    def __init__(self, view, program, step, plan):
        labels, routes, select, _, _ = plan
        super().__init__(
            view,
            labels,
            routes,
            prior.scale.Carriers(),
            prior.wires.Channels(PAIRS, "warp_half2"),
        )
        self.p = program
        self.step = step
        self.select = select
        self.starts = {}
        self.conditional = 0
        self.lane = False

    def _carry(self, name):
        reg = m.reg(name)
        if reg not in self.slots:
            initial = self.v.defining(name, self.v.regions[0][0])
            flag, op, t = self.v.code[initial]
            need(
                not flag
                and (
                    (op == "CS2R" and t[1:] == ["SRZ"])
                    or (op == "IMAD.MOV.U32" and t[1:] == ["RZ"] * 3)
                ),
                "unknown starting accumulator",
            )
            need(
                reg in data.dynamic.written(self.p, self.v.static[initial]),
                "unwritten zero",
            )
            self.starts[reg] = initial
            self.slots[reg] = ("trace", reg, ())
        value = self.slots[reg]
        need(value[0] == "trace", "overwritten partial sum")
        return value

    def matrix(self, t):
        need(
            len(t) == 4
            and t[1].endswith(".ROW")
            and t[2].endswith(".COL")
            and t[3] == "RZ",
            "matrix form",
        )
        x, y = m.reg(t[1][:-4]), m.reg(t[2][:-4])
        first = self.value(t[1][:-4])
        second = self.value(t[2][:-4])
        need(first[0] == "left" and second[0] == "right", "lost fragments")
        group = first[1]
        stripe = second[3]
        need(
            all(self.slots.get(x + i) == ("left", group, i) for i in range(4))
            and all(
                self.slots.get(y + i) == ("right", group, i, stripe) for i in range(2)
            ),
            "crossed operands",
        )
        self.issue.append((group, stripe))
        return [("dot", group, 8 * stripe + i) for i in range(4)]

    def _lookup(self, i, op, t):
        if op == m.LD and self.labels[i][0] == "B":
            _, pair, stripe = self.labels[i]
            return [("right", 2 * pair + j // 2, j % 2, stripe) for j in range(4)]
        return super()._lookup(i, op, t)

    def producer(self, i):
        pred, op, t = self.v.code[i]
        if op not in CARRIER_OPS or not m.REG.fullmatch(t[0]):
            return False
        for parity, live in enumerate(self.source.live):
            selected = (
                not pred
                or (pred == "@P0" and parity == 1)
                or (pred == "@!P0" and parity == 0)
            )
            if selected and any(x in live for x in t[1:]):
                break
        else:
            return False
        if pred:
            need(self.lane and pred in ("@P0", "@!P0"), "unknown coefficient predicate")
            self.conditional += 1
        for parity, live in enumerate(self.source.live):
            if not pred or (pred == "@P0") == bool(parity):
                live[t[0]] = source._arithmetic(op, t, live, parity)
        return True

    def visit(self, i):
        pred, op, t = ins = self.v.code[i]
        if pred == "@!PT":
            return
        ix = self.v.static[i]
        name = self.p.entries[ix]
        regs = tuple(n for n in data.dynamic.written(self.p, ix) if n < 255)
        if i == self.select:
            need(not pred, "conditional parity selector")
            self.lane = True
        elif (
            any(x == "P0" for x in t[:1])
            or name in ("AddC", "AddCC", "LeaC")
            and "P0" in t[1:3]
        ):
            self.lane = False
        if op == "LDG.E.128":
            self.source.load(ins)
            self.slots.update(dict.fromkeys(regs, ("carrier", i)))
            return
        if self.producer(i):
            need(len(regs) == 1, "multiple carriers")
            self.slots[regs[0]] = ("carrier", i)
            return
        repeat = None
        if op == data.links.INDEX:
            _, carrier, _ = data.links.unpack(ins)
            need(self.source.has(carrier), "missing shuffle carrier")
            repeat = [
                self.bindings.transfer(self.routes[i], self.source.words(carrier))
            ]
        elif op in (m.LD, "LDS", "LDS.128"):
            repeat = self._lookup(i, op, t)
        elif op == m.MMA:
            repeat = self.matrix(t)
        elif op in (m.SCALE, m.FUSED, m.HALF, m.CAST):
            repeat = [self._scalar(i, op, t)]
        elif op in ("SHF.R.U32.HI", "LOP3.LUT"):
            x = t[3] if op == "SHF.R.U32.HI" else t[1]
            if m.REG.fullmatch(x) and self.slots.get(m.reg(x), ("unknown",))[0] in (
                "packed",
                "high",
            ):
                repeat = [self._scalar(i, op, t)]
        if repeat is not None:
            need(not pred and len(repeat) == len(regs), "conditional arithmetic")
            self.count[op] += 1
        elif op in ("HMUL2", "I2F.F16", "PRMT"):
            raise ValueError("unbound header")
        else:
            repeat = [("invalid", i)] * len(regs)
        for reg, role in zip(regs, repeat, strict=True):
            self.source.discard(reg, 1)
            self.slots[reg] = role

    def finish(self):
        start, stop = self.v.regions[self.step]
        for i in range(start, stop):
            self.visit(i)
        width = self.v.path.local.width
        coords = [8 * j + z for j in range(width // 8) for z in range(4)]
        need(
            len(self.starts) == len(coords)
            and self.source.count == 1
            and self.conditional == 9
            and sorted(self.issue)
            == [(g, j) for g in range(8) for j in range(width // 8)]
            and self.count[m.MMA] == width
            and self.count[m.FUSED] == 8 * width
            and self.count[m.CAST] == self.count[m.SCALE] == 4 * width,
            "missing terms",
        )
        histories = {}
        for reg in sorted(self.starts):
            label = self.slots[reg]
            need(label[:2] == ("trace", reg), "crossed loop carry")
            histories[label[2]] = reg
        sequence = [prior.expected(c) for c in coords]
        need(sorted(histories) == sequence, "out-of-order terms")
        return {
            "trace": sha(encode(sequence)),
            "registers": [histories[x] for x in sequence],
            "zero_sites": [self.starts[histories[x]] for x in sequence],
            "shuffle": self.bindings.finish(),
            "matrix_order": [list(x) for x in self.issue],
            "fmas_each_lane": len(coords) * 16,
        }
