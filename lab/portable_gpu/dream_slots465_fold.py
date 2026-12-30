"""Check one continuous, versioned stream of packed coefficients and accumulators.

Two neighboring stages may be arbitrarily interleaved after the shared
reads. A register may be reused. A value from a different stage may
never be substituted, even if its numerical value happens to be equal.
"""

from ironmule._experience_store import encode, sha

from . import dream_pipeline447_fold as parent
from . import dream_slots465_operands as data
from .dream_match import need

m = data.m
src = parent.source
dynamic = data.dynamic
wire = parent.prior.wires


class Coefficients:
    def __init__(self):
        self.live = ({}, {})
        self.count = 0
        self.channels = [wire.Channels(parent.PAIRS, "warp_half2") for _ in range(8)]
        self.selector = {}
        self.changes = [0] * 8

    def load(self, ins):
        load = parent.prior.scale.Carriers()
        load.load(ins)
        need(self.count < 8, "excess weight header")
        for table, values in zip(self.live, load.live, strict=True):
            table.update({k: (self.count, x) for k, x in values.items()})
        self.count += 1

    def discard(self, reg):
        for table in self.live:
            table.pop("R" + str(reg), None)

    def arithmetic(self, ins):
        pred, op, t = ins
        if op not in parent.CARRIER_OPS or not m.REG.fullmatch(t[0]):
            return False
        sources = [{live[x][0] for x in t[1:] if x in live} for live in self.live]
        if not any(sources):
            return False
        if pred:
            name = pred.removeprefix("@").removeprefix("!")
            need(
                name in self.selector and pred in ("@" + name, "@!" + name),
                "unknown coefficient selector",
            )
        produced = False
        for parity, live in enumerate(self.live):
            if pred and parity != int(self.selector[name] != pred.startswith("@!")):
                continue
            owners = sources[parity]
            need(len(owners) == 1, "crossed coefficient generations")
            g = next(iter(owners))
            args = {k: v for k, (owner, v) in live.items() if owner == g}
            live[t[0]] = (g, src._arithmetic(op, t, args, parity))
            if pred:
                self.changes[g] += 1
            produced = True
        need(produced, "inactive coefficient writer")
        return True

    def broadcast(self, route, carrier):
        need(
            len(route) == 256 and all(carrier in x for x in self.live),
            "unknown shuffle source",
        )
        pair = tuple(live[carrier] for live in self.live)
        k = pair[route[0] & 1][0]
        words = tuple(x for _, x in pair)
        tag, group, side, index = self.channels[k].transfer(route, words)
        return tag, 8 * k + group, side, index

    def predicates(self, p, pc, t, i, selectors):
        fields = p.row(pc)
        name = p.entries[pc]
        overwritten = set()
        if 320 <= fields[4] < 327 and name not in dynamic.NO_WRITE:
            overwritten.add(fields[4])
        if name in ("AddC", "AddCC", "LeaC"):
            overwritten.update(v for v in fields[5 : 4 + fields[2]] if 320 <= v < 327)
        for reg in overwritten:
            self.selector.pop("P" + str(reg - 320), None)
        if i in selectors:
            need(
                name in ("LopPred", "NeAnd") and selectors[i][0] == t[0],
                "missing parity assignment",
            )
            self.selector[t[0]] = selectors[i][1]

    def finish(self):
        need(
            self.count == 8 and self.changes == [9] * 8,
            "incomplete coefficient lineage",
        )
        return [v.finish() for v in self.channels]


class Trace(parent.Fold):
    def __init__(self, view, p, plan):
        super().__init__(view, p, 0, plan)
        self.source = Coefficients()
        self.selectors = plan[2]
        self.fma_locations = []
        self.loaded = []
        self.accumulations = []

    def visit(self, i):
        pred, op, t = ins = self.v.code[i]
        if pred == "@!PT":
            return
        pc = self.v.static[i]
        regs = tuple(n for n in dynamic.written(self.p, pc) if n < 255)
        self.source.predicates(self.p, pc, t, i, self.selectors)
        if op == "LDG.E.128":
            self.source.load(ins)
            self.slots.update(dict.fromkeys(regs, ("carrier", i)))
            return
        if self.source.arithmetic(ins):
            need(len(regs) == 1, "multiple carriers")
            self.slots[regs[0]] = ("carrier", i)
            return
        result = None
        if op == data.links.INDEX:
            _, carrier, _ = data.links.unpack(ins)
            result = [self.source.broadcast(self.routes[i], carrier)]
        elif op in (m.LD, "LDS", "LDS.128"):
            result = self._lookup(i, op, t)
            self.loaded.append((i, tuple(result)))
        elif op == m.MMA:
            result = self.matrix(t)
        elif op in (m.SCALE, m.FUSED, m.HALF, m.CAST):
            result = [self._scalar(i, op, t)]
            if op == m.FUSED:
                self.fma_locations.append(i)
                self.accumulations.append((i, result[0][2][-1]))
        elif op in ("SHF.R.U32.HI", "LOP3.LUT"):
            x = t[3] if op == "SHF.R.U32.HI" else t[1]
            if m.REG.fullmatch(x) and self.slots.get(m.reg(x), ("unknown",))[0] in (
                "packed",
                "high",
            ):
                result = [self._scalar(i, op, t)]
        if result is not None:
            need(not pred and len(result) == len(regs), "conditional arithmetic")
            self.count[op] += 1
        elif op in ("HMUL2", "I2F.F16", "PRMT"):
            raise ValueError("unbound header")
        else:
            result = [("invalid", i)] * len(regs)
        for reg, role in zip(regs, result, strict=True):
            self.source.discard(reg)
            self.slots[reg] = role

    def finish(self):
        for i in range(self.v.regions[0][0], self.v.last):
            self.visit(i)
        need(
            len(self.starts) == 4
            and sorted(self.issue) == [(g, 0) for g in range(64)]
            and self.count[m.MMA] == 64
            and self.count[m.FUSED] == 8 * 64
            and self.count[m.CAST] == self.count[m.SCALE] == 4 * 64,
            "incomplete arithmetic",
        )
        histories = {}
        for reg in self.starts:
            role = self.slots[reg]
            need(role[:2] == ("trace", reg), "crossed physical carry")
            histories[role[2]] = reg
        sequence = [
            tuple((g, coord, term) for g in range(64) for term in ("weight", "offset"))
            for coord in range(4)
        ]
        need(sorted(histories) == sequence, "crossed group or changed addition order")
        ends = [histories[history] for history in sequence]
        channels = self.source.finish()
        return {
            "registers": ends,
            "trace": sha(encode(sequence)),
            "matrix_order": [i[0] for i in self.issue],
            "matrix_total": len(self.issue),
            "broadcasts": sha(encode(channels)),
            "shifted_groups": len(channels),
            "zero_sites": [self.v.static[self.starts[x]] for x in ends],
            "fmas_each_lane": len(self.fma_locations),
            "order_per_site": sha(encode(self.accumulations)),
            "roots": len(ends),
        }
