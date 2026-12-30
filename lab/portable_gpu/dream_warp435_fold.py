"""Independent check of matrix fragments and each accumulator's ordered history.

Lower a register to an operand or a symbolic trace, never to a numeric
sample. A trace contains all sixteen FMAs for one output. All four traces
must finish in their respective loop-carried register. Broadcast labels are
obtained from an independent per-lane audit, never injected as fake loads.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_matrix416_reduce as parent
from . import dream_warp435_addresses as links
from . import dream_warp435_channels as wires
from . import dream_warp435_origins as scale
from .dream_match import need

m = links.m


def expected(coord):
    return tuple((g, coord, term) for g in range(8) for term in ("weight", "offset"))


def relation(x, y, phase):
    if x[0] == "ds":
        x, y = y, x
    need(
        x[0] == "dm" and y[0] == "ds" and x[1] == y[1] and x[3] == y[3] == phase,
        "incompatible factors",
    )
    return x[1], 2 * x[2] + y[2]


class Fold:
    def __init__(self, view, labels, routes, source, bindings=None):
        self.v = view
        self.labels = labels
        self.routes = routes
        self.source = source
        self.bindings = bindings
        self.slots = {}
        self.roots = set()
        self.issue = []
        self.count = Counter()

    def value(self, name):
        number = m.reg(name)
        need(number in self.slots, "missing input")
        return self.slots[number]

    def _carry(self, name):
        reg = m.reg(name)
        if reg not in self.slots:
            need(reg not in self.roots, "reinitialized root")
            parent._zero(self.v, reg)
            self.roots.add(reg)
            self.slots[reg] = ("trace", reg, ())
        carry = self.slots[reg]
        need(carry[0] == "trace", "missing accumulator")
        return carry

    def accumulate(self, t):
        need(len(t) == 4, "FMA width")
        _, root, record = self._carry(t[3])
        x, y = self.value(t[1]), self.value(t[2])
        if len(record) % 2:
            g, coord = relation(x, y, 1)
            key = "offset"
        else:
            if x[0] == "fp":
                x, y = y, x
            need(
                x[0] == "scale" and y[0] == "fp" and x[1:] == y[1:],
                "wrong dot or scale",
            )
            _, g, coord = x
            key = "weight"
        return ("trace", root, (*record, (g, coord, key)))

    def matrix(self, t):
        need(
            len(t) == 4
            and t[1].endswith(".ROW")
            and t[2].endswith(".COL")
            and t[3] == "RZ",
            "unknown signed matrix instruction",
        )
        d, x, y = m.reg(t[0]), m.reg(t[1][:-4]), m.reg(t[2][:-4])
        need(
            d % 4 == x % 4 == y % 2 == 0 and x in self.slots,
            "unaligned matrix fragment",
        )
        group = self.slots[x][1]
        need(
            all(self.slots.get(x + i) == ("left", group, i) for i in range(4))
            and all(self.slots.get(y + i) == ("right", group, i) for i in range(2)),
            "fragment mismatch",
        )
        self.issue.append(group)
        return [("dot", group, coord) for coord in range(4)]

    def _lookup(self, i, op, t):
        need(len(t) == 2, "unknown shared load")
        if op == m.LD:
            kind, right = self.labels[i]
            if kind == "B":
                return [("right", 2 * right + j // 2, j % 2) for j in range(4)]
            need(kind == "A", "unknown Q4 matrix")
            return [("packed", right, j) for j in range(4)]
        return [self.labels[i, j] for j in range(links.memory.width(op))]

    def _scalar(self, i, op, t):
        if op == "SHF.R.U32.HI":
            need(len(t) == 4 and t[1:3] == ["RZ", "0x4"], "different shift")
            x = self.value(t[3])
            need(x[0] == "packed", "non-Q4 input")
            return ("high", *x[1:])
        if op == "LOP3.LUT":
            need(t[2:] == ["0xf0f0f0f", "RZ", "0xc0", "!PT"], "different lane mask")
            x = self.value(t[1])
            need(x[0] in ("high", "packed"), "unbound Q4")
            return ("left", 2 * x[1] + int(x[0] == "high"), x[2])
        if op == m.HALF:
            need(len(t) == 3 and t[1] == "-RZ", "unknown expansion")
            reg, lane = t[2].split(".")
            need(lane in ("H0_H0", "H1_H1"), "half index")
            x = self.value(reg)
            need(x[0] in ("ds", "dm") and x[3] == -1, "widened twice")
            return (*x[:3], int(lane == "H1_H1"))
        if op == m.CAST:
            need(len(t) == 2, "cast width")
            x = self.value(t[1])
            need(x[0] == "dot", "cast before matrix product")
            return ("fp", *x[1:])
        if op == m.SCALE:
            need(len(t) == 3, "scale width")
            return ("scale", *relation(self.value(t[1]), self.value(t[2]), 0))
        if op == m.FUSED:
            return self.accumulate(t)
        need(
            op in ("IADD3", "IMAD", "IMAD.MOV.U32", "IMAD.X"), "unrecognized reduction"
        )
        return ("address", i)

    def visit(self, i):
        ins = self.v.code[i]
        pred, op, t = ins
        if isinstance(self.source, scale.Delayed):
            if i == self.source.exit:
                return
            if self.source.execute(ins, i):
                self.slots[m.reg(t[0])] = ("carrier", i)
                return
        need(not pred and t, "conditional reduction")
        self.count[op] += 1
        if op == links.INDEX:
            need(self.bindings is not None, "unexpected shuffle")
            output, reg, _ = links.unpack(ins)
            # Read first. A shuffle may write its own carrier register.
            result = [self.bindings.transfer(self.routes[i], self.source.words(reg))]
        else:
            output = t[0]
            if op in (m.LD, "LDS", "LDS.64", "LDS.128"):
                result = self._lookup(i, op, t)
            elif op == m.MMA:
                result = self.matrix(t)
            elif op == m.HALF and self.source.has(t[2].split(".")[0]):
                # A conversion may be scheduled on either side of the barrier.
                self.source.convert(t)
                self.slots[m.reg(output)] = ("carrier", i)
                return
            else:
                result = [self._scalar(i, op, t)]
        reg = m.reg(output)
        self.source.discard(reg, len(result))
        for index, value in enumerate(result, reg):
            self.slots[index] = value

    def finish(self):
        for i in range(self.v.first + 1, self.v.last - 1):
            if i != self.v.retired:
                self.visit(i)
        if isinstance(self.source, scale.Delayed):
            need(
                self.source.uses <= self.source.definitions, "unreached half predicate"
            )
            need(
                self.source.expansions == (8 if self.count[links.INDEX] == 32 else 0),
                "different carrier expansion",
            )
        need(
            len(self.roots) == 4
            and sorted(self.issue) == list(range(8))
            and self.count[m.MMA] == 8
            and self.count[m.FUSED] == 64
            and self.count[m.CAST] == self.count[m.SCALE] == 32,
            "missing terms",
        )
        histories = []
        for r in sorted(self.roots):
            label = self.slots[r]
            need(label[:2] == ("trace", r), "misdirected loop carry")
            histories.append(label[2])
        target = [expected(j) for j in range(4)]
        need(sorted(histories) == target, "changed accumulation order")
        return {
            "trace": sha(encode(target)),
            "result_registers": [
                sorted(self.roots)[histories.index(z)] for z in target
            ],
            "mma_issue": self.issue,
            "terms": 32,
            "sum_order": list(range(8)),
            "coordinates": 4,
            "channels": self.bindings.finish() if self.bindings else None,
        }


def shared(body, c):
    v = links.Addresses(body)
    writes = links.memory.shared_writes(v, c)
    reads = links.memory.shared_reads(v, c)
    producer = scale.Carriers()
    producer.walk(v, shared=writes)
    producer.verify_shared(wires._reference())
    record = Fold(v, reads, {}, producer).finish()
    baseline = parent.reduction(v, reads)
    need(
        not v.sites and all(record[k] == val for k, val in baseline.items()),
        "different shared control",
    )
    return record
