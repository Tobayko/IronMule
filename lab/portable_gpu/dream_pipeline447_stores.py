"""Verify the address dataflow after the last ordered contribution.

Assume the checked routing mask, the published ID of a live column,
CTA y in [0,8), IDs in [0,2384) and a valid output allocation. Check
the exact split 64-bit addition including byte stride and both carries.
The two inputs to the signed-add idiom never overflow a signed word.
"""

from bisect import bisect_left

from . import dream_pipeline447_operands as data
from .dream_match import need

si = data.si
dynamic = data.dynamic
GRID = si.SPECIAL["SR_CTAID.Y"]
ROW = tuple(8 * (i // 32) + (i % 32) // 4 for i in data.T)


class Stores:
    def __init__(self, p, view):
        self.p = p
        self.v = view
        self.defs = {}
        self.sites = {}
        self.uses = set()
        for loc, pc in enumerate(view.static):
            if view.code[loc][0] == "@!PT":
                continue
            self.sites[pc] = loc
            regs = list(dynamic.written(p, pc))
            if p.entries[pc] in ("LeaC", "AddC", "AddCC"):
                dest = dynamic.operands(p, pc)
                regs.extend(dest[3 if p.entries[pc] == "LeaC" else 4 :])
            for r in regs:
                self.defs.setdefault(r, []).append(loc)

    def defining(self, reg, at):
        writers = self.defs.get(reg, ())
        n = bisect_left(writers, at)
        need(n > 0 and writers[n - 1] not in self.v.divergent, "unbound output")
        return writers[n - 1]

    def read(self, i, op, shift=0):
        pc = self.v.static[i]
        rec = self.p.row(pc)
        need(
            self.p.entries[pc] == op and rec[1] == si.TRUE and rec[-2] == shift,
            "unsupported address dataflow",
        )
        self.uses.add(i)
        return dynamic.operands(self.p, pc)

    def literal(self, reg):
        ix = reg - si.REGISTERS
        need(0 <= ix < len(self.p.constants), "store literal")
        return self.p.constants[ix]

    def match(self, reg, at, expected):
        need(self.defining(reg, at) == expected, "broken store link")

    def block(self, i):
        op = self.p.entries[self.v.static[i]]
        if op == "ShiftL":
            _, src = self.read(i, op, 6)
        else:
            _, src, scale, z = self.read(i, "Product")
            need(z == si.ZERO and self.literal(scale) == 64, "block units")
        loc = self.defining(src, i)
        need(self.read(loc, "Read")[1] == GRID, "wrong block")

    def pair(self, high, low, first):
        _, a, b, c, carry = self.read(low, "AddC")
        need(c == si.ZERO, "nonzero column bias")
        _, x, sign, bit = self.read(high, "HiSX", 1)
        need(bit == carry and x in (a, b) and a != b, "broken logical index")
        self.match(bit, high, low)
        self.match(x, high, self.defining(x, low))
        at = self.defining(sign, high)
        _, opposite = self.read(at, "ShiftRS", 31)
        self.match(opposite, at, self.defining(a if b == x else b, low))
        parts = [self.defining(v, low) for v in (a, b)]
        from_id = []
        for i in parts:
            if self.p.entries[self.v.static[i]] == "Product":
                _, idx, k, d = self.read(i, "Product")
                if self.literal(k) == 512:
                    self.match(idx, i, first)
                    row = self.v.integer(f"R{d}", i)
                    need(row == ROW, "incorrect output row")
                    from_id.append(i)
        need(len(from_id) == 1, "column stride")
        parts.remove(from_id[0])
        self.block(parts[0])

    def stripe(self, chain):
        first = self.sites[chain["sites"][0]]
        last = self.sites[chain["sites"][-1]]
        reg, value = self.read(last, "Store")
        need(value == chain["store"] and reg % 2 == 0, "output data")
        lo = self.defining(reg, last)
        hi = self.defining(reg + 1, last)
        _, col, base, bit = self.read(lo, "LeaC", 2)
        _, x, upper, h, carry = self.read(hi, "HiX", 2)
        need(
            x == col and (base, upper) == (si.BASE + 10, si.BASE + 11) and bit == carry,
            "output base",
        )
        self.match(carry, hi, lo)
        low = self.defining(col, lo)
        self.match(x, hi, low)
        high = self.defining(h, hi)
        self.pair(high, low, first)


def audit(program, view, exits):
    inspector = Stores(program, view)
    for chain in exits:
        inspector.stripe(chain)
    return len(inspector.uses)
