"""Symbolic address slices in the unrolled SM86 reduction.

No workload descriptor is supplied to the slice. An address or lane
index that still requires one fails. V446 checks the branch masks and
global producers separately. This audit follows the verified active
loop paths including the final step without a subsequent prefetch.
"""

from bisect import bisect_left
from collections import Counter

from . import dream_pipeline446_repeat as dynamic
from . import dream_warp435_addresses as links
from .dream_match import need

si = dynamic.si
m = links.m
mem = links.memory
T = mem.LANES


def target(layout, slot):
    """The producing word addresses required by each operand of MMA."""
    width = layout.width
    base = width + slot * layout.span
    x = base + 72 * width
    result = {}

    def add(words, label):
        sites = tuple(4 * p for p in words)
        need(
            len(sites) == 256
            and sites not in result
            and min(sites) >= base * 4
            and max(sites) < (base + layout.span) * 4,
            "aliased operand",
        )
        result[sites] = label

    rows = [16 * (t // 32) + t % 16 for t in T]
    for pair in range(4):
        add(
            (
                x
                + rows[t] * layout.pitch
                + 4 * ((2 * pair + (t % 32) // 16) ^ (rows[t] & layout.mask))
                for t in T
            ),
            ("A", pair),
        )
        for stripe in range(width // 8):
            add(
                (
                    base
                    + 36 * (width * (pair // 2) + 8 * stripe + t % 8)
                    + 4
                    + 16 * (pair % 2)
                    + 4 * ((t % 32) // 8)
                    for t in T
                ),
                ("B", pair, stripe),
            )
    for group in range(8):
        for stripe in range(width // 8):
            for side in range(2):
                add(
                    (
                        base
                        + 36 * (width * (group // 4) + 8 * stripe + 2 * (t % 4) + side)
                        + group % 4
                        for t in T
                    ),
                    ("ds", group, 8 * stripe + side, -1),
                )
    return result


class View(links.Addresses):
    def __init__(self, body, p, path):
        self.code = []
        self.writes = {}
        self.cache = {}
        self.live = set()
        self.divergent = set()
        self.regions = []
        self.static = []
        self.path = path
        self.labels = [target(path.local, v) for v in range(path.local.slots)]
        need(len(body) == len(p.entries), "program span")
        conditional = []
        for i in range(p.begin):
            if p.entries[i] == "Jump":
                stop = p.row(i)[-2]
                need(
                    path.prefetched
                    and path.local.width == 16
                    and p.entries[stop] == "Join"
                    and i < stop < p.begin,
                    "unknown branch in prologue",
                )
                conditional.extend(range(i + 1, stop))
            self.append(i, p, body)
        self.divergent.update(conditional)
        guards = [i for i in range(p.begin, p.leave) if p.entries[i] == "Jump"]
        need(len(guards) == int(path.prefetched), "unknown loop path")
        for step in range(8):
            lower = len(self.code)
            skip = set()
            if guards:
                head = guards[0]
                stop = p.row(head)[-2]
                need(
                    head < stop < p.leave and p.entries[stop - 1] == "Commit",
                    "unproven copy skip",
                )
                if step == 7:
                    skip.update(range(head + 1, stop))
            for i in range(p.begin, p.leave):
                if i not in skip:
                    self.append(i, p, body)
            self.regions.append((lower, len(self.code)))
        self.last = len(self.code)

    def append(self, i, p, body):
        self.static.append(i)
        if body[i][0] != "@!PT":
            for reg in dynamic.written(p, i):
                if reg < 255:
                    self.writes.setdefault(reg, []).append(len(self.code))
        self.code.append(body[i])

    def defining(self, name, at):
        writes = self.writes.get(m.reg(name), [])
        ix = bisect_left(writes, at)
        need(ix and writes[ix - 1] not in self.divergent, "unknown or split dependency")
        return writes[ix - 1]

    def evaluate(self, i, op, terms):
        if op == "SHF.L.U32":
            need(
                len(terms) == 3
                and terms[2] == "RZ"
                and terms[1].startswith("0x")
                and int(terms[1], 16) < 32,
                "unknown left shift",
            )
            return 0, tuple(
                (x << int(terms[1], 16)) & mem.MASK for x in self.integer(terms[0], i)
            )
        return super().evaluate(i, op, terms)

    def obligations(self, k, arm):
        start, end = self.regions[k]
        seen = Counter()
        actual = {}
        routes = {}
        order = []
        select = []
        repeat = []
        expected = self.labels[k % self.path.local.slots]
        for i in range(start, end):
            pred, op, t = self.code[i]
            if op == links.INDEX:
                _, _, index = links.unpack(self.code[i])
                routes[i] = self.integer(index, i)
            if (
                op == "LOP3.LUT"
                and t[:2] == ["P0", "RZ"]
                and t[3:] == ["0x1", "RZ", "0xc0", "!PT"]
            ):
                vector = self.integer(t[2], i)
                need(
                    tuple(v % 2 for v in vector) == tuple(t % 2 for t in T),
                    "header parity",
                )
                select.append(i)
            if op not in (m.LD, "LDS", "LDS.128") or pred == "@!PT":
                continue
            size = mem.width(op)
            base = self.address(t[1], i)
            need(not pred and all(v % (size * 4) == 0 for v in base), "unverified read")
            order.append((self.static[i], base, size))
            if op == m.LD:
                need(
                    base in expected and expected[base][0] in ("A", "B"),
                    "foreign matrix",
                )
                actual[i] = expected[base]
                seen[expected[base]] += 1
                continue
            for j in range(size):
                pos = tuple(v + 4 * j for v in base)
                need(pos in expected and expected[pos][0] == "ds", "foreign scale")
                label = expected[pos]
                if seen[label]:
                    repeat.append((self.static[i], label))
                seen[label] += 1
                actual[i, j] = label
        need(
            set(seen) == set(expected.values())
            and max(seen.values()) <= 2
            and len(routes) == 16
            and len(select) == 1,
            "coverage",
        )
        if arm in dynamic.RELOAD:
            need(
                [j for _, j in repeat] == [("ds", 7, 0, -1), ("ds", 7, 1, -1)],
                "different reload",
            )
        else:
            need(not repeat, "unexpected reload")
        return actual, routes, select[0], order, repeat
