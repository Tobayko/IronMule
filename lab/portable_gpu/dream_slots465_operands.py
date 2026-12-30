"""Prove the location and generation of every shared-memory operand in the loop."""

from collections import Counter

from . import dream_pipeline447_operands as original
from . import dream_slots464_trace as tr
from .dream_match import need

mem = original.mem
m = original.m
T = original.T
dynamic = original.dynamic
links = original.links


class Sequence(original.View):
    """Expand only the active iterations. Keep the final conditional branch."""

    def __init__(self, body, p, path, period):
        need(
            path.local.width == 8
            and len(body) == len(p.entries)
            and period in (1, 2)
            and len(body) < 1201,
            "wrong physical program",
        )
        self.code = []
        self.writes = {}
        self.cache = {}
        self.live = set()
        self.divergent = set()
        self.regions = []
        self.static = []
        self.path = path
        self.labels = [original.target(path.local, i) for i in range(path.local.slots)]
        for i in range(p.begin):
            need(p.entries[i] not in ("Jump", "Escape"), "unknown entry path")
            self.append(i, p, body)
        guards = [i for i in range(p.begin, p.leave) if p.entries[i] == "Jump"]
        need(len(guards) == int(path.prefetched), "unknown copy path")
        skip = set()
        if guards:
            index = guards[0]
            target = p.row(index)[-2]
            need(
                index < target < p.leave
                and p.entries[target - 1] == "Commit"
                and p.entries[index:target].count("Copy") == 4
                and p.entries[index:target].count("Fill") == 1
                and p.entries[index:target].count("Commit") == 1,
                "unexpected prefetch guard",
            )
            skip = set(range(index + 1, target))
        rounds = 8 // period
        for iteration in range(rounds):
            first = len(self.code)
            for i in range(p.begin, p.leave):
                if iteration != rounds - 1 or i not in skip:
                    self.append(i, p, body)
            self.regions.append((first, len(self.code)))
        self.last = len(self.code)
        self.stream = [p.entries[i] for i in self.static]
        self.headers = self.positions("Header")
        self.waits = self.positions("Wait")
        self.commits = self.positions("Commit")
        self.fences = self.positions("Fence")
        need(
            len(self.headers) == len(self.waits) == len(self.commits) == 8
            and len(self.fences) == 8 * (1 + int(path.final_fence)),
            "incomplete loop",
        )
        for step, (head, commit, wait) in enumerate(
            zip(self.headers, self.commits, self.waits, strict=True)
        ):
            first, end = self.regions[step // period]
            seen = self.fences[step * (1 + int(path.final_fence))]
            need(
                first <= min(head, wait)
                and max(head, wait) < seen < end
                and commit < wait
                and (not step or self.waits[step - 1] < commit),
                "out-of-order stage",
            )
        multiplicity = Counter(self.static)
        for pc, count in tr.multiplicity(p, path, period).items():
            need(multiplicity[pc] == count, "wrong active prefetch path")

    def positions(self, op):
        return [i for i, entry in enumerate(self.stream) if entry == op]

    def selectors(self):
        parity = {}
        for i in self.positions("LopPred"):
            pred, op, t = self.code[i]
            if (
                op == "LOP3.LUT"
                and t[1] == "RZ"
                and t[3:] == ["0x1", "RZ", "0xc0", "!PT"]
            ):
                need(
                    not pred
                    and t[0] in ("P0", "P1", "P2", "P3", "P4", "P5", "P6")
                    and tuple(n & 1 for n in self.integer(t[2], i))
                    == tuple(t & 1 for t in T),
                    "unknown parity",
                )
                parity[i] = t[0], True
        for i in self.positions("NeAnd"):
            if i < self.regions[0][0]:
                continue
            pred, op, t = self.code[i]
            if (
                t[:2] == ["P2", "PT"]
                and t[-1] == "PT"
                and (op, t[3]) in {("ISETP.NE.AND", "RZ"), ("ISETP.NE.U32.AND", "0x1")}
            ):
                need(
                    not pred and self.integer(t[2], i) == tuple(t & 1 for t in T),
                    "unknown comparison parity",
                )
                parity[i] = t[0], t[3] == "RZ"
        need(len(parity) > 0, "no coefficient selector")
        return parity

    def operands(self):
        """Use fence and wait order, never address coincidence, to name a stage."""
        owners = {}
        routes = {}
        repeated = []
        ordered = []
        for step, wait in enumerate(self.waits):
            first = self.fences[step * (1 + int(self.path.final_fence))]
            end = self.waits[step + 1] if step < 7 else self.last
            reader = self.labels[step % self.path.local.slots]
            seen = Counter()
            hist = []
            for pos in range(wait, end):
                pred, op, args = self.code[pos]
                if op not in (m.LD, "LDS", "LDS.128") or pred == "@!PT":
                    continue
                size = mem.width(op)
                base = self.address(args[1], pos)
                need(
                    first < pos and not pred and all(n % (4 * size) == 0 for n in base),
                    "unaligned or early read",
                )
                if self.path.final_fence:
                    need(pos < self.fences[2 * step + 1], "read after retirement")
                hist.append((self.static[pos], base, size))
                if op == m.LD:
                    need(
                        base in reader and reader[base][0] in ("A", "B"),
                        "foreign fragment",
                    )
                    tag, pair, *more = reader[base]
                    seen[reader[base]] += 1
                    need(seen[reader[base]] == 1, "repeated matrix fragment")
                    owners[pos] = (tag, pair + step * 4, *more)
                else:
                    for j in range(size):
                        v = tuple(a + 4 * j for a in base)
                        need(v in reader and reader[v][0] == "ds", "foreign scale")
                        tag, group, side, index = reader[v]
                        seen[reader[v]] += 1
                        if seen[reader[v]] > 1:
                            repeated.append((step, self.static[pos], group, side))
                        owners[pos, j] = (tag, group + 8 * step, side, index)
            need(set(seen) == set(reader.values()), "missing shared operand")
            ordered.append(hist)
        for i in self.positions("Shuffle"):
            _, _, reg = links.unpack(self.code[i])
            routes[i] = self.integer(reg, i)
        need(
            len(routes) == 128
            and len(owners) == 8 * 24 + len(repeated)
            and sum(len(h) for h in ordered)
            == sum(
                1
                for i in range(self.last)
                if self.stream[i] in ("Shared4", "Scalar", "Matrix")
                and self.code[i][0] != "@!PT"
            ),
            "unaccounted data access",
        )
        return owners, routes, self.selectors(), ordered, repeated

    def windows(self):
        windows = []
        for h, c, w in zip(self.headers, self.commits, self.waits, strict=True):
            terms = Counter(self.stream[c + 1 : w])
            windows.append(
                {
                    "commit": self.static[c],
                    "wait": self.static[w],
                    "sites_between": w - c - 1,
                    "matrix": terms["Dot"],
                    "fmas": terms["Fused"],
                    "header_minus_wait": h - w,
                }
            )
        return windows
