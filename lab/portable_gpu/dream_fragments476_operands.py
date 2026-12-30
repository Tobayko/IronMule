"""Independently unfold and bind physical J16 operations to all eight epochs."""

from collections import Counter

from . import dream_fragments475_routes as witness
from . import dream_pipeline447_operands as original
from . import dream_slots465_operands as earlier
from .dream_match import need

tr = witness.tr
mem = original.mem
m = original.m
T = original.T
links = original.links


class Sequence(earlier.Sequence):
    def __init__(self, body, p, path):
        need(
            path.local.width == 16 and len(body) == len(p.entries) <= 1200,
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
            if p.entries[i] == "Jump":
                stop = p.row(i)[-2]
                need(
                    path.prefetched
                    and i < stop < p.begin
                    and p.entries[stop] == "Join",
                    "unknown branch in fill",
                )
                self.divergent.update(range(i + 1, stop))
            self.append(i, p, body)
        loops = tr.loops(p)
        skip = set()
        inner = {b + 1 for _, b in loops[:-1]}
        gs = [
            i
            for i in range(p.begin, p.leave)
            if p.entries[i] == "Jump" and i not in inner
        ]
        splits = {i: p.row(i)[-2] for i in gs if p.entries[p.row(i)[-2]] == "Join"}
        gs = [i for i in gs if i not in splits]
        need(len(gs) == int(path.prefetched) and len(splits) <= 1, "unknown copy path")
        self.branch_sites = []
        restricted = set()
        for i, j in splits.items():
            markers = [
                h
                for h in range(p.begin, i)
                if p.entries[h] == "Mark" and p.row(h)[-2] == j + 1
            ]
            need(
                i < j < p.leave
                and len(markers) == 1
                and p.row(markers[0])[-1] == p.row(j)[-1]
                and body[i][0].startswith("@P")
                and body[i][1] == "BRA"
                and tuple(h for h in range(i + 1, j) if p.entries[h] == "Fill")
                == (j - 2, j - 1)
                and all(
                    p.entries[h]
                    not in (
                        "Commit",
                        "Wait",
                        "Fence",
                        "Copy",
                        "Header",
                        "Dot",
                        "Matrix",
                        "Shared4",
                        "Fused",
                        "Jump",
                        "Mark",
                        "Join",
                        "Shuffle",
                        "Escape",
                    )
                    and (p.entries[h] != "Scalar" or body[h][0] == "@!PT")
                    for h in range(i + 1, j)
                ),
                "unknown conditional right prefix",
            )
            restricted.update(range(i + 1, j))
        if gs:
            head = gs[0]
            target = p.row(head)[-2]
            section = p.entries[head:target]
            need(
                head < target < p.leave
                and section[-1] == "Commit"
                and section.count("Copy") == 4
                and section.count("Fill") == 2
                and section.count("Commit") == 1,
                "prefetch guard",
            )
            skip = set(range(head + 1, target))
        for step in range(8):
            low = len(self.code)
            for i in witness.dynamic(p):
                if step != 7 or i not in skip:
                    if i in splits:
                        self.branch_sites.append(len(self.code))
                    if i in restricted:
                        self.divergent.add(len(self.code))
                    self.append(i, p, body)
            self.regions.append((low, len(self.code)))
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
            first, end = self.regions[step]
            seen = self.fences[step * (1 + int(path.final_fence))]
            need(
                first <= min(head, wait)
                and max(head, wait) < seen < end
                and commit < wait
                and (not step or self.waits[step - 1] < commit),
                "out-of-order stage",
            )
        multiplicity = Counter(self.static)
        for pc, kind in enumerate(p.entries):
            if kind in ("Fill", "Commit", "Copy"):
                want = 1 if pc < p.begin else 7 if path.prefetched else 8
                need(multiplicity[pc] == want, "lost prefetch path")
        need(
            self.stream.count("Copy") == 32 and self.stream.count("Fill") == 16,
            "wrong J16 payload",
        )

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
                t[0] in ("P0", "P1", "P2", "P3", "P4", "P5", "P6")
                and t[1] == "PT"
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

    def address(self, name, i):
        if name != "[R33+-0x440]":
            return super().address(name, i)
        values = self.integer("R33", i)
        need(
            self.stream[i] == "Fill"
            and len(values) == 256
            and min(values) >= 1088
            and max(values[:144]) - 1088 + 16 <= self.path.allocation,
            "right copy out of range",
        )
        return tuple(v - 1088 for v in values)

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
            and len(owners) == 8 * 44 + len(repeated)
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

    def cross_check(self, terms, trace):
        records = []
        routes, reads = terms[1], terms[3]
        for step, (start, end) in enumerate(self.regions):
            j = 0
            for i in range(start, end):
                if self.stream[i] not in witness.KEYS:
                    continue
                if self.stream[i] == "Shuffle":
                    data = routes[i]
                else:
                    site, data, _ = reads[step][j]
                    need(site == self.static[i], "moved load")
                    j += 1
                records.append(witness.ROW.pack(self.static[i], step + 1, *data))
            need(j == len(reads[step]), "unclaimed loads")
        need(
            witness.SIZE.pack(len(records)) + b"".join(records) == trace,
            "machine and static lanes differ",
        )
