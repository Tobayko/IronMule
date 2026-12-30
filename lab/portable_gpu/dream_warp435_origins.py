"""Track the exact signed, rounded Q4 coefficient in every carrier register."""

from . import dream_header294 as header
from . import dream_warp435_addresses as links
from .dream_match import need

m = links.m
memory = links.memory


def _selector(view):
    body = view.code
    first, last = view.start, view.last
    header.predicate(body[:first], body[first : last + 1], "wide")
    selects = [
        i
        for i in range(first, view.first)
        if body[i][1] == "ISETP.NE.AND" and body[i][2][0] == "P2"
    ]
    need(len(selects) == 2, "missing selector")
    k, reset = selects
    reg = body[k][2][2]
    need(
        body[k] == ("", "ISETP.NE.AND", ["P2", "PT", reg, "RZ", "PT"])
        and view.integer(reg, k) == tuple(t % 2 for t in links.T),
        "wrong coefficient lane",
    )
    uses = [i for i in range(k + 1, reset) if body[i][0] in ("@P2", "@!P2")]
    need(
        len(uses) == 9
        and all(body[i][1] in ("SHF.R.U32.HI", "LOP3.LUT") for i in uses)
        and all("P2" not in body[i][2] for i in range(k + 1, uses[-1] + 1)),
        "lost predicate",
    )
    need(
        body[reset][2][3] == "0x8"
        and body[last - 1][0] == "@!P2"
        and not any("P2" in body[i][2] for i in range(reset + 1, last - 1)),
        "wrong K depth",
    )
    return set(uses)


class Carriers:
    """A two-state register interpreter for the two possible header readers."""

    def __init__(self):
        self.live = ({}, {})
        self.count = 0
        self.definitions = set()
        self.stores = {}

    def discard(self, r, width):
        for row in self.live:
            for j in range(width):
                row.pop("R" + str(r + j), None)

    def convert(self, t):
        word, part = t[2].split(".")
        need(
            len(t) == 3 and part in ("H0_H0", "H1_H1") and t[1] == "-RZ",
            "different FP16 expansion",
        )
        phase = int(part == "H1_H1")
        for table in self.live:
            need(word in table and table[word][0] == "product", "unrounded expansion")
            table[t[0]] = ("expanded", phase, table[word][phase + 1])

    def has(self, word):
        return all(word in row for row in self.live)

    def words(self, word):
        return tuple(v.get(word) for v in self.live)

    def record(self, ins):
        p, op, args = ins
        need(
            op in ("LOP3.LUT", "SHF.R.U32.HI", "PRMT", "I2F.F16", "HMUL2")
            and m.REG.fullmatch(args[0])
            and p in ("", "@P2", "@!P2"),
            "unknown coefficient operation",
        )
        for parity, live in enumerate(self.live):
            if not p or (p == "@P2") == bool(parity):
                live[args[0]] = header._arithmetic(op, args, live, parity)

    def load(self, ins):
        p, op, t = ins
        need(
            not p
            and not self.count
            and op == "LDG.E.128"
            and len(t) == 2
            and header.ADDR.fullmatch(t[1]),
            "unknown global coefficient source",
        )
        first = m.reg(t[0])
        need(first % 4 == 0, "unaligned coefficient")
        self.count += 1
        for row in self.live:
            for j in range(4):
                row[f"R{first + j}"] = header._dm(j)

    def walk(self, view, *, shared=None):
        uses = _selector(view)
        for i in range(view.start, view.first):
            ins = view.code[i]
            p, op, args = ins
            if p == "@!PT":
                need(op == "LDS" and args == ["RZ", "[RZ]"], "dead load")
                continue
            if op in (m.COPY, "ISETP.NE.AND", "LDGDEPBAR", "DEPBAR.LE"):
                continue
            if op == "LDG.E.128":
                self.load(ins)
            elif op == "STS.128":
                need(
                    shared is not None and not p and shared[i][0] == "D",
                    "unplanned coefficient write",
                )
                r = m.reg(args[1])
                for j in range(4):
                    self.stores[4 * shared[i][1] + j] = self.words(f"R{r + j}")
                continue
            elif i in view.live or op.split(".")[0] in ("IADD3", "LEA", "IMAD"):
                # Volatile aliases cease to be usable, even when predicated.
                self.discard(m.reg(args[0]), memory.width(op))
                continue
            elif op == m.HALF:
                need(not p, "conditional expansion")
                self.convert(args)
            else:
                need((not p) or i in uses, "unknown coefficient selector")
                self.record(ins)
            self.definitions.add(i)
        need(
            self.count == 1 and uses <= self.definitions,
            "incomplete coefficient lineage",
        )

    def verify_shared(self, reference):
        """Independent check of two real controls before following the new transports."""
        need(set(self.stores) == set(range(8)), "wrong number of float halves")
        for parity, row in enumerate(reference):
            for j, pair in enumerate(row):
                for h, bits in enumerate(pair):
                    need(
                        self.stores[2 * j + h][parity] == ("expanded", h, bits),
                        "mismatched stored bits",
                    )


def _delayed_predicates(view):
    """Match the compiler's new predicated header, K latch and masked Y load."""
    code = view.code
    condition = [
        i
        for i in range(view.start, view.last)
        if code[i][1] == "LOP3.LUT" and code[i][2][0].startswith("P")
    ]
    endings = [i for i in range(view.start, view.last) if code[i][1] == "ISETP.NE.AND"]
    need(len(condition) == len(endings) == 1, "unknown producer predicate")
    at = condition[0]
    p, _, t = code[at]
    target = t[0]
    need(
        not p
        and target in ("P0", "P2")
        and len(t) == 7
        and t[1] == "RZ"
        and t[3:] == ["0x1", "RZ", "0xc0", "!PT"]
        and view.integer(t[2], at) == links.T,
        "wrong packed selector",
    )
    predicated = [
        (p, op) for p, op, _ in code[view.start : view.first] if p and p != "@!PT"
    ]
    need(
        predicated
        == [("@!P0", k) for k in ("IADD3", "LEA.HI.X.SX32", "LEA", "LEA.HI.X", m.COPY)],
        "unknown predicated transfer",
    )
    uses = [
        i
        for i in range(view.first + 1, view.last - 1)
        if code[i][0] and code[i][0] != "@!PT" and code[i][1] != m.COPY
    ]
    need(
        len(uses) == 9
        and view.start <= at < view.first < uses[0]
        and all(
            code[i][0] in ("@" + target, "@!" + target)
            and code[i][1] in ("SHF.R.U32.HI", "LOP3.LUT")
            for i in uses
        )
        and all(target not in code[i][2] for i in range(at + 1, uses[-1] + 1)),
        "changed half selection",
    )
    tail = endings[0]
    tag = code[tail][2]
    need(
        code[tail][:2] == ("", "ISETP.NE.AND")
        and len(tag) == 5
        and tag[:2] == ["P0", "PT"]
        and tag[3:] == ["0x8", "PT"]
        and code[view.last - 1][0] == "@!P0"
        and all("P0" not in code[i][2] for i in range(tail + 1, view.last - 1)),
        "wrong exit depth",
    )
    return at, tail, set(uses)


class Delayed(Carriers):
    """Keep live coefficient state while dot products occupy other registers."""

    def __init__(self, view):
        super().__init__()
        selector, self.exit, self.uses = _delayed_predicates(view)
        self.expansions = 0
        for i in range(view.start, view.first):
            p, op, t = view.code[i]
            if op == "LDG.E.128":
                self.load(view.code[i])
            elif i in (selector, self.exit) or op in (
                m.COPY,
                "LDGDEPBAR",
                "DEPBAR.LE",
                "ISETP.GT.AND",
            ):
                continue
            elif p == "@!PT":
                need(op == "LDS" and t == ["RZ", "[RZ]"], "unknown inert operation")
            else:
                need(
                    p in ("", "@!P0") and op.split(".")[0] in ("IMAD", "IADD3", "LEA"),
                    "unmodeled address",
                )
                self.discard(m.reg(t[0]), memory.width(op))
        need(self.count == 1, "missing header")

    def convert(self, args):
        super().convert(args)
        self.expansions += 1

    def execute(self, ins, i):
        p, op, t = ins
        if i in self.uses:
            self.record(("@!P2" if p.startswith("@!") else "@P2", op, t))
        elif op in ("HMUL2", "I2F.F16", "PRMT") or (
            op in ("LOP3.LUT", "SHF.R.U32.HI")
            and self.has(t[1] if op == "LOP3.LUT" else t[3])
        ):
            need(not p, "unexpected arithmetic guard")
            self.record(ins)
        else:
            return False
        self.definitions.add(i)
        return True
