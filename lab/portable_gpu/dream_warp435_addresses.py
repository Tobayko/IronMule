"""Static address, def-use and copy audit for warp-local Q4 transports."""

from . import dream_matrix416_addresses as memory
from .dream_match import need

m = memory.m
INDEX = "SHFL.IDX"
T = memory.LANES


def unpack(ins):
    p, op, arg = ins
    need(
        not p
        and op == INDEX
        and len(arg) == 5
        and arg[0] == "PT"
        and arg[4] == "0x1f"
        and all(m.REG.fullmatch(x) for x in arg[1:3]),
        "invalid warp transfer",
    )
    return arg[1:4]


def boundaries(code):
    """Allow arithmetic to outlive the last shared read. No memory past retirement."""
    body = m.body(code)
    last = next(i for i, (_, op, _) in enumerate(code) if op == "CALL.REL.NOINC") + 1
    start = last + 1 - len(body)
    bars = [i for i in range(start, last) if code[i][1] == m.BAR]
    need(
        len(bars) == 2 and all(code[i] == ("", m.BAR, ["0x0"]) for i in bars),
        "barrier phases",
    )
    begin, end = bars
    need(
        begin > start
        and end <= last - 2
        and not any(
            pred or op not in (m.HALF, m.FUSED, "IMAD.X", "IADD3")
            for pred, op, _ in code[end + 1 : last - 1]
        ),
        "shared or conditional step after retirement",
    )
    need(
        not any(
            op in ("LDS", "LDS.64", "LDS.128", m.LD) and p != "@!PT"
            for p, op, _ in code[start:begin]
        ),
        "read before visibility",
    )
    return start, begin, end, last


class Addresses(memory.Slice):
    """Include the second (GPR) destination of a shuffle in reaching definitions."""

    def __init__(self, body):
        self.code = body
        self.start, self.first, self.retired, self.last = boundaries(body)
        self.writes = {}
        self.cache = {}
        self.live = set()
        for i, (pred, op, args) in enumerate(body[: self.last]):
            if m.REG.fullmatch(args[0]) and pred != "@!PT":
                reg = m.reg(args[0])
                for offset in range(memory.width(op)):
                    self.writes.setdefault(reg + offset, []).append(i)
        self.sites = []
        for i, (pred, op, args) in enumerate(body[: self.last]):
            if not op.startswith("SHFL"):
                continue
            dest, _, _ = unpack(body[i])
            need(self.first < i < self.last - 2, "shuffle outside reduction")
            locations = self.writes.setdefault(m.reg(dest), [])
            locations.append(i)
            locations.sort()
            self.sites.append(i)

    def evaluate(self, i, op, terms):
        if op == "LOP3.LUT":
            need(
                len(terms) == 5 and terms[-1] == "!PT" and terms[3].startswith("0x"),
                "unknown lookup",
            )
            values = [self.integer(s, i) for s in terms[:3]]
            lut = int(terms[3], 16)
            need(0 <= lut < 256, "invalid lookup")
            return 0, tuple(_table(*t, lut) for t in zip(*values, strict=True))
        if op == "LEA" and len(terms) == 3:
            need(terms[2].startswith("0x") and int(terms[2], 16) < 32, "unknown shift")
            x = self.integer(terms[0], i)
            scale, vals = self.value(terms[1], i)
            return scale, tuple(
                ((a << int(terms[2], 16)) + b) & memory.MASK
                for a, b in zip(x, vals, strict=True)
            )
        return super().evaluate(i, op, terms)


def _table(a, b, c, lut):
    # NVIDIA truth-table bits are ordered by 4*a+2*b+c.
    value = a & 0
    for bit in range(8):
        if lut & (1 << bit):
            value |= (
                (a if bit & 4 else ~a) & (b if bit & 2 else ~b) & (c if bit & 1 else ~c)
            )
    return value & memory.MASK


def index_cost(body):
    view = Addresses(body)
    routes = {i: view.integer(unpack(body[i])[2], i) for i in view.sites}
    used = [i for i in view.live if body[i][1] != "S2R"]
    need(
        len(used) == len(set(used)) and all(i < view.last for i in used),
        "invalid index slice",
    )
    return routes, {
        "prologue": sum(i < view.start for i in used),
        "inside": sum(i >= view.start for i in used),
        "distinct": len(used),
    }


def _block(c):
    need(
        c["x"] is True
        and c["y"] is False
        and c["row"] == 52
        and c["y_words"] == 576
        and c["shared_bytes"] == 28960
        and type(c["rhs"]) is bool,
        "wrong block",
    )


def copies(view, c):
    """Four X copies plus one masked Y copy. No shared coefficients."""
    _block(c)
    memory.branches(view, c)
    tags = {}
    seen = set()
    expected = {
        tuple(4 * (584 + 52 * (t // 8 + 32 * j) + 4 * (t % 8)) for t in T): ("Q", j)
        for j in range(4)
    }
    y = tuple(32 + 16 * i for i in range(144))
    commits = []
    for i in range(view.start, view.first):
        pred, op, args = view.code[i]
        need(not op.startswith("STS"), "local coefficient store")
        if op == "LDGDEPBAR":
            need(not pred, "conditional commit")
            commits.append(i)
        if op != m.COPY:
            continue
        pos = view.address(args[0], i)
        if pred:
            need(
                pred == "@!P0"
                and len(args) == 3
                and args[2] == "!P1"
                and pos[:144] == y,
                "bad masked copy",
            )
            memory.masks(view, c, i)
            role = ("Y", 0)
            pos = y
        else:
            need(pos in expected and len(args) == 2, "bad Q copy")
            role = expected.pop(pos)
        need(
            role not in tags.values()
            and all(32 <= x <= 28944 and x % 16 == 0 for x in pos),
            "duplicate or invalid copy",
        )
        tags[i] = role
        seen.update(pos)
    need(
        len(tags) == 5
        and not expected
        and len(seen) == 1168
        and len(commits) == 1
        and max(tags) < commits[0]
        and view.code[view.first - 1] == ("", "DEPBAR.LE", ["SB0", "0x0"]),
        "copy count or fence",
    )
    return tags


def reads(view, c):
    """All non-scale readers must be exactly the predecessor's multiset."""
    _block(c)
    expected = {k: v for k, v in memory.readers(c).items() if v[0] != "dm"}
    result = {}
    for i in range(view.first + 1, view.last - 2):
        pred, op, args = view.code[i]
        if op not in (m.LD, "LDS", "LDS.64", "LDS.128"):
            continue
        size = memory.width(op)
        pos = view.address(args[1], i)
        need(not pred and all(k % (4 * size) == 0 for k in pos), "misaligned operand")
        if op == m.LD:
            need(
                pos in expected and expected[pos][0] in ("A", "B"),
                "unresolved matrix read",
            )
            result[i] = expected.pop(pos)
        else:
            for j in range(size):
                word = tuple(k + 4 * j for k in pos)
                need(
                    word in expected and expected[word][0] in ("right", "ds"),
                    "unresolved scalar read",
                )
                result[i, j] = expected.pop(word)
    need(not expected, "missing reads")
    return result
