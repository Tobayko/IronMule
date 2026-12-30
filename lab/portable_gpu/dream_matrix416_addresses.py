"""Read the integer address slice of a frozen SM86 K loop.

Only general register operations on paths to explicitly checked shared
addresses are evaluated. Track the unknown generic shared base as an
affine symbol. Never guess its numerical value or a dynamic kernel input.
"""

import re

from . import dream_bank280 as m
from .dream_match import need

LANES = tuple(range(256))
FIRST = tuple(i % 32 for i in LANES)
WARP = tuple(i // 32 for i in LANES)
ZERO = (0,) * 256
MASK = (1 << 32) - 1
MEM = re.compile(r"\[(R[0-9]{1,3})(?:\.X([248]))?(?:\+(0x[0-9a-f]+))?\]")


def signed(v):
    return v if v < (1 << 31) else v - (1 << 32)


def width(op):
    if op in (m.LD, m.MMA, "LDS.128", "LDG.E.128"):
        return 4
    if op.startswith("IMAD.WIDE") or op in ("LDS.64", "CS2R", "LDG.E.64"):
        return 2
    return 1


def boundaries(code):
    """Separate the instrumented K region from the outer activation and tail."""
    exits = [i for i, (_, op, _) in enumerate(code) if op == "CALL.REL.NOINC"]
    need(len(exits) == 1, "unknown K exit")
    last = exits[0] + 1
    need(
        last + 1 < len(code)
        and code[last][:2] == ("", "BRA")
        and code[last - 1][0]
        and int(code[last - 1][2][0], 16) == 16 * (last + 1),
        "different latch",
    )
    target = int(code[last][2][0], 16)
    need(0 < target < 16 * last and target % 16 == 0, "unaligned K head")
    start = target // 16
    bars = [i for i in range(start, last) if code[i][1] == m.BAR]
    need(
        len(bars) == 2
        and bars[1] == last - 2
        and all(code[i] == ("", m.BAR, ["0x0"]) for i in bars),
        "barrier phases",
    )
    return start, bars[0], last


class Slice:
    def __init__(self, code):
        self.code = code
        self.start, self.first, self.last = boundaries(code)
        self.writes = {}
        self.cache = {}
        self.live = set()
        for i, (pred, op, args) in enumerate(code[: self.last]):
            # Only actual general register destinations. No active path may
            # depend on an unconditional-looking single-path definition.
            if m.REG.fullmatch(args[0]) and pred != "@!PT":
                reg = m.reg(args[0])
                for offset in range(width(op)):
                    self.writes.setdefault(reg + offset, []).append(i)

    def defining(self, name, at):
        reg = m.reg(name)
        writes = self.writes.get(reg, [])
        before = next((k for k in reversed(writes) if k < at), None)
        need(before is not None, "undefined address register")
        if at >= self.start and before < self.start:
            need(writes[-1] < self.start, "address changes across K")
        return before

    def value(self, name, at):
        if name.startswith("-"):
            scale, vals = self.value(name[1:], at)
            return -scale, tuple((-v) & MASK for v in vals)
        if name == "RZ":
            return 0, ZERO
        if name == "c[0x0][0x18]":
            return 1, ZERO
        if re.fullmatch("0x[0-9a-f]{1,8}", name):
            return 0, (int(name, 16),) * 256
        idx = self.defining(name, at)
        pred, op, args = self.code[idx]
        need(not pred and args[0] == name and width(op) == 1, "conditional address")
        if idx not in self.cache:
            self.live.add(idx)
            self.cache[idx] = self.evaluate(idx, op, args[1:])
        return self.cache[idx]

    def evaluate(self, i, op, terms):
        if op == "S2R":
            need(terms in (["SR_TID.X"], ["SR_TID.Y"]), "foreign dimension")
            return 0, FIRST if terms == ["SR_TID.X"] else WARP
        if op == "IADD3" and len(terms) == 4:
            need(re.fullmatch("P[0-6]", terms[0]), "unknown carry")
            terms = terms[1:]
        if op == "LOP3.LUT":
            need(
                len(terms) == 5 and terms[2:] == ["RZ", "0xc0", "!PT"],
                "unsupported address mask",
            )
            terms = terms[:2]
        pairs = [self.value(t, i) for t in terms]
        coef = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        scale = 0
        if op == "IADD3":
            need(len(terms) == 3, "unknown add")
            scale = sum(coef)
            result = map(sum, zip(*values, strict=True))
        elif op in ("IMAD", "IMAD.MOV.U32", "IMAD.SHL.U32", "IMAD.IADD"):
            need(len(terms) == 3 and coef[:2] == [0, 0], "nonaffine multiply")
            scale = coef[2]
            result = (a * b + c for a, b, c in zip(*values, strict=True))
        else:
            need(not any(coef), "nonaffine address")
            if op == "LOP3.LUT":
                result = (a & b for a, b in zip(*values, strict=True))
            elif op == "IMAD.HI":
                need(
                    len(terms) == 3 and terms[2] == "RZ", "unknown signed high multiply"
                )
                result = (
                    (signed(x) * signed(y)) >> 32
                    for x, y, _ in zip(*values, strict=True)
                )
            elif op == "LEA.HI.SX32":
                need(len(values) == 3 and max(values[2]) < 32, "bad signed shift")
                result = (
                    (signed(a) >> (32 - k)) + b for a, b, k in zip(*values, strict=True)
                )
            elif op == "LEA":
                need(len(values) == 3 and max(values[2]) < 32, "excessive shift")
                result = ((a << k) + b for a, b, k in zip(*values, strict=True))
            elif op == "LEA.HI":
                need(
                    len(terms) == 4 and terms[2] == "RZ" and max(values[3]) < 32,
                    "unknown high add",
                )
                result = (
                    (a >> (32 - k)) + b for a, b, _, k in zip(*values, strict=True)
                )
            elif op in ("SHF.R.S32.HI", "SHF.R.U32.HI"):
                need(
                    len(values) == 3 and terms[0] == "RZ" and max(values[1]) < 32,
                    "unknown low word",
                )
                sign = op == "SHF.R.S32.HI"
                result = (
                    (signed(a) if sign else a) >> k
                    for _, k, a in zip(*values, strict=True)
                )
            else:
                raise ValueError(f"unverified address operation {op} at {i}")
        return scale, tuple(v & MASK for v in result)

    def address(self, name, i):
        match = MEM.fullmatch(name)
        need(match, "indirect shared address")
        factor, src = self.value(match[1], i)
        need(factor == 0, "generic base did not cancel")
        scale = int(match[2] or "1")
        delta = int(match[3] or "0", 16)
        return tuple(v * scale + delta for v in src)

    def integer(self, name, i):
        factor, src = self.value(name, i)
        need(not factor, "address base in index")
        return src


def readers(c):
    """Independent byte addresses at all 256 threads for each logical word."""
    kw = 2 if c["x"] else 1
    stride = 52 if c["x"] else 44
    left = 8 + 576 + 128 * int(c["y"])
    need((left - 8, stride) == (c["y_words"], c["row"]), "layout changed")
    result = {}

    def add(addresses, role):
        key = tuple(4 * v for v in addresses)
        need(
            key not in result and len(key) == 256 and max(key) < c["shared_bytes"],
            "aliased readers",
        )
        result[key] = role

    for p in range(4):
        add(
            (
                left + (16 * (t // 32) + t % 16) * stride + 8 * p + 4 * ((t % 32) // 16)
                for t in LANES
            ),
            ("A", p),
        )
        if c["rhs"]:
            add(
                (
                    8
                    + 288 * (p // 2)
                    + 36 * (t % 8)
                    + 4
                    + 16 * (p % 2)
                    + 4 * ((t % 32) // 8)
                    for t in LANES
                ),
                ("B", p),
            )
    for g in range(8):
        for j in range(2):
            if not c["rhs"]:
                add(
                    (
                        8
                        + 288 * (g // 4)
                        + 36 * ((t % 32) // 4)
                        + 4
                        + 8 * (g % 4)
                        + 4 * j
                        + t % 4
                        for t in LANES
                    ),
                    ("right", g, j),
                )
            for k in range(kw):
                add(
                    (
                        left
                        + stride * (16 * (t // 32) + (t % 32) // 4 + 8 * j)
                        + 32
                        + kw * g
                        + k
                        for t in LANES
                    ),
                    ("dm", g, j, k if c["x"] else -1),
                )
            if c["y"]:
                for k in range(2):
                    add(
                        (
                            8
                            + 576
                            + 8 * (8 * (g // 4) + 2 * (t % 4) + j)
                            + 2 * (g % 4)
                            + k
                            for t in LANES
                        ),
                        ("ds", g, j, k),
                    )
            else:
                add(
                    (
                        8 + 288 * (g // 4) + 36 * (2 * (t % 4) + j) + g % 4
                        for t in LANES
                    ),
                    ("ds", g, j, -1),
                )
    return result


def shared_reads(view, c):
    expected = readers(c)
    labels = {}
    for i in range(view.first + 1, view.last - 2):
        pred, op, args = view.code[i]
        if op not in (m.LD, "LDS", "LDS.64", "LDS.128"):
            continue
        need(not pred, "conditional operand")
        at = view.address(args[1], i)
        size = width(op)
        need(all(p % (4 * size) == 0 for p in at), "misalignment")
        if op == m.LD:
            need(at in expected and expected[at][0] in ("A", "B"), "matrix index")
            labels[i] = expected.pop(at)
        else:
            for j in range(size):
                pos = tuple(x + 4 * j for x in at)
                need(
                    pos in expected and expected[pos][0] in ("dm", "ds", "right"),
                    "scalar index",
                )
                labels[i, j] = expected.pop(pos)
    need(not expected, "unread operand")
    return labels


def extent(view):
    """Recognize the two descriptor fields that define the runtime width.

    Only the address difference and the guard are checked. Actual descriptor
    provenance and the contents of global memory remain device obligations.
    """
    code = view.code
    a, b = code[5], code[6]
    need(
        a[:2] == b[:2] == ("", "LDG.E.CONSTANT")
        and a[2][1].endswith(".64+0x8]")
        and b[2][1] == a[2][1].replace("0x8]", "0x4]"),
        "wrong tile descriptor",
    )
    hi, lo = a[2][0], b[2][0]
    need(
        code[7] == ("", "ISETP.NE.AND", ["P0", "PT", hi, lo, "PT"])
        and code[8] == ("@!P0", "EXIT", [""])
        and code[10] == ("", "IMAD.IADD", [hi, hi, "0x1", "-" + lo]),
        "missing null tile skip",
    )
    need(
        view.defining(hi, 10) == 5 and view.defining(lo, 10) == 6,
        "different descriptor span",
    )
    return hi


def _predicate(view, at, flag):
    for i in range(at - 1, -1, -1):
        pred, op, args = view.code[i]
        if flag in args:
            need(
                not pred
                and args[0] == flag
                and args[1] == "PT"
                and args[-1] == "PT"
                and len(args) == 5
                and op in ("ISETP.GT.AND", "ISETP.GE.AND"),
                "unrecognized predicate",
            )
            if i < view.start:
                need(
                    not any(flag in t[2] for t in view.code[view.start : view.last]),
                    "loop-carried predicate",
                )
            return i, op, args[2], args[3]
    raise ValueError("unbound predicate")


def _limit(view, i, limit):
    k, op, reg, n = _predicate(view, i, "P0")
    need(
        op == "ISETP.GT.AND"
        and int(n, 16) == limit - 1
        and view.integer(reg, k) == LANES,
        "wrong active threads",
    )


def masks(view, c, i):
    cols = extent(view)
    _limit(view, i, 128 if c["y"] else 144)
    n, op, reg, stop = _predicate(view, i, "P1")
    need(op == "ISETP.GE.AND", "wrong fill predicate")
    index = view.integer(reg, n)
    if c["y"]:
        need(
            index[:128] == tuple((t // 8) % 8 for t in range(128)),
            "wrong quantized destination",
        )
    else:
        need(
            index[:144] == tuple(t % 72 for t in range(144)),
            "wrong interleaved destination",
        )
        n = view.defining(stop, n)
        need(
            view.code[n] == ("", "IMAD", [stop, cols, "0x9", "RZ"]), "wrong layer bound"
        )
    need(view.defining(cols, n) == 10, "changed live width")


def branches(view, c):
    """Check only the observed producer fork. Do not waive the straight-loop test."""
    start = view.start
    code = view.code
    forks = [
        i for i in range(start, view.last) if code[i][1] in ("BRA", "BSSY", "BSYNC")
    ]
    if not c["y"]:
        need(
            not forks and m.body(code) == code[start : view.last + 1],
            "unrecognized control",
        )
        return
    need(
        forks == [start + n for n in (1, 24, 26, 29, 35, 46)]
        and start + 46 < view.first,
        "unexpected producer branch",
    )
    for barrier, begin, jump, end in (("B0", 1, 24, 46), ("B1", 26, 29, 35)):
        need(
            code[start + begin] == ("", "BSSY", [barrier, hex(16 * (start + end + 1))])
            and code[start + jump] == ("@P0", "BRA", [hex(16 * (start + end))])
            and code[start + end] == ("", "BSYNC", [barrier]),
            "nonlocal producer",
        )
    _limit(view, start + 24, 16)
    n, op, j, bound = _predicate(view, start + 29, "P0")
    need(
        op == "ISETP.GE.AND"
        and view.integer(j, n)[:16] == tuple(t % 8 for t in range(16))
        and bound == extent(view)
        and view.defining(bound, n) == 10,
        "incorrect Y header mask",
    )
    dest = code[start + 34]
    need(dest[:2] == ("", "LDG.E.128"), "no header load")
    base = m.reg(dest[2][0])
    for idx in range(2):
        need(
            code[start + 27 + idx] == ("", "CS2R", [f"R{base + 2 * idx}", "SRZ"]),
            "masked header not zero",
        )
    conversions = {}
    writes = []
    for i in range(start + 36, start + 46):
        pred, op, args = code[i]
        need(not pred, "conditional scale path")
        if op == m.HALF:
            origin, mode = args[2].split(".")
            need(
                args[1] == "-RZ"
                and mode in ("H0_H0", "H1_H1")
                and base <= m.reg(origin) < base + 4,
                "invalid Y expansion",
            )
            source = m.reg(origin)
            need(view.defining(origin, i) == start + 34, "overwritten Y input")
            conversions[m.reg(args[0])] = 2 * (source - base) + int(mode == "H1_H1")
        else:
            need(op == "STS.128", "unexpected header statement")
            pos = view.address(args[0], i)[0]
            need(pos in (2336, 2352), "misplaced header write")
            offset = (pos - 2336) // 4
            need(
                [conversions.get(m.reg(args[1]) + x) for x in range(4)]
                == list(range(offset, offset + 4)),
                "swapped activation pair",
            )
            writes.append(pos)
    need(sorted(writes) == [2336, 2352], "missing Y pair")


def shared_writes(view, c):
    """Match the producer offsets, including every zero-filled Y slot."""
    branches(view, c)
    tags = {}
    expected = {}
    left = 8 + c["y_words"]
    stride = c["row"]
    for step in range(4):
        expected[
            tuple(
                4 * (left + stride * (t // 8 + 32 * step) + 4 * (t % 8)) for t in LANES
            )
        ] = ("Q", step)
    width = 1 + int(c["x"])
    writers = c.get("row_order", list(range(16)))
    need(
        type(writers) is list
        and len(writers) == 16
        and all(type(x) is int for x in writers)
        and sorted(writers) == list(range(16)),
        "invalid producer order",
    )
    for step in range(width):
        expected[
            tuple(
                4
                * (
                    left
                    + stride * (16 * (t // 32) + writers[(t % 32) // 2])
                    + 32
                    + width * 4 * (t % 2)
                    + 4 * step
                )
                for t in LANES
            )
        ] = ("D", step)
    ydst = (
        tuple(4 * (8 + 36 * (t // 8) + 4 + 4 * (t % 8)) for t in range(128))
        if c["y"]
        else tuple(4 * (8 + 4 * t) for t in range(144))
    )
    sites = []
    for i in range(view.start, view.first):
        pred, op, args = view.code[i]
        if op not in ("STS.128", m.COPY):
            continue
        target = view.address(args[0], i)
        if pred:
            need(
                pred == "@!P0"
                and op == m.COPY
                and args[-1] == "!P1"
                and target[: len(ydst)] == ydst,
                "unexpected asynchronous mask",
            )
            masks(view, c, i)
            target = ydst
            tag = ("Y", 0)
        elif c["y"] and view.start + 35 < i < view.start + 46:
            need(op == "STS.128", "unexpected header store")
            target = target[:16]
            tag = ("H", (target[0] - 2336) // 16)
            need(
                target == tuple(2336 + 32 * t + 16 * tag[1] for t in range(16)),
                "wrong header destination",
            )
        else:
            need(target in expected, "wrong X store")
            tag = expected.pop(target)
            need(op == (m.COPY if tag[0] == "Q" else "STS.128"), "incorrect X producer")
        need(
            tag not in tags.values()
            and all(v % 16 == 0 and 32 <= v <= c["shared_bytes"] - 16 for v in target),
            "reused or unaligned producer",
        )
        tags[i] = tag
        sites.extend(target)
    count = 128 * (10 + 2 * int(c["x"])) + 144 + 16 * int(c["y"])
    need(
        not expected and len(set(sites)) == len(sites) == count,
        "incomplete shared writes",
    )
    commits = [
        i for i in range(view.start, view.first) if view.code[i][1] == "LDGDEPBAR"
    ]
    need(
        len(commits) == 1
        and max(i for i, t in tags.items() if t[0] in ("Y", "Q")) < commits[0]
        and view.code[view.first - 1] == ("", "DEPBAR.LE", ["SB0", "0x0"]),
        "copy not fenced",
    )
    return tags


def transactions(offsets, words):
    """Model a 128-byte wave over 32 four-byte banks. Collapse exact broadcasts.

    This counts structural address collisions under the stated partition.
    It cannot measure hardware wavefronts, latency or global sector hits.
    """
    need(words in (1, 2, 4) and len(offsets) % (32 // words) == 0, "wave shape")
    result = {"waves": 0, "word_addresses": 0, "extra_bank_rounds": 0, "peak": 0}
    size = 32 // words
    for i in range(0, len(offsets), size):
        group = offsets[i : i + size]
        need(all(p % (words * 4) == 0 for p in group), "unaligned wave")
        touched = {p // 4 + k for p in group for k in range(words)}
        banks = [0] * 32
        for word in touched:
            banks[word % 32] += 1
        worst = max(banks)
        result["waves"] += 1
        result["word_addresses"] += len(touched)
        result["extra_bank_rounds"] += worst - 1
        result["peak"] = max(result["peak"], worst)
    return result


def density(view, labels, writes, c):
    groups = {}

    def add(key, at, words):
        workload = transactions(at, words)
        if key not in groups:
            groups[key] = workload
        else:
            for k, v in workload.items():
                groups[key][k] = (
                    max(groups[key][k], v) if k == "peak" else groups[key][k] + v
                )

    for i, (tag, _) in writes.items():
        placement = view.address(view.code[i][2][0], i)
        n = {"Y": 128 if c["y"] else 144, "H": 16}.get(tag, 256)
        add("write_" + tag, placement[:n], 4)
    for i in range(view.first + 1, view.last - 2):
        _, op, args = view.code[i]
        if op.startswith("LDS"):
            key = labels[i] if op == m.LD else labels[i, 0]
            cut = {"right": "B", "dm": "D", "ds": "H"}
            add("read_" + cut.get(key[0], key[0]), view.address(args[1], i), width(op))
    return groups
