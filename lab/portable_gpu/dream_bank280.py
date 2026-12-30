"""Audit the instruction stream of one frozen sm_86 K loop.

The disassembler receives just the extracted .text bytes. Reassemble the
encodings in order before interpreting any mnemonic. This narrow ledger
tracks the reduction dependencies, not addresses, ISA timing or execution.
"""

import re
from collections import Counter
from struct import pack

from ironmule._experience_store import sha

from .dream_match import need

HEAD = '\t.headerflags\t@"EF_CUDA_64BIT_ADDRESS EF_CUDA_SM86 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM86)"'
ROW = re.compile(r" +/\*([0-9a-f]{4})\*/ +([^;]+); +/\* 0x([0-9a-f]{16}) \*/")
NEXT = re.compile(r" +/\* 0x([0-9a-f]{16}) \*/")
REG = re.compile(r"R([0-9]{1,3})")
BAR = "BAR.SYNC.DEFER_BLOCKING"
MMA = "IMMA.16832.S8.S8"
LD = "LDSM.16.M88.4"
HALF = "HADD2.F32"
SCALE = "FMUL.FTZ"
FUSED = "FFMA.FTZ"
CAST = "I2FP.F32.S32"
COPY = "LDGSTS.E.BYPASS.128"
PRODUCERS = {
    "I2F",
    "IADD3",
    "LEA",
    "IMAD",
    "PRMT",
    "HMUL2",
    "SHF",
    "LOP3",
    "LDG",
    "SEL",
}


def parse(raw, machine):
    need(type(raw) is bytes and 0 < len(raw) <= 256 << 10, "bad disassembly")
    lines = raw.decode("ascii").splitlines()
    need(
        lines[0] == HEAD
        and len(lines) == 1 + machine["bytes"] // 8
        and machine["bytes"] % 16 == 0,
        "wrong instruction span",
    )
    text = bytearray()
    code = []
    for a, b in zip(lines[1::2], lines[2::2], strict=True):
        match = ROW.fullmatch(a)
        upper = NEXT.fullmatch(b)
        need(match and upper and int(match[1], 16) == len(text), "skipped instruction")
        text += pack("<QQ", int(match[3], 16), int(upper[1], 16))
        words = match[2].strip().split()
        pred = words.pop(0) if words[0].startswith("@") else ""
        op = words.pop(0)
        code.append((pred, op, " ".join(words).replace(".reuse", "").split(", ")))
    need(sha(bytes(text)) == machine["code"], "instruction bytes differ")
    return code


def reg(s):
    m = REG.fullmatch(s)
    need(m and int(m[1]) < 255, "not a general register")
    return int(m[1])


def track(loop):
    # A value is a symbolic provenance tuple. Each new destination kills
    # every old value under its register, including vector loads.
    state = {}
    groups = 0
    roots = set()
    pairs = {}
    loads = [i for i, (_, op, _) in enumerate(loop) if op == LD]
    packed = len(loads) == 4
    columns = set()

    def read(s):
        idx = reg(s)
        return state.get(idx, ("acc", idx, ()))

    for step, (pred, op, args) in enumerate(loop):
        if pred == "@!PT":
            need(op == "LDS" and args == ["RZ", "[RZ]"], "unexpected dead access")
            continue
        if op.split(".")[0] in (
            "BAR",
            "STS",
            "LDGSTS",
            "LDGDEPBAR",
            "DEPBAR",
            "ISETP",
            "BRA",
            "CALL",
        ):
            continue
        if op == "LOP3.LUT" and re.fullmatch(r"P[0-6]", args[0]):
            need(args[1] == "RZ" and not pred, "unexpected predicate destination")
            continue
        dest = reg(args[0])
        if packed and step > loads[0] and op == "SHF.R.U32.HI":
            v = read(args[3])
            need(args[1:3] == ["RZ", "0x4"] and v[0] == "matrix", "wrong high half")
            values = [("shifted", *v[1:])]
        elif packed and step > loads[0] and op == "LOP3.LUT":
            v = read(args[1])
            need(
                args[2:] == ["0xf0f0f0f", "RZ", "0xc0", "!PT"]
                and v[0] in ("matrix", "shifted"),
                "wrong nibble",
            )
            values = [("nibble", int(v[0] == "shifted"), *v[1:])]
        elif op.split(".")[0] in PRODUCERS:
            values = [("other", step)] * (2 if op.startswith("IMAD.WIDE") else 1)
        elif op in ("LDS", "LDS.64", "LDS.128", LD):
            n = {"LDS": 1, "LDS.64": 2, "LDS.128": 4, LD: 4}[op]
            values = [("shared" if op != LD else "matrix", step, i) for i in range(n)]
        elif op == MMA:
            need(
                args[3:] == ["RZ"]
                and args[1].endswith(".ROW")
                and args[2].endswith(".COL"),
                "not signed zero-base MMA",
            )
            a, b = reg(args[1][:-4]), reg(args[2][:-4])
            need(groups < 8, "too many groups")
            for i in range(4):
                want = (
                    ("nibble", groups % 2, loads[groups // 2], i)
                    if packed
                    else ("matrix", loads[groups], i)
                )
                need(state.get(a + i) == want, "unexpected X fragment")
            for i in range(2):
                col = state.get(b + i)
                need(
                    col and col[0] == "shared" and col not in columns,
                    "unexpected Y fragment",
                )
                columns.add(col)
            values = [("dot", groups, i) for i in range(4)]
            groups += 1
        elif op == CAST:
            v = read(args[1])
            need(v[0] == "dot", "unbound conversion")
            values = [("float", *v[1:])]
        elif op == HALF:
            word, kind = args[2].split(".")
            v = read(word)
            need(
                args[1] == "-RZ" and v[0] == "shared" and kind in ("H0_H0", "H1_H1"),
                "half origin",
            )
            values = [(kind, v[1:])]
        elif op == SCALE:
            a, b = map(read, args[1:])
            need(a[0] == b[0] == "H0_H0" and a != b, "different scale operands")
            values = [("scale", frozenset((a[1], b[1])))]
        elif op == FUSED:
            a, b, acc = map(read, args[1:])
            if a[0] == b[0] == "H1_H1":
                need(
                    acc[0] == "partial" and frozenset((a[1], b[1])) == acc[3],
                    "unmatched bias",
                )
                values = [("acc", acc[1], acc[2])]
            else:
                if a[0] == "float":
                    a, b = b, a
                need(
                    (a[0], b[0], acc[0]) == ("scale", "float", "acc"),
                    "invalid fused term",
                )
                roots.add(acc[1])
                terms = acc[2] + (b[1:],)
                need(b[1:] not in pairs, "repeated product")
                pairs[b[1:]] = a[1]
                values = [("partial", acc[1], terms, a[1])]
        else:
            raise ValueError("unrecognized K operation")
        if pred:
            need(values[0][0] == "other", "conditional arithmetic")
        for i, v in enumerate(values):
            state[dest + i] = v
    need(groups == 8 and len(roots) == 4 and len(pairs) == 32, "incomplete reduction")
    orders = {}
    for root in roots:
        value = state[root]
        need(
            value[:2] == ("acc", root) and len(value[2]) == 8,
            "broken loop-carried register",
        )
        col = value[2][0][1]
        need(all(idx == col for _, idx in value[2]), "mixed MMA coordinates")
        orders[col] = [g for g, _ in value[2]]
    need(
        set(orders) == set(range(4))
        and all(g == orders[0] for g in orders.values())
        and sorted(orders[0]) == list(range(8)),
        "inconsistent reduction orders",
    )
    for g in range(8):
        aa, ab, ba, bb = [pairs[g, i] for i in range(4)]
        need(
            len(aa | ab | ba | bb) == 4
            and len(aa & ab) == len(aa & ba) == len(bb & ab) == len(bb & ba) == 1
            and not aa & bb
            and not ab & ba,
            "coefficient tile not 2x2",
        )
    need(orders[0] == list(range(8)), "unexpected group order")
    return orders[0]


def body(code):
    calls = [i for i, (_, op, _) in enumerate(code) if op == "CALL.REL.NOINC"]
    need(len(calls) == 1, "unrecognized K exit")
    end = calls[0] + 1
    pred, _, dest = code[end - 1]
    need(
        pred and int(dest[0], 16) == 16 * (end + 1) and code[end][:2] == ("", "BRA"),
        "not a loop latch",
    )
    start = int(code[end][2][0], 16)
    need(0 < start < 16 * end and start % 16 == 0, "wrong branch")
    loop = code[start // 16 : end + 1]
    need(
        all(
            op.split(".")[0] not in ("BRA", "EXIT", "RET", "CALL", "STL", "LDL", "ATOM")
            for _, op, _ in loop[:-2]
        ),
        "nonlinear K loop",
    )
    return loop


def summary(raw, machine, arm):
    code = parse(raw, machine)
    loop = body(code)
    ops = [o for _, o, _ in loop]
    counts = Counter(ops)
    barriers = [i for i, o in enumerate(ops) if o == BAR]
    original = arm == "routed"
    packed = arm not in ("routed", "expanded")
    need(
        len(barriers) == (4 if original else 2)
        and counts[MMA] == 8
        and counts[HALF] == counts[FUSED] == 64
        and counts[SCALE] == counts[CAST] == 32
        and counts[LD] == (4 if packed else 8),
        "unrecognized physical arithmetic",
    )
    if not original:
        copies = [i for i, o in enumerate(ops) if o == COPY]
        need(
            len(copies) == (5 if packed else 1)
            and counts["LDGDEPBAR"] == counts["DEPBAR.LE"] == 1
            and copies[-1]
            < ops.index("LDGDEPBAR")
            < ops.index("DEPBAR.LE")
            < barriers[0]
            < ops.index(LD)
            and loop[ops.index("DEPBAR.LE")][2] == ["SB0", "0x0"]
            and max(
                i
                for i, o in enumerate(ops)
                if o.startswith("LDS") and loop[i][0] != "@!PT"
            )
            < barriers[-1],
            "missing acquire/release or wrong asynchronous copy",
        )
    need(
        not any(
            o.startswith(("LDL", "STL", "ATOM", "RED", "TRAP")) for _, o, _ in code
        ),
        "private access or unsafe operation",
    )
    return {
        "text": machine["code"],
        "registers": machine["registers"],
        "loop_sites": len(loop),
        "loop_permanent_false": sum(p == "@!PT" for p, _, _ in loop),
        "barriers": len(barriers),
        "matrix_loads": counts[LD],
        "conversions": counts[HALF],
        "dot_order": track(loop),
        "mnemonics": dict(counts),
    }
