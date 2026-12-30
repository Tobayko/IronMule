"""Static SM86 audit of one block's two adjacent header consumers.

Starting at the generated global read offsets, propagate every bit up to
the four coefficient multiplications and the shared store. Device pointers,
floating-point values and execution are outside this conditional proof.
"""

import re
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_bank280 as m
from . import dream_header292 as plan
from .dream_match import need

WIDTH = {"LDG.E": 4, "LDG.E.64": 8, "LDG.E.128": 16}
WIDTHS = {"scalar": [4] * 4, "wide": [16], "peer": [8]}
ADDR = re.compile(r"\[(R\d+\.64)(?:\+(0x[0-9a-f]+))?\]")
ZERO = (None,) * 32


def predicate(prologue, loop, arm):
    """Recognize tid, quotient-rounding term, even predecessor and remainder."""
    split = next(i for i, (_, op, _) in enumerate(loop) if op == m.BAR)
    seq = prologue + loop[:split]
    # The predicate is computed once outside the loop for peer. The two
    # other lowerings recompute it before every use.
    first = next(
        i
        for i, (p, k, v) in enumerate(seq)
        if i >= len(prologue) and p in ("@P2", "@!P2")
    )

    def origin(reg, i):
        for j in range(i - 1, -1, -1):
            pred, op, args = seq[j]
            if not args:
                continue
            if args[0] == reg or (
                op.startswith("IMAD.WIDE") and reg == f"R{m.reg(args[0]) + 1}"
            ):
                need(not pred and args[0] == reg, "conditional origin")
                return j, op, args[1:]
        raise ValueError("unbound source")

    at, op, q = origin("P2", first)
    need(
        op == "ISETP.NE.AND"
        and q[0] == "PT"
        and q[2:] == ["RZ", "PT"]
        and (at < len(prologue)) == (arm == plan.PEER),
        "unverified half predicate",
    )
    rem = q[1]
    sub, op, q = origin(rem, at)
    need(
        op == "IMAD.IADD" and q[1] == "0x1" and q[2].startswith("-"),
        "missing remainder",
    )
    tid = q[0]
    mask, op, q = origin(q[2][1:], sub)
    need(
        op == "LOP3.LUT" and q[1:] == ["0xfffffffe", "RZ", "0xc0", "!PT"],
        "not even predecessor",
    )
    adjust, op, q = origin(q[0], mask)
    need(op == "LEA.HI" and q == [tid, tid, "RZ", "0x1"], "different rounding")
    # tid + (tid >> 31) is tid for all 256 threads.
    ind, op, q = origin(tid, adjust)
    need(
        origin(tid, sub)[0] == ind
        and op == "IMAD"
        and q[1] == "0x20"
        and origin(q[0], ind)[1:] == ("S2R", ["SR_TID.Y"])
        and origin(q[2], ind)[1:] == ("S2R", ["SR_TID.X"]),
        "wrong thread group",
    )
    last = max(
        i
        for i, (p, k, v) in enumerate(seq)
        if i >= first and (p in ("@P2", "@!P2") or k == "SEL" and v[-1] == "!P2")
    )
    # Carry outputs of IADD3 can silently replace a predicate.
    selections = []
    for pos, (p, k, v) in enumerate(seq[at + 1 : last + 1], at + 1):
        if k == "SEL" and v[-1] == "P2":
            need(
                arm == plan.PEER
                and not p
                and v[1:] == ["RZ", "0x8", "P2"]
                and pos < len(prologue),
                "different peer offset",
            )
            selections.append((pos, v[0]))
            continue
        need("P2" not in v, "half predicate overwritten")
    if arm == plan.PEER:
        need(len(selections) == 1, "missing header offset")
        # Header address is the sum of an opaque row pointer and row
        # multiples of 144. Low bit 3 can only come from the peer choice.
        index, selected = selections[0]
        load = [args[1] for _, k, args in loop if k == "LDG.E.64"]
        need(len(load) == 1 and ADDR.fullmatch(load[0]), "unknown peer base")
        low = ADDR.fullmatch(load[0])[1].split(".")[0]
        add, k, v = origin(low, len(prologue))
        need(
            k == "IADD3" and v[0].startswith("P") and v[3] == "RZ", "unexpected address"
        )
        row, k, v = origin(v[1], add)
        need(k == "IMAD.WIDE" and v[1] == "0x90", "different row stride")
        merge, k, v = origin(v[2], row)
        need(
            k == "LOP3.LUT"
            and v[0] == selected
            and v[2:] == ["RZ", "0xfc", "!PT"]
            and origin(selected, merge)[0] == index,
            "wrong selection path",
        )
        _, k, v = origin(v[1], merge)
        need(k == "IMAD.WIDE" and v[1:] == ["0x90", "RZ"], "unaligned origin")
    for p, k, v in loop:
        need(not v or v[0] != rem, "predicate source replaced")
        if arm == plan.PEER:
            need("P2" not in v, "loop predicate replaced")
    return [ind, adjust, mask, sub, at]


def _word(v):
    need(type(v) is tuple and len(v) == 32, "expected word")
    return v


def _mask(x, mask):
    return tuple(bit if (mask >> i) & 1 else None for i, bit in enumerate(_word(x)))


def _merge(a, b):
    need(
        all(x is None or y is None for x, y in zip(_word(a), _word(b), strict=True)),
        "overlapping bits",
    )
    return tuple(x if x is not None else y for x, y in zip(a, b, strict=True))


def _dm(index):
    start = 32 * index
    return tuple(range(start, start + 32))


def _arithmetic(op, v, live, lane):
    def get(label):
        if label == "RZ":
            return ZERO
        need(label in live, "stale value")
        return live[label]

    if op == "LOP3.LUT":
        need(
            v[4] in ("0xc0", "0xf8") and v[5] == "!PT" and v[2].startswith("0x"),
            "unknown boolean instruction",
        )
        a = get(v[1])
        mask = int(v[2], 16)
        need(mask < 1 << 32, "wide mask")
        if v[4] == "0xc0":
            need(v[3] == "RZ", "unexpected mask input")
            return _mask(a, mask)
        return _merge(a, _mask(get(v[3]), mask))
    if op == "SHF.R.U32.HI":
        n = int(v[2], 16)
        need(v[1] == "RZ" and 0 < n < 32, "bad displacement")
        return _word(get(v[3]))[n:] + (None,) * n
    if op == "SEL":
        need(v[3] == "!P2", "wrong selection")
        return get(v[1 + lane])
    if op == "I2F.F16":
        a = _word(get(v[1]))
        need(a[6:] == (None,) * 26 and None not in a[:6], "lost scale bits")
        return ("half", a[:6])
    if op == "PRMT":
        a, b = get(v[1]), get(v[3])
        need(v[2] == "0x5410", "different half pairing")
        if a == _dm(0):
            need(_word(b)[:16] == a[16:], "bad base bits")
            return ("base",)
        need(a[0] == b[0] == "half", "unsafe permutation")
        return ("pair", a[1], b[1])
    if op == "HMUL2":
        x = get(v[1])
        if v[2:] == ["-1", "1"]:
            need(x == ("base",), "invalid sign change")
            return ("signed",)
        y = get(v[2])
        need(x == ("signed",) and y[0] == "pair", "unmatched product")
        return ("product", *y[1:])
    raise ValueError("unsupported operation")


def transfer(prefix, arm, design):
    """One warp pair for each header, assuming the generated header address."""
    need(
        arm in WIDTHS and design["exchange"] == plan.exchange(design["terms"]),
        "unknown path",
    )
    active = [{}, {}]
    found = [[], []]
    width = []
    shuffles = 0
    store = 0
    bases = set()
    offsets = [set(), set()]
    for p, op, v in prefix:
        if p == "@!PT":
            need(op == "LDS" and v == ["RZ", "[RZ]"], "unexpected dead access")
            continue
        if op in ("LDGDEPBAR", m.COPY, "DEPBAR.LE", "ISETP.NE.AND", "ISETP.GT.AND"):
            continue
        if op in WIDTH:
            size = WIDTH[op]
            match = ADDR.fullmatch(v[1])
            need(not p and not store and match and size == WIDTHS[arm][0], "wrong load")
            bases.add(match[1])
            index = int(match[2] or "0", 16)
            dest = m.reg(v[0])
            need(dest % (size // 4) == 0 and index % size == 0, "unaligned read")
            for lane, live in enumerate(active):
                start = index // 4
                if arm == plan.PEER:
                    start += design["exchange"]["bases"][lane]
                for i in range(size // 4):
                    word = start + i
                    need(word < 4 and word not in offsets[lane], "repeated word")
                    offsets[lane].add(word)
                    live[f"R{dest + i}"] = _dm(word)
            width.append(size)
        elif op == "SHFL.BFLY":
            need(
                arm == plan.PEER
                and not p
                and v[0] == "PT"
                and v[3:] == ["0x1", "0x1f"]
                and all(v[2] in row for row in active),
                "invalid shuffle",
            )
            words = [_word(row[v[2]]) for row in active]
            for j, row in enumerate(active):
                row[v[1]] = words[1 - j]
            shuffles += 1
        elif op == "STS.128":
            need(
                not p and not store and re.fullmatch(r"\[R\d+\.X4\+0x9a0\]", v[0]),
                "unexpected store",
            )
            store = 1
            base = m.reg(v[1])
            for lane, live in enumerate(active):
                for i in range(4):
                    x = live.get(f"R{base + i}")
                    need(x and x[0] == "product", "missing coefficient")
                    found[lane].append(x[1:])
        elif op in ("LOP3.LUT", "SHF.R.U32.HI", "SEL", "PRMT", "I2F.F16", "HMUL2"):
            need(p in ("", "@P2", "@!P2"), "unknown branch")
            for lane, live in enumerate(active):
                if not p or (p == "@P2") == bool(lane):
                    live[v[0]] = _arithmetic(op, v, live, lane)
        else:
            need(op.split(".")[0] in ("IMAD", "IADD3", "LEA"), "unmodeled write")
            for row in active:
                row.pop(v[0], None)
                if op.startswith("IMAD.WIDE"):
                    row.pop(f"R{m.reg(v[0]) + 1}", None)
    need(
        width == WIDTHS[arm]
        and len(bases) == 1
        and store == 1
        and shuffles == (2 if arm == plan.PEER else 0),
        "incomplete transfer",
    )
    need(offsets[0] | offsets[1] == set(range(4)), "missing word")
    reference = plan.reference()
    for lane, row in enumerate(found):
        for i, pair in enumerate(row):
            for field, bits in enumerate(pair):
                target = reference[lane + 2 * field][8 * i : 8 * i + 6]
                need(bits == tuple(x + 32 for x in target), "different coefficient")
    return {
        "read_widths": width,
        "shuffles": shuffles,
        "origins": sha(encode(found)),
        "stores": store,
    }


def carried(loop):
    """No prefix instruction may overwrite a register carried into the first FMA."""
    overwritten = set()
    initial = []
    for pred, op, args in loop:
        if not args or pred == "@!PT":
            continue
        if op == m.FUSED and args[3] not in overwritten:
            initial.append(args[3])
        target = args[1] if op == "SHFL.BFLY" else args[0]
        if not m.REG.fullmatch(target):
            continue
        if op.endswith(".128") or op in (m.MMA, m.LD):
            n = 4
        elif op.endswith(".64") or op.startswith("IMAD.WIDE"):
            n = 2
        else:
            n = 1
        overwritten.update(f"R{m.reg(target) + i}" for i in range(n))
    need(len(initial) == len(set(initial)) == 4, "clobbered accumulator")
    return initial


def analyze(raw, image, arm, design):
    need(
        type(raw) is bytes
        and raw.endswith(b"\n")
        and b"\r" not in raw
        and raw.count(b"\n") == 1 + image["bytes"] // 8,
        "truncated disassembly",
    )
    code = m.parse(raw, image)
    loop = m.body(code)
    count = Counter(k for _, k, _ in loop)
    before, after = [i for i, (_, op, _) in enumerate(loop) if op == m.BAR]
    first = next(i for i in range(len(code)) if code[i : i + len(loop)] == loop)
    chain = predicate(code[:first], loop, arm)
    info = transfer(loop[:before], arm, design)
    need(
        not any(
            k.startswith(("LDL", "STL", "ATOM", "RED", "TRAP")) for _, k, _ in code
        ),
        "unsafe access",
    )
    need(
        count[m.MMA] == 8
        and count[m.HALF] == count[m.FUSED] == 64
        and count[m.CAST] == count[m.SCALE] == 32
        and count[m.LD] == 4,
        "different arithmetic",
    )
    copies = [i for i, (_, k, _) in enumerate(loop) if k == m.COPY]
    ops = [k for _, k, _ in loop]
    need(
        len(copies) == 5
        and count["LDGDEPBAR"] == count["DEPBAR.LE"] == 1
        and max(copies)
        < ops.index("LDGDEPBAR")
        < ops.index("DEPBAR.LE")
        < before
        < ops.index(m.LD)
        and loop[ops.index("DEPBAR.LE")][2] == ["SB0", "0x0"]
        and max(
            i for i, k in enumerate(ops) if k.startswith("LDS") and loop[i][0] != "@!PT"
        )
        < after
        and not any(k.startswith(("LDG", "STS", "SHFL")) for k in ops[before:]),
        "different schedule",
    )
    # The async header is now fully checked. No unsupported instruction
    # can be passed as a generic register producer to the dot-product audit.
    order = m.track(loop[before:])
    carried(loop)
    need(order == list(range(8)), "different order")
    return {
        **info,
        "loop_sites": len(loop),
        "registers": image["registers"],
        "physical": image["code"],
        "header_predicate": chain,
        "requests": plan.requests(info["read_widths"]),
        "dot_order": order,
        "addresses_assumed": True,
        "executed": False,
        "elapsed_ns": None,
    }
