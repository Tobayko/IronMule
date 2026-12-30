"""Follow the reduction by register provenance rather than instruction order.

The scheduler may issue integer matrix products out of order. The order of
the floating additions per coordinate must still equal the predecessor's.
"""

from collections import Counter

from . import dream_matrix416_addresses as a
from .dream_match import need

m = a.m


def _simple(operands, phase):
    dm, ds = sorted(operands)
    need(
        dm[0] == "dm" and ds[0] == "ds" and dm[1] == ds[1] and dm[3] == ds[3] == phase,
        "mismatched scales or bias",
    )
    return dm[1], 2 * dm[2] + ds[2]


def _zero(view, reg):
    writes = view.writes.get(reg, [])
    need(
        all(i < view.start or i > view.first for i in writes),
        "accumulator reset inside K",
    )
    pre = [i for i in writes if i < view.start]
    need(pre, "no accumulator root")
    pred, op, args = view.code[pre[-1]]
    need(
        not pred
        and (
            (op == "CS2R" and args[1:] == ["SRZ"])
            or (op == "IMAD.MOV.U32" and args[1:] == ["RZ"] * 3)
            or (op == "MOV" and args[1:] == ["RZ"])
        ),
        "unknown accumulator",
    )
    return ("sum", reg, -1, 0)


def reduction(view, labels, *, reloaded=False):
    slots = {}
    roots = {}
    integer = []
    terms = []
    for i in range(view.first + 1, view.last - 2):
        pred, op, args = view.code[i]
        need(not pred, "conditional reduction")
        dest = m.reg(args[0])

        def src(name):
            r = m.reg(name)
            need(r in slots, "undefined input register")
            return slots[r]

        if op == m.LD:
            kind, p = labels[i]
            if kind == "A":
                vals = [("packed", p, j) for j in range(4)]
            else:
                vals = [("right", 2 * p + j // 2, j % 2) for j in range(4)]
        elif op in ("LDS", "LDS.64", "LDS.128"):
            vals = [labels[i, k] for k in range(a.width(op))]
        elif op == "SHF.R.U32.HI":
            x = src(args[3])
            need(
                args[1:3] == ["RZ", "0x4"] and x[0] == "packed", "different high nibble"
            )
            vals = [("shifted", *x[1:])]
        elif op == "LOP3.LUT":
            x = src(args[1])
            need(
                args[2:] == ["0xf0f0f0f", "RZ", "0xc0", "!PT"]
                and x[0] in ("packed", "shifted"),
                "different nibble expansion",
            )
            vals = [("left", 2 * x[1] + int(x[0] == "shifted"), x[2])]
        elif op == m.MMA:
            need(
                args[1].endswith(".ROW")
                and args[2].endswith(".COL")
                and args[3:] == ["RZ"],
                "different integer product",
            )
            r, s = m.reg(args[1][:-4]), m.reg(args[2][:-4])
            need(
                r in slots
                and slots[r][0] == "left"
                and r % 4 == s % 2 == dest % 4 == 0,
                "missing matrix",
            )
            group = slots[r][1]
            need(
                all(slots.get(r + j) == ("left", group, j) for j in range(4))
                and all(slots.get(s + j) == ("right", group, j) for j in range(2)),
                "mixed matrix fragments",
            )
            integer.append(group)
            vals = [("dot", group, j) for j in range(4)]
        elif op == m.HALF:
            word, kind = args[2].split(".")
            x = src(word)
            need(
                args[1] == "-RZ"
                and x[0] in ("dm", "ds")
                and x[3] == -1
                and kind in ("H0_H0", "H1_H1"),
                "half origin",
            )
            vals = [(*x[:3], int(kind == "H1_H1"))]
        elif op == m.SCALE:
            vals = [("scale", *_simple([src(w) for w in args[1:]], 0))]
        elif op == m.CAST:
            x = src(args[1])
            need(x[0] == "dot", "unexpected cast")
            vals = [("float", *x[1:])]
        elif op == m.FUSED:
            x, y = src(args[1]), src(args[2])
            acc = m.reg(args[3])
            if acc not in slots:
                slots[acc] = _zero(view, acc)
            state = slots[acc]
            if state[0] == "sum":
                if x[0] == "float":
                    x, y = y, x
                need(
                    x[0] == "scale" and y[0] == "float" and x[1:] == y[1:],
                    "different product and scale",
                )
                _, root, idx, step = state
                g, coord = x[1:]
                need(
                    g == step
                    and idx == (-1 if g == 0 else coord)
                    and (coord not in roots or roots[coord] == root),
                    "reordered accumulation",
                )
                roots[coord] = root
                vals = [("term", root, coord, g)]
            else:
                g, coord = _simple([x, y], 1)
                need(state[0] == "term" and state[2:] == (coord, g), "different bias")
                terms.append([coord, g])
                vals = [("sum", state[1], coord, g + 1)]
        else:
            need(
                op in ("IADD3", "IMAD", "IMAD.MOV.U32")
                or (
                    reloaded
                    and i in view.live
                    and op in ("IMAD.SHL.U32", "IMAD.IADD")
                    and args[2:] in (["0x10", "RZ"], ["0x1", args[0]])
                ),
                "unrecognized K operation",
            )
            vals = [("offset", i)]
        for reg, prop in enumerate(vals, dest):
            slots[reg] = prop
    need(
        sorted(integer) == list(range(8))
        and set(roots) == set(range(4))
        and len(set(roots.values())) == 4,
        "incomplete matrix",
    )
    for coord, reg in roots.items():
        need(
            slots[reg] == ("sum", reg, coord, 8)
            and [g for j, g in terms if j == coord] == list(range(8)),
            "broken loop carry",
        )
    return {
        "mma_issue": integer,
        "sum_order": list(range(8)),
        "coordinates": len(roots),
        "terms": len(terms),
    }


def analyze(code, c):
    v = a.Slice(code)
    writes = a.shared_writes(v, c)
    reads = a.shared_reads(v, c)
    start = None
    if c.get("bounds") is not None:
        from . import dream_matrix421_addresses as addresses

        start = addresses.rematerialized(v, c)
    groups = reduction(v, reads, reloaded=start is not None)
    loop = code[v.start : v.last + 1]
    ops = Counter(op for pred, op, _ in loop if pred != "@!PT")
    earlier = Counter(op for pred, op, _ in code[v.start : v.first] if pred != "@!PT")
    protected = {
        m.COPY,
        "LDGDEPBAR",
        "DEPBAR.LE",
        "STS.128",
        "IADD3",
        "IMAD.X",
        "LEA.HI.X.SX32",
        "LEA",
        "LEA.HI.X",
        "IMAD.SHL.U32",
        "ISETP.GT.AND",
        "ISETP.NE.AND",
        "ISETP.GE.AND",
        "SHF.R.U32.HI",
        "LOP3.LUT",
        "LDG.E.128",
        "PRMT",
        "I2F.F16",
        "HMUL2",
        m.HALF,
    }
    if start is not None:
        protected.update(
            (
                "IMAD",
                "IADD3.X",
                "IMAD.IADD",
                "IMAD.WIDE.U32",
                "IMAD.MOV.U32",
                "S2R",
                "LEA.HI",
                "SHF.R.S32.HI",
                "SEL",
            )
        )
    for _, op, args in code[v.start : v.first] if start is None else []:
        if op == "IMAD":
            need(
                args[2:] == ["0x120", "RZ"] or args[2:] == ["0x48", args[0]],
                "unexpected row stride",
            )
            protected.add(op)
        if op == "IMAD.MOV.U32":
            need(args[1:] == ["RZ", "RZ", "c[0x0][0x190]"], "wrong global pitch")
            protected.add(op)
    if c["y"]:
        protected.update(("BRA", "BSSY", "BSYNC", "CS2R"))
    need(
        set(earlier) <= protected
        and earlier["LDG.E.128"] == 1 + int(c["y"])
        and earlier["HMUL2"] == 5
        and earlier["I2F.F16"] == 8
        and earlier["PRMT"] == 5,
        "unexpected producer",
    )
    need(
        all(
            op == "LDS" and args == ["RZ", "[RZ]"]
            for p, op, args in loop
            if p == "@!PT"
        ),
        "dead access",
    )
    density = a.density(v, reads, writes, c)
    need(
        ops[m.CAST] == ops[m.SCALE] == 32
        and ops[m.MMA] == 8
        and ops[m.FUSED] == 64
        and ops[m.COPY] == 5
        and ops["LDGDEPBAR"] == ops["DEPBAR.LE"] == 1
        and ops[m.BAR] == 2
        and ops["LDS"] == c["rhs_scalar"]
        and ops[m.LD] == 4 + c["rhs_matrix"]
        and earlier[m.HALF] == c["producer_half"]
        and ops[m.HALF] - earlier[m.HALF] == c["consumer_half"],
        "different physical terms",
    )
    need(
        all(
            op.split(".")[0] not in ("STL", "LDL", "ATOM", "RED", "TRAP")
            for _, op, _ in code
        ),
        "local storage or atomic",
    )
    return {
        **groups,
        "loop_sites": len(loop),
        "forks": ops["BRA"] - 1,
        "store_sites": len(writes),
        "bank_model": density,
        "operand_bindings": len(reads),
        "address_slice": len(v.live),
        "shared_bytes": c["shared_bytes"],
        "producer_half": earlier[m.HALF],
        "consumer_half": ops[m.HALF] - earlier[m.HALF],
        "matrix_loads": ops[m.LD],
        "scalar_loads": ops["LDS"],
        "vector_loads": ops["LDS.128"],
        "straight_loop": ops["BRA"] == 1,
        "coefficient_bits": coefficient_origins(v, c, writes, first=start),
        "global_addresses_assumed": True,
        "dynamic_execution": False,
    }


def coefficient_origins(v, c, writes, *, first=None):
    """Trace the six-bit coefficient fields through the actual half rounding."""
    from ironmule._experience_store import encode, sha

    from . import dream_header294 as h

    body = v.code
    loop = body[v.start : v.last + 1]
    h.carried(loop)
    if not c["y"]:
        h.predicate(body[: v.start], loop, "wide")
    # The common signed and unsigned shifts must source the correct
    # pair of weight fields for every lane. The global pointer itself
    # is intentionally outside this proof.
    if first is None:
        first = v.start + (47 if c["y"] else 0)
    pred = "P0" if c["y"] else "P2"
    selects = [
        i
        for i in range(first, v.first)
        if body[i][1] == "ISETP.NE.AND" and body[i][2][0] == pred
    ]
    need(len(selects) == 2, "unknown coefficient selector")
    k, reset = selects
    reg = body[k][2][2]
    need(
        body[k] == ("", "ISETP.NE.AND", [pred, "PT", reg, "RZ", "PT"])
        and v.integer(reg, k) == tuple(t % 2 for t in a.LANES),
        "wrong coefficient lane",
    )
    # The assembler assigns the same predicate register to address carries
    # after its last coefficient use. Bound the exact def-use interval.
    uses = [i for i in range(k + 1, reset) if body[i][0] in ("@" + pred, "@!" + pred)]
    need(
        len(uses) == 9
        and all(body[i][1] in ("SHF.R.U32.HI", "LOP3.LUT") for i in uses)
        and not any(pred in body[i][2] for i in range(k + 1, uses[-1] + 1)),
        "selector clobbered",
    )
    need(body[reset][2][3] == "0x8" and loop[-2][0] == "@!" + pred, "wrong depth")
    need(
        not any(pred in body[i][2] for i in range(reset + 1, v.last - 1)),
        "changed loop gate",
    )
    active = [{}, {}]
    found = [{}, {}]
    count = 0
    for i in range(first, v.first):
        p, op, args = body[i]
        if p == "@!PT":
            need(op == "LDS" and args == ["RZ", "[RZ]"], "dead instruction")
            continue
        if op in (m.COPY, "ISETP.NE.AND", "LDGDEPBAR", "DEPBAR.LE"):
            continue
        if op == "LDG.E.128":
            need(
                not p and not count and h.ADDR.fullmatch(args[1]), "unknown header load"
            )
            count += 1
            base = m.reg(args[0])
            need(base % 4 == 0, "unaligned coefficient")
            for row in active:
                for j in range(4):
                    row[f"R{base + j}"] = h._dm(j)
            continue
        if op == "STS.128":
            kind, pos = writes[i]
            need(kind == "D" and not p, "wrong coefficient store")
            base = m.reg(args[1])
            for lane, live in enumerate(active):
                for j in range(4):
                    item = live.get(f"R{base + j}")
                    need(item is not None, "stale producer")
                    if c["x"]:
                        need(
                            item[0] == "expanded" and item[1] == j % 2,
                            "swapped float scale",
                        )
                        found[lane][4 * pos + j] = item[2]
                    else:
                        need(item[0] == "product", "missing half arithmetic")
                        found[lane][2 * j] = item[1]
                        found[lane][2 * j + 1] = item[2]
        elif i in v.live or op.split(".")[0] in ("IADD3", "LEA", "IMAD"):
            for live in active:
                live.pop(args[0], None)
                if op.startswith("IMAD.WIDE"):
                    live.pop(f"R{m.reg(args[0]) + 1}", None)
        elif op == m.HALF:
            source, part = args[2].split(".")
            need(
                c["x"] and not p and args[1] == "-RZ" and part in ("H0_H0", "H1_H1"),
                "unexpected scale expansion",
            )
            phase = int(part == "H1_H1")
            for live in active:
                need(
                    source in live and live[source][0] == "product",
                    "expanded before rounding",
                )
                live[args[0]] = ("expanded", phase, live[source][phase + 1])
        else:
            need(
                op in ("LOP3.LUT", "SHF.R.U32.HI", "PRMT", "I2F.F16", "HMUL2")
                and (not p or (k < i < reset and p in ("@" + pred, "@!" + pred))),
                "unknown coefficient calculation",
            )
            for lane, live in enumerate(active):
                if not p or (p == "@" + pred) == bool(lane):
                    live[args[0]] = h._arithmetic(op, args, live, lane)
    need(
        count == 1 and all(set(row) == set(range(8)) for row in found), "missing scales"
    )
    reference = h.plan.reference()
    pairs = []
    for lane, row in enumerate(found):
        pairs.append([])
        for j in range(4):
            pair = tuple(row[2 * j + b] for b in range(2))
            pairs[-1].append(pair)
            for b, bits in enumerate(pair):
                need(
                    bits
                    == tuple(
                        t + 32 for t in reference[lane + 2 * b][8 * j : 8 * j + 6]
                    ),
                    "different coefficient bits",
                )
    return sha(encode(pairs))
