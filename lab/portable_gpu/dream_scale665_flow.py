"""Trace mantissa bytes, zero-extension and intact coefficient pairs in an SM86 loop.

Only the reaching definitions of the 16 known integer-to-half sites and
two coefficient loads are interpreted here. This local structural check
does not replace complete machine execution and independent arithmetic.
"""

import re
from collections import Counter

from ironmule import expert_scale_wiring as network
from ironmule._experience_store import encode, sha

from .dream_match import need

REG = re.compile(r"R([0-9]+)")
HEX = re.compile(r"0x[0-9a-f]{1,4}")


def _positions(body):
    writers = {}
    result = []
    for i, (_, op, terms) in enumerate(body):
        result.append(dict(writers))
        register = terms[1] if op == "SHFL.IDX" else terms[0]
        if REG.fullmatch(register):
            width = (
                4
                if op.startswith(("IMMA.", "LDG.E.128", "LDS.128", "LDSM.16.M88.4"))
                else 2
                if op.startswith("IMAD.WIDE")
                else 1
            )
            r = int(register[1:])
            for k in range(width):
                writers[f"R{r + k}"] = i
    return result


def selector(terms):
    need(
        type(terms) is list and len(terms) == 4 and HEX.fullmatch(terms[2]),
        "unknown PRMT",
    )
    _, a, word, b = terms
    need((a == "RZ") != (b == "RZ"), "missing zero source")
    source = b if a == "RZ" else a
    need(REG.fullmatch(source), "unknown selector input")
    raw = int(word, 16)
    # Normalize the bank order, not the sign-extension bit.
    effective = raw ^ 0x4444 if a == "RZ" else raw
    op = network.Op("permute", effective)
    target = network.apply((op,))
    matched = [i for i in (1, 2) if target == network.target(i)]
    need(len(matched) == 1, "selector does not isolate a middle byte")
    index = matched[0]
    need(terms[2] == hex(raw), "noncanonical selector")
    network.prove(index, (op,))
    return index, source


def _byte(body, reaches, i):
    g, o, args = body[i]
    need(not g and o == "I2F.F16" and len(args) == 2, "wrong integer conversion")
    j = reaches[i].get(args[1], -1)
    guard, op, t = body[j]
    need(0 <= j < i and not guard and t[0] == args[1], "unknown conversion operand")
    if op == "PRMT":
        which, src = selector(t)
        anchor = j
    elif op == "LOP3.LUT":
        need(t[2:] == ["0xff", "RZ", "0xc0", "!PT"], "not an unsigned byte mask")
        k = reaches[j].get(t[1], -1)
        need(k >= 0, "unknown byte definition")
        if body[k][1] == "SHF.R.U32.HI":
            pred, _, left = body[k]
            need(
                not pred
                and left[0] == t[1]
                and left[1] == "RZ"
                and left[2] in ("0x8", "0x10"),
                "invalid byte shift",
            )
            which, src, anchor = int(left[2], 16) // 8, left[3], k
        else:
            which, src, anchor = 0, t[1], j
    else:
        need(op == "SHF.R.U32.HI" and t[1:3] == ["RZ", "0x18"], "high byte")
        which, src, anchor = 3, t[3], j
    origin = reaches[anchor].get(src, -1)
    need(
        origin >= 0 and body[origin][1] == "LOP3.LUT" and body[origin][2][0] == src,
        "not a scale word",
    )
    return {
        "conversion": i,
        "source": origin,
        "byte": which,
        "sites": [j] if j == anchor else [anchor, j],
        "selector": op == "PRMT",
    }


def _header(body, reaches, i):
    g, o, terms = body[i]
    need(not g and o == "HMUL2" and terms[2:] == ["-1", "1"], "different sign handling")
    j = reaches[i].get(terms[1], -1)
    need(j >= 0 and not body[j][0], "unknown half source")
    _, op, x = body[j]
    if op == "PRMT":
        need(x[2] == "0x5410" and x[0] == terms[1], "different packing")
        k = reaches[j].get(x[3], -1)
        need(
            k >= 0 and body[k] == ("", "SHF.R.U32.HI", [x[3], "RZ", "0x10", x[1]]),
            "unknown upper half",
        )
        origin = reaches[j].get(x[1], -1)
        need(origin >= 0 and reaches[k].get(x[1], -1) == origin, "different first word")
        sites = [k, j]
        src = x[1]
    else:
        origin = j
        sites = []
        src = terms[1]
    need(
        body[origin][1] == "LDG.E.128"
        and not body[origin][0]
        and body[origin][2][0] == src,
        "wrong header word",
    )
    return {"multiply": i, "source": origin, "sites": sites}


def trace(body, mask):
    need(type(body) is list and type(mask) is int and mask in range(8), "invalid loop")
    reaches = _positions(body)
    codes = [
        _byte(body, reaches, i) for i, (_, o, _) in enumerate(body) if o == "I2F.F16"
    ]
    pairs = [
        _header(body, reaches, i)
        for i, (_, o, t) in enumerate(body)
        if o == "HMUL2" and len(t) > 3
    ]
    sources = Counter(r["source"] for r in codes)
    need(
        len(codes) == 16
        and len(sources) == 4
        and len(pairs) == 2
        and len({p["source"] for p in pairs}) == 2,
        "wrong scale count",
    )
    for root in sources:
        need(
            sorted(c["byte"] for c in codes if c["source"] == root) == list(range(4)),
            "different source bytes",
        )
    for c in codes:
        index = c["byte"]
        need(
            c["selector"] == (index in (1, 2) and bool(mask & (1 << (index - 1)))),
            "unplanned byte path",
        )
    need(
        all(bool(q["sites"]) != bool(mask & 4) for q in pairs),
        "pair intervention mismatch",
    )
    sites = [pc for c in codes + pairs for pc in c["sites"]]
    need(
        len(set(sites)) == len(sites) == 28 - network.panel(mask)["forecast"],
        "ambiguous wiring",
    )
    return {
        "codes": codes,
        "pairs": pairs,
        "sites": sorted(sites),
        "count": len(sites),
        "body": sha(encode(body)),
    }
