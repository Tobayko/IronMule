"""Trace an unexpected high-word addition into a single global copy.

Only the observed straight-line fragment is accepted. A scheduling change,
predicated redefinition or extra use outside that fragment cannot authorize
a rewrite. Source-level layout still needs a separate proof.
"""

import re

from . import dream_packets559_effect as old
from .dream_match import need

COPY = old.prior.gate.screen.COPY
NODST = ("ISETP.GT.AND", COPY, "STS")
SCALAR = (
    "IADD3",
    "IMAD.MOV.U32",
    "IMAD.X",
    "LDS",
    "LEA",
    "LEA.HI.X",
    "LEA.HI.X.SX32",
    "SEL",
)


def register(x):
    m = re.fullmatch(r"R(\d+)", x)
    need(m and int(m[1]) < 255, "unexpected register")
    return int(m[1])


def clear(rows, reg):
    for _, op, args in rows:
        if op in NODST:
            continue
        need(
            op in (*SCALAR, "LDG.E.128", "IMAD.WIDE") and len(args) > 0,
            "unknown assignment",
        )
        if args[0] == "RZ":
            continue
        lo = register(args[0])
        wide = {"IMAD.WIDE": 2, "LDG.E.128": 4}.get(op, 1)
        need(not lo <= reg < lo + wide, "overwritten carry")


def follow(rows, loop, missing):
    need(type(missing) is int and missing in (1, 2, 4, 8), "ambiguous weight row")
    first, end = loop["start"], loop["end"]
    need(0 < first < end < len(rows) and end + 1 - first == loop["sites"], "bad loop")
    indices = [i for i, (_, op, _) in enumerate(rows) if op == "IADD3.X"]
    need(len(indices) == 1 and indices[0] < first, "not a single setup carry")
    origin = indices[0]
    pred, _, args = rows[origin]
    need(not pred and len(args) == 6 and args[-1] != args[-2], "not a two-input carry")
    carry = register(args[0])
    at = [i for i in range(first, end) if rows[i][1] == COPY and not rows[i][0]]
    need(len(at) == 8 and all(len(rows[i][2]) == 2 for i in at), "changed packet count")
    row = missing.bit_length() - 1
    sites = [rows[i][2] for i in at]
    destinations = [a for a, _ in sites]
    need(
        destinations[:4] == destinations[4:] and len(set(destinations)) == 4,
        "changed shared destinations",
    )
    for j in range(4):
        early, late = sites[j][1], sites[j + 4][1]
        need(re.fullmatch(r"\[R\d+\.64\]", early), "unknown source")
        if j == row:
            need(
                re.fullmatch(r"\[R\d+\.64\]", late) and early != late,
                "cut not realized",
            )
        else:
            need(late == early[:-1] + "+0x90]", "lost K reuse")
    leaf = at[row]
    low = register(sites[row][1][1:-4])
    need(low % 2 == 0 and low < 254, "unaligned pointer")
    feeds = [
        i
        for i in range(first, leaf)
        if rows[i][1] == "IMAD.X" and rows[i][2][0] == f"R{low + 1}"
    ]
    need(len(feeds) == 1, "unresolved high word")
    high = feeds[0]
    pred, _, a = rows[high]
    need(
        not pred and len(a) == 5 and a[2] == "0x1" and a[3] == args[0],
        "missing dependency",
    )
    clear(rows[origin + 1 : high], carry)
    clear(rows[high + 1 : leaf], low + 1)
    # The low predicate must carry into precisely this operation.
    feeds = [
        i
        for i in range(first, high)
        if rows[i][1] == "IADD3" and rows[i][2][0] == f"R{low}"
    ]
    need(len(feeds) == 1, "unresolved low word")
    lo = feeds[0]
    need(
        not rows[lo][0]
        and rows[lo][2][1] == a[-1]
        and all(
            a[-1] not in words[:2]
            for _, op, words in rows[lo + 1 : high]
            if op.startswith(("IADD", "ISETP", "LEA"))
        ),
        "lost carry predicate",
    )
    clear(rows[lo + 1 : leaf], low)
    return {
        "carry": origin,
        "reg": carry,
        "lo": lo,
        "high": high,
        "copy": leaf,
        "address": low,
        "row": row,
        "shared": destinations[row],
        "device": False,
    }
