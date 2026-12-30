"""Disqualify V608 if even an optimistic necessary loop exceeds the incumbent.

This conditional bound applies to the signed dot implementation, not to
other algorithms. No disassembly-derived permit or hardware measurement.
"""

from ironmule import expert_issue_floor as cost
from ironmule._experience_store import encode, sha

from . import dream_sparse605_structure as structure
from .dream_match import need

DOT = "IDP.4A.S8.S8"
COUNT = frozenset(
    (
        DOT,
        "FFMA.FTZ",
        "FMUL.FTZ",
        "HADD2.F32",
        "HMUL2",
        "I2F.F16.U32",
        "I2FP.F32.S32",
        "IADD3",
        "IMAD",
        "IMAD.IADD",
        "IMAD.MOV.U32",
        "IMAD.SHL.U32",
        "IMAD.X",
        "ISETP.GE.AND",
        "ISETP.GT.AND",
        "ISETP.NE.AND",
        "LDG.E.128",
        "LDGSTS.E.BYPASS.128",
        "LDS",
        "LDS.128",
        "LEA",
        "LEA.HI",
        "LEA.HI.X",
        "LEA.HI.X.SX32",
        "LOP3.LUT",
        "PRMT",
        "SEL",
        "SHF.R.S32.HI",
        "SHF.R.U32.HI",
        "SHFL.IDX",
    )
)
SKIP = frozenset(
    (
        "BRA",
        "BSSY",
        "BSYNC",
        "CALL.REL.NOINC",
        "CS2R",
        "DEPBAR.LE",
        "LDGDEPBAR",
        "BAR.SYNC.DEFER_BLOCKING",
    )
)


def loop(code, record):
    need(
        type(code) is list
        and sha(encode(code)) == record["physical_words"]
        and record["flat_unit"]
        and not record["children"]
        and not record["eligible"]
        and len(record["other_loops"]) == 1,
        "unsupported control path",
    )
    part = record["other_loops"][0]
    start, end = part["start"], part["end"]
    edges = structure.regions(code)
    need(
        len(edges) == 3
        and edges[-1] == (start, end)
        and edges[-2][1] < start < end
        and end - start + 1 == part["sites"]
        and code[end] == ("", "BRA", [hex(16 * start)])
        and code[end - 1][1:] == ("CALL.REL.NOINC", [hex(16 * (end + 1))])
        and code[end - 1][0].startswith("@"),
        "unknown loop exit",
    )
    windows = []
    for i, (pred, op, words) in enumerate(code):
        need(op != DOT or (start <= i < end - 1 and not pred), "dot outside window")
        if not start <= i <= end:
            if op in ("BRA", "BSSY", "CALL.REL.NOINC"):
                need(not start < int(words[-1], 16) // 16 <= end, "mid-loop entry")
            continue
        need(
            op in SKIP | COUNT and (op != "CALL.REL.NOINC" or i == end - 1),
            "unbound control",
        )
        if op == "BRA" and i < end:
            j = int(words[-1], 16) // 16
            need(
                pred in ("@P2", "@P3")
                and len(words) == 1
                and start < i < j < end - 1
                and code[j] == ("", "BSYNC", ["B0"])
                and (not windows or windows[-1][1] < i),
                "overlapping or unknown shortcut",
            )
            windows.append((i, j))
    marks = [(i, x) for i, x in enumerate(code) if start <= i < end and x[1] == "BSSY"]
    need(
        len(windows) == len(marks) == sum(x[1] == "BSYNC" for x in code[start:end])
        and len(windows) in (1, 4)
        and all(
            t < i and x == ("", "BSSY", ["B0", hex((j + 1) * 16)])
            for (t, x), (i, j) in zip(marks, windows, strict=True)
        ),
        "unbound reconvergence",
    )
    charged = {
        i for i in range(start, end + 1) if not code[i][0] and code[i][1] in COUNT
    }
    dots = {i for i in charged if code[i][1] == DOT}
    covered = set()
    segments = []
    for a, b in windows:
        group = set(range(a + 1, b))
        segments.append(cost.Region(len(group & charged), len(group & dots)))
        covered.update(group)
    need(dots <= covered and len(dots) in (64, 128), "unexpected integer coverage")
    return cost.IssueFloor(len(charged - covered), tuple(segments))


def compare(code, record, prices):
    budget = loop(code, record)
    data = {}
    for width in (1, 2):
        before = prices[str(width)]["issued"]
        need(
            type(before) is int and before == (186240, 187136)[width - 1],
            "different V583 work",
        )
        # 2 planes, 512 rows, 2048 signed products in groups of four.
        value = budget.estimate(width * 2 * 512 * 2048 // 4)
        data[str(width)] = value | {
            "reference": before,
            "veto": value["minimum"] >= before,
        }
    return {
        "charges": [[v.instructions, v.dots] for v in budget.alternatives],
        "common": budget.common,
        "limits": data,
        "source_requirements_only": True,
        "issued_observed": None,
        "fully_checked": False,
        "grant": False,
        "service": False,
    }
