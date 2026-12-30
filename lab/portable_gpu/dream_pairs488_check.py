"""Independent host projection audit and fixed, non-deployable fault controls.

Only the pinned numerical diagnostic can be perturbed. The corpus,
observer and oracle remain immutable. Match both the digest of each
answer and its position within the complete, ordered execution.
"""

from pathlib import Path

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_pairs484_oracle as direct
from .dream_match import need

PLAN = "67438bcea6818b665a73cd7313c9df1e6399b0b634912764780b54b1bb75ec0d"
CORPUS = "c66c8f2c4084ab209efc2ebe4afbd3954c1e46a55f59ad679a17a689a6cb57de"
BINARY = "508fde4c37c1f5667a25a4c7c001ac2f4c1646f2fd9f28198df4166654020f5a"
INPUT = ("component", "permutation")
SILENT = ("fragment", "gate", "coefficient", "order", "right")
COVERAGE = ("missing", "duplicate", "block")
ORDER = INPUT + SILENT + COVERAGE


def _change(raw, source, replacement):
    need(raw.count(source) == 1 and source != replacement, "unexpected host projection")
    return raw.replace(source, replacement)


def mutant(case):
    """Single, bounded changes with the original checks still in place."""
    need(type(case) is str and case in SILENT + COVERAGE, "bad host control")
    base = Path(__file__).with_name("dream_pairs484.cpp").read_bytes()
    need(sha(base) == direct.CPU, "wrong host source")
    src = base.decode("ascii")
    index = "sums[32*warp+lane][l+2*(1-s)]"
    fault = {
        "fragment": (index, "sums[32*warp+lane][(l^(paired && col<8))+2*(1-s)]"),
        "gate": (index, "sums[32*warp+lane][l+2*s]"),
        "coefficient": ("offset=dm.m*ds.m", "offset=-dm.m*ds.m"),
        "order": (
            "acc.split+=scale*float(dot);",
            "acc.split=std::fma(scale,float(dot),acc.split);",
        ),
        "right": (
            index,
            "sums[32*warp+lane][(l^(paired && live>=10 && col>=8 && col<10))+2*(1-s)]",
        ),
        "missing": (
            "require(!observed[id][target]);",
            "if(id==0 && target==0) continue;\n            require(!observed[id][target]);",
        ),
        "duplicate": ("const int target=r+512*s;", "const int target=r;"),
        "block": (
            "g<8;++g) block484(cols,tile,g,tagged);",
            "g<(tagged?7:8);++g) block484(cols,tile,g,tagged);",
        ),
    }
    text = _change(src, *fault[case])
    if case in COVERAGE:
        check = "!observed[id][target]" if case == "duplicate" else "value"
        clause = "require(" + check + ");"
        report = (
            "if (!("
            + check
            + ')) { std::fputs("fault-'
            + case
            + '\\n",stderr); std::fflush(stderr); }'
        )
        text = _change(text, clause, "{ " + report + " " + clause + " }")
    return text.encode("ascii")


def intervene(case, raw, expected):
    need(
        type(case) is str
        and case in INPUT
        and type(raw) is bytes
        and sha(raw) == expected,
        "untrusted diagnostic vector",
    )
    columns = 8 * direct.SIZES[0]
    need(
        len(raw) == 8 + 3 * columns * (1 + 2 * 144)
        and int.from_bytes(raw[4:8], "little") == 110,
        "different intervention graph",
    )
    work = bytearray(raw)
    if case == "permutation":
        need(work[8] != work[9], "indistinct ranks")
        work[8], work[9] = work[9], work[8]
    else:
        pos = 8 + columns + 16
        need(work[pos] != 128, "forbidden Q8 code")
        work[pos] ^= 2 if work[pos] == 129 else 1
        need(work[pos] != 128, "inadmissible component")
    return bytes(work)


def delta(expected, raw):
    """Only publish counts, with separate columns for both rounding orders."""
    need(
        type(expected) is bytes
        and type(raw) is bytes
        and len(expected) == len(raw) == direct.SIZES[0] * 3 * direct.STRIDE,
        "fault graph extent",
    )
    channels = []
    for blob in (expected, raw):
        values = np.frombuffer(blob, dtype="<u4").reshape((3, -1, 2))
        need(np.isfinite(values.view("<f4")).all(), "nonfinite response")
        channels.append(values)
    return (channels[0] != channels[1]).sum(axis=1).tolist()


def verify_graph(row, oracle, proof, binary, ticket):
    """All three manifests are needed, no matching by value or partial pass."""
    need(
        type(row) is dict
        and type(oracle) is dict
        and type(proof) is dict
        and type(ticket) is dict,
        "bad report",
    )
    i = row["index"]
    need(
        type(i) is int and 0 <= i < len(direct.SIZES) and row["n"] == direct.SIZES[i],
        "wrong subgraph",
    )
    need(
        encode(oracle) == encode(row | {"answer": oracle["answer"]})
        and encode(ticket)
        == encode(
            {
                "t": ticket["t"],
                "candidate": binary,
                "payload": row["program"],
                "oracle": oracle["answer"],
            }
        )
        and type(ticket["t"]) is int
        and ticket["t"] > 0,
        "changed numerical input",
    )
    counts = row["counts"]
    need(
        encode(counts) == encode(proof["counts"])
        and row["expected"] == 8 * counts["elements"]
        and row["expected"] == direct.STRIDE * row["n"] * 3
        and counts["layers"] == 3,
        "missing results",
    )
    need(
        encode(proof["proof"])
        == encode(
            {
                "graph": i,
                "physical_values": row["expected"] // 4,
                "output": oracle["answer"],
                "coverage": sha(encode(counts)),
                "gpu": False,
                "service": False,
            }
        ),
        "wrong numerical output",
    )
    receipt = proof["receipt"]
    need(
        type(receipt) is dict
        and receipt["tag"] == f"cpu484x{i:02}"
        and type(receipt["elapsed_ns"]) is int
        and receipt["elapsed_ns"] > 0
        and type(receipt["status"]) is int
        and receipt["status"] == 0
        and receipt["stderr"] == sha(b"")
        and receipt["children"] == [],
        "bad execution",
    )
    return sha(encode([row, oracle, proof, ticket]))


def verify_panel(draft, reference, actual, compiled, tickets, manifest):
    """Bind the audit to external immutable stamps, not a self-reported pass."""
    need(
        sha(encode(draft) + b"\n") == CORPUS
        and sha(encode(compiled) + b"\n") == BINARY,
        "unregistered computation",
    )
    need(
        sha(encode(reference)) == manifest["reference"]
        and sha(encode(actual)) == manifest["actual"]
        and sha(encode(tickets)) == manifest["tickets"],
        "changed evidence",
    )
    n = len(direct.SIZES)
    need(
        actual["exact"] is True
        and reference["device"] is False
        and reference["deploy"] is False
        and actual["device"] is False
        and actual["approval"] is False
        and len(actual["workers"]) == len(reference["graph"]) == len(tickets) == n,
        "unproven activation",
    )
    need(
        compiled["end"]
        < reference["start"]
        < reference["end"]
        < actual["start"]
        < actual["end"],
        "incorrect trial order",
    )
    stamps = []
    start = actual["start"]
    for row, oracle, proof, ticket in zip(
        draft["rows"], reference["graph"], actual["workers"], tickets, strict=True
    ):
        stamps.append(verify_graph(row, oracle, proof, compiled["binary"], ticket))
        need(
            ticket["t"] > start
            and proof["receipt"]["argv"] == sha(encode(draft["args"][-1])),
            "concurrent or changed worker",
        )
        start = ticket["t"] + proof["receipt"]["elapsed_ns"]
    need(start <= actual["end"] and len(set(stamps)) == n, "incomplete run")
    return stamps
