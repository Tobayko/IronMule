"""One isolated CPU experiment with four intermediate paths and eight results."""

from pathlib import Path
from struct import unpack_from

from ironmule._experience_store import sha

from . import dream_chain246 as plan
from . import dream_full239 as packed
from .dream_match import need

EXTENT = 16 + plan.N * 2 * 576


def generate():
    parts = packed.SHARED
    decl = "struct Acc {float fma,split;};"
    need(parts.count(decl) == 1, "accumulator contract")
    # Keep the original field names used in advance, serialize split first.
    src = parts[: parts.index("FN int row_arg")]
    src += parts[parts.index("FN unsigned weight") : parts.index("FN void make_a")]
    src += parts[parts.index("FN void advance") : parts.index("FN void reduce")]
    src = src.replace(decl, "struct Acc {float split,fma;};")
    host = Path(__file__).with_suffix(".cpp").read_text()
    need(host.count("// INSERT_ARITHMETIC") == 1, "missing insertion")
    return host.replace("// INSERT_ARITHMETIC", src).encode()


def check_record(block, index, row, order, expected):
    need(
        type(block) is bytes
        and len(block) == 576
        and type(order) is int
        and order in (0, 1),
        "result framing",
    )
    need(
        unpack_from("<8i", block)
        == (index, row["tag"][-1], row["expert"], len(row["slots"]), order, 14, 1, 1),
        "unexpected dispatch or mismatch",
    )
    stages = expected["stages"]
    need(len(stages) == 14 and all(len(d) == 64 for d in stages), "missing stage")
    ref = bytes.fromhex("".join(stages))
    digest = bytes.fromhex(sha(ref))
    need(
        block[32:128] == digest * 3 and block[128:] == ref, "stage or control mismatch"
    )


def audit(raw, rows, expected):
    need(
        type(raw) is bytes
        and len(raw) == EXTENT
        and raw[:8] == b"IMv247.\n"
        and raw[-8:] == b"DONE247\n",
        "chain framing",
    )
    cursor = 8
    for i, (r, ref) in enumerate(zip(rows, expected["records"], strict=True)):
        for order in range(2):
            check_record(raw[cursor : cursor + 576], i, r, order, ref)
            cursor += 576
    need(cursor == len(raw) - 8, "incomplete response")
    return {
        "packets": len(rows),
        "orders": 2,
        "stages": 14,
        "stage_checks": len(rows) * 2 * 3 * 14,
        "accuracy": None,
        "performance": None,
        "qualifies": False,
    }
