"""Borrow a numerical observation only where the width guard is immaterial.

This is a local statement about the interpreted instruction stream, after
verifying the complete ELF delta and prior receipt. It cannot say anything
about performance, power, or the execution of the new code on hardware.
"""

from ironmule._experience_store import encode, sha

from . import dream_occupancy647_route as route
from . import dream_occupancy651_corpus as corpus
from .dream_match import need

KILLS = {
    1060: ("", "LOP3.LUT", ["P1", "RZ", "R2", "0x2", "RZ", "0xc0", "!PT"]),
    2042: ("", "ISETP.GE.AND", ["P1", "PT", "R7", "R12", "PT"]),
}


def dead(rows):
    """Check that even on an untagged fallback P1 cannot leak to arithmetic."""
    need(
        len(rows) == route.ir.WORDS and rows[1044] == ("@!P1", "BRA", ["P2", "0x7e20"]),
        "changed fork",
    )
    for start, stop in ((1039, 1044), (1045, 1060), (2018, 2042)):
        for pred, op, args in rows[start:stop]:
            need(
                all(v.lstrip("@!") != "P1" for v in [pred, *args])
                and not op.startswith(
                    ("BRA", "CALL", "JMP", "RET", "BSS", "EXIT", "BPT", "BRX", "YIELD")
                ),
                "stale predicate or additional exit",
            )
    need(
        all(rows[pc] == instruction for pc, instruction in KILLS.items()),
        "no independent predicate write",
    )
    return sorted(KILLS)


def scalar(n, legacy):
    """Enumerate the two observation functions at all supported descriptor widths."""
    a = corpus.HISTORICAL.original.mode(n, legacy)
    b = corpus.HISTORICAL.proposed.mode(n, legacy)
    if n == 0 or n > 8:
        need(a == b and a == ("pair" if n else "single"), "different bypass")
        return a, b, False
    unsigned = (n - 1) & 0xFFFFFFFF
    tagged = not legacy
    for limit, expected in ((2, a), (4, b)):
        p1 = unsigned >= limit
        taken = (not p1) and tagged
        need(taken == (expected == "fold"), "route not equivalent")
    changed = (unsigned >= 2) != (unsigned >= 4)
    need((a != b) == (tagged and changed), "variant crossed the decision boundary")
    return a, b, changed


def verify(old, actual, parent, body, receipt, proof):
    need(
        route.predicate(old, actual) == 4 and dead(old) == dead(actual) == [1060, 2042],
        "different dispatch",
    )
    where = route.full.check_text(parent, body, corpus.HISTORICAL.proposed)
    need(
        receipt["patch"]["body"] == where
        and receipt["code"] == sha(body)
        and receipt["parent"] == route.full.RECEIPT
        and receipt["specializations"] == 128
        and proof["source"] == sha(encode(actual))
        and proof["changed"] == 10240
        and proof["prefix"] == sha(encode(old[:1033]))
        and proof["guard"] == 4
        and not any(proof[k] for k in ("grant", "device", "service")),
        "unrecognized route or image",
    )
    records = []
    for legacy in (False, True):
        for n in range(9 if legacy else 17):
            a, b, flag = scalar(n, legacy)
            records.append([legacy, n, a, b, flag])
    changes = [n for l, n, a, b, f in records if a != b and not l]
    unused = [n for l, n, a, b, f in records if l and f and a == b]
    need(changes == unused == [3, 4] and len(records) == 26, "unproven retained shape")
    return {
        "control": sha(parent),
        "program": sha(body),
        "prefix": proof["prefix"],
        "old": sha(encode(old)),
        "new": sha(encode(actual)),
        "changes": changes,
        "legacy_flag_only": unused,
        "eliminated": dead(actual),
        "shapes": records,
        "performance": None,
        "grant": False,
        "service": False,
        "device": False,
    }
