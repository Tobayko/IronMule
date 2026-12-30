"""Verify every SIMD output against two GEMV controls and rational scalar math."""

from fractions import Fraction as F
from functools import lru_cache
from struct import pack

from ironmule._experience_store import sha

from . import dream_exact223 as fixture
from . import dream_round221_memory as parent
from .dream_match import need

rnd = parent.check.f32


def charge(w, y):
    # Direct logical coordinates, independent of both packing procedures.
    main = minimum = 0
    for pos, (q, v) in enumerate(zip(w.q, y.q, strict=True)):
        main += int(q) * v * w.scale[pos // 32]
        minimum += v * w.minimum[pos // 32]
    return main, minimum


def oracle(weight, row):
    """Round the scale product and int conversion before each single-rounding FMA."""
    x = m = F(0)
    for w, y in zip(weight, row, strict=True):
        dot, offset = charge(w, y)
        d = F(y.d)
        x = rnd(x + rnd(dot) * rnd(d * F(w.d)))
        m = rnd(m + rnd(offset) * rnd(d * F(w.dmin)))
    return pack(">f", float(rnd(x - m))).hex()


def compare(data, items, witness):
    need(
        parent.digest(witness) == parent.PINS["numeric221.json"],
        "different counterexample",
    )
    need(
        type(data) is bytes and 0 < len(data) <= 300000 and data.endswith(b"\n"),
        "truncated output",
    )
    lines = data.decode("ascii").split("\n")
    need(
        len(lines) == sum(len(t.rows) + 1 for t in items) + 2
        and lines[-2:] == [f"OK {len(items)}", ""],
        "incomplete panel set",
    )
    reports = []
    line = 0
    calc = lru_cache(maxsize=256)(oracle)
    for i, case in enumerate(items):
        args = case.header(i)
        _, nr, nc, nb, _, legacy = args
        count = nr * nb * (nc // 8)
        need(
            lines[line] == "P " + " ".join(map(str, [*args, count])),
            "missing calls or order",
        )
        start = line
        line += 1
        failed = []
        old_losses = 0
        for slot, row in enumerate(case.rows):
            fields = lines[line].split(" ")
            line += 1
            step = 3 + legacy
            need(
                fields[:2] == ["R", str(slot)] and len(fields) == 2 + step * nc,
                "missing position",
            )
            for c, w in enumerate(case.weights):
                pos = 2 + c * step
                words = fields[pos : pos + step]
                need(
                    all(
                        len(v) == 8
                        and all(x in "0123456789abcdef" for x in v)
                        and int(v, 16) & 0x7F800000 != 0x7F800000
                        for v in words
                    ),
                    "invalid output",
                )
                a, b, aa = words[:3]
                want = calc(w, row)
                need(a == aa == want, "reference or oracle disagreement")
                if case.kind == "replay":
                    first, old, last = witness["rows"][4 * i + slot]["words"]
                    need(first == last == a and not legacy, "replay mismatch")
                    old_losses += old != a
                elif legacy:
                    old_losses += words[3] != a
                if b != want:
                    failed.append([slot, c, want, b])
        reports.append(
            {
                "case": i,
                "kind": case.kind,
                "order": case.order,
                "shape": [nr, nc, nb * 256],
                "outputs": nr * nc,
                "updates": count,
                "failures": failed,
                "original_disagreements": old_losses
                if legacy or case.kind == "replay"
                else None,
                "words": sha(("\n".join(lines[start:line]) + "\n").encode()),
            }
        )
    return reports


def audit(data, items, witness):
    need(
        len(items) == 28
        and all(t.kind == "replay" for t in items[:4])
        and tuple(t.kind for t in items[4:8]) == fixture.SPECIAL
        and all(t.kind == "held" for t in items[8:]),
        "missing intervention",
    )
    records = compare(data, items, witness)
    need(
        sum(r["original_disagreements"] for r in records[:4]) == 1024,
        "lost original witness",
    )

    def stats(group):
        legacy = [r for r in group if r["original_disagreements"] is not None]
        return {
            "cases": len(group),
            "positions": sum(r["outputs"] for r in group),
            "disagreements": sum(len(r["failures"]) for r in group),
            "legacy_positions": sum(r["outputs"] for r in legacy),
            "legacy_disagreements": sum(r["original_disagreements"] for r in legacy),
        }

    return {
        "records": records,
        "all": stats(records),
        "regression": stats(records[:4]),
        "directed": stats(records[4:8]),
        "held": stats(records[8:]),
        "by_active_rows": {
            str(n): stats([r for r in records[8:] if r["shape"][0] == n])
            for n in range(1, 5)
        },
        "held_orders": [
            stats([r for r in records[8:] if r["order"] == order]) for order in (0, 1)
        ],
        "service_labels": 0,
        "device_run": False,
        "qualifies": False,
    }
