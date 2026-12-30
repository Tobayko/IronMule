"""Post-hoc factorial arithmetic replay. No new kernel or timing selection."""

from fractions import Fraction as F
from functools import lru_cache
from struct import pack

from . import dream_exact224 as audit
from .dream_match import need

rnd = audit.rnd


def crossed(weights, row):
    acc = [[F(0), F(0)] for _ in range(2)]
    for w, y in zip(weights, row, strict=True):
        scale = (rnd(F(y.d) * F(w.d)), rnd(F(y.d) * F(w.dmin)))
        pieces = []
        for j in range(8):
            start = 32 * j
            q = y.q[start : start + 32]
            val = sum(a * b for a, b in zip(w.q[start : start + 32], q, strict=True))
            pieces.append((val * w.scale[j], sum(q) * w.minimum[j]))
        for side in range(2):
            for i, size in enumerate((2, 8)):
                for offset in range(0, 8, size):
                    subtotal = sum(p[side] for p in pieces[offset : offset + size])
                    acc[side][i] = rnd(acc[side][i] + rnd(subtotal) * scale[side])
    return [
        pack(">f", float(rnd(main - minimum))).hex()
        for main in acc[0]
        for minimum in acc[1]
    ]


def explain(data, items, witness, records):
    """Call only after the parent audit. Bind each case to its archived words."""
    words = data.decode("ascii").splitlines()
    calc = lru_cache(maxsize=256)(crossed)
    line = 0
    reports = []
    for i, (case, record) in enumerate(zip(items, records, strict=True)):
        start = line
        line += 1 + len(case.rows)
        need(
            audit.sha(("\n".join(words[start:line]) + "\n").encode()) == record["words"]
            and record["case"] == i,
            "unbound term analysis",
        )
        if len(case.rows) != 4:
            continue
        masks = [0] * 8
        residual = [0, 0]
        for j, row in enumerate(case.rows):
            fields = words[start + j + 1].split(" ")[2:]
            for c, w in enumerate(case.weights):
                if case.kind == "replay":
                    a, b, aa = fields[c * 3 : c * 3 + 3]
                    old = witness["rows"][4 * i + j]["words"][1]
                else:
                    a, b, aa, old = fields[c * 4 : c * 4 + 4]
                need(a == aa, "control drift")
                variants = calc(w, row)
                residual[0] += variants[0] != old
                residual[1] += variants[3] != b
                masks[sum((v != a) << k for k, v in enumerate(variants[:3]))] += 1
        reports.append(
            {"case": i, "kind": case.kind, "residual": residual, "masks": masks}
        )
    need(line + 1 == len(words), "unaligned replay")

    def summary(group):
        masks = [sum(row["masks"][k] for row in group) for k in range(8)]
        return {
            "positions": sum(masks),
            "masks": masks,
            "old_unexplained": sum(row["residual"][0] for row in group),
            "repair_unexplained": sum(row["residual"][1] for row in group),
            "mismatch_counts": [
                sum(v for k, v in enumerate(masks) if k & (1 << i)) for i in range(3)
            ],
        }

    return {
        "series": reports,
        "held": summary([t for t in reports if t["kind"] == "held"]),
        "all": summary(reports),
        "simulated": True,
        "selection": False,
    }
