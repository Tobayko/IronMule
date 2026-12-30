"""Fail each new scale selector independently of route and memory controls."""

from __future__ import annotations

from collections import Counter

from ironmule._experience_store import sha

from . import dream_scale_host as host
from .dream_match import need


def faults(page):
    from . import dream_scale_views as view

    kind, p = page.kind, page.program
    need(kind in host.PAGES and sha(p.code) == host.PAGES[kind], "unknown page")
    unit = view.si.INST
    start = len(p.code) - len(p.entries) * unit.size
    need(p.code[:4] == view.MAGIC and start > 44, "invalid header")
    plans = []

    def edit(fault, i, field, delta, reason):
        at = start + i * unit.size
        row = list(p.row(i))
        row[field] += delta
        changed = p.code[:at] + unit.pack(*row) + p.code[at + unit.size :]
        need(
            sum(a != b for a, b in zip(p.code, changed, strict=True)) == 1,
            "compound fault",
        )
        plans.append((fault + str(i), changed, reason, i))

    for i, op in enumerate(p.entries):
        if op in ("Header", "Copy"):
            edit(op.lower(), i, -2 if op == "Header" else -1, 16, "weight-address")
        if op == "Header":
            edit("timing", i, 1, -7, "timing-predicate")
        if op == "Wait":
            edit("wait", i, 0, view.si.OPS.index("Fence") - p.row(i)[0], "body-count")
    edit("route", 40, -2, -1, "missing-pair-gate")
    if kind != "pair":
        edit("branch", 53, -2, -1, "missing-width-gate")
    for j, k in enumerate(page.physical):
        if k < 0:
            edit("sentinel", j, -2, 1, "missing-page-sentinel")
    for i, dst, src, byte in view.SITES[kind]:
        need(
            p.entries[i] == "Permute"
            and p.row(i)[4:7] == (dst, src, view.si.ZERO)
            and p.row(i)[-2] == byte,
            "selector binding",
        )
        edit("source", i, 5, 1, "scale-site")
        edit("destination", i, 4, 1, "scale-site")
        edit("byte", i, -2, 3 - 2 * byte, "scale-site")
        edit("zero", i, 6, -1, "scale-site")
        edit("predicate", i, 1, -7, "scale-site")
    extra = next(
        i for i, op in enumerate(p.entries) if op == "Permute" and not p.row(i)[-2]
    )
    edit("extra", extra, -2, 1, "scale-extra")
    plans.append(("image", b"X" + p.code[1:], "layout", -1))
    paired = kind == "pair"
    need(
        Counter(r for _, _, r, _ in plans)
        == Counter(
            {
                "weight-address": 6 if paired else 10,
                "timing-predicate": 2,
                "missing-pair-gate": 1,
                "missing-width-gate": 0 if paired else 1,
                "missing-page-sentinel": 1 if paired else 2,
                "scale-site": 10 if paired else 20,
                "scale-extra": 1,
                "body-count": 2,
                "layout": 1,
            }
        )
        and len({sha(v) for _, v, _, _ in plans}) == len(plans),
        "unexpected challenge set",
    )
    return plans
