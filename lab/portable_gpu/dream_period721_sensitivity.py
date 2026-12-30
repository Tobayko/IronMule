"""Prespecified single-fault challenges for the paired host program."""

from __future__ import annotations

from collections import Counter

from ironmule._experience_store import sha

from . import dream_period719_host as host
from .dream_match import need


def faults(page):
    """Disturb each read independently and leave every other encoded site fixed."""
    p = page.program
    need(
        page.kind in host.PAGES and sha(p.code) == host.PAGES[page.kind], "unknown page"
    )
    unit = host.reader.si.INST
    size = unit.size
    start = len(p.code) - len(p.entries) * size
    need(p.code[:4] == host.reader.MAGIC and start > 44, "invalid program")

    def modify(i, field, delta):
        at = start + size * i
        row = list(unit.unpack_from(p.code, at))
        row[field] += delta
        updated = p.code[:at] + unit.pack(*row) + p.code[at + size :]
        need(
            sum(a != b for a, b in zip(p.code, updated, strict=True)) == 1,
            "not an isolated operand",
        )
        return updated

    plans = []
    for i, op in enumerate(p.entries):
        if op in ("Header", "Copy"):
            field = -2 if op == "Header" else -1
            plans.append(
                (op.lower() + str(i), modify(i, field, 16), "weight-address", i)
            )
        if op == "Header":
            need(p.row(i)[1] == host.reader.si.TRUE, "wrong predicate")
            plans.append(("timing" + str(i), modify(i, 1, -7), "timing-predicate", i))
    plans.append(("route", modify(40, -2, -1), "missing-pair-gate", 40))
    if page.kind != "pair":
        plans.append(("branch", modify(53, -2, -1), "missing-width-gate", 53))
    for j, k in enumerate(page.physical):
        if k < 0:
            plans.append(
                ("sentinel" + str(j), modify(j, -2, 1), "missing-page-sentinel", j)
            )
    counts = Counter(r for _, _, r, _ in plans)
    paired = page.kind == "pair"
    need(
        counts
        == Counter(
            {
                "weight-address": 6 if paired else 10,
                "timing-predicate": 2,
                "missing-pair-gate": 1,
                "missing-width-gate": 0 if paired else 1,
                "missing-page-sentinel": 1 if paired else 2,
            }
        ),
        "missing intervention",
    )
    need(len({sha(v) for _, v, _, _ in plans}) == len(plans), "duplicate challenge")
    return plans
