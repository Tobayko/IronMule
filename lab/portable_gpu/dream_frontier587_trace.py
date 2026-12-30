"""Validate the same real inputs against three earlier reader families."""

from ironmule._experience_store import sha

from . import dream_frontier584_ir as ir
from . import dream_frontier585_views as views
from . import dream_nibble529_trace as source
from .dream_match import need

CONTROL = "dfcf8d7a4d6429888a6763b38fd96ff62ec8f3c3cb7eb55feba280a2c27dc060"
PREVIOUS = {"single": 1087, "pair": 1068}
TRANSFERS = {"single": 48, "pair": 56}
HEADER = source.HEADER
SITE = source.SITE
size = source.size
DIMENSIONS = (48, 104, 10)


def block(page, case, index, raw, baseline):
    need(
        page.kind in TRANSFERS and sha(page.program.code) == ir.PINS[page.kind],
        "unbound view",
    )
    return source.block(
        page, case, index, raw, baseline, DIMENSIONS, TRANSFERS[page.kind]
    )


def report(page, cases, answers, raw, control, old_size):
    path = page.kind
    need(
        path in TRANSFERS
        and views.slot(page) == page.sentinel
        and old_size == HEADER.size + PREVIOUS[path] * SITE.size
        and len(ir.core.changes(page)["inverse"]) == 10
        and all(
            (x.width > 8) == (path == "pair") and (not x.legacy or path == "single")
            for x in cases
        ),
        "unknown input layout",
    )
    return source.fold(
        page, cases, answers, raw, control, old_size, DIMENSIONS, TRANSFERS[path]
    )


# Matched V552 unmodified reader. No transfer or performance assumption.
RECENT = {"single": 1070, "pair": 1037}


IMMEDIATE = {"single": 1054, "pair": 1037}


def compare(page, cases, answers, raw, prior, *, predecessor=552):
    need(
        type(predecessor) is int and predecessor in (552, 570), "unverified predecessor"
    )
    sizes = RECENT if predecessor == 552 else IMMEDIATE
    need(
        page.kind in RECENT
        and sha(page.program.code) == ir.PINS[page.kind]
        and type(prior) is type(raw) is bytes
        and 0 < len(cases) == len(answers) <= 8,
        "unmatched image",
    )
    old_size = HEADER.size + SITE.size * sizes[page.kind]
    at = before = words = 0
    evidence = []
    for case, answer in zip(cases, answers, strict=True):
        count = 16 if case.width > 8 else 8
        need(
            type(answer) is bytes
            and len(answer) == case.width * 4096
            and (count == 16) == (page.kind == "pair"),
            "wrong view or width",
        )
        at += count * size(page)
        before += count * old_size
        end = at + len(answer)
        stop = before + len(answer)
        need(
            end <= len(raw)
            and stop <= len(prior)
            and raw[at:end] == prior[before:stop] == answer,
            "different paired preactivation",
        )
        words += len(answer) // 4
        evidence.append(sha(answer))
        at = end
        before = stop
    need(at == len(raw) and before == len(prior), "trailing extent")
    return {
        "words": words,
        "answers": evidence,
        "control": sha(prior),
        "current": sha(raw),
    }
