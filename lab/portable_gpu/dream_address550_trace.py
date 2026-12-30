"""Keep the archived per-instruction and two-plane reference on both views."""

from ironmule._experience_store import sha

from . import dream_address544_ir as ir
from . import dream_address548_views as views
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
