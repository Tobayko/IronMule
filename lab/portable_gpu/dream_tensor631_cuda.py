"""Infer a minimum bit cover on each generic global-address input."""

import sys
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_tensor629_cuda as keep
from .dream_match import need

previous = keep.previous
tensor = keep.tensor
build = keep.build
PANEL = "fc39b6095c9d08be3798948c37fb46b3564b5e58a23bf907ebc1551b22f61903"
ORIGINAL = keep.offset.parent_run


def image(step):
    need(type(step) is int and 1 <= step <= 3, "unknown global load")
    return tuple(t // 8 + 32 * step for t in range(256))


def infer(step):
    mask = 0
    for v in image(step):
        mask |= v
    return mask


def prove(step, mask):
    need(type(mask) is int and 0 < mask < 128, "invalid row range")
    active = image(step)
    for v in active:
        need((v & mask) == v, "lost address bit")
        stripe, lane = divmod(v & mask, 8)
        gate, block = keep.offset.bases.LAYOUT.reference(v)
        need(
            gate == bool(stripe % 2) and (stripe // 2 * 8 + lane) * 8 == block,
            "different gate or block",
        )
    for bit in (1 << j for j in range(7)):
        if mask & bit:
            need(any(v & bit for v in active), "redundant row bit")
    return len(active)


@dataclass(frozen=True)
class Variant:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "unregistered effect")

    @property
    def key(self):
        return str(self.index)

    @property
    def src(self):
        return previous.Schedule(int(ORIGINAL.WINNER))

    def rows(self):
        return tuple(j for j in range(1, 4) if self.index & (1 << (j - 1)))

    def wire(self):
        return {
            "rows": [[k, infer(k)] for k in self.rows()],
            "fragment": not self.index,
            "source": self.src.key,
        }


def arms():
    return tuple(Variant(i) for i in range(8))


def select(prior):
    need(
        sha(encode(prior)) == PANEL
        and all("single_sites" in row["resource_vetoes"] for row in prior.values()),
        "missing experiment",
    )
    return {
        "order": list("01423567"),
        "conditions": {a.key: a.wire() for a in arms()},
        "selected": [],
        "parent": PANEL,
        "service": False,
        "eligible": False,
    }


def proof(a):
    need(type(a) is Variant, "unknown intervention")
    checked = sum(prove(i, infer(i)) for i in a.rows())
    return {
        "checks": checked,
        "fragments": keep.fragments(),
        "service": False,
        "grant": False,
        "device": False,
    }


def parent(a, base):
    need(type(a) is Variant, "unknown source")
    return keep.parent(keep.Variant(0), base)


def edits(a):
    if not a.index:
        yield keep.BASE, keep.MASK, 2
    for i in a.rows():
        name = f"im275_writer_row(tid, {i})"
        start = "x,x_gate,offset_x+(kb0-odd554),"
        yield (
            start + name + ",stride_row_x",
            start + f"({name}&{infer(i)}),stride_row_x",
            1,
        )


def modify(s, pieces, *, inverse=False):
    for x, y, n in pieces:
        old, new = (y, x) if inverse else (x, y)
        s = tensor.replace(s, old, new, n)
    return s


def changes(a, before):
    keep.validate(before)
    return modify(before, edits(a))


def restore(a, after):
    old = modify(after, reversed(list(edits(a))), inverse=True)
    keep.validate(old)
    return old


def symbol(a):
    return "im_columns631_" + a.key


def lower(a, base, maker, number):
    ancestor = previous.header(a.src, base)
    before = maker.parent(a, base)
    fresh = maker.changes(a, before)
    need(
        sha(ancestor.encode()) == ORIGINAL.HEADER and maker.restore(a, fresh) == before,
        "foreign kernel",
    )
    delta = [
        (x, y, 1)
        for x, y in zip(before.split(keep.SEP), fresh.split(keep.SEP), strict=True)
        if x != y
    ]
    delta.extend(
        (prefix + "615_" + a.src.key, prefix + number + "_" + a.key, n)
        for prefix, n in (("im_fold", 2), ("im_send", 3), ("im_columns", 2))
    )
    result = modify(ancestor, delta)
    need(modify(result, reversed(delta), inverse=True) == ancestor, "unaccounted diff")
    return result


def header(a, base):
    return lower(a, base, sys.modules[__name__], "631")


def probe(a, base):
    return previous.wrapper(a, base, sys.modules[__name__], "631")


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
