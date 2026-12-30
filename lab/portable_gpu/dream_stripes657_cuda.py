"""Synthesize a layout-specific SM86 reader for an offline packed plane.

Only address producers, the symbol and immediate displacements are editable.
A source transformation needs a complete inverse to a pinned input. This
module cannot launch or install either the compiled reader or the packer.
"""

import sys
from dataclasses import dataclass
from functools import lru_cache

from ironmule import expert_stripe_device as device
from ironmule._experience_store import encode, sha

from . import dream_occupancy646_full as expanded
from . import dream_stripes656_host as packer
from .dream_match import need

operation = expanded.parent.coder
previous = operation.previous
build = operation.build
BASE = "0d9e6116f500a3c374facf24c5cda9821c2ba612f0281450474135df0ea5484a"
SCOPE = "b571d9a8ffb61cf3d7252fd172ca317250e62df1647faf44e61bf21162e53639"
COPY_MASK = (0, 63, 95, 127)
PARTS = (2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2)


def options():
    layout = packer.layout
    return packer.program.panel(tuple(v for v in layout.candidates() if v.rows >= 8))


@dataclass(frozen=True, slots=True)
class Variant:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8), "unknown packed layout"
        )

    @property
    def shape(self):
        return options()[self.index]

    @property
    def key(self):
        return str(self.index)

    def wire(self):
        return {
            "shape": self.shape.wire(),
            "layout": self.shape.identity(),
            "proof": packer.program.program(self.shape)[2],
        }


def arms():
    return tuple(map(Variant, range(8)))


def select(prior):
    need(
        sha(encode(prior)) == SCOPE and prior["7"]["code"] == expanded.parent.BODY,
        "foreign or unqualified compiler parent",
    )
    return {
        "order": list("20316475"),
        "conditions": {a.key: a.wire() for a in arms()},
        "selected": [],
        "parent": SCOPE,
        "minimum": 4,
        "predicted": "2",
        "depth_comparisons": 6,
        "service": False,
        "eligible": False,
    }


def symbol(a):
    return "im_stripes657_" + a.key


def parent(a, base):
    need(type(a) is Variant and type(base) is bytes, "invalid branch")
    data = operation.header(operation.Variant(7), base).encode()
    origin = expanded.header(expanded.capacity.Bound(4, 4), data)
    need(sha(origin) == BASE, "different literal")
    return origin.decode()


def _old(group):
    if 1 <= group <= 6:
        step = (group - 1) % 3 + 1
        ref = f"im275_writer_row(tid, {step})"
        if group <= 3:
            ref = f"({ref}&{COPY_MASK[step]})"
        return (
            "            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(\n"
            f"                x,x_gate,offset_x+(kb0-odd554),{ref},stride_row_x);\n"
            "            const auto *from=p->qs+16*(tid%8);"
        )
    return {
        0: "            const auto *p=reinterpret_cast<const block_q4_K *>((r&8)?x_gate:x)+((offset_x+((r&7)<<3)+((r&112)<<2))+kb0);\n            const auto *from=p->qs+16*(tid%8);",
        7: "            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(\n                x,x_gate,offset_x+kb0,r,stride_row_x);\n            const auto *from=p->qs+16*(tid%8);",
        8: "            const auto *p=reinterpret_cast<const block_q4_K *>((r&8)?x_gate:x)+(offset_x|kb0|((r&7)<<3)|((r&48)<<2));\n            unsigned w0, w1, w2, w3;\n            const auto *from293=reinterpret_cast<const char *>(p);",
        9: "            const auto *p=reinterpret_cast<const block_q4_K *>((r&8)?x_gate:x)+(offset_x|index459|((r&7)<<3)|((r&48)<<2));\n            unsigned w0, w1, w2, w3;\n            const auto *from293=reinterpret_cast<const char *>(p);",
        10: "            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(\n                x,x_gate,offset_x+kb0,r,stride_row_x);\n            unsigned w0, w1, w2, w3;\n            const auto *from293=reinterpret_cast<const char *>(p);",
        11: "            const auto *p=reinterpret_cast<const block_q4_K *>((tid&2)?x_gate:x)+(offset_x+((tid&252)<<1)+kb0);\n            unsigned w0, w1, w2, w3;\n            const auto *from293=reinterpret_cast<const char *>(p);",
    }[group]


def _new(a, group):
    need(type(group) is int and group in range(12), "unknown expression")
    head = group >= 8
    pair = group in (7, 8, 9)
    path = device.Path(a.shape, head, pair)
    row = "((r&7)|((r&48)>>1))" if pair else "((r&7)|((r&112)>>1))"
    choose = "(r&8)"
    if group == 11:
        row, choose = "(tid>>2)", "(tid&2)"
    depth = "(kb0-odd554)" if 1 <= group <= 6 else "index459" if group == 9 else "kb0"
    code = path.cuda(row, depth)
    start = "            unsigned w0, w1, w2, w3;\n" if head else ""
    lane = "" if head else " + static_cast<unsigned>((tid&7))*16u"
    need(not lane or code.endswith(lane), "payload lane lost")
    name = "from293" if head else "from"
    return (
        start
        + f"            const auto *{name}=({choose}?x_gate:x)+({code}); // q4 stripe source {group}"
    )


def edits(a):
    need(type(a) is Variant, "unknown stripe")
    for group, n in enumerate(PARTS):
        yield _old(group), _new(a, group), n
    h, q = a.shape.odd_bytes
    yield "[%4+144];", f"[%4+{h}];", 1
    yield "odd554*144)", f"odd554*{q})", 6
    yield "im_send631_7", "im_send657_" + a.key, 3
    yield "im_fold631_7", "im_fold657_" + a.key, 2
    yield "im_columns631_7", symbol(a), 2


def restore(a, after):
    old = operation.modify(after, reversed(list(edits(a))), inverse=True)
    need(sha(old.encode()) == BASE, "unaccounted change outside address program")
    return old


def changes(a, before):
    need(type(before) is str and sha(before.encode()) == BASE, "foreign parent")
    after = operation.modify(before, edits(a))
    need(
        restore(a, after) == before and after.count("// q4 stripe source ") == 15,
        "incomplete operation",
    )
    return after


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return previous.wrapper(a, base, sys.modules[__name__], "657")


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])


@lru_cache(maxsize=8)
def _resolved(a):
    return tuple(
        device.prove(device.Path(a.shape, h, p))
        for p in (False, True)
        for h in (True, False)
    )


def proof(a):
    need(type(a) is Variant, "foreign candidate")
    fields = _resolved(a)
    totals = sum(v["logical"] for v in fields)
    need(
        totals == 2 * 256 * 36864 and all(v["stride"] == 589824 for v in fields),
        "missing plane",
    )
    return dict(
        logical_addresses=totals,
        geometry=sha(encode(fields)),
        equations=sha(encode(list(edits(a)))),
        program=a.wire(),
        **packer.SHADOW,
    )
