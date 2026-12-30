"""Reduce repeated header addressing and reschedule independent half expansions."""

import sys
from dataclasses import dataclass

from ironmule import expert_header_tile as discovery
from ironmule._experience_store import encode, sha

from . import dream_tensor610_cuda as tensor
from . import dream_tensor612_build as build
from .dream_match import need

READ = '            const int r=im418_writer(tid), half_index=tid%2;\n            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(\n                x,x_gate,offset_x+kb0,r,stride_row_x);\n            unsigned w0, w1, w2, w3;\n            const auto *from293=reinterpret_cast<const char *>(p);\n            asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "l"(from293) : "memory");'
PREV = tensor.Fold(0)


@dataclass(frozen=True)
class Fetch:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8),
            "unregistered address intervention",
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def mask(self):
        return discovery.coefficient_masks()[self.index % 4]

    @property
    def adjacent(self):
        return self.index >= 4

    def wire(self):
        return {"source": "0", "mask": self.mask, "adjacent": self.adjacent}


def arms():
    return tuple(Fetch(i) for i in range(8))


def select(prior):
    need(
        set(prior) == set("01234567")
        and all(
            "fold_lead" in row["resource_vetoes"]
            and not row["eligible"]
            and not row["preflight"]
            and not row["service"]
            for row in prior.values()
        )
        and prior["0"]["resource_vetoes"] == ["fold_lead"]
        and prior["0"]["inherited"]["fold"]["timing"]["lead"] == 18,
        "different control",
    )
    return {
        "selected": ["0"],
        "conditions": {p.key: p.wire() for p in arms()},
        "order": list("04152637"),
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def proof():
    p = discovery.program()
    need(p.bit == 1 and p.terms == ((252, 1),), "different derived layout")
    # The entire index is the sum of three independent components.
    # Prove each before adding, then verify the extreme sum fits int32.
    origin = set()
    cells = []
    for expert in range(256):
        for block in range(8):
            origin.add((expert * 512 + block * 64) * 8)
    need(origin == set(range(0, 1048576, 512)), "unverified expert origins")
    for tid in range(256):
        row = ((tid & 28) >> 2) | ((tid & 224) >> 1) | ((tid & 2) << 2)
        gate, index = p.evaluate(tid)
        need(
            gate == (row // 8) % 2 and index == (row // 16 * 8 + row % 8) * 8,
            "different projected row",
        )
        for even in range(0, 8, 2):
            for odd in range(2):
                k = even + odd
                need(
                    (index + k) * 144 == (index + even) * 144 + odd * 144
                    and 0 <= index + k < 512,
                    "wrong displacement",
                )
                cells.append([tid, gate, index, k])
    end = max(origin) + 511
    need(end == 1048575 and (end + 1) * 144 < 2**31, "index overflow")
    return {
        "cells": sha(encode(cells)),
        "origins": len(origin),
        "sites": len(cells),
        "addresses": len(origin) * len(cells),
        "limit": end,
        "masks": list(discovery.coefficient_masks()),
    }


def _address(a, odd):
    need(type(a) is Fetch and type(odd) is int and odd in (0, 1), "unexpected block")
    p = discovery.program()
    terms = []
    for mask, shift in p.terms:
        op = "<<" if shift >= 0 else ">>"
        terms.append(f"((tid&{mask}){op}{abs(shift)})")
    expr = "+".join(terms)
    suffix = "index459" if a.adjacent and odd else "kb0"
    pointer = f"reinterpret_cast<const block_q4_K *>((tid&{1 << p.bit})?x_gate:x)+(offset_x+{expr}+{suffix})"
    s = READ[READ.index("            unsigned w0") :]
    if a.adjacent and odd:
        s = tensor.replace(s, "[%4];", "[%4+144];")
    return (
        f"            const int half_index=tid%2;\n            const auto *p={pointer};\n"
        + s
    )


def parent(a, base):
    need(type(a) is Fetch, "unapproved fetch")
    return tensor.body(base, PREV)


def changes(a, before):
    need(before.count(READ) == 2 and before.count("(3u >>") == 10, "foreign header")
    parts = before.split(READ)
    node = parts[0] + _address(a, 0) + parts[1] + _address(a, 1) + parts[2]
    node = node.replace("(3u >>", f"({a.mask}u >>")
    need(
        node.count("ld.global.v4.u32") == 2
        and node.count("[%4+144]") == int(a.adjacent),
        "misbound address read",
    )
    return node


def restore(a, after):
    left, right = after.split("        const int kb0=index459+1;")
    node = (
        tensor.replace(left, _address(a, 0), READ)
        + "        const int kb0=index459+1;"
        + tensor.replace(right, _address(a, 1), READ)
    )
    need(node.count(f"({a.mask}u >>") == 10, "lost scale path")
    return node.replace(f"({a.mask}u >>", "(3u >>")


def symbol(a):
    return "im_columns612_" + a.key


def _source(a, base, probe):
    old = tensor.probe(base, PREV) if probe else tensor.header(base, PREV)
    before = parent(a, base)
    fresh = changes(a, before)
    need(restore(a, fresh) == before, "foreign source modification")
    if probe:
        from . import dream_pairs483_screen as original

        def mark(word):
            return word[0] + "_z6100"

        before = original.WORDS.sub(mark, before)
        fresh = original.WORDS.sub(mark, fresh)
    new = tensor.replace(old, before, fresh)
    items = [(PREV.process, "im_fold612_" + a.key), (PREV.entry, symbol(a))]
    if probe:
        items += [("inspect610_0", "inspect612_" + a.key), ("_z6100", "_z612" + a.key)]
    for src, dst in items:
        need(src in new and dst not in new, "conflicting kernel label")
        new = new.replace(src, dst)
    check = new
    for src, dst in reversed(items):
        check = check.replace(dst, src)
    need(tensor.replace(check, fresh, before) == old, "irreversible intervention")
    return new


def header(a, base):
    return _source(a, base, False)


def probe(a, base):
    return _source(a, base, True)


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
