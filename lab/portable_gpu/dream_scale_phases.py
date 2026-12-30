"""Compile branch- and phase-specific Q4_K scale extraction programs.

Choose ingredients from the failed uniform interventions. Separate the two
unrolled iterations of the paired branch to test register pressure. The
caller can build source and its inverse. Neither can start a GPU.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import lru_cache

from ironmule._experience_store import sha

from . import dream_scale_feedback as feedback
from . import dream_scale_unit as unit
from .dream_match import need

parent_program = unit.original
DENY = unit.DENY
BASE = unit.BASE
MIDDLE = "\n#pragma unroll\n            for (int l=0; l<4; ++l) {\n"
ORDER = ("2", "6", "7", "1", "3")


@lru_cache(maxsize=1)
def _selections(evidence):
    result = feedback.learn(evidence)
    pair, single, fold = (result["masks"][n]["mask"] for n in feedback.MODES)
    bits = tuple(bit for bit in (1, 2, 4) if pair & bit)
    need(len(bits) == 2, "wrong ablation size")
    tail = (single, single, fold, fold)
    return (
        (0,) * 6,
        (pair, pair) + tail,
        (0, pair) + tail,
        (pair, 0) + tail,
        (0, 0) + tail,
        (0, pair, 0, 0, 0, 0),
        (0, pair ^ bits[0]) + tail,
        (0, pair ^ bits[1]) + tail,
    )


@dataclass(frozen=True, slots=True)
class Variant:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "unknown study")

    @property
    def key(self):
        return str(self.index)

    @property
    def masks(self):
        return _selections(feedback.DATA.read_bytes())[self.index]

    def wire(self):
        return {
            "index": self.index,
            "masks": list(self.masks),
            "ingredients": feedback.PIN,
            "origin": BASE,
            **DENY,
        }


def arms():
    return tuple(map(Variant, range(8)))


def symbol(a):
    need(type(a) is Variant, "wrong program")
    return "im_columns795_" + a.key


def parent(a, base):
    need(type(a) is Variant, "wrong program")
    return unit.parent(parent_program.Variant(0), base)


def block(mask):
    variant = parent_program.Variant(mask)
    pair = parent_program.INTACT if mask & 4 else parent_program.SPLIT
    codes = parent_program._code(variant) if mask & 3 else parent_program.COEFFICIENTS
    return pair + MIDDLE + codes + "\n"


def _bind(a, text, inverse):
    need(type(a) is Variant and type(text) is str, "bad phase input")
    blocks = tuple(block(i) for i in range(8))
    need(len(set(blocks)) == 8, "overlapping source alphabet")
    pattern = re.compile("|".join(map(re.escape, blocks)))
    sites = list(pattern.finditer(text))
    masks = a.masks
    need(
        len(sites) == 6
        and tuple(blocks.index(m[0]) for m in sites)
        == (masks if inverse else (0,) * 6),
        "crossed scale phases",
    )
    pieces = []
    pos = 0
    for m, index in zip(sites, masks, strict=True):
        pieces.extend((text[pos : m.start()], blocks[0 if inverse else index]))
        pos = m.end()
    pieces.append(text[pos:])
    rename = (
        ("im_send631_7", "im_send795_" + a.key, 3),
        ("im_fold631_7", "im_fold795_" + a.key, 2),
        ("im_columns631_7", symbol(a), 2),
    )
    return parent_program.basis.operation.modify(
        "".join(pieces), rename, inverse=inverse
    )


def restore(a, text):
    before = _bind(a, text, True)
    need(sha(before.encode()) == BASE, "unknown source operation")
    return before


def changes(a, before):
    need(type(before) is str and sha(before.encode()) == BASE, "untrusted source")
    after = _bind(a, before, False)
    need(restore(a, after) == before, "irreversible scale operation")
    return after


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return parent_program.basis.previous.wrapper(a, base, sys.modules[__name__], "795")


def prepare(base, stock, raw):
    from . import dream_pairs480_build as pipeline

    sources, recipe, info = parent_program.basis.build.prepare(
        base, stock, raw, sys.modules[__name__]
    )
    text = sources[pipeline.INSTANTIATION].decode()
    for a in arms():
        for name, calls in (("send", 2), ("fold", 1)):
            label = f"im_{name}795_{a.key}"
            need(
                text.count("void " + label + "(") == 1
                and text.count(label + "<") == calls,
                "helper collision",
            )
    return sources, recipe, info
