"""Assign half and plane ownership independently in the second header."""

import sys
from dataclasses import dataclass

from ironmule import expert_header_tile as discovery
from ironmule._experience_store import encode, sha

from . import dream_tensor612_header as previous
from .dream_match import need

tensor = previous.tensor
build = previous.build
PREV = previous.Fetch(2)
ODD = "        const int kb0=index459+1;"


@dataclass(frozen=True)
class Owner:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8), "unregistered supplier"
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def flip(self):
        return self.index // 2

    @property
    def mask(self):
        return (3, 6)[self.index % 2]

    def wire(self):
        return {"source": PREV.key, "second_mask": self.mask, "swap": self.flip}


def arms():
    return tuple(Owner(k) for k in range(8))


def select(prior):
    need(
        set(prior) == set("01234567")
        and all(
            row["resource_vetoes"] == ["fold_lead"]
            and not row["eligible"]
            and not row["preflight"]
            and not row["service"]
            for row in prior.values()
        )
        and all(prior[str(i)]["code"] == prior[str(i + 4)]["code"] for i in range(4)),
        "different control",
    )
    steps = [prior[str(i)]["inherited"]["fold"]["timing"]["steps"] for i in range(4)]
    rank = sorted(range(4), key=lambda j: -steps[j][0]["delta"])
    identity = rank[0]
    runner = sorted(rank[1:], key=lambda j: -steps[j][1]["delta"])[:2]
    need(
        str(identity) == PREV.key
        and [previous.Fetch(i).mask for i in runner] == [3, 6]
        and steps[identity][0]["delta"] >= 25
        and steps[identity][1]["delta"] == 20,
        "changed repair targets",
    )
    return {
        "selected": [PREV.key],
        "conditions": {p.key: p.wire() for p in arms()},
        "order": list("01234567"),
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def owner(a, bank, g):
    need(
        type(a) is Owner
        and type(bank) is type(g) is int
        and bank in (0, 1)
        and g in range(8),
        "unknown supplier",
    )
    return (2 * bank + g // 4) ^ a.flip


def proof(a, *, fault=None):
    need(a.mask in discovery.coefficient_masks(), "unverified expansion")
    cells = []
    for base in range(0, 256, 4):
        used = set()
        for plane in range(2):
            for g in range(8):
                pick = owner(a, plane, g)
                if (plane, g) == fault:
                    pick ^= 1
                tid = base + pick
                bank, index = discovery.program().evaluate(tid)
                actual_plane = bank ^ (a.flip >> 1)
                actual_group = 4 * ((tid & 1) ^ (a.flip & 1)) + (g & 3)
                need(
                    actual_plane == plane
                    and actual_group == g
                    and index == (base // 4) * 8
                    and tid // 4 == base // 4,
                    "wrong weight, half or lane",
                )
                used.add((tid, g & 3))
                cells.append([plane, g, tid, index])
        need(len(used) == 16, "dropped supplier")
    return {"cells": sha(encode(cells)), "slots": len(cells), "suppliers": a.flip}


def parent(a, base):
    need(type(a) is Owner, "foreign intervention")
    return previous.changes(PREV, previous.parent(PREV, base))


def _edits(a):
    rows = [("(9u >>", f"({a.mask}u >>", 5)]
    if a.flip & 1:
        rows.append(("half_index=tid%2;", "half_index=(tid%2)^1;", 1))
    if a.flip & 2:
        rows.append(("(tid&2)?x_gate:x", "(tid&2)?x:x_gate", 1))
    if a.flip:
        for i in range(2):
            before = f"({2 * i}+(g>>2))"
            after = f"({owner(a, i, 0)}^(g>>2))"
            rows.append((before, after, 3))
    return rows


def adjust(a, body, back):
    need(body.count(ODD) == 1, "unknown iteration")
    front, last = body.split(ODD)
    edits = _edits(a)
    for old, new, n in reversed(edits) if back else edits:
        last = tensor.replace(last, new if back else old, old if back else new, n)
    return front + ODD + last


def changes(a, before):
    return adjust(a, before, False)


def restore(a, after):
    return adjust(a, after, True)


def symbol(a):
    return "im_columns613_" + a.key


def header(a, base):
    old = previous.header(PREV, base)
    before = parent(a, base)
    fresh = changes(a, before)
    need(restore(a, fresh) == before, "foreign intervention")
    name = "im_fold612_" + PREV.key

    def rename(body):
        return tensor.replace(body, tensor.Fold(0).process, name)

    body = tensor.replace(old, rename(before), rename(fresh))
    body = tensor.replace(body, name, "im_fold613_" + a.key, 2)
    return tensor.replace(body, previous.symbol(PREV), symbol(a), 2)


def probe(a, base):
    from . import dream_pairs483_screen as old

    source = header(a, base)
    first = "#ifdef " + tensor.cu.MARKER + "\n"
    section = source[
        source.index(first) + len(first) : source.index("\n#endif\nstruct mmq_args {")
    ]
    name = old.symbol("tg")
    code = old.wrap(tensor.replace(section, symbol(a), name), "tg")
    suffix = "_z613" + a.key
    result = (
        tensor.replace(code, name, symbol(a), 2)
        .replace("inspect483_tg", "inspect613_" + a.key)
        .replace("_stg", suffix)
    )
    need(result.replace(suffix, "").startswith(section), "changed probe")
    return result


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
