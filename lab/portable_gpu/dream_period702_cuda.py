"""Emit an SM86 Q4_K private reader. Only global address sources may change.

No dispatch or install entry point. The resident variant is compatible with
its declared two-block permutation only. Unpacked allocation is control-only.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache

from ironmule import expert_packet_reader as ir
from ironmule._experience_store import encode, sha

from . import dream_stripes657_cuda as prior
from .dream_match import need

BASE = prior.BASE
ASSIGN = "            const auto *from=p->qs+16*(tid%8);"
COMMIT = "            int *to=tile_x+im275_q(r, tid%8);\n            const unsigned shared=static_cast<unsigned>(__cvta_generic_to_shared(to));"
LOAD = '            asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [@];" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "l"(from293) : "memory");'
COPY = '            asm volatile("cp.async.cg.shared.global [%0], [@], 16;"\n                         :: "r"(shared), "l"(from)~ : "memory");'
STAMP = "// im702_source_"
DENY = {"device": False, "service": False, "grant": False, "eligible": False}


@lru_cache(maxsize=1)
def _programs():
    return ir.panel()


@dataclass(frozen=True, slots=True)
class Variant:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8),
            "unregistered period reader",
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def program(self):
        return _programs()[self.index]

    def wire(self):
        return {
            "index": self.index,
            "control": self.index < 2,
            "program": self.program.verify(),
            "reader": self.program.identity,
            "ordinary_only": self.index < 2,
        }


def arms():
    return tuple(map(Variant, range(8)))


def select(previous):
    need(sha(encode(previous)) == prior.SCOPE, "unbound compiler parent")
    return {
        "parent": prior.SCOPE,
        "header": BASE,
        "order": list("01234567"),
        "fixed": list("01"),
        "conditions": {a.key: a.wire() for a in arms()},
        "selected": [],
        "preferred": "4",
        "pairs": [["2", "3"], ["4", "5"], ["6", "7"]],
        **DENY,
    }


def symbol(a):
    return "im_columns702_" + a.key


def parent(a, base):
    need(type(a) is Variant, "invalid variant")
    return prior.parent(prior.Variant(0), base)


def _literal(first, second):
    return str(first) if first == second else f"(odd554?{second}:{first})"


def _copy(literal):
    addr = "%1" if literal is None else "%1+%2"
    arg = "" if literal is None else ', "n"(' + literal + ")"
    return COPY.replace("@", addr).replace("~", arg)


def _data(reader, group):
    site = "first" if group == 0 else "paired" if group == 7 else "follower"
    left, right = reader.offsets(site)
    base = prior._old(group)
    need(
        base.endswith(ASSIGN) and left.paired_base == right.paired_base,
        "packet statement",
    )
    before = "\n".join(
        (base, COMMIT, _copy("0+odd554*144" if site == "follower" else None))
    )
    address = base.removesuffix(ASSIGN)
    if left.paired_base and site != "follower":
        need(address.count("kb0") == 1, "K origin")
        address = address.replace("kb0", "(kb0-odd554)")
    add = _literal(left.address, right.address)
    load = _literal(left.literal, right.literal)
    lane = f"            const auto *from=reinterpret_cast<const unsigned char *>(p)+{add}+16*(tid%8); {STAMP}{group}"
    after = "\n".join((address + lane, COMMIT, _copy(None if load == "0" else load)))
    return before, after, prior.PARTS[group]


def _fetch(bytes_):
    return LOAD.replace("@", "%4" if not bytes_ else f"%4+{bytes_}")


def _meta(reader, group, phase):
    row = prior._old(group)
    suffix = ""
    if group in (10, 11):
        name = "im440_issue" if group == 10 else "im_send631_7"
        suffix = f"\n        {name}<{phase}>("
    before = row + "\n" + _fetch(144 if group == 9 else 0) + suffix
    if group != 9:
        need(row.count("kb0") == 1, "header origin")
        row = row.replace("kb0", "index459")
    step = reader.offsets("meta")[phase]
    need(step.paired_base and step.address == 0, "header displacement")
    after = row + f" {STAMP}{group}_{phase}\n" + _fetch(step.literal) + suffix
    return before, after, 1


def edits(a):
    need(type(a) is Variant, "unregistered reader")
    if a.index:
        for i in range(8):
            yield _data(a.program, i)
        for group in range(8, 12):
            for phase in (group - 8,) if group <= 9 else (0, 1):
                yield _meta(a.program, group, phase)
        yield (
            "IM275_FN void im480_issue(",
            "template<int odd554>\nIM275_FN void im480_issue(",
            1,
        )
        for phase, tail in enumerate(("y+origin577*36,0", "y,origin577")):
            call = "im480_issue(x,x_gate,offset_x," + tail + ","
            yield call, call.replace("issue(", f"issue<{phase}>("), 1
    yield "im_send631_7", "im_send702_" + a.key, 3
    yield "im_fold631_7", "im_fold702_" + a.key, 2
    yield "im_columns631_7", symbol(a), 2


def restore(a, after):
    original = prior.operation.modify(after, reversed(list(edits(a))), inverse=True)
    need(sha(original.encode()) == BASE, "unaccounted device change")
    return original


def changes(a, before):
    need(
        type(before) is str and sha(before.encode()) == BASE,
        "different compiler parent",
    )
    after = prior.operation.modify(before, edits(a))
    need(
        restore(a, after) == before and after.count(STAMP) == (15 if a.index else 0),
        "incomplete period mapping",
    )
    return after


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return prior.previous.wrapper(a, base, sys.modules[__name__], "702")


def prepare(base, stock, raw):
    return prior.build.prepare(base, stock, raw, sys.modules[__name__])


def proof(a):
    need(type(a) is Variant, "reader evidence")
    from . import dream_period702_decode as witness

    return {**witness.examine(a), "changes": sha(encode(list(edits(a)))), **DENY}
