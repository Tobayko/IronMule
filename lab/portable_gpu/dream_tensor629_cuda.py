"""Separate activation splitting, weight addressing and fragment indexing."""

import sys
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_tensor628_cuda as offset
from .dream_match import need

previous = offset.previous
build = previous.build
tensor = previous.tensor
STUDY = "55f578a4d97380fd98a794a5aab060b481ecbd8668d69b289bb3e47b2490108e"
LOAD = "f1f6082f39529949a8416c065c2896e1df6c0176025c8559b832dcc7635771d4"
BASE = "im275_fragment(threadIdx.y, threadIdx.x, pair)"
MASK = "im275_q(threadIdx.y*16+(threadIdx.x&15), 2*pair+(threadIdx.x>>4))"
SEP = "\n// ordinary consumer\n"


@dataclass(frozen=True)
class Variant:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8), "unregistered ablation"
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def cell(self):
        return offset.Variant(self.index % 4)

    @property
    def fragment(self):
        return self.index >= 4

    @property
    def src(self):
        return self.cell.src

    def wire(self):
        return {
            "matched": [self.cell.key, str(self.cell.index + 4)],
            "fragment": self.fragment,
            "mask": self.cell.unsigned,
            "multiply": self.cell.multiply,
            "source": self.src.key,
        }


def arms():
    return tuple(Variant(i) for i in range(8))


def select(prior):
    need(
        sha(encode(prior)) == STUDY
        and all(not row["preflight"] for row in prior.values()),
        "changed evidence",
    )

    def start(i):
        return prior[str(i)]["inherited"]["single"]["start"]

    def delta(j):
        return [start(i + j) - start(i) for i in range(8) if not i & j]

    observed = {
        "dual_minus_shared": delta(4),
        "mask_minus_signed": delta(2),
        "multiply_minus_predicate": delta(1),
    }
    need(
        all(i > 0 for i in delta(4))
        and all(i >= 0 for i in delta(2))
        and all(i <= 0 for i in delta(1)),
        "different prior intervention",
    )
    return {
        "order": list("04152637"),
        "conditions": {a.key: a.wire() for a in arms()},
        "selected": [],
        "observed": observed,
        "parent": STUDY,
        "service": False,
        "eligible": False,
    }


def fragments():
    words = set()
    for warp in range(8):
        for lane in range(32):
            for pair in range(4):
                r = warp * 16 + (lane & 15)
                v = 2 * pair + (lane >> 4)
                start = 32 * r + 4 * (v ^ (r & 7))
                address = (
                    8 * warp * 16
                    + 8 * (lane % 16)
                    + ((pair * 2 + lane // 16) ^ (lane % 8))
                )
                need(
                    start == 4 * address and 0 <= start <= 4092 and start not in words,
                    "different request",
                )
                words.add(start)
    need(words == set(range(0, 4096, 4)), "incomplete matrix")
    return len(words)


def proof(a):
    need(type(a) is Variant, "different change")
    # Row displacement programs have been removed. Only the activation
    # formula and lane-coordinate proof are inherited from their panel.
    p = offset.proof(a.cell)
    return {
        "activation": p["activation"],
        "mul": p["mul"],
        "shift": p["shift"],
        "slots": p["slots"],
        "fragments": fragments(),
        "service": False,
        "grant": False,
        "device": False,
    }


def parent(a, base):
    need(type(a) is Variant, "unknown ablation")
    issue = offset.parent(a.cell, base)
    s = base.decode()
    left = s.rindex(previous.TOP, 0, s.index("void im275_process("))
    body = s[left : s.index("\n#endif\ntemplate<int J>", left)]
    need(sha(body.encode()) == LOAD, "different fragment origin")
    return issue + SEP + body


def edits(a):
    p = a.cell
    src, dst = next(offset.edits(p))
    need(src == offset.DIV, "alien activation")
    yield src, dst, 1
    if p.unsigned:
        for i in range(4):
            yield (
                f"const int r=im275_writer_row(tid, {i});",
                f"const int r=((tid>>3)+{32 * i});",
                1,
            )
        yield "tid%8", "tid&7", 8
    if a.fragment:
        yield BASE, MASK, 2


def validate(s):
    parts = s.split(SEP)
    need(
        [sha(x.encode()) for x in parts] == [offset.STAGE, LOAD],
        "unexpected producer or consumer",
    )


def changes(a, before):
    validate(before)
    for src, dst, n in edits(a):
        before = tensor.replace(before, src, dst, n)
    need(
        before.count("0+odd554*144") == 3 and before.count("cp.async.cg.") == 5,
        "changed issue",
    )
    return before


def restore(a, after):
    for src, dst, n in reversed(list(edits(a))):
        after = tensor.replace(after, dst, src, n)
    validate(after)
    return after


def symbol(a):
    return "im_columns629_" + a.key


def header(a, base):
    old = previous.header(a.src, base)
    before = parent(a, base)
    fresh = changes(a, before)
    need(
        sha(old.encode()) == offset.parent_run.HEADER and restore(a, fresh) == before,
        "foreign kernel",
    )
    changeset = [
        (x, y, 1)
        for x, y in zip(before.split(SEP), fresh.split(SEP), strict=True)
        if x != y
    ]
    changeset.extend(
        (prefix + "615_" + a.src.key, prefix + "629_" + a.key, n)
        for prefix, n in (("im_fold", 2), ("im_send", 3), ("im_columns", 2))
    )
    result = old
    for src, dst, n in changeset:
        result = tensor.replace(result, src, dst, n)
    check = result
    for src, dst, n in reversed(changeset):
        check = tensor.replace(check, dst, src, n)
    need(check == old, "unaccounted diff")
    return result


def probe(a, base):
    return previous.wrapper(a, base, sys.modules[__name__], "629")


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
