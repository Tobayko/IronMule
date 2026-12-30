"""Choose and lower independent producer orders from the V614 failure data."""

import re
import sys
from dataclasses import dataclass

from ironmule import expert_issue_order as plan
from ironmule._experience_store import encode, sha

from . import dream_tensor614_cuda as previous
from .dream_match import need

tensor = previous.tensor
build = previous.build
STAGE = "    if (v < "
TID = "        const int tid = threadIdx.y*32 + threadIdx.x;\n"
COMMIT = '        asm volatile("cp.async.commit_group;" ::: "memory");'
TOP = "template <ggml_type type, int J, bool fallback"
SLOTS = (0, 4)


@dataclass(frozen=True)
class Schedule:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8),
            "unregistered transfer intervention",
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def src(self):
        return previous.Compact(SLOTS[self.index // 4])

    @property
    def schedule(self):
        return plan.schedules()[self.index % 4]

    def wire(self):
        return {
            "source": self.src.key,
            "issue": list(self.schedule),
            "capacity": self.src.width,
        }


def arms():
    return tuple(Schedule(j) for j in range(8))


def select(prior):
    need(
        set(prior) == set("01234567")
        and all(
            row["resource_vetoes"] == ["fold_lead"]
            and not row["eligible"]
            and not row["preflight"]
            and not row["service"]
            for row in prior.values()
        ),
        "different preflight",
    )

    def score(i):
        f = prior[str(i)]["inherited"]["fold"]
        return -f["timing"]["lead"], f["sites"], i

    roots = [min(range(lo, lo + 4), key=score) for lo in (0, 4)]
    need(
        tuple(roots) == SLOTS
        and all(
            prior[str(i)]["inherited"]["fold"]["timing"]["steps"][0]["delta"] >= 25
            for i in roots
        ),
        "unexpected repair target",
    )
    return {
        "selected": list(map(str, roots)),
        "order": list("04152637"),
        "conditions": {p.key: p.wire() for p in arms()},
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def proof(a):
    need(type(a) is Schedule, "foreign order")
    p = a.src
    before = previous.packets.prove(p.layout)
    digests = []
    for live in (1, 2):
        a0 = plan.footprint(p.width, live, plan.BASE)
        a1 = plan.footprint(p.width, live, a.schedule)
        need(a0 == a1, "different footprint")
        digests.append(sha(encode(a1)))
    return {
        "stage": before,
        "footprints": digests,
        "transfers": 1024 + p.width * 18,
        "schedule": list(a.schedule),
        "eligible": False,
    }


def parent(a, base):
    need(type(a) is Schedule, "unapproved order")
    p = a.src
    return previous.changes(p, previous.parent(p, base))


def split(text, order):
    plan.check(order)
    i = text.index(STAGE)
    j = text.index(TID)
    k = text.index(COMMIT)
    need(i < j < k, "non-original stage")
    raw = text[j + len(TID) : k]
    starts = [
        m.start()
        for m in re.finditer(
            r"        \{\n            const int r=im275_writer_row", raw
        )
    ]
    need(len(starts) == 4 and starts[0] == 0 and order == plan.BASE, "bad stage shape")
    chunks = [
        raw[x:y] for x, y in zip(starts, [*starts[1:], len(raw)], strict=True)
    ] + [text[i:j]]
    for s, block in enumerate(chunks[:4]):
        need(
            block.startswith(
                "        {\n            const int r=im275_writer_row(tid, "
                + str(s)
                + ");"
            )
            and block.endswith("        }\n")
            and block.count("cp.async.cg.") == 1,
            "lost weight",
        )
    need(
        chunks[4].count("cp.async.cg.") == 1 and chunks[4].endswith("    }\n"),
        "lost activation",
    )
    return chunks


def changes(a, before):
    chunks = split(before, plan.BASE)
    result = tensor.replace(
        before,
        chunks[4] + TID + "".join(chunks[:4]),
        TID + "".join(chunks[j] for j in a.schedule),
    )
    return result


def restore(a, after):
    i = after.index(TID) + len(TID)
    k = after.index(COMMIT)
    need(i < k and after.count(COMMIT) == 1, "unknown producer")
    raw = after[i:k]
    starts = [
        m.start()
        for m in re.finditer(
            r"        \{\n            const int r=im275_writer_row|    if \(v < ", raw
        )
    ]
    need(len(starts) == 5 and starts[0] == 0, "unregistered copy shape")
    chunks = {
        s: raw[x:y]
        for s, x, y in zip(a.schedule, starts, starts[1:] + [len(raw)], strict=True)
    }
    before = tensor.replace(
        after, TID + raw, chunks[4] + TID + "".join(chunks[j] for j in range(4))
    )
    need(changes(a, before) == after, "unrecognized schedule")
    return before


def symbol(a):
    return "im_columns615_" + a.key


def transform(a, base, maker, ancestor, number, prior):
    p = a.src
    old = ancestor.header(p, base)
    before = maker.parent(a, base)
    fresh = maker.changes(a, before)
    need(maker.restore(a, fresh) == before, "foreign intervention")

    def regions(s):
        need(s.count(TOP) == 1, "unknown fold")
        q = s.index(TOP)
        return s[:q], s[q:]

    edits = [
        (u, v, 1)
        for u, v in zip(regions(before), regions(fresh), strict=True)
        if u != v
    ]
    for prefix, n in (("im_fold", 2), ("im_send", 3), ("im_columns", 2)):
        edits.append((prefix + prior + "_" + p.key, prefix + number + "_" + a.key, n))
    result = old
    for src, dst, n in edits:
        result = tensor.replace(result, src, dst, n)
    check = result
    for src, dst, n in reversed(edits):
        check = tensor.replace(check, dst, src, n)
    need(check == old, "unrecognized source")
    return result


def header(a, base):
    return transform(a, base, sys.modules[__name__], previous, "615", "614")


def wrapper(a, base, maker, number):
    from . import dream_pairs483_screen as old

    source = maker.header(a, base)
    first = "#ifdef " + tensor.cu.MARKER + "\n"
    section = source[
        source.index(first) + len(first) : source.index("\n#endif\nstruct mmq_args {")
    ]
    name = old.symbol("tg")
    code = old.wrap(tensor.replace(section, maker.symbol(a), name), "tg")
    suffix = "_z" + number + a.key
    result = (
        tensor.replace(code, name, maker.symbol(a), 2)
        .replace("inspect483_tg", "inspect" + number + "_" + a.key)
        .replace("_stg", suffix)
    )
    need(result.replace(suffix, "").startswith(section), "changed probe")
    return result


def probe(a, base):
    return wrapper(a, base, sys.modules[__name__], "615")


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
