"""Controlled repair of outlined activation shuffles in the narrow reader.

Only the indexed, full-width and fully active warp operation is lowered.
Do not change any selection, arithmetic, input, mapping or fallback.
"""

import re
from dataclasses import dataclass

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import encode, sha

from . import dream_sparse599_cuda as cu
from .dream_match import need

ACTIONS = ("sync", "inline", "both", "clobber")
SYNC = "        if (column<live) {\n"
FIRST = "    const uint4 h0=pull"
MARK = "    __syncwarp(0xffffffffu);\n"
POINT = "template<int pick>\nIM599_FN uint4 broadcast"
PICK = re.compile(r"__shfl_sync\(0xffffffffu,(q|source)\.([xyzw]),(pick|[09])\)")
INLINE = r"""
template<int selected>
IM599_FN unsigned lane@K@(unsigned value) {
    static_assert(selected>=0 && selected<18,"bad member");
    unsigned result;
    asm volatile("shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;"
        : "=r"(result) : "r"(value), "n"(selected)@ORDER@);
    return result;
}
"""


@dataclass(frozen=True)
class Repair:
    ordinal: int

    def __post_init__(self):
        need(
            type(self.ordinal) is int and self.ordinal in range(8),
            "unregistered repair",
        )

    @property
    def key(self):
        return str(self.ordinal)

    @property
    def parent(self):
        return warp.programs()[1 + (self.ordinal & 4)]

    @property
    def mode(self):
        return ACTIONS[self.ordinal % 4]

    @property
    def inline(self):
        return self.mode != "sync"

    @property
    def sync(self):
        return self.mode != "inline"

    @property
    def barrier(self):
        return self.mode == "clobber"

    def record(self):
        return {
            "source": self.parent.key,
            "mode": self.mode,
            "inline": self.inline,
            "sync": self.sync,
            "barrier": self.barrier,
        }


def arms():
    return tuple(Repair(i) for i in range(8))


def select(prior):
    need(
        type(prior) is dict and set(prior) == set("01234567"), "incomplete control set"
    )
    candidates = {}
    for p in warp.programs():
        a = prior[p.key]
        need(
            type(a["registers"]) is int
            and 118 < a["registers"] < 256
            and {"outlined", "registers"} <= set(a["resource_vetoes"])
            and not any(a[k] for k in ("fully_checked", "eligible", "service")),
            "wrong rejection basis",
        )
        v = candidates.setdefault(p.planes, [])
        v.append((a["registers"], p.key))
    selected = [min(candidates[i])[1] for i in (1, 2)]
    need(
        selected == ["1", "5"]
        and all(
            all(
                prior[k]["inherited"][j]["timing"]["lead"] >= n
                for j, n in (("single", 25), ("pair", 24))
            )
            for k in selected
        ),
        "different least-pressure parents",
    )
    return {
        "selected": selected,
        "conditions": {p.key: p.record() for p in arms()},
        "order": list("21036547"),
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def identity(a):
    need(type(a) is Repair, "bad exchange")
    p = a.parent
    # The thread block is launched as (32,8); all source-register
    # operands belong to the same full warp for either population.
    check = []
    for width in (1, 2):
        for j in range(8):
            row = [(j * 32 + i) // p.workers.owners for i in range(32)]
            need(len(set(row)) == 1 and p.workers.owners in (64, 128), "partial warp")
            if row[0] >= width:
                continue
            calls = []
            for g in range(8):
                t = g // 4
                head = t * 9
                points = [(head, g % 4)]
                points.extend(
                    (head + 1 + 2 * (g % 4) + h, i) for h in range(2) for i in range(4)
                )
                for lane, b in points:
                    # Independent physical Q8_1 layout: two contiguous
                    # 144B blocks, four scale-sum pairs, eight payload packets.
                    off = lane * 16 + 4 * b
                    if lane == head:
                        expected = 144 * t + 4 * (g % 4)
                    else:
                        expected = (
                            144 * t + 16 + 32 * (g % 4) + 4 * (len(calls) % 9 - 1)
                        )
                    need(
                        0 <= lane < 18
                        and lane == (lane & 31)
                        and off == expected
                        and row[lane] == row[0],
                        "unaligned selected packet",
                    )
                    calls.append(off)
            need(sorted(calls) == list(range(0, 288, 4)), "incomplete broadcast")
            check.append([width, j, row[0], calls])
    need(len(check) == 3 * p.workers.owners // 32, "warp exposure mismatch")
    return {
        "active": len(check),
        "exchanges": len(check) * 72,
        "proof": sha(encode(check)),
    }


def lower(a):
    need(type(a) is Repair, "foreign action")
    p = a.parent
    base = cu.functions(p)
    before = SYNC + FIRST
    need(
        base.count(before) == base.count(POINT) == 1
        and MARK not in base
        and base.count("__shfl_sync(") == 12
        and base.count("=broadcast599_") == 16,
        "changed parent",
    )
    body = base
    if a.sync:
        body = body.replace(before, SYNC + MARK + FIRST)
    if a.inline:
        source = PICK.findall(body)
        fields = "xyzw"
        need(
            source
            == [("q", ch, "pick") for ch in fields]
            + [("source", ch, z) for z in "09" for ch in fields],
            "wrong indexed exchange",
        )
        suffix = "599_" + p.key
        body = PICK.sub(
            lambda m: "lane" + suffix + "<" + m[3] + ">(" + m[1] + "." + m[2] + ")",
            body,
        )
        impl = INLINE.replace("@K@", suffix).replace(
            "@ORDER@", ' : "memory"' if a.barrier else ""
        )
        body = body.replace(POINT, impl + POINT)
        need(
            body.count("lane" + suffix + "<") == 12 and "__shfl_sync(" not in body,
            "missing lowering",
        )
    need(
        body != base
        and body.count(MARK) == int(a.sync)
        and body.count("shfl.sync.idx.b32") == int(a.inline)
        and body.count("__shfl_xor_sync(") == int(p.planes == 1),
        "incorrect repair",
    )
    return body


def restore(a, body):
    """Undo every changed site. Reject an unaccounted addition or deletion."""
    need(type(a) is Repair and type(body) is str, "wrong repair body")
    old = cu.functions(a.parent)
    if a.inline:
        key = "599_" + a.parent.key
        impl = INLINE.replace("@K@", key).replace(
            "@ORDER@", ' : "memory"' if a.barrier else ""
        )
        need(body.count(impl) == 1, "unknown shuffle code")
        body = body.replace(impl, "")
        op = re.compile(r"lane" + key + r"<(pick|[09])>\((q|source)\.([xyzw])\)")
        body, n = op.subn(r"__shfl_sync(0xffffffffu,\2.\3,\1)", body)
        need(n == 12, "lost member exchange")
    if a.sync:
        need(body.count(SYNC + MARK + FIRST) == 1, "missing convergence point")
        body = body.replace(SYNC + MARK + FIRST, SYNC + FIRST)
    need(body == old, "arithmetic or layout changed")
    return sha(old.encode())


def source(a, base, *, probe=False):
    p = a.parent
    original = cu.probe(base, p) if probe else cu.header(base, p).decode()
    before = cu.functions(p)
    after = lower(a)
    restore(a, after)
    need(
        original.count(before) == 1 and ("_z599" + p.key in original) == probe,
        "foreign kernel",
    )
    code = original.replace(before, after)
    # Isolate all generated symbols while preserving the launch signature.
    mapping = [("599_" + p.key, "606_" + a.key)]
    if probe:
        mapping.append(("_z599" + p.key, "_z606" + a.key))
    for src, dst in mapping:
        need(code.count(src) > 0 and dst not in code, "conflicting device names")
        code = code.replace(src, dst)
    check = code
    for src, dst in reversed(mapping):
        check = check.replace(dst, src)
    need(check.replace(after, before) == original, "extra device intervention")
    return code


def symbol(a):
    return "im_sparse606_" + a.key


def prepare(base, stock, raw):
    from . import dream_pairs480_build as pipeline
    from . import dream_pairs483_screen as old

    key = pipeline.INSTANTIATION
    need(sha(stock[key]) == old.UNIT, "foreign instantiation")
    entries = {}
    parts = []
    for a in arms():
        part = source(a, base, probe=True)
        hdr = source(a, base)
        body = lower(a)
        need(part.count(symbol(a)) == hdr.count(symbol(a)) == 2, "bad entry point")
        entries[a.key] = a.record() | {
            "name": symbol(a),
            "parent_body": restore(a, body),
            "integer": sha(cu.lower.core(a.parent).encode()),
            "request": identity(a),
            "header": sha(hdr.encode()),
            "body": sha(body.encode()),
            "sample": sha(part.encode()),
        }
        parts.append(part)
    token = "DECL_MMQ_CASE(GGML_TYPE_Q4_K);"
    need(stock[key].count(token.encode()) == 1, "wrong instantiation")
    body = stock[key].decode().replace(token, "\n".join(parts))
    need(
        body.count("<<<") == 8
        and all(body.count(symbol(a)) == 2 for a in arms())
        and len({x["body"] for x in entries.values()}) == 8,
        "overlapping exchange kernels",
    )
    files = stock | {key: body.encode()}
    return (
        files,
        pipeline.compile_steps(raw, False),
        {
            "files": sha(encode({k: sha(v) for k, v in files.items()})),
            "arms": list(entries),
            "source": sha(files[key]),
            "entries": entries,
        },
    )
