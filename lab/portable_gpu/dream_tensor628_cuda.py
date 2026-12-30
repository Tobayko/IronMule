"""Move ordinary weight addresses into fixed same-K packet displacements."""

import sys
from dataclasses import dataclass

from ironmule import expert_row_bases as bases
from ironmule._experience_store import encode, sha

from . import dream_tensor616_full as parent_run
from .dream_match import need

previous = parent_run.coder
tensor = previous.tensor
build = previous.build
STAGE = "bc81d08697ff816c9b0cdab2a8f19655521ff7adbe9b6efe13f9d701d1279d16"
DIV = "            const int part = v / 72;\n            const int col = v % 72 + panel*72;"
PTR = "reinterpret_cast<const block_q4_K *>((r&8)?x_gate:x)+((offset_x+((r&7)<<3)+((r&112)<<2))+kb0)"
ASM = '            asm volatile("cp.async.cg.shared.global [%0], [%1@], 16;"\n                         :: "r"(shared), "l"(from)# : "memory");'


@dataclass(frozen=True)
class Variant:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "unregistered rewrite")

    @property
    def key(self):
        return str(self.index)

    @property
    def bits(self):
        return 16 - self.index // 4

    @property
    def unsigned(self):
        return bool(self.index & 2)

    @property
    def multiply(self):
        return bool(self.index & 1)

    @property
    def src(self):
        return previous.Schedule(int(parent_run.WINNER))

    def wire(self):
        return {
            "bits": self.bits,
            "mask": self.unsigned,
            "multiply": self.multiply,
            "source": self.src.key,
        }


def arms():
    return tuple(Variant(i) for i in range(8))


def select(prior):
    need(
        parent_run.rank(prior) == [parent_run.WINNER]
        and prior[parent_run.WINNER]["code"] == parent_run.BODY
        and prior[parent_run.WINNER]["physical_words"] == parent_run.WORDS,
        "different control",
    )
    return {
        "order": list("04261537"),
        "conditions": {a.key: a.wire() for a in arms()},
        "selected": [parent_run.WINNER],
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def proof(a):
    need(type(a) is Variant, "unknown intervention")
    result = bases.proof(a.bits)
    need(
        result["packets_checked"] == 16777216
        and result["slots"] == 1024
        and result["last"] < 1 << 31,
        "changed plane",
    )
    return result


def parent(a, base):
    need(type(a) is Variant, "unknown CUDA stage")
    issue = previous.previous.parts(a.src.src, base)[0]
    need(sha(issue.encode()) == STAGE, "unexpected source")
    return issue


def send(offset):
    op = "+%2" if offset else ""
    extra = ', "n"(' + offset + ")" if offset else ""
    return ASM.replace("@", op).replace("#", extra)


def weight(expr, ptr, lane, offset):
    return f"""        {{
            const int r={expr};
            const auto *p={ptr};
            const auto *from=p->qs+16*({lane});
            int *to=tile_x+im275_q(r, {lane});
            const unsigned shared=static_cast<unsigned>(__cvta_generic_to_shared(to));
{send(offset)}
        }}
"""


def edits(a):
    p = proof(a)
    rhs = (
        f"static_cast<int>((static_cast<unsigned>(v)*{p['mul']}u)>>{p['shift']})"
        if a.multiply
        else "static_cast<int>(v>=72)"
    )
    yield (
        DIV,
        f"            const int part = {rhs};\n            const int col = v-72*part + panel*72;",
    )

    def ref(i):
        return f"im275_writer_row(tid, {i})"

    def row(j):
        return f"((tid>>3)+{32 * j})" if a.unsigned else ref(j)

    for i, (anchor, skip) in enumerate(p["rows"]):
        old = (
            PTR
            if i == 0
            else f"ggml_cuda_mmq_x_row<block_q4_K,true>(\n                x,x_gate,offset_x+(kb0-odd554),{ref(i)},stride_row_x)"
        )
        predecessor = weight(ref(i), old, "tid%8", "0+odd554*144" if i else "")
        address = "r" if i == anchor else row(anchor)
        ptr = PTR.replace("((r&", "((" + address + "&")
        need(ptr.count("((r&") == 0 or address == "r", "unbound row")
        result = weight(
            row(i), ptr, "tid&7" if a.unsigned else "tid%8", str(skip) if skip else ""
        )
        if predecessor != result:
            yield predecessor, result


def changes(a, before):
    need(sha(before.encode()) == STAGE, "stale producer")
    for src, dst in edits(a):
        before = tensor.replace(before, src, dst)
    need(
        before.count("cp.async.cg.") == 5
        and "odd554" in before
        and before.count("odd554") == 1
        and "ggml_cuda_mmq_x_row" not in before,
        "foreign copy",
    )
    return before


def restore(a, after):
    for src, dst in reversed(list(edits(a))):
        after = tensor.replace(after, dst, src)
    need(sha(after.encode()) == STAGE, "altered instruction")
    return after


def symbol(a):
    return "im_columns628_" + a.key


def header(a, base):
    old = previous.header(a.src, base)
    before = parent(a, base)
    fresh = changes(a, before)
    need(
        sha(old.encode()) == parent_run.HEADER and restore(a, fresh) == before,
        "foreign kernel",
    )
    result = tensor.replace(old, before, fresh)
    for prefix, n in (("im_fold", 2), ("im_send", 3), ("im_columns", 2)):
        result = tensor.replace(
            result, prefix + "615_" + a.src.key, prefix + "628_" + a.key, n
        )
    need(
        result.replace("628_" + a.key, "615_" + a.src.key).replace(fresh, before)
        == old,
        "unaccounted diff",
    )
    return result


def probe(a, base):
    return previous.wrapper(a, base, sys.modules[__name__], "628")


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
