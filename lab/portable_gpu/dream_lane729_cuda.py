"""Generate storage-free, in-place GGUF load schedules for isolated SM86 builds.

Materialize one duplicate 16-byte header lane as an adjacent packet.
The shared-memory tile and its readers remain unchanged. Every transformation
is reversible to the known J=8 body. There is deliberately no launch API.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass

from ironmule import expert_lane_trade as search
from ironmule._experience_store import encode, sha

from . import dream_period702_cuda as previous
from .dream_match import need

BASE = previous.BASE
DENY = previous.DENY
KINDS = ("pair", "single", "fold")
HELPER = {"pair": "im480_issue", "single": "im440_issue", "fold": "im_send631_7"}
MASK = "            if (odd554 || (tid & 7))\n"
STAGE = "            const auto *from293=reinterpret_cast<const char *>(p);"


@dataclass(frozen=True, slots=True)
class Variant:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "unregistered program")

    @property
    def key(self):
        return str(self.index)

    @property
    def route(self):
        i = self.index
        if not i:
            return None
        (trade,) = search.choices()
        need(trade == (0, 0), "unknown adjacency")
        return search.Trade(
            1 if i == 1 else 1 - i % 2, *trade, i in (4, 5), i in (6, 7), i == 1
        )

    def wire(self):
        return {
            "index": self.index,
            "trade": asdict(self.route) if self.route else None,
            "parent": BASE,
            "origin_multiple": 32,
            "canonical": True,
            **DENY,
        }


def arms():
    return tuple(map(Variant, range(8)))


def symbol(a):
    return "im_columns729_" + a.key


def parent(a, base):
    need(type(a) is Variant, "invalid reader")
    return previous.parent(previous.Variant(0), base)


def _issue(route, kind, old):
    """The excluded packet must have no async instruction, including zero-fill."""
    name = "IM275_FN void " + HELPER[kind] + "("
    start = old.index(name)
    end = old.index("\n}", start) + 2
    body = old[start:end]
    token = '            asm volatile("cp.async.cg.shared.global [%0],'
    need(
        body.count(token) == (1 if kind == "pair" else 4) and MASK not in body,
        "unexpected payload copies",
    )
    after = body.replace(token, MASK + token)
    if kind == "pair":
        after = "template<int odd554>\n" + after
    need(not route.ablation, "control must keep all asynchronous issues")
    return body, after, 1


def _move(route, kind):
    lane = route.payload_lane
    code = []
    if not route.ablation:
        guard = "tid < 128 && " if kind == "pair" else ""
        row = "im418_writer(tid)" if kind == "fold" else "r"
        code.extend(
            [
                f"            if ({guard}half_index == {lane}) {{",
                f"                int *home729=tile_x+im275_q({row}, 0);",
                "                const unsigned to729=static_cast<unsigned>(__cvta_generic_to_shared(home729));",
                '                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"',
                '                    :: "r"(to729), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");',
                "            }",
            ]
        )
    code.extend(
        f"            w{i}=__shfl_sync(0xffffffffu, w{i}, {1 - lane}, 2);"
        for i in range(4)
    )
    return "\n".join(code)


def _exchange(route, kind):
    name = HELPER[kind]
    first = (
        "im480_issue(x,x_gate,offset_x,y+origin577*36,0,ncols_y,tile_y_j_sup,stride_row_x,kb0,base480);"
        if kind == "pair"
        else f"{name}<0>(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,kb0,tile_y);"
    )
    first = "        " + first
    call = (
        first.replace("im480_issue(", "im480_issue<0>(")
        if not route.ablation
        else first
    )
    head = previous._fetch(0)
    load = STAGE[:-1] + f"+16*(half_index == {route.payload_lane});"
    lane = _move(route, kind)
    ordered = (lane, call) if route.before_issue else (call, lane)
    return f"{STAGE}\n{head}\n{first}", "\n".join((load, head, *ordered)), 1


def edits(a, original):
    need(sha(original.encode()) == BASE and type(a) is Variant, "untrusted parent")
    yield from _schedule(a, original)


def restore(a, text, original=None):
    if original is None:
        # Derive only the mask edits from the candidate itself. The parent
        # hash still checks every byte, including the rest of the functions.
        trial = text.replace("im_send729_" + a.key, "im_send631_7")
        trial = trial.replace(MASK, "").replace(
            "template<int odd554>\nIM275_FN void im480_issue(",
            "IM275_FN void im480_issue(",
        )
        pieces = list(_schedule(a, trial))
    else:
        pieces = list(edits(a, original))
    before = previous.prior.operation.modify(text, reversed(pieces), inverse=True)
    need(sha(before.encode()) == BASE, "unaccounted change")
    return before


def _schedule(a, trial):
    route = a.route
    if route:
        for kind in ("fold",) if route.folded_only else KINDS:
            if not route.ablation:
                yield _issue(route, kind, trial)
                if kind == "pair":
                    old = "im480_issue(x,x_gate,offset_x,y,origin577,"
                    yield old, old.replace("issue(", "issue<1>("), 1
            yield _exchange(route, kind)
    yield "im_send631_7", "im_send729_" + a.key, 3
    yield "im_fold631_7", "im_fold729_" + a.key, 2
    yield "im_columns631_7", symbol(a), 2


def changes(a, before):
    result = previous.prior.operation.modify(before, edits(a, before))
    need(restore(a, result) == before, "not reversible")
    return result


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return previous.prior.previous.wrapper(a, base, sys.modules[__name__], "729")


def prepare(base, stock, raw):
    return previous.prior.build.prepare(base, stock, raw, sys.modules[__name__])


def binding(a, original):
    return sha(encode(list(edits(a, original))))
