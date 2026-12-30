"""Jointly lower compact producer, physical matrix packet and metadata lookups."""

import sys
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_tensor612_header as previous
from . import dream_tensor614_packets as packets
from .dream_match import need

tensor = previous.tensor
build = previous.build
PRODUCER = "template<int odd554>\nIM275_FN void im440_issue("
END = "IM275_FN int im480_row("
INSTR = (
    "            const unsigned i411=288*(pair/2)+4+16*(pair%2)+36*(v411/4)+4*(v411%4);"
)
FACTOR = "                const int * slab = tile_y+288*(g/4);"


@dataclass(frozen=True)
class Compact:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8),
            "unregistered compact layout",
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def width(self):
        return 2 if self.index < 4 else 4

    @property
    def src(self):
        return tensor.Fold((self.index // 2) % 2)

    @property
    def fetch(self):
        return previous.Fetch(0 if self.index % 2 else 2)

    @property
    def layout(self):
        return packets.solver.solve(self.width, self.src.index)[0]

    def wire(self):
        return {
            "column": self.src.key,
            "address": self.fetch.key,
            "mask": self.fetch.mask,
            "layout": self.layout.wire(),
        }


def arms():
    return tuple(Compact(i) for i in range(8))


def select(prior):
    need(
        set(prior) == set("01234567")
        and all(
            row["resource_vetoes"] == ["fold_lead"]
            and not row["eligible"]
            and not row["preflight"]
            and not row["service"]
            and row["inherited"]["fold"]["timing"]["steps"][0]["delta"] < 25
            for row in prior.values()
        ),
        "different control",
    )
    return {
        "selected": [],
        "conditions": {p.key: p.wire() for p in arms()},
        "order": list("01234567"),
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def parts(a, base):
    need(type(a) is Compact and sha(base) == tensor.cu.BASE, "unapproved source")
    text = base.decode()
    need(
        text.count(PRODUCER) == text.count(END) == 1
        and text.index(PRODUCER) < text.index(END),
        "unknown stage",
    )
    issue = text[text.index(PRODUCER) : text.index(END)]
    fold = tensor.body(base, a.src)
    new = previous.changes(a.fetch, fold)
    need(previous.restore(a.fetch, new) == fold, "changed header")
    return issue, new


def parent(a, base):
    return "".join(parts(a, base))


def address(a):
    w = a.width
    p = a.layout
    need(
        p.lower == (2 if w == 2 else 4) and p.upper == (4 if w == 2 else 0),
        "unknown lower plane",
    )
    source = "(lane&1u)" if p.parity == 0 else "((lane&1u)^1u)"
    other = f"({source}<<{1 if p.lower == 2 else 2})"
    mask = other if p.upper == 0 else f"((lane&4u)|{other})"
    return f"""            const unsigned c614=(lane>>1)&{w - 1}u;
            const unsigned y614=(((pair&1)<<2)|(lane>>3))^{mask};
            const unsigned i411={36 * w}*(pair/2)+4+36*c614+4*y614;"""


def _edits(a):
    w = a.width
    return [
        ("void im440_issue(", "void im_send614_" + a.key + "(", 1),
        ("im440_issue<", "im_send614_" + a.key + "<", 2),
        ("constexpr int width440=8;", f"constexpr int width440={w};", 1),
        ("    if (v < 144) {", f"    if (v < {18 * w}) {{", 1),
        (
            "#pragma unroll\n        for (int panel=0; panel<width440/8; ++panel) {",
            "        { // single compact panel",
            1,
        ),
        ("const int part = v / 72;", f"const int part = v / {9 * w};", 1),
        ("const int col = v % 72 + panel*72;", f"const int col = v % {9 * w};", 1),
        ("int * tile_x = tile_y + 576;", f"int * tile_x = tile_y + {72 * w};", 2),
        (tensor.instruction(a.src.order) + "\n" + INSTR, address(a), 2),
        (FACTOR, FACTOR.replace("288", str(36 * w)), 2),
        ("[36*j+g%4]);", f"[36*(j&{w - 1})+g%4]);", 2),
        (a.src.process, "im_fold614_" + a.key, 1),
    ]


def _change(a, code, back):
    edits = _edits(a)
    for old, new, n in reversed(edits) if back else edits:
        code = tensor.replace(code, new if back else old, old if back else new, n)
    return code


def changes(a, before):
    return _change(a, before, False)


def restore(a, after):
    return _change(a, after, True)


def symbol(a):
    return "im_columns614_" + a.key


def header(a, base):
    old = tensor.header(base, a.src)
    before = parent(a, base)
    fresh = changes(a, before)
    need(restore(a, fresh) == before, "foreign intervention")
    at = fresh.index("template <ggml_type type, int J, bool fallback")
    src = tensor.replace(old, END, fresh[:at] + END)
    src = tensor.replace(src, tensor.body(base, a.src), fresh[at:])
    src = tensor.replace(src, a.src.process, "im_fold614_" + a.key)
    src = tensor.replace(src, a.src.entry, symbol(a), 2)
    need(
        src.count("im_send614_" + a.key) == 3
        and src.count("im_fold614_" + a.key) == 2
        and src.count("im440_issue")
        == base.count(b"im440_issue")
        == old.count("im440_issue") - 2,
        "lost existing path",
    )
    return src


def probe(a, base):
    from . import dream_pairs483_screen as old

    source = header(a, base)
    first = "#ifdef " + tensor.cu.MARKER + "\n"
    section = source[
        source.index(first) + len(first) : source.index("\n#endif\nstruct mmq_args {")
    ]
    name = old.symbol("tg")
    code = old.wrap(tensor.replace(section, symbol(a), name), "tg")
    suffix = "_z614" + a.key
    result = (
        tensor.replace(code, name, symbol(a), 2)
        .replace("inspect483_tg", "inspect614_" + a.key)
        .replace("_stg", suffix)
    )
    need(result.replace(suffix, "").startswith(section), "changed probe")
    return result


def prepare(base, stock, raw):
    return build.prepare(base, stock, raw, sys.modules[__name__])
