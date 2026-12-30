"""Compose separate coefficient schedules for the two J8 dispatch paths."""

from ironmule._experience_store import encode, sha

from . import dream_lanes495_cuda as g
from . import dream_lanes497_elf as elf
from .dream_match import need

PRIOR = "a6b997ee4d549f6a17913dc70cbc782bbf8c7d9ecd519210d15be36ea7eec137"
NAME = "im_paths503_ec"
KEY = "ec"
CUT = "static __device__ __forceinline__ void im275_process("
END = "template<int J>\n__launch_bounds__(256, 1)"
im = elf.im


def section():
    return (
        ".text._Z"
        + str(len(NAME))
        + NAME
        + elf.section(g.channels.corpus()["pge"]).split("im_lanes495_pge", 1)[1]
    )


def combine(parent, decision):
    """Preserve the unique uniform dispatcher and both checked function scopes."""
    need(
        sha(encode(decision)) == PRIOR and sha(parent) == g.PAIRED,
        "different source observation",
    )
    one, two = (decision["shortlist"][k]["select"] for k in ("single", "pair"))
    programs = g.channels.corpus()
    base = programs[two]
    donor = programs["p" + one[1:]]
    need(one == "sgc" and two == "pge" and base.mask != donor.mask, "unbound decisions")
    _, route = g.schedule()

    def lower(p):
        return g.lower(parent, p, route).decode("utf8")

    main = lower(base)
    secondary = lower(donor)

    def cut(source):
        need(source.count(CUT) == source.count(END) == 1, "dispatch boundary")
        i, j = source.index(CUT), source.index(END)
        need(
            i < j
            and source[i:j].count(g.ASSIGN) == source[:i].count(g.ASSIGN) == 2
            and source[j:].count(g.ASSIGN) == 0,
            "missing reduction",
        )
        return source[:i], source[i:j], source[j:]

    left, body, right = cut(main)
    other, replacement, tail = cut(secondary)
    need(
        body != replacement
        and left != other
        and g.CHANGE(tail, g.symbol(donor), g.symbol(base), 2) == right,
        "unexpected parent difference",
    )
    revised = (left + replacement + right).encode("utf8")
    stub = g.wrap(revised, base)
    header = g.CHANGE(revised.decode("utf8"), g.symbol(base), NAME, 2).encode("utf8")
    stub = g.CHANGE(stub, g.symbol(base), NAME, 2)
    stub = g.CHANGE(stub, "inspect495_pge", "inspect503_ec")
    need(
        header.count(b"18720, stream>>>") == 1
        and header.count(NAME.encode()) == 2
        and stub.count(NAME) == 2,
        "entry count",
    )
    return (
        header,
        stub,
        {
            "pair": two,
            "single": one,
            "paired_donor": donor.key,
            "original": sha(parent),
            "grouped": sha(left.encode()),
            "ungrouped": sha(replacement.encode()),
            "dispatch": sha(right.encode()),
            "source": sha(header),
            "stub": sha(stub.encode()),
            "symbol": NAME,
        },
    )


def prepare(stock, raw, parent, decision, book):
    header, stub, record = combine(parent, decision)
    need(
        all(
            record["source"] != q["full"] and record["stub"] != q["stub"]
            for q in book.values()
        )
        and set(book) == set(g.channels.corpus()),
        "repeated proposal",
    )
    unit = g.base.INSTANTIATION
    need(sha(stock[unit]) == g.g.UNIT, "different specialization tree")
    small = g.CHANGE(
        stock[unit].decode("utf8"), "DECL_MMQ_CASE(GGML_TYPE_Q4_K);", stub
    ).encode("utf8")
    steps = g.base.compile_steps(raw, False)
    return (stock | {unit: small}, steps), header, record


def image(cube, ptx):
    attrs = elf.attributes(cube)
    target = section()
    need(set(attrs) == {target} and ptx.count(b".entry ") == 1, "wrong panel")
    sig = im.device.signature(cube, target[6:], [8] * 6 + [4] * 3)
    body = next(x for k, _, _, x in im.device._sections(cube) if k == target)
    source = im.entry(ptx, target)
    need(
        sig["registers"] == attrs[target]["registers"]
        and sig["code"] == sha(body)
        and sig["parameters"] == 9
        and sig["extent"] == 60
        and 0 < len(body) <= 65536
        and len(body) % 16 == 0,
        "broken entry",
    )
    return (
        sig
        | attrs[target]
        | {"section": target, "unit": KEY, "bytes": len(body), "entry": sha(source)},
        body,
        source,
    )
