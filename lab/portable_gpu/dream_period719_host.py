"""Shadow-only resident Q4_K observer for the full selected binary.

The interpreter verifies every 16-byte address before dereferencing its
independent packed backing store. This is a bounded host replay and cannot
admit, install, time or execute a GPU image.
"""

from __future__ import annotations

from ironmule import expert_block_period as period
from ironmule._experience_store import encode, sha

from . import dream_period681_host as packing
from . import dream_period719_ir as reader
from .dream_match import need

SOURCE = {
    "main.cpp": "42eee18af159c9eb6edd6bd78f23c48634e1470ee4fecf8ca47d71ebb7ba6a57",
    "ptx.hpp": "1720442b49be87aae17df11472018a122f4857189dc08b898d51b35dfeaddf07",
    "wide.hpp": "472e244fb3e0d21b77db4308046dae4e2b29ade9ca8d5ab0e6f581fcb0b58e75",
}
PAGES = {
    "single": "86c41c42e6914053996072e5d7db7452b94629226ae827ce641b218628e90832",
    "pair": "f613bc0e2159569202fff97b1a7d54dc6e26fb7bee04a5a00ae85da7f9d2b4b7",
    "fold": "437945528d562544a77596c89cc8f377b46c428070fed3a0f4b38773ba833c9d",
}
ROOTS = (0x11FFFFFFE0, 0x24FFFFFF00)
FORM = period.Period(("data0", "meta0", "meta1", "data1"))
PAIR = 2 * packing.PLANE
MAGIC = b"PR19"
OFFSET = """        check(bank>=0 && bank<2 && i>=0 && i<512 && expert>=0 && expert<256,"pair-index");
        check(word%4==0 && !(root[bank]%32) && !(address%16),"pair-alignment");
        const Q origin=root[bank]+144ULL*(8*(512*expert+i)+(iter&~1));
        const int offset=(iter&1) ? 144+4*word : (word ? 4*word-16 : 128);
        check(offset>=0 && offset<=272 && address==origin+Q(offset),"weight-address");
        const Q at=address-origin;
        check(at<=272 && !(at%16) && (iter&1 || (word!=0)==(at<128)),"weight-packet");"""
STORAGE = """alignas(32) static U resident[2][512][4][72];
static_assert(sizeof(resident)==sizeof(source));"""


def geometry(arm, roots=ROOTS):
    need(
        type(arm) is reader.full.builder.Variant
        and arm.index == 5
        and arm.program.layout == FORM
        and type(roots) is tuple,
        "different physical layout",
    )
    need(
        period.require_layout(FORM, roots, arm.program.layout.fingerprint)
        == (128, -16, 0, 0)
        and abs(roots[0] - roots[1]) >= 256 * packing.PLANE
        and max(roots) <= 2**64 - 256 * packing.PLANE,
        "overlapping or truncated expert arrays",
    )
    return FORM.fingerprint


def bind(arm, canonical, packed, fingerprint):
    """Check both complete planes against an independent byte permutation.

    The caller must supply trusted canonical bytes. Matching a format string
    alone cannot prove contents, completion, plane order or round-trip identity.
    """
    need(
        type(fingerprint) is str
        and geometry(arm) == fingerprint
        and type(canonical) is type(packed) is bytes
        and len(canonical) == len(packed) == PAIR
        and packing.independent(FORM, canonical) == packed,
        "unbound weight pair",
    )
    return {
        "format": fingerprint,
        "reader": arm.program.identity,
        "image": reader.RECEIPT,
        "canonical": sha(canonical),
        "planes": [sha(packed[: packing.PLANE]), sha(packed[packing.PLANE :])],
        **reader.full.builder.DENY,
    }


def _timing(pages):
    need(set(pages) == set(PAGES), "missing mode")
    tables = []
    for kind, digest in PAGES.items():
        page = pages[kind]
        p = page.program
        need(
            page.kind == kind
            and sha(p.code) == digest
            and len(page.physical) == len(p.entries) == reader.VIEW[kind]
            and p.code[:4] == reader.MAGIC,
            "unverified page",
        )
        reader._bounds(kind, p)
        tables.append(
            tuple(i for i, op in enumerate(p.entries) if op in reader.timing.LABELS)
        )
    p = pages["fold"].program
    need(
        pages["fold"].physical[232] == 2193
        and p.entries[232] == "Lop"
        and p.row(232) == (17, 327, 4, 0, 20, 2, 521, 25, *([0] * 8), 46, 0)
        and p.constants[9] == 4,
        "different compact packet selection",
    )
    reader.timing.previous.lut.proof(p.row(232)[16])

    def render(group):
        return (
            "{" + ",".join("{" + ",".join(map(str, row)) + "}" for row in group) + "}"
        )

    return render([reader.timing.LAYOUT[k] for k in PAGES]), render(tables), 1


def sources(arm, stock, pages):
    need(
        geometry(arm) == FORM.fingerprint
        and {k: sha(v) for k, v in stock.items()} == SOURCE,
        "different host control",
    )
    change = reader.timing.previous.lut.prior.redirect
    ptx = [
        (
            "static U source[2][512][8][36];",
            "static U source[2][512][8][36];\n" + STORAGE,
            1,
        ),
        ("0x11fffffff0ULL,0x24ffffff00ULL", "0x11ffffffe0ULL,0x24ffffff00ULL", 1),
        (
            """        const Q correct=root[bank]+144*(8*(512*expert+i)+iter)+4*word;
        check(address==correct,"weight-address");""",
            OFFSET,
            1,
        ),
        (
            "return source[1-bank][i][iter]+word;",
            "return resident[1-bank][i][iter/2]+at/4;",
            1,
        ),
    ]
    main = [
        ('"IF17"', '"IP19"', 1),
        ('"PG93"', '"PR19"', 1),
        ("take(f,source,sizeof(source));", "take(f,resident,sizeof(resident));", 1),
        ("1034u:m.phase==3?797u:1028u", "1033u:m.phase==3?799u:1027u", 1),
        ("1033u : 41u", "1032u : 41u", 1),
        ("1033u : 42u", "1032u : 42u", 1),
        ("1027u : 54u", "1026u : 54u", 1),
        ("55u : 1027u", "55u : 1026u", 1),
        ("used_page==3 && current==233", "used_page==3 && current==232", 1),
        _timing(pages),
    ]
    return stock | {
        "main.cpp": change(stock["main.cpp"], main),
        "ptx.hpp": change(stock["ptx.hpp"], ptx),
    }


def snapshot(arm, stock, pages):
    data = sources(arm, stock, pages)
    pins = {k: sha(v) for k, v in data.items()}
    return {
        "schema": "ironmule.paired-host/1",
        "program": arm.program.identity,
        "format": geometry(arm),
        "image": reader.RECEIPT,
        "pages": dict(PAGES),
        "inputs": pins,
        "source": sha(encode(pins)),
        "performance": None,
        **reader.full.builder.DENY,
    }
