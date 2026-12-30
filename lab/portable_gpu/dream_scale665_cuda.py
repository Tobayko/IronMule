"""Emit an independently reversible scale wiring ablation in the V646 reader.

Only unsigned extraction and transport of the two already packed half
words can change. Keep the conversions and coefficient arithmetic intact.
"""

import sys
from dataclasses import dataclass

from ironmule import expert_scale_wiring as network
from ironmule._experience_store import encode, sha

from . import dream_stripes657_cuda as basis
from .dream_match import need

BASE = basis.BASE
CUDA_RAW = "8eb1600a8e2e33d40572bffe7001a27f6046a74949d80353fe02cf88b2563dda"
PLAN = "4af4745b1c25b494645563337f6a70b552565a9e8f60f9e8586205f8752ce676"
COEFFICIENTS = """                const uint8_t sc=(uint8_t)(s >> (8*l));
                const uint8_t mn=(uint8_t)(m >> (8*l));"""
SPLIT = """            const half2 dm=__halves2half2(
                __ushort_as_half((unsigned short)dm293),
                __ushort_as_half((unsigned short)(dm293 >> 16))) * make_half2(1.0f,-1.0f);"""
INTACT = """            static_assert(sizeof(__half2_raw)==4 && offsetof(__half2_raw,x)==0 &&
                          offsetof(__half2_raw,y)==2 && sizeof(dm293)==4, "incompatible half pair");
            __half2_raw raw665;
            memcpy(&raw665,&dm293,sizeof(raw665));
            const half2 dm=half2(raw665) * make_half2(1.0f,-1.0f);"""


@dataclass(frozen=True, slots=True)
class Variant:
    index: int

    def __post_init__(self):
        need(type(self.index) is int and self.index in range(8), "wrong ablation")

    @property
    def key(self):
        return str(self.index)

    def wire(self):
        return network.panel(self.index)


def arms():
    return tuple(map(Variant, range(8)))


def select(prior):
    root = basis.select(prior)
    return {
        "order": list("73561240"),
        "parent": root["parent"],
        "reference": BASE,
        "conditions": {a.key: a.wire() for a in arms()},
        "selected": [],
        "predicted": "7",
        "minimum": 9,
        "service": False,
        "eligible": False,
    }


def symbol(a):
    need(type(a) is Variant, "invalid variant")
    return "im_scale665_" + a.key


def parent(a, base):
    need(type(a) is Variant, "invalid program")
    return basis.parent(basis.Variant(0), base)


def _code(a):
    need(type(a) is Variant and a.index & 3, "empty intervention")
    values = ["                int sc, mn;"]
    for i in (1, 2):
        if not (a.index >> (i - 1)) & 1:
            continue
        values.extend(
            (f"                if (l=={i}) {{", "                    int pick665;")
        )
        for source, label in (("s", "sc"), ("m", "mn")):
            values.extend(
                (
                    "                    " + network.extract(source, i),
                    f"                    {label}=pick665;",
                )
            )
        values.append("                } else")
    values.extend(
        (
            "                {",
            "                    sc=(uint8_t)(s >> (8*l));",
            "                    mn=(uint8_t)(m >> (8*l));",
            "                }",
        )
    )
    return "\n".join(values)


def edits(a):
    yield "im_columns631_7", symbol(a), 2
    if a.index & 3:
        yield COEFFICIENTS, _code(a), 6
    if a.index & 4:
        yield SPLIT, INTACT, 6


def restore(a, compiled):
    old = basis.operation.modify(compiled, reversed(list(edits(a))), inverse=True)
    need(sha(old.encode()) == BASE, "different source")
    return old


def changes(a, before):
    need(type(before) is str and sha(before.encode()) == BASE, "unverified header")
    after = basis.operation.modify(before, edits(a))
    need(
        restore(a, after) == before
        and after.count('asm("prmt.b32 %0, %1, 0, ') == 12 * (a.index & 3).bit_count()
        and after.count(INTACT) == 6 * int(bool(a.index & 4)),
        "missing extraction",
    )
    return after


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return basis.previous.wrapper(a, base, sys.modules[__name__], "665")


def prepare(base, stock, raw):
    return basis.build.prepare(base, stock, raw, sys.modules[__name__])


def _codes(words, half):
    a, b, c = words
    if half == 0:
        return a & 0x3F3F3F3F, b & 0x3F3F3F3F
    return ((a >> 2) & 0x30303030) | (c & 0x0F0F0F0F), ((b >> 2) & 0x30303030) | (
        (c >> 4) & 0x0F0F0F0F
    )


def independent(a, raw):
    need(type(raw) is bytes and len(raw) == 16 and type(a) is Variant, "wrong header")
    # Arithmetic oracle follows the GGML byte order, independently of
    # the 32-bit mask assembly in the reader.
    reference = [raw[i + 4] % 64 for i in range(8)]
    reference += [16 * (raw[4 + i] // 64) + raw[12 + i] % 16 for i in range(4)]
    reference += [16 * (raw[8 + i] // 64) + raw[12 + i] // 16 for i in range(4)]
    words = [int.from_bytes(raw[i : i + 4], "little") for i in (4, 8, 12)]
    actual = []
    for half in (0, 1):
        for value in _codes(words, half):
            for i in range(4):
                program = (
                    network.search(i)[0]
                    if i in (1, 2) and a.index & (1 << (i - 1))
                    else network.incumbent(i)
                )
                r = value
                for op in program:
                    r = op.run(r)
                actual.append(r)
    first = int.from_bytes(raw[:4], "little")
    pair = (
        [first & 65535, first >> 16]
        if not a.index & 4
        else [int.from_bytes(raw[i : i + 2], "little") for i in (0, 2)]
    )
    need(
        reference == actual
        and all(0 <= v <= 63 for v in actual)
        and pair[0] + 65536 * pair[1] == first,
        "altered Q4 header",
    )
    return bytes(actual) + b"".join(v.to_bytes(2, "little") for v in pair)


def proof(a):
    vectors = [0, (1 << 128) - 1, *(1 << i for i in range(128))]
    answers = b"".join(independent(a, k.to_bytes(16, "little")) for k in vectors)
    return {
        "wiring": a.wire(),
        "equations": sha(encode(list(edits(a)))),
        "cases": len(vectors),
        "oracle": sha(answers),
        "header": BASE,
        "program": a.index,
        "grant": False,
        "device": False,
        "service": False,
    }
