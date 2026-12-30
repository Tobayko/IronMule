"""Checked four-lane SHFL.IDX semantics for the CPU laboratory only."""

from ironmule._experience_store import sha

from . import dream_pairs493_host as origin
from .dream_match import need

BASE = {
    "main.cpp": "170052da081f6d88fac3da4d2cd2ba41583623c2c347d2d1b0f799321b150709",
    "ptx.hpp": "e61a324d39ba6247902f586da7b908e61b66224e0220af5d64e341cf311014b1",
}
GROUPED = r"""            case Shuffle: {
                // In IDX mode c=0x1c1f retains lane bits [4:2].
                // Read the entire source snapshot before writing any lane.
                U snapshot[threads];
                for(int t=0;t<threads;++t)
                    snapshot[t]=U(get(z.a[1],(t&~3)+int(z.a[2])));
                for(int t=0;t<threads;++t) regs[z.a[0]][t]=snapshot[t];
                ++shuffle_count;
                ++counters[Shuffles];
                break;
            }
"""


def sources():
    stock = origin.sources()
    need({k: sha(b) for k, b in stock.items()} == BASE, "changed host oracle")
    raw = stock["main.cpp"].decode("ascii")
    for a, b in (
        ('"IM93"', '"IM99"'),
        ("1084u : m.phase==1 ? 1103u : 1072u", "1068u : m.phase==1 ? 1087u : 1056u"),
        ("41 : 1083", "41 : 1067"),
        (
            "z.imm==31 && z.a[0]<255 && z.a[1]<255 && z.a[2]<255",
            "z.pred==pt && z.arity==3 && !z.aux && z.imm==0x1c1f && z.a[0]<123 && z.a[1]<123 && z.a[2]<4",
        ),
        ("shuffle_count==128", "shuffle_count==224"),
    ):
        raw = origin.change(raw, a, b)
    raw = origin.between(
        raw,
        "            case Shuffle:",
        '            default:reject("collective");',
        GROUPED,
    )
    return stock | {"main.cpp": raw.encode("ascii")}
