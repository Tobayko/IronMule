"""Independent producer and consumer proof for a compact tensor stage."""

from collections import Counter
from itertools import product

from ironmule import expert_packet_shuffle as solver
from ironmule._experience_store import encode, sha

from .dream_match import need


def direct(p, lane, pair):
    """Emit the byte lane selected by the two minimum-cost expressions."""
    width = p.capacity
    supplier = lane & 7
    rs = (supplier >> 1) & (width - 1)
    if width == 2:
        mask = (lane & 4) | (((lane & 1) ^ p.parity) << 1)
    else:
        mask = ((lane & 1) ^ p.parity) << 2
    word = (((pair & 1) << 2) | (lane >> 3)) ^ mask
    return (pair // 2 * width + rs) * 36 + 4 + 4 * word


def prove(p, *, alter=None):
    need(
        type(p) is solver.PacketMap and p == solver.solve(p.capacity, p.parity)[0],
        "unselected allocation",
    )
    w = p.capacity
    copies = {}
    positions = []
    cover = Counter()
    for live in (1, 2):
        tile = {}
        fetched = set()
        for t in range(w * 18):
            part, packet = divmod(t, w * 9)
            col, j = divmod(packet, 9)
            for x in range(4):
                addr = part * w * 36 + 4 * packet + x
                need(addr not in tile, "duplicate copy")
                tile[addr] = (part, col, j, x) if col < live else None
                if col < live:
                    fetched.add(tile[addr])
        need(
            set(tile) == set(range(w * 72))
            and len(fetched) == live * 72
            and all((tile[i] is None) == ((i // 36) % w >= live) for i in tile),
            "incomplete load",
        )
        used = set()
        for u in range(4):
            addr = list(p.addresses(u))
            if alter is not None and alter[0] == u:
                _, x, y = alter
                addr[x], addr[y] = addr[y], addr[x]
            for i, v in enumerate(addr):
                need(
                    v == direct(p, i, u)
                    and v % 4 == 0
                    and v // (36 * w) == u // 2
                    and (v % 36) >= 4
                    and v + 3 < 72 * w,
                    "incorrect physical operand",
                )
                for x in range(4):
                    used.add(v + x)
            for i in range(4):
                group = addr[8 * i : 8 * (i + 1)]
                need(
                    len({(v + b + 8) % 32 for v in group for b in range(4)}) == 32,
                    "invalid request wave",
                )
            for high in (0, 1):
                g = 2 * u + high
                for lane, b in product(range(32), range(2)):
                    # m16n8k32 consumes B.x[0:2] from the matching
                    # column group. Trace the prior ldmatrix provider.
                    slot = lane // 4
                    hand = 8 * (2 * high + b) + slot
                    pointer = addr[hand] + lane % 4
                    pos = (lane // 4) // 2
                    if slot % 2 != p.parity or pos >= w:
                        continue
                    expect = (g // 4, pos, 1 + (g % 4) * 2 + b, lane % 4)
                    need(
                        tile[pointer] == (expect if pos < live else None),
                        "wrong signed operand",
                    )
                    positions.append([live, u, high, lane, b, pointer])
                    if pos < live:
                        cover[live, pos, g] += 1
                for lane in range(32):
                    j = (lane & 3) % w
                    off = 36 * (g // 4 * w + j) + g % 4
                    need(
                        tile[off] == ((g // 4, j, 0, g % 4) if j < live else None),
                        "stale activation scale",
                    )
                    used.add(off)
        need(used == set(tile), "unused physical stage")
        copies[str(live)] = {
            "elements": len(used),
            "loaded": len(fetched),
            "zeros": len(tile) - len(fetched),
        }
    need(
        cover
        == Counter(
            {(live, j, g): 8 for live in (1, 2) for j in range(live) for g in range(8)}
        ),
        "lost reduction row",
    )
    end = 8 + 72 * w + 4096
    need(
        end <= 4680 and end % 4 == 0 and 8 + 72 * w >= 8 + len(used),
        "overlapping weights",
    )
    return {
        "selected": p.wire(),
        "alternatives": len(solver.solve(w, p.parity)),
        "coverage": copies,
        "positions": sha(encode(positions)),
        "waves": 16,
        "end": end,
        "shared_write_reduction": (8 - w) * 72 * 4 * 8 * 8,
        "word_count": len(positions),
        "verified_source_only": True,
        "grant": False,
        "service": False,
    }
