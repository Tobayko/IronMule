"""Independently account for the cooperative SM86 weight loads before compilation.

The shadow uses packet indices, with one warp event per static instruction.
Validate every destination, including the paired consumer that is forbidden
to publish a second copy. No addresses from the compiler are trusted here.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ironmule import expert_block_period as periodic
from ironmule._experience_store import encode, sha

from . import dream_lane729_cuda as writer
from .dream_match import need
from .dream_pairs494_counters import same

WIDTH = {"fold": 4, "single": 8, "pair": 16}
PLANE = 512 * 8 * 9


def _header(tid, kind):
    if kind == "fold":
        return ((tid >> 1) & 1, (tid & 252) // 4)
    t = tid % 128 if kind == "pair" else tid
    row = ((t & 28) >> 2) | ((t & 224) >> 1) | ((t & 2) << 2)
    return ((row >> 3) & 1, (row & 7) + ((row & 112) >> 1))


def issue(kind, k, route):
    """Expand actual producer lanes. The tile has no room for an extra header."""
    need(kind in WIDTH and type(k) is int and k in range(8), "wrong branch")
    blocks = 2 if kind == "pair" else 4
    active = route is not None and route.changes(WIDTH[kind]) and k % 2 == route.phase
    move = active and not route.ablation
    headers = []
    writers = []
    for tid in range(256):
        bank, row = _header(tid, kind)
        shift = active and tid % 2 == route.payload_lane
        headers.append((bank, (row * 8 + k) * 9 + int(shift), tid ^ int(shift)))
        if move and shift and (kind != "pair" or tid < 128):
            r = bank * 8 + row % 8 + 16 * (row // 8)
            writers.append((-1, tid, bank, (row * 8 + k) * 9 + 1, r * 8 + (r & 7)))
        for step in range(blocks):
            r = tid // 8 + 32 * step
            q = tid % 8
            if move and q == route.packet:
                continue
            p = (r // 8) % 2
            offset = (r // 16) * 8 + r % 8
            shared = 8 * r + (q ^ (r & 7))
            writers.append((step, tid, p, (offset * 8 + k) * 9 + 1 + q, shared))
    return headers, writers


def check(kind, k, route, headers, writers):
    """Invert the swizzle, then compare against the original unswizzled GGUF."""
    height = 32 if kind == "pair" else 64
    need(len(headers) == 256 and len(writers) == 2 * height * 8, "wrong tile size")
    need(kind in WIDTH and type(k) is int and 0 <= k < 8, "wrong branch")
    exchange = route is not None and route.changes(WIDTH[kind]) and not k % 2
    warps = defaultdict(list)
    for tid, (bank, packet, broadcast) in enumerate(headers):
        row = (tid // 4) % height
        expected = (tid // 2) % 2
        origin = (row * 8 + k) * 9
        redirected = exchange and tid % 2 == route.payload_lane
        need(
            type(bank) is type(packet) is type(broadcast) is int
            and bank == expected
            and packet == origin + int(redirected)
            and broadcast == (tid ^ int(redirected))
            and headers[broadcast][:2] == (expected, origin),
            "unbound coefficient",
        )
        warps[-1, tid // 32].append((bank, packet))
    taken = set()
    used = set()
    moved = 0
    for step, tid, bank, packet, destination in writers:
        need(
            type(step)
            is type(tid)
            is type(bank)
            is type(packet)
            is type(destination)
            is int
            and 0 <= tid < 256
            and (step, tid) not in used
            and destination not in taken
            and 0 <= destination < 2 * height * 8,
            "duplicate lane or destination",
        )
        used.add((step, tid))
        taken.add(destination)
        r, offset = divmod(destination, 8)
        q = (r % 8) ^ offset
        local = 8 * (r // 16) + r % 8
        need(
            (bank, packet) == ((r // 8) % 2, (local * 8 + k) * 9 + 1 + q),
            "wrong packet or bank",
        )
        if step == -1:
            need(
                exchange
                and not route.ablation
                and tid % 2 == route.payload_lane
                and q == 0
                and headers[tid][:2] == (bank, packet)
                and (kind != "pair" or tid < 128),
                "unowned direct store",
            )
            moved += 1
        else:
            need(
                step == r // 32 and tid == 8 * (r % 32) + q,
                "wrong asynchronous producer",
            )
            warps[step, tid // 32].append((bank, packet))
    expected = 2 * height if exchange and not route.ablation else 0
    need(
        moved == expected and len(taken) == 2 * height * 8,
        "incomplete cooperative transfer",
    )
    need(len(warps) == 8 * (1 + height // 16), "missing warp instruction")
    return warps, moved


def _count(events, starts):
    # The next CTA starts a multiple of 128 bytes later in each bank.
    counts = Counter()
    for warp in events.values():
        addresses = [packet + bank * PLANE + starts[bank] for bank, packet in warp]
        counts[32] += len({x // 2 for x in addresses})
        counts[128] += len({x // 8 for x in addresses})
    return counts


def audit(a, kind):
    route = a.route
    width = WIDTH[kind]
    copies = 16 if kind == "pair" else 8
    costs = {(x, y): Counter() for x in range(0, 8, 2) for y in range(0, 8, 2)}
    edges = []
    total = 0
    for k in range(8):
        headers, writers = issue(kind, k, route)
        warps, moved = check(kind, k, route, headers, writers)
        edges.append(sha(encode([headers, writers])))
        total += moved * copies
        for starts, count in costs.items():
            count.update(_count(warps, starts))
    units = set()
    for starts, count in costs.items():
        current = [count[32] * copies, count[128] * copies]
        expected = [
            sum(u)
            for u in zip(
                *periodic.prices(periodic.ORIGINAL, kind == "pair", 0), strict=True
            )
        ]
        if route:
            predictions = [route.charge(width, 16 * offset) for offset in starts]
            same(predictions[0], predictions[1])
            same(predictions[0]["old"], expected)
            expected = predictions[0]["new"]
            same(total * 16, predictions[0]["bytes_redirected"])
        same(current, expected)
        units.add(tuple(current))
    need(len(units) == 1, "alignment-dependent address charge")
    return {
        "sectors_segments": list(units.pop()),
        "replaced_packets": total,
        "destinations": 65536,
        "valid_phases": len(costs),
        "path": sha(encode(edges)),
    }


def proof(a, original, after):
    need(
        writer.restore(a, after) == original == writer.restore(a, after, original),
        "different load source",
    )
    route = a.route
    count = 0 if not route else 1 if route.folded_only else 3
    stored = count if route and not route.ablation else 0
    need(
        after.count("home729=") == stored
        and after.count("w0=__shfl_sync(") == count
        and after.count(writer.MASK) == {0: 0, 1: 4, 3: 9}[stored],
        "missing copy mask or header broadcast",
    )
    return {
        "work": {k: audit(a, k) for k in writer.KINDS},
        "parent": sha(original.encode()),
        "source": sha(after.encode()),
        "lowering": writer.binding(a, original),
        "performance": None,
        **writer.DENY,
    }
