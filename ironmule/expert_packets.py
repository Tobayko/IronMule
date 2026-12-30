"""Discover uniform byte displacements from actual Q4 tile geometry.

A packet is one 16-byte vector. The input bases keep their original
pointer width. Coverage is per weight plane and includes the alignment
and extent of every packet. Nothing in this module enables execution.
"""

from dataclasses import dataclass
from functools import lru_cache

from .expert_tile_index import Layout
from .expert_transfer import require

LANES = 256
VECTOR = 16


@dataclass(frozen=True)
class Packet:
    half: int
    row: int
    offset: int

    def __post_init__(self):
        require(
            type(self.half) is type(self.row) is type(self.offset) is int
            and self.half in (0, 1)
            and 0 <= self.row < 8
            and 0 <= self.offset < 1 << 16
            and self.offset % VECTOR == 0
        )

    def record(self):
        return [self.half, self.row, self.offset]


def dimensions(layout):
    require(type(layout) is Layout and layout.depth >= 2 and layout.width > VECTOR)
    packet_count = layout.width // VECTOR - 1
    require(packet_count > 0 and LANES % packet_count == 0)
    rows = LANES // packet_count
    n, rest = divmod(2 * layout.tile, rows)
    require(not rest and 0 < n <= 8)
    return n, rows, packet_count


def source(layout, tid, step, k):
    n, rows, count = dimensions(layout)
    require(
        all(type(x) is int for x in (tid, step, k))
        and 0 <= tid < LANES
        and 0 <= step < n
        and 0 <= k < layout.depth
    )
    line, lane = divmod(tid, count)
    gate, block = layout.reference(line + step * rows)
    return gate, (block + k) * layout.width + (lane + 1) * VECTOR


@lru_cache(maxsize=32, typed=True)
def _offsets(layout):
    """Infer a displacement only when the two sources agree in every lane."""
    n = dimensions(layout)[0]
    table = {}
    matches = []
    for half in range(2):
        for step in range(n):
            run = tuple(source(layout, t, step, half) for t in range(LANES))
            for anchor, base in table.items():
                if anchor[0] > half or anchor[1] > step:
                    continue
                differences = {
                    b - a if i == j else -1
                    for (i, a), (j, b) in zip(base, run, strict=True)
                }
                if len(differences) == 1:
                    delta = differences.pop()
                    if 0 <= delta < 1 << 16:
                        result = Packet(*anchor, delta)
                        # Record the entire sparse relation, not the first witness.
                        matches.append((half, step, result))
            table[half, step] = run
    return tuple(matches)


def discover(layout, rows, depth):
    require(type(rows) is type(depth) is bool)
    n = dimensions(layout)[0]
    table = {(i, j): Packet(i, j, 0) for i in range(2) for j in range(n)}
    for half, step, choice in _offsets(layout):
        if (depth or choice.half == half) and (rows or choice.row == step):
            old = table[half, step]
            # Pick the earliest legal anchor deterministically.
            if (choice.half, choice.row) < (old.half, old.row):
                table[half, step] = choice
    return tuple(table.values())


def verify(layout, sequence):
    """Independent exhaustive low-part check, followed by tile translation."""
    n, rows, count = dimensions(layout)
    require(
        type(sequence) is tuple
        and len(sequence) == 2 * n
        and all(type(x) is Packet for x in sequence)
    )
    addresses = set()
    stride = layout.step * layout.width
    for i, packet in enumerate(sequence):
        half, step = divmod(i, n)
        require(
            packet.half <= half
            and packet.row <= step
            and sequence[packet.half * n + packet.row]
            == Packet(packet.half, packet.row, 0)
        )
        for tid in range(LANES):
            logical = tid // count + step * rows
            stripe, inner = divmod(logical, layout.stripe)
            row = (stripe // 2) * layout.stripe + inner
            for k in range(0, layout.depth, 2):
                start = (row * layout.depth + k + half) * layout.width
                expect = start + (1 + tid % count) * VECTOR
                gate, anchor = source(layout, tid, packet.row, k + packet.half)
                require(
                    gate == bool(stripe & 1)
                    and expect == anchor + packet.offset
                    and 0 <= anchor <= expect <= stride - VECTOR
                    and expect % VECTOR == 0
                    and start + VECTOR <= expect <= start + layout.width - VECTOR
                )
                addresses.add((gate, expect))
    tiles = layout.end // layout.step
    size = layout.end * layout.width
    require(
        len(addresses) == 2 * layout.step * count == layout.depth * n * LANES
        and tiles * stride == size
        and size <= 1 << 31
        and (tiles - 1) * stride + max(a for _, a in addresses) == size - VECTOR
    )
    return {
        "packets": [p.record() for p in sequence],
        "local": len(addresses),
        "tiles": tiles,
        "packets_checked": len(addresses) * tiles,
        "max_byte": size - 1,
        "anchors": len({(p.half, p.row) for p in sequence}),
    }


def plan(diagnosis):
    require(
        diagnosis["grant"] is False
        and diagnosis["device"] is False
        and diagnosis["service"] is False
        and diagnosis["ttft"] is None
    )
    if (
        diagnosis["issued"] <= 0
        or diagnosis["next"] != "reduce_repeated_single_path_work"
        or diagnosis["bottleneck_in_counts"] != "single_front"
        or not diagnosis["single"]
    ):
        return {"next": "pause", "grant": False}
    threshold = diagnosis["minimum"]
    levels = [threshold[k]["sites"] for k in ("single", "both")]
    require(all(type(n) is int and n > 0 for n in levels))
    proposal = {}
    for tile in (64, 32):
        layout = Layout(tile=tile)
        name = "single" if tile == 64 else "pair"
        tests = (0, 1, 2, 3) if tile == 64 else (0, 3)
        proposal[name] = {
            str(i): verify(layout, discover(layout, bool(i & 1), bool(i & 2)))
            for i in tests
        }
        if proposal[name]["3"]["anchors"] >= proposal[name]["0"]["anchors"]:
            return {"next": "pause", "grant": False}
    return {
        "next": "factor_weight_packets",
        "threshold": levels,
        "records": proposal,
        "layouts": [
            {"single": str(i & 3), "pair": "3" if i & 4 else "0"} for i in range(8)
        ],
        "device": False,
        "service": False,
        "grant": False,
        "ttft": None,
        "g2": False,
    }
