"""Prove a compact block index before converting to a pointer.

Learn the disjoint bit runs of a fused weight row from a layout oracle.
Proof covers the cross product of all admissible high and low bits. The
base address of either plane stays at pointer width.
"""

from dataclasses import dataclass

from ._experience_store import encode, sha
from .expert_transfer import require


@dataclass(frozen=True)
class Layout:
    experts: int = 256
    rows: int = 512
    depth: int = 8
    tile: int = 32
    stripe: int = 8
    width: int = 144

    def __post_init__(self):
        shape = (self.experts, self.rows, self.depth, self.tile, self.stripe)
        require(
            all(type(i) is int and 0 < i <= 4096 and i & (i - 1) == 0 for i in shape)
            and type(self.width) is int
            and 0 < self.width <= 512
            and self.width % 16 == 0
            and self.stripe <= self.tile <= 128
            and self.tile <= self.rows
            and self.depth <= 64
            and self.experts * self.rows * self.depth * self.width <= 1 << 31
        )

    @property
    def step(self):
        return self.tile * self.depth

    @property
    def end(self):
        return self.experts * self.rows * self.depth

    def reference(self, r):
        require(type(r) is int and 0 <= r < 2 * self.tile)
        group, within = divmod(r, self.stripe)
        return bool(group % 2), (group // 2 * self.stripe + within) * self.depth


@dataclass(frozen=True)
class Index:
    select: int
    runs: tuple

    def __post_init__(self):
        require(
            type(self.select) is int
            and 0 < self.select <= 128
            and self.select & (self.select - 1) == 0
            and type(self.runs) is tuple
            and 0 < len(self.runs) <= 8
        )
        used = self.select
        out = 0
        for pair in self.runs:
            require(type(pair) is tuple and len(pair) == 2)
            mask, shift = pair
            require(
                type(mask) is type(shift) is int
                and 0 < mask < 256
                and -7 <= shift <= 16
            )
            high = apply(mask, shift)
            require(not (used & mask or out & high) and apply(high, -shift) == mask)
            used |= mask
            out |= high

    def record(self):
        return [self.select, [list(i) for i in self.runs]]

    def row(self, r):
        require(type(r) is int and 0 <= r < 256)
        return bool(r & self.select), sum(apply(r & mask, s) for mask, s in self.runs)


def apply(value, shift):
    return value << shift if shift >= 0 else value >> -shift


def discover(layout):
    require(type(layout) is Layout and layout.tile > 1)
    groups = {}
    select = 0
    for bit in range(layout.tile.bit_length()):
        plane, value = layout.reference(1 << bit)
        if plane:
            require(not value and not select)
            select = 1 << bit
        else:
            require(value > 0 and value & (value - 1) == 0)
            delta = value.bit_length() - bit - 1
            groups[delta] = groups.get(delta, 0) | (1 << bit)
    return Index(
        select, tuple((mask, s) for s, mask in sorted(groups.items(), reverse=True))
    )


def proof(layout, index):
    require(type(layout) is Layout and type(index) is Index)
    step = layout.step
    seen = set()
    for r in range(layout.tile * 2):
        plane, local = index.row(r)
        require(layout.reference(r) == (plane, local))
        for k in range(layout.depth):
            require(local & k == 0 and 0 <= local + k < step)
            seen.add((plane, local | k))
    require(len(seen) == step * 2)
    # A tile starts on a multiple of step. Therefore the top bits
    # never overlap any local bit, including both K positions.
    count = layout.end // step
    require(
        count > 0
        and layout.end == step * count
        and step & (step - 1) == 0
        and layout.end * layout.width - 1 < 1 << 31
        and ((layout.end - step) | (step - 1)) == layout.end - 1
    )
    return {
        "record": index.record(),
        "low": len(seen),
        "tiles": count,
        "identities": len(seen) * count,
        "max_byte": layout.end * layout.width - 1,
    }


def select_experiment(primary, challenge, expected):
    require([sha(encode(row) + b"\n") for row in (primary, challenge)] == expected)
    require(
        not any(
            row[k]
            for row in (primary, challenge)
            for k in ("grant", "eligible", "service", "device", "winner", "g2")
        )
    )
    baseline = primary["by_cell"]
    arms = sorted(k[1:] for k in baseline if k[0] == "2")
    cells = challenge["by_cell"]
    require(len(arms) == 8 and set(cells) == {i + k for i in "01" for k in arms})
    affected = retained = repaired = lost = 0
    for key, cell in cells.items():
        old = baseline["2" + key[1:]]
        require("opcode" in old["label"]["veto"])
        affected += cell["extra"] == {"IADD3.X": 2}
        retained += "opcode" in cell["label"]["veto"]
        a, b = (item["label"]["lead"][1] >= 0 for item in (old, cell))
        lost += a and not b
        repaired += b and not a
    plan = {
        "retained": retained,
        "affected": affected,
        "repaired": repaired,
        "lost": lost,
        "next": "pause",
        "service": False,
        "grant": False,
        "device": False,
        "g2": False,
        "ttft": None,
    }
    if affected != len(cells) or retained != len(cells) or lost <= repaired:
        return plan
    layout = Layout()
    index = discover(layout)
    return plan | {
        "next": "fold_integer_block_index",
        "arms": arms,
        "witness": proof(layout, index),
        "parent": "2",
        "hypotheses": [
            {"operator": op, "sites": site} for op in ("+", "|") for site in (1, 2, 3)
        ],
    }
