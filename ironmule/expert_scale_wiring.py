"""Synthesize a bounded byte selection network for Q4_K scale codes.

Every operation connects individual input bits or the zero register to
the result. This proof domain excludes sign replication, mode-dependent
selectors and arithmetic. Equal-length alternatives retain an incumbent.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from ._experience_store import encode, sha
from .trial_history import require

ZERO = -1
ORIGIN = tuple(range(32))
MODES = ("mask", "shift", "permute")


def target(index):
    require(type(index) is int and index in range(4))
    return ORIGIN[index * 8 : index * 8 + 8] + (ZERO,) * 24


@dataclass(frozen=True, slots=True)
class Op:
    name: str
    parameter: int

    def __post_init__(self):
        require(
            type(self.name) is str
            and self.name in MODES
            and type(self.parameter) is int
        )
        i = self.parameter
        require(
            (self.name == "mask" and i == 255)
            or (self.name == "shift" and i in (8, 16, 24))
            or (self.name == "permute" and 0 <= i <= 65535 and i & 0x8888 == 0)
        )

    def apply(self, bits):
        require(
            type(bits) is tuple
            and len(bits) == 32
            and all(type(v) is int and ZERO <= v < 32 for v in bits)
        )
        p = self.parameter
        if self.name == "mask":
            return tuple(b if (p >> i) & 1 else ZERO for i, b in enumerate(bits))
        if self.name == "shift":
            return bits[p:] + (ZERO,) * p
        bank = bits + (ZERO,) * 32
        return tuple(bank[8 * ((p >> (4 * (i // 8))) & 7) + i % 8] for i in range(32))

    def run(self, x):
        require(type(x) is int and 0 <= x < 1 << 32)
        if self.name == "mask":
            return x & self.parameter
        if self.name == "shift":
            return x >> self.parameter
        data = x.to_bytes(4, "little") + bytes(4)
        return int.from_bytes(
            bytes(data[(self.parameter >> (4 * j)) & 7] for j in range(4)), "little"
        )


def incumbent(index):
    target(index)
    return ((Op("shift", 8 * index),) if index else ()) + (
        (Op("mask", 255),) if index < 3 else ()
    )


def apply(program):
    require(type(program) is tuple and 1 <= len(program) <= 2)
    result = ORIGIN
    for op in program:
        require(type(op) is Op)
        result = op.apply(result)
    return result


@lru_cache(maxsize=1)
def _networks():
    # An incumbent already solves each goal in at most two sites, so
    # every strict improvement must be a one-site network.
    goals = tuple(target(i) for i in range(4))
    require(ORIGIN not in goals)
    ops = [Op("mask", 255), *(Op("shift", v) for v in (8, 16, 24))]
    ops.extend(
        Op("permute", a | (b << 4) | (c << 8) | (d << 12))
        for a, b, c, d in product(range(8), repeat=4)
    )
    require(len(set(ops)) == 4100)
    families = [[] for _ in range(4)]
    for op in ops:
        bits = op.apply(ORIGIN)
        if bits in goals:
            families[goals.index(bits)].append(op)
    return tuple(
        tuple(sorted(f, key=lambda op: (MODES.index(op.name), op.parameter)))
        for f in families
    )


def search(index):
    goal = target(index)
    old = incumbent(index)
    same = _networks()[index]
    require(apply(old) == goal and same)
    new = (same[0],) if len(old) > 1 else old
    require(apply(new) == goal)
    return new, len(same)


def prove(index, program):
    goal = target(index)
    require(apply(program) == goal)
    for x in (0, 0xFFFFFFFF, *(1 << j for j in range(32))):
        result = x
        for op in program:
            result = op.run(result)
        require(result == x.to_bytes(4, "little")[index])
    return sha(
        encode({"source": goal, "program": [[o.name, o.parameter] for o in program]})
    )


def panel(mask):
    require(type(mask) is int and mask in range(8))
    cells = []
    for index in range(4):
        base = incumbent(index)
        alternative, n = search(index)
        selected = (
            alternative if index in (1, 2) and (mask >> (index - 1)) & 1 else base
        )
        cells.append(
            {
                "byte": index,
                "proof": prove(index, selected),
                "shortest": n,
                "sites": len(selected),
                "program": [[o.name, o.parameter] for o in selected],
            }
        )
    return {
        "codes": cells,
        "raw": bool(mask & 4),
        "candidate_count": 4100,
        "forecast": 4
        * (
            sum(len(incumbent(i)) - cells[i]["sites"] for i in range(4))
            + int(bool(mask & 4))
        ),
    }


def extract(name, index):
    """Emit a single immediate selector with a fixed, all-zero second source."""
    require(type(name) is str and name in ("s", "m"))
    (cell,), _ = search(index)
    require(cell.name == "permute" and len(incumbent(index)) == 2)
    prove(index, (cell,))
    return f'asm("prmt.b32 %0, %1, 0, 0x{cell.parameter:04x};" : "=r"(pick665) : "r"({name}));'
