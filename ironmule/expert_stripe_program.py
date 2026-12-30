"""Synthesize finite packet-copy programs from two distinct Q4_K layouts.

Address coefficients are inferred at the corners of a stripe and proved on
its entire plane. Only bytes move. Execution belongs to the isolated lab.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from . import expert_sector_layout as layout
from ._experience_store import encode, sha

PLANE = layout.PLANE
FIELDS = ("g", "s", "z", "r")


def _check(rule):
    if not rule:
        raise ValueError("unverified stripe program")


@dataclass(frozen=True, slots=True)
class Affine:
    origin: int
    coefficients: tuple[int, int, int, int]

    def __post_init__(self):
        _check(
            type(self.coefficients) is tuple and len(self.coefficients) == len(FIELDS)
        )
        _check(
            all(
                type(v) is int and 0 <= v < PLANE and v % 16 == 0
                for v in (self.origin, *self.coefficients)
            )
        )

    def offset(self, index):
        return self.origin + sum(
            a * b for a, b in zip(index, self.coefficients, strict=True)
        )

    def expression(self):
        terms = [
            f"{n}u*{k}" for n, k in zip(self.coefficients, FIELDS, strict=True) if n
        ]
        return " + ".join([f"{self.origin}u", *terms])


@dataclass(frozen=True, slots=True)
class Move:
    width: int
    left: Affine
    right: Affine

    def __post_init__(self):
        _check(
            type(self.width) is int
            and self.width in (16, 128)
            and type(self.left) is type(self.right) is Affine
        )

    def wire(self):
        return [
            self.width,
            [self.left.origin, *self.left.coefficients],
            [self.right.origin, *self.right.coefficients],
        ]


def sizes(shape):
    _check(type(shape) is layout.Stripe)
    return 512 // shape.rows, 8 // shape.depth, shape.depth, shape.rows


def _fit(shape, side, part):
    dims = sizes(shape)

    def value(g, s, z, r):
        return 16 * side.packet(g * shape.rows + r, s * shape.depth + z, part)

    origin = value(0, 0, 0, 0)
    steps = tuple(
        value(*(int(i == j) for j in range(4))) - origin if dims[i] > 1 else 0
        for i in range(4)
    )
    return Affine(origin, steps)


def validate(shape, ops):
    """Prove the two independent byte regions are exact everywhere."""
    dims = sizes(shape)
    _check(
        type(ops) is tuple
        and len(ops) == 2
        and all(type(op) is Move for op in ops)
        and [m.width for m in ops] == [16, 128]
    )
    visited = bytearray(layout.EXTENT)
    for idx in product(*(range(v) for v in dims)):
        g, s, z, r = idx
        row = g * shape.rows + r
        k = s * shape.depth + z
        for part, op in enumerate(ops):
            old, new = op.left.offset(idx), op.right.offset(idx)
            _check(
                old == ((row * 8 + k) * 9 + part) * 16
                and old + op.width <= PLANE
                and new + op.width <= PLANE
            )
            for i in range(op.width // 16):
                p = new // 16 + i
                _check(not visited[p] and shape.inverse(p) == old // 16 + i)
                visited[p] = 1
    _check(all(visited))
    return sha(encode([shape.identity(), dims, [op.wire() for op in ops]]))


@lru_cache(maxsize=80)
def program(shape):
    dims = sizes(shape)
    ops = tuple(
        Move(n, _fit(shape, layout.ORIGINAL, i), _fit(shape, shape, i))
        for i, n in enumerate((16, 128))
    )
    return dims, ops, validate(shape, ops)


def render(shape, reverse):
    """Emit the forward or inverse function, dropping singleton coefficients."""
    _check(type(shape) is layout.Stripe and type(reverse) is bool)
    dims, ops, _ = program(shape)
    ordered = ("g", "s", "z", "r") if not reverse else ("g", "r", "s", "z")
    bounds = dict(zip(FIELDS, dims, strict=True))
    lines = [
        "static void "
        + label(shape, reverse)
        + "(const unsigned char *__restrict src, unsigned char *__restrict dst) {"
    ]
    for k in ordered:
        if bounds[k] > 1:
            lines.append(f"    for(unsigned {k}=0; {k}<{bounds[k]}u; ++{k})")
    lines.append("    {")
    for op in ops:
        a, b = (op.right, op.left) if reverse else (op.left, op.right)
        lines.append(
            f"        __builtin_memcpy(dst + ({b.expression()}), src + ({a.expression()}), {op.width}u);"
        )
    return "\n".join([*lines, "    }", "}"])


def label(shape, reverse):
    _check(type(shape) is layout.Stripe and type(reverse) is bool)
    name = "restore" if reverse else "pack"
    return f"{name}_{shape.rows}_{shape.depth}_{int(shape.first)}"


def panel(winners):
    """A 2×2×2 ablation over the minimal warp and whole CTA row spans."""
    _check(
        type(winners) is tuple
        and len(set(winners)) == len(winners)
        and all(type(v) is layout.Stripe for v in winners)
    )
    dims = {(v.rows, v.depth, v.first) for v in winners}
    expected = set(product((8, 16, 32, 64, 128, 256, 512), (1, 2, 4, 8), (True, False)))
    _check(dims == expected)
    return tuple(
        layout.Stripe(*values) for values in product((8, 64), (1, 8), (True, False))
    )
