"""Lower a proved affine storage permutation to SM86 weight addresses.

No reader is installed by this module. Inputs to the derived address are
the existing block offset (in K blocks), local row and packet lane. The
CTA is either a whole 64-row tile or its lower/upper 32-row half.
"""

from dataclasses import dataclass

from . import expert_stripe_program as program

layout = program.layout


def _check(rule):
    if not rule:
        raise ValueError("unverified stripe address")


@dataclass(frozen=True, slots=True)
class Path:
    stripe: layout.Stripe
    header: bool
    paired: bool

    def __post_init__(self):
        _check(
            type(self.stripe) is layout.Stripe
            and type(self.header) is type(self.paired) is bool
            and self.stripe.rows in (8, 64)
            and self.stripe.depth in (1, 8)
        )

    @property
    def height(self):
        return 32 if self.paired else 64

    @property
    def length(self):
        return 16 if self.header else 128

    @property
    def step(self):
        return self.stripe.odd_bytes[0 if self.header else 1]

    def reduce(self):
        """Reduce the four axes to one tile anchor and a linear K advance."""
        s = self.stripe
        _, ops, _ = program.program(s)
        op = ops[0 if self.header else 1]
        group, section, z, row = op.right.coefficients
        _check(
            group == s.rows * 1152
            and section + z == self.step
            and section * z == 0
            and row == self.length == op.width
        )
        # 64 consecutive rows divide both the plane and one expert exactly.
        return op.right.origin, group, section + z, row

    def terms(self):
        """(field, bit mask, shift, byte scale). Scale is always positive."""
        origin, group, k, row = self.reduce()
        fields = []
        # offset_x = 8 * tile_first, within a 256-expert bank.
        if self.stripe.rows == 8:
            fields.append(("offset_x", 0, 0, 144))
            fields.append(("row", 0, 3, group))
            fields.append(("row", 7, 0, row))
        elif self.paired:
            fields.append(("offset_x", 0, 9, group))
            fields.append(("offset_x", 256, 3, row))
            fields.append(("row", 0, 0, row))
        else:
            fields.append(("offset_x", 0, 0, 144))
            fields.append(("row", 0, 0, row))
        fields.append(("k", 0, 0, k))
        if not self.header:
            fields.append(("chunk", 0, 0, 16))
        return origin, tuple(fields)

    def cuda(self, rhs, depth):
        _check(
            rhs in ("((r&7)|((r&112)>>1))", "((r&7)|((r&48)>>1))", "(tid>>2)")
            and depth in ("kb0", "index459", "(kb0-odd554)")
        )
        origin, coeff = self.terms()
        expr = {"offset_x": "offset_x", "row": rhs, "k": depth, "chunk": "(tid&7)"}
        parts = [str(origin) + "u"] if origin else []
        for field, mask, shift, scale in coeff:
            name = "static_cast<unsigned>(" + expr[field] + ")"
            if mask:
                name = f"({name}&{mask}u)"
            if shift:
                name = f"({name}>>{shift}u)"
            parts.append(f"{name}*{scale}u")
        return " + ".join(parts)


def prove(path):
    """Check all aligned tile origins in one expert and the final expert bank.

    All higher expert bits enter only through the unmasked tile anchor.
    Moving by one expert advances that term by PLANE and no other term.
    """
    _check(type(path) is Path)
    origin, terms = path.terms()
    stride = 0
    for field, mask, shift, scale in terms:
        if field == "offset_x":
            _check(shift < 12 and 0 <= mask < 4096)
            if not mask:
                stride += scale * (4096 >> shift)
    _check(stride == layout.PLANE and 256 * stride <= 1 << 31)
    expected = path.stripe
    total = 0
    for start in range(0, 512, path.height):
        for row in range(path.height):
            for k in range(8):
                use = range(1) if path.header else range(8)
                for part in use:
                    v = {"offset_x": 8 * start, "row": row, "k": k, "chunk": part}
                    out = origin
                    for field, mask, shift, scale in terms:
                        a = v[field]
                        out += ((a & mask if mask else a) >> shift) * scale
                    original = 16 * expected.packet(
                        start + row, k, part + int(not path.header)
                    )
                    _check(out == original and 0 <= out < stride and out % 16 == 0)
                    _check(
                        expected.inverse(out // 16)
                        == ((start + row) * 8 + k) * 9 + part + int(not path.header)
                    )
                    _check(255 * stride + out + 16 <= 256 * layout.PLANE)
                    total += 1
    return {
        "packets": total,
        "logical": total * 256,
        "stride": stride,
        "constant": origin,
        "axes": [list(t) for t in terms],
    }
