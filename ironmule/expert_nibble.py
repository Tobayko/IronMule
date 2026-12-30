"""Discover exact nibble extraction and compensation identities.

The output describes a new family of experiments. No source text, caller
supplied expression or executable is evaluated here. The proof covers
32 signed multipliers and finite binary16 scales widened to binary32.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product

from ._experience_store import encode, sha

MASKS = tuple(sorted(((1 << n) - 1) << a for n in range(1, 9) for a in range(9 - n)))
DEPTH = 32
DOT_LIMIT = (15 << 4) * 128 * DEPTH


def _check(ok):
    if not ok:
        raise ValueError("unverified dot identity")


@dataclass(frozen=True)
class Extract:
    mask: int
    shift: int
    signed: bool

    def __post_init__(self):
        _check(
            type(self.mask) is int
            and self.mask in MASKS
            and type(self.shift) is int
            and 0 <= self.shift < 8
            and type(self.signed) is bool
        )

    def byte(self, w):
        _check(type(w) is int and 0 <= w < 256)
        x = (w >> self.shift) & self.mask
        return x - 256 if self.signed and x >= 128 else x

    def terms(self):
        return [self.mask, self.shift, self.signed]


@dataclass(frozen=True)
class Identity:
    high: bool
    rule: Extract
    exponent: int

    def __post_init__(self):
        _check(
            type(self.high) is bool
            and type(self.rule) is Extract
            and type(self.exponent) is int
            and 0 <= self.exponent <= 4
        )
        _check(compatible(self.rule, self.high) == self.exponent)

    @property
    def denominator(self):
        return 1 << self.exponent

    @property
    def word(self):
        return 0x01010101 * self.rule.mask

    def key(self):
        return (self.cost(0), self.exponent, not self.rule.signed, self.rule.terms())

    def cost(self, early):
        # 8 fragments of each kind per double step, 4 words per
        # fragment. Per changed nibble, two independent scales can
        # each correct 8 consumers with just two upstream operations.
        _check(type(early) is int and 0 <= early <= 2)
        return 32 * (1 + int(self.rule.shift > 0)) + (
            16 - 6 * early if self.exponent else 0
        )

    def result(self):
        return {
            "source": self.rule.terms(),
            "exponent": self.exponent,
            "word_mask": self.word,
            "cost": [self.cost(i) for i in range(3)],
        }


def compatible(rule, high):
    _check(type(rule) is Extract and type(high) is bool)
    if rule.mask << rule.shift > 255:
        return None  # would collect bits from a neighbouring byte
    target = 4 * int(high)
    factor = rule.byte(1 << target)
    if factor <= 0 or factor & (factor - 1):
        return None
    if not all(rule.byte(i) == ((i >> target) & 15) * factor for i in range(256)):
        return None
    return factor.bit_length() - 1


def identities(high):
    _check(type(high) is bool)
    accepted = []
    for args in product(MASKS, range(8), (True, False)):
        rule = Extract(*args)
        gain = compatible(rule, high)
        if gain is not None:
            accepted.append(Identity(high, rule, gain))
    return tuple(sorted(accepted, key=Identity.key))


def dot(rule, packed, right):
    _check(
        type(rule) is Identity
        and type(packed) is type(right) is bytes
        and len(packed) == len(right) == DEPTH
    )
    total = sum(
        rule.rule.byte(a) * (b if b < 128 else b - 256)
        for a, b in zip(packed, right, strict=True)
    )
    _check(abs(total) <= DOT_LIMIT and total % rule.denominator == 0)
    return total


def exact_bounds(rule):
    """Bound FP significands and exponents before the unchanged FMA.

    Every integer dot and every product of two finite half scales is exact
    in binary32. The reciprocal is a power of two applied after widening.
    The two real inputs to the FMA thus multiply to the original real
    product. No reassociation of the sum or minimum term is permitted.
    """
    _check(type(rule) is Identity)
    bound = 15 * 128 * DEPTH * rule.denominator
    significant = ((2**11 - 1) ** 2).bit_length()
    minimum = -24 * 2 - rule.exponent
    maximum = 16 * 2 - rule.exponent
    _check(
        bound <= DOT_LIMIT
        and bound < 2**24
        and significant <= 24
        and minimum >= -126
        and maximum + bound.bit_length() < 128
    )
    return {
        "magnitude": bound,
        "integer_bits": bound.bit_length(),
        "scale_bits": significant,
        "lowest_nonzero_exponent": minimum,
        "upper_exclusive_exponent": maximum,
        "finite_scale_only": True,
        "initial_accumulator": 0,
    }


def check_products(rule):
    _check(type(rule) is Identity)
    table = Counter()
    for i in range(256):
        target = i // 16 if rule.high else i % 16
        actual = rule.rule.byte(i)
        for j in range(-128, 128):
            _check(actual * j == (target * j) << rule.exponent)
            table[actual * j] += 1
    return {
        "pairs": table.total(),
        "span": [min(table), max(table)],
        "identity": sha(encode(sorted([k, v] for k, v in table.items()))),
    }


def propose():
    groups = [identities(high) for high in (False, True)]
    result = {}
    for high, group in enumerate(groups):
        nominee = group[0]
        direct = Identity(bool(high), Extract(15, 4 * high, True), 0)
        _check(nominee.cost(0) <= direct.cost(0))
        result["high" if high else "low"] = {
            "examined": len(MASKS) * 16,
            "valid": [r.result() for r in group],
            "selected": nominee.result(),
            "reference": direct.result(),
            "bound": exact_bounds(nominee),
            "products": check_products(nominee),
        }
    return {
        "per_nibble": result,
        "depth": DEPTH,
        "output": "program_only",
        "device": False,
        "cost_unit": "source_operations_per_two_K_steps",
        "grant": False,
        "service_time": None,
    }
