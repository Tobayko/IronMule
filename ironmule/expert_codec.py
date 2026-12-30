"""Synthesize paired expert hints for isolated, unsigned C++/CUDA checks.

The search owns no compiler, launcher or file. Programs are closed arithmetic
expressions over a bounded expert and a pairing decision. All production
activations continue to use an independently qualified table and reader.
"""

from dataclasses import dataclass
from itertools import product


def _check(test):
    if not test:
        raise ValueError("invalid expert encoding")


_LIMIT = (1 << 32) - 1
_EXPERTS = 256
_TILES = 16
_ARGUMENTS = {"expert": _EXPERTS - 1, "decision": _TILES, "word": _LIMIT}
_OPERATORS = {"<<", ">>", "|", "&", "^", "+", "*", "<=", "==", "&&"}


@dataclass(frozen=True)
class Expr:
    """An unsigned word or a predicate with an upper bound."""

    token: str | int
    left: "Expr|None" = None
    right: "Expr|None" = None

    def __post_init__(self):
        if self.left is None and self.right is None:
            _check(
                (type(self.token) is int and 0 <= self.token <= _LIMIT)
                or (type(self.token) is str and self.token in _ARGUMENTS)
            )
            return
        _check(
            type(self.token) is str
            and self.token in _OPERATORS
            and type(self.left) is Expr
            and type(self.right) is Expr
        )
        boolean = self.token == "&&"
        _check(self.left.boolean == self.right.boolean == boolean)
        if self.token in ("<<", ">>"):
            _check(type(self.right.token) is int and self.right.token < 32)
        _check(self.maximum <= _LIMIT)

    @property
    def boolean(self):
        return self.token in ("==", "<=", "&&")

    @property
    def maximum(self):
        """Conservative upper bound. No wraparound or signed shifts."""
        if self.left is None:
            return self.token if type(self.token) is int else _ARGUMENTS[self.token]
        a = self.left.maximum
        b = self.right.maximum
        if self.boolean:
            return 1
        if self.token == "&":
            return min(a, b)
        if self.token in ("|", "^"):
            return (1 << max(a, b).bit_length()) - 1
        if self.token == "<<":
            return a << b
        if self.token == ">>":
            return a >> b
        if self.token == "+":
            return a + b
        return a * b

    def value(self, **inputs):
        """Independent scalar evaluation, only for diagnostics."""
        if self.left is None:
            if type(self.token) is int:
                return self.token
            v = inputs.get(self.token)
            _check(type(v) is int and 0 <= v <= self.maximum)
            return v
        a = self.left.value(**inputs)
        b = self.right.value(**inputs)
        match self.token:
            case "&":
                return a & b
            case "|":
                return a | b
            case "^":
                return a ^ b
            case "<<":
                return a << b
            case ">>":
                return a >> b
            case "+":
                return a + b
            case "*":
                return a * b
            case "<=":
                return a <= b
            case "==":
                return a == b
            case "&&":
                return a and b
            case _:
                raise ValueError("invalid arithmetic")

    def cxx(self):
        if self.left is None:
            return str(self.token) + "u" if type(self.token) is int else self.token
        return f"({self.left.cxx()} {self.token} {self.right.cxx()})"


@dataclass(frozen=True, order=True)
class Format:
    """Physical placement and two independent identities for pack and check."""

    bits: int
    code_first: bool
    low: bool
    multiply: bool
    sum_check: bool

    def __post_init__(self):
        minimum = (_EXPERTS - 1).bit_length() + _TILES.bit_length()
        _check(type(self.bits) is int and minimum <= self.bits <= 16)
        _check(
            all(
                type(v) is bool
                for v in (self.code_first, self.low, self.multiply, self.sum_check)
            )
        )
        # Signed int32_t is the existing storage. Keep the high sign bit clear.
        _check(not (self.bits == 16 and self.low))

    @property
    def key(self):
        return (
            "h"
            + str(self.bits)
            + "".join(
                str(int(v))
                for v in (self.code_first, self.low, self.multiply, self.sum_check)
            )
        )

    def synthesize(self):
        word = Expr("word")
        expert = Expr("expert")
        decision = Expr("decision")
        a = (_EXPERTS - 1).bit_length()
        b = _TILES.bit_length()
        shift = Expr(b if self.code_first else a)
        lo, hi = (decision, expert) if self.code_first else (expert, decision)
        payload = Expr("|", Expr("<<", hi, shift), lo)
        mask = Expr((1 << self.bits) - 1)
        position = Expr(self.bits)
        upper = Expr("^", payload, mask) if self.low else payload
        if self.multiply:
            # (h+1)(2^k-1) = h*2^k + (2^k-1-h)
            packed = Expr("*", Expr("+", upper, Expr(1)), mask)
        else:
            packed = Expr("|", Expr("<<", upper, position), Expr("^", upper, mask))
        _check(packed.maximum <= 0x7FFFFFFF)
        high = Expr(">>", word, position)
        low = Expr("&", word, mask)
        source = low if self.low else high
        field = Expr("&", source, Expr((1 << shift.token) - 1))
        rest = Expr(">>", source, shift)
        extract, code = (rest, field) if self.code_first else (field, rest)
        test = Expr("==", Expr("+" if self.sum_check else "^", high, low), mask)
        for value, limit in ((extract, _EXPERTS - 1), (code, _TILES)):
            if value.maximum > limit:
                test = Expr("&&", test, Expr("<=", value, Expr(limit)))
        return WordCode(packed, test, extract, code)


@dataclass(frozen=True)
class WordCode:
    packed: Expr
    valid: Expr
    expert: Expr
    decision: Expr

    def encode(self, expert, decision):
        return self.packed.value(expert=expert, decision=decision)

    def decode(self, word):
        if not self.valid.value(word=word):
            return None
        return self.expert.value(word=word), self.decision.value(word=word)

    def reader(self):
        return self.valid.cxx(), self.expert.cxx(), self.decision.cxx()


def derive():
    """Enumerate formats, synthesize both directions and reject duplicates."""
    width = (_EXPERTS - 1).bit_length() + _TILES.bit_length()
    result = {}
    for bits in range(width, 17):
        for first, low, mul, add in product((False, True), repeat=4):
            if bits == 16 and low:
                continue
            fmt = Format(bits, first, low, mul, add)
            result[fmt] = fmt.synthesize()
    _check(len(set(result.values())) == len(result))
    return result
