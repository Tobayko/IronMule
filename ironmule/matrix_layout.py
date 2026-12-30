"""Synthesize a bijective provider map for four non-transposed m8n8 loads.

This is a finite layout search. A consumer describes its own four int32
locations. There are no input strings, executable fragments or device calls.
"""

from itertools import permutations
from math import gcd


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _mapped(bits, lane):
    return sum(((lane >> source) & 1) << j for j, source in enumerate(bits))


def _positions(columns):
    _check(type(columns) is list and len(columns) == 32, "need a full warp")
    for lane in columns:
        _check(type(lane) is list and len(lane) == 4, "incomplete operand")
        _check(all(type(x) is int and 0 <= x < 128 for x in lane), "invalid index")
    _check(len({w for row in columns for w in row}) == 128, "aliased operand")
    result = []
    # One register per consumer for each of the four submatrices.
    # An m8n8.b16 row is four words supplied by one of the 32 lanes.
    for fragment in range(4):
        for first in range(0, 32, 4):
            words = [row[fragment] for row in columns[first : first + 4]]
            _check(
                words[0] % 4 == 0 and words == list(range(words[0], words[0] + 4)),
                "row is not a vector",
            )
            result.append(words[0] // 4)
    return result


def providers(columns):
    """Find a bit permutation from the supplying lane to its vector offset.

    Word indices are logical and contain no row padding. A layout outside
    the bit-permutation grammar stays on its existing scalar implementation.
    """
    goal = _positions(columns)
    solutions = []
    for bits in permutations(range(5)):
        if all(_mapped(bits, i) == offset for i, offset in enumerate(goal)):
            solutions.append(bits)
    if not solutions:
        return None
    _check(len(solutions) == 1, "ambiguous lane map")
    return {"bits": list(solutions[0]), "offsets": goal, "tested": 120}


def pitch(data_words, auxiliary_words, *, limit):
    """Smallest 16-byte-aligned row with eight distinct 16-byte bank groups."""
    for x in (data_words, auxiliary_words, limit):
        _check(type(x) is int and 0 <= x <= 256, "unbounded row")
    _check(data_words > 0 and data_words % 4 == 0, "matrix alignment")
    for words in range(data_words + auxiliary_words, limit + 1):
        if words % 4 == 0 and gcd(words // 4, 8) == 1:
            return words
    return None


def source_bits(bits):
    """Lower a permutation to runs of shifted and masked lane bits."""
    _check(
        type(bits) is list
        and len(bits) == 5
        and all(type(x) is int for x in bits)
        and sorted(bits) == list(range(5)),
        "invalid permutation",
    )
    masks = {}
    for output, source in enumerate(bits):
        delta = output - source
        masks[delta] = masks.get(delta, 0) | (1 << source)
    return [{"mask": mask, "shift": delta} for delta, mask in sorted(masks.items())]


def cooperative_rhs():
    # Two consecutive 8x8 operands. Each lane needs two words from
    # each operand according to GGML's I-major tile<8,8,int> mapping.
    operand = [
        [
            16 * (lane // 4) + 8 * g + 4 * k + lane % 4
            for g in range(2)
            for k in range(2)
        ]
        for lane in range(32)
    ]
    schedule = providers(operand)
    _check(schedule is not None, "matrix read cannot replace scalar consumers")
    return {**schedule, "terms": source_bits(schedule["bits"])}
