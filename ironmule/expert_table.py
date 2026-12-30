"""Independent, whole-table validation for private Q4 expert descriptors.

A checksum on one word cannot tell a legacy table from a lost partner.
Inspect all descriptors, including empty tails, against the independently
bound routing histogram before crediting a diagnostic. Nothing in this
module launches a kernel or makes a deployment decision.
"""

from struct import Struct

from . import expert_codec, expert_tiles
from ._experience_store import sha

ROW = Struct("<4I")


def _check(ok):
    if not ok:
        raise ValueError("unverified expert table")


def reference(counts):
    """Match the last two live blocks, then work left from the right edge."""
    n = expert_tiles.size(counts)
    _check(2 <= n <= 256)
    positions = [[] for _ in counts]
    table = expert_tiles.descriptors(counts)
    expected = [-1] * len(table)
    for i, (e, low, high) in enumerate(table):
        if high > low:
            positions[e].append(i)
            expected[i] = 0
    for blocks in positions:
        blocks.sort(key=lambda i: table[i][1])
        for r in range(len(blocks) - 1, 0, -2):
            first, second = blocks[r - 1], blocks[r]
            e, low, mid = table[first]
            partner, start, high = table[second]
            _check(
                partner == e and start == mid == low + 8 and start < high <= start + 8
            )
            expected[first] = high - start
            expected[second] = 8 + high - start
    return tuple((*entry, code) for entry, code in zip(table, expected, strict=True))


def word(fmt, expert, decision):
    """Arithmetic reconstruction independent of the expression generator."""
    _check(
        type(fmt) is expert_codec.Format
        and type(expert) is int
        and type(decision) is int
        and 0 <= expert < 256
        and 0 <= decision <= 16
    )
    payload = (32 * expert + decision) if fmt.code_first else (256 * decision + expert)
    bound = 2**fmt.bits
    mirror = bound - 1 - payload
    return (mirror * bound + payload) if fmt.low else (payload * bound + mirror)


def verify(counts, raw, *, layout, expected_sha256):
    """Explicit legacy mode only. No fallback on a damaged private table."""
    _check(
        type(raw) is bytes
        and type(expected_sha256) is str
        and len(raw) == ROW.size * (expert_tiles.size(counts) + 256)
        and sha(raw) == expected_sha256
    )
    _check(layout is None or type(layout) is expert_codec.Format)
    ref = reference(counts)
    for (e, lo, hi, tag), (x, start, stop, code) in zip(
        ROW.iter_unpack(raw), ref, strict=True
    ):
        _check((e, lo, hi) == (x, start, stop))
        original = 0 if layout is None else word(layout, x, max(0, code))
        _check(tag == original)
    return tuple(d if layout is not None or d < 0 else 0 for *_, d in ref)
