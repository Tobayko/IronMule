"""A local decoder check alone cannot certify a complete expert table."""

import pytest

from ironmule import expert_codec, expert_probe, expert_table, expert_tiles
from ironmule._experience_store import sha

COUNTS = (17, 15, 16, 16, 16, 16, 16, 15, 9) + (0,) * 247
FMT = expert_codec.Format(14, True, False, False, True)


def sample(fmt):
    scheme = fmt.synthesize() if fmt else None
    rows = expert_table.reference(COUNTS)
    return [
        (e, lo, hi, scheme.encode(e, max(code, 0)) if scheme else 0)
        for e, lo, hi, code in rows
    ]


def audit(lines, fmt, pin=None):
    raw = b"".join(expert_table.ROW.pack(*r) for r in lines)
    return expert_table.verify(COUNTS, raw, layout=fmt, expected_sha256=pin or sha(raw))


def test_each_expression_pair_preserves_seams_tails_and_unpaired_entries():
    table = expert_tiles.assign(COUNTS, expert_probe.PAIR)
    expected = []
    for i, group in enumerate(table.members):
        if not group:
            expected.append(-1)
        elif len(group) == 1:
            expected.append(0)
        else:
            _, lo, hi = table.table[group[1]]
            expected.append(hi - lo + 8 * int(group[1] == i))
    assert min(expected) == -1 and 0 in expected and 1 in expected and 16 in expected
    for fmt in expert_codec.derive():
        assert audit(sample(fmt), fmt) == tuple(expected)
    assert audit(sample(None), None) == tuple(min(0, k) for k in expected)


def test_same_shape_and_renewed_digest_cannot_cover_a_broken_contract():
    rows = sample(FMT)
    legacy = sample(None)
    indices = expert_table.reference(COUNTS)
    first = next(i for i, row in enumerate(indices) if row[-1] == 1)
    empty = next(i for i, row in enumerate(indices) if row[-1] == -1)
    expert, lo, hi, _ = rows[first]
    encode = FMT.synthesize().encode
    substitutions = [
        (first, legacy[first]),
        (empty, legacy[empty]),
        (first, (expert, lo, hi, encode(expert, 2))),
        (first, (expert, lo, hi, encode(expert + 1, 1))),
        (first, (expert, lo, hi - 1, encode(expert, 1))),
        (first, (expert + 1, lo, hi, encode(expert + 1, 1))),
        (first, rows[first + 1]),
    ]
    for pos, bad in substitutions:
        changed = rows.copy()
        changed[pos] = bad
        with pytest.raises(ValueError):
            audit(changed, FMT)
    for invalid in [rows[:-1], rows + rows[:1], rows[::-1], legacy]:
        with pytest.raises(ValueError):
            audit(invalid, FMT)
    for wrong in [None, True, expert_codec.Format(14, True, True, False, True)]:
        with pytest.raises(ValueError):
            audit(rows, wrong)
    with pytest.raises(ValueError):
        audit(rows, FMT, "0" * 64)


def test_reference_does_not_authorize_unmatched_batch_geometry():
    for invalid in [
        (1,) * 8 + (0,) * 248,
        (257,) * 8 + (0,) * 248,
        (18,) * 7 + (10,) + (0,) * 248,
    ]:
        with pytest.raises(ValueError):
            expert_table.reference(invalid)
