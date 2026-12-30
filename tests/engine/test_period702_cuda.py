"""Prove actual C++ and PTX displacements, including the original control."""

import pytest

from lab.portable_gpu import dream_period702_cuda as gen
from lab.portable_gpu import dream_period702_decode as witness


def view(a):
    rows = list(gen.edits(a))
    chunks = [y for _, y, _ in rows[:8]]
    banks = [[witness.payload(chunks[i], j) for j in range(2)] for i in witness.PAIRS]
    headers = [
        witness.metadata(y.split("\n        im")[0], i % 2)
        for i, (_, y, _) in enumerate(rows[8:14])
    ]
    return banks, headers


def test_independent_lowering_reconstructs_both_controls_and_each_two_block_order():
    groups = {}
    for a in gen.arms():
        proof = gen.proof(a)
        assert proof["logical_addresses"] == 18874368 and proof["sites"] == 15
        groups.setdefault(proof["positions"], []).append(a.index)
        if a.index == 0:
            assert len(list(gen.edits(a))) == 3
            continue
        banks, headers = view(a)
        assert witness.check(a, banks, headers) == witness.examine(a)
        assert [x[2] for x in list(gen.edits(a))[:14]] == [2] + [1] * 13
    assert list(groups.values()) == [[0, 1], [2, 4, 6], [3, 5, 7]]


def test_aliasing_even_and_odd_lanes_or_swapping_a_paired_source_is_rejected():
    for a in gen.arms()[1:]:
        data, meta = view(a)
        for i in range(len(data)):
            for phase in (0, 1):
                bad = data.copy()
                bad[i] = [list(row) for row in data[i]]
                bad[i][phase][7] = bad[i][phase][0]
                with pytest.raises(ValueError):
                    witness.check(a, bad, meta)
        for i in range(len(meta)):
            bad = meta.copy()
            bad[i] = bad[i ^ 1]
            with pytest.raises(ValueError):
                witness.check(a, data, bad)
    left, right = gen.arms()[2:4]
    with pytest.raises(ValueError):
        witness.check(right, *view(left))
    query = gen._data(left.program, 0)[1]
    with pytest.raises(ValueError):
        witness.payload(query.replace("odd554", "dynamic"), 0)
    with pytest.raises(ValueError):
        witness.payload(query.replace("(tid%8)", "(tid%16)"), 1)
    for k in (False, -1, 8, 2.0):
        with pytest.raises(ValueError):
            gen.Variant(k)
