"""Safety of the new register layouts and the independent execution evidence."""

from itertools import product

import pytest

from lab.portable_gpu import dream_compact_cpu as cpu
from lab.portable_gpu import dream_compact_ir as ir
from lab.portable_gpu import dream_compact_verify as verify
from lab.portable_gpu import dream_compact_worker as runner


def test_every_legal_shape_has_one_cover_and_an_independent_cost_and_receipt():
    all_tables = set()
    for arm, p in enumerate(ir.universe(), 1):
        book = ir.codebook(p)
        all_tables.add(tuple(book))
        assert ir.signature(p) == verify.TAGS[arm - 1]
        for n in range(2, 321):
            route = ir.cover(p, n)
            pairs = (n + 1) // 2
            assert tuple(t.opcode for t in route) == verify.covers(arm)[pairs]
            first = 0
            outputs = set()
            calls = work = charge = 0
            for index, t in enumerate(route, 1):
                assert t.opcode == book[pairs - first] and t.slots <= 32
                rows, b = divmod(t.opcode, 16)
                for r in range(0, 4, rows):
                    calls += 1
                    charge += index * (t.opcode * 257 + first) * 8 + r
                    work += b
                    box = set(
                        product(
                            range(r, r + rows),
                            range(2 * first, min(n, 2 * (first + b))),
                        )
                    )
                    assert outputs.isdisjoint(box)
                    outputs.update(box)
                first += b
            assert first == pairs
            assert outputs == set(product(range(4), range(n)))
            for k, m, _ in ir.SHAPES:
                blocks = m // 8
                assert verify.accounting(n, arm, m) == (
                    blocks * calls,
                    blocks * charge,
                    m // 2 * k * p.stage_weights,
                    pairs * k * p.cache_offset,
                    blocks * k * work * (not p.cache_offset),
                    blocks * 4 * k * len(route),
                )
                footprint = p.footprint(n, k)
                assert footprint["weight_workspace"] == 144 * k * p.stage_weights
                assert footprint["expanded_weights_stored"] == 0
                assert footprint["activation_workspace"] == pairs * k * (
                    72 + 64 * p.cache_offset
                )
                assert footprint["padded_columns"] == n % 2
                assert footprint["estimated_only"]
    assert len(all_tables) >= 2


def test_packed_coordinates_are_bijective_and_the_final_activation_is_in_bounds():
    # Rectangular segments are stored back-to-back. The last index of a segment
    # must immediately precede the start of the next, even at mixed widths.
    for k in (64, 128):
        for p in ir.universe():
            for n in range(2, 321):
                q = 0
                for tile in ir.cover(p, n):
                    b = tile.pairs
                    start = q * k
                    assert 0 <= start and 2 * q < n
                    assert start + (k - 1) * b + b - 1 == (q + b) * k - 1 < 160 * k
                    last_low = 2 * (q + b - 1)
                    assert 0 <= last_low < n
                    assert last_low + 1 < n or (n % 2 and q + b == (n + 1) // 2)
                    q += b
                assert q * k == ((n + 1) // 2) * k


def test_xor_bias_and_butterfly_do_not_exchange_signs_or_fp32_neighbors():
    for weight, x in product(range(-128, 128), range(-127, 128)):
        unsigned = (weight & 255) ^ 128
        expected = abs(weight) * (-x if weight < 0 else x)
        assert unsigned * x - 128 * x == expected
        assert 4 * (unsigned + 128) * abs(x) < 2**31
    # A nonassociative symbolic addition tree also checks the grouping.
    lanes = [(slot, column) for slot in range(8) for column in range(2)]

    def step(v):
        return list(zip(v[: len(v) // 2], v[len(v) // 2 :], strict=True))

    for col, tree in enumerate(step(step(step(lanes)))):
        a, b, c, d, e, f, g, h = [(i, col) for i in range(8)]
        assert tree == (((a, e), (c, g)), ((b, f), (d, h)))
    for i in (0, 1):
        body, dispatch = cpu.module(i, ir.universe())
        assert f"namespace im_bank{i}" in body and f"im_bank{i}" in dispatch
        assert "if(arm==0 || !supported(b,n))" in body
        assert "v.b[n*K-1].qs[31]=-128;" in body
        assert "__m512i weight[" not in body and "__m256i weight[4*K]" in body
        assert body.count("cost.signature=") == 8
    for p in ir.universe():
        source = cpu.emit(p)
        assert ("y.correction[v]=bias512(q);" in source) == p.cache_offset
        assert ("offset=bias512(values);" in source) != p.cache_offset
        assert ("cost.packed+=" in source) == p.stage_weights
        assert ("_mm256_xor_si256(raw" in source) != p.stage_weights
        assert "if(col+1<n)" in source


def test_worker_must_deliver_every_signature_and_counter_and_the_fallback():
    assert runner.CHUNKS == verify.SPLIT and runner.WIDTHS == verify.WIDTHS
    assert runner.STRESS == verify.EDGES and runner.LAYERS == verify.SHAPES == ir.SHAPES
    assert (320, 1) in runner.STRESS
    assert len(set(verify.TAGS)) == 8
    for i, n in enumerate(verify.WIDTHS):
        assert verify.sizes(i) == ([n] if n % 2 or n == 26 else [n // 2] * 2)
    for k, (_, m, _) in enumerate(ir.SHAPES):
        for arm in range(1, 9):
            for n in (2, 55, 72, 110, 301, 320):
                count, stamp, *work = verify.accounting(n, arm, m)
                row = [
                    1,
                    3,
                    4,
                    8,
                    2,
                    7,
                    arm,
                    m // 2,
                    count,
                    0,
                    n * m // 2,
                    0,
                    0,
                    verify.TAGS[arm - 1],
                    stamp,
                    *work,
                ]
                assert verify.workers([row, row], 1, 9, n, arm, k) == [
                    arm,
                    7,
                    10,
                    5,
                    0,
                    2 * stamp,
                ]
                for field in range(6, 19):
                    changed = row.copy()
                    changed[field] += 1
                    with pytest.raises(ValueError):
                        verify.workers([row, changed], 1, 9, n, arm, k)
                fallback = [*row[:7], 0, 0, 1, n * m // 2, *([0] * 8)]
                assert (
                    verify.workers([fallback, fallback], 1, 9, n, arm, k, wrap=1)[-1]
                    == 0
                )
                with pytest.raises(ValueError):
                    verify.workers([row, row], 1, 9, n, arm, k, wrap=1)
                with pytest.raises(ValueError):
                    verify.workers([fallback, fallback], 1, 9, n, arm, k)


def test_dream_cannot_substitute_a_free_program_unbound_ancestor_or_width():
    family = ir.universe()
    for bad in (None, False, 0, 1, 1.0, 321):
        with pytest.raises(ValueError):
            ir.cover(family[0], bad)
    for item in (None, "body", 4, ir.Kernel(2, 7)):
        with pytest.raises(ValueError):
            cpu.emit(item)
    with pytest.raises(ValueError):
        ir.Program(0, True, False)
    with pytest.raises(ValueError):
        ir.Kernel(4, 5)
    with pytest.raises(ValueError):
        cpu.module(0, tuple(reversed(family)))
    with pytest.raises(ValueError):
        cpu.generate(b"unknown", family)
    with pytest.raises(ValueError):
        ir.propose({"next": "pause"}, {})
