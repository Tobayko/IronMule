"""Contracts that protect single-owner matmul dispatch and its static evidence."""

import zlib
from collections import Counter

import pytest

from lab.portable_gpu import dream_tail259 as rules
from lab.portable_gpu import dream_tail260 as gen
from lab.portable_gpu import dream_tail261 as host
from lab.portable_gpu import dream_tail262 as inspect


def test_last_available_byte_changes_the_pack_and_invalidates_the_old_expression():
    first = rules.lower()
    narrow = rules.lower(first["shared"] - 1)
    assert narrow["group"] == 1 and narrow["mask"] == 0
    assert first["group"] == 2 and first["mask"] == 8 and first["shared"] == 41280
    for d in range(256):
        assert (d & first["mask"] == 0) == (d // 8 % 2 == 0)
    for plan in (
        narrow,
        {**first, "mask": 8.0},
        {**first, "extra": 0},
        {**first, "group": 3},
    ):
        with pytest.raises(ValueError):
            gen.program(plan)
    with pytest.raises(ValueError):
        gen.generate(b"wrong header", first)


def test_partner_is_chosen_in_logical_order_across_empty_and_distant_descriptors():
    # A heavily used expert is surrounded by seven singletons at each position.
    ids = bytes(v for i in range(31) for v in [221, *range(1 + i * 7, 8 + i * 7)])
    packet, jobs, stats = rules.oracle(ids)
    assert stats["pairs"] == 2 and stats["distant"] > 0
    live = sorted((lo, hi) for e, lo, hi in jobs if e == 221)
    assert live == [(217, 233), (233, 248)]
    assert packet[1][31 + 221][1:3] == [241, 248]
    assert all(hi - lo == 1 for e, lo, hi in jobs if 0 <= e < 221)
    # A singleton moves beyond 221. The last pair now ends on a seam record.
    packet, jobs, _ = rules.oracle(ids[:-1] + bytes([255]))
    assert packet[1][31 + 221][1:3] == [247, 247]
    assert sorted((lo, hi) for e, lo, hi in jobs if e == 221) == [
        (216, 232),
        (232, 247),
    ]


def test_dispatch_boundaries_keep_the_per_column_expert_and_output_count():
    # A single misplaced ownership bit on an odd tile would omit or duplicate work.
    for n in (2, 7, 8, 9, 15, 16, 17, 26, 52, 55, 110, 127, 128, 255, 256):
        for _, ids in host.synthetic(n, inspect.IMAGE):
            _, jobs, report = rules.oracle(ids)
            expected = sorted(ids)
            recovered = [None] * len(ids)
            for e, lo, hi in jobs:
                if e >= 0:
                    assert 0 < hi - lo <= 16 and not any(
                        x is not None for x in recovered[lo:hi]
                    )
                    recovered[lo:hi] = [e] * (hi - lo)
            assert recovered == expected
            counts = Counter(ids)
            assert (
                report["logical_x_after"]
                == sum((n + 15) // 16 for n in counts.values()) * 1179648
            )
            assert (
                report["warp_mma_before_and_after"]
                == sum((n + 7) // 8 for n in counts.values()) * 4096
            )
    for bad in (b"", bytes(16), bytes(range(17)), bytes(range(256)) * 9):
        with pytest.raises(ValueError):
            rules.oracle(bad)


def test_grid_guard_must_not_depend_on_service_group_names_or_add_another_launch():
    text = gen.dispatch(rules.lower())
    assert text.count("<<<") == 1 and "41280, stream>>>" in text
    assert "args.ncols_dst ==" not in text and "args.ncols_dst % 8 == 0" in text
    assert "cc == 860" in text and "J == 8" in text and "args.J_best == 8" in text
    assert "args.fusion.glu_op == GGML_GLU_OP_SWIGLU" in text
    assert all(
        s not in text
        for s in ("cudaMemcpy", "cudaDeviceSynchronize", "cudaMalloc", "SUBMITTED")
    )
    ops = rules.lower()
    assert sum(gen._load(ops, i).count("load_tiles(") for i in (0, 1)) == 1
    assert all(gen._load(ops, i).count("vec_dot(") == 2 for i in (0, 1))


def test_bounded_source_and_packet_provenance():
    data = zlib.compress(b"1")
    assert inspect.expand(data) == b"1"
    for broken in (
        data[:-1],
        data + data,
        zlib.compress(b"\0"),
        zlib.compress(b"K" * (257 << 10)),
    ):
        with pytest.raises(ValueError):
            inspect.expand(broken)
    with pytest.raises(ValueError):
        inspect.static(
            b".entry " + gen.SYMBOL[6:].encode() + b"() {red.global.add.s32;}"
        )
    with pytest.raises(ValueError):
        inspect.steps(
            {"monitors262.json": b'{"job":"same","other":"same"}'},
            [("job",), ("other",)],
        )
