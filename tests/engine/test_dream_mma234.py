"""Cross-check parity feasibility, physical tail IDs and operand reuse."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations_with_replacement
from struct import pack

import numpy as np
import pytest

from lab.portable_gpu import dream_mma234 as plan
from lab.portable_gpu import dream_mma235 as emit
from lab.portable_gpu import dream_mma236 as judge


def test_sharp_pair_frontier_against_enumeration():
    # Cover both parities, including non-divisible terminal tiles, all
    # supported fanouts on small expert sets, and tile widths above n.
    for n in range(1, 10):
        for busy in range(1, 6):
            for width in range(1, 7):
                answers = defaultdict(set)
                for cells in combinations_with_replacement(range(1, n + 1), busy):
                    fanout, rem = divmod(sum(cells), n)
                    if rem:
                        continue
                    tiles = [len(range(0, c, width)) for c in cells]
                    answers[fanout, sum(tiles)].add(sum(t // 2 for t in tiles))
                assert answers
                for (fanout, active), valid in answers.items():
                    args = {"width": width, "fanout": fanout}
                    assert plan.feasible(n, busy, active, **args) == sorted(valid)
                    for pairs in valid:
                        hist = plan.witness(n, busy, active, pairs, **args)
                        assert (
                            len(hist) == 256
                            and sum(hist) == n * fanout
                            and sum(c > 0 for c in hist) == busy
                        )
                        assert min(hist) >= 0 and max(hist) <= n
                        assert sum(len(range(0, c, width)) for c in hist) == active
                        assert (
                            sum(len(range(0, c, 2 * width)) for c in hist)
                            == active - pairs
                        )


def test_full_55_pair_extremes():
    for busy, t, p in [(110, 110, 0), (97, 194, 97), (256, 334, 78)]:
        counts = plan.witness(110, busy, t, p)
        rows = plan.earlier.packet(110, counts)[0]
        ids = bytes(v for row in rows for v in row)
        _, packet = plan.mapping(ids)
        stats = plan.certify(ids, packet, plan.group(packet[1]))
        assert (stats["active"], stats["pairs"]) == (t, p)
        costs = plan.accounting(t, p)
        for key, scale, blocks in (("q4", 4096, 8), ("q5", 2048, 16)):
            assert costs[key]["warp_mma"] == scale * t
            assert costs[key]["working_ctas"] == blocks * t
            assert costs[key]["grid_ctas"] == 366 * blocks
            assert costs[key]["shared_visit_bound"] == 2 * scale * p
    with pytest.raises(ValueError):
        plan.accounting(194, 98)
    with pytest.raises(ValueError):
        plan.feasible(110, True, 110)


def test_same_occupancy_and_concentration_can_hide_different_reuse():
    proven = []
    for ids in plan.contrast():
        _, packet = plan.mapping(ids)
        info = plan.certify(ids, packet, plan.group(packet[1]))
        assert tuple(
            info[k] for k in ("active", "full", "busy", "peak", "square_sum", "shared")
        ) == (110, 110, 42, 40, 21120, 0)
        proven.append(info["pairs"])
    assert proven == [34, 54]


def test_empty_slots_are_not_second_halves_and_remote_tails_cannot_be_dropped():
    counts = plan.witness(110, 97, 194, 97)
    rows = plan.earlier.packet(110, counts)[0]
    ids = bytes(v for row in rows for v in row)
    _, packet = plan.mapping(ids)
    jobs = plan.group(packet[1])
    stats = plan.certify(ids, packet, jobs)
    assert stats["remote"] > 0
    j = next(i for i, v in enumerate(jobs) if v[5] != v[4] + 1)
    for k, value in ((5, jobs[j][4] + 1), (3, 0), (2, 7), (0, 256), (1, True)):
        altered = deepcopy(jobs)
        altered[j][k] = value
        with pytest.raises(ValueError):
            plan.certify(ids, packet, altered)
    with pytest.raises(ValueError, match="incomplete"):
        plan.certify(ids, packet, jobs[::-1])
    altered = deepcopy(packet)
    altered[2][:2] = altered[2][:2][::-1]
    with pytest.raises(ValueError, match="scatter"):
        plan.certify(ids, altered, jobs)


def test_reject_duplicate_expert_and_noninteger_pair_count():
    with pytest.raises(ValueError):
        plan.mapping(bytes(8 * 55))
    with pytest.raises(ValueError):
        plan.witness(110, 110, 110, False)
    with pytest.raises(ValueError):
        plan.witness(110, 110, 110, 1)


def test_signed_products_and_predecoded_ranges():
    bank = np.zeros((256, 16, 32), "u1")
    bank[17, 15, :3] = [31, 30, 29]
    ids = bytes([17, 1])
    y = bytes([128, 127, 255]) + bytes(61)
    for bits, expect in (
        (4, -15 * 128 + 14 * 127 - 13),
        (5, -31 * 128 + 30 * 127 - 29),
    ):
        oracle = bytes(60) + pack("<i", expect) + bytes(64)
        assert (
            judge.expected(bank.tobytes(), ids, y, bits)
            == judge.sha256(oracle).digest()
        )


def test_ptx_operands_must_survive_both_instructions():
    asm = (
        emit.OP
        + " {%r1,%r2,%r3,%r4}, {%r5,%r6,%r7,%r8}, {%r9,%r10}, {%r1,%r2,%r3,%r4};\n"
    )
    start = ".target sm_86\n.visible .entry im_fragment()\n" + "".join(
        f"ld.global.u32 %r{n}, [%rd1+{4 * n}];\n" for n in range(5, 9)
    )
    assert emit.inspect_ptx((start + 2 * asm).encode())["physical_loads"] is None
    for changed in (
        asm.replace("%r6", "%r16"),
        "mov.u32 %r7, %r2;\n" + asm,
        asm.replace("%r1,", "%r5,"),
        asm.replace("k32", "k16"),
        "",
        asm + asm,
    ):
        with pytest.raises(ValueError):
            emit.inspect_ptx((start + asm + changed).encode())


def test_truncated_bytes_cannot_be_promoted():
    with pytest.raises(ValueError, match="framing"):
        judge.audit(b"J8v235.\nDONE235\n", "", None, None, [])
