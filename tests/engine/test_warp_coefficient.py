"""Rule out wrong-lane, order and width changes before invoking the compiler."""

import itertools
from collections import Counter

import pytest

from ironmule import warp_coefficient as c
from lab.portable_gpu import dream_lanes495_cuda as g


def test_only_one_producer_allows_the_same_immediate_indices():
    schedules = [
        c.exchange.Schedule((0, *x)) for x in itertools.permutations(range(1, 5))
    ]
    valid = [(p, c.resolve(p)) for p in schedules if c.resolve(p)]
    plan, route = g.schedule()
    assert valid == [(plan, route)]
    assert route.width == 4 and route.clamp == 0x1C1F
    for grouped in (False, True):
        assert c.verify(plan, route, grouped=grouped) == 8192
        for perm in itertools.permutations(range(4)):
            if perm != route.words:
                with pytest.raises(ValueError):
                    c.verify(plan, c.Segment(4, perm), grouped=grouped)
        for size in (8, 16, 32):
            with pytest.raises(ValueError):
                c.verify(plan, c.Segment(size, route.words), grouped=grouped)


def test_all_transports_have_the_same_physical_sources_and_paired_rows():
    # Compare lane selection against integer division, not a second shuffle helper.
    schedule, route = g.schedule()
    for warp, lane, output, gid in itertools.product(
        range(8), range(32), range(4), range(8)
    ):
        index = route.supplier(lane, output // 2, gid // 4)
        assert (
            schedule.row(32 * warp + index) == 16 * warp + 8 * (output // 2) + lane // 4
        )
        assert (
            schedule.row((32 * warp + index) % 128)
            == 16 * (warp % 4) + 8 * (output // 2) + lane // 4
        )
        assert index & 1 == gid // 4
        # The subgroup base is added exactly once regardless of the half.
        assert (lane & ((route.clamp >> 8) & 31)) | (index & 3) == index
    for k in (0, -1, 3, 5, 64, True):
        with pytest.raises(ValueError):
            c.Segment(k, (0, 1, 2, 3))
    for k in ((0, 1, 1, 3), (0, 1, 2, 4), (0, True, 2, 3)):
        with pytest.raises(ValueError):
            c.Segment(4, k)


def test_masks_are_balanced_and_charge_every_transfer_on_both_rows():
    family = c.corpus()
    assert len(family) == 64 and [len(group) for group in c.panel()] == [8] * 8
    for p in family.values():
        half = wide = 0
        for g_ in range(8):
            if p.widened(g_):
                wide += 2
            else:
                half += 2
        pred = p.forecast()
        assert pred["x_word_shuffles"] == half + 2 * wide
        assert pred["expected_half_conversions"] == half * 2 + wide // 2 + 32
        assert pred["estimated_issue_change"] == half * 3 + wide * 2 + wide // 2 - 48
        assert not pred["device"] and pred["timing"] is None
    assert Counter(p.mask for p in family.values()) == dict.fromkeys(range(16), 4)
    for bad in (16, -1, True, "1", None):
        with pytest.raises(ValueError):
            c.Program(True, True, bad)


def test_lowering_has_no_caller_source_and_refuses_an_unbound_parent():
    p = c.Program(True, True, 5)
    _, route = g.schedule()
    with pytest.raises(ValueError):
        g.lower(b"x", p, route)
    for row in (0, 1):
        part = g.channel(route, p, row)
        assert part.count("__shfl_sync(") == part.count(", 4)") == 3
        assert "5u >>" in part and "im433_owner" not in part
        assert part.count("(" + str(2 * row) + "+(g>>2))") == 3
    with pytest.raises(ValueError):
        g.channel(route, p, "0")
    with pytest.raises(ValueError):
        g.symbol("pw0")
