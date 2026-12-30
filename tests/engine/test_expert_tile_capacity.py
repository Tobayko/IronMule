"""Prove the capacity of retained, non-padding cells without assuming a width."""

import pytest

from ironmule.expert_packet_shuffle import solve
from ironmule.expert_tile_capacity import Bound, candidates, certificate


def test_capacity_is_limited_by_the_physical_stage_and_output_rows():
    for width in (2, 4):
        for parity in (0, 1):
            for layout in solve(width, parity):
                assert tuple(a.retained for a in candidates(layout)) == tuple(
                    range(2, width + 1)
                )
                for live in range(1, width + 1):
                    assert certificate(layout, live) == {
                        "columns": live,
                        "valid_words": 72 * live,
                        "padded_words": 72 * (width - live),
                        "written_per_block": 64 * live,
                        "shared_end": 4104 + 72 * width,
                        "full_waves": 16,
                    }
                for bad in (False, 0, width + 1, 2.0):
                    with pytest.raises(ValueError):
                        certificate(layout, bad)


def test_wrong_retained_rows_fail_even_if_banks_and_address_sets_match():
    for parity in (0, 1):
        p = solve(4, parity)[0]
        for live in (3, 4):
            for pair in range(4):
                locations = [p.addresses(i) for i in range(4)]
                for block in (0, 8, 16, 24):
                    # Only displace the third or fourth retained column.
                    for column in (2, 3):
                        src = block + 2 * column + parity
                        dst = src ^ 1
                        mutated = list(locations[pair])
                        mutated[src], mutated[dst] = mutated[dst], mutated[src]
                        trial = list(locations)
                        trial[pair] = tuple(mutated)
                        with pytest.raises(ValueError):
                            certificate(p, live, addresses=tuple(trial))
                # Swapping two unretained operands has no observable effect.
                first = 1 - parity
                mutated = list(locations[pair])
                mutated[first], mutated[first + 2] = mutated[first + 2], mutated[first]
                locations[pair] = tuple(mutated)
                assert certificate(p, live, addresses=tuple(locations)) == certificate(
                    p, live
                )


def test_extensions_leave_every_pair_idle_and_legacy_decision_unchanged():
    for bound in (Bound(2, 2), Bound(4, 2), Bound(4, 3), Bound(4, 4)):
        assert all(bound.mode(n, True) == "single" for n in range(9))
        assert all(bound.mode(n, False) == "pair" for n in range(9, 17))
        assert bound.mode(0, False) == "single"
        assert [j for j in range(1, 9) if bound.mode(j, False) == "fold"] == list(
            range(1, 1 + bound.retained)
        )
        for bad in ((9, True), (-1, False), (17, False), (1, 0), (True, True)):
            with pytest.raises(ValueError):
                bound.mode(*bad)
    for bad in ((2, 3), (4, 5), (8, 4), (4, False)):
        with pytest.raises(ValueError):
            Bound(*bad)
