"""Keep packet construction, trace validity and the transfer decision independent."""

import pytest

from lab.portable_gpu import dream_expert111_check as audit
from lab.portable_gpu import dream_expert111_codegen as recipe


def test_repeated_packet_dispatch_matches_plan_for_every_extent():
    for width in (1, 2, 3):
        for size in range(129):
            remaining = size
            actual = []
            while remaining:
                n = recipe.groups(remaining, width)[0]
                assert 1 <= n <= min(remaining, width)
                remaining -= n
                actual.append(n)
            assert actual == recipe.groups(size, width)
            assert len(actual) == (size + width - 1) // width
            if width == 3 and size >= 2:
                assert 1 not in actual
    for illegal in (True, -1, 129, 4.0):
        with pytest.raises(ValueError):
            recipe.groups(illegal, 3)


def test_no_generation_for_incompatible_cpu_or_exhausted_reuse():
    profile = {
        "next": "share_expert_unpack",
        "cases": [{"eligible": True, "routed": 17, "widths": [[1, 17]]}] * 3,
    }
    with pytest.raises(ValueError, match="hardware"):
        recipe.plan(profile, set())
    with pytest.raises(ValueError, match="no reuse"):
        recipe.plan(profile, recipe.cpu.ISA)
    profile["cases"][0]["widths"] = [[3, 5]]
    with pytest.raises(ValueError, match="histogram"):
        recipe.plan(profile, recipe.cpu.ISA)


def test_reject_incomplete_outputs_routes_errors_and_late_threads():
    a = [3, 1, 3, 7, 0, 2, 292, 55 * 4096, 0, 0]
    b = [3, 2, 4, 8, *a[4:]]
    assert audit.validate_run(a, b, 3, 55, True) == 5
    for index, value in ((0, 1), (1, 4), (5, 1), (6, 291), (7, 0), (8, 1), (9, 1)):
        damaged = b.copy()
        damaged[index] = value
        with pytest.raises(ValueError):
            audit.validate_run(a, damaged, 3, 55, True)
