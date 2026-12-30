"""Verify every wave owns the right scales after the odd-half reassignment."""

import pytest

from lab.portable_gpu import dream_tensor613_supply as lanes


def test_each_group_and_plane_has_a_unique_source():
    for a in lanes.arms():
        assert lanes.proof(a)["slots"] == 1024
        seen = []
        for plane in range(2):
            for g in range(8):
                pick = lanes.owner(a, plane, g)
                assert pick ^ a.flip == plane * 2 + g // 4
                seen.append((pick, g % 4))
                with pytest.raises(ValueError):
                    lanes.proof(a, fault=(plane, g))
        assert len(set(seen)) == 16


def test_changes_only_in_second_operation():
    first = "prefix sentinel\n"
    for a in lanes.arms():
        text = " ".join(old for old, _, n in lanes._edits(a) for _ in range(n))
        body = first + lanes.ODD + text
        code = lanes.changes(a, body)
        assert code != body and code.startswith(first + lanes.ODD)
        assert lanes.restore(a, code) == body
        with pytest.raises(ValueError):
            lanes.restore(a, code.replace(f"({a.mask}u >>", "(15u >>", 1))
