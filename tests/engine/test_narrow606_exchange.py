"""Prevent optimistic selection after a changed rejection or a new arithmetic site."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_narrow606_exchange as fix


def test_repair_is_confined_to_full_active_broadcasts():
    arms = fix.arms()
    assert [a.parent.key for a in arms] == list("11115555")
    for a in arms:
        layout = fix.identity(a)
        assert layout["exchanges"] == 72 * (12 if a.ordinal < 4 else 6)
        body = fix.lower(a)
        assert fix.restore(a, body)
        cases = [
            ("kb<8", "kb<7"),
            ("tid/", "tid%"),
            ("__fmaf_rn(", "fmaf("),
            ("slab=ids+4", "slab=ids+3"),
        ]
        if a.inline:
            cases.extend(
                [
                    ("31,0xffffffff;", "15,0xffffffff;"),
                    ("0xffffffff;", "0x7fffffff;"),
                    ("<9>(source.x)", "<0>(source.x)"),
                ]
            )
        if a.sync:
            cases.append((fix.MARK, ""))
        for old, new in cases:
            assert old in body
            with pytest.raises(ValueError):
                fix.restore(a, body.replace(old, new, 1))


def test_minimum_pressure_alone_does_not_authorize_repair():
    prior = {
        str(i): {
            "registers": n,
            "resource_vetoes": ["registers", "outlined"],
            "inherited": {
                name: {"timing": {"lead": lead}}
                for name, lead in (("single", 25), ("pair", 24))
            },
            "fully_checked": False,
            "eligible": False,
            "service": False,
        }
        for i, n in enumerate([129, 123, 144, 134, 167, 158, 184, 175])
    }
    result = fix.select(prior)
    assert not result["eligible"] and result["selected"] == ["1", "5"]
    for field, v in [
        ("registers", 118),
        ("registers", 167),
        ("eligible", True),
        ("resource_vetoes", ["registers"]),
    ]:
        other = deepcopy(prior)
        other["1"][field] = v
        with pytest.raises(ValueError):
            fix.select(other)
    prior["5"]["inherited"]["pair"]["timing"]["lead"] = 23
    with pytest.raises(ValueError):
        fix.select(prior)
