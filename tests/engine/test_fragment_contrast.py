"""Closed adversarial controls for the structural gate. No speed labels."""

from dataclasses import replace

import pytest

from ironmule import fragment_contrast as grid


def _panel():
    rows = []
    for group in range(4):
        ahead = group >= 2
        inc = 20 * int(ahead)
        rows.append(
            tuple(
                grid.Outcome(
                    f"r{group}c{i}",
                    format(6 * group + i, "064x"),
                    group % 2,
                    ahead,
                    i // 2,
                    i % 2 + 1,
                    (148, 128, 140, 126, 101, 99)[i],
                    90,
                    42048 if ahead else 21056,
                    800,
                    (1500 + inc - i, 200 + inc - i, 800, 100),
                    804,
                    0,
                    0,
                    ((0, 0),) + (((16, 128),) if ahead else ((0, 0),)) * 7,
                    0,
                    False,
                    True,
                )
                for i in range(6)
            )
        )
    return tuple(rows)


def _modify(panel, g, i, **edits):
    row = panel[g]
    v = replace(row[i], **edits)
    return panel[:g] + (row[:i] + (v,) + row[i + 1 :],) + panel[g + 1 :]


def test_both_normalizations_and_independent_vetoes_apply():
    panel = _panel()
    before = grid.assess(panel)
    assert len(before["hits"]) == 8
    for g in range(4):
        terms = before["groups"][f"r{g}c0"]
        assert len(terms["effects"]) == 7 and len(terms["interactions"]) == 2
        assert [x["registers"] for x in terms["interactions"]] == [6, 12]
        if g >= 2:
            verdict = before["decisions"][f"r{g}c5"]
            assert verdict["vetoes"] == ["direct_main", "direct_stress"]
    for field, value, block in (
        ("work", (1490, 198, 808, 101), "matched_main_reduction"),
        ("work", (1490, 201, 800, 100), "matched_stress"),
        ("local_access", True, "local_access"),
        ("extra_read_words", 256, "extra_reads"),
        ("verified", False, "incomplete"),
        ("registers", 129, "one_block"),
        ("windows", ((0, 0),) * 7 + ((1, 1),), "lost_window"),
    ):
        verdict = grid.assess(_modify(panel, 0, 1, **{field: value}))["decisions"][
            "r0c1"
        ]
        assert not verdict["structural_hit"] and block in verdict["vetoes"]


def test_identical_programs_must_give_identical_observations():
    panel = _panel()
    with pytest.raises(ValueError):
        grid.assess(_modify(panel, 1, 1, body=panel[1][0].body))
    v = panel[1][0]
    copy = _modify(panel, 1, 2, body=v.body, work=v.work, registers=v.registers)
    result = grid.assess(copy)
    assert result["distinct_bodies_including_controls"] == 23
    assert "matched_identical" in result["decisions"]["r1c2"]["vetoes"]
    assert not result["g2"] and result["time_change"] is None
    for data in (panel[:3], (panel[2], *panel[1:]), _modify(panel, 2, 3, bound=1)):
        with pytest.raises(ValueError):
            grid.assess(data)
