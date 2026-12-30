"""Prevent false traffic attributions from packet tails and unbalanced controls."""

from collections import Counter, defaultdict
from itertools import pairwise

import pytest

from lab.portable_gpu import dream_reuse326 as design
from lab.portable_gpu import dream_reuse327 as audit


def test_address_accounting_matches_all_widths_and_both_first_copies():
    for n in range(1, 129):
        assignments = design.gen.baseline.groups(n, 3)
        row = {"frequency": [[n, 8]], "slots": 8 * n}
        for base in (0, 1):
            for variant in (0, 1, 2):
                counts = audit.counters(row, variant, base)
                seq = [
                    base ^ (j % 2 if variant == 1 else variant // 2)
                    for j in range(len(assignments))
                ]
                assert counts[:4] == tuple(8 * assignments.count(k) for k in range(4))
                assert counts[4:6] == tuple(8 * seq.count(k) for k in range(2))
                assert counts[6] == 8 * sum(a != b for a, b in pairwise(seq))
                assert counts[7] == 8 * len(set(seq))
                if n <= 3:
                    assert counts[7] == 8 and counts[6] == 0
    with pytest.raises(ValueError, match="incomplete work"):
        audit.counters({"frequency": [[8, 1]], "slots": 9}, 1, 0)


def test_same_panel_sees_every_first_copy_arm_and_order_combination_once():
    design_by_case = defaultdict(Counter)
    for trial in audit.ROUNDS:
        for part in audit.PARTS:
            rows = list(audit.schedule(trial, part))
            assert len(rows) == 32 * 15
            for start in range(0, len(rows), 15):
                block = rows[start : start + 15]
                i, first, order, _, _, _, base = block[3]
                assert {r[0] for r in block} == {i}
                assert i % 4 == part and [r[5] for r in block[:3]] == [0, 1, 2]
                design_by_case[i][base, first, order] += 1
                comparisons = block[3:]
                assert Counter((r[1], r[2], r[4]) for r in comparisons) == Counter(
                    (arm, direction, role)
                    for arm in (1, 2)
                    for direction in (0, 1)
                    for role in (0, 1, 2)
                )
                for _, arm, direction, step, role, variant, base_id in comparisons:
                    assert role == ((1, 0, 2) if direction else (0, 1, 2))[step]
                    assert base_id == base and variant == (arm if role == 1 else 0)
    assert set(design_by_case) == set(range(128))
    assert all(len(v) == 8 and max(v.values()) == 1 for v in design_by_case.values())
    for bad in (-1, True, 9):
        with pytest.raises(ValueError, match="round"):
            list(audit.schedule(bad, 0))
