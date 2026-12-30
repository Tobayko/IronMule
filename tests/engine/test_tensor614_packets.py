"""Verify retained tensor cells for every block and disallow wrong bank permutations."""

from itertools import combinations, product

import pytest

from ironmule.expert_packet_shuffle import solve
from lab.portable_gpu.dream_tensor614_packets import prove


def test_compact_accesses_and_every_physical_packet_swap():
    checked = equivalent = rejected = 0
    for w, q in product((2, 4), range(2)):
        layouts = solve(w, q)
        assert len(layouts) == (6 if w == 2 else 1)
        p = layouts[0]
        audit = prove(p)
        assert audit["end"] == 4104 + 72 * w
        for live in (1, 2):
            assert audit["coverage"][str(live)] == {
                "elements": w * 72,
                "loaded": live * 72,
                "zeros": 72 * (w - live),
            }
        for part in range(4):
            locations = p.addresses(part)
            for i, j in combinations(range(32), 2):
                if locations[i] == locations[j]:
                    assert w == 2 and i // 8 != j // 8
                    assert prove(p, alter=(part, i, j)) == audit
                    equivalent += 1
                else:
                    with pytest.raises(ValueError):
                        prove(p, alter=(part, i, j))
                    rejected += 1
                checked += 1
    assert checked == 7936 and rejected == 7808 and equivalent == 128


def test_real_rows_are_independent_of_unretained_cells():
    for w, q in product((2, 4), range(2)):
        for p in solve(w, q):
            for i, j in product(range(w), range(8)):
                assert p.index(2 * i + q, j) == (i, j)
            for pair in range(4):
                locations = p.addresses(pair)
                assert len(locations) == 32
                for m in range(4):
                    banks = [
                        (addr + k) % 32
                        for addr in locations[m * 8 : m * 8 + 8]
                        for k in range(4)
                    ]
                    assert sorted(banks) == list(range(32))
