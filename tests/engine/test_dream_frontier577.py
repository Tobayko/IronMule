"""The caller displacement must work on both tails and ordinary rows."""

import pytest

from lab.portable_gpu import dream_frontier577_cuda as src


def test_column_positions_and_both_tile_owners():
    count = 0
    for other in range(1, 9):
        count += (2048 - 7 - other) * 2
        for n in range(16, 2049, 8):
            for low in {0, (n - 8 - other) // 2, n - 8 - other}:
                for p in (0, 1):
                    for t in (0, 71, 72, 143, 72 + 9 * other - 1):
                        valid = p == 0 or t % 72 < other * 9
                        form = src.space.Index(1, bool(low % 2))
                        word = form.offset(n, 7, t, p, valid)
                        displacement = low * 36 + word
                        relative = 0 if not valid else 8 * 36 * p + 4 * (t % 72)
                        assert (
                            displacement == ((14 + t // 72) * n + low) * 36 + relative
                        )
                        assert 0 <= 4 * displacement <= n * 16 * 144 - 16
    assert count == src.bound()["anchor_cases"]
    for form in src.space.catalogue():
        if form.unit != 1:
            with pytest.raises(ValueError):
                src.edits(form)
            continue
        change = src.edits(form)
        assert [x[-1] for x in change] == [1, 1, 2, 1, 1]
        assert change[-1][1] == "y+(origin577*36+" + form.expression()[2:] + ")"


def test_no_collapse_when_pressure_or_savings_disagree():
    plan = {
        "arms": ["peer"],
        "variants": [None]
        + [
            {"unsigned": f.unsigned, "unit": f.unit, "lane": f.lane}
            for f in src.space.catalogue()
        ],
    }
    rows = {
        str(i) + "peer": {
            "metrics": {
                "pair_sites": 680 if not i else 678,
                "pressure": -4,
                "single_sites": 673,
            }
        }
        for i in range(8)
    }
    assert src.select(plan, {"by_cell": rows}) == ["1", "4"]
    for k in ("pressure", "pair_sites", "single_sites"):
        rows["5peer"]["metrics"][k] += 1
        with pytest.raises(ValueError):
            src.select(plan, {"by_cell": rows})
        rows["5peer"]["metrics"][k] -= 1
