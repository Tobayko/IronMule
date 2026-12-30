"""Prevent optimizer credit from exceeding the paid arithmetic and input floor."""

import pytest

from ironmule.expert_width_budget import Scope, screen


def rates():
    return tuple(
        {
            "issued": 576
            if not w
            else (186240 if w == 1 else 187136) * (1 + int(w > 8)),
            "global_input": 16384 if not w else 1335296 + 18464 * w,
            "global_output": 2048 * w,
        }
        for w in range(17)
    )


def test_unavoidable_work_and_header_saving_with_fixed_grid():
    # Literal single-path costs. Both planes have 512 rows, eight
    # 256-element blocks per row, eight groups of 32 per block.
    for w in range(1, 9):
        unit = Scope(w)
        a = unit.arithmetic()
        assert a["dp4a"] * 4 * 32 == 2 * 512 * 2048 * w
        assert a["to_float"] * 32 == 2 * 512 * 8 * 8 * w
        assert a["accumulate"] == 2 * a["to_float"]
        assert sum(unit.inputs().values()) == 1_353_760 - 131_072 + (
            8 * 16 * 144 + 8 * 4
        ) * (w - 1)
        assert unit.possible(rates()[w]) == {
            "issued": rates()[w]["issued"] - 22528 * w,
            "global_input": 128 * 1024,
        }
        with pytest.raises(ValueError):
            unit.possible(rates()[w] | {"global_output": 4096 * w})
    for w in (0, True, 9, 16):
        with pytest.raises(ValueError):
            Scope(w)


def test_paired_only_and_no_unpaid_writer_credit():
    prices = rates()
    pattern = (256,) + (0,) * 15 + (8,)
    combined = {
        k: sum(r[k] * n for n, r in zip(pattern, prices, strict=True)) + 1000
        for k in ("global_input", "issued")
    }
    result = screen(pattern, prices, combined)
    assert result["rank"] == [] and result["latency"] is None
    assert all(v["upper_change"]["issued"] == 0 for v in result["proposals"])
    assert result["totals"]["issued"]["writer"] == 1000
    with pytest.raises(ValueError):
        screen(pattern, prices, combined | {"issued": combined["issued"] - 1001})
    with pytest.raises(ValueError):
        screen(pattern[:-1], prices, combined)
