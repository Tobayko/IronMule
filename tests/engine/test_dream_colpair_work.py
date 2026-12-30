"""Clock and decision checks, using small integer bounds with known answers."""

import pytest

from lab.portable_gpu import dream_colpair_work as diagnostic


def _lanes(charge, duration):
    return tuple(
        diagnostic.cost.Window(1, 1, duration + 1, duration + 1, 2, 2 + x)
        for x in charge
    )


def test_doubled_work_and_remaining_time_reconstruct_every_loss_without_rounding():
    control = _lanes((98, 99), 100)
    for charge, expected in (
        ((103, 107), "body_charge_blocks"),
        ((80, 91), "lower_body_charge_lost"),
        ((99, 100), "body_charge_blocks"),
        ((98, 100), "unresolved"),
    ):
        row = diagnostic.interval(
            [100, 110, 100], [control, _lanes(charge, 110), control]
        )
        assert row["category"] == expected
        assert row["delta_ns"] == 10
        assert row["delta_work_2ns"] == [sum(charge) - 197] * 2
        assert row["delta_residual_2ns"] == [217 - sum(charge)] * 2
        assert row["required_charge_cut_ns"] == max(0, sum(charge) - 198)
    row = diagnostic.interval(
        [100, 110, 100], [control, _lanes((109, 111), 110), control]
    )
    assert row["category"] == "inconsistent_clocks"
    assert "required_charge_cut_ns" not in row


def test_charge_comparisons_use_the_lower_wall_control_even_if_it_uses_more_cpu():
    cheap = _lanes((40, 50), 130)
    quick = _lanes((92, 100), 100)
    target = _lanes((75, 85), 115)
    a = diagnostic.interval([130, 115, 100], [cheap, target, quick])
    b = diagnostic.interval([100, 115, 130], [quick, target, cheap])
    assert a["basis"] == 2 and b["basis"] == 0 and a["delta_ns"] == b["delta_ns"] == 15
    assert a["delta_work_2ns"] == b["delta_work_2ns"] == [-32, -32]
    assert a["category"] == b["category"] == "lower_body_charge_lost"


def test_held_out_width_cannot_reenter_fit_and_large_width_clamps_to_last_training_shape():
    observations = {
        (i, *key): {"wall_saved": i / 10, "cpu_saved": -i / 10}
        for i in range(8)
        for key in diagnostic.indices()
    }
    plan = diagnostic.forecast(observations)
    assert len(plan["predictions"]) == 896
    last = plan["predictions"][-1]
    assert last["anchors"] == [255, 255] and last["wall_saved"][0] == 0.7
    row = next(r for r in plan["predictions"] if r["key"][0] == 12)
    assert row["anchors"] == [106, 125] and row["wall_saved"][0] == pytest.approx(
        0.4 + 4 / 190
    )
    observations[12, 0, 1, 1, 0] = {"wall_saved": 1, "cpu_saved": 1}
    with pytest.raises(ValueError):
        diagnostic.forecast(observations)
