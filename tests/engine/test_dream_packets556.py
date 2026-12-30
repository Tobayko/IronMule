"""An apparently cheaper kernel must also satisfy the measured local control."""

from lab.portable_gpu import dream_packets556_effect as panel


def test_address_savings_cover_every_map_or_the_variant_is_withheld():
    ref = {
        "single_sites": 679,
        "pair_sites": 680,
        "single_lead": 25,
        "pair_lead": 20,
        "pressure": -2,
    }

    def veto(**delta):
        return panel.additional(ref | delta, ref, [5, 4])

    assert veto(single_sites=675, pair_sites=677) == ["residual"]
    assert veto(single_sites=675, pair_sites=676) == []
    assert veto(single_sites=674) == []
    assert veto(single_sites=674, pressure=-1) == ["registers"]
    assert veto(single_sites=660, single_lead=24, pair_lead=19, pair_sites=681) == [
        "pair_distance",
        "pair_increase",
        "single_distance",
    ]


def test_forecast_does_not_count_an_inherited_saving():
    # The paired intervention alone changes absolute single-path extent.
    # A matched comparison removes its contribution, including on failures.
    table = {}
    for i in range(8):
        table[str(i) + "k"] = {
            "metrics": {
                "single_sites": 690 - 10 * bool(i & 4) - 4 * bool(i & 1) - bool(i & 2),
                "pressure": -int(i == 3),
                "pair_lead": 22 - int(i >= 4),
            }
        }
    assert panel.forecasts(table, ["k"], 5) == {
        "groups": 2,
        "depth": 0,
        "depth_register_drop": 0,
        "depth_and_row": 2,
        "depth_and_row_register_drop": 1,
        "paired_gap_loss": 4,
        "more": True,
        "lower": True,
    }
