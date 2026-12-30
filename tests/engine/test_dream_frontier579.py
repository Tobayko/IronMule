"""A causal score belongs to the paired action and the same sign."""

from lab.portable_gpu import dream_frontier579_effect as fx


def observation(n):
    return {
        "metrics": {"pair_sites": n},
        "image": "old",
        "extra": {},
        "additional": [],
        "strict": [],
        "label": {"veto": []},
    }


def test_correct_sign_matched_even_if_controls_are_interleaved():
    plan = {"variants": ["1", "4"]}
    initial = {"4x_pg3": observation(674), "1x_pg3": observation(686)}
    trials = {"0x_pg3": observation(677), "1x_pg3": observation(675)}
    trials["0x_pg3"]["label"]["veto"] = ["late_pair"]
    trials["1x_pg3"]["strict"] = ["pair_lead"]
    changes, report = fx.contrasts(plan, trials, initial)
    assert changes["0x_pg3"]["delta"]["pair_sites"] == -9
    assert changes["1x_pg3"]["delta"]["pair_sites"] == 1
    assert report["saved_four"] == 1 and not report["focus_supported"]
    assert report["lead_supported"] and report["signed_late"] == 1


def test_uncertified_extra_opcode_blocks_component_forecast():
    a = observation(680)
    b = observation(670)
    b["extra"] = {"UNKNOWN": 1}
    forecast = fx.contrasts({"variants": ["1"]}, {"0x_pg3": b}, {"1x_pg3": a})[1]
    assert not forecast["focus_supported"] and not forecast["supported"]
