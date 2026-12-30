"""V573's witness requires every new resource and distance constraint."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_frontier576_effect as effects


def baseline():
    return {
        "pair_sites": 680,
        "single_sites": 673,
        "pressure": -2,
        "pair_lead": 20,
        "single_lead": 25,
    }


def test_repeated_case_cannot_exchange_registers_lead_or_path_regression_for_issue_savings():
    ref = baseline()
    row = ref | {"pair_sites": 677}
    assert not effects.additional(row, ref, 3)
    for k in row:
        v = row[k] + (-1 if k.endswith("lead") else 1)
        assert effects.additional(row | {k: v}, ref, 3) == [k]
        with pytest.raises(ValueError):
            effects.additional(row | {k: float(v)}, ref, 3)
    for bad in (0, -1, True, 3.0):
        with pytest.raises(ValueError):
            effects.additional(row, ref, bad)


def test_sibling_effects_hold_the_action_fixed_and_preserve_aliases():
    arms = ["a" + str(x) for x in range(8)]
    plan = {"arms": arms, "target": {"sites": 3}, "baseline": baseline()}
    table = {
        str(i) + arm: {"metrics": baseline(), "image": arm}
        for arm in arms
        for i in range(8)
    }
    for arm in arms[:4]:
        table["1" + arm] = {
            "image": "s" + arm,
            "metrics": baseline() | {"pair_sites": 677, "pair_lead": 19},
        }
        table["6" + arm] = {
            "image": "u" + arm,
            "metrics": baseline() | {"pair_lead": 18},
        }
    initial = deepcopy(table)
    rows, summary = effects.contrasts(plan, table)
    assert rows[-1]["from"] == 6 and rows[-1]["to"] == 7
    assert summary["lane"] == {"same": 4, "gain": 0, "recovers": 4, "loses": 0}
    assert summary["signed_supported"] and not summary["pack_supported"]
    assert summary["pack_distance_recoveries_net"] == 0 and table == initial
    assert len(rows) == 13 and all(list(row["changes"]) == arms for row in rows)
