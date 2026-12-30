"""A fast matrix alone cannot pass the two-request experiment."""

import pytest

from lab.portable_gpu import dream_expert112_check as pair


def test_internal_token_and_finish_clocks_remain_nested():
    row = {
        "mode": 0,
        "run": [5, 105],
        "first": [46, 48],
        "finish": [95, 98],
        "decode": [50, 93],
        "window": [7, 43],
    }
    values, parts = pair.measure(row)
    assert sum(parts.values()) == 100 and parts["outer"] == 21
    assert values["first"] == 43 and values["finish"] == 93
    for k, v in (
        ("first", [41, 48]),
        ("decode", [47, 90]),
        ("finish", [92, 99]),
        ("run", [6, 97]),
    ):
        with pytest.raises(ValueError):
            pair.measure({**row, k: v})


def test_one_fast_order_or_missing_ablation_cannot_select_an_arm():
    parent = {
        "next": "fresh_pair_consumption",
        "eligible_cpu_arms": ["2", "3"],
        "arms": {"3": {"median_saving": 0.5}},
    }
    profile = {
        "cases": [{"case": [11037, 2, 55], "eligible": True, "matrix_share": 0.25}]
    }
    isolated = {"consistent_preference": True, "arms": parent["arms"]}
    choice = pair.forecast(parent, profile, isolated)
    assert choice["expect_saving_55"] == 0.125 and choice["schedule"] == [
        5,
        3,
        5,
        3,
        5,
        5,
    ]
    assert set(choice["require_positive"]) == set(pair.METRICS + pair.SLOTS)
    with pytest.raises(ValueError):
        pair.forecast(parent, profile, {**isolated, "consistent_preference": False})
    with pytest.raises(ValueError):
        pair.forecast({**parent, "eligible_cpu_arms": ["2"]}, profile, isolated)


def test_control_components_always_come_from_one_measurement():
    from lab.portable_gpu import dream_expert112_loss as loss

    def trace(i, mode):
        cursor = 20
        ops = []
        for _ in range(6):
            elapsed = 1 if mode == 3 else 3
            a = [3 if mode == 3 else 1, cursor, cursor + 1, cursor + 1 + elapsed]
            slots = 16 * pair.CASES[i][2]
            packets = [slots % 3, 0, slots // 3] if mode == 3 else [0] * 3
            line = a + packets + [0] * 3
            ops.append([[line], [line.copy()]])
            cursor += 6
        return {
            "mode": mode,
            "case": pair.CASES[i],
            "window": [10, 80 if mode == 5 else 81],
            "first": [82, 83],
            "run": [1, 98],
            "decode": [85, 90],
            "finish": [95, 96],
            "ops": ops,
        }

    records = [trace(i, m) for i in range(5) for m in pair.SCHEDULE["timed"]]
    contrasts = [
        {
            "case": c,
            "direction": d,
            "ns": {"prefill": [70, 71, 70]},
            "misses": ["prefill"],
        }
        for c in pair.CASES
        for d in (0, 1)
    ]
    report = loss.explain({"records": records}, {"contrasts": contrasts})
    assert report["offsets"] == 10
    for row in report["outcomes"]:
        for delta in row["deltas"]:
            assert (delta["dot"], delta["residual"], delta["net"]) == (-12, 13, 1)
    records[3]["mode"] = 5
    with pytest.raises(ValueError, match="reordered"):
        loss.explain({"records": records}, {"contrasts": contrasts})
