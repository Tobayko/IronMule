"""Diagnose timing failures without deleting adverse tail observations."""

from itertools import product

import pytest

from lab.portable_gpu import dream_joint_tail_risk as risk


def sample(case=0, direction=0, cycle=0, control="off"):
    keys = [
        *risk.study.paired.METRICS,
        *(
            f"{k}{i}"
            for i in range(len(risk.study.live.CASES[case]))
            for k in ("first", "finish")
        ),
    ]
    return {
        "case": case,
        "cycle": cycle,
        "direction": direction,
        "control": control,
        "elapsed": {k: [30, 10, 20] for k in keys},
        "violations": [],
    }


def test_only_strictly_faster_than_both_escapes_veto():
    for a, z in ((10, 20), (20, 10)):
        assert [risk.classify([a, b, z]) for b in (9, 10, 11, 20, 21)] == [
            "pass",
            "tie",
            "between",
            "tie",
            "above_both",
        ]
    for bad in ([1, 1], [1, True, 2], [1, 1.0, 0], [2, 1, float("nan")]):
        with pytest.raises(ValueError):
            risk.classify(bad)
    row = sample()
    row["elapsed"].update(first0=[20, 21, 30], finish1=[30, 31, 20])
    with pytest.raises(ValueError):
        risk.one(row)
    row["violations"] = ["first0", "finish1"]
    assert risk.one(row) == (
        "above_both",
        {"first0": "between", "finish1": "above_both"},
    )
    del row["elapsed"]["finish1"]
    with pytest.raises(ValueError):
        risk.one(row)


def test_same_request_and_metric_must_repeat_in_both_orders():
    rows = [sample(0, d, i) for i, d in product(range(3), range(2))]
    for j, row in enumerate(rows):
        row["elapsed"].update(first0=[1, 3, 2], finish1=[1, 2 if j in (3, 5) else 3, 2])
        row["violations"] = ["first0", "finish1"]
    result = risk.explain(rows)
    assert result["outcomes"] == {"above_both": 6}
    assert result["metrics"]["finish1"] == {"above_both": 4, "tie": 2}
    assert result["both_orders_twice"] == [
        {"case": 0, "metric": "first0", "above_both_counts": [3, 3]}
    ]


def test_crosscheck_against_all_independently_reported_denominators():
    series = [
        sample(i, d, c, k)
        for i, d, c, k in product(range(16), range(2), range(3), risk.study.CONTROLS)
    ]
    views = {
        name: {
            k: {
                "n": 6 * len(ids),
                "passed": 6 * len(ids),
                "passed_by_order": [3 * len(ids)] * 2,
                "misses": {},
            }
            for k in risk.study.CONTROLS
        }
        for name, ids in risk.study.VIEWS.items()
    }
    report = {"series": risk.sha(risk.encode(series)), "views": views}
    result = risk.diagnose(report, series)
    assert result["views"]["all"]["dense"]["outcomes"] == {"pass": 96}
    assert result["dropped"] == 0 and result["adopt"] is result["g2"] is False
    views["all"]["off"]["misses"]["finish1"] = 1
    with pytest.raises(ValueError):
        risk.diagnose(report, series)
    views["all"]["off"]["misses"].clear()
    series[-1] = series[0]
    with pytest.raises(ValueError, match="duplicated"):
        risk.diagnose(report | {"series": risk.sha(risk.encode(series))}, series)
