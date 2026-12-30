"""A matched interaction need not be the sum of its measured parts."""

from lab.portable_gpu import dream_frontier582_effect as trial


def record(n, sign):
    return {"metrics": {"pair_sites": n, "pair_lead": sign}, "image": str(n)}


def view(first, second):
    return {
        "schedule": {
            "pair": {
                "lead": min(first, second),
                "steps": [
                    {"header": 0, "wait": first},
                    {"header": 100, "wait": 100 + second},
                ],
            }
        }
    }


def observations(joined):
    plan = {
        "variants": [["0", 0], ["0", 1]],
        "baseline": {"pair_lead": 20},
        "corners": {"0k": {"parent": "1k"}},
        "forecast": ["0k"],
    }
    return trial.interactions(
        plan,
        {"0k": view(19, 31), "1k": view(21, 19)},
        {"0k": record(672, 19), "1k": record(674, 19)},
        {"0k": record(joined, 18)},
        {"1k": record(678, 24)},
        ["0k"],
    )


def test_negative_interaction_and_missing_forecast():
    results, prediction = observations(666)
    assert results["0k"]["interaction"] == {"pair_sites": -2, "pair_lead": 4}
    assert [r["pair_sites"] for r in results["0k"]["delta"]] == [-6, -4]
    assert prediction["first_preserved"] == [0, 1] and prediction["near_five"] == 2
    assert prediction["lead_supported"] and not prediction["focus_supported"]


def test_additive_case_is_not_taken_as_synergy():
    results, _ = observations(668)
    assert results["0k"]["interaction"]["pair_sites"] == 0
