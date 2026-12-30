"""Artificial integer table. Do not lose conditioning, drop a tie or fill a hole."""

import pytest

from lab.portable_gpu import dream_warp436_study as study


def _input():
    cases = {}
    table = {}
    for arm in study.ARMS:
        cost = dict.fromkeys(study.METRICS, 1)
        cost.update(loop_sites=40, registers=30, instructions=200)
        paired = arm.endswith(("f1", "h1"))
        if arm in study.planner.ARMS:
            forecast = {k: cost[k] for k in study.FORECAST}
            forecast.update(fewer_index_ops=True if paired else None, nanoseconds=None)
            cases[arm] = {
                "prediction": forecast,
                "other_owner": arm[:-1] + "0" if paired else None,
            }
        table[arm] = cost | {
            "local_loads": 0,
            "local_stores": 0,
            "forks": 0,
            "elapsed_ns": None,
            "qualified": False,
            "dynamic_execution": False,
            "unresolved": [],
            "index_sites": {"prologue": 0, "inside": 2, "distinct": 2},
        }
    return {"cases": cases}, table


def test_transport_change_requires_both_operand_and_row_assignments():
    design, images = _input()
    images["xmf1"]["loop_sites"] += 13
    images["xmf1"]["registers"] -= 1
    images["xmf1"]["index_sites"] = {"prologue": 1, "inside": 0, "distinct": 1}
    images["xmf1"]["shuffle_sites"] += 2
    results = study.summarize(design, images)
    assert results["forecasts"]["counts"] == {"exact": 50, "miss": 4, "unresolved": 0}
    assert results["forecasts"]["comparisons"]["xmf1"]["shuffle_sites"]["error"] == 2
    # General main effects vanish. The one change depends on all three factors.
    for contrast, value in (("s_to_f", 13), ("s_to_h", 0), ("f_to_h", -13)):
        coeff = results["interactions"][contrast]["static_effects"]["terms"]
        assert coeff["rot"]["loop_sites"] == value
    assert len(results["static_frontier"]) == 12 and not results["adopt"]


def test_unknown_cell_cannot_be_substituted_by_a_prediction_or_faster_parent():
    design, images = _input()
    images["lxmh0"] = {
        "unresolved": ["local_memory"],
        "elapsed_ns": None,
        "qualified": False,
        "dynamic_execution": False,
    }
    results = study.summarize(design, images)
    assert "lxmh0" not in results["static_frontier"]
    assert results["forecasts"]["counts"]["unresolved"] == 6
    assert results["interactions"]["s_to_f"]["static_effects"] is not None
    for name in ("s_to_h", "f_to_h"):
        q = results["interactions"][name]
        assert q["missing"] == ["lxmh0"] and q["static_effects"] is None
    images["lxmh0"]["elapsed_ns"] = 1
    with pytest.raises(ValueError):
        study.summarize(design, images)
    del images["lxmh0"]
    with pytest.raises(ValueError):
        study.summarize(design, images)
