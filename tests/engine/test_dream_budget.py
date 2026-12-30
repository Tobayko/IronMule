"""Strict, model-free regressions for Dream's budget and tuning split."""

import math

import pytest

from ironmule import dream
from ironmule.runtime import BASELINE


def _chain(stamp):
    root = BASELINE.as_dict()
    nodes = {
        dream._key(root): {
            "knobs": root,
            "parent": None,
            "status": "ok",
            "ratio": 1.0,
            "seconds": 0.0,
        }
    }
    parent = root
    for i, knob in enumerate(("compiled_fixed_cache", "fused_argmax"), 1):
        child = {**parent, knob: True}
        nodes[dream._key(child)] = {
            "knobs": child,
            "parent": dream._key(parent),
            "status": "ok",
            "change": [knob, True],
            "ratio": 0.9**i,
            "seconds": i / 10,
            "order": i,
        }
        parent = child
    return {
        "nodes": nodes,
        "model_id": f"model-{stamp}",
        "created_at": stamp,
        "budget_s": 0.3,
    }


@pytest.mark.parametrize("policy", ["coordinate", "random", "planner"])
def test_replay_never_sees_or_learns_a_result_beyond_the_cap(policy, monkeypatch):
    if policy == "planner" and dream._lib() is None:
        pytest.skip("native planner unavailable")
    tree = _chain(1)
    observed = []
    learn = dream._learn_from

    def trace(*args):
        observed.append(args[-1]["order"])
        return learn(*args)

    monkeypatch.setattr(dream, "_learn_from", trace)
    exact = dream.replay(tree, policy, budget_s=0.3)
    assert exact["opened"] == 2 and exact["seconds"] == 0.3
    assert not exact["interrupted"]
    assert observed == ([1, 2] if policy == "planner" else [])
    observed.clear()

    # An interrupted attempt still consumes the remaining time. No metric
    # or posterior update may even read the hidden label.
    hidden = tree["nodes"][next(reversed(tree["nodes"]))]
    del hidden["ratio"], hidden["status"]
    limit = 0.2999
    replay = dream.replay(tree, policy, budget_s=limit)
    assert replay["interrupted"] and replay["opened"] == 1
    assert replay["seconds"] == limit and replay["best_ratio"] == 0.9
    assert replay["curve"] == [(0.0, 1.0), (0.1, 0.9)]
    assert observed == ([1] if policy == "planner" else [])
    assert dream.replay(tree, policy, budget_s=0)["opened"] == 0


@pytest.mark.parametrize("bad", [True, -0.01, math.nan, "0.1"])
def test_no_free_or_negative_cost_from_invalid_replay_duration(bad):
    tree = _chain(1)
    with pytest.raises(ValueError, match="duration"):
        dream.replay(tree, "random", budget_s=bad)
    tree["nodes"][next(reversed(tree["nodes"]))]["seconds"] = bad
    with pytest.raises(ValueError, match="duration"):
        dream.replay(tree, "coordinate", budget_s=1.0)


@pytest.mark.skipif(dream._lib() is None, reason="native planner unavailable")
def test_shared_cap_is_set_before_planner_early_stop_and_models_are_embargoed():
    trees = [_chain(i) for i in range(6)]
    trees[5]["budget_s"] = 0.125
    trees[0]["model_id"] = trees[5]["model_id"]
    trees[1]["model_identity_sha256"] = trees[4]["model_identity_sha256"] = "a" * 64
    settings = {**dream.DEFAULT_CONFIG, "min_gain_per_s": 1e9}
    report = dream.held_out(trees[::-1], settings, random_seeds=3)
    assert report["training_trees"] == 2 and report["embargoed_trees"] == 2
    assert [r["model_id"] for r in report["rows"]] == ["model-4", "model-5"]
    for row in report["rows"]:
        assert row["planner"]["opened"] == 0
        assert row["coordinate"]["seconds"] == row["random"]["seconds"] == row["budget_s"]
    assert report["rows"][1]["random"]["interruptions"] == 3


@pytest.mark.skipif(dream._lib() is None, reason="native planner unavailable")
@pytest.mark.parametrize("count", [2, 9])
def test_the_final_gate_never_supplies_a_grid_score(tmp_path, monkeypatch, count):
    trees = [_chain(i) for i in range(count)]
    monkeypatch.setattr(dream, "STORE", tmp_path)
    monkeypatch.setattr(dream, "load_trees", lambda _: trees[::-1])
    evaluate = dream.held_out
    seen = []

    def trace(records, config, random_seeds=20):
        report = evaluate(records, config, random_seeds=random_seeds)
        seen.append(([t["created_at"] for t in records], config))
        return report

    monkeypatch.setattr(dream, "held_out", trace)
    result = dream.dream("test", log=lambda _: None)
    assert seen[-1][1] == result["config"]
    if count == 2:
        assert not result["grid_tuned"]
        assert len(seen) == 1 and result["config"] == dream.DEFAULT_CONFIG
    else:
        assert result["grid_tuned"] and len(seen) == len(dream.GRID) + 1
        assert all(stamps == list(range(6)) for stamps, _ in seen[:-1])
        assert [row["model_id"] for row in result["held_out"]["rows"]] == [
            "model-6", "model-7", "model-8"
        ]
