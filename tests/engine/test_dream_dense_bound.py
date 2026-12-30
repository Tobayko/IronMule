"""No inversion, no use of post-test data, and no false credit for a veto."""

import math

import pytest

from lab.portable_gpu import dream_dense_bound as bound
from lab.portable_gpu import dream_dense_forward as worker
from lab.portable_gpu import dream_dense_unseen as judge

prior = bound.prior
trial = judge.tournament
WIDTHS = judge.WIDTHS


def catalog():
    scheduled = [p for p in bound.ir.universe() if p.preload and p.accumulators == 12]
    return {i: p for i, p in enumerate(scheduled, 1)}


def test_spread_model_never_predicts_a_minimum_above_the_median():
    model = bound.Bounded()
    options = catalog()
    for i, program in options.items():
        observation = prior.Result(0.2, 0.19 if i % 2 else -1.5, bool(i % 2), 43)
        model.add(program, 52, observation)
    before = model.state()
    for w in WIDTHS:
        for p in options.values():
            v = model.predict(p, w)
            assert v["worst"] <= v["saving"] < 1
            assert v["saving"] == model.base.predict(p, w)["saving"]
            assert 0 <= v["probability"] <= 1 and v["expected_cost_fraction"] >= 0
    assert model.state() == before
    model.gap[0] = math.nan
    with pytest.raises(ValueError):
        model.predict(options[1], 52)


def test_separate_prospective_prompts_and_balanced_admission():
    assert WIDTHS == worker.WIDTHS and worker.CHUNKS == judge.SPLIT
    assert set(WIDTHS).isdisjoint(prior.WIDTHS)
    assert sorted(i for group in judge.SPLIT for i in group) == list(range(12))
    assert all(
        worker.sizes(i) == judge.width(i) and sum(judge.width(i)) == w
        for i, w in enumerate(WIDTHS)
    )
    assert (
        len({worker.text(i, k) for i in range(12) for k in range(len(judge.width(i)))})
        == 23
    )


def test_reject_foreign_hardware_history_and_unsupported_width():
    seed = bound.Seed(catalog(), {}, 3)
    with pytest.raises(ValueError, match="stale"):
        seed.verify()
    for width in (2, 25, 299, 320):
        with pytest.raises(ValueError, match="regime"):
            bound.predict(bound.Bounded(), catalog(), {}, width)


def test_held_out_truth_and_timeout_do_not_leak_into_forecast():
    seed = bound.Seed(catalog(), {}, 3)
    task = {"width": 42}
    cost = prior.quantum(42)
    purchases = []

    def buy(k, left):
        purchases.append((k, left))
        if len(purchases) == 1:
            return prior.Result(0.8, -0.4, False, cost)
        return None

    outcome = trial.run("cold_bounded", seed, task, buy)
    assert [v[1] for v in purchases] == [3 * cost, 2 * cost]
    assert outcome["spent"] == 3 * cost and outcome["first"] is None
    assert outcome["best"] == 0.8 and outcome["strict"] == 0
    assert outcome["actions"][0]["forecast"]["saving"] == 0
    assert "saving" not in outcome["actions"][1]
    with pytest.raises(ValueError, match="random"):
        trial.run("random", seed, task, buy, (1, 1, 2))
    with pytest.raises(ValueError, match="overdraft"):
        trial.run(
            "grid", seed, task, lambda k, left: prior.Result(0.1, 0.0, False, left + 1)
        )


def test_one_fragile_comparison_blocks_a_claim_of_general_learning():
    old = {
        "worst_mae": 0.2,
        "censored_ns": 90,
        "hit_rate": 1.0,
        "strict_regret": 0.02,
        "incoherent": 3,
    }
    new = {
        "worst_mae": 0.1,
        "censored_ns": 90,
        "hit_rate": 1.0,
        "strict_regret": 0.01,
        "incoherent": 0,
    }
    row = {k: old for k in trial.METHODS} | {"bounded": new}
    assert trial.assess([row] * 13)["decision"] == "seek_independent_hardware"
    similar = row | {"grid": new}
    score = trial.assess([row] * 12 + [similar])
    assert score["all_comparators"] and not all(score["leave_one_out"])
    assert (
        score["decision"] == "retain_reference_and_pause"
        and not score["production_update"]
    )
