"""Verify score conservation, temporal separation and censored search weights."""

import json

import pytest

from lab.portable_gpu import dream_regret as regret


def _matrix(values):
    return [[v] * 8 for v in values]


def test_identical_total_cost_and_hit_rates_on_every_card_and_budget():
    frozen = json.loads(
        regret.dream_replay.DATA.with_name(
            "rtx-a6000-dream-learning-20261226.json"
        ).read_bytes()
    )
    report = regret.replay()
    assert report["data_sha256"] == frozen["data_sha256"]
    assert report["new_gpu_runs"] == 0
    for key in (
        "causal_proof",
        "g2",
        "serving_authorized",
        "performance_evidence",
        "equal_billed_cost_verified",
    ):
        assert report[key] is False
    for name in ("equal_count", "elapsed"):
        actual, expected = report[name], frozen[name]
        for card, baseline in zip(
            [*actual["hosts"], actual["overall"]],
            [*expected["hosts"], expected["overall"]],
            strict=True,
        ):
            assert card.keys() == baseline.keys()
            for method, loss in card.items():
                assert 0 <= loss["best"] <= loss["covered_best"] <= 1
                assert min(loss["coverage_cost"], loss["ranking_cost"]) >= 0
                assert loss["best"] == pytest.approx(baseline[method]["best"])
                assert loss["coverage_cost"] + loss["ranking_cost"] == pytest.approx(
                    baseline[method]["excess_log_cost"], abs=1e-12
                )
    blocks = report["equal_count"]["dream_blocks"]
    assert len(blocks) == 9
    assert sum(b["same_order_as_grid"] for b in blocks) == 7
    assert sum(b["covered_best"] for b in blocks) == 6
    assert sum(b["best"] for b in blocks) == 4
    dream = report["equal_count"]["overall"]["dream"]
    assert dream["coverage_cost"] == pytest.approx(0.001610350624)
    assert dream["ranking_cost"] == pytest.approx(0.003525739953)


def test_all_decisions_precede_scoring_and_survive_reversed_targets(monkeypatch):
    model = regret.learn.fit([])
    first = _matrix(range(1, 7))
    costs = [[["1"] * 6] * 3] * 2
    events = []
    commit, score = regret._commit, regret._score

    def observe(*args):
        events.append("commit")
        return commit(*args)

    def reveal(*args):
        events.append("reveal")
        return score(*args)

    monkeypatch.setattr(regret, "_commit", observe)
    monkeypatch.setattr(regret, "_score", reveal)
    results = []
    for target in (first, first[::-1]):
        events.clear()
        results.append(regret._evaluate(model, [[(first, target)] * 3] * 2, costs))
        assert events == ["commit"] * 6 + ["reveal"] * 12
    a, b = results
    assert a["decisions_sha256"] == b["decisions_sha256"]
    for name in ("equal_count", "elapsed"):
        assert a[name]["overall"] != b[name]["overall"]


def test_timeout_duplicates_keep_probability_and_only_paid_choices_count():
    first = _matrix(range(6, 0, -1))
    plans = regret._commit(regret.learn.fit([]), first, [1, 4, 1, 1, 1, 1])
    assert len(plans["equal_count"]["random"]) == 10
    timed = plans["elapsed"]
    assert len(timed["random"]) == 120
    assert timed["random"].count(((0,), 0)) == 24
    assert all(1 not in order for order, _ in timed["random"])
    # Only the anchor-only prefixes choose the winner on this reverse sweep.
    score = regret._score(timed, first[::-1])["random"]
    assert score["best"] == pytest.approx(1 / 5)
    assert score["coverage_cost"] == 0 and score["ranking_cost"] > 0
    for path in [((0,), 1), ((0, 0), 0), ((1, 2), 1), ((0, -1), 0)]:
        with pytest.raises(ValueError, match="invalid search path"):
            regret._score({"bad": [path]}, first)


def test_global_frontier_is_preserved_and_all_equal_winners_count():
    # Setting 2 is unavailable. It defines a faster second axis and changes
    # the ordering of 0 and 1 under the common six-setting objective.
    reverse = [[10, 4] * 4, [15, 3] * 4, [10, 1] * 4] * 2
    scores = regret._score({"pair": [((0, 1), 0)], "tie": [((0, 5), 5)]}, reverse)
    assert scores["pair"]["coverage_cost"] > 0
    assert scores["pair"]["ranking_cost"] > 0
    assert scores["tie"]["best"] == scores["tie"]["covered_best"] == 1


def test_modified_timings_are_rejected_before_learning(tmp_path, monkeypatch):
    record = tmp_path / "altered.json"
    record.write_bytes(regret.dream_replay.DATA.read_bytes() + b" ")
    monkeypatch.setattr(regret.learn, "fit", lambda _: pytest.fail("trained"))
    with pytest.raises(ValueError, match="digest"):
        regret.replay(record)
