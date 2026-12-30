"""Reject task swaps, in-sample fits and incorrect timing interventions."""

from copy import deepcopy
from math import inf, nan

import pytest

from lab.portable_gpu import dream_slack as s
from lab.portable_gpu import dream_slack_data as d
from lab.portable_gpu import dream_slack_predict as m
from lab.portable_gpu import dream_slack_study as lab


@pytest.mark.parametrize("clock", [(nan, 1), (1, inf), (-1, 1), (2, 1), (True, 1)])
def test_bad_clocks(clock):
    with pytest.raises(ValueError):
        s.required(*clock, [10, 20])


def test_shift_ablation_and_end_slack():
    assert s.required(18, 25, [10, 20]) == {
        "first_ms": 8,
        "end_ms": 5,
        "remaining_ms": 0,
        "uniform_shift_ms": 8,
    }
    assert s.required(8, 25, [10, 20])["remaining_ms"] == 5
    assert s.required(11, 25, [10, 20])["remaining_ms"] == 4
    assert s.required(10, 20, [10, 20])["uniform_shift_ms"] == 0


@pytest.mark.parametrize(
    "field",
    [
        "key",
        "prompt_sha256",
        "answer_sha256",
        "completion_tokens",
        "correct",
        "finish_reason",
    ],
)
def test_match_against_each_arm(field):
    jobs = [
        {
            "key": str(k),
            "prompt_tokens": 149,
            "completion_tokens": 120,
            "prompt_sha256": str(k),
            "answer_sha256": "ok",
            "correct": True,
            "finish_reason": "stop",
            "latency_ms": 1.0,
        }
        for k in (0, 1)
    ]
    waves = {arm: {"requests": deepcopy(jobs)} for arm in s.history.parent.ARMS}
    assert d.aligned(waves, [149, 149])[1] == [120, 120]
    waves["AA"]["requests"][1][field] = None
    with pytest.raises(ValueError):
        d.aligned(waves, [149, 149])


def test_quarantine_changed_observations(tmp_path):
    p = tmp_path / "changed"
    p.write_bytes(d.DATA.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        d.load(p)
    with pytest.raises(ValueError, match="transfer set"):
        d.extract({})
    with pytest.raises(ValueError, match="question"):
        lab.analyze({"next": "localize_first_output_delay_on_matched_g1_requests"})
    with pytest.raises(ValueError, match="experience"):
        lab.remember(tmp_path)


def test_one_slot_cannot_supply_a_parent_clock():
    r = d.history.load()[0]
    x = d.load()[r["observation"]][0]
    x["mixed_end_ms"]["AA"] = [1e6, 1e6]
    with pytest.raises(ValueError, match="maxima"):
        s.block(r, r["rounds"][0], x)


def test_no_label_or_board_leakage():
    group = {i: [(0.1, 0.3 + i / 100)] * i for i in range(1, 7)}
    old = m.fold(group, 6)
    group[6] = [(9.0, 12.0)] * 83
    fresh = m.fold(group, 6)
    assert old["boards"] == 5 and old["model"] == fresh["model"] == pytest.approx(
        (0.33, 0.23)
    )
    assert old["method"] == fresh["method"]
    assert old["error"] != fresh["error"]


def test_sparse_fallback_has_no_support():
    fold = m.fold({1: [(1, 2)], 2: [(2, 3)]}, 1)
    assert fold["model"] is None and fold["method"] == "unchanged"
    assert fold["error"]["median_residual"] == fold["error"]["unchanged"] == 2


def test_true_control_pairs_both_need_end_improvement():
    blocks = s.collect()
    report = s.summary(blocks)
    assert len(blocks) == 42
    assert report["first_gap_ms"]["joint"]["waves"] == 166
    assert report["first_gap_ms"]["split"]["waves"] == 2
    assert report["mixed"] == {
        "waves": 42,
        "opposed": 41,
        "late_26_ends_later": 10,
        "late_26_ends_earlier": 21,
        "early_55_ends_earlier": 25,
        "late_26_shorter_after_first": 41,
        "tail_p95_excess_jobs": 0,
    }
    by_wave = {w["wave"]: w for w in report["two_copy_excess"]}
    assert sorted(by_wave) == [1, 14]
    for w, expected in [(1, [12.44567, 25.02793]), (14, [24.70333, 11.35644])]:
        jobs = by_wave[w]["jobs"]
        assert [j["minimum"]["end_ms"] for j in jobs] == pytest.approx(
            expected, abs=1e-5
        )
        assert all(j["minimum"]["remaining_ms"] > 0 for j in jobs)
        assert sum(j["minimum"]["first_ms"] > 0 for j in jobs) == 1
        for j in jobs:
            for a in s.controls:
                delta = j["delta"][a]
                assert delta["end_ms"] == pytest.approx(
                    delta["after_first_ms"] + delta["first_ms"]
                )
    results = m.evaluate(blocks)
    assert sum(r["count"] for r in results["folds"]) == 840
    assert results["scores"]["split"]["supported_folds"] == 0
    check = lab.follow_up(report, results["scores"])
    assert check["unsupported_or_worse"] == ["26", "split"]
    assert check["proposal"]["maximum_diagnostic_sweeps"] == 1
    by_wave[14]["jobs"][0]["minimum"]["remaining_ms"] = 0
    assert lab.follow_up(report, results["scores"])["proposal"] is None
