"""Attribute short-queue gains using frozen worker choices on the same recorded probes."""
import json
from pathlib import Path

import pytest

from ironmule_product import placement_training as train


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    return train.NativeModel(tmp_path_factory.mktemp("native"))


@pytest.fixture
def mixed(native):
    """Worker A wins short prompts, B wins long ones and has the better fixed total."""
    binding = {"devices": ["A", "B"], "trainer": native.version, "reward_trainer": native.reward_version}
    plan = train.workload([], 2)
    trials = []
    for case in plan * train.ROUNDS:
        size, cap, _ = case
        costs = (10, 30) if size == 96 else (80, 20)
        trials.append({"case": case, "arms": [[ms, 2, cap] for ms in costs], "outputs": ["a" * 64] * 2})
    return {"schema": train.SCHEMA, "identity": train.signature(binding), "binding": binding,
            "started": 1.0, "plan": plan, "trials": trials}


def test_cpu_trace_qualifies_without_an_adaptive_advantage(tmp_path, capsys):
    path = Path(__file__).resolve().parents[2] / "lab/placement/results/smollm2-cpu-reward-burst-v3.json"
    original = path.read_bytes()
    report = tmp_path / "report.json"
    train.main(["train", "--trace", str(path), "--output", str(report), "--cache", str(tmp_path / "native")])
    data = json.loads(report.read_text())
    assert data == json.loads(capsys.readouterr().out)
    assert path.read_bytes() == original
    assert data["qualified"] and data["holdout"] == json.loads(original)["comparison"]["holdout"]
    comparison = data["fixed_comparison"]
    assert comparison["selected_worker"] == comparison["constant_worker"] == "cpu"
    assert comparison["adaptive_gain_vs_selected"] is False
    assert comparison["training"]["cases"] == 24
    for part, ms, ttft in zip(comparison["holdout"], [1656.703807, 1911.118226], [1341.743053, 1493.315778],
                              strict=True):
        slow, fast = part["workers"]
        assert [slow["adaptive_choices"], fast["adaptive_choices"]] == [0, 8]
        assert fast["completion_ms"] == pytest.approx(ms)
        assert fast["first_token_ms"] == pytest.approx(ttft)
        assert fast["adaptive_completion_ratio"] == fast["adaptive_first_token_ratio"] == 1
        assert fast["matching_responses"] and fast["equal_output_counts"]


def test_mixed_workload_beats_both_fixed_workers(native, mixed):
    data = train.qualify(native, mixed)
    comparison = data["fixed_comparison"]
    assert data["qualified"] and comparison["adaptive_gain_vs_selected"]
    assert comparison["selected_worker"] == "B"
    assert comparison["constant_worker"] is None
    for part in comparison["holdout"]:
        assert part["shortest_queue"]["completion_ms"] == 320
        assert part["adaptive"]["completion_ms"] == 120
        assert [w["completion_ms"] for w in part["workers"]] == [360, 200]
        assert [w["adaptive_choices"] for w in part["workers"]] == [4, 4]
        assert part["workers"][1]["adaptive_completion_ratio"] == 0.6


def test_last_round_cannot_reselect_fixed_worker_or_refit_policy(native, mixed):
    before = train.qualify(native, mixed)
    for row in mixed["trials"][-train.CASES:]:
        row["arms"][0][0] = 3
    after = train.qualify(native, mixed)
    assert before["weights"] == after["weights"]
    comparison = after["fixed_comparison"]
    assert comparison["selected_worker"] == "B"
    assert comparison["training"] == before["fixed_comparison"]["training"]
    assert comparison["holdout"][-1]["workers"][0]["completion_ms"] == 24
    assert not after["qualified"]


@pytest.mark.parametrize("change", ["digest", "count", "first_token"])
def test_unselected_route_can_invalidate_fixed_comparison_only(native, mixed, change):
    # Both the learned and shortest-queue policies use A for this case. Only fixed B sees the change.
    row = mixed["trials"][-train.CASES]
    if change == "digest":
        row["outputs"][1] = "b" * 64
    elif change == "count":
        row["arms"][1][2] -= 1
    else:
        row["arms"][1][1] = 1
    result = train.qualify(native, mixed)
    assert result["qualified"]
    comparison = result["fixed_comparison"]
    fixed = comparison["holdout"][-1]["workers"][1]
    assert fixed["matching_responses"] == (change != "digest")
    assert fixed["equal_output_counts"] == (change != "count")
    assert comparison["adaptive_gain_vs_selected"] is (False if change == "first_token" else None)


def test_ineligible_fixed_worker_and_missing_legacy_quality(native, mixed):
    mixed["trials"][0]["outputs"][1] = "b" * 64
    assert train.qualify(native, mixed)["fixed_comparison"]["selected_worker"] == "A"
    mixed["trials"][1]["arms"][0][1] = 3  # A now also misses the training TTFT limit.
    comparison = train.qualify(native, mixed)["fixed_comparison"]
    assert comparison["selected_worker"] is comparison["adaptive_gain_vs_selected"] is None

    del mixed["binding"]["reward_trainer"]
    mixed.update(schema=train.LEGACY_SCHEMA, identity=train.signature(mixed["binding"]))
    for row in mixed["trials"]:
        del row["outputs"]
    old = train.qualify(native, mixed)
    assert old["qualified"] and old["fixed_comparison"]["selected_worker"] is None
    assert old["fixed_comparison"]["holdout"][0]["adaptive"]["matching_responses"] is None
