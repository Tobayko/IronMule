"""Cross-check archived HTTP diagnoses without running a service or changing the gate."""

import json
from copy import deepcopy
from itertools import combinations
from statistics import mean

import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_g2 as analysis


def _archive(label):
    return analysis.profile_overlap.RESULTS / f"rtx-a6000-{label}-35b-20261222.json"


@pytest.fixture(scope="module")
def result():
    return analysis.run()


def test_replay_preserves_all_decisions_orders_and_stronger_controls(result):
    assert json.loads(encode(result)) == result
    assert result["launch_authorized"] is result["causal_claim"] is False
    assert result["g2"] is result["serving_authorized"] is False
    assert result["summary"] == {
        "g1_passed": 5,
        "g2_vetoed": 15,
        "answers_correct": 12720,
        "mixed_throughput_wins_both": ["wake/2", "before/2"],
        "two_client_loss_any": 15,
        "two_client_loss_both": 8,
    }
    for study in result["studies"]:
        raw = json.loads(_archive(study["name"]).read_bytes())
        assert raw["artifact"] == study["artifact"]
        for trial, source in zip(study["trials"], raw["trials"], strict=True):
            for key in ("parent", "status", "correct"):
                assert trial[key] == source[key]
            for i, row in enumerate(trial["orders"]):
                assert row["order"] == raw["orders"][i]
                assert row["seed"] == raw["seeds"][i]
                observed = source["measurements"][i]
                assert row["gains"].keys() == observed.keys()
                for workload, cells in observed.items():
                    assert row["gains"][workload].keys() == cells.keys()
                    for name, (a, b, aa) in cells.items():
                        expected = (
                            1 - b / min(a, aa)
                            if name.endswith("_ms")
                            else b / max(a, aa) - 1
                        )
                        assert row["gains"][workload][name] == pytest.approx(
                            expected, abs=1e-14
                        )
    latest = result["studies"][-1]["trials"][2]
    assert "2.output_tps" in latest["both_periods"]
    check = result["forecast_check"]["mixed.output_tps"]
    assert check["trials"] == 15
    assert check["positive_first"] == 5
    assert check["positive_then_nonpositive"] == 3
    assert check["nonpositive_then_positive"] == 4
    assert check["mean_absolute_error"] == pytest.approx(0.04359182346)


def test_matches_do_not_cross_studies_or_interpret_order_conflicts_as_effects(result):
    expected = set()
    for study in result["studies"]:
        for x, y in combinations(study["trials"][1:], 2):
            a, b = x["strategy"], y["strategy"]
            differences = [k for k in a if a[k] != b[k]]
            if len(differences) == 1:
                k = differences[0]
                expected.add((study["name"], k, frozenset((x["id"], y["id"]))))
    assert len(result["ablations"]) == len(expected) == 9
    for row in result["ablations"]:
        expected.remove((row["study"], row["factor"], frozenset(row["trials"])))
        assert row["values"][0] < row["values"][1]
    assert not expected
    # In the same study gather=2 lost at four clients even under all
    # alternative control pairings. At two clients the contrast is ambiguous.
    pair = next(x for x in result["ablations"] if x["study"] == "j8")
    assert pair["contrasts"]["4.output_tps"]["direction"] == "adverse"
    assert pair["contrasts"]["2.output_tps"]["direction"] == "unresolved"
    improved = analysis._contrast([1, 1, 1], [1, 1.1, 1], True)
    reversed_order = analysis._contrast([1, 1, 1], [1, 0.9, 1], True)
    drift = analysis._contrast([1, 1, 1], [1, 1.1, 1.3], True)
    assert analysis._direction([improved, reversed_order]) == "unresolved"
    assert analysis._direction([improved, drift]) == "unresolved"


def test_study_predictions_count_losses_per_arm_and_weight_each_study_once(result):
    replay = result["learning"]
    assert replay["order"] == ["j8", "dual", "short", "wake", "before"]
    assert (
        replay["g2"] is replay["causal_claim"] is replay["launch_authorized"] is False
    )
    assert replay["serving_authorized"] is False
    groups = replay["groups"]
    for label, indices in (("g1_vs_original", [0]), ("g2_vs_g1", [1, 2, 3])):
        group = groups[label]
        history = {}
        assert len(group["curve"]) == 5
        for i, step in enumerate(group["curve"]):
            name = replay["order"][i]
            assert step["study"] == name and step["past_studies"] == i
            assert step["trials"] == [f"{name}/{j}" for j in indices]
            assert len(step["predictions"]) == 42
            raw = json.loads(_archive(name).read_bytes())
            losses = {"learned": [], "recent": [], "neutral": []}
            for key, forecast in step["predictions"].items():
                load, metric = key.split(".")
                prior = history.setdefault(key, [])
                assert forecast == pytest.approx(
                    {
                        "learned": (1 + sum(prior)) / (2 + i),
                        "recent": prior[-1] if i else 0.5,
                        "neutral": 0.5,
                    }
                )
                outcomes = []
                for j in indices:
                    # Check the Brier labels directly against each control,
                    # independent of the Watcher's gain arithmetic.
                    lost = any(
                        (b > a or b > aa)
                        if metric.endswith("_ms")
                        else (b < a or b < aa)
                        for row in raw["trials"][j]["measurements"]
                        for a, b, aa in [row[load][metric]]
                    )
                    outcomes.append(int(lost))
                    for model, p in forecast.items():
                        losses[model].append((lost - p) ** 2)
                prior.append(mean(outcomes))
            assert step["brier"] == pytest.approx(
                {k: mean(v) for k, v in losses.items()}
            )
        for field, start in (("mean_brier", 0), ("warm_brier", 1)):
            scores = group["curve"][start:]
            for model, score in group[field].items():
                assert score == pytest.approx(mean(s["brier"][model] for s in scores))
        for key, estimates in group["risks"].items():
            assert estimates["probability"] == pytest.approx(
                (1 + sum(history[key])) / 7
            )
            assert estimates["recent"] == history[key][-1]
    assert groups["g2_vs_g1"]["mean_brier"] == pytest.approx(
        {"learned": 0.1920199882, "recent": 0.1854497354, "neutral": 0.25}
    )
    assert groups["g2_vs_g1"]["risks"]["mixed.output_tps"]["mean_worst_gain"] == (
        pytest.approx(-0.02910850492)
    )


def test_predictions_exclude_current_study_and_other_comparison_group(result):
    studies = deepcopy(result["studies"])
    baseline = result["learning"]["groups"]
    with pytest.raises(ValueError, match="chronological coverage"):
        analysis._learning(studies[::-1])
    # Turn a first-order regression into a tie. The other order was favorable.
    # Even the other two arms of this study must have used the original forecast.
    studies[2]["trials"][1]["orders"][0]["gains"]["mixed"]["output_tps"] = 0.0
    changed = analysis._learning(studies)["groups"]
    assert changed["g1_vs_original"] == baseline["g1_vs_original"]
    old, new = baseline["g2_vs_g1"]["curve"], changed["g2_vs_g1"]["curve"]
    assert old[:2] == new[:2]
    assert old[2]["predictions"] == new[2]["predictions"]
    assert old[2]["brier"] != new[2]["brier"]
    assert new[3]["predictions"]["mixed.output_tps"] == pytest.approx(
        {"learned": 11 / 15, "recent": 2 / 3, "neutral": 0.5}
    )
    assert old[3]["predictions"]["mixed.output_tps"]["learned"] == 0.8
    assert (
        old[4]["predictions"]["2.output_tps"] == new[4]["predictions"]["2.output_tps"]
    )


def test_targets_come_from_archived_vetoes_and_are_never_launch_permits(result):
    plans = result["proposals"]
    assert len({p["factor"] for p in plans}) == len(plans) == 5
    assert plans[0]["trials"] == ["before/2"]
    assert plans[0]["target"] == "2.output_tps"
    assert result["tail"]["maximum_losses"] == 12
    assert result["tail"]["http_orders"] == 18
    assert len(plans[1]["trials"]) == 9
    for proposal in plans:
        assert proposal["orders"] == ["A,B,AA", "B,A,AA"]
        assert (
            proposal["requires_fresh_g1"] is proposal["qualification_required"] is True
        )
        assert proposal["g2"] is proposal["serving_authorized"] is False
        assert proposal["prediction"] and proposal["falsifier"]
        if isinstance(proposal["control"], dict):
            a, b = proposal["control"], proposal["treatment"]
            assert [k for k in a if a[k] != b[k]] == [proposal["factor"]]
            assert a[proposal["factor"]] > b[proposal["factor"]]


def test_changed_reordered_or_redirected_archive_aborts_whole_analysis(tmp_path):
    source = _archive("j8")
    target = tmp_path / source.name
    changed = json.loads(source.read_bytes())
    changed["trials"][1]["measurements"].reverse()
    target.write_bytes(encode(changed))
    with pytest.raises(ValueError, match="archive digest"):
        analysis.run(tmp_path)
    target.unlink()
    target.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        analysis.run(tmp_path)


@pytest.mark.parametrize(
    "damage",
    [
        "missing-AA",
        "invalid-number",
        "failed-answer",
        "false-promotion",
        "duplicate-order",
    ],
)
def test_summary_arithmetic_rejects_bad_inputs_before_diagnosis(damage):
    trial = json.loads(_archive("before").read_bytes())["trials"][1]
    if damage == "missing-AA":
        trial["measurements"][1]["2"]["ttft_p95_ms"].pop()
    if damage == "invalid-number":
        trial["measurements"][0]["mixed"]["output_tps"][0] = True
    if damage == "failed-answer":
        trial["correct"] -= 1
    if damage == "false-promotion":
        trial["status"] = "passed"
    if damage == "duplicate-order":
        trial["measurements"].append(trial["measurements"][0])
    with pytest.raises(ValueError, match="unverified HTTP history"):
        analysis._trial("before", 1, trial)
