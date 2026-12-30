"""Reproduce the acquisition and enforce the nested model decision."""

import json
from pathlib import Path

import pytest

from lab.portable_gpu import dream_rank_replay as trial


def test_repeated_paths_baselines_and_gated_selection():
    result = trial.replay()
    assert result["original_paths"] == trial.PATHS
    assert (
        result["model_sha256"]
        == "b41232a8fcb1227204748b42e2c023e739b886a47ce572a0afc1a16f6a337e0f"
    )
    assert result["training_only"]["choice"] == "incumbent"
    for label, hits in zip(trial.BUDGETS, (1, 2), strict=True):
        arm = result[label]
        assert len(arm["hosts"]) == 3 and len(arm["blocks"]) == 9
        assert arm["overall"]["selected"] == arm["overall"]["dream"]
        assert arm["overall"]["raw_ablation"]["best"] == pytest.approx(hits / 9)
        assert (
            arm["overall"]["raw_ablation"]["excess_log_cost"]
            > arm["overall"]["dream"]["excess_log_cost"]
        )
        for block in arm["blocks"]:
            assert block["selected"] == block["dream"]
            assert block["raw_ablation"]["choice"] in block["order"]
            assert (
                block["raw_ablation"]["coverage_cost"]
                == block["dream"]["coverage_cost"]
            )
    assert not result["equal_billed_cost_verified"] and not any(
        result[k] for k in trial.dream_rank.DENY
    )


def test_commitment_precedes_all_target_access(monkeypatch):
    state = []
    commit = trial._commit
    score = trial._score

    def track(*args):
        state.append("paid")
        return commit(*args)

    def verify(plans, targets):
        assert state == ["paid"] * 9
        assert all(
            len(block["elapsed"]["random"]) == 120
            and len(block["equal_count"]["random"]) == 10
            for host in plans
            for block, _ in host
        )
        state.append("done")
        return score(plans, targets)

    monkeypatch.setattr(trial, "_commit", track)
    monkeypatch.setattr(trial, "_score", verify)
    trial.replay()
    assert state[-1] == "done"


def test_resealed_decision_cannot_buy_another_setting(monkeypatch):
    source = json.loads(Path(trial.dream_replay.DATA).read_bytes())
    model = trial.dream_rank.fit(source["training"])
    first = source["test"][0][0][0]
    costs = source["cost_ms"][0][0]
    monkeypatch.setattr(
        trial.dream_rank,
        "challenger",
        lambda model, opened: next(i for i in range(6) if i not in opened),
    )
    with pytest.raises(ValueError, match="unpaid rank choice"):
        trial._commit(model, first, costs)


def test_split_and_original_decisions_are_pinned(tmp_path, monkeypatch):
    path = tmp_path / "replay"
    path.write_bytes(trial.dream_replay.DATA.read_bytes() + b" ")
    with pytest.raises(ValueError, match="split drift"):
        trial.replay(path)
    monkeypatch.setattr(trial, "PATHS", "a" * 64)
    with pytest.raises(ValueError, match="search paths"):
        trial.replay()


def test_stored_decision_precedes_scores_and_cannot_be_replaced_by_import(
    tmp_path, monkeypatch
):
    path = tmp_path / "history"
    memory = trial.Memory(path)
    original = trial._score

    def score(plans, targets):
        entries = list(memory.entries())
        assert [x["kind"] for x in entries[:2]] == [
            "dream.rank.fit",
            "dream.rank.choices",
        ]
        assert entries[1]["dependencies"] == [entries[0]["id"]]
        return original(plans, targets)

    monkeypatch.setattr(trial, "_score", score)
    assert trial.replay(journal=path) == trial.replay(journal=path)
    assert memory.verify()["entries"] == 3
    saved = memory.export(tmp_path / "memory.zip")
    other = trial.Memory(tmp_path / "copy")
    other.import_file(saved)
    with pytest.raises(ValueError, match="foreign ranking"):
        trial.replay(journal=other.root)
