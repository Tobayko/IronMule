"""Reproducible, one-way watcher learning and measured stagnation."""

import pytest

from lab.portable_gpu import watcher_learning as watcher


def observation(stamp, status="veto", *, shape=(128, 4), spread=.03, regressed=False, champion="origin"):
    return {"at_ns": stamp, "status": status, "champion": champion, "shape": list(shape),
            "control_spread": spread, "performance_regression": regressed}


def test_empty_history_retains_immutable_margin_and_indicates_insufficient_evidence():
    model = watcher.train([])
    assert model["minimum_gain"] == .01
    assert model["status"] == "insufficient_evidence"
    assert model["control_spread_p75"] is None


def test_training_reproduces_control_spread_and_counts_adverse_outcomes():
    history = [
        observation(1, "passed", spread=.02),
        observation(2, spread=.04, regressed=True),
        observation(3, spread=.03),
        {"at_ns": 4, "status": "revoked", "champion": "origin"},
        {"at_ns": 5, "status": "error", "champion": "origin"},
    ]
    model = watcher.train(history)
    assert model == watcher.train(history)
    assert model["status"] == "trained"
    assert model["counts"] == {"history": 5, "measured": 3, "passed": 1, "vetoes": 2, "regressions": 1,
                               "revocations": 1, "incomplete": 1}
    assert model["control_spread_p75"] == .04
    assert model["minimum_gain"] == pytest.approx(.04 + .02 * (4 / 9))


def test_plateau_requires_distinct_measured_vetoes_and_cools_down_after_reprobe():
    history = [observation(1), observation(2), observation(3, shape=(128, 8))]
    assert watcher.plateau(history, "origin", now_ns=3)["state"] == "open"
    history.append(observation(4, shape=(128, 16)))
    retry = 4 + watcher.COOLDOWN_NS
    assert watcher.plateau(history, "origin", now_ns=4) == {
        "state": "cooldown", "blocked": True, "distinct_vetoes": 3, "retry_at_ns": retry,
    }
    assert watcher.plateau(history, "origin", now_ns=retry)["state"] == "reprobe"
    history.append({"at_ns": retry, "status": "invalid", "champion": "origin"})
    assert watcher.plateau(history, "origin", now_ns=retry)["retry_at_ns"] == retry + watcher.COOLDOWN_NS
    history.append(observation(retry + 1, "passed"))
    assert watcher.plateau(history, "origin", now_ns=retry + 1)["state"] == "open"


def test_champion_change_revocation_and_age_clear_stagnation():
    history = [observation(i + 1, shape=(128, part)) for i, part in enumerate((4, 8, 16))]
    assert watcher.plateau(history, "next", now_ns=4)["state"] == "open"
    assert watcher.plateau(history, "origin", now_ns=watcher.RECENT_NS + 4)["state"] == "open"
    history.append({"at_ns": 4, "status": "revoked", "champion": "origin"})
    assert watcher.plateau(history, "origin", now_ns=4)["state"] == "open"


@pytest.mark.parametrize("history", [[observation(1, spread=float("nan"))], [observation(2), observation(1)]])
def test_bad_history_cannot_be_used_for_learning(history):
    with pytest.raises(ValueError, match="invalid"):
        watcher.train(history)
