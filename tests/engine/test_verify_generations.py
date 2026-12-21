"""Verification binds the exported strategy evidence to the prior trial history."""

import json
from types import SimpleNamespace

import pytest

import ironmule
from lab.portable_gpu import verify_generations


def test_delayed_replay_accepts_only_attainable_cooldown_transitions():
    from lab.portable_gpu import (
        champion_store,
        generation_history,
        generations,
        watcher_learning,
    )

    watch = [{"status": "veto", "champion": "origin", "shape": [256, parts], "at_ns": t,
                  "performance_regression": True, "control_spread": 0.01} for t, parts in enumerate((4, 8, 16), 1)]
    h = generation_history.History(champion_store.State(0, "last", None, 3), None, {}, watch, watch, {}, {})
    assert generations._status(h, at_ns=3)["progress"]["blocked"]
    later = generations._status(h, at_ns=watcher_learning.RECENT_NS + 2)
    assert later["progress"]["distinct_vetoes"] == 2
    verify_generations._check_progress(h, later)
    later["progress"]["blocked"] = True
    with pytest.raises(ValueError, match="metadata"):
        verify_generations._check_progress(h, later)


def test_strategy_requires_screen_and_confirmation_for_the_current_history(tmp_path, monkeypatch):
    prior = [{"strategy": {"schedule": "older"}}]
    strategy = {"schedule": "stable"}
    screen = {"tried": [prior[0]["strategy"]], "rows": [{"sample": {"digest": "a" * 64}}]}
    confirmation = {"digest": "a" * 64}
    model = {"strategy": strategy, "screen": screen}
    outcome = {"strategy": strategy}
    archive = {"scope": {"strategy": strategy}, "screen": screen, "confirmation": confirmation}
    monkeypatch.setattr(ironmule, "evolution", SimpleNamespace(tried=lambda trials: [t["strategy"] for t in trials]),
                        raising=False)

    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    write("screen.json", screen)
    write("confirmation.json", confirmation)
    verify_generations._strategy_proof(tmp_path, archive, model, outcome, prior)

    with pytest.raises(ValueError, match="screen does not match"):
        verify_generations._strategy_proof(tmp_path, archive, model, outcome, [])
    write("confirmation.json", dict(confirmation, digest="b" * 64))
    with pytest.raises(ValueError, match="confirmation does not match"):
        verify_generations._strategy_proof(tmp_path, archive, model, outcome, prior)
    with pytest.raises(ValueError, match="confirmation does not match"):
        verify_generations._strategy_proof(tmp_path, dict(archive, confirmation={"digest": "b" * 64}),
                                           model, outcome, prior)
    with pytest.raises(ValueError, match="strategy does not match"):
        verify_generations._strategy_proof(tmp_path, archive, model, {"strategy": {}}, prior)
