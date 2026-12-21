"""Reaching the end of one search space need not end another."""
from types import SimpleNamespace

import pytest

from ironmule import reduce_codegen, ttft_policy
from lab.portable_gpu import (
    champion_store,
    generation_history,
    generation_recovery,
    generations,
    watcher_learning,
)


def _full(cc="8.6"):
    trials = [{"shape": list(shape)} for shape in reduce_codegen.schedules()]
    champion = {"hardware": {"cc": cc}, "runtime": {"continuation": ttft_policy.CONTINUATION},
                "shape": [256, 64]}
    state = champion_store.State(1, "last", "active", len(trials))
    return generation_history.History(state, champion, {}, [], trials, {}, {})


@pytest.mark.parametrize("evolve, cc, expected", [
    (None, "8.6", 1), (True, "8.6", 1), (False, "8.6", 0), (None, "8.9", 0),
])
def test_run_can_enter_sm86_search_after_full_reduction_sweep(tmp_path, monkeypatch, evolve, cc, expected):
    h = _full(cc)
    args = SimpleNamespace(action="learn", state=tmp_path, evolve=evolve, rounds=1, continuous=False)
    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)
    monkeypatch.setattr(generations, "binding", lambda _: h.champion)
    monkeypatch.setattr(generation_history, "load", lambda *_: h)
    monkeypatch.setattr(generation_history, "resume_withdrawal", lambda *_: None)
    monkeypatch.setattr(generation_recovery, "resume", lambda *_: None)
    monkeypatch.setattr(generation_recovery, "begin", lambda *a: tmp_path / "trial")
    monkeypatch.setattr(generation_recovery, "finish", lambda *_: None)
    starts = []

    def step(args, memory, base, current, folder, *, checked_routes):
        assert current.state.active == "active" and current.champion["shape"] == [256, 64]
        starts.append(current)
        return "veto"

    monkeypatch.setattr(generations, "step", step)
    assert generations.run(args) == 0
    assert len(starts) == expected


def test_strategy_resume_obeys_cooldown_and_old_status_remains_replayable():
    h = _full()
    h.watch = [{"status": "veto", "champion": "active", "shape": [256, p], "at_ns": i,
                "performance_regression": True, "control_spread": .01}
               for i, p in enumerate((4, 8, 16), 1)]
    assert generations._progress(h, at_ns=4)["state"] == "cooldown"
    assert generations._progress(h, at_ns=3 + watcher_learning.COOLDOWN_NS)["state"] == "reprobe"
    assert generations._progress(h, at_ns=3 + watcher_learning.RECENT_NS + 1)["state"] == "open"
    h.champion["runtime"].clear()
    assert generations._status(h, at_ns=4)["progress"]["state"] == "exhausted"
    h.champion = None
    assert generations._progress(h, at_ns=4)["state"] == "exhausted"


def test_rejected_holdout_and_bad_data_never_begin_a_trial(monkeypatch, tmp_path, capsys):
    import json

    from test_layout_generation import routes

    from ironmule import expert_layout

    h = _full()
    path = tmp_path / "labels"
    path.write_text(json.dumps(routes()))
    args = SimpleNamespace(action="learn", state=tmp_path, evolve=True, layout_traces=path, rounds=2, continuous=False)
    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)
    monkeypatch.setattr(generations, "binding", lambda _: h.champion)
    monkeypatch.setattr(generation_history, "load", lambda *_: h)
    monkeypatch.setattr(generation_history, "resume_withdrawal", lambda *_: None)
    monkeypatch.setattr(generation_recovery, "resume", lambda *_: None)
    monkeypatch.setattr(generation_recovery, "begin", lambda *_: pytest.fail("unnecessary trial"))
    monkeypatch.setattr(champion_store, "load", lambda *_: h.state)
    cost = expert_layout._cost
    monkeypatch.setattr(expert_layout, "_cost", lambda x, y: cost(x, None if len(x) == 3 else y))
    for _ in range(2):
        assert generations.run(args) == 0
        message = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert message["result"] == "layout-unavailable" and message["active"] == h.state.active
        assert not list(tmp_path.glob("pending-*"))
    invalid = routes()
    invalid["train"] = invalid["holdout"][:1]
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="overlapping"):
        generations.run(args)
    args.layout_traces = None
    args.require_column_map = True
    with pytest.raises(ValueError, match="missing routes"):
        generations.run(args)


def test_cli_accepts_guarded_learning_with_automatic_routes(monkeypatch, tmp_path):
    import os
    import sys

    from lab.portable_gpu import cuda_dream

    monkeypatch.setattr(os, "environ", os.environ.copy())
    accepted = []
    monkeypatch.setattr(generations, "run", lambda args: accepted.append(args))
    cmd = ["dream", "--model", "model", "--build", "build", "--bindings", "bindings", "--state",
           str(tmp_path), "--require-column-map"]
    monkeypatch.setattr(sys, "argv", cmd)
    cuda_dream.main()
    event, = accepted
    assert event.rounds == 1 and event.ttft and event.evolve and event.layout_traces is None
    for extra in (["--rounds", "2"], ["--no-evolve"], ["--continuous"], ["--seed-evidence", "seed"],
                  ["--action", "serve"], ["--action", "rollback"], ["--resume-parent"]):
        monkeypatch.setattr(sys, "argv", cmd + extra)
        with pytest.raises(SystemExit) as stopped:
            cuda_dream.main()
        assert stopped.value.code == 2
    assert len(accepted) == 1
