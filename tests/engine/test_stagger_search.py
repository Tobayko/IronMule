"""Preserve both fixed waves and require the extra arrival experiment at every step."""
import json
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_mixed_probe import worker as parent_worker  # noqa: F401
from test_stagger_cohort import cohort, streams  # noqa: F401
from test_strategy_probe import Tokenizer
from test_wave_policy import BINARY

from ironmule import evolution, mixed_policy, wave_policy
from ironmule._experience_store import encode
from ironmule.ggml_engine import Job
from lab.portable_gpu import cuda_dream, generations, strategy_probe, strategy_search


@pytest.mark.parametrize("prefix", [5, 6, 7, 8])
def test_extra_live_admission_preserves_both_controls_and_job_identity(cohort, prefix):  # noqa: F811
    worker, calls = cohort
    worker._moe_cohort = 0

    def panel(stagger):
        def counter():
            return 39 * sum(len(rows) > 16 for rows in calls)
        return strategy_probe._mixed_panel(worker, Job, Tokenizer(), True, (0, 0), split_hashes=True,
                                           short_counter=counter, stagger=stagger)

    fixed = panel(None)
    before = panel(prefix)
    worker._moe_cohort = prefix
    changed = panel(prefix)
    for result in (before, changed):
        for key in ("digest", "split", "split_digests", "short_calls"):
            assert fixed[key] == result[key]
        assert result["split"] == [2, 10] and result["short_calls"] == [429, 468]
        assert result["stagger"]["split"] == prefix
        assert len(result["stagger"]["first_ms"]) == 16
        mixed_policy.check({"mixed": result, "pairs": 42, "triples": 0}, cap=2)
    assert changed["stagger"]["digest"] == before["stagger"]["digest"]
    assert before["stagger"]["pairs"] == (4 if prefix == 5 else 5)
    assert changed["stagger"]["pairs"] == 6 and changed["stagger"]["short_calls"] == 390
    assert changed["stagger"]["deferred"] == 1 and changed["deferrals"] == [0, 0]


def run(fault=None, tried=()):
    champion, history = _scope()
    champion["runtime"].update(stagger_dispatch=wave_policy.STAGGER, stagger_prefix=7)
    screen = _start(champion, history)
    screen["tried"] = list(tried)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30
        key = encode(plan)
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        panel = sample["mixed"]
        trial = {"digest": "3"*64, "split": 7, "first_ms": [90.]*16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            trial.update(moves=1, first_ms=[190.]*16)
        if "cohort" in plan:
            assert plan["cohort"] == 7
            panel.update(deferrals=[0, 0])
            trial.update(deferred=1, first_ms=[50.]*16, elapsed=155., pairs=6, short_calls=390)
            if seen[key]:
                if fault == "dose":
                    trial.update(deferred=0, pairs=5, short_calls=429)
                if fault == "output":
                    trial["digest"] = "9"*64
                if fault == "throughput":
                    sample["decode"][0] *= 3
                if fault == "tail":
                    trial.update(first_ms=[50.]*15+[300.], elapsed=315.)
        panel["stagger"] = trial
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    selected = evolution.winner(screen)
    evolution.validate_screen(screen, selected, champion, history=history)
    return champion, history, screen, selected


@pytest.fixture(scope="module")
def successful():
    return run()


def test_extra_panel_changes_nomination_and_preserves_no_burst_repeat(successful):
    champion, _, screen, win = successful
    assert win["cohort"] == 7 and "bins" not in win
    assert win["stripe_map"] == [8, 16, 32] and wave_policy.stagger_enabled(champion, win)
    assert screen["wave"]["stagger"] == 7
    sibling = dict(win, burst=0)
    assert sum(r["plan"] == sibling for r in screen["rows"]) == 2
    assert run(tried=[win])[-1] != win


@pytest.mark.parametrize("fault", ["dose", "output", "throughput", "tail"])
def test_worse_repeat_in_extra_panel_can_prevent_nomination(fault):
    assert "cohort" not in run(fault)[-1]


@pytest.mark.parametrize("fault", ["missing", "extra", "boolean", "split", "parent", "control", "moves",
                                   "native", "pairs", "length", "nan", "sorted", "budget", "binding", "repeat"])
def test_replay_rejects_relabelled_incomplete_or_corrupt_observations(successful, fault):
    champion, history, screen, winner = deepcopy(successful)
    rows = screen["rows"]
    panel = next(r for r in rows if r["plan"] == winner)["sample"]["mixed"]
    extra = panel["stagger"]
    if fault == "missing":
        del rows[0]["sample"]["mixed"]["stagger"]
    elif fault == "extra":
        extra["promotion"] = True
    elif fault == "boolean":
        extra["deferred"] = True
    elif fault == "split":
        extra["split"] = 6
    elif fault == "parent":
        rows[0]["sample"]["mixed"]["stagger"]["digest"] = "5"*64
    elif fault == "control":
        panel["deferrals"][1] = 1
    elif fault == "moves":
        extra["moves"] = 1
    elif fault == "native":
        rows[0]["sample"]["mixed"]["stagger"]["short_calls"] = 429
    elif fault == "pairs":
        extra["pairs"] = 5
    elif fault == "length":
        extra["first_ms"].pop()
    elif fault == "nan":
        extra["elapsed"] = float("nan")
    elif fault == "sorted":
        extra["first_ms"][0] += 1
    elif fault == "budget":
        extra["short_calls"] = 401
    elif fault == "binding":
        screen["wave"]["stagger"] = 8
    elif fault == "repeat":
        rows.pop()
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, champion, history=history)


def test_runtime_requires_compact_advice_and_canonical_prefix(monkeypatch):
    monkeypatch.delenv("IRONMULE_BURST_COUNTERPROBE", raising=False)
    monkeypatch.delenv("IRONMULE_LOAD_ADVICE", raising=False)
    monkeypatch.setenv("IRONMULE_STAGGER_PREFIX", "7")
    with patch.object(generations.cuda_dream, "_scope", side_effect=lambda _: {"runtime": {"group_equal_prompts": True}}):
        with pytest.raises(ValueError):
            generations.binding(None)
        monkeypatch.setenv("IRONMULE_LOAD_ADVICE", json.dumps({"source": "b"*64, "loads": {}}))
        result = generations.binding(None)["runtime"]
        assert result["stagger_prefix"] == 7 and result["stagger_dispatch"] == wave_policy.STAGGER
        for bad in ("07", " 7", "7.0", "10", "9", "2", "-1", "True", ""):
            monkeypatch.setenv("IRONMULE_STAGGER_PREFIX", bad)
            with pytest.raises(ValueError):
                generations.binding(None)


def test_frozen_parent_adds_only_one_new_panel(parent_worker, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("IRONMULE_MOE_LEAD_PROTOCOL", mixed_policy.SPLIT)
    monkeypatch.setenv("IRONMULE_MOE_MIXED", mixed_policy.VERSION)
    monkeypatch.delenv("IRONMULE_MOE_STAGGER", raising=False)
    before = strategy_probe.probe(tmp_path)
    monkeypatch.setenv("IRONMULE_MOE_STAGGER", "7")
    after = strategy_probe.probe(tmp_path)
    assert before["compact"] == after["compact"] == 1104
    assert before["pairs"] == after["pairs"] == 42
    assert before["digest"] == after["digest"]
    assert before["mixed"]["split_digests"] == after["mixed"]["split_digests"]
    extra = after["mixed"]["stagger"]
    assert extra["pairs"] == 5 and extra["short_calls"] == 0
    assert not mixed_policy.matches(after, before)
    monkeypatch.setenv("IRONMULE_MOE_STAGGER", "10")
    with pytest.raises(ValueError, match="observed split"):
        strategy_probe.probe(tmp_path)


def test_frozen_counter_rejects_lost_action_and_split_output(successful, tmp_path, monkeypatch):
    champion, _, screen, win = successful
    sample = deepcopy(next(r["sample"] for r in screen["rows"] if r["plan"] == win))
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: champion["binary"])

    def probe(*args, **kwargs):
        assert kwargs["stagger"] == 7
        return sample

    monkeypatch.setattr(strategy_search, "_probe", probe)
    from types import SimpleNamespace
    args = SimpleNamespace(build=tmp_path)
    assert strategy_search.confirm(args, tmp_path, win, screen) == sample
    observed = sample["mixed"]["stagger"]
    observed.update(deferred=0, pairs=5, short_calls=429)
    with pytest.raises(ValueError, match="inactive staggered admission"):
        strategy_search.confirm(args, tmp_path, win, screen)
    observed.update(deferred=1, pairs=6, short_calls=390, digest="7"*64)
    with pytest.raises(ValueError, match="mixed probe changed output"):
        strategy_search.confirm(args, tmp_path, win, screen)
