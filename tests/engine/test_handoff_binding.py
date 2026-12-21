"""Private admission must be earned in the same scope as its extra reduction controls."""
import json
from types import SimpleNamespace

import pytest
from test_odd_build import odd_plan  # noqa: F401
from test_tail_binding import TAIL, binding  # noqa: F401

from ironmule import arrival_policy, mixed_policy, wave_policy
from ironmule._experience_store import encode
from lab.portable_gpu import (
    generation_build,
    generations,
    paired_35b,
    paired_watch,
    strategy_search,
    width_feedback,
)


@pytest.fixture
def study(binding, monkeypatch):  # noqa: F811
    def scope(_):
        return {"hardware": {"cc": "8.6"}, "gguf_sha256": paired_watch.MODEL_SHA256, "model": paired_watch.MODEL,
                "workloads": [paired_35b.workload_digest(s) for s in paired_35b.SEEDS],
                "runtime": {"group_equal_prompts": True}}

    monkeypatch.setattr(generations.cuda_dream, "_scope", scope)
    feedback = {
        "source": "a" * 64, "task": width_feedback._task(scope(None)), "retry_at_ns": 5200,
        "supporters": 2, "missed_pairs": 3, "full_pairs": 3, "early_losses": 2,
        "slower_two": 35, "serving_authorized": False,
    }
    for name, value in (("WIDTH8", "exact-eight-v1"), ("EARLY_DISPATCH", wave_policy.EARLY),
                        ("TAIL_ADVICE", encode(TAIL).decode()), ("WIDTH_FEEDBACK", json.dumps(feedback))):
        monkeypatch.setenv("IRONMULE_"+name, value)
    return binding, feedback


def test_predecessor_cooldown_does_not_prevent_withdrawal(study, monkeypatch):
    bind, _ = study
    monkeypatch.setattr(generations.time, "time_ns", lambda: 5199)
    with pytest.raises(ValueError, match="cooldown"):
        bind(SimpleNamespace(action="learn"))
    rollback = bind(SimpleNamespace(action="rollback"))
    monkeypatch.setattr(generations.time, "time_ns", lambda: 5200)
    assert bind(SimpleNamespace(action="learn")) == rollback
    monkeypatch.setenv("IRONMULE_ODD_DISPATCH", wave_policy.ODD)
    with pytest.raises(ValueError):
        bind(None)


@pytest.mark.parametrize("bad", [{"slower_two": 18}, {"slower_two": 37}, {"slower_two": 35.},
                                 {"task": "d"*64}, {"serving_authorized": True}, {"extra": 0},
                                 {"missed_pairs": 2}, {"supporters": 1}, {"early_losses": 1}, {"full_pairs": False}])
def test_changed_feedback_cannot_assign_work(study, monkeypatch, bad):
    bind, feedback = study
    monkeypatch.setenv("IRONMULE_WIDTH_FEEDBACK", json.dumps({**feedback, **bad}))
    with pytest.raises(ValueError):
        bind(None)


def test_control_screen_cannot_run_frozen_handoff(study, odd_plan, tmp_path, monkeypatch):  # noqa: F811
    parent = study[0](None)
    plan = {key: value for key, value in odd_plan.items() if key != "odd_triple"}
    assert arrival_policy.cold_handoff(parent, plan)
    for control in (None, dict(plan, burst=0), dict(plan, bins=1), dict(plan, ordered=1)):
        assert not arrival_policy.cold_handoff(parent, control)
    frozen = {"libggml-cuda.so": "1"*64}
    options = {"frozen": frozen, "mixed": mixed_policy.VERSION, "stagger": 7, "lead_protocol": mixed_policy.SPLIT}
    candidate = dict(parent, strategy=plan, binary=frozen)
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, state=tmp_path, timeout=1, model=tmp_path)
    monkeypatch.setattr(generation_build, "_destination", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    monkeypatch.setenv("IRONMULE_MOE_HANDOFF", "foreign")
    observed = []

    def launch(*args, env, **kwargs):
        observed.append(env.get("IRONMULE_MOE_HANDOFF"))
        raise InterruptedError

    monkeypatch.setattr(strategy_search.subprocess, "Popen", launch)
    for label, change in (("screen-0", {}), ("confirmation", {"stagger": 6}), ("confirmation", {"frozen": {}})):
        with pytest.raises(ValueError):
            strategy_search._probe(args, tmp_path, plan, label, scope=candidate, **{**options, **change})
    for label, scope in (("screen-0", None), ("confirmation", candidate)):
        with pytest.raises(InterruptedError):
            strategy_search._probe(args, tmp_path, plan, label, scope=scope, **options)
    assert observed == [None, arrival_policy.HANDOFF]
